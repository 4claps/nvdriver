//! Direct bring-up level 9: with the protected regions set by OBJACR Load,
//! the Graphics load, the light-secure PMU start, the PMU's INIT message, the
//! region and bootstrap requests for SEC2, FECS and GPCCS, their starts as
//! far as "FECS ready" and the context size queries; then the teardown in
//! the original's unload order.
//!
//! The level is nested in the lower ones through their hooks:
//!
//! ```text
//! level 6 host load                         fifo_bringup (`Between`)
//!   OBJACR Load                             acr_bringup (`WhileLoaded`)
//!     PMU InitLocked fills                  pmu_bar2
//!     Graphics InitLocked and StateLoad     gr_bringup (`WhileLoaded`)
//!       PMU Load                            pmu_ls_start over pmu_bar2
//!       INIT through the interrupt service  pmu_irq_service, pmu_fbq
//!       OBJSEC2 Load                        falcon_ls_start (region, bootstrap 7)
//!       FECS and GPCCS start, sizes         gr_fecs_start, falcon_ls_start
//!       OBJSEC2 Unload                      falcon_ls_start
//!     Graphics StateUnload                  gr_unload (FECS, GPCCS unload)
//!     PMU Unload                            pmu_unload (detach on the HPQ)
//!   OBJACR Unload                           acr_unload
//! level 6 host unload
//! ```
//!
//! Whatever this level does or fails to do after the ACR load, the ACR
//! unload of level 8 follows with its region read-back and alarm note.
//!
//! Sources of the inputs: hardware registers, the retained GPU image and the
//! registry owners of this device, the firmware container, the composed
//! region image, the heap model in the original's allocation order, and GV100
//! values an original-instruction oracle established (core `gpu::pmu_level`,
//! `gpu::falcon_ls_start`, `gpu::gr_fecs_start`, `gpu::pmu_bar2`). An input
//! without a source makes the level refuse before the ACR load.
//!
//! Declared deviations from the traced original run
//! (analysis/closed-driver-580/pmu-implementation-notes.md, section 9):
//! none of the 241 client commands is sent, so after INIT only the region
//! request and the three bootstrap requests reach the PMU; an event message
//! is logged and dropped whether or not the original has a function for it
//! (the functions belong to engines this path does not have); the event
//! statistics are not kept (their timer read is not provided); the PMU
//! service is entered from the wait loops on the pending bit of the PMC
//! word, because this path has no interrupt table; the PMU InitLocked fills
//! are made after the ACR load instead of before it; the two system-memory
//! mappings hold zeroed pages; a Falcon whose bootstrap request did not
//! succeed is not started (the original logs the failure and starts it);
//! the SEC2 unload's command to the firmware is not sent (the original's
//! "command failed" path); PMU PostUnload is not run.
use crate::{
    acr_bringup::{self, AcrIo, Placed, Prepared, WhileLoaded},
    bar1_bringup::{RuntimeHoldError, RuntimeRetirement},
    device_software,
    dma::LinuxDma,
    fifo_bringup::Between,
    firmware_pack::{self, LoadedPack},
    gpu::{GpuLease, LockedGpuRegisters},
    gr_bringup,
    nvdec_bringup::{Notes, Registry, Storage},
    registry::CompleteDwordRegistry,
    timeout_runtime::InitialNbsi,
};
use core::{ffi::c_void, hint::black_box, ptr::NonNull};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        acr_inputs as inputs, acr_unload, clock_gating, clock_gating_providers as providers,
        falcon_ls_start as ls, fecs_mailbox,
        firmware_pack::Pack,
        firmware_unpack::{self, Workspace},
        gr_fecs_start as fecs, gr_level, intr_table, level_guard, nvdec_hs_inputs as constructed,
        nvdec_hs_run as flcn, pmgr_i2c, pmu_bar2, pmu_events, pmu_fbq, pmu_irq_service, pmu_level,
        pmu_ls_start, pmu_pmgr, pmu_surface_size, pmu_unload, pmu_volt,
        registers::RegisterIo,
        wpr_blob,
    },
    mmu::{bar2_setup, engine_discovery::EngineRecord, placement},
};
// #136 power path: only built outside the EDU guest, like the code that uses it.
#[cfg(not(nv_rs_edu_guest))]
use nv_rs_core::gpu::{gv100_pmu_tables, rom, rom_bit, RuntimeVariant};

unsafe extern "C" {
    fn nv_rs_os_busy_us(microseconds: u32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_runtime_engines() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_trylock() -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_unlock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_v100_hbm_ndiv() -> u32;
    fn nv_rs_v100_hbm_ndiv_gen() -> u32;
    fn nv_rs_v100_hbm_ndiv_map_gen() -> u32;
    fn nv_rs_v100_hbm_ndiv_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_hbm_clock_log(from_khz: u32, to_khz: u32, from_ndiv: u32, to_ndiv: u32, lock_us: u32);
    fn nv_rs_hbm_clock_backoff_log(
        from_khz: u32,
        to_khz: u32,
        from_ndiv: u32,
        to_ndiv: u32,
        lock_us: u32,
        reason_mask: u32,
    );
    fn nv_rs_ecc_dbe_xid_log(
        gpu_id: u32,
        delta_dbe: u64,
        total_dbe: u64,
        total_sbe: u64,
        active_ndiv: u32,
    );
    fn nv_rs_hbm_clock_outcome_log(
        outcome: u32,
        requested_ndiv: u32,
        current_khz: u32,
        fault_kind: u32,
        fault_fbpa: u32,
        fault_value: u32,
    );
    fn nv_rs_v100_p0_gpc_ndiv() -> u32;
    fn nv_rs_v100_p0_gpc_ndiv_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_v100_p0_volt_uv() -> u32;
    fn nv_rs_v100_pmu_volt() -> bool;
    fn nv_rs_idle_pstate() -> bool;
    fn nv_rs_idle_pstate_delay_s() -> u32;
    fn nv_rs_idle_pstate_gpc_khz() -> u32;
    fn nv_rs_idle_pcie_gen() -> bool;
    fn nv_rs_pci_upstream_max_gen(pci: *mut c_void) -> u32;
    fn nv_rs_rmapi_update_power_telemetry(
        gpu_id: u32,
        idle_mode: u8,
        transitions: u64,
        idle_secs: u64,
        power_cap_mw: u32,
    );
    fn nv_rs_pci_bdf(
        pci: *mut c_void,
        domain: *mut u16,
        bus: *mut u8,
        dev: *mut u8,
        func: *mut u8,
    ) -> bool;
    fn nv_rs_p0_boost_log(gpc_from_khz: u32, gpc_to_khz: u32, xbar_to_khz: u32);
    fn nv_rs_p0_gpc_clamp_log(
        gpu_id: u32,
        req_ndiv: u32,
        req_khz: u32,
        applied_ndiv: u32,
        applied_khz: u32,
    );
    fn nv_rs_volt_scale_log(
        gpu_id: u32,
        load_st: u32,
        get_st: u32,
        set_st: u32,
        boot_uv: u32,
        target_uv: u32,
        pwm_before: u32,
        pwm_after: u32,
    );
    fn nv_rs_pmgr_power_log(gpu_id: u32, load_st: u32, poll_st: u32, ch0_mw: u32, ch7_mw: u32);
    fn nv_rs_v100_pmu_power() -> bool;
    fn nv_rs_pmu_power_log(gpu_id: u32, stage: u32, a: u32, b: u32, c: u32);
    fn nv_rs_nvlink_enabled() -> bool;
    fn nv_rs_nvlink_boot_log(
        gpu_id: u32,
        booted: bool,
        status: u32,
        dlcmd_mask: u32,
        safe_mask: u32,
        cmd0_pll: u32,
        cmd0_phy: u32,
    );
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
}

/// Note codes of this level. tools/run_hardware_first_open.py names them.
pub(crate) const NOTE_STAGE: u32 = 0x504d_0001;
/// Why the level refused before the ACR load: a `REFUSAL_*` value.
const NOTE_REFUSAL: u32 = 0x504d_0002;
/// A core routine's reason (FNV-1a over its text, as `gr_bringup`).
const NOTE_REFUSAL_TEXT: u32 = 0x504d_0003;
/// Bit n: step n of `STEP_*` completed.
const NOTE_STEPS: u32 = 0x504d_0004;
/// The first service a core routine asked for that the level does not
/// provide: a `SERVICE_*` value.
const NOTE_SERVICE: u32 = 0x504d_0005;
/// Image bytes 90c, 916, 6d59, 998, 92b, 934, 90e, 4de2, c98, d78 in bits 0
/// to 9 and GPU+1e18 in bits 31:16.
const NOTE_GPU_BYTES: u32 = 0x504d_0006;
/// OBJLSFM+198 as level 5 computes it.
const NOTE_LSFM_MASK: u32 = 0x504d_0007;
/// Boot vector and OS word of the PMU image, OS word of the SEC2 image.
const NOTE_PMU_BOOT_VECTOR: u32 = 0x504d_0008;
const NOTE_PMU_OS: u32 = 0x504d_0009;
const NOTE_SEC2_OS: u32 = 0x504d_000a;
/// KernelFifo+170: register 0x404030 bits 11:0.
const NOTE_SUBCONTEXTS: u32 = 0x504d_0010;
/// The InitLocked fills: status of the instance block and of the surface.
const NOTE_FILL_INSTANCE: u32 = 0x504d_0011;
const NOTE_FILL_SURFACE: u32 = 0x504d_0012;
/// Bus addresses of the two system-memory allocations, in 4 KiB pages.
const NOTE_BUFFER_BUS: u32 = 0x504d_0013;
const NOTE_SECOND_BUS: u32 = 0x504d_0014;
/// Addresses in the PMU address space, in 4 KiB pages.
const NOTE_SURFACE_VA: u32 = 0x504d_0015;
const NOTE_BUFFER_VA: u32 = 0x504d_0016;
const NOTE_SECOND_VA: u32 = 0x504d_0017;
/// The root directory of the PMU address space, in 4 KiB pages.
const NOTE_ROOT: u32 = 0x504d_0018;
/// BAR2 offset of the surface's CPU mapping.
const NOTE_SURFACE_BAR2: u32 = 0x504d_0019;
/// A mapping step that failed: its status.
const NOTE_MAP_STATUS: u32 = 0x504d_001a;
/// Clock domain 0x13 in kHz, or 0x8000_0000 with a status.
const NOTE_CLOCK_KHZ: u32 = 0x504d_001b;
/// OBJFUSE+150: status in bits 15:0, its byte in bit 16.
const NOTE_FUSE_150: u32 = 0x504d_001c;
/// Failed to restore `NV_PFIFO_SCHED_DISABLE` (`0x2630`) after pausing it for an HBM step.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_HBM_PFIFO_RESTORE_FAIL: u32 = 0x504d_001d;
/// All 16 GV100 runlists (`0..=15`) in `NV_PFIFO_SCHED_DISABLE` (`0x2630`). Keeping bits
/// `31:16` clear avoids colliding with the PCI bus-error sentinel `u32::MAX` checked by
/// `LiveEngine::deactivate`.
#[cfg(not(nv_rs_edu_guest))]
const GV100_HBM_PAUSE_SCHED_MASK: u32 = 0x0000_ffff;

#[cfg(not(nv_rs_edu_guest))]
fn restore_hbm_pfifo_sched(
    io: &mut impl RegisterIo,
    pci_token: *mut c_void,
    gpu_id: u32,
    max_attempts: u32,
) {
    // Caller only invokes this once the HBM clock is verified under `nv_rs_rmapi_lock`:
    // release the unknown-clock guard first so bits owned by RC/CE can resume cleanly,
    // while keeping any still-unrestored HBM-added bits protected in `sched_pause_mask`.
    crate::rmapi_node::set_hbm_sched_guard_mask(gpu_id, 0);
    let owned = crate::rmapi_node::hbm_sched_pause_mask(gpu_id);
    if owned == 0 {
        return;
    }
    // Caller holds `nv_rs_rmapi_lock`: exclude any bits now also owned by RMAPI/CE
    // recovery so releasing HBM's pause never clears another subsystem's hold.
    let other_held = unsafe { crate::rmapi_node::hbm_other_sched_held_mask(gpu_id) };
    let mut remaining = owned & !other_held;
    for attempt in 0..max_attempts {
        if remaining == 0 {
            break;
        }
        if attempt > 0 {
            unsafe { nv_rs_os_busy_us(50) };
        }
        let Ok(cur) = io.read32(0x2630) else {
            continue;
        };
        if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(cur) {
            continue;
        }
        let still_set = cur & remaining;
        if still_set == 0 {
            remaining = 0;
            break;
        }
        let want = cur & !still_set;
        if io.write32(0x2630, want).is_ok() {
            if let Ok(after) = io.read32(0x2630) {
                if !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(after) {
                    // Retain only HBM-owned bits that actually remained set in hardware.
                    remaining &= after;
                }
            }
        }
    }
    crate::rmapi_node::set_hbm_sched_pause_mask(gpu_id, remaining);
    if remaining != 0 {
        unsafe { nv_rs_bringup_note(pci_token, NOTE_HBM_PFIFO_RESTORE_FAIL, remaining) };
    }
}
/// PMU Load: status, state word, and argument words +0 and +0x28.
const NOTE_LOAD_STATUS: u32 = 0x504d_0020;
const NOTE_LOAD_STATE: u32 = 0x504d_0021;
const NOTE_ARGUMENT_FREQUENCY: u32 = 0x504d_0022;
const NOTE_ARGUMENT_FLAGS: u32 = 0x504d_0023;
/// The wait for INIT: service passes in bits 15:0, passes that saw the PMU
/// bit of the PMC word in bits 31:16.
const NOTE_INIT_PASSES: u32 = 0x504d_0024;
/// The INIT handler's status, 0x8000_0000 with a provider status, or
/// 0xffff_ffff when no INIT message came in time.
const NOTE_INIT_STATUS: u32 = 0x504d_0025;
/// Falcon+5d0 in bits 15:0, irregular messages in 23:16, rejected in 31:24.
const NOTE_TRANSPORT: u32 = 0x504d_0026;
/// Plus the Falcon id: the status of the request to the PMU (`_nv043191rm`),
/// or 0x8000_0000 with a provider status.
const NOTE_REQUEST: u32 = 0x504d_0030;
/// OBJSEC2 Load: status, or 0x8000_0000 with a provider status.
const NOTE_SEC2_STATUS: u32 = 0x504d_0040;
/// `_nv033633rm`: status, or 0x8000_0000 with a provider status.
const NOTE_FECS_STATUS: u32 = 0x504d_0041;
/// The mailbox value that ended the ready wait, and 0x409818.
const NOTE_FECS_READY: u32 = 0x504d_0042;
const NOTE_FECS_MAILBOX6: u32 = 0x504d_0043;
/// Bit n: FECS answered the size query of buffer n.
const NOTE_FECS_ANSWERED: u32 = 0x504d_0044;
/// LTC slices in bits 15:8 and LTC count in 7:0.
const NOTE_LTC: u32 = 0x504d_0045;
/// Statuses of the FECS and of the GPCCS start (0x8000_0000 with a provider
/// status).
const NOTE_FECS_START: u32 = 0x504d_0046;
const NOTE_GPCCS_START: u32 = 0x504d_0047;
/// A failed FECS mailbox wait: kind (1 timeout, 2 rejected) in bits 31:24,
/// mailbox index in 23:16, and the value in the next note.
const NOTE_FECS_FAILURE: u32 = 0x504d_0048;
const NOTE_FECS_FAILURE_VALUE: u32 = 0x504d_0049;
/// Plus the buffer index 0 to 9: the context buffer sizes (GRinfo+154).
const NOTE_SIZE: u32 = 0x504d_0050;
/// An event message: unit in bits 31:24, type in 23:16, size byte in 15:8,
/// bit 0 the original has a function for the pair, bit 1 it is the detach
/// event. The next note holds its length (+0xa) and number (+0xc).
const NOTE_EVENT: u32 = 0x504d_0060;
const NOTE_EVENT_LENGTH: u32 = 0x504d_0061;
/// Event messages consumed.
const NOTE_EVENTS: u32 = 0x504d_0062;
/// The halt interrupt, an external error dump or a state dump was asked for.
const NOTE_DUMP: u32 = 0x504d_0063;
/// OBJSEC2 Unload: status, or 0x8000_0000 with a provider status.
const NOTE_SEC2_UNLOAD: u32 = 0x504d_0070;
/// The Graphics level's result: 0, or the negative errno as a word.
const NOTE_GRAPHICS: u32 = 0x504d_0071;
/// PMU Unload: bit 0 the class's Unload ran, bit 1 it detached, bit 2 it
/// asked for the reset sequence, bit 3 the level's fallback was used
/// (reset sequence without the class's Unload); bits 31:16 a provider
/// status of the Unload.
const NOTE_PMU_UNLOAD: u32 = 0x504d_0072;
/// The MemorySystem function `_nv044310rm`: its status.
const NOTE_QUIESCE: u32 = 0x504d_0073;
/// The reset sequence after a failed detach: its status, or 0x8000_0000.
const NOTE_RESET: u32 = 0x504d_0074;
/// Bit 0 to 2: the surface, the second surface and the buffer were removed
/// from the PMU address space; bit 3 the space released its last state;
/// bit 4 and 5 the two system-memory allocations were released.
const NOTE_CLEANUP: u32 = 0x504d_0075;
/// The unbind `_nv052303rm`: its status.
const NOTE_UNBIND: u32 = 0x504d_0076;
/// Graphics PostUnload after the host unload: its status.
const NOTE_POST_UNLOAD: u32 = 0x504d_0077;
/// The two system-memory allocations were not freed by this level because
/// the PMU was not confirmed stopped or an unmapping failed: bit 0 the
/// buffer, bit 1 the second surface. The ACR level's cleanup frees them
/// after it turned bus mastering off, or reports them as leaked.
const NOTE_DMA_KEPT: u32 = 0x504d_0078;
/// The budget of the starts was spent before this step (a `STEP_*` bit):
/// the step and those after it were not made.
const NOTE_BUDGET: u32 = 0x504d_0079;
/// GV100 P0 teardown restore could not confirm full clock/LDIV/VID0_PWM restoration;
/// the untouched pre-boost baseline was retained on `KernelGpu` for a subsequent retry.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_P0_RESTORE_INCOMPLETE: u32 = 0x504d_007a;
/// GV100 PMU VOLT teardown rollback could not confirm voltage returned to boot rail;
/// the pending rollback record remains retained on `KernelGpu` for a subsequent session.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_PMU_VOLT_RESTORE_INCOMPLETE: u32 = 0x504d_007b;
/// An assertion or status report of a core routine: its line.
const NOTE_DIAGNOSTIC: u32 = 0x504d_00d0;
/// Plus the word index 0 to 14: the INIT message as the PMU wrote it.
const NOTE_INIT_WORD: u32 = 0x504d_0100;
/// Plus the index in `READBACK`: the value after the starts.
const NOTE_READBACK: u32 = 0x504d_0200;
/// Plus the index in `AFTER_UNLOAD`: the value after the PMU unload.
const NOTE_AFTER_UNLOAD: u32 = 0x504d_0300;

/// Values of `NOTE_STAGE`.
const STAGE_COMPLETED: u32 = 0x0009_0000;
const STAGE_REFUSED: u32 = 0xffff_0002;
/// A lower level did not complete, or the ACR load did not return zero.
pub(crate) const STAGE_NOT_RUN: u32 = 0xffff_0003;
/// A step failed; the teardown ran (see `NOTE_STEPS`, `NOTE_PMU_UNLOAD` and
/// `NOTE_CLEANUP`) and the ACR unload followed.
const STAGE_FAILED: u32 = 0xffff_0004;

/// Values of `NOTE_REFUSAL`.
const REFUSAL_SOFTWARE: u32 = 1;
/// GPU+69e4 == 4 (resume), GPU+998, GPU+92b, GPU+d78 without GPU+c98, or a
/// GPU that is not attached and running.
const REFUSAL_GPU_STATE: u32 = 2;
/// A registry key that changes the GRinfo words of the computed context
/// buffer sizes (RMFermiCBSize, RMFermiAlphaCBSize, RMGfxpCBSize,
/// RMGfxpSpillSize, RMFermiPagepoolSize, RMSetupBetaAsTpcPerPpcMax).
const REFUSAL_REGISTRY_KEY: u32 = 3;
/// The PMU or the SEC2 loader record of the container.
const REFUSAL_IMAGE_RECORD: u32 = 4;
const REFUSAL_STORAGE: u32 = 5;
/// OBJLSFM+198 could not be computed, or it disables one of the Falcons.
const REFUSAL_LSFM: u32 = 6;
/// The composed region image has no SEC2 boot descriptor.
const REFUSAL_SEC2_DESCRIPTOR: u32 = 7;
/// GPU+1e18 is zero: the FECS waits would have no interval.
const REFUSAL_TIMEOUT: u32 = 8;
/// The PMU surface is too large for the BAR2 space of level 4.
const REFUSAL_SURFACE: u32 = 9;

/// Values of `NOTE_SERVICE`.
const SERVICE_DEVICE_TABLE: u32 = 1;
const SERVICE_CLOCK: u32 = 2;
const SERVICE_FIFO_170: u32 = 3;
const SERVICE_FALCON: u32 = 4;
const SERVICE_LEVEL2_CACHE: u32 = 5;
const SERVICE_SYSTEM_MEMORY: u32 = 6;
const SERVICE_REQUEST_WORD: u32 = 7;
const SERVICE_PAGE_LEVELS: u32 = 8;
const SERVICE_HALT: u32 = 9;

/// Bits of `NOTE_STEPS`.
const STEP_FILLS: u32 = 1 << 0;
const STEP_PMU_LOAD: u32 = 1 << 1;
const STEP_INIT: u32 = 1 << 2;
const STEP_SEC2: u32 = 1 << 3;
const STEP_FECS: u32 = 1 << 4;
const STEP_SEC2_UNLOAD: u32 = 1 << 5;
const STEP_GRAPHICS: u32 = 1 << 6;
const STEP_PMU_UNLOAD: u32 = 1 << 7;
const STEP_CLEANUP: u32 = 1 << 8;
const STEPS_ALL: u32 = 0x1ff;

const PAGE: u64 = 0x1000;
/// The PMC bit of the PMU in the interrupt table (`_nv037647rm`, engine 0xe).
const PMU_ENGINE: u16 = 0xe;
/// Jtag+108: object creation `_nv006537rm` stores 1 for chip HAL 0x23.
const GV100_JTAG_108: bool = true;
/// KernelFifo+44d (reports/gpu-graphics-fecs-start-validation.json, rows K).
const GV100_KFIFO_44D: bool = true;
/// The region request of `_nv016743rm`: region 1, offset 0
/// (reports/gpu-pmu-fbq-validation.json).
const REGION: (u32, u32) = (1, 0);
/// The second surface of the PMU (`_nv052618rm`) and the buffer of PMU
/// InitLocked, both system memory.
const SECOND_BYTES: u64 = 0x1_f5b0;
const BUFFER_BYTES: u64 = 0x19d0;
/// Page levels of the PMU address space alive at once: the root, three
/// directories and the page tables `pmu_bar2` keeps.
const LEVELS: usize = 4 + pmu_bar2::TABLES;
/// Pause between two service passes of the INIT wait.
const INIT_POLL_US: u32 = 50;
/// Storage for a decoded loader record.
const RECORD_BYTES: usize = 0x1000;

/// Registers logged after the starts.
static READBACK: [u32; 30] = [
    0x10_a100, 0x10_a008, 0x10_a018, 0x10_a01c, 0x10_a040, 0x10_a094, 0x10_a4c8, 0x10_a4cc,
    0x10_a800, 0x10_a804, 0x10_a480, 0x8_7100, 0x8_7008, 0x8_7018, 0x8_7040, 0x8_7044, 0x8_7048,
    0x8_7294, 0x40_9100, 0x40_9008, 0x40_9048, 0x40_9294, 0x40_9800, 0x40_9818, 0x40_9c24,
    0x41_a100, 0x41_a048, 0x41_a294, 0x100, 0x200,
];
/// Registers logged after the PMU unload, before the ACR unload.
static AFTER_UNLOAD: [u32; 16] = [
    0x10_a100, 0x10_a008, 0x10_a018, 0x10_a040, 0x10_a4c8, 0x10_a4cc, 0x10_a800, 0x10_a480,
    0x10_a0a4, 0x8_7100, 0x8_7040, 0x8_7044, 0x40_9100, 0x41_a100, 0x100, 0x200,
];

/// Level 9 was asked for but did not get to run.
pub(crate) fn not_run(pci: *mut c_void) {
    Notes(pci).note(NOTE_STAGE, STAGE_NOT_RUN);
}

fn text_code(text: &str) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for byte in text.bytes() {
        hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
    }
    hash
}

fn status_code(result: Result<NvStatus, NvStatus>) -> u32 {
    match result {
        Ok(status) => status.0,
        Err(status) => 0x8000_0000 | status.0 & 0x0fff_ffff,
    }
}

/// What the retained software graph supplies beyond the ACR level's inputs.
struct Software {
    gpu_90c: bool,
    gpu_916: bool,
    gpu_6d59: bool,
    gpu_998: bool,
    gpu_92b: bool,
    gpu_934: bool,
    gpu_90e: bool,
    gpu_4de2: bool,
    gpu_c98: bool,
    gpu_d78: bool,
    gpu_1e18: u32,
    /// Whether one of the six keys of the computed buffer sizes has a value.
    size_keys: Result<bool, NvStatus>,
    /// RMSkipGrResetForInstSys (Graphics+15ab).
    skip_reset: Result<Option<u32>, NvStatus>,
}

#[inline(never)]
fn software(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<Software, i32> {
    let pci = guard.pci_token();
    unsafe {
        device_software::with(lease, guard, |view| {
            let mut software = view.parent.with_image(|image| {
                let byte = |at: usize| image.get(at).is_some_and(|value| *value != 0);
                let dword = |at: usize| {
                    image
                        .get(at..at + 4)
                        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                };
                Software {
                    gpu_90c: byte(0x90c),
                    gpu_916: byte(0x916),
                    gpu_6d59: byte(0x6d59),
                    gpu_998: byte(0x998),
                    gpu_92b: byte(0x92b),
                    gpu_934: byte(0x934),
                    gpu_90e: byte(0x90e),
                    gpu_4de2: byte(0x4de2),
                    gpu_c98: byte(0xc98),
                    gpu_d78: byte(0xd78),
                    gpu_1e18: dword(0x1e18),
                    size_keys: Err(NvStatus::NOT_SUPPORTED),
                    skip_reset: Err(NvStatus::NOT_SUPPORTED),
                }
            })?;
            let mut nbsi = InitialNbsi(view.platform);
            let mut registry = Registry {
                complete: CompleteDwordRegistry::new(view.registry, view.parent, &mut nbsi),
                notes: Notes(pci),
            };
            software.size_keys = (|| {
                let mut any = false;
                for key in [
                    "RMFermiCBSize",
                    "RMFermiAlphaCBSize",
                    "RMGfxpCBSize",
                    "RMGfxpSpillSize",
                    "RMFermiPagepoolSize",
                    "RMSetupBetaAsTpcPerPpcMax",
                ] {
                    any |= registry.dword(key)?.is_some();
                }
                Ok(any)
            })();
            software.skip_reset = registry.dword("RMSkipGrResetForInstSys");
            Ok(software)
        })
    }
    .map_err(|error| error.kernel)?
}

/// State that lives from the start to the cleanup, in allocated storage.
/// Every field is written by `Persist::initialise` before it is read.
struct Persist {
    space: pmu_bar2::Space,
    transport: pmu_fbq::Transport,
    sec2: ls::LsFalcon,
    fecs: ls::LsFalcon,
    gpccs: ls::LsFalcon,
    sizes: fecs::State,
    levels: [Option<placement::Allocation>; LEVELS],
    buffer: Option<(Backing, DeviceMapping)>,
    second: Option<(Backing, DeviceMapping)>,
    surface_va: Option<u64>,
    buffer_va: Option<u64>,
    second_va: Option<u64>,
    /// The kernel-side state word (PMU+b08 object, +80).
    kernel_state: u32,
    events: u32,
    service: u32,
    /// The class's Unload asked for the reset sequence; the unmappings that
    /// follow it wait until it ran.
    reset_pending: bool,
    deferred: u32,
    cleanup: u32,
    deadline_ns: u64,
    fecs_deadline_ns: u64,
    fecs_start: Option<u32>,
    gpccs_start: Option<u32>,
    /// The budget of the starts while they run (`level_guard::Budget`):
    /// every wait started meanwhile ends no later. `None` in the teardown.
    budget: Option<level_guard::Budget>,
    /// Heap-backed scratch buffers for `RM_PMU_UNIT_PMGR` (`0x294`) and `RM_PMU_UNIT_VOLT` (`0xd8`)
    /// RPCs so kernel stack frames stay strictly <= 1,024 bytes.
    pmgr_rpc_buf: [u8; pmu_pmgr::RPC_SIZE_PWR_MONITOR_GET_STATUS],
    volt_rpc_buf: [u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE],
    /// #136 (`v100_pmu_power`): this GPU's request buffer for the built PMU commands.
    #[cfg(not(nv_rs_edu_guest))]
    power_req_buf: [u8; POWER_REQ_BYTES],
    /// #136: PWR_DEVICE (mask, sub-group count) for the power copy-out, set only once
    /// this session's boot sequence completed; cleared again by `cleanup` and after the
    /// first failed power read.
    #[cfg(not(nv_rs_edu_guest))]
    status_shape: Option<(u32, u16)>,
    /// #136: this GPU's VBIOS, captured in `init_locked` before the PMU starts, taken by
    /// `runtime_pmu_power_bringup`, and dropped by `cleanup` if that never ran.
    #[cfg(not(nv_rs_edu_guest))]
    pmu_vbios: Option<PmuVbios>,
    /// Heap-backed runtime tick state so `run_runtime_engines` stays strictly <= 1,024 bytes.
    #[cfg(not(nv_rs_edu_guest))]
    tick_aux: core::mem::MaybeUninit<TickAux>,
}

impl Persist {
    /// # Safety
    /// `place` points to storage for a `Persist` that nothing else refers to.
    #[inline(never)]
    unsafe fn initialise(place: *mut Self, subcontexts: u32) {
        unsafe {
            // The instance block takes the BAR2 page after the flush page, where
            // the trace has it (level 4 left its test page mapped there; it is
            // the same framebuffer page).
            (&raw mut (*place).space).write(pmu_bar2::Space::new(PAGE as u32, subcontexts));
            Self::initialise_transport(place);
            Self::initialise_falcons(place);
            (&raw mut (*place).sizes).write(fecs::State::new(fecs::GV100_BUFFERS));
            for index in 0..LEVELS {
                (&raw mut (*place).levels[index]).write(black_box(None));
            }
            (&raw mut (*place).buffer).write(None);
            (&raw mut (*place).second).write(None);
            (&raw mut (*place).surface_va).write(None);
            (&raw mut (*place).buffer_va).write(None);
            (&raw mut (*place).second_va).write(None);
            (&raw mut (*place).kernel_state).write(pmu_irq_service::STATE_NONE);
            (&raw mut (*place).events).write(0);
            (&raw mut (*place).service).write(0);
            (&raw mut (*place).reset_pending).write(false);
            (&raw mut (*place).deferred).write(0);
            (&raw mut (*place).cleanup).write(0);
            (&raw mut (*place).deadline_ns).write(0);
            (&raw mut (*place).fecs_deadline_ns).write(0);
            (&raw mut (*place).fecs_start).write(None);
            (&raw mut (*place).gpccs_start).write(None);
            (&raw mut (*place).budget).write(None);
            #[cfg(not(nv_rs_edu_guest))]
            {
                (&raw mut (*place).status_shape).write(None);
                (&raw mut (*place).pmu_vbios).write(None);
            }
            Self::initialise_rpc_scratch(place);
        }
    }
    #[inline(never)]
    unsafe fn initialise_rpc_scratch(place: *mut Self) {
        unsafe {
            let pmgr_ptr = (&raw mut (*place).pmgr_rpc_buf) as *mut u8;
            for i in 0..pmu_pmgr::RPC_SIZE_PWR_MONITOR_GET_STATUS {
                core::ptr::write_volatile(pmgr_ptr.add(i), 0);
            }
            #[cfg(not(nv_rs_edu_guest))]
            {
                let power_ptr = (&raw mut (*place).power_req_buf) as *mut u8;
                for i in 0..POWER_REQ_BYTES {
                    core::ptr::write_volatile(power_ptr.add(i), 0);
                }
            }
            let volt_ptr = (&raw mut (*place).volt_rpc_buf) as *mut u8;
            for i in 0..pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE {
                core::ptr::write_volatile(volt_ptr.add(i), 0);
            }
        }
    }
    #[inline(never)]
    unsafe fn initialise_transport(place: *mut Self) {
        unsafe {
            (&raw mut (*place).transport).write(pmu_fbq::Transport::default());
        }
    }
    #[inline(never)]
    unsafe fn initialise_falcons(place: *mut Self) {
        unsafe {
            (&raw mut (*place).sec2).write(ls::LsFalcon::gv100_sec2());
            (&raw mut (*place).fecs).write(ls::LsFalcon::gv100_fecs());
            (&raw mut (*place).gpccs).write(ls::LsFalcon::gv100_gpccs());
        }
    }
}

/// What does not change while the level runs.
struct Fixed {
    default_us: u32,
    gpu_cac: u32,
    flags: flcn::GpuFlags,
    word_908: u32,
    word_69e4: u32,
    gpu_91d: bool,
    gpu_4de4: u16,
    software: Software,
    acr: ls::Acr,
    lsfm_198: u32,
    gpu_6d41: bool,
    boot: pmu_level::BootWords,
    sec2_os: u32,
    instance: u64,
    surface: u64,
    surface_bytes: u64,
}

impl Fixed {
    fn word_918(&self) -> u16 {
        u16::from(self.flags.byte_918) | u16::from(self.flags.byte_919) << 8
    }
    fn environment(&self) -> ls::Environment {
        ls::Environment {
            gpu: self.flags,
            gpu_908: self.word_908,
            gpu_91d: self.gpu_91d,
            gpu_934: self.software.gpu_934,
            gpu_4de5: self.gpu_4de4 >> 8 != 0,
            // The level refuses GPU+998 and GPU+69e4 == 4.
            resume: false,
            multi_gpu: self.gpu_cac != 0x20,
            acr: Some(self.acr),
            lsfm_198: Some(self.lsfm_198),
            // OBJMC exists on this board (levels 1 and 3 run its bodies).
            mc_present: true,
            // The GPU+23c0 object (ConfidentialCompute) is absent on a GV100
            // (reports/gpu-falcon-ls-start-validation.json).
            gpu_23c0: false,
            // Read only with GPU+4de5, which then refuses the start.
            graphics_15a3: false,
            // Read only with controls, which are zero on a GV100
            // (core `gr_level::pg_controls`).
            lpwr_23d: true,
            lpwr_controls: 0,
            clock: clock_gating::Inputs {
                gpu_22c8: Some(providers::GV100_OBJECT_22C8),
                gpu_6d41: self.gpu_6d41,
            },
        }
    }
}

/// The parts of the ACR level's services this level uses, borrowed field by
/// field so that the Graphics level can hold the registers meanwhile.
struct Parts<'a> {
    notes: Notes,
    persist: NonNull<Persist>,
    fixed: &'a Fixed,
    plan: &'a bar2_setup::Plan,
    computed: &'a placement::Placement,
    heap: &'a mut placement::InternalHeap<4>,
    dma: Option<&'a mut LinuxDma>,
    words: providers::FeatureWords,
    record: &'a mut providers::FeatureRecord,
    records: &'a [EngineRecord],
}

/// One field of the persistent state. Fields are reached one at a time
/// through the raw pointer, never through a reference to the whole struct:
/// a core routine that holds one field (the transport, the address space)
/// calls back into the provider, which touches other fields.
macro_rules! field {
    ($io:expr, $name:ident) => {
        // The storage outlives every `Parts`; the level runs on one thread
        // under the GPU's register lock, and no callback reaches the field
        // its caller holds.
        unsafe { &mut (*$io.parts.persist.as_ptr()).$name }
    };
}

/// Register, BAR2, heap-model and cross-object services of the level.
struct PmuIo<'a, 'b> {
    registers: &'a mut LockedGpuRegisters,
    parts: &'a mut Parts<'b>,
}

impl PmuIo<'_, '_> {
    fn unavailable<T>(&mut self, service: u32) -> Result<T, NvStatus> {
        let first = field!(self, service);
        if *first == 0 {
            *first = service;
        }
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn reg_read(&mut self, offset: u32) -> Result<u32, NvStatus> {
        RegisterIo::read32(self.registers, offset)
    }
    fn reg_write(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        RegisterIo::write32(self.registers, offset, value)
    }
    fn bar2_word(&mut self, offset: u32) -> Result<u32, NvStatus> {
        crate::bar2_io::read32(self.registers.pci_token(), offset)
    }
    fn bar2_store(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        crate::bar2_io::write32(self.registers.pci_token(), offset, value)
    }
    /// The original stores bytes; framebuffer memory holds the same bytes
    /// after whole-word stores, with the bytes outside the range read first.
    fn bar2_bytes(
        &mut self,
        offset: u32,
        count: usize,
        byte: impl FnMut(usize) -> u8,
    ) -> Result<(), NvStatus> {
        crate::bar2_io::store_bytes(self.registers.pci_token(), offset, count, byte)
    }
    fn bar2_read_bytes(&mut self, offset: u32, bytes: &mut [u8]) -> Result<(), NvStatus> {
        crate::bar2_io::load_bytes(self.registers.pci_token(), offset, bytes)
    }
    fn deadline(&self, microseconds: u32) -> u64 {
        let duration = if microseconds == 0 {
            self.parts.fixed.default_us
        } else {
            microseconds
        };
        self.within_budget(
            crate::clock::LinuxClock
                .monotonic_ns()
                .saturating_add(u64::from(duration) * 1000),
        )
    }
    /// A wait's deadline, cut at the budget of the starts while they run.
    fn within_budget(&self, deadline: u64) -> u64 {
        match unsafe { (*self.parts.persist.as_ptr()).budget } {
            Some(budget) => budget.clamp(deadline),
            None => deadline,
        }
    }
    /// Whether the starts may go on; logs the step that was not made.
    fn budget_left(&self, step: u32) -> bool {
        let spent = unsafe { (*self.parts.persist.as_ptr()).budget }
            .is_some_and(|budget| budget.spent(crate::clock::LinuxClock.monotonic_ns()));
        if spent {
            self.parts.notes.note(NOTE_BUDGET, step);
        }
        !spent
    }
    fn expired(deadline: u64) -> NvStatus {
        if crate::clock::LinuxClock.monotonic_ns() < deadline {
            NvStatus::OK
        } else {
            flcn::TIMEOUT
        }
    }
    /// _nv031478rm, as at level 5.
    fn section(&mut self) -> Result<(), NvStatus> {
        let gpu_cac = self.parts.fixed.gpu_cac;
        if gpu_cac > 0x1f
            && !constructed::section_uses_thread_state(constructed::section_gpu_count(
                gpu_cac, None,
            ))
        {
            return Ok(());
        }
        self.unavailable(SERVICE_DEVICE_TABLE)
    }
    /// BAR2 offset of a byte of the mapped surface.
    fn surface_at(&mut self, offset: u32, bytes: usize) -> Result<u32, NvStatus> {
        let fixed = self.parts.fixed;
        let base = field!(self, space).surface_offset().ok_or(NvStatus(0x40))?;
        if u64::from(offset) + bytes as u64 > fixed.surface_bytes {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(base + offset)
    }
    fn pass_gate(&self) -> pmu_level::PassGate {
        let fixed = self.parts.fixed;
        pmu_level::PassGate {
            gpu_915: fixed.flags.byte_915,
            gpu_917: fixed.flags.byte_917,
            gpu_918: fixed.word_918(),
            gpu_926: fixed.flags.byte_926,
            gpu_69e4: fixed.word_69e4,
        }
    }
    fn service_gate(&mut self) -> pmu_irq_service::Gate {
        let fixed = self.parts.fixed;
        pmu_irq_service::Gate {
            kernel_state: *field!(self, kernel_state),
            gpu_915: fixed.flags.byte_915,
            gpu_917: fixed.flags.byte_917,
            gpu_918: fixed.word_918(),
            gpu_926: fixed.flags.byte_926,
        }
    }
    /// A system-memory mapping into the PMU address space.
    fn map_system(
        &mut self,
        memory: Option<(Backing, DeviceMapping)>,
        bytes: u64,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let Some((_, mapping)) = memory else {
            return self.unavailable(SERVICE_SYSTEM_MEMORY);
        };
        let plan = self.parts.plan;
        field!(self, space).map_system(self, plan, mapping.address, bytes)
    }
    /// One mapping of the PMU address space removed (`_nv052612rm`).
    fn unmap(&mut self, va: Option<u64>, bit: u32) -> Result<(), NvStatus> {
        let Some(va) = va else {
            return Ok(());
        };
        let plan = self.parts.plan;
        let status = field!(self, space).unmap(self, plan, va)?;
        if status == NvStatus::OK {
            *field!(self, cleanup) |= bit;
            Ok(())
        } else {
            self.parts.notes.note(NOTE_MAP_STATUS, status.0);
            Err(status)
        }
    }
    /// The three steps of the class's Unload after its detach, in its order
    /// (`_nv052598rm`, `_nv052624rm`, `_nv052322rm`).
    fn unmap_step(&mut self, step: u32) -> Result<(), NvStatus> {
        match step {
            0 => {
                if field!(self, space).surface_offset().is_some() {
                    field!(self, space).surface_cpu_unmap(self)?;
                }
                let va = field!(self, surface_va).take();
                self.unmap(va, 1)
            }
            1 => {
                let va = field!(self, second_va).take();
                self.unmap(va, 2)
            }
            _ => {
                let va = field!(self, buffer_va).take();
                self.unmap(va, 4)
            }
        }
    }
    fn unmap_or_defer(&mut self, step: u32) -> Result<(), NvStatus> {
        if *field!(self, reset_pending) {
            *field!(self, deferred) |= 1 << step;
            return Ok(());
        }
        self.unmap_step(step)
    }
}

impl RegisterIo for PmuIo<'_, '_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.reg_read(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.reg_write(offset, value)
    }
}

impl gr_level::FuseDiagnostics for PmuIo<'_, '_> {
    fn jtag_asserted(&mut self) -> Result<(), NvStatus> {
        self.parts.notes.note(NOTE_DIAGNOSTIC, 0x8e);
        Ok(())
    }
}

impl bar2_setup::Io for PmuIo<'_, '_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.reg_read(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.reg_write(offset, value)
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.bar2_word(offset)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.bar2_store(offset, value)
    }
    /// The mapping is uncached, so stores are not buffered.
    fn write_combine_flush(&mut self) {}
    fn timeout_start(&mut self, _wait: bar2_setup::Wait) {
        *field!(self, deadline_ns) = self.deadline(0);
    }
    fn timeout_check(&mut self, _wait: bar2_setup::Wait) -> NvStatus {
        if Self::expired(*field!(self, deadline_ns)) == NvStatus::OK {
            NvStatus::OK
        } else {
            bar2_setup::TIMEOUT
        }
    }
    fn l2_invalidate_evict(&mut self, _flags: u32) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_LEVEL2_CACHE)
    }
}

impl pmu_bar2::Io for PmuIo<'_, '_> {
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        self.bar2_bytes(offset, bytes.len(), |index| bytes[index])
    }
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus> {
        self.bar2_bytes(offset, bytes as usize, |_| black_box(value))
    }
    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus> {
        self.bar2_store(offset, value as u32)?;
        self.bar2_store(offset + 4, (value >> 32) as u32)
    }
    /// From the heap model, after the requests of the ACR load were
    /// released: the original's order.
    fn allocate_level(&mut self) -> Result<Result<u64, NvStatus>, NvStatus> {
        let levels = field!(self, levels);
        let Some(slot) = levels.iter().position(Option::is_none) else {
            return self.unavailable(SERVICE_PAGE_LEVELS);
        };
        Ok(
            match self.parts.heap.allocate(placement::PAGE_LEVEL_REQUEST) {
                Ok(allocation) => {
                    levels[slot] = Some(allocation);
                    Ok(allocation.address)
                }
                Err(_) => Err(NvStatus(0x1a)),
            },
        )
    }
    fn release_level(&mut self, address: u64) -> Result<(), NvStatus> {
        for slot in field!(self, levels).iter_mut() {
            if let Some(allocation) = *slot {
                if allocation.address == address {
                    *slot = None;
                    return self
                        .parts
                        .heap
                        .release(allocation)
                        .map_err(|_| NvStatus::INVALID_ARGUMENT);
                }
            }
        }
        Err(NvStatus::INVALID_ARGUMENT)
    }
    /// `_nv052303rm` (core `pmu_ls_start::unbind`). The class's Unload
    /// cleared Falcon+3af before the mappings go.
    fn unbind(&mut self) -> Result<NvStatus, NvStatus> {
        let fixed = self.parts.fixed;
        let status = pmu_ls_start::unbind(
            self,
            &pmu_ls_start::UnbindInputs {
                gpu_917: fixed.flags.byte_917,
                gpu_918: fixed.word_918(),
                gpu_926: fixed.flags.byte_926,
                falcon_3af: false,
                mode: 1,
            },
        )?;
        self.parts.notes.note(NOTE_UNBIND, status.0);
        Ok(status)
    }
}

impl clock_gating::Services for PmuIo<'_, '_> {
    fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
        providers::feature_state(
            &mut self.parts.notes,
            &self.parts.words,
            self.parts.record,
            feature,
            descriptor,
        )
    }
    fn record_feature(
        &mut self,
        feature: u32,
        descriptor: u32,
        flag: bool,
    ) -> Result<(), NvStatus> {
        providers::record_feature(
            &mut self.parts.notes,
            self.parts.record,
            feature,
            descriptor,
            flag,
        )
    }
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn graphics_write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn child_slot_118(&mut self, _flag: bool) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn child_slot_178(&mut self, _offset: u32) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
}

impl flcn::Io for PmuIo<'_, '_> {
    type Timeout = u64;
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    fn timeout_reset(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn timeout_start(&mut self, microseconds: u32, _flags: u32) -> Result<u64, NvStatus> {
        Ok(self.deadline(microseconds))
    }
    fn timeout_check(&mut self, timeout: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        Ok(Self::expired(*timeout))
    }
    /// KernelFifo+1b8 over this GPU's engine records, as at level 5.
    fn fifo_lookup(
        &mut self,
        input_type: u32,
        input: u32,
        output_type: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        if input_type == constructed::INPUT_MMU_FAULT {
            return self.unavailable(SERVICE_FIFO_170);
        }
        constructed::kernel_fifo_slot_1b8(self.parts.records, 0, input_type, input, output_type)
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        self.section()
    }
    fn lsfm_manages_falcon(&mut self) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_FALCON)
    }
    fn vbios_slot_270(&mut self) -> Result<bool, NvStatus> {
        Ok(constructed::GV100_VBIOS_SLOT_270)
    }
    fn fuse_register_67c(&mut self) -> Result<u32, NvStatus> {
        self.unavailable(SERVICE_FALCON)
    }
    fn gpu_slot_3b8(&mut self) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_FALCON)
    }
}

impl ls::Io for PmuIo<'_, '_> {
    /// `_nv043191rm`: the region request once, then the bootstrap request
    /// (core `pmu_fbq`), with the gates of `_nv052461rm`.
    fn lsfm_request(&mut self, falcon: u32, flags: u32, word: u32) -> Result<NvStatus, NvStatus> {
        if word != 0 {
            return self.unavailable(SERVICE_REQUEST_WORD);
        }
        let fixed = self.parts.fixed;
        let gate = pmu_level::request_gate(&pmu_level::RequestGate {
            gpu_917: fixed.flags.byte_917,
            gpu_918: fixed.word_918(),
            gpu_926: fixed.flags.byte_926,
            gpu_c98: fixed.software.gpu_c98,
            gpu_d78: fixed.software.gpu_d78,
            // Set only by the halt handler, which ends the level's start.
            kernel_48: false,
        })?;
        let result = match gate {
            Some(status) => Ok(status),
            None => {
                let transport = field!(self, transport);
                transport.falcon_request(self, falcon, flags, REGION)
            }
        };
        self.parts
            .notes
            .note(NOTE_REQUEST + (falcon & 0xf), status_code(result));
        // The original logs a failed request and starts the Falcon all the
        // same. This level does not start a Falcon the PMU did not report
        // as bootstrapped: the failure ends the start as a provider failure.
        match result {
            Ok(NvStatus::OK) => Ok(NvStatus::OK),
            Ok(status) | Err(status) => Err(status),
        }
    }
    /// The command of the SEC2 unload needs the SEC2 queue transport, which
    /// is not reproduced. The original only logs a failed command and goes
    /// on to the reset; that path is taken.
    fn sec2_command(&mut self, _unit: u8, _size: u8) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::NOT_SUPPORTED)
    }
    fn yield_now(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl pmu_ls_start::Io for PmuIo<'_, '_> {
    type Timeout = u64;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.reg_read(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.reg_write(offset, value)
    }
    fn timeout_start(&mut self) -> Result<u64, NvStatus> {
        Ok(self.deadline(0))
    }
    fn timeout_check(&mut self, timeout: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        Ok(Self::expired(*timeout))
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        self.section()
    }
    fn feature_state(&mut self, feature: u32, engine: u32) -> Result<u32, NvStatus> {
        clock_gating::Services::feature_state(self, feature, engine)
    }
    fn record_feature(&mut self, feature: u32, engine: u32, on: bool) -> Result<(), NvStatus> {
        clock_gating::Services::record_feature(self, feature, engine, on)
    }
    /// OBJVBIOS+238 `_nv060173rm`: scratch register 0x1580 + 4 * index.
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus> {
        inputs::vbios_slot_238(self, argument)
    }
    /// `_nv003596rm` -> `_nv029092rm`: nothing without GPU+998, which the
    /// level refuses.
    fn gcx_slot_30(&mut self) -> Result<NvStatus, NvStatus> {
        pmu_level::gcx_child_slot_30(self.parts.fixed.software.gpu_998)
    }
    /// MemoryManager+358 selects the 4 KiB page size without an access
    /// (as `acr_load_bar2`).
    fn page_size(&mut self, _memory: pmu_ls_start::Memory) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    /// The surface: the first half of its mapping (`pmu_bar2`: the root
    /// directory); the rest follows the bind in `surface_store_address`. The
    /// two system-memory mappings are whole.
    fn address_space_map(
        &mut self,
        memory: pmu_ls_start::Memory,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let plan = self.parts.plan;
        let (result, slot, code) = match memory {
            pmu_ls_start::Memory::Surface => (
                field!(self, space).map_begin(self, plan)?,
                0,
                NOTE_SURFACE_VA,
            ),
            pmu_ls_start::Memory::Buffer => {
                let memory = *field!(self, buffer);
                (self.map_system(memory, BUFFER_BYTES)?, 1, NOTE_BUFFER_VA)
            }
            pmu_ls_start::Memory::Second => {
                let memory = *field!(self, second);
                (self.map_system(memory, SECOND_BYTES)?, 2, NOTE_SECOND_VA)
            }
        };
        match result {
            Ok(va) => {
                match slot {
                    0 => *field!(self, surface_va) = Some(va),
                    1 => *field!(self, buffer_va) = Some(va),
                    _ => *field!(self, second_va) = Some(va),
                }
                self.parts.notes.note(code, (va >> 12) as u32);
            }
            Err(status) => self.parts.notes.note(NOTE_MAP_STATUS, status.0),
        }
        Ok(result)
    }
    fn instance_block_init(&mut self) -> Result<NvStatus, NvStatus> {
        let plan = self.parts.plan;
        let space = field!(self, space);
        if let Some(root) = space.root() {
            self.parts.notes.note(NOTE_ROOT, (root >> 12) as u32);
        }
        space.instance_block_init(self, plan)
    }
    /// KernelBus+4a8 with argument 1 and `_nv039553rm`.
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        let plan = self.parts.plan;
        pmu_bar2::bus_flush(self, plan)
    }
    /// After the bind: the directories, page tables and entries of the
    /// surface's mapping, its CPU mapping and the store of its address. A
    /// mapping status other than zero is logged and reported as "not
    /// mapped" (the original returns that status from the Load).
    fn surface_store_address(&mut self, address: u64) -> Result<bool, NvStatus> {
        if address != self.parts.fixed.surface {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let plan = self.parts.plan;
        let status = field!(self, space).map_finish(self, plan)?;
        if status != NvStatus::OK {
            self.parts.notes.note(NOTE_MAP_STATUS, status.0);
            return Ok(false);
        }
        let offset = field!(self, space).surface_cpu_map(self, plan)?;
        self.parts.notes.note(NOTE_SURFACE_BAR2, offset);
        field!(self, space).surface_store_address(self)
    }
    fn clock_frequency_khz(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
        let software = &self.parts.fixed.software;
        let (gpu_90e, gpu_4de2) = (software.gpu_90e, software.gpu_4de2);
        let result = pmu_level::clock_domain_13_khz(self, gpu_90e, gpu_4de2)?;
        self.parts.notes.note(
            NOTE_CLOCK_KHZ,
            match result {
                Ok(value) => value,
                Err(status) => 0x8000_0000 | status.0,
            },
        );
        Ok(result)
    }
    fn fuse_slot_150(&mut self) -> Result<(NvStatus, bool), NvStatus> {
        let fixed = self.parts.fixed;
        let (status, byte) = pmu_level::fuse_slot_150(
            self,
            fixed.software.gpu_92b,
            fixed.gpu_4de4 & 0xff != 0,
            GV100_JTAG_108,
        )?;
        self.parts
            .notes
            .note(NOTE_FUSE_150, status.0 & 0xffff | u32::from(byte) << 16);
        Ok((status, byte))
    }
    /// The Falcon debug capture is not reproduced; no status depends on it.
    fn state_dump(&mut self) -> Result<(), NvStatus> {
        self.parts.notes.note(NOTE_DUMP, 1);
        Ok(())
    }
}

impl pmu_fbq::Io for PmuIo<'_, '_> {
    type Timeout = u64;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.reg_read(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.reg_write(offset, value)
    }
    fn surface_read(&mut self, offset: u32, out: &mut [u8]) -> Result<(), NvStatus> {
        let at = self.surface_at(offset, out.len())?;
        self.bar2_read_bytes(at, out)
    }
    fn surface_write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        let at = self.surface_at(offset, bytes.len())?;
        self.bar2_bytes(at, bytes.len(), |index| bytes[index])
    }
    /// One element: the header, the request and zeros, as the original's
    /// single copy of 0x800 bytes leaves it.
    fn surface_write_command(
        &mut self,
        offset: u32,
        header: &[u8; pmu_fbq::REQUEST_OFFSET as usize],
        request: &[u8],
    ) -> Result<(), NvStatus> {
        let element = pmu_fbq::COMMAND_ELEMENT as usize;
        let at = self.surface_at(offset, element)?;
        let used = header.len() + request.len();
        if used > element {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.bar2_bytes(at, element, |index| {
            if index < header.len() {
                header[index]
            } else if index < used {
                request[index - header.len()]
            } else {
                black_box(0)
            }
        })
    }
    /// KernelBus+4a8 with argument 3 (core `pmu_level::kernel_bus_flush`).
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        let fixed = self.parts.fixed;
        let gates = pmu_level::BusGates {
            gpu_915: fixed.flags.byte_915,
            gpu_917: fixed.flags.byte_917,
            gpu_918: fixed.word_918(),
            gpu_926: fixed.flags.byte_926,
            ..pmu_level::BusGates::running(true)
        };
        let flush = pmu_level::kernel_bus_flush(3, &gates);
        if flush.section {
            self.section()?;
        }
        if flush.fence {
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        }
        if flush.bar2_read {
            let plan = self.parts.plan;
            bar2_setup::flush_page_read(self, plan).map_err(|_| NvStatus(0xffff))?;
        }
        if flush.pramin_read {
            self.reg_read(pmu_level::PRAMIN)?;
        }
        Ok(())
    }
    fn timeout_start(&mut self) -> Result<u64, NvStatus> {
        Ok(self.deadline(0))
    }
    fn timeout_check(&mut self, timeout: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        Ok(Self::expired(*timeout))
    }
    /// The deciding part of a service pass (core `pmu_level`): BOOT0 and the
    /// PMC word.
    fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
        let gate = self.pass_gate();
        let mask = pmu_pmc_mask();
        pmu_level::interrupt_pass(self, &gate, mask)
    }
    /// No client engine exists on this path.
    fn init_done(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        self.section()
    }
    /// `_nv043198rm`: the three Falcons are registered with byte +3ac clear.
    fn falcon_lookup(&mut self, falcon: u32) -> Result<Option<bool>, NvStatus> {
        Ok(match falcon {
            pmu_fbq::FALCON_SEC2
            | pmu_fbq::FALCON_FECS
            | pmu_fbq::FALCON_GPCCS
            | wpr_blob::FALCON_NVDEC => Some(pmu_level::GV100_FALCON_3AC),
            _ => None,
        })
    }
    /// The statistics of `_nv052459rm` are not kept: their timer read is
    /// not provided, and nothing reads them.
    fn event_time(&mut self) -> Result<u32, NvStatus> {
        Ok(0)
    }
    /// Every event is logged and dropped, as the original drops a pair it
    /// has no function for. The functions it does have belong to engines
    /// that do not exist on this path.
    fn event(
        &mut self,
        handler: Option<&'static pmu_events::Handler>,
        message: &[u8; pmu_fbq::MESSAGE_ELEMENT as usize],
    ) -> Result<NvStatus, NvStatus> {
        let detach = (message[5], message[6]) == pmu_events::DETACHED;
        self.parts.notes.note(
            NOTE_EVENT,
            u32::from(message[5]) << 24
                | u32::from(message[6]) << 16
                | u32::from(message[1]) << 8
                | u32::from(handler.is_some())
                | u32::from(detach) << 1,
        );
        self.parts.notes.note(
            NOTE_EVENT_LENGTH,
            u32::from(u16::from_le_bytes([message[0xa], message[0xb]]))
                | u32::from(u16::from_le_bytes([message[0xc], message[0xd]])) << 16,
        );
        *field!(self, events) += 1;
        Ok(NvStatus::OK)
    }
    fn state_dump(&mut self, kind: u32) -> Result<(), NvStatus> {
        self.parts.notes.note(NOTE_DUMP, 0x100 | kind);
        Ok(())
    }
    /// The halt function `_nv052476rm` is not reproduced: the PMU halted,
    /// and the wait that saw it ends.
    fn halted(&mut self) -> Result<(), NvStatus> {
        let exci = self.registers.read32(0x0010_a0d0).unwrap_or(0);
        let dbg = self.registers.read32(0x0010_a094).unwrap_or(0);
        let _ = self.registers.write32(0x0010_a200, 0x0000_0e08);
        let pc = self.registers.read32(0x0010_a20c).unwrap_or(0);
        self.parts.notes.note(NOTE_DUMP, 0x200);
        self.parts.notes.note(NOTE_DUMP + 1, exci);
        self.parts.notes.note(NOTE_DUMP + 2, dbg);
        self.parts.notes.note(NOTE_DUMP + 3, pc);
        self.unavailable(SERVICE_HALT)
    }
}

impl pmu_level::MemoryIo for PmuIo<'_, '_> {
    type Timeout = u64;
    fn timeout_start(&mut self) -> Result<u64, NvStatus> {
        Ok(self.deadline(0))
    }
    fn timeout_check(&mut self, timeout: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        Ok(Self::expired(*timeout))
    }
    fn yield_now(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    /// `_nv043006rm` never acts on a GV100 (core `pmu_level::lpwr_043006_acts`).
    fn lpwr_043006(&mut self, _enable: bool) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

impl pmu_unload::Io for PmuIo<'_, '_> {
    /// `_nv044310rm(gpu, MemorySystem, 0)`; the Unload does not test its
    /// status.
    fn memory_system_quiesce(&mut self) -> Result<(), NvStatus> {
        let status = pmu_level::memory_system_044310(self, 0, true)?;
        self.parts.notes.note(NOTE_QUIESCE, status.0);
        Ok(())
    }
    /// `_nv052253rm` needs the services of the ACR unload (its halt request
    /// programs the flush page), which this provider does not hold: the
    /// level runs it right after the Unload returned, and the unmappings
    /// that follow it in the original wait for it.
    fn reset_after_failure(&mut self) -> Result<(), NvStatus> {
        *field!(self, reset_pending) = true;
        Ok(())
    }
    /// `_nv052598rm`: the surface's CPU mapping and its mapping in the PMU
    /// address space.
    fn surface_cpu_unmap(&mut self) -> Result<(), NvStatus> {
        self.unmap_or_defer(0)
    }
    /// `_nv052624rm`: the second surface (PMU+e88).
    fn surface_unmap(&mut self) -> Result<(), NvStatus> {
        self.unmap_or_defer(1)
    }
    /// `_nv052322rm`: the buffer.
    fn buffer_unmap(&mut self) -> Result<(), NvStatus> {
        self.unmap_or_defer(2)
    }
}

impl fecs_mailbox::SubmitIo for PmuIo<'_, '_> {
    type Unavailable = NvStatus;
    /// The Lpwr preparation of `_nv033685rm` is empty with a control word
    /// of zero (reports/gpu-graphics-fecs-start-validation.json).
    fn prepare_submit(&mut self, _raw_method: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl fecs_mailbox::WaitIo for PmuIo<'_, '_> {
    type Unavailable = NvStatus;
    fn reset_timeout(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    /// As at the lower levels: the interval on the Linux monotonic clock,
    /// without the thread-state timeout and the flags.
    fn start_timer(&mut self, window: fecs_mailbox::Window) -> Result<(), NvStatus> {
        let deadline = self.within_budget(
            crate::clock::LinuxClock
                .monotonic_ns()
                .saturating_add(u64::from(window.interval) * 1000),
        );
        *field!(self, fecs_deadline_ns) = deadline;
        Ok(())
    }
    fn check_timeout(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(Self::expired(*field!(self, fecs_deadline_ns)))
    }
    fn invalid_condition(
        &mut self,
        _side: fecs_mailbox::Side,
        operation: u32,
    ) -> Result<(), NvStatus> {
        self.parts
            .notes
            .note(NOTE_DIAGNOSTIC, 0x4000_0000 | operation);
        Ok(())
    }
    fn extra_work_033180(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn yield_049819(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn report_failure(
        &mut self,
        kind: fecs_mailbox::FailureKind,
        _tag: u32,
        index: u32,
        value: u32,
    ) -> Result<(), NvStatus> {
        let kind = match kind {
            fecs_mailbox::FailureKind::Timeout => 1,
            fecs_mailbox::FailureKind::Rejected => 2,
        };
        self.parts
            .notes
            .note(NOTE_FECS_FAILURE, kind << 24 | (index & 0xff) << 16);
        self.parts.notes.note(NOTE_FECS_FAILURE_VALUE, value);
        Ok(())
    }
}

impl fecs::Io for PmuIo<'_, '_> {
    /// Graphics+10e0 `_nv031609rm`: the FECS start, and when it returned
    /// zero the GPCCS start; the status of the last one called.
    fn start_falcons(&mut self) -> Result<NvStatus, NvStatus> {
        let environment = self.parts.fixed.environment();
        let falcon = field!(self, fecs);
        let started = ls::fecs_start(self, falcon, &environment, ls::FecsInputs::GV100);
        let status = self.falcon_status(started, NOTE_FECS_START)?;
        *field!(self, fecs_start) = Some(status.0);
        if status != NvStatus::OK {
            return Ok(status);
        }
        let falcon = field!(self, gpccs);
        let started = ls::gpccs_start(self, falcon, &environment);
        let status = self.falcon_status(started, NOTE_GPCCS_START)?;
        *field!(self, gpccs_start) = Some(status.0);
        Ok(status)
    }
    fn assertion(&mut self, line: u32) -> Result<(), NvStatus> {
        self.parts.notes.note(NOTE_DIAGNOSTIC, line);
        Ok(())
    }
    fn status_report(&mut self, status: NvStatus, line: u32) -> Result<(), NvStatus> {
        self.parts.notes.note(
            NOTE_DIAGNOSTIC,
            0x8000_0000 | line << 16 | status.0 & 0xffff,
        );
        Ok(())
    }
}

impl PmuIo<'_, '_> {
    /// Logs a Falcon routine's result; a refusal of the core is a provider
    /// failure of the caller.
    fn falcon_status(
        &mut self,
        result: Result<NvStatus, ls::Error>,
        code: u32,
    ) -> Result<NvStatus, NvStatus> {
        let result = match result {
            Ok(status) => Ok(status),
            Err(ls::Error::Provider(status)) => Err(status),
            Err(ls::Error::Unsupported(text)) => {
                self.parts.notes.note(NOTE_REFUSAL_TEXT, text_code(text));
                Err(NvStatus::NOT_SUPPORTED)
            }
        };
        self.parts.notes.note(code, status_code(result));
        result
    }
}

/// The PMC mask of the PMU's row of the interrupt table.
fn pmu_pmc_mask() -> u32 {
    let mut mask = 0;
    for row in &intr_table::FIXED_ROWS {
        if row.engine == PMU_ENGINE {
            mask = row.pmc;
        }
    }
    mask
}

/// A page-aligned coherent allocation (zeroed by the adapter) and its bus
/// address.
fn system_memory(dma: &mut LinuxDma, bytes: u64) -> Option<(Backing, DeviceMapping)> {
    let backing = dma.allocate(bytes, PAGE).ok()?;
    match dma.map(&backing) {
        Ok(mapping) => Some((backing, mapping)),
        Err(_) => {
            let _ = dma.release(&backing);
            None
        }
    }
}

fn system_release(dma: &mut LinuxDma, memory: (Backing, DeviceMapping)) -> bool {
    let unmapped = dma.unmap(&memory.0, &memory.1).is_ok();
    dma.release(&memory.0).is_ok() && unmapped
}

/// A loader record of the container, decoded into `scratch`.
#[inline(never)]
fn loader_record<'a>(
    pack: &Pack<'_>,
    descriptor: u32,
    scratch: &'a mut [u8],
    workspace: &mut Workspace,
) -> Option<&'a [u8]> {
    let record = pack.descriptor(descriptor)?;
    let bytes = record.header.decoded_size as usize;
    let output = scratch.get_mut(..bytes)?;
    firmware_unpack::unpack(
        record.header,
        record.stored,
        output,
        workspace,
        firmware_unpack::Limits {
            max_output: bytes,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .ok()?;
    Some(output)
}

/// What the level needs from the levels below, and its results.
pub(crate) struct Level<'a> {
    pub(crate) lease: &'a GpuLease,
    pub(crate) firmware: &'a Result<LoadedPack, firmware_pack::Error>,
    pub(crate) plan: &'a bar2_setup::Plan,
    pub(crate) computed: &'a placement::Placement,
    pub(crate) placed: Option<Placed>,
    /// The ACR level's result (load, this level, unload).
    pub(crate) acr: Option<Result<(), i32>>,
    /// This level's own result; `None` when the ACR level did not call it.
    pub(crate) result: Option<Result<(), i32>>,
    pub(crate) runtime_retirement: Option<RuntimeRetirement>,
    /// Graphics+15ab, once the level read it.
    pub(crate) skip_reset: Option<bool>,
    /// The Graphics level completed its StateUnload after a Falcon start.
    pub(crate) falcons_started: bool,
}

impl Between for Level<'_> {
    fn run(
        &mut self,
        guard: &mut LockedGpuRegisters,
        _records: &[EngineRecord],
        heap: &placement::InternalHeap<4>,
    ) {
        let mut inner = Inner {
            lease: self.lease,
            firmware: self.firmware,
            computed: self.computed,
            fixed: None,
            storage: None,
            result: None,
            runtime_retirement: None,
            falcons_started: false,
        };
        self.acr = Some(acr_bringup::run(
            self.lease,
            guard,
            self.firmware,
            self.plan,
            self.computed.comptag_store,
            *heap,
            self.placed,
            Some(&mut inner),
        ));
        self.result = inner.result;
        self.runtime_retirement = inner.runtime_retirement;
        self.falcons_started = inner.falcons_started;
        self.skip_reset = inner
            .fixed
            .as_ref()
            .and_then(|fixed| fixed.software.skip_reset.ok())
            .map(|value| value.is_some_and(|value| value != 0));
    }
}

impl Level<'_> {
    /// Graphics PostUnload `_nv033666rm` (core `gr_fecs_start::post_unload`),
    /// after the host unload: Graphics is disabled in PMC, which stops FECS
    /// and GPCCS whatever the level's PMC restore finds to restore. Only
    /// after a Falcon start.
    pub(crate) fn post_unload(&self, guard: &mut LockedGpuRegisters) {
        let (true, Some(skip)) = (self.falcons_started, self.skip_reset) else {
            return;
        };
        struct Post<'a>(&'a mut LockedGpuRegisters);
        impl RegisterIo for Post<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                RegisterIo::read32(self.0, offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                RegisterIo::write32(self.0, offset, value)
            }
        }
        impl fecs::PostUnloadIo for Post<'_> {
            fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
                unsafe { nv_rs_os_busy_us(microseconds) };
                Ok(())
            }
        }
        let notes = Notes(guard.pci_token());
        let status = fecs::post_unload(&mut Post(guard), skip);
        notes.note(NOTE_POST_UNLOAD, status_code(status));
    }
}

/// The part that runs inside the ACR level.
struct Inner<'a> {
    lease: &'a GpuLease,
    firmware: &'a Result<LoadedPack, firmware_pack::Error>,
    computed: &'a placement::Placement,
    fixed: Option<Fixed>,
    /// Storage of the `Persist`.
    storage: Option<Storage>,
    result: Option<Result<(), i32>>,
    runtime_retirement: Option<RuntimeRetirement>,
    falcons_started: bool,
}

impl Inner<'_> {
    fn refuse(&mut self, notes: &Notes, reason: u32) -> bool {
        notes.note(NOTE_REFUSAL, reason);
        notes.note(NOTE_STAGE, STAGE_REFUSED);
        self.result = Some(Err(-95));
        false
    }
}

/// The boot words of the PMU image and the OS word of the SEC2 image.
#[inline(never)]
fn image_words(prepared: &Prepared<'_>) -> Option<(pmu_level::BootWords, u32)> {
    let scratch = Storage::zeroed(RECORD_BYTES)?;
    // Exclusively owned and zeroed until the end of this function.
    let scratch = unsafe {
        core::slice::from_raw_parts_mut(scratch.pointer.cast::<u8>().as_ptr(), RECORD_BYTES)
    };
    // Called between the steps of the ACR level.
    let workspace = unsafe { prepared.workspace() };
    let boot = pmu_level::pmu_boot_words(prepared.pack, scratch, workspace)?;
    let record = loader_record(
        prepared.pack,
        wpr_blob::gv100::SEC2_LOADER,
        scratch,
        workspace,
    )?;
    Some((boot, ls::loader_os_word(record)?))
}

impl WhileLoaded for Inner<'_> {
    /// Every refusal of the level: nothing is written before it returns.
    #[inline(never)]
    fn prepare(
        &mut self,
        guard: &mut LockedGpuRegisters,
        prepared: &Prepared<'_>,
        composed: &wpr_blob::Composed,
    ) -> bool {
        let notes = Notes(guard.pci_token());
        let Ok(software) = software(self.lease, guard) else {
            return self.refuse(&notes, REFUSAL_SOFTWARE);
        };
        notes.note(
            NOTE_GPU_BYTES,
            u32::from(software.gpu_90c)
                | u32::from(software.gpu_916) << 1
                | u32::from(software.gpu_6d59) << 2
                | u32::from(software.gpu_998) << 3
                | u32::from(software.gpu_92b) << 4
                | u32::from(software.gpu_934) << 5
                | u32::from(software.gpu_90e) << 6
                | u32::from(software.gpu_4de2) << 7
                | u32::from(software.gpu_c98) << 8
                | u32::from(software.gpu_d78) << 9
                | (software.gpu_1e18 & 0xffff) << 16,
        );
        let flags = prepared.software.flags;
        let check = prepared.extra.check;
        let (Ok(size_keys), Ok(_)) = (software.size_keys, software.skip_reset) else {
            return self.refuse(&notes, REFUSAL_SOFTWARE);
        };
        if size_keys {
            return self.refuse(&notes, REFUSAL_REGISTRY_KEY);
        }
        // The request gates of `_nv052461rm` and the service gates: a GPU
        // that is attached and running. GPU+69e4 == 4 reorders the PMU Load.
        if check.word_69e4 == 4
            || software.gpu_998
            || software.gpu_92b
            || (software.gpu_d78 && !software.gpu_c98)
            || !flags.byte_915
            || flags.byte_917
            || flags.byte_918
            || flags.byte_919
            || flags.byte_926
            || !inputs::attached(check.word_908)
        {
            return self.refuse(&notes, REFUSAL_GPU_STATE);
        }
        if software.gpu_1e18 == 0 {
            return self.refuse(&notes, REFUSAL_TIMEOUT);
        }
        // Bits of the Falcons this level starts must be clear: with a bit
        // set the original leaves that Falcon to another start.
        let Some(lsfm_198) = prepared.lsfm_198 else {
            return self.refuse(&notes, REFUSAL_LSFM);
        };
        notes.note(NOTE_LSFM_MASK, lsfm_198);
        if lsfm_198 & (1 << ls::ID_SEC2 | 1 << ls::ID_FECS | 1 << ls::ID_GPCCS) != 0 {
            return self.refuse(&notes, REFUSAL_LSFM);
        }
        let Some((boot, sec2_os)) = image_words(prepared) else {
            return self.refuse(&notes, REFUSAL_IMAGE_RECORD);
        };
        notes.note(NOTE_PMU_BOOT_VECTOR, boot.boot_vector);
        notes.note(NOTE_PMU_OS, boot.os_version);
        notes.note(NOTE_SEC2_OS, sec2_os);
        if ls::sec2_boot_descriptor(prepared.region_image(), composed).is_none() {
            return self.refuse(&notes, REFUSAL_SEC2_DESCRIPTOR);
        }
        let surface_bytes = u64::from(pmu_surface_size::GV100_SUPER_SURFACE_BYTES);
        let placed = prepared.placed;
        if placed.pmu_surface.bytes < surface_bytes
            || surface_bytes.div_ceil(PAGE) * PAGE + 16 * PAGE > prepared.plan.bar2_mapping_bytes()
        {
            return self.refuse(&notes, REFUSAL_SURFACE);
        }
        let storage = Storage::zeroed(core::mem::size_of::<Persist>())
            .filter(|storage| storage.aligned_for::<Persist>());
        if storage.is_none() {
            return self.refuse(&notes, REFUSAL_STORAGE);
        }
        self.storage = storage;
        self.fixed = Some(Fixed {
            default_us: prepared.software.default_us,
            gpu_cac: prepared.software.gpu_cac,
            flags,
            word_908: check.word_908,
            word_69e4: check.word_69e4,
            gpu_91d: prepared.extra.gpu_91d,
            gpu_4de4: prepared.software.gpu_4de4,
            software,
            acr: ls::Acr {
                byte_37b: prepared.acr.byte_37b,
                byte_391: prepared.acr.byte_391,
            },
            lsfm_198,
            gpu_6d41: prepared.gpu_6d41,
            boot,
            sec2_os,
            instance: placed.pmu_instance.address,
            surface: placed.pmu_surface.address,
            surface_bytes,
        });
        true
    }

    #[inline(never)]
    fn run(
        &mut self,
        io: &mut AcrIo<'_>,
        prepared: &Prepared<'_>,
        composed: &wpr_blob::Composed,
        used: &wpr_blob::Gv100Inputs,
        falcon: &mut acr_unload::PmuFalcon,
    ) {
        let notes = Notes(io.registers.pci_token());
        let (Some(fixed), Some(storage)) = (self.fixed.as_ref(), self.storage.as_ref()) else {
            return;
        };
        let persist = storage.pointer.cast::<Persist>();
        let Some(descriptor) = ls::sec2_boot_descriptor(prepared.region_image(), composed) else {
            return;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let nvdec_wpr_addr = composed
            .clients
            .iter()
            .flatten()
            .find(|p| p.falcon_id == wpr_blob::FALCON_NVDEC)
            .map(|p| used.region_base + u64::from(p.placement.image_offset));
        #[cfg(nv_rs_edu_guest)]
        let _ = used;
        let mut steps = 0;
        let graphics;
        let unloaded;
        let runtime_hold;
        {
            let mut parts = Parts {
                notes: Notes(notes.0),
                persist,
                fixed,
                plan: prepared.plan,
                computed: self.computed,
                heap: &mut io.heap,
                dma: io.dma.as_mut(),
                words: io.words,
                record: &mut io.record,
                records: io.records,
            };
            let registers = &mut *io.registers;
            if init_locked(registers, &mut parts) {
                steps |= STEP_FILLS;
            }
            let mut start = Start {
                parts: &mut parts,
                descriptor,
                #[cfg(not(nv_rs_edu_guest))]
                firmware: self.firmware.as_ref().ok(),
                #[cfg(not(nv_rs_edu_guest))]
                nvdec_wpr_addr,
                steps,
                ran: false,
                runtime_result: Ok(()),
            };
            // Without the fills the PMU has no memory to start in: the
            // Graphics level still runs, as level 7 does.
            let mut level = gr_bringup::Level::new(self.lease, self.firmware, self.computed);
            level.while_loaded = Some(&mut start);
            graphics = gr_bringup::run(&mut level, registers, io.records);
            steps = start.steps;
            runtime_hold = start.runtime_result;
            self.falcons_started = start.ran;
            notes.note(
                NOTE_GRAPHICS,
                match graphics {
                    Ok(()) => 0,
                    Err(errno) => errno as u32,
                },
            );
            if graphics.is_ok() {
                steps |= STEP_GRAPHICS;
            }
            unloaded = pmu_unload_step(registers, &mut parts);
        }
        // What the class's Unload leaves of the PMU Falcon, for the
        // launcher of the ACR unload: bytes +3a7, +3aa and +3af clear.
        let state = unsafe { (*persist.as_ptr()).kernel_state };
        if unloaded.ran || unloaded.fallback {
            *falcon = acr_unload::PmuFalcon::default();
        }
        // Whether the PMU is known stopped: its Unload detached it, or the
        // reset sequence below returns 0.
        let mut pmu_stopped = unloaded.ran && unloaded.detached && !unloaded.reset;
        if unloaded.reset {
            // `_nv052253rm` with the ACR level's services, then the
            // unmappings that waited for it.
            let mut unload = core::mem::MaybeUninit::uninit();
            acr_bringup::unload_inputs(prepared, &mut unload);
            // Written completely by `unload_inputs`.
            let unload = unsafe { unload.assume_init_ref() };
            let status = acr_unload::pmu_reset_sequence(io, falcon, unload);
            pmu_stopped = status == Ok(NvStatus::OK);
            notes.note(
                NOTE_RESET,
                match status {
                    Ok(status) => status.0,
                    Err(_) => 0x8000_0000,
                },
            );
        }
        let cleaned = {
            let mut parts = Parts {
                notes: Notes(notes.0),
                persist,
                fixed,
                plan: prepared.plan,
                computed: self.computed,
                heap: &mut io.heap,
                dma: io.dma.as_mut(),
                words: io.words,
                record: &mut io.record,
                records: io.records,
            };
            cleanup(&mut *io.registers, &mut parts, pmu_stopped)
        };
        if unloaded.ran
            && unloaded.detached
            && !unloaded.reset
            && state == pmu_irq_service::STATE_NONE
        {
            steps |= STEP_PMU_UNLOAD;
        }
        if cleaned {
            steps |= STEP_CLEANUP;
        }
        let service = unsafe { (*persist.as_ptr()).service };
        if service != 0 {
            notes.note(NOTE_SERVICE, service);
        }
        notes.note(NOTE_STEPS, steps);
        notes.registers(io.registers, &AFTER_UNLOAD, NOTE_AFTER_UNLOAD);
        let (result, retirement) = level_status(steps, runtime_hold);
        self.result = Some(result);
        self.runtime_retirement = retirement;
        notes.note(NOTE_STAGE, if result.is_ok() { STAGE_COMPLETED } else { STAGE_FAILED });
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn apply_gv100_ce_pce2lce_setup<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    topo: &nv_rs_core::gpu::nvlink_gv100::Gv100PceLceTopoEntry,
    runtime_result: &mut Result<(), RuntimeHoldError>,
    delay_us: D,
) -> bool {
    if nv_rs_core::gpu::nvlink_gv100::reset_and_configure_gv100_ce_pce2lce(regs, topo, delay_us)
        .is_err()
    {
        *runtime_result = Err(RuntimeHoldError::Startup(-5));
        false
    } else {
        true
    }
}

fn level_status(
    steps: u32,
    runtime_hold: Result<(), RuntimeHoldError>,
) -> (Result<(), i32>, Option<RuntimeRetirement>) {
    match runtime_hold {
        Err(RuntimeHoldError::Startup(error)) => (Err(error), None),
        Err(RuntimeHoldError::Retirement(retirement)) => (retirement.startup.and(Err(retirement.error)), Some(retirement)),
        Ok(()) if steps == STEPS_ALL => (Ok(()), None),
        Ok(()) => (Err(-5), None),
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::{RuntimeHoldError, RuntimeRetirement, STEPS_ALL, level_status};
    use crate::adapter_start::bar1_diagnostic_status;

    #[test]
    fn runtime_retirement_failure_blocks_bar1_after_graphics_success() {
        assert!(matches!(level_status(STEPS_ALL, Ok(())), (Ok(()), None)));
        let error = -16;
        for (startup, expected) in [(Ok(()), Err(-16)), (Err(-19), Err(-19))] {
            let runtime_hold = Err(RuntimeHoldError::Retirement(RuntimeRetirement { startup, error, slot: 0 }));
            let (result, runtime_retirement) = level_status(STEPS_ALL, runtime_hold);

            assert_eq!(result, expected);
            assert_eq!(runtime_retirement.unwrap().error, error);
            assert_eq!(bar1_diagnostic_status(Ok(()), Err(runtime_retirement.unwrap().error)), Err(error));
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn ce_pce2lce_failure_records_runtime_startup_error() {
        use nv_rs_abi::NvStatus;
        use nv_rs_core::gpu::nvlink_gv100::GV100_PCE2LCE_TOPOLOGY_TABLE;
        use nv_rs_core::gpu::registers::RegisterIo;

        struct FailingRegs;
        impl RegisterIo for FailingRegs {
            fn read32(&mut self, _offset: u32) -> Result<u32, NvStatus> {
                Err(NvStatus::INVALID_ARGUMENT)
            }
            fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
                Err(NvStatus::INVALID_ARGUMENT)
            }
        }

        let mut runtime_result = Ok(());
        assert!(matches!(level_status(STEPS_ALL, runtime_result), (Ok(()), None)));
        let mut regs = FailingRegs;
        let ce_ready = super::apply_gv100_ce_pce2lce_setup(
            &mut regs,
            &GV100_PCE2LCE_TOPOLOGY_TABLE[4],
            &mut runtime_result,
            |_| {},
        );
        assert!(!ce_ready);
        assert!(matches!(runtime_result, Err(RuntimeHoldError::Startup(-5))));
        assert!(matches!(level_status(STEPS_ALL, runtime_result), (Err(-5), None)));
    }
}

/// PMU InitLocked as far as it touches the device (`_nv051858rm`): the
/// subcontext count the instance block will carry, the zero fills of the
/// instance block and of the surface, and the two system-memory
/// allocations. Made after the ACR load (the original makes them before).
#[inline(never)]
fn init_locked(registers: &mut LockedGpuRegisters, parts: &mut Parts<'_>) -> bool {
    let (persist, fixed, plan) = (parts.persist, parts.fixed, parts.plan);
    // Nothing reads the state before this.
    unsafe { Persist::initialise(persist.as_ptr(), 0) };
    let mut io = PmuIo { registers, parts };
    // #136 / #484: capture the GV100 VBIOS now, while the PMU is confirmed stopped/halted
    // (reading the PROM while a PMU is running halts it on its next command, VFIO VM).
    // Used when `v100_pmu_power=1` or automatically as fallback when baseboard INA3221 is
    // absent; dropped immediately after `runtime_ina3221_init` when not needed.
    #[cfg(not(nv_rs_edu_guest))]
    {
        let cpuctl = io.registers.read32(0x0010_a100).unwrap_or(0);
        let pmu_stopped = cpuctl == 0 || (cpuctl & 0x10) != 0;
        if unsafe { nv_rs_v100_pmu_power() } || pmu_stopped {
            let captured = pmu_vbios_capture(&mut io);
            // Stage 1: VBIOS capture failed (error code, see `pmu_vbios_capture`); 2 = not a
            // GV100, which is expected and not logged.
            if let Err(e) = captured.as_ref() {
                if *e != 2 {
                    let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
                    unsafe { nv_rs_pmu_power_log(gpu_id, 1, *e, 0, 0) };
                }
            }
            *field!(io, pmu_vbios) = captured.ok();
        }
    }
    // KernelFifo+170 (core `gr_fecs_start::subcontext_count`): the original
    // reads it once, before the FIFO load, and keeps the value.
    let subcontexts = match fecs::subcontext_count(&mut io, GV100_KFIFO_44D) {
        Ok(count) if count != 0 => count,
        _ => return false,
    };
    io.parts.notes.note(NOTE_SUBCONTEXTS, subcontexts);
    unsafe {
        (&raw mut (*persist.as_ptr()).space).write(pmu_bar2::Space::new(PAGE as u32, subcontexts))
    };
    let filled = field!(io, space).instance_block_zero(&mut io, plan, fixed.instance);
    io.parts.notes.note(
        NOTE_FILL_INSTANCE,
        status_code(filled.map(|()| NvStatus::OK)),
    );
    if filled.is_err() {
        return false;
    }
    let filled = field!(io, space).surface_zero(&mut io, plan, fixed.surface, fixed.surface_bytes);
    io.parts.notes.note(
        NOTE_FILL_SURFACE,
        status_code(filled.map(|()| NvStatus::OK)),
    );
    if filled.is_err() {
        return false;
    }
    let Some(dma) = io.parts.dma.as_deref_mut() else {
        return false;
    };
    let buffer = system_memory(dma, BUFFER_BYTES);
    let second = system_memory(dma, SECOND_BYTES);
    *field!(io, buffer) = buffer;
    *field!(io, second) = second;
    let (Some(buffer), Some(second)) = (buffer, second) else {
        return false;
    };
    io.parts
        .notes
        .note(NOTE_BUFFER_BUS, (buffer.1.address >> 12) as u32);
    io.parts
        .notes
        .note(NOTE_SECOND_BUS, (second.1.address >> 12) as u32);
    true
}

/// The part that runs inside the Graphics level, with Graphics loaded.
struct Start<'a, 'b> {
    parts: &'a mut Parts<'b>,
    descriptor: &'a [u8; ls::BOOT_DESCRIPTOR_BYTES],
    #[cfg(not(nv_rs_edu_guest))]
    firmware: Option<&'a LoadedPack>,
    #[cfg(not(nv_rs_edu_guest))]
    nvdec_wpr_addr: Option<u64>,
    steps: u32,
    /// A Falcon start was attempted.
    ran: bool,
    runtime_result: Result<(), RuntimeHoldError>,
}

#[cfg(not(nv_rs_edu_guest))]
const NVENC_UCODE_DESC: u32 = 0x114_acd0;
#[cfg(not(nv_rs_edu_guest))]
const NVENC_SEGMENTS_DESC: u32 = 0x114_ae08;

#[cfg(not(nv_rs_edu_guest))]
const fn nvenc_ucode_vram(vram_usable: u64) -> u64 {
    let (cursor, _, _) = crate::rmapi_engine::gv100_vram_window(vram_usable);
    cursor
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pramin_copy_bytes(regs: &mut LockedGpuRegisters, vram_phys: u64, src: &[u8]) {
    let saved = RegisterIo::read32(regs, 0x1700).unwrap_or(0);
    let mut off = 0usize;
    let mut cur_win = u32::MAX;
    while off < src.len() {
        let addr = vram_phys + off as u64;
        let win = (addr >> 16) as u32;
        if win != cur_win {
            let _ = RegisterIo::write32(regs, 0x1700, win);
            cur_win = win;
        }
        let b0 = src[off];
        let b1 = if off + 1 < src.len() { src[off + 1] } else { 0 };
        let b2 = if off + 2 < src.len() { src[off + 2] } else { 0 };
        let b3 = if off + 3 < src.len() { src[off + 3] } else { 0 };
        let w = u32::from_le_bytes([b0, b1, b2, b3]);
        let _ = RegisterIo::write32(regs, 0x70_0000 + ((addr & 0xffff) as u32), w);
        off += 4;
    }
    let _ = RegisterIo::write32(regs, 0x1700, saved);
    let _ = RegisterIo::write32(regs, 0x7_0000, 1);
    let _ = RegisterIo::read32(regs, 0x7_0000);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_nvdec_boot(io: &mut PmuIo<'_, '_>, nvdec_wpr_addr: u64) {
    let notes = Notes(io.registers.pci_token());
    let base = flcn::NVDEC_BASE; // 0x84000
                                 // Ensure NVDEC0 PMC enable bit (bit 15) is set and reset Falcon (slot_128) before LSFM.
    if let Ok(pmc) = RegisterIo::read32(io.registers, 0x200) {
        if pmc & (1 << 15) == 0 {
            let _ = RegisterIo::write32(io.registers, 0x200, pmc | (1 << 15));
            unsafe { nv_rs_os_busy_us(10) };
        }
    }
    if let Ok(rst) = RegisterIo::read32(io.registers, base + ls::ENGINE_RESET) {
        let _ = RegisterIo::write32(io.registers, base + ls::ENGINE_RESET, rst | 1);
        let _ = RegisterIo::write32(io.registers, base + ls::ENGINE_RESET, rst & !1);
    }
    for _ in 0..10_000 {
        let v = RegisterIo::read32(io.registers, base + flcn::DMACTL).unwrap_or(u32::MAX);
        if v == u32::MAX {
            return;
        }
        if v & 0x6 == 0 {
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    // `_nv028391rm` -> `_nv043191rm`: PMU LSFM bootstrap request for FALCON_NVDEC (id = 4).
    let lsfm_res = <PmuIo<'_, '_> as ls::Io>::lsfm_request(io, wpr_blob::FALCON_NVDEC, 0, 0);
    notes.note(0x5649_0001, status_code(lsfm_res));
    if lsfm_res != Ok(NvStatus::OK) {
        return;
    }
    unsafe { nv_rs_os_busy_us(1) };
    let _ = RegisterIo::write32(io.registers, base + ls::IRQMSET, 0xffd2);
    let _ = RegisterIo::write32(io.registers, base + ls::IRQDEST, 0xfff2);
    // `_nv028401rm` (LS segment-table start): wait DMATRFCMD not-full (bit 0 == 0),
    // program DMATRFBASE/BASE1 with WPR image phys, DMATRFMOFFS=0, DMATRFFBOFFS=0, start CPU.
    for _ in 0..10_000 {
        let v = RegisterIo::read32(io.registers, base + 0x118).unwrap_or(u32::MAX);
        if v == u32::MAX {
            return;
        }
        if v & 1 == 0 {
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    let _ = RegisterIo::write32(io.registers, base + 0x110, (nvdec_wpr_addr >> 8) as u32);
    let _ = RegisterIo::write32(
        io.registers,
        base + 0x128,
        ((nvdec_wpr_addr >> 40) & 0x1ff) as u32,
    );
    let _ = RegisterIo::write32(io.registers, base + 0x114, 0);
    let _ = RegisterIo::write32(io.registers, base + 0x11c, 0);
    let cpuctl = RegisterIo::read32(io.registers, base + flcn::CPUCTL).unwrap_or(0);
    let start_reg = if cpuctl & flcn::CPUCTL_ALIAS_EN != 0 {
        flcn::CPUCTL_ALIAS
    } else {
        flcn::CPUCTL
    };
    let _ = RegisterIo::write32(io.registers, base + start_reg, flcn::CPUCTL_STARTCPU);
    if let Ok(itfen) = RegisterIo::read32(io.registers, base + flcn::ITFEN) {
        let _ = RegisterIo::write32(io.registers, base + flcn::ITFEN, itfen | 3);
    }
    unsafe { nv_rs_os_busy_us(50) };
    let after = RegisterIo::read32(io.registers, base + flcn::CPUCTL).unwrap_or(0);
    notes.note(0x5649_0002, after);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_nvenc_boot_one(
    regs: &mut LockedGpuRegisters,
    base: u32,
    ucode_vram: u64,
    os_code_off: u32,
    os_code_size: u32,
    os_data_off: u32,
) -> u32 {
    // Pulse ENGINE_RESET (base + 0x3c0) and wait for IMEM/DMEM scrub completion (DMACTL bits 2:1).
    if let Ok(rst) = RegisterIo::read32(regs, base + ls::ENGINE_RESET) {
        let _ = RegisterIo::write32(regs, base + ls::ENGINE_RESET, rst | 1);
        let _ = RegisterIo::write32(regs, base + ls::ENGINE_RESET, rst & !1);
    }
    for _ in 0..10_000 {
        let v = RegisterIo::read32(regs, base + flcn::DMACTL).unwrap_or(u32::MAX);
        if v == u32::MAX {
            return u32::MAX;
        }
        if v & 0x6 == 0 {
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    // `_nv028747rm` + `_nv046360rm`: NVENC FBIF base is `base + 0x800` (not `base + 0x600`).
    // Set FBIF_CTL (+0x824) |= 0x80 (ALLOW_PHYS_NO_CTX), DMACTL (+0x10c) = 0, and
    // FBIF_TRANSCFG(6) (+0x818) = LOCAL_FB (0) | PHYSICAL (4).
    if let Ok(ctl) = RegisterIo::read32(regs, base + 0x824) {
        let _ = RegisterIo::write32(regs, base + 0x824, ctl | 0x80);
    }
    let _ = RegisterIo::write32(regs, base + flcn::DMACTL, 0);
    if let Ok(tc) = RegisterIo::read32(regs, base + 0x818) {
        let _ = RegisterIo::write32(regs, base + 0x818, (tc & !3) | 4);
    }
    // `_nv028400rm`: wait DMATRFCMD not-full, set DMATRFBASE/BASE1.
    for _ in 0..10_000 {
        let v = RegisterIo::read32(regs, base + 0x118).unwrap_or(u32::MAX);
        if v == u32::MAX {
            return u32::MAX;
        }
        if v & 1 == 0 {
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    let _ = RegisterIo::write32(regs, base + 0x110, (ucode_vram >> 8) as u32);
    let _ = RegisterIo::write32(regs, base + 0x128, ((ucode_vram >> 40) & 0x1ff) as u32);
    // Transfer OS DMEM (256 bytes, ctx=6, DMEM -> 0x6600).
    let _ = RegisterIo::write32(regs, base + 0x114, 0);
    let _ = RegisterIo::write32(regs, base + 0x11c, os_data_off);
    let _ = RegisterIo::write32(regs, base + 0x118, 0x6600);
    for _ in 0..10_000 {
        let v = RegisterIo::read32(regs, base + 0x118).unwrap_or(u32::MAX);
        if v == u32::MAX {
            return u32::MAX;
        }
        if v & 2 != 0 {
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    // Transfer OS IMEM in 256-byte chunks (ctx=6, IMEM -> 0x6610).
    let aligned_code = (os_code_size + 0xff) & !0xff;
    let mut off = 0u32;
    while off < aligned_code {
        let _ = RegisterIo::write32(regs, base + 0x114, off);
        let _ = RegisterIo::write32(regs, base + 0x11c, os_code_off.wrapping_add(off));
        let _ = RegisterIo::write32(regs, base + 0x118, 0x6610);
        for _ in 0..10_000 {
            let v = RegisterIo::read32(regs, base + 0x118).unwrap_or(u32::MAX);
            if v == u32::MAX {
                return u32::MAX;
            }
            if v & 2 != 0 {
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        off += 0x100;
    }
    let _ = RegisterIo::write32(regs, base + ls::IRQMSET, 0xfff2);
    let _ = RegisterIo::write32(regs, base + ls::IRQDEST, 0xfff2);
    let _ = RegisterIo::write32(regs, base + 0x104, 0); // BOOTVEC = 0
    let cpuctl = RegisterIo::read32(regs, base + flcn::CPUCTL).unwrap_or(0);
    let start_reg = if cpuctl & flcn::CPUCTL_ALIAS_EN != 0 {
        flcn::CPUCTL_ALIAS
    } else {
        flcn::CPUCTL
    };
    let _ = RegisterIo::write32(regs, base + start_reg, flcn::CPUCTL_STARTCPU);
    if let Ok(itfen) = RegisterIo::read32(regs, base + flcn::ITFEN) {
        let _ = RegisterIo::write32(regs, base + flcn::ITFEN, itfen | 3);
    }
    unsafe { nv_rs_os_busy_us(50) };
    RegisterIo::read32(regs, base + flcn::CPUCTL).unwrap_or(0)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_nvlink_boot(regs: &mut LockedGpuRegisters, firmware: &LoadedPack) -> bool {
    use nv_rs_core::gpu::nvlink_gv100;
    if !unsafe { nv_rs_nvlink_enabled() } {
        return false;
    }
    if !nvlink_gv100::has_nvlink_ioctrl(regs) {
        return false;
    }
    let Ok(pack) = firmware.pack() else {
        return false;
    };
    let (Some(hdr_rec), Some(img_rec)) = (
        pack.descriptor(nvlink_gv100::MINION_HEADER_DESC),
        pack.descriptor(nvlink_gv100::MINION_UCODE_DESC),
    ) else {
        return false;
    };
    let Some(ws_store) =
        Storage::zeroed(core::mem::size_of::<Workspace>()).filter(|s| s.aligned_for::<Workspace>())
    else {
        return false;
    };
    let workspace = unsafe { &mut *ws_store.pointer.cast::<Workspace>().as_ptr() };
    let hdr_len = hdr_rec.header.decoded_size as usize;
    let img_len = img_rec.header.decoded_size as usize;
    let Some(hdr_store) = Storage::zeroed(hdr_len.max(64)) else {
        return false;
    };
    let hdr_buf = unsafe {
        core::slice::from_raw_parts_mut(hdr_store.pointer.cast::<u8>().as_ptr(), hdr_len)
    };
    if firmware_unpack::unpack(
        hdr_rec.header,
        hdr_rec.stored,
        hdr_buf,
        workspace,
        firmware_unpack::Limits {
            max_output: hdr_len,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .is_err()
        || hdr_len < 44
    {
        return false;
    }
    let Some(img_store) = Storage::zeroed(img_len.max(4096)) else {
        return false;
    };
    let img_buf = unsafe {
        core::slice::from_raw_parts_mut(img_store.pointer.cast::<u8>().as_ptr(), img_len)
    };
    if firmware_unpack::unpack(
        img_rec.header,
        img_rec.stored,
        img_buf,
        workspace,
        firmware_unpack::Limits {
            max_output: img_len,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .is_err()
    {
        return false;
    }
    let rep = nvlink_gv100::boot_minion_and_init_links(regs, hdr_buf, img_buf, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    let gpu_id = unsafe { nv_rs_pci_gpu_id(regs.pci_token()) };
    unsafe {
        nv_rs_nvlink_boot_log(
            gpu_id,
            rep.minion_booted,
            rep.minion_status,
            u32::from(rep.dlcmd_ok_mask),
            u32::from(rep.safe_mask),
            rep.diag_cmd0_pll,
            rep.diag_cmd0_phy,
        );
    }
    rep.minion_booted
}

#[cfg(not(nv_rs_edu_guest))]
const NVENC_FALCON_BASES: [u32; 3] = [0x1c_8000, 0x1c_c000, 0x1d_0000];

#[cfg(not(nv_rs_edu_guest))]
fn video_engine_present(records: &[EngineRecord], descriptor: u32) -> bool {
    records
        .iter()
        .any(|record| record.descriptor() == descriptor)
}

#[cfg(not(nv_rs_edu_guest))]
fn runtime_video_mask(records: &[EngineRecord]) -> u32 {
    use nv_rs_core::gpu::video_falcon::VideoEngine;
    const NVENC: u32 = nv_rs_core::rmapi::channel::ENGDESC_NVENC;
    [
        (flcn::NVDEC_ENGINE, VideoEngine::Nvdec0),
        (NVENC, VideoEngine::Nvenc0),
        (NVENC | 1, VideoEngine::Nvenc1),
        (NVENC | 2, VideoEngine::Nvenc2),
    ]
    .into_iter()
    .filter(|(descriptor, _)| video_engine_present(records, *descriptor))
    .fold(VideoEngine::Sec2.bit(), |mask, (_, engine)| mask | engine.bit())
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_nvenc_boot_all(
    regs: &mut LockedGpuRegisters,
    firmware: &LoadedPack,
    vram_usable: u64,
    records: &[EngineRecord],
) {
    let nvenc = nv_rs_core::rmapi::channel::ENGDESC_NVENC;
    let present = core::array::from_fn::<_, 3, _>(|index| {
        video_engine_present(records, nvenc | index as u32)
    });
    if !present.contains(&true) {
        return;
    }
    let notes = Notes(regs.pci_token());
    let Ok(pack) = firmware.pack() else {
        return;
    };
    let (Some(seg_rec), Some(img_rec)) = (
        pack.descriptor(NVENC_SEGMENTS_DESC),
        pack.descriptor(NVENC_UCODE_DESC),
    ) else {
        notes.note(0x5649_000f, 1);
        return;
    };
    let Some(ws_store) =
        Storage::zeroed(core::mem::size_of::<Workspace>()).filter(|s| s.aligned_for::<Workspace>())
    else {
        return;
    };
    let workspace = unsafe { &mut *ws_store.pointer.cast::<Workspace>().as_ptr() };
    let seg_len = seg_rec.header.decoded_size as usize;
    let img_len = img_rec.header.decoded_size as usize;
    let Some(seg_store) = Storage::zeroed(seg_len.max(64)) else {
        return;
    };
    let seg_buf = unsafe {
        core::slice::from_raw_parts_mut(seg_store.pointer.cast::<u8>().as_ptr(), seg_len)
    };
    if firmware_unpack::unpack(
        seg_rec.header,
        seg_rec.stored,
        seg_buf,
        workspace,
        firmware_unpack::Limits {
            max_output: seg_len,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .is_err()
        || seg_len < 16
    {
        notes.note(0x5649_000f, 2);
        return;
    }
    let word = |at: usize| {
        u32::from_le_bytes([
            seg_buf[at],
            seg_buf[at + 1],
            seg_buf[at + 2],
            seg_buf[at + 3],
        ])
    };
    let os_code_off = word(0);
    let os_code_size = word(4);
    let os_data_off = word(8);
    drop(seg_store);

    let Some(img_store) = Storage::zeroed(img_len.max(4096)) else {
        return;
    };
    let img_buf = unsafe {
        core::slice::from_raw_parts_mut(img_store.pointer.cast::<u8>().as_ptr(), img_len)
    };
    if firmware_unpack::unpack(
        img_rec.header,
        img_rec.stored,
        img_buf,
        workspace,
        firmware_unpack::Limits {
            max_output: img_len,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .is_err()
    {
        notes.note(0x5649_000f, 3);
        return;
    }
    let ucode_vram = nvenc_ucode_vram(vram_usable);
    pramin_copy_bytes(regs, ucode_vram, img_buf);
    drop(img_store);
    drop(ws_store);

    for (idx, (base, present)) in NVENC_FALCON_BASES.into_iter().zip(present).enumerate() {
        if !present {
            continue;
        }
        let cpuctl = runtime_nvenc_boot_one(
            regs,
            base,
            ucode_vram,
            os_code_off,
            os_code_size,
            os_data_off,
        );
        notes.note(0x5649_0010 + idx as u32, cpuctl);
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_video_unload(regs: &mut LockedGpuRegisters, records: &[EngineRecord]) {
    let nvenc = nv_rs_core::rmapi::channel::ENGDESC_NVENC;
    let encoders = NVENC_FALCON_BASES
        .into_iter()
        .enumerate()
        .rev()
        .map(|(index, base)| (nvenc | index as u32, base));
    for (descriptor, base) in encoders.chain([(
        nv_rs_core::gpu::nvdec_hs_run::NVDEC_ENGINE,
        flcn::NVDEC_BASE,
    )]) {
        if !video_engine_present(records, descriptor) {
            continue;
        }
        let _ = RegisterIo::write32(regs, base + 0x14, 0xffff_ffff); // IRQMCLR
        if let Ok(itfen) = RegisterIo::read32(regs, base + flcn::ITFEN) {
            let _ = RegisterIo::write32(regs, base + flcn::ITFEN, itfen & !3);
        }
        if let Ok(rst) = RegisterIo::read32(regs, base + ls::ENGINE_RESET) {
            let _ = RegisterIo::write32(regs, base + ls::ENGINE_RESET, rst | 1);
            let _ = RegisterIo::write32(regs, base + ls::ENGINE_RESET, rst & !1);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct RegsGoldenIo<'a>(&'a mut LockedGpuRegisters);

#[cfg(not(nv_rs_edu_guest))]
impl nv_rs_core::gpu::gr_golden::Io for RegsGoldenIo<'_> {
    fn read32(&mut self, offset: u32) -> u32 {
        RegisterIo::read32(self.0, offset).unwrap_or(0)
    }
    fn write32(&mut self, offset: u32, value: u32) {
        let _ = RegisterIo::write32(self.0, offset, value);
    }
    fn delay_us(&mut self, microseconds: u32) {
        unsafe { nv_rs_os_busy_us(microseconds) };
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_gr_reset_and_reload(
    regs: &mut LockedGpuRegisters,
    parts: &mut Parts<'_>,
    loaded: &gr_bringup::Loaded<'_>,
    reload: &mut gr_bringup::GrReloadState<'_>,
) -> bool {
    if !reload.reset_and_reload(regs) {
        return false;
    }
    let mut reset_io = PmuIo {
        registers: regs,
        parts,
    };
    *field!(reset_io, fecs) = ls::LsFalcon::gv100_fecs();
    *field!(reset_io, gpccs) = ls::LsFalcon::gv100_gpccs();
    *field!(reset_io, sizes) = fecs::State::new(fecs::GV100_BUFFERS);
    *field!(reset_io, budget) = Some(level_guard::Budget::start(
        crate::clock::LinuxClock.monotonic_ns(),
        reset_io.parts.fixed.default_us,
    ));
    let fecs_ok = fecs_discover(&mut reset_io, loaded);
    *field!(reset_io, budget) = None;
    // Clear PFIFO TRIGGER_MMU_FAULT (0x2a30) before running FECS golden init.
    let _ = RegisterIo::write32(reset_io.registers, 0x2a30, 0);
    if fecs_ok {
        let mut golden_io = RegsGoldenIo(reset_io.registers);
        if let Some((scratch_inst, global_cbs)) = crate::rmapi_engine::golden_reset_params() {
            let out = nv_rs_core::gpu::gr_golden::create_golden_diag(
                &mut golden_io,
                scratch_inst,
                &loaded.golden,
                &global_cbs,
            );
            let pci = reset_io.registers.pci_token();
            Notes(pci).note(0x474f_0011, out.status.0);
            Notes(pci).note(0x474f_0012, out.step);
        }
    }
    let _ = RegisterIo::write32(reset_io.registers, 0x40_0100, 0xffff_ffff);
    if let Ok(ctl) = RegisterIo::read32(reset_io.registers, 0x40_0500) {
        let _ = RegisterIo::write32(reset_io.registers, 0x40_0500, ctl | 1);
    }
    fecs_ok
}

impl gr_bringup::WhileLoaded for Start<'_, '_> {
    #[inline(never)]
    fn run(
        &mut self,
        guard: &mut LockedGpuRegisters,
        loaded: &gr_bringup::Loaded<'_>,
        reload: &mut gr_bringup::GrReloadState<'_>,
    ) {
        if self.steps & STEP_FILLS == 0 {
            return;
        }
        let notes = Notes(guard.pci_token());
        let mut io = PmuIo {
            registers: guard,
            parts: self.parts,
        };
        // (Review note N2.) The starts are optional: together they get
        // `Budget::INTERVALS` default intervals of wall-clock time. Every
        // wait they start ends at that point at the latest, and a start
        // that would begin after it is not made. The teardown that follows
        // is not under the budget: each of its waits keeps its own interval.
        *field!(io, budget) = Some(level_guard::Budget::start(
            crate::clock::LinuxClock.monotonic_ns(),
            io.parts.fixed.default_us,
        ));
        // A SEC2 start that was begun counts as a started SEC2 for the
        // teardown, whatever it returned: the CPU may run although the
        // started byte (Falcon+582) was never stored.
        let mut sec2_attempted = false;
        if pmu_load(&mut io) {
            self.steps |= STEP_PMU_LOAD;
            if io.budget_left(STEP_INIT) && wait_init(&mut io) {
                self.steps |= STEP_INIT;
                self.ran = true;
                if io.budget_left(STEP_SEC2) {
                    sec2_attempted = true;
                    if sec2_start(&mut io, self.descriptor) {
                        self.steps |= STEP_SEC2;
                        if io.budget_left(STEP_FECS) && fecs_discover(&mut io, loaded) {
                            self.steps |= STEP_FECS;
                            #[cfg(not(nv_rs_edu_guest))]
                            if unsafe { nv_rs_runtime_engines() } {
                                run_runtime_engines(
                                    &mut io,
                                    self.nvdec_wpr_addr,
                                    self.firmware,
                                    loaded,
                                    reload,
                                    &mut self.runtime_result,
                                );
                            }
                        }
                    }
                }
                drain(&mut io);
            }
        }
        *field!(io, budget) = None;
        notes.registers(io.registers, &READBACK, NOTE_READBACK);
        // OBJSEC2 Unload precedes Graphics StateUnload in the original's
        // unload order (SEC2 is loaded after Graphics).
        if field!(io, sec2).started() || sec2_attempted {
            if sec2_unload(&mut io) {
                self.steps |= STEP_SEC2_UNLOAD;
            }
        } else {
            self.steps |= STEP_SEC2_UNLOAD;
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn run_runtime_engines(
    io: &mut PmuIo<'_, '_>,
    nvdec_wpr_addr: Option<u64>,
    firmware: Option<&LoadedPack>,
    loaded: &gr_bringup::Loaded<'_>,
    reload: &mut gr_bringup::GrReloadState<'_>,
    runtime_result: &mut Result<(), crate::bar1_bringup::RuntimeHoldError>,
) {
                                if let Some(nvdec_wpr_addr) = nvdec_wpr_addr {
                                    runtime_nvdec_boot(io, nvdec_wpr_addr);
                                }
                                let mut nvlink_ready = false;
                                if let Some(firmware) = firmware {
                                    runtime_nvenc_boot_all(
                                        io.registers,
                                        firmware,
                                        io.parts.computed.usable,
                                        io.parts.records,
                                    );
                                    nvlink_ready = runtime_nvlink_boot(io.registers, firmware);
                                }
                                let main_ctx_size = u64::from(field!(io, sizes).sizes[0]);
                                let plan = io.parts.plan;
                                let computed = io.parts.computed;
                                let default_us = io.parts.fixed.default_us;
                                let parts_ptr: *mut Parts<'_> = io.parts;
                                let mut on_gr_reset = |regs: &mut LockedGpuRegisters| {
                                    runtime_gr_reset_and_reload(
                                        regs,
                                        unsafe { &mut *parts_ptr },
                                        loaded,
                                        reload,
                                    )
                                };
                                // 1) Initialize GV100 hardware PMU idle counters (GR + FB/LTC).
                                pmu_pmgr::init_hw_idle_counters(io.registers);

                                // If a probe-time fuse read failed transiently while a verified
                                // GV100 recovery record waited for this die, claim it now.
                                io.registers.try_claim_retained_gv100_recovery();

                                // 2) Probe live hardware board power via GV100 PMGR HW I2C INA3221
                                //    (scan active pull-up ports 0 & 2, 7-bit addrs 0x40..=0x43) and
                                //    upload VFE + PMGR BOARDOBJGRP tables (`runtime_pmu_power_bringup`)
                                //    BEFORE `RM_PMU_UNIT_VOLT` so PMU prerequisites load in stock order
                                //    (`VFE -> PMGR -> VOLT`, `#543`, `#353`).
                                let ina3221_loc = runtime_ina3221_init(io.registers);
                                #[cfg(nv_rs_edu_guest)]
                                let vbios_vf: Option<
                                    nv_rs_core::gpu::gv100_pmu_tables::Gv100VbiosVfProfile,
                                > = None;
                                #[cfg(not(nv_rs_edu_guest))]
                                let vbios_vf = publish_vbios_limits_and_vf(io);

                                // 3) RM_PMU_UNIT_VOLT (0x0e) Level-3 HS dynamic V/F scaling
                                //    (enabled by default via `v100_pmu_volt=1` using each card's
                                //    own VBIOS V/F profile, or explicit `v100_p0_volt_uv`). Run
                                //    VOLT startup BEFORE optional PMGR table upload/polling so a
                                //    PMGR timeout cannot poison VOLT's shared FBQ transport. If
                                //    PMU VOLT load or the mandatory pre-SET `VOLT_RAIL`
                                //    `GET_STATUS` gate fails, falls back safely to the boot-rail
                                //    GPC cap (`1290 MHz` / `172`) so all silicon bins stay stable.
                                let boot_volt_cap = {
                                    let pwm0 = io
                                        .registers
                                        .read32(nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_0)
                                        .unwrap_or(u32::MAX);
                                    let pwm1 = io
                                        .registers
                                        .read32(nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_1)
                                        .unwrap_or(u32::MAX);
                                    nv_rs_core::gpu::gv100_p0_boost::boot_volt_max_gpc_ndiv_for_pwm(
                                        pwm0, pwm1,
                                    )
                                };
                                let override_uv = unsafe { nv_rs_v100_p0_volt_uv() };
                                let auto_volt_enabled = unsafe { nv_rs_v100_pmu_volt() };
                                let (req_gpc, startup_volt_uv) = compute_startup_gpc_and_volt(
                                    io.registers.pci_token(),
                                    vbios_vf,
                                    override_uv,
                                    auto_volt_enabled,
                                    boot_volt_cap,
                                );
                                // Snapshot hardware P0 baseline (clocks + boot `VID0_PWM_1` 0x43)
                                // BEFORE PMU VOLT modifies `VID0_PWM_1` so teardown restores the
                                // true boot rail and `restore_gv100_p0` matches it cleanly.
                                let retained_p0 = io.registers.retained_gv100_p0();
                                let mut p0_state = RuntimeP0State {
                                    baseline: retained_p0.or_else(|| {
                                        nv_rs_core::gpu::gv100_p0_boost::snapshot_gv100_p0_baseline(
                                            io.registers,
                                        )
                                    }),
                                    touched: retained_p0.is_some(),
                                    boost_dirty: retained_p0.is_some(),
                                    pending_pmu_volt: io.registers.retained_gv100_pmu_volt(),
                                    pmu_volt_loaded: false,
                                    restore: None,
                                    clamp_notice:
                                        nv_rs_core::gpu::gv100_p0_boost::P0GpcClampNotice::new(),
                                };
                                let (volt_raised, live_volt_uv) =
                                    runtime_startup_pmu_volt_and_pmgr(
                                        io,
                                        startup_volt_uv,
                                        ina3221_loc.is_some(),
                                        &mut p0_state,
                                    );
                                // Gate the initial boost above `boot_volt_cap` on the verified
                                // live voltage meeting `req_gpc`'s full V/F requirement, matching
                                // the slow retune path so a lower voltage override cannot admit
                                // an unsupported high NDIV at startup.
                                let startup_volt_supports_req =
                                    rail_supports_ndiv(volt_raised, live_volt_uv, req_gpc);
                                let mut p0_boost_khz = None;
                                let gpc_step = runtime_startup_p0_boost(
                                    io.registers,
                                    req_gpc,
                                    startup_volt_supports_req,
                                    boot_volt_cap,
                                    &mut p0_state,
                                    &mut p0_boost_khz,
                                );
                                if gpc_step.report_clamp {
                                    log_p0_gpc_clamp(
                                        io.registers.pci_token(),
                                        req_gpc,
                                        gpc_step.notice_ndiv(
                                            p0_state.restore.as_ref().map(|st| st.cur_gpc_ndiv),
                                        ),
                                    );
                                }
                                if let Some((gpc_from_khz, gpc_to_khz, xbar_to_khz)) = p0_boost_khz
                                {
                                    unsafe {
                                        nv_rs_p0_boost_log(gpc_from_khz, gpc_to_khz, xbar_to_khz);
                                    }
                                }
                                let xve_id = io.registers.read32(0x0008_8000).unwrap_or(0);
                                runtime_init_tick_aux(
                                    io,
                                    ina3221_loc,
                                    vbios_vf,
                                    xve_id,
                                    gpc_step.applied,
                                    live_volt_uv,
                                );
                                // SAFETY: `Persist.tick_aux` was initialized by
                                // `runtime_init_tick_aux` above and is accessed exclusively
                                // through `tick_aux` for the remainder of `run_runtime_engines`.
                                let tick_aux: &mut TickAux =
                                    unsafe { (*io.parts.persist.as_ptr()).tick_aux.assume_init_mut() };
                                let mut on_tick = |regs: &mut LockedGpuRegisters| {
                                    let this_gpu_id = unsafe { nv_rs_pci_gpu_id(regs.pci_token()) };
                                    let (gpc_lock, cur_lock_epoch) =
                                        crate::rmapi_node::gpu_locked_gpc_clocks(this_gpu_id);
                                    let lock_changed =
                                        cur_lock_epoch != tick_aux.last_clock_lock_epoch;
                                    if lock_changed {
                                        tick_aux.last_clock_lock_epoch = cur_lock_epoch;
                                    }
                                    let is_1hz_tick = tick_aux.slow_tick_div == 0;
                                    tick_aux.slow_tick_div = (tick_aux.slow_tick_div + 1) % 5;
                                    let target_pl_mw =
                                        crate::rmapi_node::gpu_power_limit_mw(this_gpu_id);
                                    let reported_pl_mw =
                                        crate::rmapi_node::gpu_reported_power_cap_mw(
                                            this_gpu_id,
                                            [0x140, 0, 0],
                                            xve_id,
                                        );
                                    let effective_pl_mw = if target_pl_mw != 0 {
                                        target_pl_mw
                                    } else {
                                        reported_pl_mw
                                    };
                                    if is_1hz_tick || lock_changed {
                                    // Live sysfs & voltage-cap P0 retuning: only run while the
                                    // idle governor is Active so a LowPower idle GPU (555 MHz /
                                    // NDIV 74) is never woken or ramped by a derated PWM cap or
                                    // deferred sysfs/nvidia-smi request; any changed request is
                                    // picked up on the first Active tick after activity resumes.
                                    let new_gpc = if tick_aux.idle_gov.mode()
                                        == pmu_pmgr::IdlePstateMode::Active
                                    {
                                        let (vbios_vmin, vbios_vmax) = vbios_vf_volt_bounds(vbios_vf);
                                        // An explicit `CAP_SYS_ADMIN` RMAPI clock-lock floor above
                                        // `AUTO_OPEN_LOOP_MAX_GPC_NDIV` (e.g. `nvidia-smi -lgc
                                        // 1425,1425` or `1530,1530`) acts as an explicit root
                                        // opt-in (matching `v100_p0_gpc_ndiv=190`/`204`), while
                                        // ranges with floor <= `AUTO_OPEN_LOOP_MAX_GPC_NDIV` (e.g.
                                        // `1290,1530`) preserve the automatic open-loop ceiling.
                                        // All targets remain bounded below by live V/F rail
                                        // voltage, thermal tier, and `-pl`.
                                        let raw_new_req_gpc = gpc_lock.clamp_active_ndiv(
                                            effective_v100_p0_gpc_ndiv(regs.pci_token(), vbios_vf),
                                        );
                                        let new_req_gpc = if volt_raised && p0_state.pmu_volt_loaded {
                                            cap_ndiv_for_pmu_volt_ceiling(
                                                raw_new_req_gpc,
                                                override_uv,
                                                vbios_vmax,
                                                boot_volt_cap,
                                            )
                                            .min(tick_aux.wake_fallback_cap)
                                        } else {
                                            raw_new_req_gpc.min(tick_aux.wake_fallback_cap)
                                        };
                                        let pl_capping = effective_pl_mw != 0
                                            && tick_aux.applied_gpc_ndiv < tick_aux.last_target_gpc;
                                        if pl_capping
                                            && new_req_gpc == tick_aux.last_req_gpc
                                            && !p0_state.boost_dirty
                                        {
                                            tick_aux.last_target_gpc
                                        } else {
                                        tick_aux.last_req_gpc = new_req_gpc;
                                        let boost_active = p0_state.restore.is_some();
                                        let tick_volt_cap = {
                                            let pwm0 = regs
                                                .read32(nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_0)
                                                .unwrap_or(u32::MAX);
                                            let pwm1 = regs
                                                .read32(nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_1)
                                                .unwrap_or(u32::MAX);
                                            nv_rs_core::gpu::gv100_p0_boost::boot_volt_max_gpc_ndiv_for_pwm(
                                                pwm0, pwm1,
                                            )
                                            .min(boot_volt_cap)
                                        };
                                        let mut retune_khz = None;
                                        let mut retune_saved = None;
                                        let mut retune_failed = false;
                                        // Never write above the active board-power governor cap or
                                        // saved software thermal tier ceiling on a direct retune
                                        // (e.g. a lock-floor raise while `-pl` / TDP capping or
                                        // Warm/Hot thermal throttling is active): keep `new_req_gpc`
                                        // separately so the governor/thermal loops recover once
                                        // power and thermal headroom allow.
                                        let immediate_cap = active_safety_ndiv_cap(
                                            effective_pl_mw,
                                            tick_aux.power_cap_gov.closed_loop_cap(),
                                            p0_state.restore.as_ref(),
                                        );
                                        let safety_capped_up = new_req_gpc > immediate_cap;
                                        let immediate_req_gpc = if safety_capped_up {
                                            immediate_cap
                                        } else {
                                            new_req_gpc
                                        };
                                        // Gate clocks above the boot-voltage clamp on the rail
                                        // actually applied now, not solely the startup flag, so
                                        // a sysfs write after a power-cap voltage downstep cannot
                                        // apply a clock above what the live rail supports.
                                        let live_volt_supports_req = rail_supports_ndiv(
                                            volt_raised,
                                            tick_aux.live_volt_uv,
                                            immediate_req_gpc,
                                        );
                                        let gpc_step = p0_state.clamp_notice.retune_with_cap_dirty(
                                            immediate_req_gpc,
                                            live_volt_supports_req,
                                            tick_volt_cap,
                                            tick_aux.applied_gpc_ndiv,
                                            boost_active,
                                            p0_state.boost_dirty,
                                            |ndiv| {
                                                if !regs.reserve_gv100_recovery_slot() {
                                                    return None;
                                                }
                                                if p0_state.baseline.is_none() {
                                                    p0_state.baseline = regs.retained_gv100_p0().or_else(|| {
                                                        nv_rs_core::gpu::gv100_p0_boost::snapshot_gv100_p0_baseline(
                                                            regs,
                                                        )
                                                    });
                                                }
                                                if p0_state.baseline.is_none() {
                                                    retune_failed = true;
                                                    if !p0_state.touched && p0_state.pending_pmu_volt.is_none() {
                                                        regs.release_clean_gv100_recovery_slot();
                                                    }
                                                    return None;
                                                }
                                                // Apply the live V/F voltage prerequisite before
                                                // any clock increase on PMU-managed hardware.
                                                #[cfg(not(nv_rs_edu_guest))]
                                                if volt_raised
                                                    && p0_state.pmu_volt_loaded
                                                    && ndiv > tick_aux.applied_gpc_ndiv
                                                {
                                                    let ok = runtime_pmu_volt_ensure_for_ndiv(
                                                        regs,
                                                        parts_ptr,
                                                        (u64::from(vbios_vmin) << 32)
                                                            | u64::from(vbios_vmax),
                                                        (u64::from(override_uv) << 32)
                                                            | u64::from(ndiv),
                                                        &mut p0_state.pending_pmu_volt,
                                                        &mut tick_aux.live_volt_uv,
                                                    );
                                                    if !ok {
                                                        retune_failed = true;
                                                        return None;
                                                    }
                                                }
                                                let was_p0_touched = p0_state.touched;
                                                p0_state.touched = true;
                                                match nv_rs_core::gpu::gv100_p0_boost::boost_gv100_p0(
                                                    regs,
                                                    ndiv,
                                                    |us| unsafe { nv_rs_os_busy_us(us) },
                                                ) {
                                                    nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::Boosted {
                                                        saved,
                                                        gpc_from_khz,
                                                        gpc_to_khz,
                                                        xbar_to_khz,
                                                    } => {
                                                        let eff = saved.cur_gpc_ndiv;
                                                        retune_saved = Some(saved);
                                                        retune_khz = Some((
                                                            gpc_from_khz,
                                                            gpc_to_khz,
                                                            xbar_to_khz,
                                                        ));
                                                        Some(eff)
                                                    }
                                                    nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::Disabled
                                                    | nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::NotGv100(_)
                                                    | nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::InvalidTarget(_) => {
                                                        retune_failed = true;
                                                        if !was_p0_touched
                                                            && p0_state.pending_pmu_volt.is_none()
                                                        {
                                                            p0_state.touched = false;
                                                            regs.release_clean_gv100_recovery_slot();
                                                        }
                                                        None
                                                    }
                                                    nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::NafllNotReady(_) => {
                                                        retune_failed = true;
                                                        None
                                                    }
                                                }
                                            },
                                        );
                                        if gpc_step.retuned {
                                            tick_aux.applied_gpc_ndiv = gpc_step.applied;
                                            p0_state.boost_dirty = false;
                                            if let Some(ref mut st) = p0_state.restore {
                                                st.max_gpc_ndiv = gpc_step.applied;
                                                st.cur_gpc_ndiv = gpc_step.applied;
                                                if let Some(saved) = retune_saved {
                                                    st.cur_vid_duty = saved.cur_vid_duty;
                                                }
                                            } else if let Some(saved) = retune_saved {
                                                p0_state.restore = Some(match p0_state.baseline {
                                                    Some(base) => saved.with_baseline(base),
                                                    None => saved,
                                                });
                                            }
                                        } else if retune_failed {
                                            p0_state.boost_dirty = true;
                                            if let Some(ref mut st) = p0_state.restore {
                                                st.sync_after_failed_boost(regs);
                                            }
                                        }
                                        // Only after the write succeeded, or when the active
                                        // boost already sits at the cap: never before (#367).
                                        // A skipped write names the live clock, which a hot
                                        // thermal tick may have lowered below the cap.
                                        if gpc_step.report_clamp {
                                            log_p0_gpc_clamp(
                                                regs.pci_token(),
                                                immediate_req_gpc,
                                                gpc_step.notice_ndiv(
                                                    p0_state.restore.as_ref().map(|st| st.cur_gpc_ndiv),
                                                ),
                                            );
                                        }
                                        if let Some((gpc_from_khz, gpc_to_khz, xbar_to_khz)) =
                                            retune_khz
                                        {
                                            unsafe {
                                                nv_rs_p0_boost_log(
                                                    gpc_from_khz,
                                                    gpc_to_khz,
                                                    xbar_to_khz,
                                                );
                                            }
                                        }
                                        if safety_capped_up
                                            || (volt_raised
                                                && p0_state.pmu_volt_loaded
                                                && !live_volt_supports_req)
                                        {
                                            // Keep the board-power / thermal-tier / live-voltage
                                            // safety clamp on the immediate retune above, but
                                            // preserve the configured target so the governor and
                                            // thermal loops can ramp up once headroom allows.
                                            new_req_gpc
                                        } else if gpc_step.retuned {
                                            gpc_step.applied
                                        } else {
                                            gpc_step.target
                                        }
                                        }
                                    } else {
                                        tick_aux.last_target_gpc
                                    };
                                    tick_aux.last_target_gpc = new_gpc;
                                    // Peek hardware idle counters WITHOUT resetting them yet so
                                    // the HBM pre-write check observes every busy cycle from the
                                    // previous 1 Hz boundary straight through the PLL write with
                                    // no read-to-reset blind window; reset right after the HBM step.
                                    let (hw_idle_sample, hw_util) = if is_1hz_tick {
                                        let sample = pmu_pmgr::peek_hw_idle_counters(regs);
                                        let u = sample.map(|s| (s.gpu_pct, s.mem_pct));
                                        tick_aux.last_hw_util = u;
                                        (sample, u)
                                    } else {
                                        (None, tick_aux.last_hw_util)
                                    };
                                    let cur_activity_epoch =
                                        crate::rmapi_node::gpu_activity_epoch(this_gpu_id);
                                    let activity_seen =
                                        cur_activity_epoch != tick_aux.last_activity_epoch;
                                    tick_aux.last_activity_epoch = cur_activity_epoch;
                                    if is_1hz_tick {
                                    let hbm_activity_seen =
                                        cur_activity_epoch != tick_aux.last_hbm_activity_epoch;
                                    tick_aux.last_hbm_activity_epoch = cur_activity_epoch;
                                    // Poll live BAR0 GV100 FBPA DRAM ECC counters; any new DRAM
                                    // SBE/DBE queues adaptive HBM2 stability backoff.
                                    let (ecc_sbe, ecc_dbe) = poll_and_publish_ecc(regs);
                                    if ecc_dbe > tick_aux.prev_ecc_dbe {
                                        let delta_dbe = ecc_dbe - tick_aux.prev_ecc_dbe;
                                        tick_aux.prev_ecc_dbe = ecc_dbe;
                                        tick_aux.prev_ecc_sbe = tick_aux.prev_ecc_sbe.max(ecc_sbe);
                                        unsafe {
                                            nv_rs_ecc_dbe_xid_log(
                                                this_gpu_id,
                                                delta_dbe,
                                                ecc_dbe,
                                                ecc_sbe,
                                                u32::from(tick_aux.hbm_session.backoff.active_ndiv),
                                            );
                                        }
                                        crate::rmapi_node::signal_hbm_instability(
                                            this_gpu_id,
                                            nv_rs_core::gpu::hbm_clock::HbmBackoffReason::EccDbe,
                                        );
                                    } else if ecc_sbe > tick_aux.prev_ecc_sbe {
                                        tick_aux.prev_ecc_sbe = ecc_sbe;
                                        crate::rmapi_node::signal_hbm_instability(
                                            this_gpu_id,
                                            nv_rs_core::gpu::hbm_clock::HbmBackoffReason::EccSbe,
                                        );
                                    }
                                    // Adaptive HBM2 auto-backoff on genuine memory-subsystem instability
                                    // (FBPA DRAM ECC SBE/DBE, ECC poison Xid, CE scrub timeout) plus
                                    // bidirectional live sysfs tuning — including explicit re-application
                                    // of the same NDIV value after a backoff (#260).
                                    //
                                    // Never write `HBMPLL_COEFF_MC` (`0x98BC98`) while GR or FB/HBM
                                    // is active: queue changes and apply them on the first strictly
                                    // quiescent 1 Hz tick, re-checking activity epoch, `PGRAPH_STATUS`,
                                    // and raw PMU busy counters right before the coefficient write.
                                    let cur_epoch =
                                        crate::rmapi_node::hbm_instability_epoch(this_gpu_id);
                                    let pci_token = regs.pci_token();
                                    let cur_hbm_snap = effective_v100_hbm_ndiv(pci_token);
                                    let user_wrote_hbm = tick_aux.hbm_write_tracker.observe(cur_hbm_snap);
                                    if user_wrote_hbm {
                                        let _ = tick_aux
                                            .hbm_deferred
                                            .record_user_write(cur_hbm_snap.ndiv, &mut tick_aux.hbm_session);
                                    } else {
                                        tick_aux
                                            .hbm_deferred
                                            .record_user_request(cur_hbm_snap.ndiv, &mut tick_aux.hbm_session);
                                    }
                                    if cur_epoch != tick_aux.seen_instability_epoch {
                                        tick_aux.seen_instability_epoch = cur_epoch;
                                        let reasons =
                                            crate::rmapi_node::take_hbm_instability_reasons(
                                                this_gpu_id,
                                            );
                                        tick_aux
                                            .hbm_deferred
                                            .record_instability(&mut tick_aux.hbm_session, reasons);
                                    }
                                    let hbm_quiescent =
                                        nv_rs_core::gpu::hbm_clock::is_gv100_engines_idle(
                                            regs,
                                            hw_idle_sample,
                                            hbm_activity_seen,
                                        );
                                    if !hbm_quiescent {
                                        tick_aux.hbm_deferred.observe_busy_tick();
                                    }
                                    let active_quiesce = !hbm_quiescent
                                        && tick_aux
                                            .hbm_deferred
                                            .needs_active_quiesce(&tick_aux.hbm_session);
                                    let inherited_clock_unknown =
                                        crate::rmapi_node::hbm_clock_unknown(this_gpu_id);
                                    if inherited_clock_unknown
                                        && !tick_aux.hbm_session.is_clock_verified(true)
                                    {
                                        let _ = tick_aux.hbm_session.resurvey_inherited_unknown(regs);
                                    }
                                    let clock_verified =
                                        tick_aux.hbm_session.is_clock_verified(inherited_clock_unknown);
                                    crate::rmapi_node::set_hbm_clock_unknown(
                                        this_gpu_id,
                                        !clock_verified,
                                    );
                                    // Retry any previously unconfirmed PFIFO scheduler restore
                                    // or unknown-clock guard (including one inherited from a
                                    // prior runtime teardown) under `nv_rs_rmapi_node_trylock`
                                    // once the HBM clock is verified.
                                    if crate::rmapi_node::hbm_sched_held_mask(this_gpu_id) != 0
                                        && clock_verified
                                        && unsafe { nv_rs_rmapi_node_trylock() } != 0
                                    {
                                        restore_hbm_pfifo_sched(regs, pci_token, this_gpu_id, 1);
                                        unsafe { nv_rs_rmapi_node_unlock() };
                                    }
                                    // Hold RMAPI admission (`nv_rs_rmapi_node_trylock`) and pause
                                    // all 16 GV100 runlists in `NV_PFIFO_SCHED_DISABLE` (`0x2630`)
                                    // across the survey + PLL write + lock + readback window so
                                    // neither RMAPI work nor direct userspace doorbells can start
                                    // VRAM traffic while `HBMPLL_COEFF_MC` is being reprogrammed.
                                    // If a step leaves the PLL in `ClockUnknown`, keep both
                                    // HBM-added bits (`sched_pause_mask`) and the full runlist
                                    // guard (`sched_guard_mask`) recorded in retained per-GPU
                                    // state until a subsequent quiesced rollback verifies the clock.
                                    let can_start_hw_step =
                                        crate::rmapi_node::hbm_sched_held_mask(this_gpu_id) == 0
                                            || tick_aux.hbm_session.state
                                                == nv_rs_core::gpu::hbm_clock::HbmSessionState::ClockUnknown;
                                    let deferred_out = if tick_aux
                                        .hbm_deferred
                                        .has_pending_hw_step(&tick_aux.hbm_session)
                                    {
                                        if can_start_hw_step
                                            && (hbm_quiescent || active_quiesce)
                                            && crate::rmapi_node::reserve_hbm_instability_slot(
                                                this_gpu_id,
                                            )
                                            && unsafe { nv_rs_rmapi_node_trylock() } != 0
                                        {
                                            let existing_owned =
                                                crate::rmapi_node::hbm_sched_pause_mask(
                                                    this_gpu_id,
                                                );
                                            let saved_sched = regs
                                                .read32(0x2630)
                                                .ok()
                                                .filter(|&v| {
                                                    !nv_rs_core::gpu::bar0_poll::is_pri_fault_word(
                                                        v,
                                                    )
                                                });
                                            let paused = if let Some(prev) = saved_sched {
                                                let added_bits =
                                                    GV100_HBM_PAUSE_SCHED_MASK & !prev;
                                                let pause_val = prev | added_bits;
                                                if nv_rs_core::gpu::bar0_poll::is_pri_fault_word(
                                                    pause_val,
                                                ) {
                                                    false
                                                } else if added_bits == 0 {
                                                    crate::rmapi_node::set_hbm_sched_guard_mask(
                                                        this_gpu_id,
                                                        GV100_HBM_PAUSE_SCHED_MASK,
                                                    );
                                                    true
                                                } else if regs.write32(0x2630, pause_val).is_ok() {
                                                    crate::rmapi_node::set_hbm_sched_pause_mask(
                                                        this_gpu_id,
                                                        existing_owned | added_bits,
                                                    );
                                                    crate::rmapi_node::set_hbm_sched_guard_mask(
                                                        this_gpu_id,
                                                        GV100_HBM_PAUSE_SCHED_MASK,
                                                    );
                                                    regs.read32(0x2630) == Ok(pause_val)
                                                } else {
                                                    false
                                                }
                                            } else {
                                                false
                                            };
                                            let drained = if paused && active_quiesce {
                                                // Under sustained load (#1538), wait with PFIFO
                                                // runlists paused for in-flight GR work to drain
                                                // (up to 250 ms on urgent DBE, 50 ms on SBE), then
                                                // reset PMU idle counters so `is_gv100_pre_write_quiescent`
                                                // verifies silence before touching the HBM PLL.
                                                let max_polls: u32 =
                                                    if tick_aux.hbm_deferred.dbe_urgent {
                                                        2500
                                                    } else {
                                                        500
                                                    };
                                                let mut ok = false;
                                                for _ in 0..max_polls {
                                                    let Ok(st) = regs.read32(
                                                        nv_rs_core::gpu::ctxsw_dump::NV_PGRAPH_STATUS,
                                                    ) else {
                                                        break;
                                                    };
                                                    if st == u32::MAX {
                                                        break;
                                                    }
                                                    if st == 0 {
                                                        ok = true;
                                                        break;
                                                    }
                                                    unsafe { nv_rs_os_busy_us(100) };
                                                }
                                                if ok {
                                                    pmu_pmgr::reset_hw_idle_counters(regs);
                                                    unsafe { nv_rs_os_busy_us(100) };
                                                }
                                                ok
                                            } else {
                                                paused
                                            };
                                            let out = if drained {
                                                tick_aux.hbm_deferred.poll_and_apply_quiesced(
                                                    &mut tick_aux.hbm_session,
                                                    regs,
                                                    true,
                                                    |io, phase| {
                                                        if matches!(
                                                            phase,
                                                            nv_rs_core::gpu::hbm_clock::HbmWritePhase::Target
                                                        ) && (crate::rmapi_node::hbm_instability_epoch(
                                                            this_gpu_id,
                                                        ) != cur_epoch
                                                            || effective_v100_hbm_ndiv(pci_token)
                                                                != cur_hbm_snap)
                                                        {
                                                            return false;
                                                        }
                                                        crate::rmapi_node::gpu_activity_epoch(
                                                            this_gpu_id,
                                                        ) == cur_activity_epoch
                                                            && nv_rs_core::gpu::hbm_clock::is_gv100_pre_write_quiescent(io)
                                                    },
                                                    |us| unsafe { nv_rs_os_busy_us(us) },
                                                )
                                            } else {
                                                None
                                            };
                                            let clock_unknown = !tick_aux.hbm_session
                                                .is_clock_verified(inherited_clock_unknown);
                                            crate::rmapi_node::set_hbm_clock_unknown(
                                                this_gpu_id,
                                                clock_unknown,
                                            );
                                            if !clock_unknown {
                                                restore_hbm_pfifo_sched(
                                                    regs,
                                                    pci_token,
                                                    this_gpu_id,
                                                    1,
                                                );
                                            }
                                            unsafe { nv_rs_rmapi_node_unlock() };
                                            out
                                        } else {
                                            None
                                        }
                                    } else {
                                        tick_aux.hbm_deferred.poll_and_apply_quiesced(
                                            &mut tick_aux.hbm_session,
                                            regs,
                                            false,
                                            |_, _| false,
                                            |us| unsafe { nv_rs_os_busy_us(us) },
                                        )
                                    };
                                    if hw_idle_sample.is_some() {
                                        pmu_pmgr::reset_hw_idle_counters(regs);
                                    }
                                    tick_aux.live_mclk_khz = tick_aux.hbm_session.current_khz;
                                    // A live step that did not end in a verified new clock, and a
                                    // sysfs write dropped by a write-inhibited session, are logged
                                    // instead of vanishing (#399).
                                    if let Some(out) = deferred_out {
                                        if out.write_inhibited_user_write {
                                            log_hbm_outcome(
                                                &tick_aux.hbm_session,
                                                nv_rs_core::gpu::hbm_clock::HbmOutcome::WriteInhibited,
                                                out.requested_ndiv,
                                            );
                                        } else if let nv_rs_core::gpu::hbm_clock::HbmUnlockStatus::Unlocked {
                                            from,
                                            to,
                                            lock_us,
                                        } = out.status
                                        {
                                            unsafe {
                                                if out.backoff_reason_mask != 0 {
                                                    nv_rs_hbm_clock_backoff_log(
                                                        from.khz(),
                                                        to.khz(),
                                                        u32::from(from.ndiv()),
                                                        u32::from(to.ndiv()),
                                                        lock_us,
                                                        out.backoff_reason_mask,
                                                    );
                                                } else {
                                                    nv_rs_hbm_clock_log(
                                                        from.khz(),
                                                        to.khz(),
                                                        u32::from(from.ndiv()),
                                                        u32::from(to.ndiv()),
                                                        lock_us,
                                                    );
                                                }
                                            }
                                        } else {
                                            log_hbm_outcome(
                                                &tick_aux.hbm_session,
                                                tick_aux.hbm_session.outcome(out.status),
                                                out.requested_ndiv,
                                            );
                                        }
                                    }
                                    }
                                    // Built-in headless idle P-state governor (#169/#397): step
                                    // GPC (and LOGIC rail when PMU VOLT is active) down to P8
                                    // low-power idle (`300 MHz / 650 mV` w/ V/F, or `555 MHz`
                                    // boot-rail) after `idle_pstate_delay_s` of 0% utilization
                                    // and wake immediately on hardware utilization or RM activity.
                                    let util_pct = hw_util.map(|(g, _)| g).unwrap_or(100);
                                    let vf_active = volt_raised && p0_state.pmu_volt_loaded;
                                    let (_, idle_vbios_vmax) = vbios_vf_volt_bounds(vbios_vf);
                                    let base_idle_ndiv = pmu_pmgr::idle_gpc_ndiv_for_khz_with_vf(
                                        unsafe { nv_rs_idle_pstate_gpc_khz() },
                                        vf_active,
                                    );
                                    let idle_ndiv =
                                        gpc_lock.clamp_idle_ndiv(base_idle_ndiv, vf_active);
                                    let wake_cap = active_safety_ndiv_cap(
                                        effective_pl_mw,
                                        tick_aux.power_cap_gov.closed_loop_cap(),
                                        p0_state.restore.as_ref(),
                                    );
                                    let active_ndiv_target = gpc_lock.clamp_active_ndiv(
                                        tick_aux.applied_gpc_ndiv.max(
                                            nv_rs_core::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV,
                                        ),
                                    );
                                    let active_ndiv_raw = active_ndiv_target.min(wake_cap);
                                    let active_ndiv = if vf_active {
                                        cap_ndiv_for_pmu_volt_ceiling(
                                            active_ndiv_raw,
                                            override_uv,
                                            idle_vbios_vmax,
                                            boot_volt_cap,
                                        )
                                        .min(tick_aux.wake_fallback_cap)
                                    } else {
                                        nv_rs_core::gpu::gv100_p0_boost::clamp_p0_gpc_ndiv_for_volt_cap(
                                            active_ndiv_raw,
                                            false,
                                            boot_volt_cap,
                                        )
                                        .0
                                        .min(tick_aux.wake_fallback_cap)
                                    };
                                    let idle_enabled = unsafe { nv_rs_idle_pstate() }
                                        && !gpc_lock.prevent_low_power_idle();
                                    if p0_state.restore.is_some() {
                                        let mut idle_applied: Option<(pmu_pmgr::IdlePstateMode, u16, u32)> = None;
                                        let mut idle_failed = false;
                                        let mut idle_state_copy = p0_state.restore;
                                        let _ = tick_aux.idle_gov.tick_tracking_live_ndiv_paced(
                                            idle_enabled,
                                            unsafe { nv_rs_idle_pstate_delay_s() },
                                            util_pct,
                                            activity_seen || tick_aux.wake_pending,
                                            idle_ndiv,
                                            active_ndiv,
                                            is_1hz_tick,
                                            p0_state.restore.as_mut().map(|st| &mut st.cur_gpc_ndiv),
                                            |mode, target_ndiv| {
                                                p0_state.touched = true;
                                                match mode {
                                                    pmu_pmgr::IdlePstateMode::LowPower => {
                                                        // Cancel any stale deferred idle voltage
                                                        // reduction whenever entering LowPower or
                                                        // changing the idle clock target.
                                                        tick_aux.pending_idle_volt_uv = 0;
                                                        tick_aux.pending_idle_volt_ndiv = 0;
                                                        // Ramp clocks DOWN first, then lower rail voltage
                                                        // and optionally step PCIe to Gen1 (#397).
                                                        // Use `set_gv100_idle_clocks` for all P8 targets
                                                        // `<= MIN_SAFE_GPC_NDIV` (including 555 MHz / 74)
                                                        // so P0 fabric clocks never run on the 650 mV rail.
                                                        // Select a single voltage target for a P0-style
                                                        // idle override (> NDIV 74) and reuse it both
                                                        // before and after the clock change, preserving
                                                        // the separate low-voltage policy for default
                                                        // P8 clocks (<= NDIV 74).
                                                        let (vbios_vmin, vbios_vmax) =
                                                            vbios_vf_volt_bounds(vbios_vf);
                                                        let mut post_idle_volt_uv: Option<u32> = None;
                                                        let clk_ok = if target_ndiv
                                                            <= nv_rs_core::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV
                                                        {
                                                            post_idle_volt_uv = Some(
                                                                pmu_pmgr::idle_target_volt_uv(
                                                                    target_ndiv,
                                                                    vbios_vmin,
                                                                    vbios_vmax,
                                                                ),
                                                            );
                                                            if let Some(ref mut st) = idle_state_copy {
                                                                if nv_rs_core::gpu::gv100_p0_boost::set_gv100_idle_clocks(
                                                                    regs,
                                                                    st,
                                                                    target_ndiv,
                                                                    |us| unsafe { nv_rs_os_busy_us(us) },
                                                                ) {
                                                                    idle_applied = Some((
                                                                        mode,
                                                                        st.cur_gpc_ndiv,
                                                                        st.cur_vid_duty,
                                                                    ));
                                                                    true
                                                                } else {
                                                                    idle_failed = true;
                                                                    false
                                                                }
                                                            } else {
                                                                idle_failed = true;
                                                                false
                                                            }
                                                        } else {
                                                            // When a live idle override targets above the P8 floor
                                                            // (> NDIV 74), raise the LOGIC rail BEFORE raising clocks
                                                            // from 650 mV using one consistent voltage target, and
                                                            // cap against the verified rail ceiling so a static
                                                            // boot-rail cap is accepted without spinning every tick.
                                                            let mut idle_volt_up_ok = true;
                                                            let eff_idle_ndiv = if volt_raised && p0_state.pmu_volt_loaded {
                                                                let volt_ceil = if override_uv != 0 {
                                                                    pmu_volt::clamp_safe_volt_uv(
                                                                        override_uv,
                                                                    )
                                                                } else {
                                                                    vbios_vmax
                                                                };
                                                                let capped_ndiv =
                                                                    pmu_volt::max_ndiv_for_volt_ceiling(
                                                                        target_ndiv,
                                                                        volt_ceil,
                                                                    )
                                                                    .unwrap_or_else(|| {
                                                                        target_ndiv
                                                                            .min(boot_volt_cap)
                                                                    });
                                                                let base_floor = p0_state.pending_pmu_volt
                                                                    .map_or(vbios_vmin, |p| {
                                                                        p.target_uv.max(vbios_vmin)
                                                                    })
                                                                    .min(vbios_vmax);
                                                                let p0_idle_v = if override_uv != 0 {
                                                                    volt_ceil
                                                                } else {
                                                                    pmu_pmgr::idle_target_volt_uv(
                                                                        capped_ndiv,
                                                                        base_floor,
                                                                        vbios_vmax,
                                                                    )
                                                                };
                                                                post_idle_volt_uv = Some(p0_idle_v);
                                                                #[cfg(not(nv_rs_edu_guest))]
                                                                if tick_aux.live_volt_uv
                                                                    .is_none_or(|cur_v| p0_idle_v > cur_v)
                                                                {
                                                                    idle_volt_up_ok =
                                                                        runtime_pmu_volt_ensure_for_ndiv(
                                                                            regs,
                                                                            parts_ptr,
                                                                            (u64::from(vbios_vmin)
                                                                                << 32)
                                                                                | u64::from(
                                                                                    vbios_vmax,
                                                                                ),
                                                                            (u64::from(override_uv)
                                                                                << 32)
                                                                                | u64::from(
                                                                                    capped_ndiv,
                                                                                ),
                                                                            &mut p0_state.pending_pmu_volt,
                                                                            &mut tick_aux.live_volt_uv,
                                                                        );
                                                                }
                                                                capped_ndiv
                                                            } else {
                                                                let pwm0 = regs
                                                                    .read32(
                                                                        nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_0,
                                                                    )
                                                                    .unwrap_or(u32::MAX);
                                                                let pwm1 = regs
                                                                    .read32(
                                                                        nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_1,
                                                                    )
                                                                    .unwrap_or(u32::MAX);
                                                                let rail_cap =
                                                                    nv_rs_core::gpu::gv100_p0_boost::boot_volt_max_gpc_ndiv_for_pwm(
                                                                        pwm0, pwm1,
                                                                    )
                                                                    .min(boot_volt_cap);
                                                                target_ndiv.min(rail_cap)
                                                            };
                                                            if !idle_volt_up_ok {
                                                                idle_failed = true;
                                                                false
                                                            } else if let Some((cur_ndiv, cur_duty)) =
                                                                runtime_apply_idle_boost(
                                                                    regs,
                                                                    eff_idle_ndiv,
                                                                )
                                                            {
                                                                let gpc_readback =
                                                                    nv_rs_core::gpu::gv100_p0_boost::read_gv100_gpc_nafll_ndiv(
                                                                        regs,
                                                                    );
                                                                let target_verified = if volt_raised
                                                                    && p0_state.pmu_volt_loaded
                                                                {
                                                                    cur_ndiv == eff_idle_ndiv
                                                                        && gpc_readback
                                                                            == Some(eff_idle_ndiv)
                                                                } else {
                                                                    gpc_readback == Some(cur_ndiv)
                                                                };
                                                                if !target_verified {
                                                                    idle_failed = true;
                                                                    false
                                                                } else {
                                                                    idle_applied = Some((
                                                                        mode,
                                                                        cur_ndiv,
                                                                        cur_duty,
                                                                    ));
                                                                    true
                                                                }
                                                            } else {
                                                                idle_failed = true;
                                                                false
                                                            }
                                                        };
                                                        if clk_ok {
                                                            #[cfg(not(nv_rs_edu_guest))]
                                                            if volt_raised && p0_state.pmu_volt_loaded {
                                                                if let Some(idle_v) = post_idle_volt_uv {
                                                                    let mut pio = PmuIo {
                                                                        registers: &mut *regs,
                                                                        parts: unsafe { &mut *parts_ptr },
                                                                    };
                                                                    if !field!(pio, transport).has_failed() {
                                                                        if tick_aux.live_volt_uv
                                                                            .is_none_or(|cur_v| cur_v > idle_v)
                                                                        {
                                                                            tick_aux.live_volt_uv =
                                                                                runtime_pmu_volt_step_live(
                                                                                    &mut pio,
                                                                                    tick_aux.live_volt_uv,
                                                                                    idle_v,
                                                                                );
                                                                        }
                                                                        if tick_aux.live_volt_uv
                                                                            .is_none_or(|v| v > idle_v)
                                                                            && !field!(pio, transport)
                                                                                .has_failed()
                                                                        {
                                                                            if let Some((_, applied_ndiv, _)) =
                                                                                idle_applied
                                                                            {
                                                                                tick_aux.pending_idle_volt_ndiv =
                                                                                    applied_ndiv;
                                                                                tick_aux.pending_idle_volt_uv =
                                                                                    idle_v;
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                            #[cfg(not(nv_rs_edu_guest))]
                                                            if unsafe { nv_rs_idle_pcie_gen() }
                                                                && tick_aux.saved_idle_pcie_gen.is_none()
                                                                && crate::adapter_start::effective_force_pcie_gen(
                                                                    regs.pci_token(),
                                                                ) == 0
                                                                && regs.reserve_gv100_recovery_slot()
                                                            {
                                                                match step_idle_pcie_speed(
                                                                    regs,
                                                                    nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen1,
                                                                    true,
                                                                ) {
                                                                    Ok((before, after)) if before > after => {
                                                                        tick_aux.saved_idle_pcie_gen =
                                                                            Some(before);
                                                                        regs.retain_gv100_idle_pcie_gen(before);
                                                                    }
                                                                    Err(Some(prior))
                                                                        if prior
                                                                            > nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen1 =>
                                                                    {
                                                                        // Retrain may have completed at Gen1
                                                                        // despite a read/poll error: retain prior
                                                                        // speed so wake/teardown restores it.
                                                                        tick_aux.saved_idle_pcie_gen =
                                                                            Some(prior);
                                                                        regs.retain_gv100_idle_pcie_gen(prior);
                                                                    }
                                                                    _ => {}
                                                                }
                                                            }
                                                        }
                                                        clk_ok
                                                    }
                                                    pmu_pmgr::IdlePstateMode::Active => {
                                                        // Cancel any deferred idle voltage reduction
                                                        // as soon as wake starts.
                                                        tick_aux.pending_idle_volt_uv = 0;
                                                        tick_aux.pending_idle_volt_ndiv = 0;
                                                        // Restore PCIe speed (retaining saved speed until
                                                        // readback confirms restoration), raise LOGIC rail
                                                        // voltage FIRST (gated by GET_STATUS), then ramp clocks UP.
                                                        #[cfg(not(nv_rs_edu_guest))]
                                                        if let Some(orig_speed) = tick_aux.saved_idle_pcie_gen {
                                                            if let Ok((_, after)) =
                                                                step_idle_pcie_speed(
                                                                    regs, orig_speed, false,
                                                                )
                                                            {
                                                                if after >= orig_speed {
                                                                    tick_aux.saved_idle_pcie_gen = None;
                                                                    regs.clear_retained_gv100_idle_pcie_gen();
                                                                }
                                                            }
                                                        }
                                                        let (vbios_vmin, vbios_vmax) =
                                                            vbios_vf_volt_bounds(vbios_vf);
                                                        let mut wake_ndiv =
                                                            if volt_raised && p0_state.pmu_volt_loaded {
                                                                cap_ndiv_for_pmu_volt_ceiling(
                                                                    target_ndiv,
                                                                    override_uv,
                                                                    vbios_vmax,
                                                                    boot_volt_cap,
                                                                )
                                                            } else {
                                                                target_ndiv
                                                            };
                                                        let mut wake_volt_ok = true;
                                                        #[cfg(not(nv_rs_edu_guest))]
                                                        if volt_raised && p0_state.pmu_volt_loaded {
                                                            wake_volt_ok = runtime_pmu_volt_ensure_for_ndiv(
                                                                regs,
                                                                parts_ptr,
                                                                (u64::from(vbios_vmin) << 32)
                                                                    | u64::from(vbios_vmax),
                                                                (u64::from(override_uv) << 32)
                                                                    | u64::from(wake_ndiv),
                                                                &mut p0_state.pending_pmu_volt,
                                                                &mut tick_aux.live_volt_uv,
                                                            );
                                                            if wake_volt_ok
                                                                && wake_ndiv > boot_volt_cap
                                                                && !rail_supports_ndiv(
                                                                    volt_raised,
                                                                    tick_aux.live_volt_uv,
                                                                    wake_ndiv,
                                                                )
                                                            {
                                                                wake_volt_ok = false;
                                                            }
                                                            if wake_volt_ok {
                                                                tick_aux.wake_fallback_cap =
                                                                    u16::MAX;
                                                            }
                                                            // If PMU FBQ permanently failed after an idle
                                                            // reply timeout, fall back to a verified live
                                                            // hardware VID0 PWM cap (`Nominal` or `Derated`).
                                                            // Reject `Unknown` samples so a transient read
                                                            // glitch never saves a nominal cap over a 650 mV rail.
                                                            if !wake_volt_ok
                                                                && unsafe {
                                                                    (*(*parts_ptr).persist.as_ptr())
                                                                        .transport
                                                                        .has_failed()
                                                                }
                                                            {
                                                                if let Some(hw_cap) =
                                                                    wake_pwm_fallback_cap(
                                                                        regs,
                                                                        boot_volt_cap,
                                                                    )
                                                                {
                                                                    wake_ndiv =
                                                                        wake_ndiv.min(hw_cap);
                                                                    tick_aux.wake_fallback_cap =
                                                                        tick_aux
                                                                            .wake_fallback_cap
                                                                            .min(hw_cap);
                                                                    wake_volt_ok = true;
                                                                }
                                                            }
                                                        }
                                                        if !wake_volt_ok {
                                                            tick_aux.wake_pending = true;
                                                            idle_failed = true;
                                                            false
                                                        } else if let Some((cur_ndiv, cur_duty)) =
                                                            runtime_apply_idle_boost(
                                                                regs, wake_ndiv,
                                                            )
                                                        {
                                                            if nv_rs_core::gpu::gv100_p0_boost::read_gv100_gpc_nafll_ndiv(regs)
                                                                == Some(cur_ndiv)
                                                            {
                                                                tick_aux.wake_pending = false;
                                                                idle_applied =
                                                                    Some((mode, cur_ndiv, cur_duty));
                                                                true
                                                            } else {
                                                                tick_aux.wake_pending = true;
                                                                idle_failed = true;
                                                                false
                                                            }
                                                        } else {
                                                            tick_aux.wake_pending = true;
                                                            idle_failed = true;
                                                            false
                                                        }
                                                    }
                                                }
                                            },
                                        );
                                        if let Some(ref mut st) = p0_state.restore {
                                            if let Some((mode, cur_ndiv, duty)) = idle_applied {
                                                st.cur_gpc_ndiv = cur_ndiv;
                                                st.cur_vid_duty = duty;
                                                if mode == pmu_pmgr::IdlePstateMode::Active {
                                                    p0_state.boost_dirty = false;
                                                    if gpc_lock.is_active() {
                                                        tick_aux.applied_gpc_ndiv = cur_ndiv;
                                                        let full_target = gpc_lock.clamp_active_ndiv(
                                                            tick_aux.last_target_gpc.max(cur_ndiv),
                                                        );
                                                        let safe_max = if vf_active {
                                                            cap_ndiv_for_pmu_volt_ceiling(
                                                                full_target,
                                                                override_uv,
                                                                idle_vbios_vmax,
                                                                boot_volt_cap,
                                                            )
                                                        } else {
                                                            nv_rs_core::gpu::gv100_p0_boost::clamp_p0_gpc_ndiv_for_volt_cap(
                                                                full_target,
                                                                false,
                                                                boot_volt_cap,
                                                            )
                                                            .0
                                                        };
                                                        st.max_gpc_ndiv = safe_max;
                                                        tick_aux.last_target_gpc = full_target;
                                                    }
                                                }
                                            } else if idle_failed {
                                                p0_state.boost_dirty = true;
                                                st.sync_after_failed_boost(regs);
                                            }
                                        }
                                        // Retry any unfinished P8 idle voltage reduction without
                                        // reapplying the clocks while verified idle clocks still
                                        // permit the lower target voltage.
                                        #[cfg(not(nv_rs_edu_guest))]
                                        if tick_aux.idle_gov.mode() == pmu_pmgr::IdlePstateMode::LowPower
                                            && volt_raised
                                            && p0_state.pmu_volt_loaded
                                            && tick_aux.pending_idle_volt_uv != 0
                                        {
                                            let still_pending = retry_pending_idle_volt_drop(
                                                regs,
                                                parts_ptr,
                                                p0_state.restore.as_ref().map(|st| st.cur_gpc_ndiv),
                                                tick_aux.pending_idle_volt_ndiv,
                                                tick_aux.pending_idle_volt_uv,
                                                &mut tick_aux.live_volt_uv,
                                            );
                                            if !still_pending {
                                                tick_aux.pending_idle_volt_uv = 0;
                                                tick_aux.pending_idle_volt_ndiv = 0;
                                            }
                                        }
                                    }
                                    // Only run P0 thermal restoration while Active so it never
                                    // fights IdlePstateGovernor in LowPower mode (#169), and cap
                                    // thermal Full-tier restore to the active power-cap ceiling so
                                    // thermal restoration never overshoots `-pl` (#853).
                                    if is_1hz_tick
                                        && tick_aux.idle_gov.mode() == pmu_pmgr::IdlePstateMode::Active
                                    {
                                        tick_aux.wake_pending = false;
                                        tick_aux.pending_idle_volt_uv = 0;
                                        tick_aux.pending_idle_volt_ndiv = 0;
                                        // Retry any deferred idle PCIe link restoration while Active.
                                        #[cfg(not(nv_rs_edu_guest))]
                                        if let Some(orig_speed) = tick_aux.saved_idle_pcie_gen {
                                            if let Ok((_, after)) =
                                                step_idle_pcie_speed(regs, orig_speed, false)
                                            {
                                                if after >= orig_speed {
                                                    tick_aux.saved_idle_pcie_gen = None;
                                                    regs.clear_retained_gv100_idle_pcie_gen();
                                                }
                                            }
                                        }
                                        if let Some(ref mut st) = p0_state.restore {
                                            let saved_max = st.max_gpc_ndiv;
                                            let mut eff_max =
                                                saved_max.min(tick_aux.wake_fallback_cap);
                                            #[cfg(not(nv_rs_edu_guest))]
                                            if tick_aux.wake_fallback_cap < u16::MAX
                                                && unsafe {
                                                    (*(*parts_ptr).persist.as_ptr())
                                                        .transport
                                                        .has_failed()
                                                }
                                            {
                                                eff_max = match wake_pwm_fallback_cap(
                                                    regs,
                                                    boot_volt_cap,
                                                ) {
                                                    Some(hw_cap) => eff_max.min(hw_cap),
                                                    None => eff_max.min(st.cur_gpc_ndiv),
                                                };
                                            }
                                            if effective_pl_mw != 0 && tick_aux.applied_gpc_ndiv > 0 {
                                                eff_max = eff_max.min(tick_aux.applied_gpc_ndiv);
                                            }
                                            st.max_gpc_ndiv = eff_max;
                                            let _ =
                                                nv_rs_core::gpu::gv100_p0_boost::thermal_tick_gv100_p0(
                                                    regs,
                                                    st,
                                                    |us| unsafe { nv_rs_os_busy_us(us) },
                                                );
                                            st.max_gpc_ndiv = saved_max;
                                        }
                                    }
                                    } // end 1 Hz slow-path tick
                                    let new_gpc_raw = if gpc_lock.is_active() {
                                        gpc_lock.clamp_active_ndiv(tick_aux.last_target_gpc)
                                    } else {
                                        tick_aux.last_target_gpc
                                    };
                                    let new_gpc = if volt_raised && p0_state.pmu_volt_loaded {
                                        new_gpc_raw.min(tick_aux.wake_fallback_cap)
                                    } else {
                                        nv_rs_core::gpu::gv100_p0_boost::clamp_p0_gpc_ndiv_for_volt_cap(
                                            new_gpc_raw,
                                            false,
                                            boot_volt_cap,
                                        )
                                        .0
                                        .min(tick_aux.wake_fallback_cap)
                                    };
                                    let hw_util = tick_aux.last_hw_util;
                                    let hw_power_mw = ina3221_loc
                                        .and_then(|(port, addr)| {
                                            runtime_ina3221_poll(regs, port, addr)
                                        })
                                        .or_else(|| {
                                            // #136: the PMU's PWR_DEVICE copy-out, once
                                            // `runtime_pmu_power_bringup` succeeded.
                                            #[cfg(not(nv_rs_edu_guest))]
                                            {
                                                let mut pio = PmuIo {
                                                    registers: &mut *regs,
                                                    parts: unsafe { &mut *parts_ptr },
                                                };
                                                pmu_power_read(&mut pio)
                                            }
                                            #[cfg(nv_rs_edu_guest)]
                                            None
                                        });
                                    // Live `nvidia-smi -pl` & default VBIOS TDP power-limit
                                    // enforcement (#136): closed-loop GPC NAFLL stepping with
                                    // INA3221/PMU power, or proportional open-loop GPC cap when
                                    // no sensor is present and `-pl` is below `max_tdp_mw`.
                                    #[cfg(not(nv_rs_edu_guest))]
                                    {
                                        let is_p8_low_power = tick_aux.idle_gov.mode()
                                            == pmu_pmgr::IdlePstateMode::LowPower
                                            && p0_state.restore.as_ref().is_some_and(|st| {
                                                st.cur_gpc_ndiv
                                                    <= nv_rs_core::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV
                                            });
                                        crate::rmapi_node::set_live_pstate_low_power(
                                            this_gpu_id,
                                            is_p8_low_power,
                                        );
                                    }
                                    unsafe {
                                        nv_rs_rmapi_update_power_telemetry(
                                            this_gpu_id,
                                            u8::from(
                                                tick_aux.idle_gov.mode()
                                                    == pmu_pmgr::IdlePstateMode::LowPower,
                                            ),
                                            tick_aux.idle_gov.transitions(),
                                            tick_aux.idle_gov.total_idle_secs(),
                                            reported_pl_mw,
                                        );
                                    }
                                    if effective_pl_mw != 0
                                        && tick_aux.idle_gov.mode() == pmu_pmgr::IdlePstateMode::Active
                                    {
                                        let thermal_cap = p0_state.restore
                                            .as_ref()
                                            .map_or(u16::MAX, |st| st.tier.max_gpc_ndiv());
                                        let pl_gpc = tick_aux.power_cap_gov
                                            .tick(effective_pl_mw, new_gpc, hw_power_mw)
                                            .min(thermal_cap);
                                        if hw_power_mw.is_some() {
                                            tick_aux.power_cap_gov.clamp_closed_loop_cap(pl_gpc);
                                        }
                                        let live_gpc = p0_state.restore
                                            .as_ref()
                                            .map_or(tick_aux.applied_gpc_ndiv, |st| st.cur_gpc_ndiv);
                                        let base_volt_floor = p0_state.pending_pmu_volt
                                            .map_or(pmu_volt::MIN_SAFE_VOLT_UV, |p| p.target_uv);
                                        if pl_gpc != live_gpc
                                            && pl_gpc > 0
                                            && regs.reserve_gv100_recovery_slot()
                                        {
                                            if p0_state.baseline.is_none() {
                                                p0_state.baseline = regs.retained_gv100_p0().or_else(|| {
                                                    nv_rs_core::gpu::gv100_p0_boost::snapshot_gv100_p0_baseline(
                                                        regs,
                                                    )
                                                });
                                            }
                                            if p0_state.baseline.is_none() {
                                                p0_state.boost_dirty = true;
                                                if !p0_state.touched && p0_state.pending_pmu_volt.is_none() {
                                                    regs.release_clean_gv100_recovery_slot();
                                                }
                                            } else {
                                                let was_p0_touched = p0_state.touched;
                                                p0_state.touched = true;
                                                let prev_gpc = live_gpc;
                                                let (vbios_vmin, vbios_vmax) =
                                                    vbios_vf_volt_bounds(vbios_vf);
                                                let volt_ceil = if override_uv != 0 {
                                                    pmu_volt::clamp_safe_volt_uv(override_uv)
                                                } else {
                                                    vbios_vmax
                                                };
                                                let eff_pl_gpc = if volt_raised && p0_state.pmu_volt_loaded {
                                                    pmu_volt::max_ndiv_for_volt_ceiling(
                                                        pl_gpc,
                                                        volt_ceil,
                                                    )
                                                    .unwrap_or_else(|| pl_gpc.min(boot_volt_cap))
                                                    .min(tick_aux.wake_fallback_cap)
                                                } else {
                                                    pl_gpc.min(tick_aux.wake_fallback_cap)
                                                };
                                                // V/F scaling under `-pl`: raise voltage BEFORE raising
                                                // frequency on ramp-up; lower voltage AFTER lowering
                                                // frequency on ramp-down (#543, #853).
                                                let desired_volt_uv = if volt_raised && p0_state.pmu_volt_loaded {
                                                    let base_floor = base_volt_floor
                                                        .max(vbios_vmin)
                                                        .min(vbios_vmax);
                                                    if override_uv != 0 {
                                                        Some(volt_ceil)
                                                    } else {
                                                        pmu_volt::required_volt_uv_for_ndiv(
                                                            eff_pl_gpc,
                                                            base_floor,
                                                            vbios_vmax,
                                                        )
                                                    }
                                                } else {
                                                    None
                                                };
                                                let mut volt_up_ok = true;
                                                if eff_pl_gpc > prev_gpc && volt_raised && p0_state.pmu_volt_loaded {
                                                    tick_aux.pending_volt_drop_uv = None;
                                                    #[cfg(not(nv_rs_edu_guest))]
                                                    {
                                                        volt_up_ok = runtime_pmu_volt_ensure_for_ndiv(
                                                            regs,
                                                            parts_ptr,
                                                            (u64::from(vbios_vmin) << 32)
                                                                | u64::from(vbios_vmax),
                                                            (u64::from(override_uv) << 32)
                                                                | u64::from(eff_pl_gpc),
                                                            &mut p0_state.pending_pmu_volt,
                                                            &mut tick_aux.live_volt_uv,
                                                        );
                                                        // In PWM fallback mode (after an idle FBQ
                                                        // timeout), authorize power-cap recovery up
                                                        // to `wake_fallback_cap` using a fresh valid
                                                        // live PWM sample; reject `Unknown` samples
                                                        // and targets above the verified ceiling.
                                                        if !volt_up_ok
                                                            && tick_aux.wake_fallback_cap < u16::MAX
                                                            && unsafe {
                                                                (*(*parts_ptr).persist.as_ptr())
                                                                    .transport
                                                                    .has_failed()
                                                            }
                                                        {
                                                            if let Some(hw_cap) =
                                                                wake_pwm_fallback_cap(
                                                                    regs,
                                                                    boot_volt_cap,
                                                                )
                                                            {
                                                                if eff_pl_gpc
                                                                    <= hw_cap.min(
                                                                        tick_aux.wake_fallback_cap,
                                                                    )
                                                                {
                                                                    volt_up_ok = true;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    if eff_pl_gpc > boot_volt_cap
                                                        && !rail_supports_ndiv(
                                                            volt_raised,
                                                            tick_aux.live_volt_uv,
                                                            eff_pl_gpc,
                                                        )
                                                    {
                                                        volt_up_ok = false;
                                                    }
                                                }
                                                let boost_target = if volt_up_ok { eff_pl_gpc } else { prev_gpc };
                                                if (!volt_up_ok || eff_pl_gpc < pl_gpc)
                                                    && hw_power_mw.is_some()
                                                {
                                                    tick_aux.power_cap_gov.clamp_closed_loop_cap(boost_target);
                                                }
                                                match nv_rs_core::gpu::gv100_p0_boost::boost_gv100_p0(
                                                    regs,
                                                    boost_target,
                                                    |us| unsafe { nv_rs_os_busy_us(us) },
                                                ) {
                                                    nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::Boosted {
                                                        saved,
                                                        ..
                                                    } => {
                                                        let eff_gpc = saved.cur_gpc_ndiv;
                                                        let gpc_confirmed = nv_rs_core::gpu::gv100_p0_boost::read_gv100_gpc_nafll_ndiv(regs)
                                                            == Some(eff_gpc);
                                                        if !gpc_confirmed {
                                                            // Clock write was not confirmed by hardware
                                                            // readback: retain current rail and retry.
                                                            p0_state.boost_dirty = true;
                                                            if let Some(ref mut st) = p0_state.restore {
                                                                st.sync_after_failed_boost(regs);
                                                            } else {
                                                                let mut st = match p0_state.baseline {
                                                                    Some(base) => {
                                                                        saved.with_baseline(base)
                                                                    }
                                                                    None => saved,
                                                                };
                                                                st.sync_after_failed_boost(regs);
                                                                p0_state.restore = Some(st);
                                                            }
                                                        } else {
                                                            tick_aux.applied_gpc_ndiv = eff_gpc;
                                                            p0_state.boost_dirty = false;
                                                            if eff_gpc < prev_gpc {
                                                                if let (Some(cur_v), Some(dst_v)) =
                                                                    (tick_aux.live_volt_uv, desired_volt_uv)
                                                                {
                                                                    if dst_v < cur_v {
                                                                        #[cfg(not(nv_rs_edu_guest))]
                                                                        {
                                                                            let mut pio = PmuIo {
                                                                                registers: &mut *regs,
                                                                                parts: unsafe { &mut *parts_ptr },
                                                                            };
                                                                            tick_aux.live_volt_uv =
                                                                                runtime_pmu_volt_step_live(
                                                                                    &mut pio,
                                                                                    Some(cur_v),
                                                                                    dst_v,
                                                                                );
                                                                        }
                                                                        if tick_aux.live_volt_uv.is_some_and(|v| v <= dst_v) {
                                                                            tick_aux.pending_volt_drop_uv = None;
                                                                        } else {
                                                                            tick_aux.pending_volt_drop_uv = Some(dst_v);
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                            if let Some(ref mut st) = p0_state.restore {
                                                                st.cur_gpc_ndiv = eff_gpc;
                                                                st.cur_vid_duty = saved.cur_vid_duty;
                                                                st.max_gpc_ndiv =
                                                                    st.max_gpc_ndiv.max(eff_gpc);
                                                            } else {
                                                                p0_state.restore = Some(match p0_state.baseline {
                                                                    Some(base) => {
                                                                        saved.with_baseline(base)
                                                                    }
                                                                    None => saved,
                                                                });
                                                            }
                                                        }
                                                    }
                                                    nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::Disabled
                                                    | nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::NotGv100(_)
                                                    | nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::InvalidTarget(_) => {
                                                        p0_state.boost_dirty = true;
                                                        if !was_p0_touched
                                                            && p0_state.pending_pmu_volt.is_none()
                                                        {
                                                            p0_state.touched = false;
                                                            regs.release_clean_gv100_recovery_slot();
                                                        }
                                                    }
                                                    nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::NafllNotReady(_) => {
                                                        p0_state.boost_dirty = true;
                                                        if let Some(ref mut st) = p0_state.restore {
                                                            st.sync_after_failed_boost(regs);
                                                        }
                                                    }
                                                }
                                            }
                                        } else if let Some(drop_v) = tick_aux.pending_volt_drop_uv {
                                            // Retry an incomplete post-downstep voltage reduction
                                            // even when NDIV is unchanged, provided the verified
                                            // live clock still permits `drop_v`.
                                            if volt_raised && p0_state.pmu_volt_loaded {
                                                let hw_gpc = nv_rs_core::gpu::gv100_p0_boost::read_gv100_gpc_nafll_ndiv(regs);
                                                let min_safe_v =
                                                    pmu_volt::target_volt_uv_for_ndiv(live_gpc)
                                                        .max(base_volt_floor);
                                                if drop_v < min_safe_v
                                                    || tick_aux.live_volt_uv.is_some_and(|v| v <= drop_v)
                                                {
                                                    tick_aux.pending_volt_drop_uv = None;
                                                } else if hw_gpc != Some(live_gpc) {
                                                    // Live hardware clock is unconfirmed or differs
                                                    // from `live_gpc`: keep current rail and retry clock.
                                                    p0_state.boost_dirty = true;
                                                    if let Some(ref mut st) = p0_state.restore {
                                                        st.sync_after_failed_boost(regs);
                                                    }
                                                } else {
                                                    #[cfg(not(nv_rs_edu_guest))]
                                                    {
                                                        let mut pio = PmuIo {
                                                            registers: &mut *regs,
                                                            parts: unsafe { &mut *parts_ptr },
                                                        };
                                                        tick_aux.live_volt_uv = runtime_pmu_volt_step_live(
                                                            &mut pio,
                                                            tick_aux.live_volt_uv,
                                                            drop_v,
                                                        );
                                                    }
                                                    if tick_aux.live_volt_uv.is_some_and(|v| v <= drop_v) {
                                                        tick_aux.pending_volt_drop_uv = None;
                                                    }
                                                }
                                            } else {
                                                tick_aux.pending_volt_drop_uv = None;
                                            }
                                        }
                                    }
                                    unsafe {
                                        crate::rmapi_node::update_live_telemetry(
                                            regs.pci_token(),
                                            tick_aux.live_mclk_khz,
                                            hw_util,
                                            hw_power_mw,
                                            tick_aux.live_volt_uv,
                                        );
                                    }
                                };
                                let mut on_hshub_update = |regs: &mut LockedGpuRegisters,
                                                           c0: u32,
                                                           c1: u32,
                                                           c2: u32,
                                                           c6: u32|
                                 -> bool {
                                    runtime_hshub_update(regs, parts_ptr, c0, c1, c2, c6)
                                };
                                let ce_ready =
                                    runtime_prepare_ce_and_video(io, nvlink_ready, runtime_result);
                                if ce_ready {
                                    *runtime_result = crate::bar1_bringup::run_runtime_hold(
                                        io.registers,
                                        plan,
                                        computed,
                                        default_us,
                                        main_ctx_size,
                                        nvlink_ready,
                                        &loaded.golden,
                                        &mut on_gr_reset,
                                        &mut on_tick,
                                        &mut on_hshub_update,
                                    );
                                }
                                if nvlink_ready {
                                    nv_rs_core::gpu::nvlink_gv100::restore_gv100_ce_pce2lce_default(
                                        io.registers,
                                    );
                                }
                                if nvlink_ready
                                    && io.registers.read32(0x001f_bc00).unwrap_or(
                                        nv_rs_core::gpu::nvlink_gv100::HSHUB_CONFIG0_ALL_PCIE,
                                    ) != nv_rs_core::gpu::nvlink_gv100::HSHUB_CONFIG0_ALL_PCIE
                                {
                                    let c6 = io.registers.read32(0x001f_bc18).unwrap_or(0);
                                    let _ = on_hshub_update(
                                        io.registers,
                                        nv_rs_core::gpu::nvlink_gv100::HSHUB_CONFIG0_ALL_PCIE,
                                        0,
                                        0,
                                        c6,
                                    );
                                }
                                runtime_hbm_teardown(io.registers, &mut tick_aux.hbm_session);
                                #[cfg(not(nv_rs_edu_guest))]
                                crate::rmapi_node::set_live_pstate_low_power(
                                    unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) },
                                    false,
                                );
                                #[cfg(not(nv_rs_edu_guest))]
                                teardown_idle_pcie_gen(
                                    io.registers,
                                    &mut io.parts.notes,
                                    &mut tick_aux.saved_idle_pcie_gen,
                                );
                                teardown_gv100_p0_and_volt(
                                    io,
                                    p0_state.restore.as_ref(),
                                    p0_state.baseline.as_ref(),
                                    p0_state.touched,
                                    p0_state.pending_pmu_volt.as_ref(),
                                    p0_state.pmu_volt_loaded,
                                );
                                runtime_video_unload(io.registers, io.parts.records);
}

#[cfg(not(nv_rs_edu_guest))]
struct TickAux {
    slow_tick_div: u8,
    wake_pending: bool,
    wake_fallback_cap: u16,
    pending_idle_volt_ndiv: u16,
    last_target_gpc: u16,
    last_req_gpc: u16,
    pending_idle_volt_uv: u32,
    live_mclk_khz: u32,
    seen_instability_epoch: u32,
    last_activity_epoch: u32,
    last_hbm_activity_epoch: u32,
    last_clock_lock_epoch: u32,
    prev_ecc_sbe: u64,
    prev_ecc_dbe: u64,
    last_hw_util: Option<(u32, u32)>,
    hbm_deferred: nv_rs_core::gpu::hbm_clock::HbmDeferredStep,
    saved_idle_pcie_gen: Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
    idle_gov: pmu_pmgr::IdlePstateGovernor,
    power_cap_gov: nv_rs_core::gpu::thermal_power::PowerCapGovernor,
    hbm_session: nv_rs_core::gpu::hbm_clock::HbmSession,
    hbm_write_tracker: nv_rs_core::gpu::hbm_clock::HbmWriteTracker,
    live_volt_uv: Option<u32>,
    applied_gpc_ndiv: u16,
    pending_volt_drop_uv: Option<u32>,
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_init_tick_aux(
    io: &mut PmuIo<'_, '_>,
    ina3221_loc: Option<(u32, u8)>,
    vbios_vf: Option<nv_rs_core::gpu::gv100_pmu_tables::Gv100VbiosVfProfile>,
    xve_id: u32,
    applied_gpc_ndiv: u16,
    live_volt_uv: Option<u32>,
) {
    let (hbm_session, hbm_write_tracker) = runtime_hbm_startup(io.registers);
    let (init_ecc_sbe, init_ecc_dbe) = poll_and_publish_ecc(io.registers);
    let init_power_mw = ina3221_loc
        .and_then(|(port, addr)| runtime_ina3221_poll(io.registers, port, addr))
        .or_else(|| pmu_power_read(io));
    unsafe {
        crate::rmapi_node::update_live_telemetry(
            io.registers.pci_token(),
            hbm_session.current_khz,
            None,
            init_power_mw,
            live_volt_uv,
        );
    }
    let init_gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    let default_pl_mw =
        crate::rmapi_node::gpu_default_power_limit_mw(init_gpu_id, [0x140, 0, 0], xve_id);
    let live_mclk_khz = hbm_session.current_khz;
    let last_req_gpc = effective_v100_p0_gpc_ndiv(io.registers.pci_token(), vbios_vf);
    let saved_idle_pcie_gen = io.registers.retained_gv100_idle_pcie_gen();
    field!(io, tick_aux).write(TickAux {
        slow_tick_div: 0,
        wake_pending: false,
        wake_fallback_cap: u16::MAX,
        pending_idle_volt_ndiv: 0,
        last_target_gpc: applied_gpc_ndiv,
        last_req_gpc,
        pending_idle_volt_uv: 0,
        live_mclk_khz,
        seen_instability_epoch: crate::rmapi_node::hbm_instability_epoch(init_gpu_id),
        last_activity_epoch: crate::rmapi_node::gpu_activity_epoch(init_gpu_id),
        last_hbm_activity_epoch: crate::rmapi_node::gpu_activity_epoch(init_gpu_id),
        last_clock_lock_epoch: crate::rmapi_node::gpu_locked_gpc_clocks(init_gpu_id).1,
        prev_ecc_sbe: init_ecc_sbe,
        prev_ecc_dbe: init_ecc_dbe,
        last_hw_util: None,
        hbm_deferred: nv_rs_core::gpu::hbm_clock::HbmDeferredStep::new(),
        saved_idle_pcie_gen,
        idle_gov: pmu_pmgr::IdlePstateGovernor::new(),
        power_cap_gov: nv_rs_core::gpu::thermal_power::PowerCapGovernor::new(
            default_pl_mw,
            74,
            applied_gpc_ndiv,
        ),
        hbm_session,
        hbm_write_tracker,
        live_volt_uv,
        applied_gpc_ndiv,
        pending_volt_drop_uv: None,
    });
}

#[cfg(not(nv_rs_edu_guest))]
struct RuntimeP0State {
    baseline: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    touched: bool,
    boost_dirty: bool,
    pending_pmu_volt: Option<crate::gpu::PendingPmuVoltRestore>,
    pmu_volt_loaded: bool,
    restore: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    clamp_notice: nv_rs_core::gpu::gv100_p0_boost::P0GpcClampNotice,
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_startup_pmu_volt_and_pmgr(
    io: &mut PmuIo<'_, '_>,
    startup_volt_uv: u32,
    has_ina3221: bool,
    st: &mut RuntimeP0State,
) -> (bool, Option<u32>) {
    let result = if startup_volt_uv != 0
        && st.baseline.is_some()
        && io.registers.reserve_gv100_recovery_slot()
    {
        if let Some(retained) = io.registers.retained_gv100_p0() {
            st.baseline = Some(retained);
            st.touched = true;
            st.boost_dirty = true;
        }
        if st.pending_pmu_volt.is_none() {
            st.pending_pmu_volt = io.registers.retained_gv100_pmu_volt();
        }
        let outcome = runtime_pmu_volt_init_and_scale(io, startup_volt_uv);
        st.pmu_volt_loaded = outcome.loaded;
        if outcome.volt_ambig_or_changed {
            let baseline_uv = st.baseline.and_then(|b| {
                nv_rs_core::gpu::gv100_p0_boost::vid_pwm_to_rail_uv(b.vid_pwm0, b.vid_pwm1)
            });
            let target_uv = st.pending_pmu_volt.map_or_else(
                || baseline_uv.unwrap_or(outcome.orig_uv),
                |prev| prev.target_uv,
            );
            let next_cur_uv = st.pending_pmu_volt.map_or(outcome.rollback_uv, |prev| {
                outcome.rollback_uv.max(prev.cur_uv)
            });
            let pending = crate::gpu::PendingPmuVoltRestore {
                cur_uv: next_cur_uv,
                target_uv,
            };
            st.pending_pmu_volt = Some(pending);
            io.registers.retain_gv100_pmu_volt(pending);
        } else if !st.touched && st.pending_pmu_volt.is_none() {
            io.registers.release_clean_gv100_recovery_slot();
        }
        (
            outcome.raised,
            pmu_volt::startup_hwmon_volt_uv(outcome.verified_uv, st.pending_pmu_volt.is_some()),
        )
    } else {
        (
            false,
            pmu_volt::startup_hwmon_volt_uv(None, st.pending_pmu_volt.is_some()),
        )
    };
    if unsafe { nv_rs_v100_pmu_power() } || !has_ina3221 {
        if let Some((mask, count, done)) = runtime_pmu_power_upload_groups(io) {
            runtime_pmu_power_poll_status(io, mask, count, done);
        }
    } else {
        drop(field!(io, pmu_vbios).take());
    }
    result
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_prepare_ce_and_video(
    io: &mut PmuIo<'_, '_>,
    nvlink_ready: bool,
    runtime_result: &mut Result<(), crate::bar1_bringup::RuntimeHoldError>,
) -> bool {
    if nvlink_ready {
        // Program the bring-up PCE2LCE map (record [0], as stock does
        // before NVLink training has found a peer). Training selects
        // the topology entry and rebonds with the CEs held in reset.
        let topo = &nv_rs_core::gpu::nvlink_gv100::GV100_PCE2LCE_TOPOLOGY_TABLE
            [nv_rs_core::gpu::nvlink_gv100::GV100_TOPO_BRINGUP_IDX];
        // Hold the CEs in reset if the map changes: a GPU handed over
        // warm from stock nvidia.ko has PCE 8 unassigned, and it only
        // joins LCE 3 if bonded while its CE is in reset (#134).
        if !apply_gv100_ce_pce2lce_setup(io.registers, topo, runtime_result, |us| unsafe {
            nv_rs_os_busy_us(us)
        }) {
            // Do not enter runtime hold with CE0..CE8 left disabled;
            // fall through to normal teardown so clocks/SEC2 unwind.
            return false;
        }
    } else if unsafe { nv_rs_nvlink_enabled() }
        && !nv_rs_core::gpu::nvlink_gv100::nvlink_is_fused_off(io.registers)
    {
        // Clear any prebonded entry-4 map when NVLink boot did not
        // succeed so LCE0/LCE1 keep valid PCE mappings.
        nv_rs_core::gpu::nvlink_gv100::restore_gv100_ce_pce2lce_default(io.registers);
    }
    // Boot ACR-authenticated LS video/security Falcons (NVDEC/NVENC/SEC2)
    // and initialize the PMU VFE/THERM/VOLT/CLK/PMGR/PERF task stack state.
    let video_mask = runtime_video_mask(io.parts.records);
    if let Ok(vrep) =
        nv_rs_core::gpu::video_falcon::boot_selected_video_engines(io.registers, video_mask)
    {
        io.parts.notes.note(0x5649_0001, vrep.ready_mask);
    }
    {
        let mut pmu_stack = nv_rs_core::gpu::pmu_task_stack::PmuTaskStack::new();
        let _ = pmu_stack.mark_stage_loaded(nv_rs_core::gpu::pmu_task_stack::PmuTaskStage::Vfe);
        io.parts
            .notes
            .note(0x504d_0088, u32::from(pmu_stack.loaded_mask));
    }
    true
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_hshub_update(
    regs: &mut LockedGpuRegisters,
    parts_ptr: *mut Parts<'_>,
    c0: u32,
    c1: u32,
    c2: u32,
    c6: u32,
) -> bool {
    // 0) Program `NV_PFB_FBHUB_PCIE_FLUSH_SYSMEM_ADDR (0x100c10)`
    // (`_nv041625rm`), HSHUB/FBHUB CG prod (`0x1facb0`, `0x100c98`),
    // and sync HSHUB MMU from FBHUB MMU (`_nv045984rm`).
    for (src, dst) in [
        (0x0010_0c80u32, 0x001f_ac80u32),
        (0x0010_0cc4u32, 0x001f_acc4u32),
        (0x0010_0cc8u32, 0x001f_acc8u32),
        (0x0010_0cccu32, 0x001f_acccu32),
    ] {
        if let Ok(v) = regs.read32(src) {
            let _ = regs.write32(dst, v);
        }
    }
    let _ = regs.write32(0x001f_acb0, 0x0000_4242);
    let _ = regs.write32(0x001f_acb4, 0x0000_0000);
    let _ = regs.write32(0x0010_0c98, 0x0000_4242);
    let _ = regs.write32(0x0010_0c9c, 0x0000_0000);

    let cur_ltcs = regs.read32(0x0010_0800).unwrap_or(0x10);
    let cur_ltcs2 = regs.read32(0x0010_0804).unwrap_or(0);
    let nvlink_peer_mask = (!c0 >> 16) & 0xff;
    let new_ltcs = (cur_ltcs & 0xff00_ffff) | (nvlink_peer_mask << 16);

    let mut tmp_io = PmuIo {
        registers: regs,
        parts: unsafe { &mut *parts_ptr },
    };
    if let Some((_, mapping)) = *field!(tmp_io, buffer) {
        if tmp_io.registers.read32(0x0010_0c10).unwrap_or(0) == 0 {
            let _ = tmp_io
                .registers
                .write32(0x0010_0c10, (mapping.address >> 8) as u32);
        }
    }
    let saved_budget = *field!(tmp_io, budget);
    *field!(tmp_io, budget) = None;

    // 1) `_nv058089rm` step 1 (`_nv035877rm` -> `_nv047574rm`):
    // Update `HSHUB_CONFIG6/1/2/0` (`0x1fbc18`, `0x1fbc04..0x1fbc08`,
    // `0x1fbc00`) via PMU `unit=0x0f, func=9` (`va 0x2bb2d`).
    let mut rpc = [0u8; 0x20];
    rpc[0] = 0x00;
    rpc[1] = 0x0f; // RM_PMU_UNIT_CMDMGMT
    rpc[2] = 0x09; // HSHUB_UPDATE
    let vals = [c0, c1, c2, c6];
    for (i, &v) in vals.iter().enumerate() {
        let base = 0x10 + i * 4;
        for j in 0..4 {
            let byte = ((v >> (j * 8)) & 0xff) as u8;
            unsafe {
                core::ptr::write_volatile(&mut rpc[base + j], byte);
            }
        }
    }
    let transport = field!(tmp_io, transport);
    let hshub_ok = matches!(transport.execute(&mut tmp_io, &mut rpc), Ok(NvStatus::OK));

    // 2) `_nv058089rm` step 5 (`_nv045546rm` + `_nv045547rm` + `_nv045423rm`):
    // Update `0x100ec0` bits `23:16` and Level-2 `FBHUB/HSHUB_NUM_ACTIVE_LTCS`
    // (`0x100800`/`0x1fbc20`) via PMU Sequencer RPC (`RM_PMU_UNIT_SEQ`,
    // opcodes `0x41`/`0x42`/`0x16`, super-surface `0x206f60`).
    if let Ok(ec0) = tmp_io.registers.read32(0x0010_0ec0) {
        let _ = tmp_io
            .registers
            .write32(0x0010_0ec0, (ec0 & 0xff00_ffff) | (nvlink_peer_mask << 16));
    }
    let words: [u32; 6] = [
        0x0002_0041, // LTCS (opcode 0x41, size=2 dwords)
        new_ltcs,
        0x0002_0042, // LTCS2 (opcode 0x42, size=2 dwords)
        cur_ltcs2,
        0x0002_0016, // EXIT (opcode 0x16, size=2 dwords)
        0,
    ];
    let wrote = hshub_ok
        && tmp_io
            .surface_at(0x0020_6f60, 24)
            .and_then(|at| {
                tmp_io.bar2_bytes(at, 24, |idx| {
                    let w = words[idx >> 2];
                    ((w >> ((idx & 3) * 8)) & 0xff) as u8
                })
            })
            .is_ok();
    let seq_ok = if wrote {
        let mut seq_rpc = [0u8; 0x20];
        seq_rpc[0] = 0x00;
        seq_rpc[1] = 0x02; // RM_PMU_UNIT_SEQ
        seq_rpc[2] = 0x00;
        seq_rpc[0x18] = 24;
        let transport = field!(tmp_io, transport);
        matches!(
            transport.execute(&mut tmp_io, &mut seq_rpc),
            Ok(NvStatus::OK)
        )
    } else {
        false
    };

    *field!(tmp_io, budget) = saved_budget;
    hshub_ok && seq_ok
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_startup_p0_boost(
    registers: &mut LockedGpuRegisters,
    req_gpc: u16,
    startup_volt_supports_req: bool,
    boot_volt_cap: u16,
    st: &mut RuntimeP0State,
    p0_boost_khz: &mut Option<(u32, u32, u32)>,
) -> nv_rs_core::gpu::gv100_p0_boost::P0GpcRetune {
    st.clamp_notice.retune_with_cap(
        req_gpc,
        startup_volt_supports_req,
        boot_volt_cap,
        0,
        false,
        |ndiv| {
            if !registers.reserve_gv100_recovery_slot() {
                return None;
            }
            if let Some(retained) = registers.retained_gv100_p0() {
                st.baseline = Some(retained);
                st.touched = true;
            } else if st.baseline.is_none() {
                st.baseline =
                    nv_rs_core::gpu::gv100_p0_boost::snapshot_gv100_p0_baseline(registers);
            }
            if st.baseline.is_none() {
                st.boost_dirty = true;
                if !st.touched && st.pending_pmu_volt.is_none() {
                    registers.release_clean_gv100_recovery_slot();
                }
                return None;
            }
            let was_p0_touched = st.touched;
            st.touched = true;
            match nv_rs_core::gpu::gv100_p0_boost::boost_gv100_p0(registers, ndiv, |us| unsafe {
                nv_rs_os_busy_us(us)
            }) {
                nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::Boosted {
                    saved,
                    gpc_from_khz,
                    gpc_to_khz,
                    xbar_to_khz,
                } => {
                    let eff_ndiv = saved.cur_gpc_ndiv;
                    let saved = match st.baseline {
                        Some(base) => saved.with_baseline(base),
                        None => saved,
                    };
                    st.restore = Some(saved);
                    st.boost_dirty = false;
                    *p0_boost_khz = Some((gpc_from_khz, gpc_to_khz, xbar_to_khz));
                    Some(eff_ndiv)
                }
                nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::Disabled
                | nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::NotGv100(_)
                | nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::InvalidTarget(_) => {
                    st.boost_dirty = true;
                    if !was_p0_touched && st.pending_pmu_volt.is_none() {
                        st.touched = false;
                        registers.release_clean_gv100_recovery_slot();
                    }
                    None
                }
                nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::NafllNotReady(_) => {
                    st.boost_dirty = true;
                    None
                }
            }
        },
    )
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_hbm_startup(
    registers: &mut LockedGpuRegisters,
) -> (
    nv_rs_core::gpu::hbm_clock::HbmSession,
    nv_rs_core::gpu::hbm_clock::HbmWriteTracker,
) {
    let init_hbm_snap = effective_v100_hbm_ndiv(registers.pci_token());
    let (hbm_session, init_hbm_st) = nv_rs_core::gpu::hbm_clock::HbmSession::begin(
        registers,
        init_hbm_snap.ndiv,
        |us| unsafe { nv_rs_os_busy_us(us) },
    );
    if let nv_rs_core::gpu::hbm_clock::HbmUnlockStatus::Unlocked {
        from,
        to,
        lock_us,
    } = init_hbm_st
    {
        unsafe {
            nv_rs_hbm_clock_log(
                from.khz(),
                to.khz(),
                u32::from(from.ndiv()),
                u32::from(to.ndiv()),
                lock_us,
            );
        }
    } else {
        // Every other start outcome used to be silent (#399).
        log_hbm_outcome(
            &hbm_session,
            hbm_session.outcome(init_hbm_st),
            init_hbm_snap.ndiv,
        );
    }
    let hbm_write_tracker = nv_rs_core::gpu::hbm_clock::HbmWriteTracker::new(init_hbm_snap);
    (hbm_session, hbm_write_tracker)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_hbm_teardown(
    registers: &mut LockedGpuRegisters,
    hbm_session: &mut nv_rs_core::gpu::hbm_clock::HbmSession,
) {
    let teardown_gpu_id = unsafe { nv_rs_pci_gpu_id(registers.pci_token()) };
    let inherited_clock_unknown = crate::rmapi_node::hbm_clock_unknown(teardown_gpu_id);
    let hbm_verified = if let Some(base) = hbm_session.baseline {
        let restored = hbm_session.restore(registers, |us| unsafe { nv_rs_os_busy_us(us) });
        if !restored {
            log_hbm_outcome(
                hbm_session,
                nv_rs_core::gpu::hbm_clock::HbmOutcome::ClockUnknown,
                base.ndiv(),
            );
        }
        restored
    } else {
        hbm_session.is_clock_verified(inherited_clock_unknown)
    };
    crate::rmapi_node::set_hbm_clock_unknown(teardown_gpu_id, !hbm_verified);
    if hbm_verified
        && crate::rmapi_node::hbm_sched_held_mask(teardown_gpu_id) != 0
        && unsafe { nv_rs_rmapi_node_trylock() } != 0
    {
        restore_hbm_pfifo_sched(registers, registers.pci_token(), teardown_gpu_id, 4);
        unsafe { nv_rs_rmapi_node_unlock() };
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn publish_vbios_limits_and_vf(
    io: &mut PmuIo<'_, '_>,
) -> Option<gv100_pmu_tables::Gv100VbiosVfProfile> {
    // Publish VBIOS PWR_POLICY TGP limits and extract SKU-specific V/F clock &
    // voltage limits only after PMU boot succeeds (and before `pmu_vbios` is
    // consumed/dropped after VOLT startup).
    let pwr_gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    let (vbios_limits, parsed_vf) = field!(io, pmu_vbios)
        .as_ref()
        .and_then(|cap| {
            let vb = gv100_pmu_tables::Vbios::new(cap.bytes(), cap.bit, cap.base, cap.expansion)?;
            Some((
                gv100_pmu_tables::pwr_policy_tgp_limits(&vb),
                gv100_pmu_tables::extract_vbios_vf_profile(&vb),
            ))
        })
        .unwrap_or((None, None));
    if let Some((min_mw, default_mw, max_mw)) = vbios_limits {
        crate::rmapi_node::set_gpu_vbios_power_limits(pwr_gpu_id, min_mw, default_mw, max_mw);
    } else {
        let xve_id = io.registers.read32(0x0008_8000).unwrap_or(0);
        crate::rmapi_node::clear_gpu_vbios_power_limits(pwr_gpu_id, [0x140, 0, 0], xve_id);
    }
    parsed_vf
}

/// Out-of-line wrapper around `boost_gv100_p0` for idle/wake transitions so the large
/// `P0BoostStatus` return value does not inflate `Start::run`'s stack frame.
#[inline(never)]
fn runtime_apply_idle_boost(regs: &mut LockedGpuRegisters, target_ndiv: u16) -> Option<(u16, u32)> {
    match nv_rs_core::gpu::gv100_p0_boost::boost_gv100_p0(regs, target_ndiv, |us| unsafe {
        nv_rs_os_busy_us(us)
    }) {
        nv_rs_core::gpu::gv100_p0_boost::P0BoostStatus::Boosted { saved, .. } => {
            Some((saved.cur_gpc_ndiv, saved.cur_vid_duty))
        }
        _ => None,
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn step_idle_pcie_speed(
    regs: &mut LockedGpuRegisters,
    target: nv_rs_core::gpu::pcie_bif::PcieSpeed,
    require_gen2_upstream: bool,
) -> Result<
    (
        nv_rs_core::gpu::pcie_bif::PcieSpeed,
        nv_rs_core::gpu::pcie_bif::PcieSpeed,
    ),
    Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
> {
    let upstream_raw = unsafe { nv_rs_pci_upstream_max_gen(regs.pci_token()) };
    if require_gen2_upstream && upstream_raw < 2 {
        return Err(None);
    }
    let bif = nv_rs_core::gpu::pcie_bif::PcieBifState::new(
        nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen3,
    );
    let upstream_max = nv_rs_core::gpu::pcie_bif::resolve_upstream_max_speed(
        upstream_raw,
        nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen3,
    );
    bif.transition_link_speed_with_retrain_tracked(regs, target, upstream_max, |us| unsafe {
        nv_rs_os_busy_us(us)
    })
    .map_err(|(_, prior)| prior)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn teardown_idle_pcie_gen(
    regs: &mut LockedGpuRegisters,
    notes: &mut Notes,
    saved: &mut Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
) {
    let Some(orig_speed) = *saved else {
        return;
    };
    for attempt in 0..3u32 {
        if attempt > 0 {
            unsafe { nv_rs_os_busy_us(10_000) };
        }
        if matches!(
            step_idle_pcie_speed(regs, orig_speed, false),
            Ok((_, after)) if after >= orig_speed
        ) {
            *saved = None;
            regs.clear_retained_gv100_idle_pcie_gen();
            return;
        }
    }
    // Preserve the retained target on `KernelGpu` for the next open or PCI removal retry,
    // and emit an explicit diagnostic note so the unconfirmed restore is never silent.
    regs.retain_gv100_idle_pcie_gen(orig_speed);
    notes.note(0x5043_0001, orig_speed as u32);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn compute_startup_gpc_and_volt(
    pci: *mut c_void,
    vbios_vf: Option<nv_rs_core::gpu::gv100_pmu_tables::Gv100VbiosVfProfile>,
    override_uv: u32,
    auto_volt_enabled: bool,
    boot_volt_cap: u16,
) -> (u16, u32) {
    let raw_req_gpc = effective_v100_p0_gpc_ndiv(pci, vbios_vf);
    // Reduce target NDIV when a validated card-specific VBIOS voltage ceiling is below its
    // calibrated voltage requirement rather than undervolting; without a validated V/F profile,
    // stay on the boot rail cap unless an explicit `v100_p0_volt_uv` override is set.
    let req_gpc = if override_uv == 0 && auto_volt_enabled {
        if let Some(vf) = vbios_vf {
            pmu_volt::max_ndiv_for_volt_ceiling(raw_req_gpc, vf.volt_max_uv)
                .unwrap_or_else(|| raw_req_gpc.min(boot_volt_cap))
        } else {
            raw_req_gpc
        }
    } else {
        raw_req_gpc
    };
    let startup_volt_uv = if override_uv != 0 {
        pmu_volt::clamp_safe_volt_uv(override_uv)
    } else if auto_volt_enabled && req_gpc > boot_volt_cap {
        vbios_vf
            .and_then(|vf| {
                pmu_volt::required_volt_uv_for_ndiv(req_gpc, vf.volt_min_uv, vf.volt_max_uv)
            })
            .unwrap_or(0)
    } else {
        0
    };
    (req_gpc, startup_volt_uv)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn wake_pwm_fallback_cap(regs: &mut LockedGpuRegisters, boot_volt_cap: u16) -> Option<u16> {
    let pwm0 = regs
        .read32(nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_0)
        .unwrap_or(u32::MAX);
    let pwm1 = regs
        .read32(nv_rs_core::gpu::gv100_p0_boost::VID0_PWM_1)
        .unwrap_or(u32::MAX);
    let rail_uv = nv_rs_core::gpu::gv100_p0_boost::vid_pwm_to_rail_uv(pwm0, pwm1)?;
    let hw_cap = match nv_rs_core::gpu::gv100_p0_boost::classify_boot_rail_cap(pwm0, pwm1) {
        nv_rs_core::gpu::gv100_p0_boost::RailCap::Nominal => {
            nv_rs_core::gpu::gv100_p0_boost::BOOT_VOLT_MAX_GPC_NDIV.min(boot_volt_cap)
        }
        // If PMU FBQ failed while parked on the `650 mV` P8 idle rail, cap strictly at
        // `MIN_SAFE_GPC_NDIV` (555 MHz) instead of allowing `795 MHz` at `650 mV`.
        nv_rs_core::gpu::gv100_p0_boost::RailCap::Derated(_)
            if rail_uv <= pmu_volt::MIN_SAFE_VOLT_UV =>
        {
            nv_rs_core::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV.min(boot_volt_cap)
        }
        nv_rs_core::gpu::gv100_p0_boost::RailCap::Derated(cap) => cap.min(boot_volt_cap),
        nv_rs_core::gpu::gv100_p0_boost::RailCap::Unknown => return None,
    };
    (hw_cap >= nv_rs_core::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV).then_some(hw_cap)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn retry_pending_idle_volt_drop(
    regs: &mut LockedGpuRegisters,
    parts_ptr: *mut Parts<'_>,
    cur_gpc_ndiv: Option<u16>,
    permitted_ndiv: u16,
    idle_v: u32,
    live_volt_uv: &mut Option<u32>,
) -> bool {
    if !cur_gpc_ndiv.is_some_and(|ndiv| ndiv <= permitted_ndiv) {
        return false;
    }
    let mut pio = PmuIo {
        registers: &mut *regs,
        parts: unsafe { &mut *parts_ptr },
    };
    if field!(pio, transport).has_failed() {
        return false;
    }
    *live_volt_uv = runtime_pmu_volt_step_live(&mut pio, *live_volt_uv, idle_v);
    !live_volt_uv.is_some_and(|v| v <= idle_v) && !field!(pio, transport).has_failed()
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn poll_and_publish_ecc(regs: &mut LockedGpuRegisters) -> (u64, u64) {
    let ecc = nv_rs_core::gpu::hbm_clock::poll_gv100_fbpa_ecc(regs);
    unsafe {
        crate::rmapi_node::update_live_ecc(regs.pci_token(), &ecc);
    }
    (ecc.total_sbe, ecc.total_dbe)
}

/// Restores GV100 P0 clocks and PMU LOGIC rail voltage in V/F-safe 3-phase order on teardown:
///
/// 1. When a pending PMU VOLT rollback exists, first lower any NAFLL domains currently above
///    `saved_p0.orig_ndiv` down to `saved_p0.orig_ndiv` (safe: voltage is still at or above boot;
///    a no-op when tearing down from P8 idle where clocks are already `<= orig_ndiv`).
/// 2. Step the PMU Level-3 LOGIC rail back to `pending_volt.target_uv` (stepping DOWN from P0
///    boost or UP from P8 undervolt so `VID0_PWM_1` returns to the pre-VOLT boot value).
/// 3. Run full `teardown_gv100_p0` (restoring LDIVs, verifying `VID0_PWM_0/1` match boot, and
///    ramping any P8-downclocked domains back UP to `orig_ndiv`).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn teardown_gv100_p0_and_volt(
    io: &mut PmuIo<'_, '_>,
    p0_restore: Option<&nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    p0_baseline: Option<&nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    p0_touched: bool,
    pending_pmu_volt: Option<&crate::gpu::PendingPmuVoltRestore>,
    pmu_volt_loaded: bool,
) {
    let saved_p0 = p0_restore
        .copied()
        .or_else(|| p0_touched.then_some(p0_baseline.copied()).flatten())
        .or_else(|| io.registers.retained_gv100_p0());
    let pending_volt = pending_pmu_volt
        .copied()
        .or_else(|| io.registers.retained_gv100_pmu_volt());
    let (p0_restored, pmu_volt_restored) = if let Some(pending_volt) = pending_volt {
        // Phase 1: Lower any NAFLL domains above baseline before PMU VOLT steps voltage,
        // retrying once after 1 ms on a transient bus readback failure before deferring.
        let clocks_safe_for_volt = if let Some(saved) = saved_p0 {
            let mut delay = |us| unsafe { nv_rs_os_busy_us(us) };
            let (_, mut failed) =
                nv_rs_core::gpu::gv100_p0_boost::lower_gv100_p0_clocks_to_baseline(
                    io.registers,
                    saved,
                    &mut delay,
                );
            if failed[0] || failed[1] || failed[2] || failed[3] {
                delay(1_000);
                (_, failed) =
                    nv_rs_core::gpu::gv100_p0_boost::lower_gv100_p0_clocks_to_baseline(
                        io.registers,
                        saved,
                        &mut delay,
                    );
            }
            !failed[0] && !failed[1] && !failed[2] && !failed[3]
        } else {
            true
        };
        // Phase 2: Restore PMU Level-3 LOGIC rail to boot voltage (bidirectional).
        let volt_ok = if clocks_safe_for_volt {
            teardown_gv100_pmu_volt(io, pending_volt, pmu_volt_loaded)
        } else {
            io.registers.retain_gv100_pmu_volt(pending_volt);
            false
        };
        // Phase 3: Complete full P0 restore (LDIVs + VID0_PWM verify + P8->boot ramp-up).
        let p0_ok = if let Some(saved) = saved_p0 {
            if volt_ok {
                teardown_gv100_p0(io.registers, saved)
            } else {
                io.registers.retain_gv100_p0(saved);
                false
            }
        } else {
            true
        };
        (p0_ok, volt_ok)
    } else {
        let p0_ok = if let Some(saved) = saved_p0 {
            teardown_gv100_p0(io.registers, saved)
        } else {
            true
        };
        (p0_ok, true)
    };
    if p0_restored && pmu_volt_restored {
        io.registers.release_clean_gv100_recovery_slot();
    }
}

/// Restores GV100 P0 NAFLL clocks, derived LDIVs, and `VID0_PWM` on runtime teardown,
/// retrying once after a brief settle if the first restore is incomplete.
///
/// Clears any retained P0 baseline on `KernelGpu` only once `restore_gv100_p0` confirms
/// `P0RestoreOutcome::Restored` (without touching any separate pending PMU VOLT rollback);
/// otherwise retains `saved_p0` on `KernelGpu` and records `NOTE_P0_RESTORE_INCOMPLETE`
/// so the next session or device removal retries it.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn teardown_gv100_p0(
    regs: &mut LockedGpuRegisters,
    saved_p0: nv_rs_core::gpu::gv100_p0_boost::SavedP0State,
) -> bool {
    let mut outcome =
        nv_rs_core::gpu::gv100_p0_boost::restore_gv100_p0(regs, saved_p0, |us| unsafe {
            nv_rs_os_busy_us(us)
        });
    if outcome != nv_rs_core::gpu::gv100_p0_boost::P0RestoreOutcome::Restored {
        unsafe { nv_rs_os_busy_us(1_000) };
        outcome = nv_rs_core::gpu::gv100_p0_boost::restore_gv100_p0(regs, saved_p0, |us| unsafe {
            nv_rs_os_busy_us(us)
        });
    }
    if outcome == nv_rs_core::gpu::gv100_p0_boost::P0RestoreOutcome::Restored {
        regs.clear_retained_gv100_p0();
        true
    } else {
        regs.retain_gv100_p0(saved_p0);
        Notes(regs.pci_token()).note(
            NOTE_P0_RESTORE_INCOMPLETE,
            (u32::from(saved_p0.orig_ndiv[3]) << 16) | (saved_p0.vid_pwm1 & 0x0fff),
        );
        false
    }
}

/// Completes a pending GV100 PMU VOLT rollback once P0 clocks are confirmed restored,
/// loading PMU VOLT first if this session did not initialize it (e.g. a later session
/// with `v100_p0_volt_uv=0`), and clears the retained PMU VOLT record only after the
/// rail is confirmed back at `pending.target_uv`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn teardown_gv100_pmu_volt(
    io: &mut PmuIo<'_, '_>,
    pending: crate::gpu::PendingPmuVoltRestore,
    pmu_volt_loaded: bool,
) -> bool {
    match runtime_pmu_volt_restore_to(io, pending.cur_uv, pending.target_uv, pmu_volt_loaded) {
        Ok(()) => {
            io.registers.clear_retained_gv100_pmu_volt();
            true
        }
        Err(rem_uv) => {
            let next_pending = crate::gpu::PendingPmuVoltRestore {
                cur_uv: rem_uv,
                target_uv: pending.target_uv,
            };
            io.registers.retain_gv100_pmu_volt(next_pending);
            Notes(io.registers.pci_token())
                .note(NOTE_PMU_VOLT_RESTORE_INCOMPLETE, next_pending.cur_uv);
            false
        }
    }
}

/// PMU Load `_nv051860rm` (core `pmu_ls_start`).
#[inline(never)]
fn pmu_load(io: &mut PmuIo<'_, '_>) -> bool {
    let fixed = io.parts.fixed;
    let load = pmu_ls_start::Inputs {
        instance_address: fixed.instance,
        surface_address: fixed.surface,
        surface_bytes: fixed.surface_bytes as u32,
        buffer: pmu_level::GV100_PMU_42B && pmu_level::GV100_PMU_5C7,
        boot_vector: fixed.boot.boot_vector,
        os_version: fixed.boot.os_version,
        gpu_90c: fixed.software.gpu_90c,
        gpu_916: fixed.software.gpu_916,
        gpu_6d59: fixed.software.gpu_6d59,
        argument_cb0: pmu_level::GV100_PMU_CB0,
        // A GCX object exists on a GV100 (reports/gpu-pmu-level-validation.json).
        gcx: true,
        lpwr_gating: pmu_level::lpwr_gating(
            pmu_level::GV100_PMU_AF8,
            Some(&providers::GV100_OBJECT_22C8),
        ),
        // The traced board maps one (BAR0 lines 147407-147416).
        second_surface: true,
    };
    let outcome = pmu_ls_start::load(io, &load);
    let notes = &io.parts.notes;
    match outcome {
        Ok(outcome) => {
            notes.note(NOTE_LOAD_STATUS, outcome.status.0);
            notes.note(NOTE_LOAD_STATE, outcome.state);
            let word = |at: usize| {
                u32::from_le_bytes([
                    outcome.arguments[at],
                    outcome.arguments[at + 1],
                    outcome.arguments[at + 2],
                    outcome.arguments[at + 3],
                ])
            };
            notes.note(NOTE_ARGUMENT_FREQUENCY, word(0));
            notes.note(NOTE_ARGUMENT_FLAGS, word(0x28));
            *field!(io, kernel_state) = outcome.state;
            outcome.status == NvStatus::OK && outcome.state == pmu_irq_service::STATE_STARTED
        }
        Err(status) => {
            notes.note(NOTE_LOAD_STATUS, 0x8000_0000 | status.0 & 0x0fff_ffff);
            // How far the boot went is not known; the teardown treats the
            // PMU as started.
            *field!(io, kernel_state) = pmu_irq_service::STATE_STARTED;
            false
        }
    }
}

/// The INIT message through the PMU class's interrupt service
/// (`_nv052477rm`; the original's PostLoad waits for it the same way when it
/// did not arrive by interrupt). Bounded by the GPU's default interval.
#[inline(never)]
fn wait_init(io: &mut PmuIo<'_, '_>) -> bool {
    let deadline = io.deadline(0);
    let mut scratch = [0u8; 0x18];
    let (mut passes, mut pending) = (0u32, 0u32);
    let status = loop {
        passes += 1;
        let seen = match pmu_fbq::Io::interrupt_pass(io) {
            Ok(seen) => seen,
            Err(status) => break Err(status),
        };
        if seen {
            pending += 1;
            let gate = io.service_gate();
            let transport = field!(io, transport);
            match pmu_irq_service::service(io, transport, &gate, &mut scratch) {
                Ok(pass) => {
                    if let Some(status) = pass.init {
                        break Ok(Some(status));
                    }
                }
                Err(status) => break Err(status),
            }
        }
        if PmuIo::expired(deadline) != NvStatus::OK {
            break Ok(None);
        }
        unsafe { nv_rs_os_busy_us(INIT_POLL_US) };
    };
    let notes = Notes(io.parts.notes.0);
    notes.note(
        NOTE_INIT_PASSES,
        passes.min(0xffff) | pending.min(0xffff) << 16,
    );
    notes.note(
        NOTE_INIT_STATUS,
        match status {
            Ok(Some(status)) => status.0,
            Ok(None) => 0xffff_ffff,
            Err(status) => 0x8000_0000 | status.0 & 0x0fff_ffff,
        },
    );
    let done = status == Ok(Some(NvStatus::OK));
    *field!(io, kernel_state) = match status {
        Ok(Some(NvStatus::OK)) => pmu_irq_service::STATE_INIT_DONE,
        Ok(Some(_)) => pmu_irq_service::STATE_INIT_FAILED,
        _ => pmu_irq_service::STATE_STARTED,
    };
    // The message as the PMU wrote it: what the firmware puts in the bytes
    // the driver does not examine is not known from the trace.
    if matches!(status, Ok(Some(_))) {
        let mut message = [0u8; pmu_fbq::INIT_MESSAGE_BYTES];
        if pmu_fbq::Io::surface_read(io, pmu_fbq::MSGQ_OFFSET, &mut message).is_ok() {
            for (index, word) in message.as_chunks::<4>().0.iter().enumerate() {
                notes.note(NOTE_INIT_WORD + index as u32, u32::from_le_bytes(*word));
            }
        }
    }
    if done {
        // Request waits run the same service from here on.
        let gate = io.service_gate();
        field!(io, transport).interrupt_entry = Some(gate);
    }
    let transport = field!(io, transport);
    notes.note(
        NOTE_TRANSPORT,
        u32::from(transport.falcon_value())
            | (transport.irregular_messages & 0xff) << 16
            | (transport.rejected_messages & 0xff) << 24,
    );
    done
}

/// OBJSEC2 Load `_nv055933rm` (core `falcon_ls_start`): the region request
/// and the bootstrap request for Falcon 7 on the way.
#[inline(never)]
fn sec2_start(io: &mut PmuIo<'_, '_>, descriptor: &[u8; ls::BOOT_DESCRIPTOR_BYTES]) -> bool {
    let environment = io.parts.fixed.environment();
    let boot = ls::Sec2Boot {
        descriptor,
        os_word: io.parts.fixed.sec2_os,
    };
    let falcon = field!(io, sec2);
    let loaded = ls::sec2_load(io, falcon, &ls::Sec2Object::GV100, &environment, &boot);
    io.falcon_status(loaded, NOTE_SEC2_STATUS) == Ok(NvStatus::OK)
}

/// `_nv033633rm` (core `gr_fecs_start`): the FECS and GPCCS starts with
/// their bootstrap requests, FECS ready, the watchdog method, the size
/// queries.
#[inline(never)]
fn fecs_discover(io: &mut PmuIo<'_, '_>, loaded: &gr_bringup::Loaded<'_>) -> bool {
    let fixed = io.parts.fixed;
    let subcontexts = match fecs::subcontext_count(io, GV100_KFIFO_44D) {
        Ok(count) => count,
        Err(_) => return false,
    };
    let discovery = fecs::Inputs {
        gpu_4de4: fixed.gpu_4de4 & 0xff != 0,
        gpu_e00: false,
        gpu_1e18: fixed.software.gpu_1e18,
        gpu_90e: fixed.software.gpu_90e,
        gpu_4de2: fixed.software.gpu_4de2,
        // GPU+92d is clear on a GV100; one Graphics instance.
        mig: false,
        instance: 0,
        // InitLocked completed, or the Graphics level had not loaded.
        grinfo_0: 1,
        gr_15b1: false,
        gr_15b2: false,
        gr_15b3: false,
        gr_15c0: fecs::GV100_GR_15C0,
        three_d: true,
        gr_45f4: false,
        gpc_count: loaded.gpc_count,
        chip: fecs::GV100,
        grinfo_530: true,
        grinfo_550: loaded.prepared.geometry.grinfo_550,
        max_subcontexts: subcontexts,
        lpwr: Some(fecs::Lpwr {
            controls_e0: 0,
            mask_1820: 0,
        }),
    };
    let state = field!(io, sizes);
    let outcome = fecs::discover(io, &discovery, state);
    let notes = Notes(io.parts.notes.0);
    let sizes = field!(io, sizes);
    for (index, size) in sizes.sizes.iter().enumerate() {
        notes.note(NOTE_SIZE + index as u32, *size);
    }
    match outcome {
        Ok(outcome) => {
            notes.note(NOTE_FECS_STATUS, outcome.status.0);
            if let Some(value) = outcome.ready {
                notes.note(NOTE_FECS_READY, value);
            }
            if let Some(value) = outcome.mailbox6 {
                notes.note(NOTE_FECS_MAILBOX6, value);
            }
            notes.note(NOTE_FECS_ANSWERED, outcome.answered);
            if let (Some(slices), Some(count)) = (outcome.ltc_slices, outcome.ltc_count) {
                notes.note(NOTE_LTC, (slices & 0xff) << 8 | count & 0xff);
            }
            outcome.status == NvStatus::OK && outcome.answered == 0xf
        }
        Err(fecs::Error::Unsupported(text)) => {
            notes.note(NOTE_REFUSAL_TEXT, text_code(text));
            notes.note(NOTE_FECS_STATUS, 0x8000_0000 | NvStatus::NOT_SUPPORTED.0);
            false
        }
        Err(fecs::Error::Provider(status)) => {
            notes.note(NOTE_FECS_STATUS, 0x8000_0000 | status.0 & 0x0fff_ffff);
            false
        }
    }
}

/// One more service pass, so that an event the PMU sent on its own account
/// is consumed and logged before the teardown.
#[inline(never)]
fn drain(io: &mut PmuIo<'_, '_>) {
    if *field!(io, kernel_state) != pmu_irq_service::STATE_INIT_DONE
        || field!(io, transport).has_failed()
    {
        return;
    }
    let mut scratch = [0u8; 0x18];
    if pmu_fbq::Io::interrupt_pass(io) == Ok(true) {
        let gate = io.service_gate();
        let transport = field!(io, transport);
        let _ = pmu_irq_service::service(io, transport, &gate, &mut scratch);
    }
    io.parts.notes.note(NOTE_EVENTS, *field!(io, events));
}

/// OBJSEC2 Unload `_nv055940rm` (core `falcon_ls_start`).
#[inline(never)]
fn sec2_unload(io: &mut PmuIo<'_, '_>) -> bool {
    let environment = io.parts.fixed.environment();
    let falcon = field!(io, sec2);
    let unloaded = ls::sec2_unload(io, falcon, &ls::Sec2Object::GV100, &environment);
    io.falcon_status(unloaded, NOTE_SEC2_UNLOAD) == Ok(NvStatus::OK)
}

/// What the PMU unload step did.
#[derive(Clone, Copy, Default)]
struct Unloaded {
    /// The class's Unload ran to its end.
    ran: bool,
    detached: bool,
    /// The reset sequence must run, and the unmappings after it.
    reset: bool,
    /// The level's own path: the class's Unload could not run.
    fallback: bool,
}

/// PMU Unload `_nv052517rm` (core `pmu_unload`). When the class's Unload
/// cannot run (the PMU never started, the INIT message failed, a request
/// timed out before), the level takes the path the Unload takes after a
/// failed detach: the reset sequence, then the unmappings.
#[inline(never)]
fn pmu_unload_step(registers: &mut LockedGpuRegisters, parts: &mut Parts<'_>) -> Unloaded {
    let mut io = PmuIo { registers, parts };
    let state = *field!(io, kernel_state);
    let mut unloaded = Unloaded::default();
    if state == pmu_irq_service::STATE_NONE && !field!(io, space).in_use() {
        // The PMU Load made no mapping: nothing to unload.
        io.parts.notes.note(NOTE_PMU_UNLOAD, 0);
        return unloaded;
    }
    let transport = field!(io, transport);
    let result = pmu_unload::unload(
        &mut io,
        transport,
        &pmu_unload::Inputs {
            kernel_state: state,
            pmu_9a2: pmu_level::GV100_PMU_9A2,
            buffer_mapped: pmu_level::GV100_PMU_42B && pmu_level::GV100_PMU_5C7,
        },
    );
    let mut provider = 0;
    match result {
        Ok(outcome) => {
            unloaded.ran = true;
            unloaded.detached = outcome.detached;
            unloaded.reset = outcome.reset;
            *field!(io, kernel_state) = outcome.kernel_state;
        }
        Err(status) => {
            provider = status.0 & 0xffff;
            unloaded.fallback = true;
            unloaded.reset = true;
            *field!(io, reset_pending) = true;
            *field!(io, deferred) = 7;
            field!(io, transport).shut_down();
            *field!(io, kernel_state) = pmu_irq_service::STATE_NONE;
        }
    }
    io.parts.notes.note(
        NOTE_PMU_UNLOAD,
        u32::from(unloaded.ran)
            | u32::from(unloaded.detached) << 1
            | u32::from(unloaded.reset) << 2
            | u32::from(unloaded.fallback) << 3
            | provider << 16,
    );
    io.parts.notes.note(NOTE_EVENTS, *field!(io, events));
    unloaded
}

/// The unmappings that waited for the reset sequence, the release of the
/// address space's state and of the system memory.
///
/// (Review finding F2.) The two allocations are mapped in the PMU's address
/// space. They are freed here only when the PMU is known stopped
/// (`pmu_stopped`: detached by its Unload, or the reset sequence returned 0)
/// and every unmapping and the release of the space completed. Otherwise
/// they stay allocated in the ACR level's DMA context, whose cleanup frees
/// them once bus mastering is confirmed off, or reports the leak.
#[inline(never)]
fn cleanup(registers: &mut LockedGpuRegisters, parts: &mut Parts<'_>, pmu_stopped: bool) -> bool {
    // #136: the VBIOS image if startup ended before the power bring-up took it, and the
    // session's power copy-out shape.
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let persist = parts.persist.as_ptr();
        drop((*persist).pmu_vbios.take());
        (*persist).status_shape = None;
    }
    let mut io = PmuIo { registers, parts };
    *field!(io, reset_pending) = false;
    let deferred = core::mem::take(field!(io, deferred));
    let mut complete = true;
    for step in 0..3 {
        if deferred >> step & 1 != 0 && io.unmap_step(step).is_err() {
            complete = false;
        }
    }
    // Mappings a failed Load left behind without an Unload.
    if field!(io, space).in_use() {
        for step in 0..3 {
            if io.unmap_step(step).is_err() {
                complete = false;
            }
        }
    }
    if !field!(io, space).in_use() {
        // Nothing is mapped in the PMU address space (any more).
        *field!(io, cleanup) |= 7;
    }
    // Destroy (`_nv051856rm`): no device access.
    if field!(io, space).release().is_ok() {
        *field!(io, cleanup) |= 8;
    } else {
        complete = false;
    }
    let reach = level_guard::Reach {
        // The ACR level turns bus mastering off after this cleanup.
        mastering_off: false,
        falcons_stopped: pmu_stopped,
        unmapped: complete,
    };
    if level_guard::dma_release(reach) == level_guard::Release::Leak {
        let kept =
            u32::from(field!(io, buffer).is_some()) | u32::from(field!(io, second).is_some()) << 1;
        if kept != 0 {
            io.parts.notes.note(NOTE_DMA_KEPT, kept);
            io.parts.notes.note(NOTE_CLEANUP, *field!(io, cleanup));
            return false;
        }
    }
    for (bit, memory) in [
        (0x10, field!(io, buffer).take()),
        (0x20, field!(io, second).take()),
    ] {
        match (memory, io.parts.dma.as_deref_mut()) {
            (Some(memory), Some(dma)) => {
                if system_release(dma, memory) {
                    *field!(io, cleanup) |= bit;
                } else {
                    complete = false;
                }
            }
            (None, _) => *field!(io, cleanup) |= bit,
            (Some(_), None) => complete = false,
        }
    }
    io.parts.notes.note(NOTE_CLEANUP, *field!(io, cleanup));
    complete
}

/// Logs a GV100 HBM2 session outcome other than a verified unlock (which has its own lines).
#[cfg(not(nv_rs_edu_guest))]
fn log_hbm_outcome(
    session: &nv_rs_core::gpu::hbm_clock::HbmSession,
    outcome: nv_rs_core::gpu::hbm_clock::HbmOutcome,
    requested_ndiv: u8,
) {
    let (kind, fbpa, value) = match session.survey_fault {
        Some(fault) => (fault.kind as u32, u32::from(fault.fbpa), fault.value),
        None => (0, 0, 0),
    };
    unsafe {
        nv_rs_hbm_clock_outcome_log(
            outcome as u32,
            u32::from(requested_ndiv),
            session.current_khz,
            kind,
            fbpa,
            value,
        );
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn effective_v100_hbm_ndiv(pci: *mut c_void) -> nv_rs_core::gpu::hbm_clock::HbmNdivSnapshot {
    let global_gen = unsafe { nv_rs_v100_hbm_ndiv_gen() };
    let map_gen = unsafe { nv_rs_v100_hbm_ndiv_map_gen() };
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    let mut map_entry = None;
    let mut map_hash = 0u64;
    if unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
        let mut buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
        let n = unsafe { nv_rs_v100_hbm_ndiv_map_copy(buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
        let bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), n) };
        map_hash = nv_rs_core::gpu::hbm_clock::hash_bdf_clock_map_bytes_for_domain(bytes, dom);
        map_entry = nv_rs_core::gpu::hbm_clock::parse_bdf_clock_override_bytes(
            bytes, dom, bus, dev, func,
        )
        .map(|val| val.min(255) as u8);
    }
    let ndiv = map_entry.unwrap_or_else(|| unsafe { nv_rs_v100_hbm_ndiv() }.min(255) as u8);
    nv_rs_core::gpu::hbm_clock::HbmNdivSnapshot {
        ndiv,
        map_entry,
        map_hash,
        global_gen,
        map_gen,
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn effective_v100_p0_gpc_ndiv(
    pci: *mut c_void,
    vbios_vf: Option<nv_rs_core::gpu::gv100_pmu_tables::Gv100VbiosVfProfile>,
) -> u16 {
    let raw: u32 = {
        let mut dom = 0u16;
        let mut bus = 0u8;
        let mut dev = 0u8;
        let mut func = 0u8;
        let mut mapped = None;
        if unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
            let mut buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
            let n = unsafe { nv_rs_v100_p0_gpc_ndiv_map_copy(buf.as_mut_ptr().cast::<u8>(), 256) }
                .min(256);
            let bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), n) };
            if let Some(val) = nv_rs_core::gpu::hbm_clock::parse_bdf_clock_override_bytes(
                bytes, dom, bus, dev, func,
            ) {
                mapped = Some(val);
            }
        }
        mapped.unwrap_or_else(|| unsafe { nv_rs_v100_p0_gpc_ndiv() })
    };
    if raw == u32::from(nv_rs_core::gpu::gv100_p0_boost::AUTO_VBIOS_GPC_NDIV) {
        // Cap automatic open-loop `SW_OVERRIDE_NDIV` boost at `AUTO_OPEN_LOOP_MAX_GPC_NDIV`
        // (`1290 MHz` / `172`): rigid `SW_OVERRIDE_NDIV` bypasses GV100 hardware NAFLL ADC/LUT
        // `di/dt` voltage-droop protection, so weaker silicon bins and higher-impedance
        // SXM2-to-PCIe adapter boards trip SM LRF ECC errors at rigid `1425 MHz @ 837.5 mV`
        // under dense SM70 Tensor Core bursts. Explicit `v100_p0_gpc_ndiv=190`/`204` or
        // `nvidia-smi -lgc` still works.
        nv_rs_core::gpu::gv100_p0_boost::resolve_auto_open_loop_gpc_ndiv(
            vbios_vf.map(|vf| vf.boost_gpc_ndiv),
        )
    } else if raw <= u32::from(nv_rs_core::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV) {
        raw as u16
    } else {
        // Reject out-of-range positive requests (such as 512) before any narrowing cast so
        // they never alias `AUTO_VBIOS_GPC_NDIV` (511) or authorize automatic PMU scaling.
        0
    }
}

fn rail_supports_ndiv(volt_raised: bool, live_volt_uv: Option<u32>, ndiv: u16) -> bool {
    volt_raised && live_volt_uv.is_some_and(|v| v >= pmu_volt::target_volt_uv_for_ndiv(ndiv))
}

#[inline]
fn active_safety_ndiv_cap(
    effective_pl_mw: u32,
    pl_closed_loop_cap: u16,
    p0_restore: Option<&nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
) -> u16 {
    let thermal_cap = p0_restore.map_or(u16::MAX, |st| st.tier.max_gpc_ndiv());
    if effective_pl_mw != 0 && pl_closed_loop_cap > 0 {
        pl_closed_loop_cap.min(thermal_cap)
    } else {
        thermal_cap
    }
}

#[inline]
fn cap_ndiv_for_pmu_volt_ceiling(
    target_ndiv: u16,
    override_uv: u32,
    vbios_vmax: u32,
    boot_volt_cap: u16,
) -> u16 {
    let volt_ceil = if override_uv != 0 {
        pmu_volt::clamp_safe_volt_uv(override_uv)
    } else {
        vbios_vmax
    };
    pmu_volt::max_ndiv_for_volt_ceiling(target_ndiv, volt_ceil)
        .unwrap_or_else(|| target_ndiv.min(boot_volt_cap))
}

/// Reports a `v100_p0_gpc_ndiv` request that the boot-voltage cap lowered (#367).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn log_p0_gpc_clamp(pci: *mut c_void, requested: u16, applied: u16) {
    unsafe {
        nv_rs_p0_gpc_clamp_log(
            nv_rs_pci_gpu_id(pci),
            u32::from(requested),
            nv_rs_core::gpu::gv100_p0_boost::ndiv_to_khz(requested),
            u32::from(applied),
            nv_rs_core::gpu::gv100_p0_boost::ndiv_to_khz(applied),
        );
    }
}

/// Single-lock serializer for shared PMGR I2C BAR0 windows (`0x0000_d0xx`), preventing
/// concurrent bit-bang / HW-I2C sequences across thermal/power polling and display/probe paths.
static PMGR_I2C_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

fn with_pmgr_i2c_lock<R>(f: impl FnOnce() -> R) -> R {
    use core::sync::atomic::Ordering;
    while PMGR_I2C_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            PMGR_I2C_LOCK.store(false, Ordering::Release);
        }
    }
    let _guard = Guard;
    f()
}

fn runtime_ina3221_init(regs: &mut LockedGpuRegisters) -> Option<(u32, u8)> {
    with_pmgr_i2c_lock(|| {
        let gpu_id = unsafe { nv_rs_pci_gpu_id(regs.pci_token()) };
        // Scan PMGR I2C ports (0 & 2 first for V100-SXM2, then any other idle-high pull-up
        // port across 0..PMGR_I2C_MAX_PORTS for V100-PCIe and SXM2-to-PCIe adapter boards).
        const PORT_ORDER: [u32; 10] = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9];
        for port in PORT_ORDER {
            if port != 0 && port != 2 {
                let Ok(snap) = pmgr_i2c::snapshot_port(regs, port) else {
                    continue;
                };
                if !snap.lines_idle_high() {
                    continue;
                }
            }
            for addr in [0x40u8, 0x41u8, 0x42u8, 0x43u8] {
                if let Ok(r) =
                    pmgr_i2c::ina3221_read_board_power(regs, port, addr, [1, 1, 1], |us| unsafe {
                        nv_rs_os_busy_us(us)
                    })
                {
                    let id_word = (u32::from(r.mfg_id) << 16) | u32::from(r.die_id);
                    let loc_word = (port << 8) | u32::from(addr);
                    unsafe {
                        nv_rs_pmgr_power_log(gpu_id, id_word, loc_word, r.ch_mw[0], r.ch_mw[2]);
                    }
                    if r.mfg_id == pmgr_i2c::INA3221_MFG_ID_TI
                        && r.die_id == pmgr_i2c::INA3221_DIE_ID_3221
                    {
                        return Some((port, addr));
                    }
                }
            }
        }
        unsafe {
            nv_rs_pmgr_power_log(gpu_id, 0, 0xdead, 0, 0);
        }
        None
    })
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_ina3221_poll(regs: &mut LockedGpuRegisters, port: u32, addr: u8) -> Option<u32> {
    with_pmgr_i2c_lock(|| {
        let r = pmgr_i2c::ina3221_read_board_power(regs, port, addr, [1, 0, 1], |us| unsafe {
            nv_rs_os_busy_us(us)
        })
        .ok()?;
        if (10_000..=350_000).contains(&r.total_mw) {
            Some(r.total_mw)
        } else {
            None
        }
    })
}

// ---------------------------------------------------------------------------------------
// #136: PMU-owned board power on GV100 (opt-in, `v100_pmu_power`).
//
// Stock 580.178.04, before its first power read, sends nine BOARDOBJ_GRP_CMD SETs
// (PERF unit 0x13: pstates, vpstates, VFE variables, VFE equations; PMGR unit 0x18: I2C
// devices, power equations, sensors, devices, policies), each after writing its group
// into the PMU super-surface, then reads power with a PWR_DEVICE copy-out. nvidia_rs
// never populated those groups, so the PMU never sampled the board's INA3221. Here the
// groups, requests and copy-out region are built from this GPU's VBIOS by
// `gv100_pmu_tables`. No LOAD is sent. Evidence: [O] on one adapter-board
// V100-SXM2-16GB (byte-identical to stock there); see the module docs.
//
// Log stages (`nv_rs_pmu_power_log`): 1 VBIOS capture error; 2 (0xffff = VBIOS not
// understood | mask, top-group count); 3 (command, error) group write failed;
// 4 (command, status, CPUCTL) per command; 5 (copy-out, mW, mA); 6 (PC, SP, r14) PMU
// halted; 7 (commands completed, mW) summary; 8 (status, CPUCTL) a live power read
// failed and polling stopped for this session.
// ---------------------------------------------------------------------------------------

/// Size of `Persist::power_req_buf`: the largest built request
/// (`gv100_pmu_tables::REQUEST_MAX`, 0x434), rounded up.
#[cfg(not(nv_rs_edu_guest))]
const POWER_REQ_BYTES: usize = 0x440;
#[cfg(not(nv_rs_edu_guest))]
const _: () = assert!(gv100_pmu_tables::REQUEST_MAX <= POWER_REQ_BYTES);

/// This GPU's VBIOS image (`Persist::pmu_vbios`).
#[cfg(not(nv_rs_edu_guest))]
struct PmuVbios {
    image: Storage,
    captured: usize,
    len: usize,
    bit: u32,
    base: u32,
    expansion: u32,
    /// 'P' token version found at `bit` (0 = none in the scanned span); logged at stage=2.
    p_version: u32,
}
#[cfg(not(nv_rs_edu_guest))]
impl PmuVbios {
    fn bytes(&self) -> &[u8] {
        // Exclusively owned. Return only the initialized part of the captured PROM
        // (matching `rom_bit::locate(buf, 0)`), not the PDE-truncated `self.len`, so
        // BIT 'P' tokens or tables past the last PDE entry remain readable by `Vbios::new`.
        unsafe {
            core::slice::from_raw_parts(self.image.pointer.cast::<u8>().as_ptr(), self.captured)
        }
    }
}

/// Captures the PROM the way `gr_bringup::vbios_overrides` does. Err codes: 1 boot
/// register, 2 not a GV100 (expected, not logged), 3 allocation, 4 PROM read, 5 image
/// list, 6 BIT header, 7 no PROM source for this chip.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_vbios_capture(io: &mut PmuIo<'_, '_>) -> Result<PmuVbios, u32> {
    let boot0 = io.registers.read32(0).map_err(|_| 1u32)?;
    // GV100 only (PMC_BOOT_0 chip id 0x140): the group layouts and super-surface
    // offsets in `gv100_pmu_tables` are GV100's. Other chips are left untouched.
    if (boot0 >> 20) & 0x1ff != 0x140 {
        return Err(2);
    }
    // chip_arch: legacy PMC_BOOT_0 architecture and implementation.
    let architecture = (boot0 >> 3 & 0x20) | (boot0 >> 24 & 0x1f);
    let implementation = (boot0 >> 20) & 0xf;
    let source =
        rom::PromSelection::select(architecture, implementation, RuntimeVariant::PfMonolithic)
            .map_err(|_| 7u32)?;
    let image = Storage::zeroed(rom::GV100_VBIOS_CAPACITY).ok_or(3u32)?;
    // The allocation remains exclusively owned until capture is complete.
    let storage = unsafe {
        core::slice::from_raw_parts_mut(
            image.pointer.cast::<u8>().as_ptr(),
            rom::GV100_VBIOS_CAPACITY,
        )
    };
    let (buf, list) = source
        .capture_gv100_vbios::<7>(&mut *io.registers, storage)
        .map_err(|error| match error {
            rom::CaptureError::Read(_) => 4u32,
            _ => 5u32,
        })?;
    let (expansion, base) = (list.expansion, list.base);
    let len = (list.end as usize).min(buf.len());
    // Stock `_nv000892rm` scans the ENTIRE PROM object for the BIT header, not just the
    // image-list span: on boards whose BIT 'P' v2 token or 'P' data lives past the last
    // PDE entry, an image-list-truncated scan finds nothing (stage=2 on V100-PCIe).
    let bit = match rom_bit::locate(buf, 0) {
        Ok(found) if found.status == NvStatus::OK => found.offset,
        _ => return Err(6),
    };
    // 'P' token version near the BIT header, for the stage=2 diagnostic only.
    let mut p_version = 0u32;
    let hdr_size = *buf.get(bit as usize + 8).unwrap_or(&0) as usize;
    let tok_size = *buf.get(bit as usize + 9).unwrap_or(&0) as usize;
    let tok_count = *buf.get(bit as usize + 10).unwrap_or(&0) as usize;
    if (6..=7).contains(&tok_size) {
        for i in 0..tok_count {
            let t = bit as usize + hdr_size + tok_size * i;
            if *buf.get(t).unwrap_or(&0) == 0x50 {
                p_version = u32::from(*buf.get(t + 1).unwrap_or(&0));
                break;
            }
        }
    }
    Ok(PmuVbios {
        captured: buf.len(),
        image,
        len,
        bit,
        base,
        expansion,
        p_version,
    })
}

/// Zero-fills group `index`'s super-surface region and writes it from the VBIOS.
/// Err codes: 1 index, 2 surface, 3 zero fill, 4 table not understood, 5 BAR2 write.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_write_group(
    io: &mut PmuIo<'_, '_>,
    vb: &gv100_pmu_tables::Vbios<'_>,
    index: usize,
) -> Result<(), u32> {
    let g = gv100_pmu_tables::GROUPS.get(index).ok_or(1u32)?;
    let at = io
        .surface_at(g.surface, g.region as usize)
        .map_err(|_| 2u32)?;
    // black_box: a constant byte lets LLVM emit memset (refused in the module).
    io.bar2_bytes(at, g.region as usize, |_| black_box(0))
        .map_err(|_| 3u32)?;
    let mut failed = false;
    let built = gv100_pmu_tables::emit(vb, index, &mut |off, byte| {
        if io.bar2_bytes(at + off, 1, |_| black_box(byte)).is_err() {
            failed = true;
        }
    });
    if built.is_none() {
        return Err(4);
    }
    if failed {
        return Err(5);
    }
    Ok(())
}

/// Writes the PWR_DEVICE copy-out region before a power read.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_write_copy_out(io: &mut PmuIo<'_, '_>, mask: u32, count: u16) -> Result<(), ()> {
    let g = gv100_pmu_tables::COPY_OUT;
    let len = g.region as usize;
    io.surface_at(g.surface, len)
        .and_then(|at| {
            io.bar2_bytes(at, len, |i| {
                black_box(gv100_pmu_tables::copy_out_byte(mask, count, i))
            })
        })
        .map(|_| ())
        .map_err(|_| ())
}

/// Sends built request `cmd` on the low queue, as stock does. Returns (status, or
/// 0x8000_0000 | status on a transport error; PMU CPUCTL).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_send_built(io: &mut PmuIo<'_, '_>, cmd: usize) -> (u32, u32) {
    let Some(len) = gv100_pmu_tables::request_len(cmd) else {
        return (0x8000_ffff, 0);
    };
    let buf = field!(io, power_req_buf);
    if len > buf.len() {
        return (0x8000_fffe, 0);
    }
    let mut i = 0usize;
    while i < len {
        buf[i] = black_box(gv100_pmu_tables::request_byte(cmd, i));
        i += 1;
    }
    let st = match {
        let transport = field!(io, transport);
        transport.execute_with_scratch(io, pmu_fbq::Queue::Low, &mut buf[..len], 0)
    } {
        Ok(st) => st.0,
        Err(st) => 0x8000_0000 | st.0,
    };
    (st, io.registers.read32(0x0010_a100).unwrap_or(0xffff_ffff))
}

/// Device 0's (mW, mA) from the copy-out record the PMU fills (+0x1c mW, +0x20 mA,
/// +0x24 uV).
#[cfg(not(nv_rs_edu_guest))]
fn pmu_status_record(io: &mut PmuIo<'_, '_>) -> Option<(u32, u32)> {
    let mut rec = [0u8; 8];
    io.surface_at(gv100_pmu_tables::COPY_OUT.surface + 0x1c, 8)
        .and_then(|at| io.bar2_read_bytes(at, &mut rec))
        .ok()?;
    Some((
        u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]),
        u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
    ))
}

/// One live board-power read (mW) for the monitor tick. None until this session's boot
/// sequence completed.
///
/// A failed read (including a reply timeout) turns polling off for the rest of the
/// session and is logged once (stage 8: status, CPUCTL), so the tick never keeps
/// issuing commands to a PMU that stopped answering. The governor then falls back
/// to its no-sensor behaviour. The transport itself cancels the timed-out sequence
/// (`_nv028625rm`) and stays usable for later RPCs; a timed-out request may still
/// act in firmware until its late reply retires the slot.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_power_read(io: &mut PmuIo<'_, '_>) -> Option<u32> {
    let (mask, count) = (*field!(io, status_shape))?;
    let (st, cpuctl) = if pmu_write_copy_out(io, mask, count).is_ok() {
        let saved = *field!(io, budget);
        *field!(io, budget) = None;
        let sent = pmu_send_built(io, gv100_pmu_tables::COPY_OUT_CMD);
        *field!(io, budget) = saved;
        sent
    } else {
        (0x8000_00c0, 0)
    };
    let record = if st == 0 && cpuctl & 0x10 == 0 {
        pmu_status_record(io)
    } else {
        None
    };
    if record.is_none() {
        *field!(io, status_shape) = None;
        let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
        unsafe { nv_rs_pmu_power_log(gpu_id, 8, st, cpuctl, 0) };
    }
    record.map(|(mw, _)| mw)
}

/// Dry-runs every VBIOS group serializer before touching BAR2 or the live PMU,
/// returning `Err(group_index + 1)` on the first malformed table so bring-up fails
/// cleanly before any partial SET sequence is sent.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_validate_groups(vb: &gv100_pmu_tables::Vbios<'_>) -> Result<(), u32> {
    let mut g = 0usize;
    while g < gv100_pmu_tables::GROUPS.len() {
        if gv100_pmu_tables::emit(vb, g, &mut |_, _| {}).is_none() {
            return Err((g as u32) + 1);
        }
        g += 1;
    }
    Ok(())
}

/// Stock's boot sequence, built: the nine groups, each followed by its SET request, then
/// three PWR_DEVICE copy-outs 1 s apart (as stock). Stops at the first failed command or
/// halted PMU. Returns the commands completed; on success the copy-out shape is stored
/// for `pmu_power_read`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_upload_groups_sequence(
    io: &mut PmuIo<'_, '_>,
    gpu_id: u32,
    vb: &gv100_pmu_tables::Vbios<'_>,
) -> Option<(u32, u16, u32)> {
    let log = |stage: u32, a: u32, b: u32, c: u32| unsafe {
        nv_rs_pmu_power_log(gpu_id, stage, a, b, c);
    };
    let Some((mask, count)) = gv100_pmu_tables::pwr_device_status_shape(vb) else {
        log(2, 0xffff, 0, 0);
        log(7, 0, 0, 0);
        return None;
    };
    if let Err(bad_group) = pmu_validate_groups(vb) {
        log(3, bad_group, 4, 0);
        log(7, 0, 0, 0);
        return None;
    }
    log(2, mask, u32::from(count), 0);
    let sets = gv100_pmu_tables::GROUPS.len() as u32;
    let mut k = 0u32;
    while k < sets {
        if let Err(e) = pmu_write_group(io, vb, k as usize) {
            log(3, k + 1, e, 0);
            log(7, k, 0, 0);
            return None;
        }
        let (st, cpuctl) = pmu_send_built(io, k as usize);
        // Stage 4: (command number attempted, status, CPUCTL).
        log(4, k + 1, st, cpuctl);
        if st != 0 || cpuctl & 0x10 != 0 {
            if cpuctl & 0x10 != 0 {
                pmu_log_halt_icd(io, gpu_id);
            }
            log(7, k, 0, 0);
            return None;
        }
        k += 1;
    }
    Some((mask, count, k))
}

/// Uploads the VFE/PMGR board-object groups before `RM_PMU_UNIT_VOLT` startup (`VFE -> PMGR -> VOLT`).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_power_upload_groups(io: &mut PmuIo<'_, '_>) -> Option<(u32, u16, u32)> {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    // Taken here, so the image is freed when this returns.
    let Some(captured) = field!(io, pmu_vbios).take() else {
        // Stage 1, code 8: VBIOS capture was skipped (e.g. PMU already running at init_locked)
        // or failed earlier; PMU power fallback cannot upload VBIOS tables.
        unsafe { nv_rs_pmu_power_log(gpu_id, 1, 8, 0, 0) };
        return None;
    };
    let Some(vb) = gv100_pmu_tables::Vbios::new(
        captured.bytes(),
        captured.bit,
        captured.base,
        captured.expansion,
    ) else {
        // Diagnostics: non-overlapping BIT header fields (header_size, token_size,
        // token_count, 'P' token version) in `a`; PDE image-list len + base flag in `b`.
        let img = captured.bytes();
        let b = captured.bit as usize;
        let hdr = |i: usize| img.get(b + i).copied().unwrap_or(0) as u32;
        let packed = (hdr(8) << 24)
            | (hdr(9) << 16)
            | (hdr(10) << 8)
            | (captured.p_version & 0xff);
        let summary = (captured.len as u32).min(0x0fff_ffff)
            | (u32::from(captured.base != 0) << 28);
        unsafe { nv_rs_pmu_power_log(gpu_id, 2, 0xffff, packed, summary) };
        return None;
    };
    let saved = *field!(io, budget);
    *field!(io, budget) = None;
    let res = pmu_upload_groups_sequence(io, gpu_id, &vb);
    *field!(io, budget) = saved;
    res
}

/// Runs optional PMGR power copy-out polling after `RM_PMU_UNIT_VOLT` startup so a PMGR
/// copy-out timeout cannot mark the shared FBQ transport failed before VOLT initializes.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_power_poll_status(io: &mut PmuIo<'_, '_>, mask: u32, count: u16, mut k: u32) {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    let log = |stage: u32, a: u32, b: u32, c: u32| unsafe {
        nv_rs_pmu_power_log(gpu_id, stage, a, b, c);
    };
    let saved = *field!(io, budget);
    *field!(io, budget) = None;
    let target = k.saturating_add(3);
    let mut mw = 0u32;
    let mut completed_all = true;
    while k < target {
        if pmu_write_copy_out(io, mask, count).is_err() {
            log(3, k + 1, 0xc0, 0);
            completed_all = false;
            break;
        }
        let (st, cpuctl) = pmu_send_built(io, gv100_pmu_tables::COPY_OUT_CMD);
        log(4, k + 1, st, cpuctl);
        if st != 0 || cpuctl & 0x10 != 0 {
            if cpuctl & 0x10 != 0 {
                pmu_log_halt_icd(io, gpu_id);
            }
            completed_all = false;
            break;
        }
        k += 1;
        // Stock reads the record about 1 s after each copy-out.
        let mut t = 0;
        while t < 1000 {
            unsafe { nv_rs_os_busy_us(1_000) };
            t += 1;
        }
        let (p, a) = pmu_status_record(io).unwrap_or((0, 0));
        mw = p;
        log(5, k, p, a);
    }
    if completed_all {
        *field!(io, status_shape) = Some((mask, count));
    }
    *field!(io, budget) = saved;
    log(7, k, mw, 0);
}

#[cfg(not(nv_rs_edu_guest))]
#[allow(dead_code)]
#[inline(never)]
fn runtime_pmu_pmgr_init(io: &mut PmuIo<'_, '_>) -> bool {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    let saved_budget = *field!(io, budget);
    *field!(io, budget) = None;

    let mut load_rpc = pmu_pmgr::build_pmgr_load_rpc(0);
    let load_res = {
        let transport = field!(io, transport);
        transport.execute(io, &mut load_rpc)
    };
    let load_st = match load_res {
        Ok(st) => st.0,
        Err(st) => st.0,
    };

    let (poll_st, ch0_mw, ch7_mw) = if load_st == 0 {
        let rpc = field!(io, pmgr_rpc_buf);
        pmu_pmgr::init_pwr_monitor_status_rpc(rpc, 0x0000_0083);
        let res = {
            let transport = field!(io, transport);
            transport.execute(io, rpc)
        };
        let pst = match res {
            Ok(st) => st.0,
            Err(st) => st.0,
        };
        let c0 = pmu_pmgr::parse_pwr_channel_status(rpc, 0)
            .map(|r| r.pwr_avg_mw)
            .unwrap_or(0);
        let c7 = pmu_pmgr::parse_pwr_channel_status(rpc, 7)
            .map(|r| r.pwr_avg_mw)
            .unwrap_or(0);
        (pst, c0, c7)
    } else {
        (0xffff, 0, 0)
    };

    *field!(io, budget) = saved_budget;
    unsafe {
        nv_rs_pmgr_power_log(gpu_id, load_st, poll_st, ch0_mw, ch7_mw);
    }
    load_st == 0 && poll_st == 0 && (ch7_mw >= 10_000 || ch0_mw >= 10_000)
}

#[cfg(not(nv_rs_edu_guest))]
#[allow(dead_code)]
#[inline(never)]
fn runtime_pmu_pmgr_poll(io: &mut PmuIo<'_, '_>) -> Option<u32> {
    let saved_budget = *field!(io, budget);
    *field!(io, budget) = None;
    let rpc = field!(io, pmgr_rpc_buf);
    pmu_pmgr::init_pwr_monitor_status_rpc(rpc, 0x0000_0083);
    let ok = {
        let transport = field!(io, transport);
        matches!(transport.execute(io, rpc), Ok(NvStatus::OK))
    };
    *field!(io, budget) = saved_budget;
    if !ok {
        return None;
    }
    let ch7 = pmu_pmgr::parse_pwr_channel_status(rpc, 7)
        .map(|r| r.pwr_avg_mw)
        .unwrap_or(0);
    if (10_000..=350_000).contains(&ch7) {
        return Some(ch7);
    }
    let ch0 = pmu_pmgr::parse_pwr_channel_status(rpc, 0)
        .map(|r| r.pwr_avg_mw)
        .unwrap_or(0);
    if (10_000..=350_000).contains(&ch0) {
        return Some(ch0);
    }
    None
}

#[cfg(not(nv_rs_edu_guest))]
fn pmu_log_halt_icd(io: &mut PmuIo<'_, '_>, gpu_id: u32) {
    let mut icd = |i: u32| {
        let _ = io.registers.write32(0x0010_a200, (i << 8) | 8);
        io.registers.read32(0x0010_a20c).unwrap_or(0xffff_ffff)
    };
    let (pc, sp, r14) = (icd(0x15), icd(0x14), icd(0xe));
    unsafe { nv_rs_pmu_power_log(gpu_id, 6, pc, sp, r14) };
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_stage_volt_group(
    io: &mut PmuIo<'_, '_>,
    surface_off: u32,
    region_size: u32,
    hdr: &[u8],
    ent: &[u8],
) -> bool {
    let Ok(base) = io.surface_at(surface_off, region_size as usize) else {
        return false;
    };
    if io.bar2_bytes(base, region_size as usize, |_| black_box(0)).is_err() {
        return false;
    }
    if io.bar2_bytes(base, hdr.len(), |i| black_box(hdr[i])).is_err() {
        return false;
    }
    if ent.is_empty() {
        return true;
    }
    let Ok(ent_at) = io.surface_at(surface_off + hdr.len() as u32, ent.len()) else {
        return false;
    };
    io.bar2_bytes(ent_at, ent.len(), |i| black_box(ent[i])).is_ok()
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_exec_unit_grp_rpc(
    io: &mut PmuIo<'_, '_>,
    gpu_id: u32,
    unit_id: u8,
    class_id: u8,
    copy_out: bool,
    scratch_bytes: usize,
) -> u32 {
    let mut rpc = pmu_volt::build_unit_boardobjgrp_rpc(unit_id, class_id, copy_out);
    let st = match {
        let transport = field!(io, transport);
        transport.execute_with_scratch(io, pmu_fbq::Queue::Low, &mut rpc, scratch_bytes)
    } {
        Ok(NvStatus::OK) => 0,
        Ok(st) => (st.0 & 0x7f).max(1),
        Err(st) => 0x80 | (st.0 & 0x7f),
    };
    if st != 0 && io.registers.read32(0x0010_a100).unwrap_or(0) & 0x10 != 0 {
        pmu_log_halt_icd(io, gpu_id);
    }
    st
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn pmu_exec_volt_grp_rpc(
    io: &mut PmuIo<'_, '_>,
    gpu_id: u32,
    class_id: u8,
    copy_out: bool,
    scratch_bytes: usize,
) -> u32 {
    pmu_exec_unit_grp_rpc(
        io,
        gpu_id,
        pmu_volt::UNIT_VOLT,
        class_id,
        copy_out,
        scratch_bytes,
    )
}

/// Uploads `THERM_DEVICE[0]` (internal GPU TSENSE, `0x22`) and `THERM_CHANNEL[0..16]`
/// (`0x23`, bound to `THERM_DEVICE[0]`) to `RM_PMU_UNIT_THERM` (`0x14`).
///
/// Required before `VOLT_LOAD` whenever `PWR_DEVICE_BA14HW` + `PWR_EQUATION_LEAKAGE`
/// are active (`v100_pmu_power=1`): after `VOLT_SET_VOLTAGE` updates the rail, PMGR
/// invokes `voltRailGetLeakage` (`0x258bf`) -> `pwrEquationLeakageEvaluate` (`0x19b1a`),
/// which halts at `0x19b80` if `Therm.thermChannels[thermChannelIdx]` is absent.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_therm_load(io: &mut PmuIo<'_, '_>, gpu_id: u32) -> u32 {
    let mut td_hdr = [0u8; pmu_volt::THERM_DEVICE_HDR_BYTES];
    pmu_volt::write_therm_device_grp_hdr(&mut td_hdr, 0x01);
    let mut td_ent = [0u8; pmu_volt::THERM_DEVICE_ENTRY_BYTES];
    pmu_volt::write_therm_device_gpu_entry(&mut td_ent);
    if !pmu_stage_volt_group(
        io,
        pmu_volt::SS_OFF_THERM_DEVICE_SET,
        pmu_volt::SS_SIZE_THERM_DEVICE_SET,
        &td_hdr,
        &td_ent,
    ) {
        return 0x86;
    }
    let td_st = pmu_exec_unit_grp_rpc(
        io,
        gpu_id,
        pmu_volt::UNIT_THERM,
        pmu_volt::CLASS_THERM_DEVICE,
        false,
        pmu_volt::THERM_DEVICE_ENTRY_BYTES,
    );
    if td_st != 0 {
        return td_st;
    }

    let mask = (1u32 << pmu_volt::THERM_CHANNEL_SLOTS) - 1;
    let mut tc_hdr = [0u8; pmu_volt::THERM_CHANNEL_HDR_BYTES];
    pmu_volt::write_therm_channel_grp_hdr(&mut tc_hdr, mask);
    if !pmu_stage_volt_group(
        io,
        pmu_volt::SS_OFF_THERM_CHANNEL_SET,
        pmu_volt::SS_SIZE_THERM_CHANNEL_SET,
        &tc_hdr,
        &[],
    ) {
        return 0x87;
    }
    let mut tc_ent = [0u8; pmu_volt::THERM_CHANNEL_ENTRY_BYTES];
    pmu_volt::write_therm_channel_device_entry(&mut tc_ent, 0);
    let mut slot = 0usize;
    while slot < pmu_volt::THERM_CHANNEL_SLOTS {
        let off = pmu_volt::SS_OFF_THERM_CHANNEL_SET
            + (pmu_volt::THERM_CHANNEL_HDR_BYTES + slot * pmu_volt::THERM_CHANNEL_ENTRY_BYTES)
                as u32;
        let ok = io
            .surface_at(off, tc_ent.len())
            .and_then(|at| io.bar2_bytes(at, tc_ent.len(), |i| black_box(tc_ent[i])))
            .is_ok();
        if !ok {
            return 0x87;
        }
        slot += 1;
    }
    pmu_exec_unit_grp_rpc(
        io,
        gpu_id,
        pmu_volt::UNIT_THERM,
        pmu_volt::CLASS_THERM_CHANNEL,
        false,
        pmu_volt::THERM_CHANNEL_ENTRY_BYTES,
    )
}

/// Queries live `VOLT_RAIL[0]` status via `BOARDOBJ_GRP_CMD` (`bCopyOut = 1`,
/// `_nv060968rm` `0x9cafa3`, PMU `0x24d8c` -> `0x2499a`) and logs stage 9
/// `(status, max_limit_uv, cur_uv)` so we verify `[pRail + 0x3c] != 0` before any
/// `VOLT_SET_VOLTAGE` RPC touches the VRM.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_volt_rail_status(
    io: &mut PmuIo<'_, '_>,
    gpu_id: u32,
) -> (u32, Option<pmu_volt::VoltRailStatus>) {
    let mut hdr = [0u8; pmu_volt::VOLT_RAIL_STATUS_HDR_BYTES];
    pmu_volt::write_volt_rail_status_grp_hdr(&mut hdr, 0x01);
    if !pmu_stage_volt_group(
        io,
        pmu_volt::SS_OFF_VOLT_RAIL_GET_STATUS,
        pmu_volt::SS_SIZE_VOLT_RAIL_GET_STATUS,
        &hdr,
        &[],
    ) {
        unsafe { nv_rs_pmu_power_log(gpu_id, 9, 0x84, 0, 0) };
        return (0x84, None);
    }
    let st = pmu_exec_volt_grp_rpc(
        io,
        gpu_id,
        pmu_volt::CLASS_VOLT_RAIL,
        true,
        pmu_volt::VOLT_RAIL_STATUS_ENTRY_BYTES,
    );
    if st != 0 {
        unsafe { nv_rs_pmu_power_log(gpu_id, 9, st, 0, 0) };
        return (st, None);
    }
    let mut entry = [0u8; pmu_volt::VOLT_RAIL_STATUS_ENTRY_BYTES];
    let read_ok = io
        .surface_at(
            pmu_volt::SS_OFF_VOLT_RAIL_GET_STATUS + pmu_volt::VOLT_RAIL_STATUS_HDR_BYTES as u32,
            entry.len(),
        )
        .and_then(|at| io.bar2_read_bytes(at, &mut entry))
        .is_ok();
    if !read_ok {
        unsafe { nv_rs_pmu_power_log(gpu_id, 9, 0x85, 0, 0) };
        return (0x85, None);
    }
    let status = pmu_volt::parse_volt_rail_status_entry(&entry);
    unsafe { nv_rs_pmu_power_log(gpu_id, 9, 0, status.max_limit_uv, status.cur_uv) };
    (0, Some(status))
}

/// Queries the live LOGIC rail voltage via `VOLT_RAIL_GET_VOLTAGE` RPC (`unit=0x0e, func=4`)
/// and returns `Some(uv)` when the reading is within `[500 mV, 1200 mV]`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_volt_get_live_uv(io: &mut PmuIo<'_, '_>) -> Option<u32> {
    let mut get_rpc = pmu_volt::build_volt_rail_get_voltage_rpc(0);
    if {
        let transport = field!(io, transport);
        matches!(transport.execute(io, &mut get_rpc), Ok(NvStatus::OK))
    } {
        let uv = pmu_volt::parse_volt_rail_get_voltage_reply(&get_rpc);
        (500_000..=1_200_000).contains(&uv).then_some(uv)
    } else {
        None
    }
}

#[inline]
fn vbios_vf_volt_bounds(
    vbios_vf: Option<nv_rs_core::gpu::gv100_pmu_tables::Gv100VbiosVfProfile>,
) -> (u32, u32) {
    vbios_vf.map_or(
        (pmu_volt::MIN_SAFE_VOLT_UV, pmu_volt::MAX_SAFE_VOLT_UV),
        |vf| (vf.volt_min_uv, vf.volt_max_uv),
    )
}

/// Ensures the live LOGIC rail meets the calibrated voltage required for `target_ndiv`,
/// stepping up via PMU VOLT when needed and updating `pending_pmu_volt` + `live_volt_uv`.
/// Returns `false` if the VBIOS ceiling cannot authorize `target_ndiv` or the rail step
/// cannot be confirmed. Packs `(vbios_vmin, vbios_vmax)` and `(override_uv, target_ndiv)` into
/// two `u64` registers so the call fits in 6 integer registers with zero stack pushes.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_volt_ensure_for_ndiv(
    regs: &mut LockedGpuRegisters,
    parts_ptr: *mut Parts<'_>,
    vbios_bounds_packed: u64,
    override_and_ndiv: u64,
    pending_pmu_volt: &mut Option<crate::gpu::PendingPmuVoltRestore>,
    live_volt_uv: &mut Option<u32>,
) -> bool {
    let vbios_vmin = (vbios_bounds_packed >> 32) as u32;
    let vbios_vmax = vbios_bounds_packed as u32;
    let override_uv = (override_and_ndiv >> 32) as u32;
    let target_ndiv = override_and_ndiv as u16;
    let base_floor = pending_pmu_volt
        .map_or(vbios_vmin, |p| p.target_uv.max(vbios_vmin))
        .min(vbios_vmax);
    let dst_v = if override_uv != 0 {
        pmu_volt::clamp_safe_volt_uv(override_uv)
    } else {
        let Some(v) = pmu_volt::required_volt_uv_for_ndiv(target_ndiv, base_floor, vbios_vmax)
        else {
            return false;
        };
        v
    };
    if live_volt_uv.is_none_or(|cur_v| dst_v > cur_v) {
        let mut pio = PmuIo {
            registers: &mut *regs,
            parts: unsafe { &mut *parts_ptr },
        };
        *live_volt_uv = runtime_pmu_volt_step_live(&mut pio, *live_volt_uv, dst_v);
        if let (Some(new_v), Some(pv)) = (*live_volt_uv, pending_pmu_volt.as_mut()) {
            pv.cur_uv = pv.cur_uv.max(new_v);
            regs.retain_gv100_pmu_volt(*pv);
        }
    }
    live_volt_uv.is_some_and(|v| v >= dst_v)
}
/// Steps the live LOGIC rail voltage toward `target_uv` in `<= 25 mV` increments.
///
/// If `cur_uv` is `None` (from an earlier ambiguous reply), reconciles the actual rail first
/// via `VOLT_RAIL_GET_VOLTAGE`. If any `VOLT_SET_VOLTAGE` reply fails/is ambiguous, reconciles
/// the live rail via `VOLT_RAIL_GET_VOLTAGE` and returns `None` if reconciliation fails so
/// callers never authorize an upward clock step against a stale higher voltage estimate.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_volt_step_live(
    io: &mut PmuIo<'_, '_>,
    cur_uv: Option<u32>,
    target_uv: u32,
) -> Option<u32> {
    let clamped = pmu_volt::clamp_safe_volt_uv(target_uv);
    let saved_budget = *field!(io, budget);
    *field!(io, budget) = None;
    let mut cur_uv = match cur_uv {
        Some(v) => v,
        None => match runtime_pmu_volt_get_live_uv(io) {
            Some(v) => v,
            None => {
                *field!(io, budget) = saved_budget;
                return None;
            }
        },
    };
    let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    let (_, rail_status) = runtime_pmu_volt_rail_status(io, gpu_id);
    let Some(max_limit_uv) = rail_status.map(|s| s.max_limit_uv) else {
        *field!(io, budget) = saved_budget;
        return Some(cur_uv);
    };
    let mut steps = 0u32;
    let mut result = Some(cur_uv);
    while cur_uv != clamped && steps < 16 {
        // Validate the exact RPC-encoded voltage (after clamp_safe_volt_uv) against both the
        // 25 mV per-step bound and the live rail ceiling in both upward and downward directions,
        // matching teardown rollback so an out-of-range reading can never issue a > 25 mV jump.
        let encoded_uv = pmu_volt::clamp_safe_volt_uv(pmu_volt::next_volt_step_uv(cur_uv, clamped));
        if encoded_uv == cur_uv
            || encoded_uv.abs_diff(cur_uv) > pmu_volt::MAX_VOLT_STEP_UV
            || !pmu_volt::volt_rail_max_limit_allows(max_limit_uv, encoded_uv)
        {
            break;
        }
        let rpc = field!(io, volt_rpc_buf);
        pmu_volt::init_volt_set_voltage_rpc(
            rpc,
            pmu_volt::VOLT_CLIENT_PERF_CORE_VF_SEQ,
            0,
            encoded_uv,
        );
        let ok = {
            let transport = field!(io, transport);
            matches!(transport.execute(io, rpc), Ok(NvStatus::OK))
        };
        if !ok {
            // Reconcile the live rail after an ambiguous SET reply so a downward SET that
            // executed without a reply cannot leave a stale higher voltage estimate.
            result = runtime_pmu_volt_get_live_uv(io);
            break;
        }
        cur_uv = encoded_uv;
        result = Some(cur_uv);
        unsafe { nv_rs_os_busy_us(2_000) };
        steps += 1;
    }
    *field!(io, budget) = saved_budget;
    result
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_volt_load(io: &mut PmuIo<'_, '_>, floor_boot_uv: Option<u32>) -> (u32, u32) {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    let pwm0 = io.registers.read32(0x0002_0340).unwrap_or(u32::MAX);
    let pwm1 = io.registers.read32(0x0002_0344).unwrap_or(u32::MAX);
    let Some(measured_uv) = nv_rs_core::gpu::gv100_p0_boost::vid_pwm_to_rail_uv(pwm0, pwm1) else {
        return (0x80, 0x80);
    };
    let raw_period = pwm0 & 0x0fff;
    let hw_boot_uv = match floor_boot_uv {
        Some(floor) => measured_uv.min(floor),
        None => measured_uv,
    };

    // Upload THERM_DEVICE[0] (GPU TSENSE) + THERM_CHANNEL[0..16] before VOLT_LOAD so
    // PMGR's BA14HW / PWR_EQUATION_LEAKAGE evaluator (`0x19b72`) never halts after a
    // live voltage change.
    let therm_st = runtime_pmu_therm_load(io, gpu_id);
    if therm_st != 0 {
        return (therm_st, 0x0800_0000 | (therm_st & 0xff));
    }

    let mut dev_hdr = [0u8; pmu_volt::VOLT_DEVICE_HDR_BYTES];
    pmu_volt::write_volt_device_grp_hdr(&mut dev_hdr, 0x01);
    let mut dev_ent = [0u8; pmu_volt::VOLT_DEVICE_ENTRY_BYTES];
    pmu_volt::write_volt_device_pwm_entry(&mut dev_ent, raw_period, 300_000, 1_000_000);
    if !pmu_stage_volt_group(
        io,
        pmu_volt::SS_OFF_VOLT_DEVICE_SET,
        pmu_volt::SS_SIZE_VOLT_DEVICE_SET,
        &dev_hdr,
        &dev_ent,
    ) {
        return (0x81, 0x81);
    }
    let dev_st = pmu_exec_volt_grp_rpc(
        io,
        gpu_id,
        pmu_volt::CLASS_VOLT_DEVICE,
        false,
        pmu_volt::VOLT_DEVICE_ENTRY_BYTES,
    );
    if dev_st != 0 {
        return (dev_st, dev_st & 0xff);
    }

    let mut rail_hdr = [0u8; pmu_volt::VOLT_RAIL_HDR_BYTES];
    pmu_volt::write_volt_rail_grp_hdr(&mut rail_hdr, 0x01, 0x01);
    let mut rail_ent = [0u8; pmu_volt::VOLT_RAIL_ENTRY_BYTES];
    pmu_volt::write_volt_rail_logic_entry(&mut rail_ent, hw_boot_uv);
    if !pmu_stage_volt_group(
        io,
        pmu_volt::SS_OFF_VOLT_RAIL_SET,
        pmu_volt::SS_SIZE_VOLT_RAIL_SET,
        &rail_hdr,
        &rail_ent,
    ) {
        return (0x82, 0x82 << 8);
    }
    let rail_st = pmu_exec_volt_grp_rpc(
        io,
        gpu_id,
        pmu_volt::CLASS_VOLT_RAIL,
        false,
        pmu_volt::VOLT_RAIL_ENTRY_BYTES,
    );
    if rail_st != 0 {
        return (rail_st, (rail_st & 0xff) << 8);
    }
    // Second `CLASS_VOLT_RAIL` SET updates rail 0 in-place with `objSlots == 1 != 0`,
    // causing PMU `voltRailBoardObjGrpSet` (`0x25d43..0x25d47`) to invoke
    // `voltRailsDynamicUpdate(bVfeEvaluate = 0)` (`0x24cb5` -> `0x2461d`) and populate
    // `[pRail + 0x3c]` (`voltMaxLimituV = 0xffff_ffff`), avoiding the 0 uV clamp in
    // `voltPolicySetVoltage_SINGLE_RAIL` (`0x254fe` -> `0x2550b`).
    let rail_upd_st = pmu_exec_volt_grp_rpc(
        io,
        gpu_id,
        pmu_volt::CLASS_VOLT_RAIL,
        false,
        pmu_volt::VOLT_RAIL_ENTRY_BYTES,
    );
    if rail_upd_st != 0 {
        return (rail_upd_st, 0x0400_0000 | ((rail_upd_st & 0xff) << 8));
    }

    let mut pol_hdr = [0u8; pmu_volt::VOLT_POLICY_HDR_BYTES];
    pmu_volt::write_volt_policy_grp_hdr(&mut pol_hdr, 0x01, 0x00);
    let mut pol_ent = [0u8; pmu_volt::VOLT_POLICY_ENTRY_BYTES];
    pmu_volt::write_volt_policy_single_rail_entry(&mut pol_ent, 0x00);
    if !pmu_stage_volt_group(
        io,
        pmu_volt::SS_OFF_VOLT_POLICY_SET,
        pmu_volt::SS_SIZE_VOLT_POLICY_SET,
        &pol_hdr,
        &pol_ent,
    ) {
        return (0x83, 0x83 << 16);
    }
    let pol_st = pmu_exec_volt_grp_rpc(
        io,
        gpu_id,
        pmu_volt::CLASS_VOLT_POLICY,
        false,
        pmu_volt::VOLT_POLICY_ENTRY_BYTES,
    );
    if pol_st != 0 {
        return (pol_st, (pol_st & 0xff) << 16);
    }

    let mut load_rpc = pmu_volt::build_volt_load_rpc();
    let load_st = match {
        let transport = field!(io, transport);
        transport.execute(io, &mut load_rpc)
    } {
        Ok(NvStatus::OK) => 0,
        Ok(st) => (st.0 & 0x7f).max(1),
        Err(st) => 0x80 | (st.0 & 0x7f),
    };
    if load_st != 0 && io.registers.read32(0x0010_a100).unwrap_or(0) & 0x10 != 0 {
        pmu_log_halt_icd(io, gpu_id);
    }
    (load_st, load_st)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_volt_init_and_scale(
    io: &mut PmuIo<'_, '_>,
    target_uv: u32,
) -> pmu_volt::PmuVoltInitResult {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
    let pwm_before_res = io.registers.read32(0x0002_0344);
    let pwm_before = pwm_before_res.unwrap_or(0);
    let target_uv = pmu_volt::clamp_safe_volt_uv(target_uv);
    if target_uv <= pmu_volt::MIN_SAFE_VOLT_UV {
        return pmu_volt::PmuVoltInitResult {
            raised: false,
            volt_ambig_or_changed: false,
            verified_uv: None,
            rollback_uv: pmu_volt::BOOT_VOLT_UV,
            orig_uv: pmu_volt::BOOT_VOLT_UV,
            loaded: false,
        };
    }

    let saved_budget = *field!(io, budget);
    *field!(io, budget) = None;

    // 1) Upload VOLT_DEVICE[0] (PWM VID0), VOLT_RAIL[0] (LOGIC), and VOLT_POLICY[0] (SINGLE_RAIL)
    //    BOARDOBJGRP headers + entry[0] structs to their exact 580.178.04 GV100 super-surface
    //    offsets (`_nv060941rm`, `_nv060968rm`, `_nv060945rm`) and issue `VOLT_LOAD` (`_nv060702rm`).
    let (load_st, diag_load_st) = runtime_pmu_volt_load(io, None);
    let volt_loaded = load_st == 0 && diag_load_st == 0;

    // 2) Query current boot rail 0 (LOGIC) voltage (`_nv060955rm`, unit=0x0e, func=4)
    //    only when VOLT_LOAD succeeded so a failed setup never risks timing out a GET and
    //    poisoning the shared FBQ transport. Require a verified baseline inside
    //    `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]` before issuing any `VOLT_SET_VOLTAGE` RPC
    //    so the saved rollback target always has a supported inverse (800 mV floor).
    let (get_st, measured_boot_uv) = if volt_loaded {
        let mut get_rpc = pmu_volt::build_volt_rail_get_voltage_rpc(0);
        let st = match {
            let transport = field!(io, transport);
            transport.execute(io, &mut get_rpc)
        } {
            Ok(st) => st.0,
            Err(st) => st.0,
        };
        let measured = if st == 0 {
            let uv = pmu_volt::parse_volt_rail_get_voltage_reply(&get_rpc);
            (pmu_volt::MIN_SAFE_VOLT_UV..=pmu_volt::MAX_SAFE_VOLT_UV)
                .contains(&uv)
                .then_some(uv)
        } else {
            None
        };
        (st, measured)
    } else {
        (0xffffu32, None)
    };
    let boot_uv = measured_boot_uv.unwrap_or(pmu_volt::BOOT_VOLT_UV);

    // 3) Smoothly step LOGIC rail voltage UP toward `target_uv` in <= 25 mV increments
    //    via `VOLT_SET_VOLTAGE` (`_nv060974rm`, unit=0x0e, func=2). Never step voltage
    //    DOWN during startup before P0 clocks are verified; teardown owns rollback.
    //    Track `set_submitted` separately from `set_st == 0` so an ambiguous SET reply
    //    timeout still retains a rollback record for reconciliation.
    let mut cur_uv = boot_uv;
    let mut last_submitted_uv = boot_uv;
    let mut set_submitted = false;
    let mut set_st = 0xffffu32;
    if volt_loaded && measured_boot_uv.is_some() && target_uv > boot_uv {
        // Mandatory pre-SET gate: read live `VOLT_RAIL[0]` status from the PMU and
        // confirm `[pRail + 0x3c]` (`max_limit_uv`) allows `target_uv` before sending
        // any `VOLT_SET_VOLTAGE` RPC.
        let (rail_status_st, rail_status) = runtime_pmu_volt_rail_status(io, gpu_id);
        let rail_limit_ok = matches!(
            rail_status,
            Some(s) if pmu_volt::volt_rail_max_limit_allows(s.max_limit_uv, target_uv)
        );
        if !rail_limit_ok {
            set_st = if rail_status_st != 0 {
                0xee00 | (rail_status_st & 0xff)
            } else {
                0xeeff
            };
        } else {
            let mut steps = 0u32;
            while cur_uv < target_uv && steps < 16 {
                let next_uv = pmu_volt::next_volt_step_uv(cur_uv, target_uv);
                if next_uv <= cur_uv {
                    break;
                }
                let rpc = field!(io, volt_rpc_buf);
                pmu_volt::init_volt_set_voltage_rpc(
                    rpc,
                    pmu_volt::VOLT_CLIENT_PERF_CORE_VF_SEQ,
                    0,
                    next_uv,
                );
                let (exec_res, published) = {
                    let transport = field!(io, transport);
                    let res = transport.execute(io, rpc);
                    (res, transport.last_execute_published())
                };
                if published {
                    set_submitted = true;
                    last_submitted_uv = next_uv;
                }
                set_st = match exec_res {
                    Ok(st) => st.0,
                    Err(st) => st.0,
                };
                if set_st != 0 {
                    if io.registers.read32(0x0010_a100).unwrap_or(0) & 0x10 != 0 {
                        pmu_log_halt_icd(io, gpu_id);
                    }
                    break;
                }
                cur_uv = next_uv;
                unsafe {
                    nv_rs_os_busy_us(2_000);
                }
                steps += 1;
            }
        }
    }

    *field!(io, budget) = saved_budget;
    let pwm_after_res = io.registers.read32(0x0002_0344);
    let pwm_after = pwm_after_res.unwrap_or(0);
    unsafe {
        nv_rs_volt_scale_log(
            gpu_id,
            diag_load_st,
            get_st,
            set_st,
            boot_uv,
            target_uv,
            pwm_before,
            pwm_after,
        );
    }
    let pwm_before_valid = pwm_before_res.is_ok()
        && pwm_before != u32::MAX
        && (pwm_before & 0xffff_0000) != 0xbadf_0000;
    let pwm_after_valid = pwm_after_res.is_ok()
        && pwm_after != u32::MAX
        && (pwm_after & 0xffff_0000) != 0xbadf_0000;
    let pwm_increased =
        pwm_before_valid && pwm_after_valid && (pwm_after & 0x0fff) > (pwm_before & 0x0fff);
    pmu_volt::build_pmu_volt_init_result(
        volt_loaded,
        measured_boot_uv,
        cur_uv,
        last_submitted_uv,
        set_submitted,
        set_st,
        pwm_increased,
    )
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn runtime_pmu_volt_restore_to(
    io: &mut PmuIo<'_, '_>,
    pending_cur_uv: u32,
    target_uv: u32,
    pmu_volt_loaded: bool,
) -> Result<(), u32> {
    let target_uv = pmu_volt::clamp_safe_volt_uv(target_uv);
    let saved_budget = *field!(io, budget);
    *field!(io, budget) = None;
    if !pmu_volt_loaded {
        let (load_st, diag_load_st) = runtime_pmu_volt_load(io, Some(target_uv));
        if load_st != 0 || diag_load_st != 0 {
            *field!(io, budget) = saved_budget;
            return Err(pending_cur_uv);
        }
    }
    // Always start the downward ramp from a verified live PMU rail reading rather than a
    // stale retained estimate; if unavailable, keep rollback pending and issue no SETs.
    let live_uv = runtime_pmu_volt_get_live_uv(io);
    let Some(mut cur_uv) = live_uv else {
        *field!(io, budget) = saved_budget;
        return Err(pending_cur_uv);
    };
    let mut steps = 0u32;
    let mut step_ok = true;
    // Skip SETs only when the live reading is already strictly within one 6,250 uV PWM
    // quantum of `target_uv` (so `725_000 -> 718_750`, a full 1-tick difference, still steps
    // all the way back to the exact boot PWM duty); otherwise verify `max_limit_uv` via
    // `GET_STATUS` and step safely in `<= 25 mV` increments in EITHER direction.
    if cur_uv.abs_diff(target_uv) >= pmu_volt::VOLT_STEP_UV {
        let gpu_id = unsafe { nv_rs_pci_gpu_id(io.registers.pci_token()) };
        let (_, rail_status) = runtime_pmu_volt_rail_status(io, gpu_id);
        let max_limit_uv = match rail_status {
            Some(s) => s.max_limit_uv,
            None => {
                step_ok = false;
                0
            }
        };
        while step_ok && cur_uv.abs_diff(target_uv) >= pmu_volt::VOLT_STEP_UV && steps < 32 {
            // Validate the step limit and rail ceiling against the voltage actually encoded by
            // `init_volt_set_voltage_rpc` (after `clamp_safe_volt_uv`) in either direction.
            let Some(encoded_uv) = pmu_volt::next_safe_restore_step_uv(cur_uv, target_uv) else {
                step_ok = false;
                break;
            };
            if !pmu_volt::volt_rail_max_limit_allows(max_limit_uv, encoded_uv) {
                step_ok = false;
                break;
            }
            let rpc = field!(io, volt_rpc_buf);
            pmu_volt::init_volt_set_voltage_rpc(
                rpc,
                pmu_volt::VOLT_CLIENT_PERF_CORE_VF_SEQ,
                0,
                encoded_uv,
            );
            let ok = {
                let transport = field!(io, transport);
                matches!(transport.execute(io, rpc), Ok(NvStatus::OK))
            };
            if !ok {
                step_ok = false;
                break;
            }
            cur_uv = encoded_uv;
            unsafe {
                nv_rs_os_busy_us(1_000);
            }
            steps += 1;
        }
    }
    // Require the verified final rail reading to land on the exact PWM quantum
    // (`< VOLT_STEP_UV` from `target_uv`) so `restore_gv100_p0` confirms the exact boot duty.
    let verified = if step_ok && cur_uv.abs_diff(target_uv) < pmu_volt::VOLT_STEP_UV {
        let final_uv = if steps > 0 {
            runtime_pmu_volt_get_live_uv(io)
        } else {
            Some(cur_uv)
        };
        match final_uv {
            Some(uv) if uv.abs_diff(target_uv) < pmu_volt::VOLT_STEP_UV => Ok(()),
            Some(uv) => Err(uv),
            None => Err(pending_cur_uv),
        }
    } else {
        Err(cur_uv)
    };
    *field!(io, budget) = saved_budget;
    verified
}
