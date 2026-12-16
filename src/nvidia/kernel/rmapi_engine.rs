//! Hardware `rmapi::channel::Engine` provider for a live GV100 GPU.
//!
//! Connects the verified RM API channel state machine (`nv_rs_core::rmapi::channel`)
//! to real GV100 hardware registers (BAR0 FIFO/CCSR/runlist/preempt/timer/bus flush)
//! and VRAM (instance blocks, USERD clear, runlist buffers, context buffers via the
//! BAR0 PRAMIN window `0x1700` / `0x700000`, saving and restoring `0x1700`).
use crate::irq::{IrqCallbacks, NONE, WAKE_THREAD};
use crate::kernel_vec::{AutoKernelVec, KernelVec};
use core::ffi::c_void;
use core::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::gr_global_buffers;
use nv_rs_core::gpu::gv100_irq_service::{
    clear_pgraph_exceptions_capturing, clear_pgraph_exceptions_into, FatalFaultSink,
    PgraphClearPhaseError, PgraphExceptionSummary, ServiceOutcome, StormGuardedServicer,
    PFIFO_INTR_0_PBDMA_INTR, PFIFO_INTR_0_RUNLIST_EVENT, PFIFO_SCHED_ERROR_CTXSW_TIMEOUT,
    PMC_BIT_PFIFO, PMC_BIT_PGRAPH, PMC_INTR_0, PMC_INTR_EN_SET_0, XID_FIFO_CTXSW_TIMEOUT, XVE_EOI,
};
use nv_rs_core::gpu::legacy_hal::{
    self,
    chip::{ChipId, ChipProfile as LegacyChipProfile},
    fifo as legacy_fifo, mmu_v1, mmu_v2_pascal, MmioOp,
};
use nv_rs_core::gpu::rc_recovery::{
    KernelMigManager, MigComputeInstance, MigGiProfile, MigGpuInstance,
};
use nv_rs_core::gpu::registers::RegisterIo;
use nv_rs_core::gpu::thermal_power::{
    ClockPerfTable, FanPolicyState, NvTemp, PowerPolicyState, ThermalPolicyState,
    ThermalThrottleLevel, NV_THERM_TEMP1_SENSOR_TSENSE_BASE,
};
use nv_rs_core::mmu::bar1_dynamic::{
    dual_pde_words, force_64k_for_aperture, huge_pde_words, leaf_pte,
    Bar1Chunk, Bar1PageSize, Bar1PteOp, DynamicBar1Allocator, BAR1_PAGE_2M, BAR1_PAGE_4K,
    BAR1_PAGE_64K, BAR1_SPARSE_ENTRY,
};
use nv_rs_core::mmu::bar2_setup::directory_pointer;
use nv_rs_core::mmu::ramin::Aperture;
use nv_rs_core::rmapi::channel::{
    ContextBuffer, Engine, GrObject, Instance, KernelIds, Phase, PromoteEntry, RamfcPolicy,
    RunlistOwner, CONTEXT_BUFFERS, RUNQUEUES,
};
use nv_rs_core::rmapi::memory::Extent;
use nv_rs_core::rmapi::slab::DynVec;
use nv_rs_core::rmapi::status;
use nv_rs_core::uvm::interface_dispatch::UvmPageDirectoryRoot;
use nv_rs_core::uvm::replayable_faults::{
    CoalescedFault, FaultPageMapper, ReplayType, ReplayableFaultRing, ServiceSummary,
};

unsafe extern "C" {
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_rmapi_userd_block_available(gpu_id: u32, block: u32, owner: u64) -> bool;
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_gv100_irq_diag_log(gpu_id: u32, kind: u32, a: u32, b: u32, c: u32, d: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pascal_tlb_ack() -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_pci_is_removed(pci: *mut c_void) -> bool;
    fn nv_rs_os_schedule_tick();
    fn nv_rs_live_pci_irq() -> bool;
    fn nv_rs_irq_bind(irq: *mut c_void, ops: *const IrqCallbacks, context: *mut c_void) -> i32;
    fn nv_rs_irq_arm(irq: *mut c_void) -> i32;
    fn nv_rs_irq_quiesce(irq: *mut c_void) -> i32;
    fn nv_rs_uvm_alloc_fault_ring(
        gpu_id: u32,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
        dev_out: *mut *mut c_void,
        entries_out: *mut u32,
    ) -> i32;
    fn nv_rs_uvm_free_fault_ring(dev_ptr: *mut c_void, cpu_ptr: *mut c_void, dma_addr: u64);
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_fault_poll_stop();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_pgraph_rc_reserve_slot(gpu_id: u32, mark_poll_retry: bool) -> u64;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_pgraph_rc_release_slots(gpu_id: u32, reservation_epoch: u64, slots: u32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_pgraph_rc_request_poll(gpu_id: u32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_schedule_pgraph_rc_fault(
        gpu_id: u32,
        runtime_gen: u64,
        inst_ptr: u64,
        xid_code: u32,
        ex_mask: u32,
        detail: u32,
        warp_esr: u32,
        reservation_epoch: u64,
    );
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_cancel_pgraph_rc_faults_for_inst(gpu_id: u32, inst_ptr: u64);
    fn nv_rs_runtime_request_gr_reset(pci: *mut c_void) -> i32;
    fn nv_rs_runtime_gr_reset_in_flight(pci: *mut c_void) -> bool;
    fn nv_rs_runtime_request_hshub_update(
        pci: *mut c_void,
        cfg0: u32,
        cfg1: u32,
        cfg2: u32,
        cfg6: u32,
    ) -> i32;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_nvlink_link_log(
        gpu_a: u32,
        link_a: u32,
        gpu_b: u32,
        link_b: u32,
        state_a: u32,
        state_b: u32,
    );
    fn nv_rs_nvlink_hshub_log(
        gpu_id: u32,
        peer_id: u32,
        link_mask: u32,
        cfg0: u32,
        cfg1: u32,
        cfg2: u32,
    );
}

static GOLDEN_SCRATCH_INST: AtomicU64 = AtomicU64::new(0);
static NEXT_RUNTIME_GEN: AtomicU64 = AtomicU64::new(1);

const MAX_FATAL_FAULTS_PER_SERVICE: usize = 8;

#[derive(Clone, Copy)]
struct FatalPgraphFault {
    inst_ptr: u64,
    xid_code: u32,
    ex_mask: u32,
    detail: u32,
    warp_esr: u32,
}

/// Result of clearing PGRAPH exceptions with optional follow-up capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PgraphClearStatus {
    Cleared,
    CaptureRefused,
    IoError,
}

/// Bounded per-pass fatal fault collector backed by `MaybeUninit` so unused slots
/// never emit `memset`/`memcpy` libcalls in kernel-object builds. [`FatalFaultSink::can_accept`]
/// acquires queue-owned reservations in the C deferred-RC ring BEFORE clearing another
/// hardware exception so cleared faults can never be dropped by a racing producer;
/// [`Drop`] releases any unused reservations on early return or non-fatal/merged clears.
pub(crate) struct FatalFaultBatch {
    faults: [core::mem::MaybeUninit<FatalPgraphFault>; MAX_FATAL_FAULTS_PER_SERVICE],
    reservation_epoch: u64,
    gpu_id: u32,
    count: u8,
    reserved: u8,
}

impl FatalFaultBatch {
    pub(crate) const fn new(gpu_id: u32) -> Self {
        Self {
            faults: [const { core::mem::MaybeUninit::uninit() }; MAX_FATAL_FAULTS_PER_SERVICE],
            reservation_epoch: 0,
            gpu_id,
            count: 0,
            reserved: 0,
        }
    }

    pub(crate) fn set_gpu_id(&mut self, gpu_id: u32) {
        if self.gpu_id == 0 {
            self.gpu_id = gpu_id;
        }
    }

    pub(crate) fn is_full(&self) -> bool {
        usize::from(self.count) >= MAX_FATAL_FAULTS_PER_SERVICE
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn release_unused_reservations(&mut self) {
        if self.reserved > 0 && self.gpu_id != 0 && self.reservation_epoch != 0 {
            let n = u32::from(self.reserved);
            let epoch = self.reservation_epoch;
            self.reserved = 0;
            self.reservation_epoch = 0;
            unsafe { nv_rs_rmapi_pgraph_rc_release_slots(self.gpu_id, epoch, n) };
        } else {
            self.reserved = 0;
            self.reservation_epoch = 0;
        }
    }

    pub(crate) fn record_distinct(
        &mut self,
        summary: PgraphExceptionSummary,
        skip_inst_ptr: u64,
    ) {
        if let Some(xid) = summary.fatal_xid_code() {
            let captured_inst = summary.faulting_inst_ptr().unwrap_or(0);
            if captured_inst == 0 || captured_inst != skip_inst_ptr {
                self.record(summary, xid);
            }
        }
    }

    pub(crate) fn record(&mut self, summary: PgraphExceptionSummary, xid_code: u32) {
        let inst_ptr = summary.faulting_inst_ptr().unwrap_or(0);
        let count = usize::from(self.count).min(MAX_FATAL_FAULTS_PER_SERVICE);
        for i in 0..count {
            let slot = unsafe { self.faults[i].assume_init_mut() };
            if slot.inst_ptr == inst_ptr && slot.xid_code == xid_code {
                slot.ex_mask |= summary.exception;
                if slot.detail == 0 {
                    slot.detail = summary.gpc_detail;
                }
                if slot.warp_esr == 0 && summary.warp_esr != 0 {
                    slot.warp_esr = summary.warp_esr;
                    if summary.gpc_detail != 0 {
                        slot.detail = summary.gpc_detail;
                    }
                }
                return;
            }
        }
        if count < MAX_FATAL_FAULTS_PER_SERVICE {
            self.faults[count].write(FatalPgraphFault {
                inst_ptr,
                xid_code,
                ex_mask: summary.exception,
                detail: summary.gpc_detail,
                warp_esr: summary.warp_esr,
            });
            self.count = (count + 1) as u8;
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn len(&self) -> usize {
        usize::from(self.count).min(MAX_FATAL_FAULTS_PER_SERVICE)
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn get(&self, index: usize) -> Option<FatalPgraphFault> {
        if index < self.len() {
            Some(unsafe { self.faults[index].assume_init() })
        } else {
            None
        }
    }
}

impl Drop for FatalFaultBatch {
    fn drop(&mut self) {
        #[cfg(not(nv_rs_edu_guest))]
        self.release_unused_reservations();
    }
}

impl FatalFaultSink for FatalFaultBatch {
    fn can_accept(&mut self) -> bool {
        if self.is_full() {
            return false;
        }
        #[cfg(not(nv_rs_edu_guest))]
        if self.gpu_id != 0 && self.reserved <= self.count {
            let epoch = unsafe { nv_rs_rmapi_pgraph_rc_reserve_slot(self.gpu_id, false) };
            if epoch == 0 {
                return false;
            }
            if self.reservation_epoch == 0 || self.reservation_epoch == epoch {
                self.reservation_epoch = epoch;
                self.reserved = self.reserved.saturating_add(1);
            } else {
                // Queue was purged/reallocated between captures; previous epoch's
                // reservations were already discarded, so start counting on `epoch`.
                self.reservation_epoch = epoch;
                self.reserved = 1;
            }
        }
        true
    }

    fn record(&mut self, summary: PgraphExceptionSummary, xid_code: u32) {
        FatalFaultBatch::record(self, summary, xid_code);
    }
}

/// Submits every fatal PGRAPH fault captured in `batch` to the deferred RC worker,
/// consuming epoch-scoped queue-owned reservations and releasing any unused ones.
/// Callers must invoke this ONLY after dropping any `&mut LiveEngine` borrow.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn schedule_pgraph_rc_batch(
    gpu_id: u32,
    runtime_gen: u64,
    batch: &mut FatalFaultBatch,
) {
    if gpu_id == 0 {
        batch.release_unused_reservations();
        return;
    }
    for idx in 0..batch.len() {
        if let Some(fault) = batch.get(idx) {
            let res_epoch =
                if batch.gpu_id == gpu_id && batch.reserved > 0 && batch.reservation_epoch != 0 {
                    batch.reserved -= 1;
                    batch.reservation_epoch
                } else {
                    0
                };
            unsafe {
                nv_rs_rmapi_schedule_pgraph_rc_fault(
                    gpu_id,
                    runtime_gen,
                    fault.inst_ptr,
                    fault.xid_code,
                    fault.ex_mask,
                    fault.detail,
                    fault.warp_esr,
                    res_epoch,
                );
            }
        }
    }
    batch.release_unused_reservations();
}

/// Returns the scratch instance block VRAM physical address and global CB layout
/// used to recreate golden GR state after an RC `NV_PMC_ENABLE` GR reset.
pub(crate) fn golden_reset_params() -> Option<(u64, nv_rs_core::gpu::gr_golden::GlobalCtxBuffers)> {
    let inst = GOLDEN_SCRATCH_INST.load(Ordering::Acquire);
    if inst == 0 {
        return None;
    }
    Some((
        inst,
        nv_rs_core::gpu::gr_golden::GlobalCtxBuffers {
            bundle_cb_va: GOLDEN_BUNDLE_CB_VA,
            bundle_cb_size: GOLDEN_BUNDLE_CB_SIZE,
            pagepool_va: GOLDEN_PAGEPOOL_VA,
            attrib_cb_va: GOLDEN_ATTRIB_CB_VA,
            attrib_cb_size: GOLDEN_ATTRIB_CB_SIZE,
        },
    ))
}

static mut FAULT_BATCH_SCRATCH: [CoalescedFault; 32] = [CoalescedFault::empty(); 32];
static mut SCRUB_PB_SCRATCH: [u32; nv_rs_core::gpu::gv100_ce_scrub::MAX_PUSH_DWORDS] =
    [0; nv_rs_core::gpu::gv100_ce_scrub::MAX_PUSH_DWORDS];

/// Per-GPU `(pci, irq_handle, generation)` table so multi-GPU systems never overwrite or steal
/// another GPU's cold IRQ registration across probes, reactivations, or Xid recovery re-arms.
static COLD_IRQ_PCI: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];
static COLD_IRQ_HANDLE: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];
static COLD_IRQ_GEN: [AtomicU64; MAX_LIVE_GPUS] = [const { AtomicU64::new(0) }; MAX_LIVE_GPUS];
static NEXT_COLD_IRQ_GEN: AtomicU64 = AtomicU64::new(1);

/// Emits ratelimited kernel log diagnostics for GV100 IRQ outcomes that would otherwise
/// be silent (PBDMA errors, non-CTXSW_TIMEOUT PFIFO errors, non-fatal PGRAPH/SM global
/// ESR events, and storm-breaker quarantines).
#[inline(never)]
fn log_gv100_service_outcome(
    gpu_id: u32,
    outcome: &ServiceOutcome,
    active_mask: u32,
    err: u32,
    pmc0: u32,
) {
    if outcome.pbdma_id_mask != 0 || outcome.pbdma_intr0 != 0 || outcome.pbdma_intr1 != 0 {
        unsafe {
            nv_rs_gv100_irq_diag_log(
                gpu_id,
                2,
                outcome.pbdma_id_mask,
                outcome.pbdma_intr0,
                outcome.pbdma_intr1,
                outcome.pfifo_serviced,
            );
        }
    }
    let pfifo_err =
        outcome.pfifo_serviced & !(PFIFO_INTR_0_RUNLIST_EVENT | PFIFO_INTR_0_PBDMA_INTR);
    let timeout_only_pfifo = pfifo_err == 0x0000_0100
        && outcome.fatal_xid == XID_FIFO_CTXSW_TIMEOUT
        && outcome.pfifo_sched_error == PFIFO_SCHED_ERROR_CTXSW_TIMEOUT;
    if pfifo_err != 0 && !timeout_only_pfifo {
        let chsw_lb = ((outcome.pfifo_chsw_error & 0xffff) << 16)
            | (outcome.pfifo_lb_error & 0xffff);
        unsafe {
            nv_rs_gv100_irq_diag_log(
                gpu_id,
                3,
                outcome.pfifo_serviced,
                outcome.pfifo_sched_error,
                outcome.pfifo_bind_error,
                chsw_lb,
            );
        }
    }
    let gr_other = outcome.pgraph_serviced & !(0x10 | 0x0020_0000);
    let pgraph_fatal = outcome.fatal_xid != 0 && outcome.fatal_xid != XID_FIFO_CTXSW_TIMEOUT;
    if gr_other != 0
        || (!pgraph_fatal
            && (outcome.pgraph_exception != 0 || outcome.pgraph_sm_global_esr != 0))
    {
        unsafe {
            nv_rs_gv100_irq_diag_log(
                gpu_id,
                4,
                outcome.pgraph_serviced,
                outcome.pgraph_exception,
                outcome.pgraph_exception_detail,
                outcome.pgraph_sm_global_esr,
            );
        }
    }
    if outcome.stuck_mask != 0 || err != 0 {
        unsafe {
            nv_rs_gv100_irq_diag_log(gpu_id, 1, outcome.stuck_mask, active_mask, err, pmc0);
        }
    }
}

/// Atomic per-`LiveEngine` IRQ callback context kept completely separate from
/// `LiveEngine` so `irq_adapter.c` callbacks (`mask`, `unmask`, `top`, `thread`)
/// NEVER borrow `&mut LiveEngine` or `&LiveEngine`, eliminating aliasing UB with
/// concurrent IRQ threads, `nv_rs_irq_quiesce`, and RMAPI ioctls.
struct LiveIrqContext {
    pci: AtomicPtr<c_void>,
    gpu_id: AtomicU32,
    runtime_gen: AtomicU64,
    armed: AtomicBool,
    active_mask: AtomicU32,
    stuck_mask: AtomicU32,
    total_serviced: AtomicU32,
}

impl LiveIrqContext {
    const fn new() -> Self {
        Self {
            pci: AtomicPtr::new(core::ptr::null_mut()),
            gpu_id: AtomicU32::new(0),
            runtime_gen: AtomicU64::new(0),
            armed: AtomicBool::new(false),
            active_mask: AtomicU32::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH),
            stuck_mask: AtomicU32::new(0),
            total_serviced: AtomicU32::new(0),
        }
    }

    fn sync_from_engine(
        &self,
        pci: *mut c_void,
        gpu_id: u32,
        runtime_gen: u64,
        servicer: StormGuardedServicer,
    ) {
        self.gpu_id.store(gpu_id, Ordering::Release);
        self.runtime_gen.store(runtime_gen, Ordering::Release);
        self.active_mask.store(servicer.active_mask, Ordering::Release);
        self.stuck_mask.store(servicer.stuck_mask, Ordering::Release);
        self.total_serviced
            .store(servicer.total_serviced, Ordering::Release);
        self.pci.store(pci, Ordering::Release);
    }

    fn load_servicer(&self) -> StormGuardedServicer {
        StormGuardedServicer {
            active_mask: self.active_mask.load(Ordering::Acquire),
            stuck_mask: self.stuck_mask.load(Ordering::Acquire),
            total_serviced: self.total_serviced.load(Ordering::Acquire),
        }
    }

    fn top_half(&self) -> bool {
        if !self.armed.load(Ordering::Acquire) {
            return false;
        }
        let pci = self.pci.load(Ordering::Acquire);
        if pci.is_null() {
            return false;
        }
        let mut irq_io = IrqTopIo(pci);
        let servicer = self.load_servicer();
        matches!(servicer.top_half(&mut irq_io), Ok(true))
    }

    /// Threaded bottom-half entry for `StormGuardedServicer` with storm-breaker telemetry.
    ///
    /// Retries transient checked PCI I/O errors up to 4 bounded attempts so `thread_service`
    /// reaches rearming (`XVE_EOI` + `PMC_INTR_EN_SET_0`). If all attempts fail, transitions
    /// explicitly to a disarmed failed-IRQ state instead of leaving PGRAPH silently masked
    /// while `armed` stays true.
    #[inline(never)]
    fn thread_service(&self, batch: &mut FatalFaultBatch) -> (u32, u64) {
        if !self.armed.load(Ordering::Acquire) {
            return (0, 0);
        }
        let pci = self.pci.load(Ordering::Acquire);
        if pci.is_null() {
            return (0, 0);
        }
        let gpu_id = self.gpu_id.load(Ordering::Acquire);
        let runtime_gen = self.runtime_gen.load(Ordering::Acquire);
        batch.set_gpu_id(gpu_id);
        let mut io = IrqCheckedIo(pci);
        let mut last_err = status::OK;
        let mut outcome = ServiceOutcome::default();
        let mut succeeded = false;
        let base_servicer = self.load_servicer();
        let mut final_servicer = base_servicer;
        for attempt in 0..4u32 {
            if attempt > 0 {
                unsafe { nv_rs_os_busy_us(50) };
            }
            let mut servicer = base_servicer;
            match servicer.thread_service_into_with_sink(&mut io, &mut outcome, batch) {
                Ok(()) => {
                    final_servicer = servicer;
                    succeeded = true;
                    break;
                }
                Err(err) => {
                    last_err = err;
                }
            }
        }
        if outcome.pgraph_serviced != 0 || outcome.sw_methods_serviced != 0 {
            unsafe { nv_rs_bringup_note(pci, NOTE_IRQ_SERVICED, outcome.pgraph_serviced) };
        }
        if outcome.pgraph_exception != 0 {
            unsafe {
                nv_rs_bringup_note(pci, NOTE_PGRAPH_EXCEPTION, outcome.pgraph_exception);
                if outcome.pgraph_exception_detail != 0 {
                    nv_rs_bringup_note(
                        pci,
                        NOTE_PGRAPH_EXCEPTION_DETAIL,
                        outcome.pgraph_exception_detail,
                    );
                }
            }
        }
        if succeeded {
            self.active_mask
                .store(final_servicer.active_mask, Ordering::Release);
            self.stuck_mask
                .store(final_servicer.stuck_mask, Ordering::Release);
            self.total_serviced
                .store(final_servicer.total_serviced, Ordering::Release);
            if outcome.stuck_mask != 0 {
                unsafe { nv_rs_bringup_note(pci, NOTE_IRQ_STORM, outcome.stuck_mask) };
                if final_servicer.active_mask == 0 {
                    self.armed.store(false, Ordering::SeqCst);
                }
            }
            let pmc0 = if outcome.stuck_mask != 0 {
                pci_read32_checked(pci, u64::from(PMC_INTR_0)).unwrap_or(u32::MAX)
            } else {
                0
            };
            log_gv100_service_outcome(gpu_id, &outcome, final_servicer.active_mask, 0, pmc0);
            // If `live_irq_mask` raced concurrently with `thread_service_into_with_sink`
            // during `nv_rs_irq_quiesce`, re-mask only the stall bank (`PMC_INTR_EN_CLEAR_0`)
            // before returning so `synchronize_irq` guarantees stall interrupts stay masked
            // without disabling healthy non-stall completion interrupts on PGRAPH quarantine
            // (the chained mask callback handles non-stall quiesce independently).
            if !self.armed.load(Ordering::SeqCst) {
                let mut top_io = IrqTopIo(pci);
                let _ = StormGuardedServicer::mask_stall(&mut top_io, base_servicer.active_mask);
            }
            return (gpu_id, runtime_gen);
        }
        let failed_mask = base_servicer.active_mask;
        self.stuck_mask.fetch_or(failed_mask, Ordering::AcqRel);
        self.active_mask.store(0, Ordering::Release);
        let _ = StormGuardedServicer::mask_stall(&mut io, failed_mask);
        self.armed.store(false, Ordering::SeqCst);
        let pmc0 = pci_read32_checked(pci, u64::from(PMC_INTR_0)).unwrap_or(u32::MAX);
        outcome.stuck_mask |= failed_mask;
        log_gv100_service_outcome(
            gpu_id,
            &outcome,
            0,
            if last_err.0 != 0 { last_err.0 } else { 1 },
            pmc0,
        );
        unsafe {
            nv_rs_bringup_note(
                pci,
                NOTE_IRQ_STORM,
                if last_err.0 != 0 {
                    last_err.0
                } else {
                    failed_mask
                },
            );
        }
        (gpu_id, runtime_gen)
    }
}

static LIVE_IRQ_CONTEXTS: [LiveIrqContext; MAX_LIVE_GPUS] =
    [const { LiveIrqContext::new() }; MAX_LIVE_GPUS];

/// Checked `RegisterIo` adapter over a raw PCI handle used by `LiveIrqContext::thread_service`
/// without borrowing `LiveEngine`.
struct IrqCheckedIo(*mut c_void);

impl RegisterIo for IrqCheckedIo {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        pci_read32_checked(self.0, u64::from(offset))
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        pci_write32_checked(self.0, u64::from(offset), value)
    }
}

/// Per-GPU active Linux IRQ handle table protected independently of `&mut LiveEngine`,
/// allowing RC recovery to call `nv_rs_irq_quiesce` / `nv_rs_irq_arm` without holding a
/// concurrent `&mut LiveEngine` borrow.
static LIVE_IRQ_GPU: [AtomicU32; MAX_LIVE_GPUS] = [const { AtomicU32::new(0) }; MAX_LIVE_GPUS];
static LIVE_IRQ_HANDLE: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];

/// Deferred post-GR0-reset work tracked by `(gpu_id, pci)` independently of whether a
/// live or cold IRQ handle is registered, so both deferred IRQ refresh/rearm AND
/// `0x2080_1702` polling requests replay once `nv_rs_runtime_gr_reset_complete` finishes.
#[cfg(not(nv_rs_edu_guest))]
const GR_RESET_DEFER_POLL: u32 = 1 << 0;
#[cfg(not(nv_rs_edu_guest))]
const GR_RESET_DEFER_IRQ_REARM: u32 = 1 << 1;
static GR_RESET_DEFER_GPU: [AtomicU32; MAX_LIVE_GPUS] = [const { AtomicU32::new(0) }; MAX_LIVE_GPUS];
static GR_RESET_DEFER_PCI: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];
static GR_RESET_DEFER_FLAGS: [AtomicU32; MAX_LIVE_GPUS] =
    [const { AtomicU32::new(0) }; MAX_LIVE_GPUS];

pub(crate) fn is_gr_reset_in_flight(pci: *mut c_void) -> bool {
    if pci.is_null() {
        return false;
    }
    unsafe { nv_rs_runtime_gr_reset_in_flight(pci) }
}

#[cfg(not(nv_rs_edu_guest))]
fn mark_gr_reset_deferred(gpu_id: u32, pci: *mut c_void, bits: u32) {
    if gpu_id == 0 || pci.is_null() || bits == 0 {
        return;
    }
    for i in 0..MAX_LIVE_GPUS {
        if GR_RESET_DEFER_GPU[i].load(Ordering::Acquire) == gpu_id {
            GR_RESET_DEFER_PCI[i].store(pci, Ordering::Release);
            GR_RESET_DEFER_FLAGS[i].fetch_or(bits, Ordering::SeqCst);
            return;
        }
    }
    for i in 0..MAX_LIVE_GPUS {
        if GR_RESET_DEFER_GPU[i]
            .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            GR_RESET_DEFER_PCI[i].store(pci, Ordering::Release);
            GR_RESET_DEFER_FLAGS[i].fetch_or(bits, Ordering::SeqCst);
            return;
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn mark_irq_rearm_after_gr_reset(gpu_id: u32, pci: *mut c_void) {
    mark_gr_reset_deferred(gpu_id, pci, GR_RESET_DEFER_POLL | GR_RESET_DEFER_IRQ_REARM);
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn mark_poll_after_gr_reset(gpu_id: u32, pci: *mut c_void) {
    mark_gr_reset_deferred(gpu_id, pci, GR_RESET_DEFER_POLL);
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn take_irq_rearm_after_gr_reset(gpu_id: u32) -> bool {
    if gpu_id == 0 {
        return false;
    }
    for i in 0..MAX_LIVE_GPUS {
        if GR_RESET_DEFER_GPU[i].load(Ordering::Acquire) == gpu_id {
            let prev = GR_RESET_DEFER_FLAGS[i].swap(0, Ordering::AcqRel);
            return (prev & GR_RESET_DEFER_IRQ_REARM) != 0;
        }
    }
    false
}

fn clear_gr_reset_deferred(gpu_id: u32) {
    if gpu_id == 0 {
        return;
    }
    for i in 0..MAX_LIVE_GPUS {
        if GR_RESET_DEFER_GPU[i].load(Ordering::Acquire) == gpu_id {
            GR_RESET_DEFER_FLAGS[i].store(0, Ordering::Release);
            GR_RESET_DEFER_PCI[i].store(core::ptr::null_mut(), Ordering::Release);
            GR_RESET_DEFER_GPU[i].store(0, Ordering::Release);
            return;
        }
    }
}

/// Called after `nv_rs_runtime_gr_reset_complete(pci, rc)` (and after recording a
/// deferred poll/rearm if the reset had already completed) to wake the deferred
/// PGRAPH worker without touching any sleeping lock on the runtime kthread.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn notify_gr_reset_complete(pci: *mut c_void) {
    if pci.is_null() {
        return;
    }
    fence(Ordering::SeqCst);
    for i in 0..MAX_LIVE_GPUS {
        if GR_RESET_DEFER_PCI[i].load(Ordering::Acquire) == pci
            && GR_RESET_DEFER_FLAGS[i].load(Ordering::Acquire) != 0
        {
            let gpu_id = GR_RESET_DEFER_GPU[i].load(Ordering::Acquire);
            if gpu_id != 0 {
                unsafe { nv_rs_rmapi_pgraph_rc_request_poll(gpu_id) };
            }
            return;
        }
    }
}

fn register_live_irq_handle(gpu_id: u32, handle: *mut c_void) {
    if gpu_id == 0 {
        return;
    }
    for i in 0..MAX_LIVE_GPUS {
        if LIVE_IRQ_GPU[i].load(Ordering::Acquire) == gpu_id {
            LIVE_IRQ_HANDLE[i].store(handle, Ordering::Release);
            if handle.is_null() {
                LIVE_IRQ_GPU[i].store(0, Ordering::Release);
            }
            return;
        }
    }
    if handle.is_null() {
        return;
    }
    for i in 0..MAX_LIVE_GPUS {
        if LIVE_IRQ_GPU[i]
            .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            LIVE_IRQ_HANDLE[i].store(handle, Ordering::Release);
            return;
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn lookup_live_irq_handle(gpu_id: u32) -> *mut c_void {
    if gpu_id == 0 {
        return core::ptr::null_mut();
    }
    for i in 0..MAX_LIVE_GPUS {
        if LIVE_IRQ_GPU[i].load(Ordering::Acquire) == gpu_id {
            return LIVE_IRQ_HANDLE[i].load(Ordering::Acquire);
        }
    }
    core::ptr::null_mut()
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn quiesce_irq_handle(handle: *mut c_void) -> i32 {
    if handle.is_null() {
        return 0;
    }
    unsafe { nv_rs_irq_quiesce(handle) }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn rearm_irq_handle(handle: *mut c_void) -> i32 {
    if handle.is_null() {
        return 0;
    }
    unsafe { nv_rs_irq_arm(handle) }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn note_irq_rearm_failure(pci: *mut c_void, err: i32) {
    if !pci.is_null() {
        unsafe { nv_rs_bringup_note(pci, NOTE_IRQ_STORM, err as u32) };
    }
}

pub(crate) fn set_cold_irq_handle(pci: *mut c_void, handle: *mut c_void) {
    if pci.is_null() {
        return;
    }
    let next_gen = if handle.is_null() {
        0
    } else {
        NEXT_COLD_IRQ_GEN.fetch_add(1, Ordering::AcqRel)
    };
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i].load(Ordering::Acquire) == pci {
            COLD_IRQ_GEN[i].store(next_gen, Ordering::Release);
            COLD_IRQ_HANDLE[i].store(handle, Ordering::Release);
            if handle.is_null() {
                COLD_IRQ_PCI[i].store(core::ptr::null_mut(), Ordering::Release);
            }
            return;
        }
    }
    if handle.is_null() {
        return;
    }
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i]
            .compare_exchange(
                core::ptr::null_mut(),
                pci,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            COLD_IRQ_GEN[i].store(next_gen, Ordering::Release);
            COLD_IRQ_HANDLE[i].store(handle, Ordering::Release);
            return;
        }
    }
}

fn lookup_cold_irq_handle(pci: *mut c_void) -> (*mut c_void, u64) {
    if pci.is_null() {
        return (core::ptr::null_mut(), 0);
    }
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i].load(Ordering::Acquire) == pci {
            let handle = COLD_IRQ_HANDLE[i].load(Ordering::Acquire);
            let r#gen = COLD_IRQ_GEN[i].load(Ordering::Acquire);
            return (handle, r#gen);
        }
    }
    (core::ptr::null_mut(), 0)
}

/// Lockless BAR0 register accessor safe in hard-IRQ context (`nv_rs_pci_read32_irq` /
/// `nv_rs_pci_write32_irq` never acquire the sleeping `p->access` mutex).
struct IrqTopIo(*mut c_void);

impl RegisterIo for IrqTopIo {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut val = 0u32;
        if !self.0.is_null() {
            unsafe {
                let _ = nv_rs_pci_read32_irq(self.0, u64::from(offset), &mut val);
            }
        }
        Ok(val)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if !self.0.is_null() {
            unsafe {
                let _ = nv_rs_pci_write32_irq(self.0, u64::from(offset), value);
            }
        }
        Ok(())
    }
}

unsafe extern "C" fn live_irq_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        if ctx.is_null() {
            return -22;
        }
        let irq = &*ctx.cast::<LiveIrqContext>();
        irq.armed.store(false, Ordering::SeqCst);
        let pci = irq.pci.load(Ordering::Acquire);
        if !pci.is_null() {
            let mut irq_io = IrqTopIo(pci);
            let _ = StormGuardedServicer::mask_all(&mut irq_io);
        }
        0
    }
}

unsafe extern "C" fn live_irq_unmask(ctx: *mut c_void) -> i32 {
    unsafe {
        if ctx.is_null() {
            return -22;
        }
        let irq = &*ctx.cast::<LiveIrqContext>();
        let pci = irq.pci.load(Ordering::Acquire);
        let active = irq.active_mask.load(Ordering::Acquire);
        let stuck = irq.stuck_mask.load(Ordering::Acquire);
        if pci.is_null() || active == 0 || stuck != 0 {
            return -5;
        }
        let mut irq_io = IrqTopIo(pci);
        let _ = irq_io.write32(XVE_EOI, 0);
        let _ = irq_io.write32(PMC_INTR_EN_SET_0, active);
        irq.armed.store(true, Ordering::SeqCst);
        0
    }
}

unsafe extern "C" fn live_irq_top(ctx: *mut c_void, _vector: u32) -> u32 {
    unsafe {
        if ctx.is_null() {
            return NONE;
        }
        let irq = &*ctx.cast::<LiveIrqContext>();
        if irq.top_half() {
            WAKE_THREAD
        } else {
            NONE
        }
    }
}

unsafe extern "C" fn live_irq_thread(ctx: *mut c_void, _vector: u32) {
    unsafe {
        if ctx.is_null() {
            return;
        }
        let irq = &*ctx.cast::<LiveIrqContext>();
        let mut batch = FatalFaultBatch::new(0);
        let (gpu_id, runtime_gen) = irq.thread_service(&mut batch);
        #[cfg(not(nv_rs_edu_guest))]
        schedule_pgraph_rc_batch(gpu_id, runtime_gen, &mut batch);
        #[cfg(nv_rs_edu_guest)]
        let _ = (gpu_id, runtime_gen, batch);
    }
}

static LIVE_IRQ_OPS: IrqCallbacks = IrqCallbacks {
    mask: live_irq_mask,
    unmask: live_irq_unmask,
    top: live_irq_top,
    thread: live_irq_thread,
};

const NOTE_GOLDEN: u32 = 0x474f_0001;
const NOTE_GOLDEN_STEP: u32 = 0x474f_0002;
const NOTE_GOLDEN_MB0: u32 = 0x474f_0003;
const NOTE_GOLDEN_STAT: u32 = 0x474f_0004;
const NOTE_IRQ_SERVICED: u32 = 0x4952_0001;
const NOTE_IRQ_STORM: u32 = 0x4952_0002;
const NOTE_PGRAPH_EXCEPTION: u32 = 0x4952_0003;
const NOTE_PGRAPH_EXCEPTION_DETAIL: u32 = 0x4952_0004;
const NOTE_SCRUB_CE: u32 = 0x5343_0001;
const NOTE_BAR1_EXTEND: u32 = 0x4231_0020;
const NOTE_PT_QUIESCENCE_UNCONFIRMED: u32 = 0x5054_0001;
const NOTE_BAR1_DYNAMIC: u32 = 0x4231_0021;

const USERMODE_DOORBELL_REG: u64 = 0x81_0090;
/// GV100 internal CE scrubber channel: CE3 (`runlist 7`) has PCE 1 in 1:1 default mode
/// and PCE 1 + PCE 8 in NVLink mode (`GV100_NVLINK_PCE2LCE`). Reserved top TSG/ChID `0xffe`.
const SCRUB_RUNLIST: u32 = 7;
const SCRUB_TSG: u16 = 0xffe;
const SCRUB_CHID: u16 = 0xffe;
const SCRUB_GPFIFO_ENTRIES: u32 = 512;
const SCRUB_GPFIFO_VA: u64 = 0x1_0000_0000;
const SCRUB_PB_VA: u64 = 0x1_0000_1000;
const SCRUB_SEM_VA: u64 = 0x1_0000_2000;

const MMU_INVALIDATE_PDB_REG: u64 = 0x10_0cb8;
const MMU_INVALIDATE_REG: u64 = 0x10_0cbc;
const MMU_INVALIDATE_UPPER_REG: u64 = 0x10_0cec;
const GOLDEN_BUNDLE_CB_VA: u64 = 0x1_0000_6000;
// GV100 global context buffer sizes, evaluated at compile time by the original's rules
// (`nv_rs_core::gpu::gr_global_buffers`). The attribute CB uses the TPC count before
// InitLocked, which is what the original caches (transcript 0x419e04 = 0x80013058).
const GOLDEN_BUNDLE_CB_SIZE: u32 = global_buffer_size(gr_global_buffers::bundle_cb(
    &gr_global_buffers::GV100_FAMILY,
));
const GOLDEN_PAGEPOOL_VA: u64 = 0x1_0020_0000;
const GOLDEN_PAGEPOOL_SIZE: u64 = global_buffer_size(gr_global_buffers::pagepool(
    &gr_global_buffers::GV100_FAMILY,
    false,
)) as u64;
const GOLDEN_CTX_VA: u64 = 0x1_0040_0000;
const GOLDEN_ATTRIB_CB_VA: u64 = 0x1_0100_0000;
const GOLDEN_ATTRIB_CB_SIZE: u32 = global_buffer_size(gr_global_buffers::attribute_cb(
    &gr_global_buffers::GV100_FAMILY,
    GV100_TPCS_BEFORE_INIT,
    gr_global_buffers::GV100_FAMILY.chip.id_14,
));
const GV100_TPCS_BEFORE_INIT: u32 =
    match gr_global_buffers::tpcs_before_init(&gr_global_buffers::GV100_FAMILY.chip) {
        Some(tpcs) => tpcs,
        None => panic!("GV100 TPC count out of range"),
    };

/// A global buffer size that must exist; evaluated in constant context, so `None` fails the build.
const fn global_buffer_size(size: Option<gr_global_buffers::Size>) -> u32 {
    match size {
        Some(size) => size.bytes,
        None => panic!("global context buffer size out of range"),
    }
}

const PRAMIN_WIN_REG: u64 = 0x1700;
const PRAMIN_BASE: u64 = 0x70_0000;
const BUS_FLUSH_REG: u64 = 0x7_0000;
const TIMER_LO_REG: u64 = 0x9400;
const TIMER_HI_REG: u64 = 0x9410;
const CCSR_BASE: u64 = 0x80_0000;
const RUNLIST_BASE_REG: u64 = 0x2270;
const RUNLIST_SUBMIT_REG: u64 = 0x2274;
const SCHED_DISABLE_REG: u64 = 0x2630;
const TSG_PREEMPT_REG: u64 = 0x2634;
const RUNLIST_PREEMPT_REG: u64 = 0x2638;
const MAX_RUNLISTS: usize = 16;
const RUNLIST_BYTES: u64 = 0x2_0000;
/// Headroom reserved above `vram_floor` for explicit-PDB page-table allocations so they
/// cannot starve channel instance blocks, runlists, or GR context buffers.
const PT_RESERVE_BYTES: u64 = 0x100_0000;

/// Sentinel index indicating a link or PTE has no newly created parent/leaf entry in the
/// active `created_links` journal.
const NO_CREATED_LINK: u32 = u32::MAX;

/// One newly published parent->child page-table link created during a preflight walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreatedPtLink {
    pub parent_entry_phys: u64,
    pub child_phys: u64,
    pub child_bytes: u64,
    /// Index of the newly created parent table in the same `created_links` journal,
    /// or `NO_CREATED_LINK` when the parent table pre-existed this transaction.
    pub parent_link_idx: u32,
    pde3_index: u8,
    pub parent_cleared: bool,
    pub retain: bool,
    /// True when this link cannot be detached immediately ONLY because a child link was
    /// quarantined (not because of genuine populated/sparse content). Ancestors with
    /// `deferred_by_child && !retain` are queued into `unresolved_pt_detaches` so retry
    /// re-scans and reclaims them once their pending children resolve.
    pub deferred_by_child: bool,
    pub is_leaf: bool,
    pub detach_started: bool,
    /// True when `unmap_in_pdb_checked(..., restore_sparse = true)` wrote `SPARSE_PTE` into
    /// this prepared 4 KiB leaf and confirmed both bus flush and `ALL_VA | ALL_PDB` TLB
    /// invalidation before `abort_prepared_map_links()` ran. Transferred to any matching
    /// `UnresolvedPtDetach` created on abort so teardown can freshly verify only `0`/`SPARSE_PTE`.
    pub sparse_adopted: bool,
    /// In-place scratch bit set when `unmap_in_pdb_checked(..., restore_sparse = true)` writes
    /// `SPARSE_PTE` into this prepared 4 KiB leaf; promoted to `sparse_adopted = true` only
    /// once `on_full_invalidation_confirmed` runs.
    pub sparse_adopt_pending: bool,
}

/// One journaled leaf PTE entry recorded before overwriting it during a map transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JournaledPte {
    pte_addr: u64,
    va: u64,
    prev: u64,
    /// Index of the newly created 4 KiB leaf link in `created_links` owning `pte_addr`,
    /// or `NO_CREATED_LINK` when the leaf table pre-existed this transaction.
    created_leaf_idx: u32,
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
#[derive(Clone, Copy)]
struct FailedPteRestore {
    pdb: u64,
    pde0: u64,
    va: u64,
    pte_addr: u64,
    state: PteRecoveryState,
}

#[cfg_attr(test, derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PteRecoveryState {
    UnmapClear,
    MapRollback,
    AwaitingInvalidation,
}

impl PteRecoveryState {
    fn eligible_for_quiesced_stop(self, previous_stop_unconfirmed: bool) -> bool {
        self != Self::MapRollback || previous_stop_unconfirmed
    }
}

#[derive(Clone, Copy)]
enum PdRetirement {
    AbandonedOnly,
    Quiesced { dest_restored: bool },
}

#[cfg_attr(test, derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct UnresolvedPdMigration {
    va_space: u64,
    old: UvmPageDirectoryRoot,
    new: UvmPageDirectoryRoot,
    copy_pde3_src: Option<u64>,
    recovery_pde3: u64,
    restore_new_pde3: Option<u64>,
    abandoned: bool,
}

impl UnresolvedPdMigration {
    fn references(&self, root: UvmPageDirectoryRoot) -> bool {
        self.old == root
            || self.new == root
            || (root.vidmem && (self.copy_pde3_src == Some(root.phys) || self.recovery_pde3 == root.phys))
    }

    fn same_update(&self, other: &Self) -> bool {
        !self.abandoned
            && self.va_space == other.va_space
            && self.old == other.old
            && self.new == other.new
            && self.copy_pde3_src == other.copy_pde3_src
            && self.recovery_pde3 == other.recovery_pde3
    }
}

#[derive(Clone, Copy)]
struct ExternalPdRoot {
    va_space: u64,
    root: UvmPageDirectoryRoot,
    abandoned: bool,
}

fn inst_pdb_addrs(inst: u64) -> Option<(u64, u64)> {
    let addrs = (inst.checked_add(0x200)?, inst.checked_add(0x2a0)?);
    (inst != 0 && (inst & 0xfff) == 0).then_some(addrs)
}

fn inst_pdb_value(root: UvmPageDirectoryRoot) -> u64 {
    (root.phys & !0xfff) | 0xc00 | (u64::from(!root.vidmem) << 1)
}

#[derive(Clone, Copy)]
struct SavedInstPdb {
    addr_200: u64,
    addr_2a0: u64,
    old_200: u64,
    old_2a0: u64,
}

/// Tracks the most recently visited `(table_phys, created_link_idx)` at PDE2, PDE1, and PDE0
/// during a monotonic VA walk so newly created child links record their `parent_link_idx` in O(1).
#[derive(Clone, Copy)]
struct CreatedAncestorTracker {
    levels: [Option<(u64, u32)>; 3],
}

impl CreatedAncestorTracker {
    const fn new() -> Self {
        Self { levels: [None; 3] }
    }

    fn record_or_lookup(&mut self, level: usize, table_phys: u64, created_idx: Option<u32>) -> u32 {
        if let Some(idx) = created_idx {
            self.levels[level] = Some((table_phys, idx));
            for slot in &mut self.levels[level + 1..] {
                *slot = None;
            }
            idx
        } else if let Some((prev_phys, prev_idx)) = self.levels[level] {
            if prev_phys == table_phys {
                prev_idx
            } else {
                self.levels[level] = Some((table_phys, NO_CREATED_LINK));
                for slot in &mut self.levels[level + 1..] {
                    *slot = None;
                }
                NO_CREATED_LINK
            }
        } else {
            self.levels[level] = Some((table_phys, NO_CREATED_LINK));
            NO_CREATED_LINK
        }
    }
}

/// One page-table detach whose parent clear or subsequent TLB invalidation could not be
/// confirmed. Kept quarantined (never returned to `free_pt_4k`/`free_pt_8k`) until a later
/// retry confirms parent clear + bus flush + TLB invalidation, or engine teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnresolvedPtDetach {
    pub pde3: u64,
    pde3_index: u8,
    child_generation: u64,
    pub parent_entry_phys: u64,
    pub child_phys: u64,
    pub child_bytes: u64,
    pub parent_cleared: bool,
    /// True if a detach write to `parent_entry_phys` may have already been issued for this
    /// record. When false (and `!owns_child_alloc`), retry only detaches if the parent still
    /// points to `child_phys` and the child table is verified all-zero; if the slot no longer
    /// points to `child_phys`, retry retires the record without double-freeing `child_phys`.
    pub detach_started: bool,
    /// True when this quarantine record still holds exclusive allocation ownership of
    /// `child_phys` (e.g., a newly allocated page whose initial publication write failed
    /// before storing and whose rollback detach could not select the PRAMIN window). When
    /// `parent_entry_phys` no longer references `child_phys`, retry confirms bus flush +
    /// TLB invalidation and recycles `child_phys` instead of dropping the record.
    pub owns_child_alloc: bool,
    /// True when `unmap_in_pdb_checked(..., restore_sparse = true)` observed the matching
    /// still-linked 4 KiB leaf (`!parent_cleared`), wrote `SPARSE_PTE` into it, AND confirmed
    /// both bus flush and TLB invalidation (independently of whether a prior failed reclaim set
    /// `detach_started`). Kept linked during active runtime to preserve sparse faults; during
    /// `deactivate()`, if every entry in the leaf is freshly verified to be `0` or `SPARSE_PTE`
    /// (no live non-sparse mappings), teardown detaches the parent slot, confirms bus flush +
    /// TLB invalidation, and reclaims the leaf cleanly.
    pub sparse_adopted: bool,
    /// In-place scratch bit used during `unmap_in_pdb_checked(..., restore_sparse = true)` so
    /// candidate tracking never allocates or drops entries under memory pressure. Promoted to
    /// `sparse_adopted = true` only after both bus flush and TLB invalidation succeed.
    pub sparse_adopt_pending: bool,
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
#[derive(Clone, Copy)]
struct Pt4kAllocation {
    phys: u64,
    generation: u64,
}

/// Per-TSG runlist tracking entry for clean preemption/teardown without a 64-TSG cap.
#[derive(Clone, Copy)]
pub struct TsgTrack {
    pub tsg_id: u32,
    pub runlist: u8,
}

/// Per-TSG copy of the golden GR MAIN context buffer in VRAM (`_nv033210rm`).
#[derive(Clone, Copy)]
pub struct TsgGrCtx {
    pub active: bool,
    pub group_id: u32,
    pub vram: u64,
}

/// Internal GV100 Copy Engine (`0xC3B5`) channel state for physical-VRAM zero-scrubbing
/// (`NV01_MEMORY_LOCAL_USER` `0x40`) and fast golden GR context cloning.
/// Outcome of an internal GV100 CE scrub/copy request.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScrubCeOutcome {
    /// CE operation completed cleanly.
    Done,
    /// CE scrubber is unavailable (never initialized or cleanly retired); no CE work is in flight,
    /// so PRAMIN fallback is safe where permitted.
    Unavailable,
    /// A timed-out CE operation could not be retired (`TSG_PREEMPT`/runlist `PENDING` or channel
    /// busy/loaded remained set). CE work may still be in flight; callers must fail closed and
    /// must not fall back to PRAMIN. `submitted` is `true` only when this call submitted a CE
    /// operation targeting the caller's destination range (requiring quarantine of that range).
    RetirePending { submitted: bool },
}

#[derive(Clone, Copy)]
pub struct ScrubCeState {
    pub active: bool,
    pub retire_pending: bool,
    pub init_retry_pending: bool,
    pub pde3: u64,
    pub pde0: u64,
    pub inst_vram: u64,
    pub userd_vram: u64,
    pub gpfifo_vram: u64,
    pub pb_vram: u64,
    pub sem_vram: u64,
    pub mb_vram: u64,
    pub gp_put: u32,
    pub seq: u32,
    /// Per-runlist bitmask of `NV_PFIFO_SCHED_DISABLE` bits awaiting restoration across retries
    /// when scheduling restoration fails during RC recovery, plus their original pre-recovery bits.
    pub pending_sched_restore_mask: u32,
    pub pending_sched_orig_mask: u32,
}

impl ScrubCeState {
    pub const fn empty() -> Self {
        Self {
            active: false,
            retire_pending: false,
            init_retry_pending: false,
            pde3: 0,
            pde0: 0,
            inst_vram: 0,
            userd_vram: 0,
            gpfifo_vram: 0,
            pb_vram: 0,
            sem_vram: 0,
            mb_vram: 0,
            gp_put: 0,
            seq: 0,
            pending_sched_restore_mask: 0,
            pending_sched_orig_mask: 0,
        }
    }
}

/// One GV100 hardware P2P peer slot (`peer_id` in `0..8`, NVLink HSHUB or PCIe Mailbox).
#[derive(Clone, Copy)]
pub struct P2pPeerSlot {
    pub remote_gpu_id: u32,
    pub remote_peer_id: u8,
    pub refcount: u32,
    pub is_nvlink: bool,
}

impl P2pPeerSlot {
    pub const fn empty() -> Self {
        Self {
            remote_gpu_id: 0,
            remote_peer_id: 0,
            refcount: 0,
            is_nvlink: false,
        }
    }
}

/// Active hardware architecture HAL mode for one `LiveEngine` instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineArchMode {
    Maxwell(ChipId),
    Pascal(ChipId),
    VoltaGv100,
    #[allow(dead_code)]
    GspRm(ArchFamily),
}

impl EngineArchMode {
    pub const fn is_legacy_8b_runlist(self) -> bool {
        matches!(self, Self::Maxwell(_) | Self::Pascal(_))
    }

    pub const fn is_maxwell(self) -> bool {
        matches!(self, Self::Maxwell(_))
    }

    pub const fn is_pascal(self) -> bool {
        matches!(self, Self::Pascal(_))
    }
}

/// Computes `(vram_cursor, vram_floor, video_last)` from the GPU's real hardware usable VRAM
/// (`placement::Placement::usable`, read from `0x100ce0`):
/// - Top 48 MiB (`0x0300_0000`) holds first-open reserved/placement/WPR/PMU surfaces + NVENC ucode.
/// - `[usable - 512 MiB .. usable - 48 MiB)` is the downward `LiveEngine` allocator window.
/// - `[0 .. usable - 512 MiB)` is the RM user video heap.
///
/// On 32 GiB V100 (`0x8_0000_0000`) this yields `(0x7_fd00_0000, 0x7_e000_0000, 0x7_dfff_ffff)`.
/// On 16 GiB V100 (`0x4_0000_0000`) this yields `(0x3_fd00_0000, 0x3_e000_0000, 0x3_dfff_ffff)`.
pub(crate) const fn gv100_vram_window(vram_usable: u64) -> (u64, u64, u64) {
    nv_rs_core::mmu::vram::gv100_vram_window(vram_usable)
}

#[derive(Clone, Copy)]
struct PascalUserdBar1 {
    data: u64,
    bytes: u64,
    previous_block: u32,
    previous_userd: u32,
    programmed_block: u32,
    programmed_userd: u32,
    ready: bool,
}

/// Sentinel TSG group id for internal/UVM CE channels whose fault method buffers live until `deactivate()`.
const METHOD_BUF_GROUP_INTERNAL: u32 = u32::MAX;
const METHOD_BUF_GROUP_UVM_BASE: u32 = 0x8000_0000;

/// Default GV100 fault method buffer size (`ce_fault_method_buffer_bytes(0x1ff)` = 16 KiB).
const DEFAULT_GV100_METHOD_BUF_BYTES: u32 = 0x4000;

/// One GV100 hidden-BAR2 fault method buffer slot (`kchangrpAllocFaultMethodBuffers`).
#[derive(Clone, Copy)]
pub struct Bar2MethodBuf {
    pub group: u32,
    pub va: u64,
    pub vram: u64,
    pub in_use: bool,
    pub unmap_pending: bool,
    pub inv_pending: bool,
}

/// One 512 MiB `PDE0` directory backing a slice of the dynamic BAR1 VA space.
#[derive(Clone, Copy)]
struct DynBar1Dir {
    dir_idx: u32,
    pde0_phys: u64,
    owned_pde0: bool,
    pde1_linked: bool,
}

/// Cached 64 KiB / 4 KiB page tables and active group masks for one 2 MiB `PDE0` slot.
#[derive(Clone, Copy)]
struct DynBar1Slot {
    slot_key: u32,
    pt64k_phys: u64,
    pt4k_phys: u64,
    big_groups: u32,
    small_groups: u32,
    huge_active: bool,
    touched: bool,
}

/// Runtime hardware state for GV100 dynamic BAR1 (`kbusInitBar1_GM107` / `kbusMapFbAperture_GM107`).
struct DynamicBar1Hw {
    pde3: u64,
    pde1: u64,
    alloc: DynamicBar1Allocator<crate::rmapi_node::kernel_alloc::KernelAlloc>,
    dirs: KernelVec<DynBar1Dir>,
    slots: KernelVec<DynBar1Slot>,
    pt64k_slab_page: u64,
    pt64k_slab_next: u8,
    scratch_chunks: DynVec<Bar1Chunk, crate::rmapi_node::kernel_alloc::KernelAlloc>,
    scratch_ops: DynVec<Bar1PteOp, crate::rmapi_node::kernel_alloc::KernelAlloc>,
    scratch_unmap: DynVec<Bar1PteOp, crate::rmapi_node::kernel_alloc::KernelAlloc>,
    /// Persistent quarantine for unmap ops whose hardware re-sparsification or BAR1 TLB
    /// invalidation failed; retried until cleanup + invalidation succeed before freeing VA.
    pending_unmap_ops: KernelVec<Bar1PteOp>,
}

impl DynamicBar1Hw {
    const fn new() -> Self {
        Self {
            pde3: 0,
            pde1: 0,
            alloc: DynamicBar1Allocator::new(),
            dirs: KernelVec::new(),
            slots: KernelVec::new(),
            pt64k_slab_page: 0,
            pt64k_slab_next: 16,
            scratch_chunks: DynVec::new(),
            scratch_ops: DynVec::new(),
            scratch_unmap: DynVec::new(),
            pending_unmap_ops: KernelVec::new(),
        }
    }

    fn clear_and_free(&mut self) {
        self.pde3 = 0;
        self.pde1 = 0;
        self.alloc.clear_and_free();
        self.dirs.clear_and_free();
        self.slots.clear_and_free();
        self.pt64k_slab_page = 0;
        self.pt64k_slab_next = 16;
        self.scratch_chunks.clear_and_free();
        self.scratch_ops.clear_and_free();
        self.scratch_unmap.clear_and_free();
        self.pending_unmap_ops.clear_and_free();
    }
}

/// Live hardware state of one initialized GPU behind the RM API node.
pub struct LiveEngine {
    #[cfg(not(nv_rs_edu_guest))]
    pci_generation: u64,
    #[cfg(not(nv_rs_edu_guest))]
    deferred_bar1: Option<crate::bar1_bringup::DeferredRuntimeHold>,
    runtime_bar1_reserved: bool,
    #[cfg(not(nv_rs_edu_guest))]
    removing_pci: *mut c_void,
    uvm_lifetime: u64,
    pub active: bool,
    pub gpu_id: u32,
    pub pci: *mut c_void,
    pub arch_mode: EngineArchMode,
    /// PTOP copy-engine runlists, cached after the first fully readable table.
    ptop_copy: Option<[Option<u8>; 9]>,
    pub bar1_identity_base: u64,
    pub bar1_identity_bytes: u64,
    /// Bound GV100 BAR2 layout (`bar2_setup::Plan`) used to map per-TSG/CE fault method buffers
    /// into the hidden BAR2 VA aperture (`0x0200_0000..=0x0a09_0fff`) so `HUB_CE_SHIM` (`0x38`)
    /// never faults on `BAR2` (`ENG_ID = 5`) during TSG preemption.
    pub bar2_plan: Option<nv_rs_core::mmu::bar2_setup::Plan>,
    pub bar2_hidden_next: u64,
    pub method_buf_bytes: u32,
    pub method_bufs: KernelVec<Bar2MethodBuf>,
    /// Raw VRAM method buffers allocated when `bar2_plan` is absent, tracked by `group_id`
    /// so `method_buffers_free` recycles them on immediate free, deferred teardown, and rollback.
    pub raw_method_bufs: KernelVec<(u32, [u64; RUNQUEUES])>,
    pascal_userd_bar1: Option<PascalUserdBar1>,
    pub num_channels: u32,
    /// Top-down internal VRAM allocator (instance blocks, dummy page, runlists).
    pub vram_cursor: u64,
    pub vram_floor: u64,
    pub dummy_page: u64,
    /// Lazily-allocated GV100 MMU v2 root page directory (`PDE3`) for the RM-managed
    /// default VA space (used by `libnvcuvid.so.1` / `libnvidia-encode.so.1` channels).
    pub rm_default_pdb: u64,
    /// True if the most recent failed default-space map could not confirm rollback of written PTEs.
    pub last_map_unconfirmed: bool,
    /// True if the most recent failed default-space map wrote at least one PTE before failing
    /// (even when prefix rollback succeeded and cleared/sparsified those PTEs).
    pub last_map_touched_ptes: bool,
    /// Two alternating runlist VRAM buffers per runlist `[runlist][buf_idx]`.
    pub runlist_bufs: [[u64; 2]; MAX_RUNLISTS],
    pub runlist_flip: [u8; MAX_RUNLISTS],
    pub runlist_pending: [[bool; 2]; MAX_RUNLISTS],
    pub runlist_active: u32,
    pub runlist_write_pos: u32,
    pub runlist_entries: u32,
    /// Active PRAMIN window saved value during `instance_begin`..`instance_end`.
    pub saved_pramin: u32,
    pub pramin_depth: u32,
    /// FECS-queried context buffer sizes (MAIN, PATCH, PM, etc.).
    pub gr_ctx_sizes: [ContextBuffer; CONTEXT_BUFFERS],
    pub gr_ctx_count: usize,
    /// Backing VRAM physical address of the immutable FECS-saved golden GR context image.
    pub gr_ctx_vram: u64,
    /// Per-TSG copies of the golden GR MAIN context buffer so concurrent processes/contexts
    /// never clobber each other's PGRAPH context state.
    pub tsg_gr_ctxs: KernelVec<TsgGrCtx>,
    /// Freed 4 KiB arena blocks (instance blocks, method buffers) to hand out again.
    pub free_blocks: KernelVec<u64>,
    /// Backing VRAM physical addresses of the global GR circular buffers
    /// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) mapped into every GR channel VA space.
    pub bundle_cb_phys: u64,
    pub pagepool_phys: u64,
    pub attrib_cb_phys: u64,
    /// Tracking state for clean preemption/unbind on `deactivate()` (unbounded TSG/ChIDs).
    pub used_runlists: u32,
    pub tracked_tsgs: KernelVec<TsgTrack>,
    pub tracked_channels: KernelVec<u32>,
    /// Storm-guarded PGRAPH-only (`0x1000`) IRQ servicer (armed only when `live_pci_irq=1`).
    pub irq_servicer: StormGuardedServicer,
    pub irq_armed: bool,
    pub irq_handle: *mut c_void,
    pub bound_irq_handle: *mut c_void,
    pub bound_irq_gen: u64,
    /// Slot index in `LIVE_IRQ_CONTEXTS` (`0..MAX_LIVE_GPUS`), or `u8::MAX` for standalone test engines.
    irq_ctx_slot: u8,
    /// Monotonic activation generation bumped on every `activate` / `deactivate` so
    /// deferred RC recovery work from a prior runtime activation never targets a recycled
    /// instance-block address in a successor activation.
    pub runtime_gen: u64,
    /// Internal GV100 Copy Engine (`0xC3B5`) VRAM scrubber & golden-ctx copier channel.
    pub scrub_ce: ScrubCeState,
    /// Packed key of the last GV100 `NV_CE_PCE2LCE_CONFIG(0..8)` map programmed after NVLink training.
    pub ce_pce2lce_key: u64,
    /// `true` when an attempted GV100 PCE2LCE topology switch did not confirm and must be retried
    /// on subsequent training passes even if no new NVLink peer is discovered.
    pub ce_topo_switch_pending: bool,
    /// `true` once CE topology reprogramming touches hardware until reset release and
    /// scheduling restoration are both confirmed; blocks publishing `CeState::Loaded`.
    pub ce_topo_hw_dirty: bool,
    /// Bitmask of client/UVM/GR runlists preempted for a CE topology switch whose post-switch
    /// resubmission has not yet been confirmed.
    pub ce_topo_resubmit_mask: u32,
    /// Original GR0 (bit 0) state of `NV_PFIFO_SCHED_DISABLE` saved before a CE topology switch
    /// disabled GR0; retained across retries until GR0 scheduling restoration is verified
    /// independently of whether GR0 still has active client channels.
    pub ce_topo_gr0_sched_restore: Option<bool>,
    /// Bitmask of exposed async CE runlists (bits 6..=12) whose post-switch scheduler re-enable
    /// was deferred because channel RC recovery still held their `SCHED_DISABLE` bits when the
    /// hardware topology switch committed. Retried without repeating the hardware switch once
    /// each bit clears from `scrub_ce.pending_sched_restore_mask`.
    pub ce_topo_async_sched_restore_mask: u32,
    /// Bitmask of async CE runlists (bits 6..=12) disabled by the latest committed CE
    /// topology so HBM pause release never re-enables an unexposed CE runlist.
    pub ce_topo_unexposed_async_mask: u32,
    /// Bitmask of preempted client/UVM/GR runlists whose post-switch resubmission was deferred
    /// alongside a channel RC scheduler hold; promoted to `ce_topo_resubmit_mask` once their
    /// deferred scheduler restoration is confirmed.
    pub ce_topo_deferred_resubmit_mask: u32,
    /// Preserves the requirement to reinitialize the internal CE3 scrubber after a topology
    /// switch (or failed preempt rollback) across retries once `stop_scrub_ce` has cleared
    /// `scrub_ce.active`. Cleared only after confirmed retirement and scrubber restart.
    pub ce_topo_restart_scrub: bool,
    /// BAR1 PDE1 VRAM address & extended directory range `[4..bar1_ext_dir_end)` for cleanup.
    bar1_ext_pdb: u64,
    bar1_ext_pde1: u64,
    bar1_ext_dir_end: u32,
    /// VRAM bytes the extended BAR1 identity window maps from 0 (0: only bar1_bringup's window).
    pub bar1_ext_bytes: u64,
    /// Dynamic BAR1 VA allocator & cached MMU v2 PDE0/PT64K/PT4K state (256 MiB BAR1 SKUs).
    dyn_bar1: DynamicBar1Hw,
    /// GV100 hardware replayable MMU fault buffer ring (`0x100e38..0x100e48`).
    pub fault_ring: ReplayableFaultRing,
    pub fault_ring_phys: u64,
    pub fault_ring_cpu: *mut c_void,
    pub fault_ring_dev: *mut c_void,
    pub fault_ring_entries: u32,
    /// Persistent kernel UVM CE channel entries per runlist so RM user runlist
    /// rebuilds (`runlist_begin`) preserve stock `nvidia-uvm.ko`'s paging channels.
    pub uvm_rl_entries: [KernelVec<(u16, u16, u64, u64)>; MAX_RUNLISTS],
    /// GV100 hardware PCIe P2P Mailbox / NVLink HSHUB peer table (`0..8`).
    pub p2p_peers: [P2pPeerSlot; 8],
    /// GV100 NVLink 2.0 MINION ready flag, one-time PHY/PLL init flag, and per-link peer topology.
    pub nvlink_ready: bool,
    pub nvlink_phy_init_done: bool,
    pub nvlink_links: [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo; 6],
    /// MIG / SMC partition manager (`KMIGMGR`: disabled on GV100/Maxwell/Pascal, enabled on Ampere+).
    pub mig_mgr: KernelMigManager,
    /// Dynamic PMU clock/P-state, power, thermal, and fan control loop state.
    pub clock_perf: ClockPerfTable,
    pub power_policy: PowerPolicyState,
    pub thermal_policy: ThermalPolicyState,
    pub fan_policy: FanPolicyState,
    pub last_pmu_rpc: [u8; 16],
    pub last_throttle: ThermalThrottleLevel,
    /// Reclaimed 4 KiB page-table pages from `unmap_in_pdb_checked` or failed preflights
    /// ready for reuse by `walk_or_alloc_v2_pte4k_checked`.
    pub free_pt_4k: KernelVec<u64>,
    /// Reclaimed 8 KiB (`PDE0`) page-table pages from failed preflights ready for reuse by
    /// `walk_or_alloc_v2_pte4k_checked`.
    pub free_pt_8k: KernelVec<u64>,
    /// All 4 KiB page-table pages allocated by this engine's `alloc_vram_pt_tracked(0x1000, ...)`
    /// so `unmap_in_pdb_checked` only reclaims engine-owned leaf tables (never externally owned
    /// UVM tables).
    owned_pt_4k: KernelVec<Pt4kAllocation>,
    /// Quarantined page-table detaches whose parent clear or TLB invalidation could not be
    /// confirmed; retried on subsequent map/unmap/prepare operations and teardown.
    pub unresolved_pt_detaches: KernelVec<UnresolvedPtDetach>,
    /// Page directory and newly linked page tables owned by an in-flight scatter-map
    /// preparation (`prepare_space_map` .. `finish_space_map`), unwound on abort so failed
    /// scatter maps never leak linked tables.
    pub prepared_map_pdb: u64,
    pub prepared_map_links: KernelVec<CreatedPtLink>,
    /// True when `unmap_in_pdb_checked` mutated PTEs and failed to confirm the subsequent
    /// bus flush or MMU TLB invalidation. Cleared once a later `unmap_in_pdb_checked` or
    /// `deactivate()` confirms a checked bus flush + full (`ALL_VA | ALL_PDB`) TLB invalidation.
    pub pending_unmap_invalidation: bool,
    pub pending_unmap_invalidation_pdb: u64,
    pending_unmap_invalidation_pdbs: KernelVec<u64>,
    pending_unmap_invalidation_overflow: bool,
    failed_pte_restores: KernelVec<FailedPteRestore>,
    failed_pte_restores_overflow: bool,
    unresolved_pd_migrations: KernelVec<UnresolvedPdMigration>,
    external_pd_roots: KernelVec<ExternalPdRoot>,
    /// True when `deactivate()` could not drain `unresolved_pt_detaches` (or left an active
    /// prepared-map journal un-aborted or an unconfirmed explicit-PDB unmap invalidation).
    /// Retained across deactivation so the runtime owner can inspect teardown status and so
    /// subsequent `activate()` / `activate_legacy()` refuses to reset and reuse the VRAM
    /// allocation window after unconfirmed teardown.
    pub pt_quiescence_unconfirmed: bool,
}

struct CheckedBar0Io<'a>(&'a mut LiveEngine);

impl nv_rs_core::gpu::registers::RegisterIo for CheckedBar0Io<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.pci_read32_checked(u64::from(offset))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.pci_write32_checked(u64::from(offset), value)
    }
}

struct LiveScrubCeIo<'a> {
    engine: &'a mut LiveEngine,
    runlists: Option<&'a dyn RunlistOwner>,
}

impl nv_rs_core::gpu::gv100_ce_scrub::ScrubCeHw for LiveScrubCeIo<'_> {
    fn rd32(&self, offset: u64) -> u32 {
        self.engine.pci_read32_checked(offset).unwrap_or(u32::MAX)
    }
    fn wr32(&mut self, offset: u64, value: u32) {
        self.engine.wr32(offset, value);
    }
    fn wr32_checked(&mut self, offset: u64, value: u32) -> bool {
        self.engine.pci_write32_checked(offset, value).is_ok()
    }
    fn pending_sched_restore_masks_mut(&mut self) -> Option<(&mut u32, &mut u32)> {
        Some((
            &mut self.engine.scrub_ce.pending_sched_restore_mask,
            &mut self.engine.scrub_ce.pending_sched_orig_mask,
        ))
    }
    fn keep_sched_disabled(&self, runlist: u32) -> bool {
        (self.engine.ce_topo_hw_dirty && (6..=12).contains(&runlist))
            || self.hbm_owns_sched_disable(runlist)
    }
    fn defer_sched_enable(&self, runlist: u32) -> bool {
        ((self.engine.hbm_sched_held() >> (runlist & 31)) & 1) != 0
    }
    fn hbm_owns_sched_disable(&self, runlist: u32) -> bool {
        ((self.engine.hbm_sched_pause_owned() >> (runlist & 31)) & 1) != 0
    }
    fn busy_us(&mut self, us: u32) {
        unsafe { nv_rs_os_busy_us(us) };
    }
    fn flush_bus(&mut self) -> bool {
        self.engine.flush_bus_checked().is_ok()
    }
    fn disable_channel(&mut self) {
        let gpu_id = self.engine.gpu_id;
        let _ = self.engine.disable(gpu_id, u32::from(SCRUB_CHID));
    }
    fn preempt_tsg(&mut self) -> bool {
        let gpu_id = self.engine.gpu_id;
        self.engine
            .preempt_group(gpu_id, u32::from(SCRUB_TSG), true, None)
            == status::OK
    }
    fn submit_and_flush_runlist(&mut self) -> bool {
        let Some(runlists) = self.runlists else {
            return false;
        };
        let gpu_id = self.engine.gpu_id;
        let st = runlists.submit_runlist(self.engine, gpu_id, SCRUB_RUNLIST);
        self.engine.runlist_flush(gpu_id);
        st == status::OK
    }
    fn channel_busy_or_loaded(&mut self) -> bool {
        let reg = CCSR_BASE + 4 + 8 * u64::from(SCRUB_CHID);
        let Ok(raw) = self.engine.pci_read32_checked(reg) else {
            return true;
        };
        if raw == u32::MAX {
            return true;
        }
        let ch_flags = nv_rs_core::mmu::gv100_channel::channel_status_flags(raw);
        (ch_flags & (2 | 4 | 8 | 64)) != 0
    }
    fn unbind_channel(&mut self) -> bool {
        let gpu_id = self.engine.gpu_id;
        self.engine.unbind(gpu_id, u32::from(SCRUB_CHID)) == status::OK
            && self.engine.flush_bus_checked().is_ok()
    }
}

impl LiveEngine {
    pub const fn uses_mmu_v2(&self) -> bool {
        !self.arch_mode.is_maxwell()
    }

    pub const fn new() -> Self {
        Self {
            #[cfg(not(nv_rs_edu_guest))]
            pci_generation: 0,
            #[cfg(not(nv_rs_edu_guest))]
            deferred_bar1: None,
            runtime_bar1_reserved: false,
            #[cfg(not(nv_rs_edu_guest))]
            removing_pci: core::ptr::null_mut(),
            uvm_lifetime: 0,
            active: false,
            gpu_id: 0,
            pci: core::ptr::null_mut(),
            arch_mode: EngineArchMode::VoltaGv100,
            ptop_copy: None,
            bar1_identity_base: 0,
            bar1_identity_bytes: 0,
            bar2_plan: None,
            bar2_hidden_next: 0,
            method_buf_bytes: DEFAULT_GV100_METHOD_BUF_BYTES,
            method_bufs: KernelVec::new(),
            raw_method_bufs: KernelVec::new(),
            pascal_userd_bar1: None,
            num_channels: 0x1000,
            vram_cursor: 0x7_fd00_0000,
            vram_floor: 0x7_e000_0000,
            dummy_page: 0,
            rm_default_pdb: 0,
            last_map_unconfirmed: false,
            last_map_touched_ptes: false,
            runlist_bufs: [[0; 2]; MAX_RUNLISTS],
            runlist_flip: [0; MAX_RUNLISTS],
            runlist_pending: [[false; 2]; MAX_RUNLISTS],
            runlist_active: 0,
            runlist_write_pos: 0,
            runlist_entries: 0,
            saved_pramin: 0,
            pramin_depth: 0,
            gr_ctx_sizes: [ContextBuffer {
                size: 0,
                alignment: 0,
            }; CONTEXT_BUFFERS],
            gr_ctx_count: 0,
            gr_ctx_vram: 0,
            tsg_gr_ctxs: KernelVec::new(),
            free_blocks: KernelVec::new(),
            bundle_cb_phys: 0,
            pagepool_phys: 0,
            attrib_cb_phys: 0,
            used_runlists: 0,
            tracked_tsgs: KernelVec::new(),
            tracked_channels: KernelVec::new(),
            irq_servicer: StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH),
            irq_armed: false,
            irq_handle: core::ptr::null_mut(),
            bound_irq_handle: core::ptr::null_mut(),
            bound_irq_gen: 0,
            irq_ctx_slot: u8::MAX,
            runtime_gen: 0,
            scrub_ce: ScrubCeState::empty(),
            ce_pce2lce_key: u64::MAX,
            ce_topo_switch_pending: false,
            ce_topo_hw_dirty: false,
            ce_topo_resubmit_mask: 0,
            ce_topo_gr0_sched_restore: None,
            ce_topo_async_sched_restore_mask: 0,
            ce_topo_unexposed_async_mask: 0,
            ce_topo_deferred_resubmit_mask: 0,
            ce_topo_restart_scrub: false,
            bar1_ext_pdb: 0,
            bar1_ext_pde1: 0,
            bar1_ext_dir_end: 0,
            bar1_ext_bytes: 0,
            dyn_bar1: DynamicBar1Hw::new(),
            fault_ring: ReplayableFaultRing::new(),
            fault_ring_phys: 0,
            fault_ring_cpu: core::ptr::null_mut(),
            fault_ring_dev: core::ptr::null_mut(),
            fault_ring_entries: 0,
            uvm_rl_entries: [const { KernelVec::new() }; MAX_RUNLISTS],
            p2p_peers: [P2pPeerSlot::empty(); 8],
            nvlink_ready: false,
            nvlink_phy_init_done: false,
            nvlink_links: [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo {
                active: false,
                remote_gpu_id: 0,
                remote_link: 0,
            }; 6],
            mig_mgr: KernelMigManager::gv100_disabled(),
            clock_perf: ClockPerfTable::gv100_default(),
            power_policy: PowerPolicyState::gv100_default(),
            thermal_policy: ThermalPolicyState::gv100_default(),
            fan_policy: FanPolicyState::passive_board(),
            last_pmu_rpc: [0; 16],
            last_throttle: ThermalThrottleLevel::Nominal,
            free_pt_4k: KernelVec::new(),
            free_pt_8k: KernelVec::new(),
            owned_pt_4k: KernelVec::new(),
            unresolved_pt_detaches: KernelVec::new(),
            prepared_map_pdb: 0,
            prepared_map_links: KernelVec::new(),
            pending_unmap_invalidation: false,
            pending_unmap_invalidation_pdb: 0,
            pending_unmap_invalidation_pdbs: KernelVec::new(),
            pending_unmap_invalidation_overflow: false,
            failed_pte_restores: KernelVec::new(),
            failed_pte_restores_overflow: false,
            unresolved_pd_migrations: KernelVec::new(),
            external_pd_roots: KernelVec::new(),
            pt_quiescence_unconfirmed: false,
        }
    }

    fn record_channel(&mut self, channel: u32) {
        if !self.tracked_channels.as_slice().contains(&channel) {
            let _ = self.tracked_channels.push(channel);
        }
    }

    fn record_tsg(&mut self, tsg_id: u32, runlist: u8) {
        for slot in self.tracked_tsgs.iter_mut() {
            if slot.tsg_id == tsg_id {
                slot.runlist = runlist;
                return;
            }
        }
        let _ = self.tracked_tsgs.push(TsgTrack { tsg_id, runlist });
    }

    fn tsg_runlist_of(&self, tsg_id: u32) -> Option<u8> {
        self.tracked_tsgs
            .iter()
            .find(|t| t.tsg_id == tsg_id)
            .map(|t| t.runlist)
    }

    /// Copy-engine runlists decoded from the PTOP device-info table. BAR0 read failures are kept
    /// as all-ones so a bad read is never taken for an empty PTOP slot. The table is static, so
    /// the first valid decode is cached: routing and preempt always see the same answer.
    fn ptop_copy_runlists(&mut self) -> Option<[Option<u8>; 9]> {
        if self.ptop_copy.is_none() {
            self.ptop_copy = self.read_ptop_copy_runlists();
        }
        self.ptop_copy
    }

    fn read_ptop_copy_runlists(&mut self) -> Option<[Option<u8>; 9]> {
        let words = (0..64).map(|index| {
            let offset = mmu_v1::NV_PTOP_DEVICE_INFO_BASE + index * 4;
            let mut word = 0;
            if unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut word) } == 0 {
                word
            } else {
                u32::MAX
            }
        });
        legacy_fifo::pascal_copy_runlists(words)
    }

    fn maxwell_copy_runlist_mask(&mut self) -> u32 {
        let EngineArchMode::Maxwell(chip) = self.arch_mode else {
            return 0;
        };
        if !legacy_fifo::copy_runlists_from_ptop(chip) {
            return 0;
        }
        self.ptop_copy_runlists()
            .map(legacy_fifo::copy_runlist_mask)
            .unwrap_or(0)
    }

    pub const fn pt_quiescence_unconfirmed(&self) -> bool {
        self.pt_quiescence_unconfirmed
    }

    fn clear_runtime_vecs_preserving_unconfirmed(
        &mut self,
        clear_gr_state: bool,
        runlist_clean: bool,
        clear_method_bufs: bool,
    ) {
        if clear_gr_state {
            self.tsg_gr_ctxs.clear_and_free();
        }
        if runlist_clean {
            self.tracked_tsgs.clear_and_free();
            self.tracked_channels.clear_and_free();
            self.free_blocks.clear_and_free();
        }
        if clear_method_bufs {
            self.method_bufs.clear_and_free();
        self.raw_method_bufs.clear_and_free();
        }
        self.free_pt_4k.clear_and_free();
        self.free_pt_8k.clear_and_free();
        if self.unresolved_pt_detaches.is_empty() {
            self.owned_pt_4k.clear_and_free();
        }
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        for rl in self.uvm_rl_entries.iter_mut() {
            rl.clear_and_free();
        }
    }

    pub fn clear_and_free(&mut self) {
        self.unresolved_pt_detaches.clear_and_free();
        self.clear_runtime_vecs_preserving_unconfirmed(true, true, true);
        self.dyn_bar1.clear_and_free();
        self.prepared_map_links.clear_and_free();
        self.prepared_map_pdb = 0;
        self.pending_unmap_invalidation = false;
        self.pending_unmap_invalidation_pdb = 0;
        self.pending_unmap_invalidation_pdbs.clear_and_free();
        self.pending_unmap_invalidation_overflow = false;
        self.failed_pte_restores.clear_and_free();
        self.failed_pte_restores_overflow = false;
        self.unresolved_pd_migrations.clear_and_free();
        self.external_pd_roots.clear_and_free();
    }

    /// Allocates a coherent 16 KiB sysmem ring and enables GV100 replayable MMU fault
    /// buffer queue 1 (`0x100e38..0x100e48`).
    #[inline(never)]
    pub fn enable_replayable_fault_buffer(&mut self) {
        if !self.active || self.pci.is_null() || self.fault_ring.enabled {
            return;
        }
        let mut phys = 0u64;
        let mut cpu: *mut c_void = core::ptr::null_mut();
        let mut dev: *mut c_void = core::ptr::null_mut();
        let mut entries = 0u32;
        if unsafe {
            nv_rs_uvm_alloc_fault_ring(self.gpu_id, &mut phys, &mut cpu, &mut dev, &mut entries)
        } != 0
        {
            return;
        }
        let mut ring = self.fault_ring;
        if ring.enable(self, phys, entries, false).is_ok() {
            self.fault_ring = ring;
            self.fault_ring_phys = phys;
            self.fault_ring_cpu = cpu;
            self.fault_ring_dev = dev;
            self.fault_ring_entries = entries;
            unsafe { nv_rs_uvm_fault_poll_start() };
        } else {
            unsafe { nv_rs_uvm_free_fault_ring(dev, cpu, phys) };
        }
    }

    /// Disables replayable MMU fault buffer queue 1 and frees the ring backing memory.
    #[inline(never)]
    pub fn disable_replayable_fault_buffer(&mut self) {
        unsafe { nv_rs_uvm_fault_poll_stop() };
        if self.arch_mode.is_pascal() && !self.pci.is_null() {
            if let Ok(op) =
                mmu_v2_pascal::fault_intr_mmio(mmu_v2_pascal::PASCAL_FAULT_QUEUE_REPLAYABLE, false)
            {
                self.exec_legacy_mmio(op);
            }
            self.fault_ring.enabled = false;
        } else if self.fault_ring.enabled && !self.pci.is_null() {
            let mut ring = self.fault_ring;
            let _ = ring.disable(self);
            self.fault_ring = ring;
        } else {
            self.fault_ring.enabled = false;
        }
        if !self.fault_ring_cpu.is_null() || !self.fault_ring_dev.is_null() {
            let dev = self.fault_ring_dev;
            let cpu = self.fault_ring_cpu;
            let phys = self.fault_ring_phys;
            self.fault_ring_dev = core::ptr::null_mut();
            self.fault_ring_cpu = core::ptr::null_mut();
            self.fault_ring_phys = 0;
            self.fault_ring_entries = 0;
            unsafe { nv_rs_uvm_free_fault_ring(dev, cpu, phys) };
        }
    }

    /// Services pending GV100 replayable MMU faults from the hardware ring.
    /// Caller must serialize with `nv_rs_uvm_lock`.
    #[inline(never)]
    pub fn service_replayable_faults(
        &mut self,
        mapper: &mut impl FaultPageMapper,
    ) -> Option<ServiceSummary> {
        if !self.active
            || self.pci.is_null()
            || !self.fault_ring.enabled
            || self.fault_ring_cpu.is_null()
            || self.fault_ring_entries == 0
        {
            return None;
        }
        let entries = unsafe {
            core::slice::from_raw_parts_mut(
                self.fault_ring_cpu.cast::<[u32; 8]>(),
                self.fault_ring_entries as usize,
            )
        };
        let mut ring = self.fault_ring;
        let pending = matches!(ring.has_pending_faults(self, entries), Ok(true));
        if !pending {
            self.fault_ring = ring;
            return None;
        }
        let scratch = unsafe { &mut *core::ptr::addr_of_mut!(FAULT_BATCH_SCRATCH) };
        mapper.set_faulting_gpu(self.gpu_id);
        let res = match ring.service_batch(self, entries, scratch, mapper) {
            Ok(summary) => Some(summary),
            Err(st) => {
                unsafe {
                    nv_rs_gv100_irq_diag_log(
                        self.gpu_id,
                        5,
                        st.0,
                        ring.cached_get,
                        ring.cached_put,
                        ring.max_entries,
                    );
                }
                None
            }
        };
        self.fault_ring = ring;
        res
    }

    /// Arms storm-guarded PGRAPH-only (`0x1000`) PCI interrupts when `live_pci_irq=1`.
    #[inline(never)]
    pub fn arm_pgraph_irq(&mut self) {
        self.arm_pgraph_irq_capturing(None);
    }

    /// Variant of [`Self::arm_pgraph_irq`] that forwards any fatal PGRAPH exceptions
    /// cleared during initial servicer probing into `follow_up`.
    #[inline(never)]
    pub(crate) fn arm_pgraph_irq_capturing(&mut self, follow_up: Option<&mut FatalFaultBatch>) {
        // with nvdriver's own interrupt service off, the GV100's engine non-stall interrupts still become RM events
        // (ga10x_events.rs) on the GPU's cold IRQ owner
        #[cfg(not(nv_rs_edu_guest))]
        if self.active
            && !self.pci.is_null()
            && !unsafe { nv_rs_live_pci_irq() }
            && self.irq_handle.is_null()
            && matches!(self.arch_mode, EngineArchMode::VoltaGv100)
        {
            let (raw, r#gen) = lookup_cold_irq_handle(self.pci);
            if !raw.is_null()
                && r#gen != 0
                && unsafe { crate::ga10x_events::gv100_alone(raw, self.pci, self.gpu_id) } == 0
            {
                self.irq_handle = raw;
                register_live_irq_handle(self.gpu_id, raw);
            }
            return;
        }
        if !self.active || self.pci.is_null() || !unsafe { nv_rs_live_pci_irq() } {
            return;
        }
        self.disarm_pgraph_irq();
        let mut servicer = StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        let _ = StormGuardedServicer::mask_all(self);
        if let Some(batch) = follow_up {
            batch.set_gpu_id(self.gpu_id);
            let mut outcome = ServiceOutcome::default();
            let _ = servicer.thread_service_into_with_sink(self, &mut outcome, batch);
        } else {
            let _ = servicer.thread_service(self);
        }
        self.irq_servicer = servicer;
        if self.irq_servicer.active_mask != 0 && self.irq_servicer.stuck_mask == 0 {
            let (raw, r#gen) = lookup_cold_irq_handle(self.pci);
            if !raw.is_null() && r#gen != 0 {
                let Some(irq_ctx) = self.live_irq_ctx() else {
                    return;
                };
                irq_ctx.sync_from_engine(
                    self.pci,
                    self.gpu_id,
                    self.runtime_gen,
                    self.irq_servicer,
                );
                let ctx_ptr = (irq_ctx as *const LiveIrqContext)
                    .cast_mut()
                    .cast::<c_void>();
                let err = if self.bound_irq_handle == raw && self.bound_irq_gen == r#gen {
                    0
                } else if matches!(self.arch_mode, EngineArchMode::VoltaGv100)
                    && cfg!(not(nv_rs_edu_guest))
                {
                    // on a GV100 the GA10x event code's callbacks wrap these and add RM events from the engines'
                    // non-stall interrupts (ga10x_events.rs)
                    #[cfg(not(nv_rs_edu_guest))]
                    {
                        unsafe {
                            crate::ga10x_events::gv100_chain(
                                raw,
                                self.pci,
                                self.gpu_id,
                                &LIVE_IRQ_OPS,
                                ctx_ptr,
                            )
                        }
                    }
                    #[cfg(nv_rs_edu_guest)]
                    {
                        unsafe { nv_rs_irq_bind(raw, &LIVE_IRQ_OPS, ctx_ptr) }
                    }
                } else {
                    unsafe { nv_rs_irq_bind(raw, &LIVE_IRQ_OPS, ctx_ptr) }
                };
                if err == 0 {
                    self.bound_irq_handle = raw;
                    self.bound_irq_gen = r#gen;
                    self.irq_handle = raw;
                    register_live_irq_handle(self.gpu_id, raw);
                    let arm_err = unsafe { nv_rs_irq_arm(raw) };
                    if arm_err != 0 {
                        unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, arm_err as u32) };
                        self.disarm_pgraph_irq();
                    } else {
                        self.irq_armed = irq_ctx.armed.load(Ordering::Acquire);
                    }
                } else {
                    unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, err as u32) };
                }
            }
        } else {
            let pmc0 = self.rd32(u64::from(PMC_INTR_0));
            let outcome = ServiceOutcome {
                stuck_mask: self.irq_servicer.stuck_mask,
                ..ServiceOutcome::default()
            };
            log_gv100_service_outcome(
                self.gpu_id,
                &outcome,
                self.irq_servicer.active_mask,
                0,
                pmc0,
            );
            unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, self.irq_servicer.stuck_mask) };
        }
    }

    #[inline]
    fn live_irq_ctx(&self) -> Option<&'static LiveIrqContext> {
        let slot = usize::from(self.irq_ctx_slot);
        LIVE_IRQ_CONTEXTS.get(slot)
    }

    /// Disarms all PMC interrupts and quiesces the bound Linux IRQ handle before teardown.
    #[inline(never)]
    pub fn disarm_pgraph_irq(&mut self) {
        register_live_irq_handle(self.gpu_id, core::ptr::null_mut());
        clear_gr_reset_deferred(self.gpu_id);
        if !self.irq_handle.is_null() {
            let handle = self.irq_handle;
            self.irq_handle = core::ptr::null_mut();
            unsafe {
                let _ = nv_rs_irq_quiesce(handle);
            }
        }
        if let Some(irq_ctx) = self.live_irq_ctx() {
            self.irq_servicer = irq_ctx.load_servicer();
            self.irq_armed = irq_ctx.armed.swap(false, Ordering::AcqRel) || self.irq_armed;
            irq_ctx.pci.store(core::ptr::null_mut(), Ordering::Release);
        }
        if self.irq_armed && !self.pci.is_null() {
            let _ = StormGuardedServicer::mask_all(self);
        }
        self.irq_armed = false;
    }

    /// Rebuilds the storm-guarded PGRAPH servicer state while the Linux IRQ line is
    /// quiesced by the caller (without calling `nv_rs_irq_arm`), capturing any newly
    /// arrived fatal PGRAPH exceptions into `batch` so the caller schedules them after
    /// dropping `&mut LiveEngine`.
    #[inline(never)]
    pub fn refresh_pgraph_irq_servicer(
        &mut self,
        only_if_stuck: bool,
        batch: &mut FatalFaultBatch,
    ) {
        if !self.active || self.pci.is_null() || !unsafe { nv_rs_live_pci_irq() } {
            return;
        }
        if let Some(irq_ctx) = self.live_irq_ctx() {
            self.irq_servicer = irq_ctx.load_servicer();
        }
        if only_if_stuck
            && self.irq_servicer.active_mask != 0
            && self.irq_servicer.stuck_mask == 0
        {
            return;
        }
        let mut servicer = StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        let _ = StormGuardedServicer::mask_all(self);
        batch.set_gpu_id(self.gpu_id);
        let mut outcome = ServiceOutcome::default();
        let _ = servicer.thread_service_into_with_sink(self, &mut outcome, batch);
        self.irq_servicer = servicer;
        if let Some(irq_ctx) = self.live_irq_ctx() {
            irq_ctx.sync_from_engine(
                self.pci,
                self.gpu_id,
                self.runtime_gen,
                self.irq_servicer,
            );
        }
        if self.irq_servicer.active_mask == 0 || self.irq_servicer.stuck_mask != 0 {
            let pmc0 = self.rd32(u64::from(PMC_INTR_0));
            log_gv100_service_outcome(
                self.gpu_id,
                &outcome,
                self.irq_servicer.active_mask,
                0,
                pmc0,
            );
            unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, self.irq_servicer.stuck_mask) };
        }
    }

    /// Reads `(NV_PGRAPH_STATUS, NV_PGRAPH_PRI_FECS_CURRENT_CTX, NV_PFIFO_ENGINE_STATUS(0))`
    /// without mutating scheduling or runlist state (used when deferred RC recovery finds an
    /// unattributed instance address). When `skip_pgraph` is true (runtime GR0 reset in flight),
    /// avoids touching PGRAPH registers and reads only `NV_PFIFO_ENGINE_STATUS(0)`.
    #[inline(never)]
    pub fn rc_diag_snapshot(&self, skip_pgraph: bool) -> (u32, u32, u32) {
        if !self.active || self.pci.is_null() {
            return (0, 0, 0);
        }
        if skip_pgraph {
            (u32::MAX, u32::MAX, self.rd32(0x00_2640))
        } else {
            (
                self.rd32(0x40_0700),
                self.rd32(0x40_9b00),
                self.rd32(0x00_2640),
            )
        }
    }

    /// Returns `NV_PFIFO_SCHED_DISABLE` (`0x2630`) bits that must not be re-enabled by
    /// RMAPI/RC/CE while an HBM pause or unknown-clock guard is active on this GPU.
    /// All callers run under `nv_rs_rmapi_lock`.
    fn hbm_sched_held(&self) -> u32 {
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::rmapi_node::hbm_sched_held_mask(self.gpu_id)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            0
        }
    }

    /// Returns only the `NV_PFIFO_SCHED_DISABLE` (`0x2630`) bits HBM itself added and
    /// owns restoring (excluding pre-existing disables protected only by the unknown-clock
    /// guard). Used by RC/CE when normalizing captured pre-HBM original state.
    fn hbm_sched_pause_owned(&self) -> u32 {
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::rmapi_node::hbm_sched_pause_mask(self.gpu_id)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            0
        }
    }

    /// Clears `mask & !self.hbm_sched_held()` in `NV_PFIFO_SCHED_DISABLE` (`0x2630`) during
    /// engine deactivation. Any runlist bits in `mask` that cannot be cleared only because of
    /// HBM's unknown-clock guard (not yet in HBM's `sched_pause_mask`, and not genuinely
    /// pre-disabled in RC's `pending_sched_orig_mask`) are handed off to HBM's
    /// `sched_pause_mask` so HBM baseline recovery restores them after this engine retires.
    fn clear_sched_disable_mask(&self, mask: u32) -> bool {
        let hbm_held = self.hbm_sched_held();
        let hbm_owned = self.hbm_sched_pause_owned();
        let guard_only = mask & hbm_held & !hbm_owned;
        let rc_pre_disabled =
            self.scrub_ce.pending_sched_restore_mask & self.scrub_ce.pending_sched_orig_mask;
        let handoff = guard_only & !rc_pre_disabled;
        #[cfg(not(nv_rs_edu_guest))]
        if handoff != 0 && !crate::rmapi_node::or_hbm_sched_pause_mask(self.gpu_id, handoff) {
            return false;
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = handoff;
        let clear_mask = mask & !hbm_held;
        if clear_mask == 0 {
            return true;
        }
        match self.pci_read32_checked(SCHED_DISABLE_REG) {
            Ok(sched) if sched != u32::MAX && (sched >> 20) != 0xbad => self
                .pci_write32_checked(SCHED_DISABLE_REG, sched & !clear_mask)
                .is_ok(),
            _ => false,
        }
    }

    fn rd32(&self, offset: u64) -> u32 {
        #[cfg(test)]
        if let Some(res) = tests::mock_pci_read32(self.pci, offset) {
            return res.unwrap_or(u32::MAX);
        }
        let mut val = 0u32;
        if !self.pci.is_null() {
            unsafe {
                let _ = nv_rs_pci_read32(self.pci, offset, &mut val);
            }
        }
        val
    }

    fn wr32(&self, offset: u64, val: u32) {
        #[cfg(test)]
        if tests::mock_pci_write32(self.pci, offset, val).is_some() {
            return;
        }
        if !self.pci.is_null() {
            unsafe {
                let _ = nv_rs_pci_write32(self.pci, offset, val);
            }
        }
    }

    /// A 4 KiB arena block: a freed one first, else a new one from the arena.
    fn alloc_block(&mut self) -> Option<u64> {
        self.free_blocks.pop().or_else(|| self.alloc_vram(0x1000, 0x1000))
    }

    /// Puts a freed 4 KiB arena block on the reuse list.
    fn release_block(&mut self, addr: u64) {
        if nv_rs_core::rmapi::channel::reusable_block(
            addr,
            self.vram_cursor,
            self.free_blocks.as_slice(),
        ) {
            // ponytail: on a heap failure the block leaks, as before.
            let _ = self.free_blocks.push(addr);
        }
    }

    fn pci_read32_checked(&self, offset: u64) -> Result<u32, NvStatus> {
        pci_read32_checked(self.pci, offset)
    }

    fn pci_write32_checked(&self, offset: u64, value: u32) -> Result<(), NvStatus> {
        pci_write32_checked(self.pci, offset, value)
    }

    fn pramin_read64_checked(&self, phys: u64) -> Result<u64, NvStatus> {
        let saved = self.pci_read32_checked(PRAMIN_WIN_REG)?;
        if saved == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        let win_lo = (phys >> 16) as u32;
        let win_hi = ((phys + 4) >> 16) as u32;
        let res = (|| {
            self.pci_write32_checked(PRAMIN_WIN_REG, win_lo)?;
            let lo = self.pci_read32_checked(PRAMIN_BASE + (phys & 0xffff))?;
            if win_hi != win_lo {
                self.pci_write32_checked(PRAMIN_WIN_REG, win_hi)?;
            }
            let hi = self.pci_read32_checked(PRAMIN_BASE + ((phys + 4) & 0xffff))?;
            Ok(u64::from(lo) | (u64::from(hi) << 32))
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        let val = res?;
        restore?;
        Ok(val)
    }

    /// Returns true if either 32-bit half of an MMU v2 PDE/PTE read via `pramin_read64_checked`
    /// is all-ones (`0xFFFF_FFFF`), indicating a full or half-failed PCIe/MMIO read sentinel.
    /// Legitimate MMU v2 PDEs, PTEs, and `SPARSE_PTE` always leave reserved bits zero in both
    /// 32-bit halves (low bits `[7,5,4]` / PDE bits `[7:3,0]`; high bits `[55:54]`).
    #[inline]
    fn mmu_entry_half_all_ones(val: u64) -> bool {
        (val as u32) == u32::MAX || ((val >> 32) as u32) == u32::MAX
    }

    fn pramin_write64_checked(&self, phys: u64, val: u64) -> Result<(), (NvStatus, bool)> {
        self.pramin_write_pair_checked((phys, val as u32), (phys + 4, (val >> 32) as u32))
    }

    fn pramin_write_pair_checked(
        &self,
        first: (u64, u32),
        second: (u64, u32),
    ) -> Result<(), (NvStatus, bool)> {
        let saved = self
            .pci_read32_checked(PRAMIN_WIN_REG)
            .map_err(|st| (st, false))?;
        if saved == u32::MAX {
            return Err((status::INVALID_STATE, false));
        }
        let win_first  = (first.0 >> 16) as u32;
        let win_second = (second.0 >> 16) as u32;
        let mut may_have_stored = false;
        let res = (|| {
            self.pci_write32_checked(PRAMIN_WIN_REG, win_first)?;
            may_have_stored = true;
            self.pci_write32_checked(PRAMIN_BASE + (first.0 & 0xffff), first.1)?;
            if win_second != win_first {
                self.pci_write32_checked(PRAMIN_WIN_REG, win_second)?;
            }
            self.pci_write32_checked(PRAMIN_BASE + (second.0 & 0xffff), second.1)
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        if let Err(st) = res {
            return Err((st, may_have_stored));
        }
        restore.map_err(|st| (st, true))
    }

    fn pramin_zero_checked(&self, phys: u64, bytes: u64) -> Result<(), NvStatus> {
        let saved = self.pci_read32_checked(PRAMIN_WIN_REG)?;
        if saved == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        let res = (|| {
            let mut off = 0u64;
            let mut cur_win = u32::MAX;
            while off < bytes {
                let addr = phys + off;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    self.pci_write32_checked(PRAMIN_WIN_REG, win)?;
                    cur_win = win;
                }
                self.pci_write32_checked(PRAMIN_BASE + (addr & 0xffff), 0)?;
                off += 4;
            }
            Ok(())
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        res?;
        restore
    }

    fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(0x1000);
        let next = self.vram_cursor.checked_sub(bytes)? & !(align - 1);
        if next < self.vram_floor {
            return None;
        }
        self.vram_cursor = next;
        Some(next)
    }

    fn pramin_write32(&self, phys: u64, val: u32) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        self.wr32(PRAMIN_WIN_REG, (phys >> 16) as u32);
        self.wr32(PRAMIN_BASE + (phys & 0xffff), val);
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    fn pramin_write32_checked(&self, phys: u64, value: u32) -> Result<(), NvStatus> {
        let saved = self.pci_read32_checked(PRAMIN_WIN_REG)?;
        if saved == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        let write = self.pci_write32_checked(PRAMIN_WIN_REG, (phys >> 16) as u32)
            .and_then(|()| self.pci_write32_checked(PRAMIN_BASE + (phys & 0xffff), value));
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        write.and(restore)
    }

    fn pramin_read32(&self, phys: u64) -> u32 {
        let saved = self.rd32(PRAMIN_WIN_REG);
        self.wr32(PRAMIN_WIN_REG, (phys >> 16) as u32);
        let val = self.rd32(PRAMIN_BASE + (phys & 0xffff));
        self.wr32(PRAMIN_WIN_REG, saved);
        val
    }

    fn pramin_zero(&self, phys: u64, bytes: u64) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        let mut off = 0u64;
        let mut cur_win = u32::MAX;
        while off < bytes {
            let addr = phys + off;
            let win = (addr >> 16) as u32;
            if win != cur_win {
                self.wr32(PRAMIN_WIN_REG, win);
                cur_win = win;
            }
            self.wr32(PRAMIN_BASE + (addr & 0xffff), 0);
            off += 4;
        }
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    fn pramin_write64(&self, phys: u64, val: u64) {
        self.pramin_write32(phys, val as u32);
        self.pramin_write32(phys + 4, (val >> 32) as u32);
    }

    /// Copies `bytes` (4-byte aligned) of VRAM from `src` to `dst` via the BAR0 PRAMIN
    /// window in 256-byte chunks to minimize window switches while keeping stack tiny.
    #[inline(never)]
    fn pramin_copy(&self, dst: u64, src: u64, bytes: u64) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        let mut buf = [core::mem::MaybeUninit::<u32>::uninit(); 64];
        let mut off = 0u64;
        while off < bytes {
            let chunk = ((bytes - off) / 4).min(64) as usize;
            let mut cur_win = u32::MAX;
            for (i, slot) in buf.iter_mut().take(chunk).enumerate() {
                let addr = src + off + (i as u64) * 4;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    self.wr32(PRAMIN_WIN_REG, win);
                    cur_win = win;
                }
                slot.write(self.rd32(PRAMIN_BASE + (addr & 0xffff)));
            }
            cur_win = u32::MAX;
            for (i, slot) in buf.iter().take(chunk).enumerate() {
                let addr = dst + off + (i as u64) * 4;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    self.wr32(PRAMIN_WIN_REG, win);
                    cur_win = win;
                }
                self.wr32(PRAMIN_BASE + (addr & 0xffff), unsafe { slot.assume_init() });
            }
            off += (chunk as u64) * 4;
        }
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    /// Maps a contiguous VRAM range `[phys_base, phys_base + bytes)` at `va_base`
    /// (must lie within the single 512 MiB PDE0 window starting at `0x1_0000_0000`)
    /// using 4 KiB V2 PTEs.
    fn map_v2_range_in_pde0(
        &mut self,
        pde0: u64,
        va_base: u64,
        phys_base: u64,
        bytes: u64,
    ) -> Option<()> {
        let total_pages = bytes.div_ceil(0x1000);
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            // Reuse existing PTE4K table for this PDE0 slot if already allocated.
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let existing = u64::from(self.pramin_read32(pde0_entry_addr))
                | (u64::from(self.pramin_read32(pde0_entry_addr + 4)) << 32);
            let pte4k = if (existing & 0x3) == 2 {
                (existing >> 8) << 12
            } else {
                let page = self.alloc_vram(0x1000, 0x1000)?;
                self.pramin_zero(page, 0x1000);
                self.pramin_write64(pde0_entry_addr, ((page >> 12) << 8) | 2);
                page
            };
            for i in 0..chunk {
                let phys = phys_base + (mapped + i) * 0x1000;
                self.pramin_write64(pte4k + (pte_start + i) * 8, ((phys >> 12) << 8) | 1);
            }
            mapped += chunk;
        }
        Some(())
    }

    /// Allocates a live page directory in VRAM:
    /// - Maxwell (`GM107`–`GM206`): 2-level MMU v1 PDE table (`mmu_v1`).
    /// - Pascal (`GP100`–`GP108`) & Volta (`GV100`): 5-level MMU v2 page directory.
    #[inline(never)]
    pub fn uvm_create_vas(&mut self) -> Option<(u64, u64)> {
        if !self.active || self.pci.is_null() {
            return None;
        }
        if self.arch_mode.is_maxwell() {
            // Maxwell MMU v1: 2-level 40-bit VA, 8-byte dual PDE table (16 KiB = 2048 PDEs).
            let pde = self.alloc_vram(0x4000, 0x1000)?;
            self.pramin_zero(pde, 0x4000);
            self.flush_bus();
            return Some((pde, pde));
        }
        let pde3 = self.alloc_vram(0x1000, 0x1000)?;
        let pde2 = self.alloc_vram(0x1000, 0x1000)?;
        let pde1 = self.alloc_vram(0x1000, 0x1000)?;
        let pde0 = self.alloc_vram(0x2000, 0x1000)?;
        self.pramin_zero(pde3, 0x1000);
        self.pramin_zero(pde2, 0x1000);
        self.pramin_zero(pde1, 0x1000);
        self.pramin_zero(pde0, 0x2000);
        // VA 0x1_0000_0000: pde3_idx=0, pde2_idx=0, pde1_idx=8.
        self.pramin_write64(pde3, ((pde2 >> 12) << 8) | 2);
        self.pramin_write64(pde2, ((pde1 >> 12) << 8) | 2);
        self.pramin_write64(pde1 + 8 * 8, ((pde0 >> 12) << 8) | 2);
        self.flush_bus();
        Some((pde3, pde0))
    }

    /// Maps a contiguous 4 KiB-aligned sysmem or VRAM range into a UVM VA space
    /// (MMU v1 2-level on Maxwell, MMU v2 5-level on Pascal/Volta) and invalidates the MMU TLB.
    /// An attempted map retains ownership of its range even when it returns an error.
    #[inline(never)]
    pub fn uvm_map_range(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        phys_base: u64,
        bytes: u64,
        is_video: bool,
    ) -> Option<Result<(), NvStatus>> {
        if !self.active || self.pci.is_null() || pde3 == 0 || pde0 == 0 {
            return None;
        }
        let total_pages = Self::uvm_range_page_count(va_base, bytes, !self.arch_mode.is_maxwell()).ok()?;
        Some(self.uvm_map_range_checked(pde3, pde0, va_base, total_pages, is_video, |index| phys_base + index * 0x1000))
    }

    fn uvm_range_page_count(va_base: u64, bytes: u64, mmu_v2: bool) -> Result<u64, NvStatus> {
        use nv_rs_core::uvm::interface_dispatch::{UVM_HW_PDE0_WINDOW_BASE, UVM_HW_PDE0_WINDOW_END};

        if bytes == 0 || va_base & 0xfff != 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        let pages = bytes.div_ceil(0x1000);
        let span = pages.checked_mul(0x1000).ok_or(status::INVALID_ARGUMENT)?;
        let end = va_base.checked_add(span).ok_or(status::INVALID_ARGUMENT)?;
        if mmu_v2 && (va_base < UVM_HW_PDE0_WINDOW_BASE || end > UVM_HW_PDE0_WINDOW_END) {
            return Err(status::INVALID_ARGUMENT);
        }
        Ok(pages)
    }

    fn uvm_read_pde_checked(&self, addr: u64) -> Result<u64, NvStatus> {
        let entry = self.pramin_read64_checked(addr)?;
        if Self::mmu_entry_half_all_ones(entry) {
            return Err(status::INVALID_STATE);
        }
        Ok(entry)
    }

    fn uvm_v2_small_pt_checked(&self, pde_addr: u64) -> Result<u64, NvStatus> {
        let pde = self.uvm_read_pde_checked(pde_addr)?;
        match pde as u32 {
            0 => Ok(0),
            lo if (lo & 0x7) == 2 && pde >> 8 != 0 => Ok((pde >> 8) << 12),
            _ => Err(status::INVALID_STATE),
        }
    }

    #[inline(never)]
    fn uvm_map_range_checked(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        total_pages: u64,
        is_video: bool,
        physical_page: impl Fn(u64) -> u64,
    ) -> Result<(), NvStatus> {
        if self.arch_mode.is_maxwell() {
            for p in 0..total_pages {
                let va = va_base + p * 0x1000;
                let walk = mmu_v1::walk_va(va, 16)?;
                let pde_addr = pde3 + u64::from(walk.pde_index) * 8;
                let raw_pde = self.uvm_read_pde_checked(pde_addr)?;
                let dec = mmu_v1::decode_pde_multi(raw_pde);
                let pt_small = if dec.aperture_small == mmu_v1::PdeAperture::VideoMemory
                    && dec.addr_small != 0
                {
                    dec.addr_small
                } else {
                    // 16384 4K PTEs per 64M PDE = 128 KiB small PT (Full).
                    let pt = self.alloc_vram(0x2_0000, 0x1000).ok_or(status::NO_MEMORY)?;
                    self.pramin_zero_checked(pt, 0x2_0000)?;
                    let mut next = dec;
                    next.aperture_small = mmu_v1::PdeAperture::VideoMemory;
                    next.addr_small = pt;
                    next.vol_small = false;
                    self.pramin_write64_checked(pde_addr, mmu_v1::encode_pde_multi(next))
                        .map_err(|(st, _)| st)?;
                    pt
                };
                let pte = mmu_v1::encode_pte(mmu_v1::PteParams {
                    valid: true,
                    privilege: false,
                    read_only: false,
                    encrypted: false,
                    phys_addr: physical_page(p),
                    peer_id: 0,
                    volatile: !is_video,
                    aperture: if is_video {
                        mmu_v1::PteAperture::VideoMemory
                    } else {
                        mmu_v1::PteAperture::SysMemCoh
                    },
                    lock: false,
                    kind: mmu_v1::NV_MMU_PTE_KIND_PITCH,
                    comptagline: 0,
                    read_disable: false,
                    write_disable: false,
                });
                self.pramin_write64_checked(pt_small + u64::from(walk.small_pte_index) * 8, pte)
                    .map_err(|(st, _)| st)?;
            }
            self.flush_bus_checked()?;
            return self.flush_tlb_checked(pde3);
        }
        // PTE flags: VALID=1, VID=0<<1 or SYS_COH=2<<1, VOL=1<<3 for sysmem.
        let pte_flags: u64 = if is_video { 0x01 } else { 0x0d };
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let mut pte4k = self.uvm_v2_small_pt_checked(pde0_entry_addr)?;
            if pte4k == 0 {
                pte4k = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
                self.pramin_zero_checked(pte4k, 0x1000)?;
                let pde = ((pte4k >> 12) << 8) | 2;
                self.pramin_write_pair_checked(
                    (pde0_entry_addr + 4, (pde >> 32) as u32),
                    (pde0_entry_addr, pde as u32),
                ).map_err(|(st, _)| st)?;
            }
            for i in 0..chunk {
                let phys = physical_page(mapped + i);
                self.pramin_write64_checked(pte4k + (pte_start + i) * 8, ((phys >> 12) << 8) | pte_flags)
                    .map_err(|(st, _)| st)?;
            }
            mapped += chunk;
        }
        self.flush_bus_checked()?;
        self.flush_tlb_checked(pde3)
    }

    fn record_failed_unmap_pte(&mut self, pdb: u64, pde0: u64, va: u64, pte_addr: u64) {
        if self.failed_pte_restores.push(FailedPteRestore {
            pdb, pde0, va, pte_addr, state: PteRecoveryState::UnmapClear,
        }).is_none() {
            self.failed_pte_restores_overflow = true;
        }
    }

    fn unmap_leaf_checked(&self, pdb: u64, pde0: u64, va: u64) -> Result<(u64, u64, u64), NvStatus> {
        if self.arch_mode.is_maxwell() {
            let walk = mmu_v1::walk_va(va, 16)?;
            let pde = self.uvm_read_pde_checked(pdb + u64::from(walk.pde_index) * 8)?;
            let pde = mmu_v1::decode_pde_multi(pde);
            let table = match pde.aperture_small {
                mmu_v1::PdeAperture::Invalid => 0,
                mmu_v1::PdeAperture::VideoMemory if pde.addr_small != 0 => pde.addr_small,
                _ => return Err(status::INVALID_STATE),
            };
            Ok((table, u64::from(walk.small_pte_index), 0x4000))
        } else {
            let table = if pde0 == 0 {
                self.walk_v2_pte4k_with_slot_checked(pdb, va)?.map_or(0, |(_, table)| table)
            } else {
                let slot = (va >> 21) & 0xff;
                self.uvm_v2_small_pt_checked(pde0 + slot * 16 + 8)?
            };
            Ok((table, (va >> 12) & 0x1ff, 512))
        }
    }

    #[inline(never)]
    pub fn uvm_unmap_range(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        bytes: u64,
        extra_tlb_pde3: u64,
    ) -> NvStatus {
        if !self.active || self.pci.is_null() || pde3 == 0 || pde0 == 0 {
            return status::INVALID_STATE;
        }
        let pages = match Self::uvm_range_page_count(va_base, bytes, !self.arch_mode.is_maxwell()) {
            Ok(pages) => pages,
            Err(st) => return st,
        };
        let va_end = va_base + pages * 0x1000;
        if self.arch_mode.is_maxwell() && let Err(st) = mmu_v1::walk_va(va_end - 0x1000, 16) {
            return st;
        }
        let maxwell = self.arch_mode.is_maxwell();
        let prior_pte = |r: &FailedPteRestore| {
            let same_table = if maxwell { r.pdb == pde3 } else { r.pde0 == pde0 };
            same_table && r.state == PteRecoveryState::UnmapClear && (va_base..va_end).contains(&r.va)
        };
        let other_ptes = self.failed_pte_restores.iter().filter(|r| !prior_pte(r)).count();
        let Some(capacity) = other_ptes.checked_add(pages as usize) else {
            return status::NO_MEMORY;
        };
        if !self.failed_pte_restores.reserve_total(capacity) {
            return status::NO_MEMORY;
        }
        self.failed_pte_restores.retain_unordered(|r| !prior_pte(r));
        let mut processed = 0;
        let mut clear_err = None;
        while processed < pages {
            let va = va_base + processed * 0x1000;
            let (table, first, entries) = match self.unmap_leaf_checked(pde3, pde0, va) {
                Ok(leaf) => leaf,
                Err(st) => {
                    clear_err.get_or_insert(st);
                    for i in processed..pages {
                        self.record_failed_unmap_pte(pde3, pde0, va_base + i * 0x1000, 0);
                    }
                    break;
                }
            };
            let count = (entries - first).min(pages - processed);
            if table != 0 {
                for i in 0..count {
                    let addr = table + (first + i) * 8;
                    if clear_err.is_none() {
                        match self.pramin_write64_checked(addr, 0) {
                            Ok(()) => continue,
                            Err((st, _)) => clear_err = Some(st),
                        }
                    }
                    self.record_failed_unmap_pte(pde3, pde0, va + i * 0x1000, addr);
                }
            }
            processed += count;
        }
        let ret = match clear_err {
            Some(st) => Err(st),
            None => (|| {
                self.flush_bus_checked()?;
                self.flush_tlb_checked(pde3)?;
                if extra_tlb_pde3 != 0 && extra_tlb_pde3 != pde3 {
                    self.flush_tlb_checked(extra_tlb_pde3)?;
                }
                Ok(())
            })(),
        };
        if let Err(st) = ret {
            self.record_pending_unmap_invalidation(pde3);
            if extra_tlb_pde3 != 0 && extra_tlb_pde3 != pde3 {
                self.record_pending_unmap_invalidation(extra_tlb_pde3);
            }
            return st;
        }
        self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        self.release_empty_pte_restore_capacity();
        status::OK
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_unmap_sysmem(
        &mut self,
        backing: nv_rs_core::uvm::interface_dispatch::UvmSysmemBacking,
        va: u64,
        bytes: u64,
        active_pde3: u64,
    ) -> bool {
        self.uvm_unmap_range(backing.pde3, backing.pde0, va, bytes, active_pde3) == status::OK
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_has_lifetime(&self, lifetime: u64) -> bool {
        lifetime != 0 && self.uvm_lifetime == lifetime
    }

    /// Maps an arbitrary list of 4 KiB sysmem physical page addresses (`page_phys`)
    /// into a UVM VA space's `pde0` and invalidates the GV100 MMU TLB for `pde3`.
    #[inline(never)]
    pub fn uvm_map_pages(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        page_phys: &[u64],
    ) -> Option<Result<(), NvStatus>> {
        if !self.active || self.pci.is_null() || pde3 == 0 || pde0 == 0 {
            return None;
        }
        let bytes = (page_phys.len() as u64).checked_mul(0x1000)?;
        let total_pages = Self::uvm_range_page_count(va_base, bytes, !self.arch_mode.is_maxwell()).ok()?;
        Some(self.uvm_map_range_checked(pde3, pde0, va_base, total_pages, false, |index| page_phys[index as usize]))
    }

    /// Lazily allocates the root page directory for the RM-managed default VA space:
    /// - Maxwell (`GM107`–`GM206`): 16 KiB MMU v1 2-level PDE table (`mmu_v1`).
    /// - Pascal+ (`GP100`+ / `GV100`): 4 KiB MMU v2 `PDE3` root table.
    #[inline(never)]
    pub fn ensure_rm_default_pdb(&mut self) -> Option<u64> {
        if !self.active || self.pci.is_null() {
            return None;
        }
        if self.rm_default_pdb == 0 {
            let root_bytes = if self.arch_mode.is_maxwell() {
                0x4000
            } else {
                0x1000
            };
            let saved_cursor = self.vram_cursor;
            let root = self.alloc_vram(root_bytes, 0x1000)?;
            if self.pramin_zero_checked(root, root_bytes).is_err()
                || self.flush_bus_checked().is_err()
            {
                self.vram_cursor = saved_cursor;
                return None;
            }
            self.rm_default_pdb = root;
        }
        Some(self.rm_default_pdb)
    }

    fn is_default_pdb(&self, pde3: u64) -> bool {
        self.rm_default_pdb != 0 && pde3 == self.rm_default_pdb
    }

    fn pt_floor(&self, is_default_root: bool) -> u64 {
        if is_default_root {
            self.vram_floor
        } else {
            self.vram_floor.saturating_add(PT_RESERVE_BYTES)
        }
    }

    fn alloc_vram_pt_tracked(&mut self, bytes: u64, is_default_root: bool) -> Option<(u64, bool)> {
        match bytes {
            0x1000 => {
                if let Some(reused) = self.free_pt_4k.pop() {
                    if let Some(allocation) = self.owned_pt_4k.iter_mut().find(|a| a.phys == reused)
                    {
                        allocation.generation += 1;
                    }
                    return Some((reused, true));
                }
                if !self
                    .owned_pt_4k
                    .reserve_total(self.owned_pt_4k.len().saturating_add(1))
                {
                    return None;
                }
            }
            0x2000 => {
                if let Some(reused) = self.free_pt_8k.pop() {
                    return Some((reused, true));
                }
            }
            _ => {}
        }
        // Keep up to 16 MiB headroom above `vram_floor` for explicit-PDB page tables so they
        // cannot starve channel instance blocks, runlists, or GR context buffers, while letting
        // the RM default root allocate down to `vram_floor` (exact parity with the base allocator
        // on clamped Pascal GPUs such as GP100 with `vram_limit_mb=128`, where the arena is 12 MiB).
        let next = self.vram_cursor.checked_sub(bytes)? & !0xfff;
        if next < self.pt_floor(is_default_root) {
            return None;
        }
        self.vram_cursor = next;
        if bytes == 0x1000 {
            let _ = self.owned_pt_4k.push(Pt4kAllocation {
                phys: next,
                generation: 0,
            });
        }
        Some((next, false))
    }

    #[cfg(test)]
    fn alloc_vram_pt(&mut self, bytes: u64) -> Option<u64> {
        self.alloc_vram_pt_tracked(bytes, false)
            .map(|(page, _)| page)
    }

    #[cfg(test)]
    fn alloc_vram_pt_for_root(&mut self, bytes: u64, is_default_root: bool) -> Option<u64> {
        self.alloc_vram_pt_tracked(bytes, is_default_root)
            .map(|(page, _)| page)
    }

    fn pt_4k_allocation(&self, phys: u64) -> Option<&Pt4kAllocation> {
        self.owned_pt_4k.as_slice().iter().find(|a| a.phys == phys)
    }

    fn pt_allocation_generation(&self, phys: u64, bytes: u64) -> u64 {
        if bytes == 0x1000 {
            return self.pt_4k_allocation(phys).map_or(0, |a| a.generation);
        }
        0
    }

    #[inline(never)]
    fn reclaim_invalidated_pt(
        &mut self,
        parent_slot: u64,
        child_phys: u64,
        child_bytes: u64,
    ) -> bool {
        if self.unresolved_pt_detaches.as_slice().iter().any(|entry| {
            entry.child_phys == child_phys
                && !entry.parent_cleared
                && entry.parent_entry_phys != parent_slot
        }) {
            return false;
        }
        let pool = match child_bytes {
            0x1000 => &mut self.free_pt_4k,
            0x2000 => &mut self.free_pt_8k,
            _ => return false,
        };
        if !pool.as_slice().contains(&child_phys) && pool.push(child_phys).is_none() {
            return false;
        }
        let range = child_phys..child_phys + child_bytes;
        self.failed_pte_restores
            .retain_unordered(|restore| !range.contains(&restore.pte_addr));
        true
    }

    /// Retires any matching quarantine record once ownership of releasing `child_phys`
    /// has been confirmed (after parent detachment + bus flush + TLB invalidation) and
    /// BEFORE `child_phys` is returned to `free_pt_4k` / `free_pt_8k`.
    #[inline(never)]
    fn retire_unresolved_pt_detach(&mut self, parent_entry_phys: u64, child_phys: u64) {
        self.unresolved_pt_detaches.retain(|entry| {
            entry.parent_entry_phys != parent_entry_phys || entry.child_phys != child_phys
        });
    }

    fn table_has_quarantined_child(&self, table_phys: u64, table_bytes: u64) -> bool {
        let table_end = table_phys.saturating_add(table_bytes);
        self.unresolved_pt_detaches.as_slice().iter().any(|entry| {
            !entry.parent_cleared
                && entry.parent_entry_phys >= table_phys
                && entry.parent_entry_phys < table_end
        })
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn record_unresolved_pt_detach_with_sparse(
        &mut self,
        pde3: u64,
        pde3_index: u8,
        parent_entry_phys: u64,
        child_phys: u64,
        child_bytes: u64,
        parent_cleared: bool,
        detach_started: bool,
        owns_child_alloc: bool,
        sparse_adopted: bool,
        sparse_adopt_pending: bool,
    ) {
        let can_carry_sparse = child_bytes == 0x1000 && !parent_cleared;
        let next_adopted = can_carry_sparse && sparse_adopted;
        let next_pending = can_carry_sparse && !next_adopted && sparse_adopt_pending;
        let child_generation = self.pt_allocation_generation(child_phys, child_bytes);
        for existing in self.unresolved_pt_detaches.iter_mut() {
            if existing.parent_entry_phys == parent_entry_phys
                && existing.child_phys == child_phys
                && existing.child_generation == child_generation
            {
                existing.parent_cleared = existing.parent_cleared && parent_cleared;
                existing.detach_started = existing.detach_started || detach_started;
                existing.owns_child_alloc = existing.owns_child_alloc || owns_child_alloc;
                if existing.child_bytes == 0x1000 && !existing.parent_cleared {
                    existing.sparse_adopted = existing.sparse_adopted || next_adopted;
                    existing.sparse_adopt_pending =
                        !existing.sparse_adopted && (existing.sparse_adopt_pending || next_pending);
                } else {
                    existing.sparse_adopted = false;
                    existing.sparse_adopt_pending = false;
                }
                return;
            }
        }
        let _ = self.unresolved_pt_detaches.push(UnresolvedPtDetach {
            pde3,
            pde3_index,
            child_generation,
            parent_entry_phys,
            child_phys,
            child_bytes,
            parent_cleared,
            detach_started,
            owns_child_alloc,
            sparse_adopted: next_adopted,
            sparse_adopt_pending: next_pending,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn record_unresolved_pt_detach(
        &mut self,
        pde3: u64,
        pde3_index: u8,
        parent_entry_phys: u64,
        child_phys: u64,
        child_bytes: u64,
        parent_cleared: bool,
        detach_started: bool,
        owns_child_alloc: bool,
    ) {
        self.record_unresolved_pt_detach_with_sparse(
            pde3,
            pde3_index,
            parent_entry_phys,
            child_phys,
            child_bytes,
            parent_cleared,
            detach_started,
            owns_child_alloc,
            false,
            false,
        );
    }

    /// Unwinds newly created parent->child page-table links (skipping any marked `retain`)
    /// in reverse creation order (child-most first), flushes the bus and invalidates the MMU
    /// TLB for `pde3`, and returns detached pages to `free_pt_4k` / `free_pt_8k` only when
    /// every non-retained parent clear and invalidation succeeds. Unconfirmed detaches (and
    /// any ancestors deferred behind a failed child clear) are quarantined in
    /// `unresolved_pt_detaches` (for which capacity was pre-reserved) with
    /// `owns_child_alloc = true`.
    #[inline(never)]
    fn retire_created_pt_links(&mut self, pde3: u64, created_links: &mut KernelVec<CreatedPtLink>) {
        if !created_links.as_slice().iter().any(|link| !link.retain) {
            return;
        }
        let mut all_cleared = true;
        let link_count = created_links.len();
        for idx in (0..link_count).rev() {
            let link = created_links.as_slice()[idx];
            if link.retain {
                continue;
            }
            if link.deferred_by_child {
                if link.parent_link_idx != NO_CREATED_LINK {
                    if let Some(parent) = created_links
                        .as_mut_slice()
                        .get_mut(link.parent_link_idx as usize)
                    {
                        parent.deferred_by_child = true;
                    }
                }
                all_cleared = false;
                continue;
            }
            match self.pramin_write64_checked(link.parent_entry_phys, 0) {
                Ok(()) => {
                    let slot = &mut created_links.as_mut_slice()[idx];
                    slot.parent_cleared = true;
                    slot.detach_started = true;
                }
                Err((_, may_have_stored)) => {
                    let slice = created_links.as_mut_slice();
                    slice[idx].detach_started = may_have_stored;
                    if link.parent_link_idx != NO_CREATED_LINK {
                        if let Some(parent) = slice.get_mut(link.parent_link_idx as usize) {
                            parent.deferred_by_child = true;
                        }
                    }
                    all_cleared = false;
                }
            }
        }
        let invalidated = self.flush_bus_checked().is_ok() && self.flush_tlb_checked(pde3).is_ok();
        let retired = all_cleared && invalidated;
        if retired {
            let mut need_4k = 0usize;
            let mut need_8k = 0usize;
            for link in created_links.as_slice() {
                if link.retain {
                    continue;
                }
                match link.child_bytes {
                    0x1000 => need_4k = need_4k.saturating_add(1),
                    0x2000 => need_8k = need_8k.saturating_add(1),
                    _ => {}
                }
            }
            let cap_4k = self
                .free_pt_4k
                .reserve_total(self.free_pt_4k.len().saturating_add(need_4k));
            let cap_8k = self
                .free_pt_8k
                .reserve_total(self.free_pt_8k.len().saturating_add(need_8k));
            if cap_4k && cap_8k {
                while let Some(link) = created_links.pop() {
                    if link.retain {
                        continue;
                    }
                    self.retire_unresolved_pt_detach(link.parent_entry_phys, link.child_phys);
                    if !self.reclaim_invalidated_pt(
                        link.parent_entry_phys,
                        link.child_phys,
                        link.child_bytes,
                    ) {
                        self.record_unresolved_pt_detach(
                            pde3,
                            link.pde3_index,
                            link.parent_entry_phys,
                            link.child_phys,
                            link.child_bytes,
                            link.parent_cleared,
                            link.detach_started,
                            true,
                        );
                    }
                }
                self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
                return;
            }
        }
        // Quarantine in child-most-first order for later retry or teardown, preserving exclusive
        // child allocation ownership for links created by this failed transaction.
        while let Some(link) = created_links.pop() {
            if link.retain {
                continue;
            }
            self.record_unresolved_pt_detach(
                pde3,
                link.pde3_index,
                link.parent_entry_phys,
                link.child_phys,
                link.child_bytes,
                link.parent_cleared,
                link.detach_started,
                true,
            );
        }
        if invalidated {
            self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        }
    }

    /// Retries quarantined page-table detaches for `target_pde3`, reclaiming empty pages into
    /// `free_pt_4k` / `free_pt_8k` only once parent detachment + bus flush + TLB invalidation
    /// are confirmed. Still-linked tables that verify non-zero remain tracked in
    /// `unresolved_pt_detaches` (and keep `pt_quiescence_unconfirmed` latched across teardown)
    /// until their live/failed-rollback entries are unmapped.
    #[inline(never)]
    fn retry_unresolved_pt_detaches_for_pdb(&mut self, target_pde3: u64) {
        let _ = self.retry_unresolved_pt_detaches_for_pdb_impl(target_pde3, false, PdRetirement::AbandonedOnly);
    }

    #[inline(never)]
    fn retry_unresolved_pt_detaches_for_pdb_impl(
        &mut self,
        target_pde3: u64,
        allow_sparse_teardown: bool,
        retirement: PdRetirement,
    ) -> (bool, usize) {
        if self.unresolved_pt_detaches.is_empty()
            || !self.active
            || self.pci.is_null()
            || target_pde3 == 0
            || self.pdb_has_unresolved_migration(target_pde3)
        {
            return (false, 0);
        }
        let mut remaining = AutoKernelVec::<UnresolvedPtDetach>::new();
        let mut ready = AutoKernelVec::<UnresolvedPtDetach>::new();
        let mut any_full_invalidation = false;
        let mut total_promoted = 0usize;
        // Up to 5 passes (one per MMU v2 hierarchy level) so ancestors deferred behind an
        // out-of-order pending child resolve once their children finish in an earlier pass.
        for _pass in 0..5 {
            if !self
                .unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.pde3 == target_pde3)
            {
                return (any_full_invalidation, total_promoted);
            }
            let total = self.unresolved_pt_detaches.len();
            remaining.0.clear_len();
            ready.0.clear_len();
            if !remaining.0.reserve_total(total) || !ready.0.reserve_total(total) {
                return (any_full_invalidation, total_promoted);
            }
            let mut io_failed = false;
            let mut need_4k = 0usize;
            let mut need_8k = 0usize;
            for cur_idx in 0..total {
                let mut entry = self.unresolved_pt_detaches.as_slice()[cur_idx];
                if entry.pde3 != target_pde3 || io_failed {
                    let _ = remaining.0.push(entry);
                    continue;
                }
                if entry.child_generation
                    != self.pt_allocation_generation(entry.child_phys, entry.child_bytes)
                {
                    continue;
                }
                let entry_end = entry.child_phys.saturating_add(entry.child_bytes);
                let has_pending_child = remaining
                    .0
                    .as_slice()
                    .iter()
                    .chain(self.unresolved_pt_detaches.as_slice()[cur_idx + 1..].iter())
                    .any(|other| {
                        !other.parent_cleared
                            && other.parent_entry_phys >= entry.child_phys
                            && other.parent_entry_phys < entry_end
                    });
                if has_pending_child {
                    let _ = remaining.0.push(entry);
                    continue;
                }
                if !entry.parent_cleared {
                    let existing = match self.pramin_read64_checked(entry.parent_entry_phys) {
                        Ok(v) if !Self::mmu_entry_half_all_ones(v) => v,
                        _ => {
                            io_failed = true;
                            let _ = remaining.0.push(entry);
                            continue;
                        }
                    };
                    let expected = ((entry.child_phys >> 12) << 8) | 2;
                    if existing == expected {
                        if !allow_sparse_teardown
                            && self.table_has_failed_pte_restore(
                                target_pde3, entry.child_phys, entry.child_bytes,
                            )
                        {
                            let _ = remaining.0.push(entry);
                            continue;
                        }
                        let table_reclaimable = if allow_sparse_teardown
                            && entry.sparse_adopted
                            && entry.child_bytes == 0x1000
                        {
                            self.table_all_zero_or_sparse_checked(
                                entry.child_phys,
                                entry.child_bytes,
                            )
                        } else {
                            self.table_all_zero_checked(entry.child_phys, entry.child_bytes)
                        };
                        match table_reclaimable {
                            Ok(true) => {
                                match self.pramin_write64_checked(entry.parent_entry_phys, 0) {
                                    Ok(()) => {
                                        entry.parent_cleared = true;
                                        entry.detach_started = true;
                                    }
                                    Err((_, may_have_stored)) => {
                                        if may_have_stored {
                                            entry.detach_started = true;
                                        }
                                        io_failed = true;
                                        let _ = remaining.0.push(entry);
                                        continue;
                                    }
                                }
                            }
                            Ok(false) => {
                                // Table still holds nonzero entries (e.g. failed-rollback PTEs
                                // or an adopted live mapping): keep the record tracked until
                                // unmapped so teardown never reports clean while a linked page
                                // table still points into this VRAM window.
                                let _ = remaining.0.push(entry);
                                continue;
                            }
                            Err(_) => {
                                io_failed = true;
                                let _ = remaining.0.push(entry);
                                continue;
                            }
                        }
                    } else if !entry.detach_started && !entry.owns_child_alloc {
                        // Abort failed to read the parent slot before any detach write was
                        // attempted (and this record does not carry exclusive allocation
                        // ownership), and the slot no longer points to `child_phys` (already
                        // reclaimed by prefix rollback/unmap or replaced). Retire the record
                        // without double-freeing.
                        continue;
                    } else {
                        entry.parent_cleared = true;
                    }
                }
                match entry.child_bytes {
                    0x1000 => need_4k = need_4k.saturating_add(1),
                    0x2000 => need_8k = need_8k.saturating_add(1),
                    _ => {}
                }
                let _ = ready.0.push(entry);
            }
            let can_reclaim = !ready.0.is_empty()
                && self
                    .free_pt_4k
                    .reserve_total(self.free_pt_4k.len().saturating_add(need_4k))
                && self
                    .free_pt_8k
                    .reserve_total(self.free_pt_8k.len().saturating_add(need_8k))
                && self.flush_bus_checked().is_ok()
                && self.flush_tlb_checked(target_pde3).is_ok();
            if can_reclaim {
                for &entry in ready.0.as_slice() {
                    if !self.reclaim_invalidated_pt(
                        entry.parent_entry_phys,
                        entry.child_phys,
                        entry.child_bytes,
                    ) {
                        let _ = remaining.0.push(entry);
                    }
                }
            }
            self.unresolved_pt_detaches.clear_len();
            if !can_reclaim {
                for &entry in ready.0.as_slice() {
                    let _ = self.unresolved_pt_detaches.push(entry);
                }
            }
            for &entry in remaining.0.as_slice() {
                let _ = self.unresolved_pt_detaches.push(entry);
            }
            let mut promoted = 0usize;
            if can_reclaim {
                any_full_invalidation = true;
                promoted = self.on_full_invalidation_confirmed(retirement);
                total_promoted = total_promoted.saturating_add(promoted);
            }
            if io_failed
                || (self.unresolved_pt_detaches.len() >= total
                    && !(allow_sparse_teardown && promoted > 0))
            {
                break;
            }
        }
        (any_full_invalidation, total_promoted)
    }

    /// Walks (allocating intermediate tables in VRAM as needed) the 5-level GV100 MMU v2
    /// page table from `pde3` to the 4 KiB PTE table covering `va`, recording every newly
    /// published parent->child link in `created_links` (with O(1) `parent_link_idx` chaining)
    /// and propagating PCI/PRAMIN errors.
    #[inline(never)]
    fn walk_or_alloc_v2_pte4k_with_ancestors(
        &mut self,
        pde3: u64,
        va: u64,
        created_links: &mut KernelVec<CreatedPtLink>,
        ancestors: &mut CreatedAncestorTracker,
    ) -> Result<u64, NvStatus> {
        let is_default_root = self.is_default_pdb(pde3);
        let pde3_index = nv_rs_core::uvm::mmu_v2::va_indices_4k(va).0 as u8;
        let mut read_or_alloc = |entry_addr: u64,
                                 bytes: u64,
                                 parent_link_idx: u32,
                                 is_leaf: bool|
         -> Result<(u64, Option<u32>), NvStatus> {
            let pde0_lo = if is_leaf {
                let lo = self.pramin_read64_checked(entry_addr - 8)?;
                if Self::mmu_entry_half_all_ones(lo) {
                    return Err(status::INVALID_STATE);
                }
                lo
            } else {
                0
            };
            let existing = self.pramin_read64_checked(entry_addr)?;
            if Self::mmu_entry_half_all_ones(existing) {
                return Err(status::INVALID_STATE);
            }
            if is_leaf && pde0_lo != 0 {
                return Err(status::NOT_SUPPORTED);
            }
            // MMU v2 PDE bits 2:1 = aperture (0 invalid, 1 vidmem, 2/3 sysmem), bit 0 = IS_PTE.
            match existing & 0x7 {
                0x2 => Ok((((existing >> 8) << 12), None)),
                0x0 if existing == 0 => {
                    if created_links.len() >= NO_CREATED_LINK as usize {
                        return Err(status::NO_MEMORY);
                    }
                    // Reserve BOTH link-journal capacity and quarantine recovery capacity BEFORE
                    // allocating or publishing the child table so rollback/quarantine cannot OOM
                    // and lose a page after the parent PDE is written.
                    let quarantine_needed = self
                        .unresolved_pt_detaches
                        .len()
                        .checked_add(self.prepared_map_links.len())
                        .and_then(|n| n.checked_add(created_links.len()))
                        .and_then(|n| n.checked_add(1))
                        .ok_or(status::NO_MEMORY)?;
                    if !created_links.reserve_one()
                        || !self.unresolved_pt_detaches.reserve_total(quarantine_needed)
                    {
                        return Err(status::NO_MEMORY);
                    }
                    let saved_cursor = self.vram_cursor;
                    let (page, reused) = self
                        .alloc_vram_pt_tracked(bytes, is_default_root)
                        .ok_or(status::NO_MEMORY)?;
                    let rollback_alloc = |this: &mut Self| {
                        if reused {
                            match bytes {
                                0x1000 => {
                                    let _ = this.free_pt_4k.push(page);
                                }
                                0x2000 => {
                                    let _ = this.free_pt_8k.push(page);
                                }
                                _ => {}
                            }
                        } else {
                            if bytes == 0x1000 {
                                let _ = this.owned_pt_4k.pop();
                            }
                            this.vram_cursor = saved_cursor;
                        }
                    };
                    if let Err(st) = self.pramin_zero_checked(page, bytes) {
                        rollback_alloc(self);
                        return Err(st);
                    }
                    // Once the parent PDE write may have stored, record the link so caller
                    // unwind attempts retirement + invalidation (or quarantines the page)
                    // instead of rolling back `vram_cursor` or reusing `page` prematurely.
                    if let Err((st, may_have_stored)) =
                        self.pramin_write64_checked(entry_addr, ((page >> 12) << 8) | 2)
                    {
                        if may_have_stored {
                            let _ = created_links.push(CreatedPtLink {
                                parent_entry_phys: entry_addr,
                                child_phys: page,
                                child_bytes: bytes,
                                parent_link_idx,
                                pde3_index,
                                parent_cleared: false,
                                retain: false,
                                deferred_by_child: false,
                                is_leaf,
                                detach_started: false,
                                sparse_adopted: false,
                                sparse_adopt_pending: false,
                            });
                        } else {
                            rollback_alloc(self);
                        }
                        return Err(st);
                    }
                    let link_idx = created_links.len() as u32;
                    let _ = created_links.push(CreatedPtLink {
                        parent_entry_phys: entry_addr,
                        child_phys: page,
                        child_bytes: bytes,
                        parent_link_idx,
                        pde3_index,
                        parent_cleared: false,
                        retain: false,
                        deferred_by_child: false,
                        is_leaf,
                        detach_started: false,
                        sparse_adopted: false,
                        sparse_adopt_pending: false,
                    });
                    Ok((page, Some(link_idx)))
                }
                // Refuse to overwrite system-aperture PDEs or large-page PTEs that PRAMIN cannot walk.
                _ => Err(status::NOT_SUPPORTED),
            }
        };
        let (pde2, pde2_created) = read_or_alloc(
            pde3 + u64::from(pde3_index) * 8,
            0x1000,
            NO_CREATED_LINK,
            false,
        )?;
        let pde2_idx = ancestors.record_or_lookup(0, pde2, pde2_created);
        let i2 = (va >> 38) & 0x1ff;
        let (pde1, pde1_created) = read_or_alloc(pde2 + i2 * 8, 0x1000, pde2_idx, false)?;
        let pde1_idx = ancestors.record_or_lookup(1, pde1, pde1_created);
        let i1 = (va >> 29) & 0x1ff;
        let (pde0, pde0_created) = read_or_alloc(pde1 + i1 * 8, 0x2000, pde1_idx, false)?;
        let pde0_idx = ancestors.record_or_lookup(2, pde0, pde0_created);
        let i0 = (va >> 21) & 0xff;
        let (pte4k, _) = read_or_alloc(pde0 + i0 * 16 + 8, 0x1000, pde0_idx, true)?;
        Ok(pte4k)
    }

    #[inline(never)]
    fn walk_or_alloc_v2_pte4k_checked(
        &mut self,
        pde3: u64,
        va: u64,
        created_links: &mut KernelVec<CreatedPtLink>,
    ) -> Result<u64, NvStatus> {
        let mut ancestors = CreatedAncestorTracker::new();
        self.walk_or_alloc_v2_pte4k_with_ancestors(pde3, va, created_links, &mut ancestors)
    }

    /// Prepares all intermediate page tables before writing any leaf PTE.
    #[inline(never)]
    fn prepare_v2_tables_tracked(
        &mut self,
        pde3: u64,
        ranges: &[(u64, u64)],
        created_links: &mut KernelVec<CreatedPtLink>,
    ) -> Result<(), NvStatus> {
        self.retry_unresolved_pt_detaches_for_pdb(pde3);
        let mut ancestors = CreatedAncestorTracker::new();
        for &(va_base, page_count) in ranges {
            let mut idx = 0u64;
            while idx < page_count {
                let va = va_base + idx * 0x1000;
                if let Err(st) =
                    self.walk_or_alloc_v2_pte4k_with_ancestors(pde3, va, created_links, &mut ancestors)
                {
                    self.retire_created_pt_links(pde3, created_links);
                    return Err(st);
                }
                let pte_start = (va >> 12) & 0x1ff;
                idx += (512 - pte_start).min(page_count - idx);
            }
        }
        Ok(())
    }

    /// Advances a monotonic cursor over `created_links` to match the 4 KiB leaf link for the
    /// current Pass-2 2 MiB chunk in O(1) amortized time, returning its index or `NO_CREATED_LINK`.
    fn advance_created_leaf_cursor(
        created_links: &[CreatedPtLink],
        cursor: &mut usize,
        parent_entry_phys: u64,
        leaf_phys: u64,
    ) -> u32 {
        while *cursor < created_links.len() && !created_links[*cursor].is_leaf {
            *cursor += 1;
        }
        if *cursor < created_links.len()
            && created_links[*cursor].parent_entry_phys == parent_entry_phys
            && created_links[*cursor].child_phys == leaf_phys
        {
            let matched = *cursor as u32;
            *cursor += 1;
            matched
        } else {
            NO_CREATED_LINK
        }
    }

    /// Marks every created link whose child table will hold a non-zero restored PTE
    /// (notably `SPARSE_PTE` when `restore_sparse` is true) as `retain = true` in O(1) per
    /// journaled PTE, and propagates `retain = true` upward via `parent_link_idx` in O(1) per
    /// created link so total rollback marking is `O(pages + links)` while untouched sibling
    /// branches can still be retired cleanly.
    #[inline(never)]
    fn mark_retained_created_links(
        old_ptes: &KernelVec<JournaledPte>,
        created_links: &mut KernelVec<CreatedPtLink>,
        restore_sparse: bool,
    ) {
        if created_links.is_empty() || old_ptes.is_empty() {
            return;
        }
        let links = created_links.as_mut_slice();
        for entry in old_ptes.as_slice() {
            let restore_nonzero = entry.prev != 0 || restore_sparse;
            if !restore_nonzero || entry.created_leaf_idx == NO_CREATED_LINK {
                continue;
            }
            if let Some(link) = links.get_mut(entry.created_leaf_idx as usize) {
                link.retain = true;
            }
        }
        // `created_links` is in ancestor-first creation order (`parent_link_idx < child_idx`):
        // one reverse pass propagates `retain` from any retained child to its newly created
        // parent and transitively up to all higher newly created ancestors in O(links).
        for child_idx in (0..links.len()).rev() {
            if !links[child_idx].retain {
                continue;
            }
            let parent_idx = links[child_idx].parent_link_idx;
            if parent_idx != NO_CREATED_LINK {
                if let Some(ancestor) = links.get_mut(parent_idx as usize) {
                    ancestor.retain = true;
                }
            }
        }
    }

    #[inline(never)]
    fn rollback_map_failure(
        &mut self,
        pde3: u64,
        old_ptes: &mut KernelVec<JournaledPte>,
        created_links: &mut KernelVec<CreatedPtLink>,
        restore_sparse: bool,
    ) {
        Self::mark_retained_created_links(old_ptes, created_links, restore_sparse);
        let restore_failed = self.rollback_old_ptes(pde3, old_ptes, restore_sparse);
        // Keep every branch that rollback populated (e.g. restored `SPARSE_PTE` and its
        // ancestors), and retire only untouched newly created links once rollback invalidation
        // is confirmed. On an unconfirmed rollback, queue the non-retained links and any
        // retained links with failed PTE restores so teardown can verify them before detaching.
        if !self.last_map_unconfirmed {
            self.retire_created_pt_links(pde3, created_links);
        } else {
            while let Some(link) = created_links.pop() {
                if link.retain && !restore_failed {
                    continue;
                }
                self.record_unresolved_pt_detach_with_sparse(
                    pde3,
                    link.pde3_index,
                    link.parent_entry_phys,
                    link.child_phys,
                    link.child_bytes,
                    false,
                    false,
                    false,
                    restore_sparse && link.retain && link.is_leaf,
                    false,
                );
            }
        }
        self.release_empty_pte_restore_capacity();
    }

    fn release_empty_pte_restore_capacity(&mut self) {
        if self.failed_pte_restores.is_empty() {
            self.failed_pte_restores.clear_and_free();
        }
    }

    fn table_has_failed_pte_restore(&self, pdb: u64, child: u64, bytes: u64) -> bool {
        self.failed_pte_restores
            .as_slice()
            .iter()
            .any(|r| r.pdb == pdb && (r.pte_addr == 0 || (child..child + bytes).contains(&r.pte_addr)))
    }

    #[inline(never)]
    fn rollback_old_ptes(
        &mut self,
        pde3: u64,
        old_ptes: &mut KernelVec<JournaledPte>,
        restore_sparse: bool,
    ) -> bool {
        if old_ptes.is_empty() {
            return false;
        }
        self.last_map_touched_ptes = true;
        let mut restore_ok = true;
        let mut last_sparse_leaf = 0u64;
        while let Some(entry) = old_ptes.pop() {
            let restore_val = if restore_sparse && entry.prev == 0 {
                nv_rs_core::mmu::bar2_setup::SPARSE_PTE
            } else {
                entry.prev
            };
            if self.pramin_write64_checked(entry.pte_addr, restore_val).is_err() {
                restore_ok = false;
                let _ = self.failed_pte_restores.push(FailedPteRestore {
                    pdb: pde3,
                    pde0: 0,
                    va: entry.va,
                    pte_addr: entry.pte_addr,
                    state: PteRecoveryState::MapRollback,
                });
            }
            if restore_val == nv_rs_core::mmu::bar2_setup::SPARSE_PTE {
                let leaf_phys = entry.pte_addr & !0xfff;
                if leaf_phys != last_sparse_leaf {
                    self.mark_sparse_adopt_pending_by_leaf(pde3, leaf_phys);
                    last_sparse_leaf = leaf_phys;
                }
            }
        }
        let inv_ok = self.flush_bus_checked().is_ok() && self.flush_tlb_checked(pde3).is_ok();
        if !inv_ok {
            // Keep failed rollback invalidation as persistent teardown debt even when no
            // new intermediate tables were allocated, so `deactivate()` retries it and fails
            // closed if it cannot confirm invalidation.
            self.record_pending_unmap_invalidation(pde3);
        } else {
            // Bus flush + ALL_VA | ALL_PDB TLB invalidation succeeded: clear prior invalidation
            // debt without clearing `last_map_unconfirmed` (a failed PTE restore requires RM to
            // keep its pending backing record and unmap the range separately).
            let _ = self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        }
        if !restore_ok || !inv_ok {
            self.last_map_unconfirmed = true;
        }
        !restore_ok
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in `pde3`
    /// with explicit MMU v2 PTE attributes (`pte_kind`, `read_only`, `volatile`)
    /// and invalidates the MMU TLB. Pre-allocates intermediate tables and journals
    /// prior PTEs before touching any leaf PTE; restores prior PTEs (or `SPARSE_PTE`
    /// when `restore_sparse` is true and the prior entry was 0) on failure, setting
    /// `last_map_touched_ptes` if any PTE may have been stored and `last_map_unconfirmed`
    /// if rollback invalidation cannot be confirmed.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_sysmem_in_pdb_full(
        &mut self,
        pde3: u64,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        if !self.active || self.pci.is_null() || pde3 == 0 {
            return status::INVALID_STATE;
        }
        if page_count == 0 {
            return status::OK;
        }
        if (va_base & 0xfff) != 0 {
            return status::INVALID_ARGUMENT;
        }
        // `va_base` comes from the caller's dmaOffset: refuse a range that wraps or crosses
        // the 49-bit MMU v2 VA limit before any table or PTE is touched.
        // This covers all PDE3 slots. UVM root migration copies only slot 0 (see uvm_set_page_directory).
        let Some(span) = page_count.checked_mul(0x1000) else {
            return status::INVALID_ARGUMENT;
        };
        let Some(va_end) = va_base.checked_add(span) else {
            return status::INVALID_ARGUMENT;
        };
        if va_end > nv_rs_core::mmu::v2_map::VA_LIMIT {
            return status::INVALID_ARGUMENT;
        }
        if start_page.checked_add(page_count).is_none() {
            return status::INVALID_ARGUMENT;
        }
        let Ok(pages_usize) = usize::try_from(page_count) else {
            return status::INVALID_ARGUMENT;
        };
        // Resolve and retain all OS DMA page addresses during preflight so Pass 2 never
        // repeats `nv_rs_rmapi_os_page_dma` after writing a partial PTE prefix.
        let mut dma_addrs = AutoKernelVec::<u64>::new();
        if !dma_addrs.0.reserve_total(pages_usize) {
            return status::NO_MEMORY;
        }
        for k in 0..page_count {
            let mut phys = 0u64;
            if unsafe { nv_rs_rmapi_os_page_dma(self.gpu_id, os_token, start_page + k, &mut phys) }
                != 0
            {
                return status::INVALID_ADDRESS;
            }
            if (phys & 0xfff) != 0 || phys >= nv_rs_core::mmu::v2_map::SYSMEM_PHYS_LIMIT {
                return status::INVALID_ARGUMENT;
            }
            if dma_addrs.0.push(phys).is_none() {
                return status::NO_MEMORY;
            }
        }
        self.map_ptes_in_pdb(pde3, &[(va_base, page_count)], pages_usize, restore_sparse, |_, page| {
            nv_rs_core::mmu::v2_map::encode_v2_pte(
                dma_addrs.0.as_slice()[page as usize],
                nv_rs_core::mmu::v2_map::APERTURE_SYSMEM_COHERENT,
                pte_kind,
                read_only,
                volatile,
            )
        })
    }

    #[inline(never)]
    fn map_ptes_in_pdb(
        &mut self,
        pde3: u64,
        ranges: &[(u64, u64)],
        pages_usize: usize,
        restore_sparse: bool,
        pte: impl Fn(usize, u64) -> u64,
    ) -> NvStatus {
        // Pre-allocate rollback storage for previous PTE values BEFORE modifying the
        // page-table tree so journal OOM never leaves newly published intermediate tables behind.
        let mut old_ptes = AutoKernelVec::<JournaledPte>::new();
        let Some(restore_capacity) = self.failed_pte_restores.len().checked_add(pages_usize) else {
            return status::NO_MEMORY;
        };
        if !old_ptes.0.reserve_total(pages_usize)
            || !self.failed_pte_restores.reserve_total(restore_capacity)
        {
            return status::NO_MEMORY;
        }
        // Pass 1: allocate all intermediate page tables before modifying any leaf PTEs so an
        // allocation failure across a 2 MiB boundary unwinds newly linked tables and preserves
        // existing translations.
        let mut created_links = AutoKernelVec::<CreatedPtLink>::new();
        if let Err(st) =
            self.prepare_v2_tables_tracked(pde3, ranges, &mut created_links.0)
        {
            self.release_empty_pte_restore_capacity();
            return st;
        }
        // Pass 2: write leaf PTEs with checked PRAMIN reads/writes.
        let mut created_leaf_cursor = 0usize;
        for (range, &(va_base, page_count)) in ranges.iter().enumerate() {
            let mut idx = 0u64;
            while idx < page_count {
                let va = va_base + idx * 0x1000;
                let (pde0_slot, pte4k) = match self.walk_v2_pte4k_with_slot_checked(pde3, va) {
                    Ok(Some(pair)) => pair,
                    Ok(None) => {
                        self.rollback_map_failure(
                            pde3,
                            &mut old_ptes.0,
                            &mut created_links.0,
                            restore_sparse,
                        );
                        return status::INVALID_STATE;
                    }
                    Err(st) => {
                        self.rollback_map_failure(
                            pde3,
                            &mut old_ptes.0,
                            &mut created_links.0,
                            restore_sparse,
                        );
                        return st;
                    }
                };
                let created_leaf_idx = Self::advance_created_leaf_cursor(
                    created_links.0.as_slice(),
                    &mut created_leaf_cursor,
                    pde0_slot,
                    pte4k,
                );
                let pte_start = (va >> 12) & 0x1ff;
                let chunk = (512 - pte_start).min(page_count - idx);
                for i in 0..chunk {
                    let pte_addr = pte4k + (pte_start + i) * 8;
                    let prev = match self.pramin_read64_checked(pte_addr) {
                        Ok(v) if !Self::mmu_entry_half_all_ones(v) => v,
                        Ok(_) => {
                            self.rollback_map_failure(
                                pde3,
                                &mut old_ptes.0,
                                &mut created_links.0,
                                restore_sparse,
                            );
                            return status::INVALID_STATE;
                        }
                        Err(st) => {
                            self.rollback_map_failure(
                                pde3,
                                &mut old_ptes.0,
                                &mut created_links.0,
                                restore_sparse,
                            );
                            return st;
                        }
                    };
                    if let Err((st, may_have_stored)) =
                        self.pramin_write64_checked(pte_addr, pte(range, idx + i))
                    {
                        // Only include the current page in rollback if either 32-bit half may have
                        // been stored; a failure before any store preserves an existing exact remap.
                        if may_have_stored {
                            let _ = old_ptes.0.push(JournaledPte {
                                va: va + i * 0x1000,
                                pte_addr,
                                prev,
                                created_leaf_idx,
                            });
                        }
                        self.rollback_map_failure(
                            pde3,
                            &mut old_ptes.0,
                            &mut created_links.0,
                            restore_sparse,
                        );
                        return st;
                    }
                    let _ = old_ptes.0.push(JournaledPte {
                        va: va + i * 0x1000,
                        pte_addr,
                        prev,
                        created_leaf_idx,
                    });
                }
                idx += chunk;
            }
        }
        if let Err(st) = self.flush_bus_checked() {
            self.rollback_map_failure(pde3, &mut old_ptes.0, &mut created_links.0, restore_sparse);
            return st;
        }
        if let Err(st) = self.flush_tlb_checked(pde3) {
            self.rollback_map_failure(pde3, &mut old_ptes.0, &mut created_links.0, restore_sparse);
            return st;
        }
        let _ = self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        self.release_empty_pte_restore_capacity();
        status::OK
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in `pde3`
    /// and invalidates the MMU TLB.
    #[inline(never)]
    pub fn map_sysmem_in_pdb(
        &mut self,
        pde3: u64,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> NvStatus {
        self.map_sysmem_in_pdb_full(
            pde3, va_base, os_token, start_page, page_count, 0, false, true, false,
        )
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in the RM-managed
    /// default VA space with explicit MMU v2 `read_only` and `volatile` PTE attributes and
    /// invalidates the MMU TLB.
    #[inline(never)]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn map_rm_default_sysmem_with_flags(
        &mut self,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> Result<(), NvStatus> {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.uses_mmu_v2() {
            return Err(status::NOT_SUPPORTED);
        }
        if !self.active || self.pci.is_null() {
            return Err(status::INVALID_STATE);
        }
        let pde3 = self.ensure_rm_default_pdb().ok_or(status::NO_MEMORY)?;
        let st = self.map_sysmem_in_pdb_full(
            pde3,
            va_base,
            os_token,
            start_page,
            page_count,
            0,
            read_only,
            volatile,
            restore_sparse,
        );
        if st == status::OK {
            Ok(())
        } else {
            Err(st)
        }
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in the RM-managed
    /// default VA space and invalidates the MMU TLB.
    #[inline(never)]
    pub fn map_rm_default_sysmem(
        &mut self,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        read_only: bool,
    ) -> NvStatus {
        match self.map_rm_default_sysmem_with_flags(
            va_base, os_token, start_page, page_count, read_only, true, false,
        ) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    /// Read-only walk of the 5-level GV100 MMU v2 page table from `pde3` to the 4 KiB PTE table
    /// covering `va`, returning `Ok(None)` only when every traversed entry (including both halves
    /// of the target PDE0 dual entry) is absent (`0`), `Err(status::NOT_SUPPORTED)` when any
    /// non-4K/non-vidmem entry (such as a low-half 2 MiB PTE, 64 KiB PT, or sparse/sysmem entry)
    /// is encountered, and propagating PCI/PRAMIN read errors (`Err(status::INVALID_STATE)` on
    /// all-ones halves).
    #[cfg(test)]
    #[inline(never)]
    fn walk_v2_pte4k_checked(&self, pde3: u64, va: u64) -> Result<Option<u64>, NvStatus> {
        Ok(self
            .walk_v2_pte4k_with_slot_checked(pde3, va)?
            .map(|(_, pte4k)| pte4k))
    }

    #[inline(never)]
    fn walk_v2_pte4k_with_slot_checked(
        &self,
        pde3: u64,
        va: u64,
    ) -> Result<Option<(u64, u64)>, NvStatus> {
        let read_next = |entry_addr: u64| -> Result<Option<u64>, NvStatus> {
            let existing = self.pramin_read64_checked(entry_addr)?;
            if Self::mmu_entry_half_all_ones(existing) {
                return Err(status::INVALID_STATE);
            }
            match existing & 0x7 {
                0x2 => Ok(Some((existing >> 8) << 12)),
                0x0 if existing == 0 => Ok(None),
                _ => Err(status::NOT_SUPPORTED),
            }
        };
        let i3 = (va >> 47) & 0x3;
        let Some(pde2) = read_next(pde3 + i3 * 8)? else {
            return Ok(None);
        };
        let i2 = (va >> 38) & 0x1ff;
        let Some(pde1) = read_next(pde2 + i2 * 8)? else {
            return Ok(None);
        };
        let i1 = (va >> 29) & 0x1ff;
        let Some(pde0) = read_next(pde1 + i1 * 8)? else {
            return Ok(None);
        };
        let i0 = (va >> 21) & 0xff;
        let pde0_lo_slot = pde0 + i0 * 16;
        let pde0_lo = self.pramin_read64_checked(pde0_lo_slot)?;
        if Self::mmu_entry_half_all_ones(pde0_lo) {
            return Err(status::INVALID_STATE);
        }
        let pde0_slot = pde0_lo_slot + 8;
        let pte4k = read_next(pde0_slot)?;
        if pde0_lo != 0 {
            return Err(status::NOT_SUPPORTED);
        }
        let Some(pte4k) = pte4k else {
            return Ok(None);
        };
        Ok(Some((pde0_slot, pte4k)))
    }

    #[inline(never)]
    fn table_all_zero_checked(&self, table_phys: u64, bytes: u64) -> Result<bool, NvStatus> {
        let qwords = bytes / 8;
        for idx in 0..qwords {
            let val = self.pramin_read64_checked(table_phys + idx * 8)?;
            if Self::mmu_entry_half_all_ones(val) {
                return Err(status::INVALID_STATE);
            }
            if val != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[inline(never)]
    fn table_all_zero_or_sparse_checked(
        &self,
        table_phys: u64,
        bytes: u64,
    ) -> Result<bool, NvStatus> {
        let qwords = bytes / 8;
        for idx in 0..qwords {
            let val = self.pramin_read64_checked(table_phys + idx * 8)?;
            if Self::mmu_entry_half_all_ones(val) {
                return Err(status::INVALID_STATE);
            }
            if val != 0 && val != nv_rs_core::mmu::bar2_setup::SPARSE_PTE {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[inline(never)]
    fn pte4k_all_zero_checked(&self, pte4k: u64) -> Result<bool, NvStatus> {
        self.table_all_zero_checked(pte4k, 0x1000)
    }

    /// Records that both a checked bus flush and a checked full (`ALL_VA | ALL_PDB`)
    /// MMU TLB invalidation completed:
    /// 1. Clears any pending unmap invalidation debt.
    /// 2. Promotes quarantined 4 KiB leaves with pending sparse writes to `sparse_adopted`.
    /// 3. Reclaims any remaining `parent_cleared == true` quarantine records (including from
    ///    earlier PDBs whose own invalidate timed out) once no un-cleared child remains under
    ///    that table, keeping records whose parent clear is unconfirmed (`!parent_cleared`) or
    ///    whose free-pool return fails under memory pressure.
    /// Returns the number of quarantined leaves promoted from `sparse_adopt_pending`.
    fn record_pending_unmap_invalidation(&mut self, pde3: u64) {
        self.pending_unmap_invalidation = true;
        self.pending_unmap_invalidation_pdb = pde3;
        if pde3 != 0 && !self.pending_unmap_invalidation_pdbs.as_slice().contains(&pde3) {
            if self.pending_unmap_invalidation_pdbs.push(pde3).is_none() {
                self.pending_unmap_invalidation_overflow = true;
            }
        }
    }

    fn has_pending_unmap_invalidation_for(&self, pde3: u64) -> bool {
        self.pending_unmap_invalidation
            && pde3 != 0
            && (self.pending_unmap_invalidation_overflow
                || self.pending_unmap_invalidation_pdb == pde3
                || self.pending_unmap_invalidation_pdbs.as_slice().contains(&pde3))
    }

    #[inline(never)]
    fn on_full_invalidation_confirmed(&mut self, retirement: PdRetirement) -> usize {
        self.failed_pte_restores
            .retain_unordered(|restore| restore.state != PteRecoveryState::AwaitingInvalidation);
        self.pending_unmap_invalidation = false;
        self.pending_unmap_invalidation_pdb = 0;
        self.pending_unmap_invalidation_pdbs.clear_len();
        self.pending_unmap_invalidation_overflow = false;
        // Any abandoned PD migration already had all its VA-space channels retired; a confirmed
        // checked bus flush + `ALL_VA | ALL_PDB` TLB invalidation retires it cleanly.
        let retire_all_roots = matches!(retirement, PdRetirement::Quiesced { dest_restored: true });
        self.unresolved_pd_migrations
            .retain_unordered(|m| !retire_all_roots && !m.abandoned);
        self.external_pd_roots
            .retain_unordered(|r| !retire_all_roots && !r.abandoned);
        let mut promoted = 0usize;
        for entry in self.unresolved_pt_detaches.as_mut_slice() {
            if entry.sparse_adopt_pending {
                entry.sparse_adopted = true;
                entry.sparse_adopt_pending = false;
                promoted = promoted.saturating_add(1);
            }
        }
        for link in self.prepared_map_links.as_mut_slice() {
            if link.sparse_adopt_pending {
                link.sparse_adopted = true;
                link.sparse_adopt_pending = false;
                promoted = promoted.saturating_add(1);
            }
        }
        let len = self.unresolved_pt_detaches.len();
        let mut reclaimed = 0usize;
        for idx in 0..len {
            let entry = self.unresolved_pt_detaches.as_slice()[idx];
            if !entry.parent_cleared
                || entry.child_bytes == 0
                || self.pdb_has_unresolved_migration(entry.pde3)
            {
                continue;
            }
            if entry.child_generation
                != self.pt_allocation_generation(entry.child_phys, entry.child_bytes)
            {
                self.unresolved_pt_detaches.as_mut_slice()[idx].child_bytes = 0;
                reclaimed += 1;
                continue;
            }
            let entry_end = entry.child_phys.saturating_add(entry.child_bytes);
            let has_uncleared_child =
                self.unresolved_pt_detaches
                    .as_slice()
                    .iter()
                    .any(|other| {
                        !other.parent_cleared
                            && other.child_bytes != 0
                            && other.parent_entry_phys >= entry.child_phys
                            && other.parent_entry_phys < entry_end
                    });
            if !has_uncleared_child
                && self.reclaim_invalidated_pt(
                    entry.parent_entry_phys,
                    entry.child_phys,
                    entry.child_bytes,
                )
            {
                self.unresolved_pt_detaches.as_mut_slice()[idx].child_bytes = 0;
                reclaimed = reclaimed.saturating_add(1);
            }
        }
        if reclaimed > 0 {
            self.unresolved_pt_detaches
                .retain(|entry| entry.child_bytes != 0);
        }
        #[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
        crate::uvm_interface_ffi::notify_backing_retirement();
        promoted
    }

    #[inline(never)]
    fn mark_sparse_adopt_pending(&mut self, pde3: u64, pde0_slot: u64, pte4k: u64) {
        for entry in self.unresolved_pt_detaches.as_mut_slice() {
            if entry.pde3 == pde3
                && entry.parent_entry_phys == pde0_slot
                && entry.child_phys == pte4k
                && entry.child_bytes == 0x1000
                && !entry.parent_cleared
                && !entry.sparse_adopted
            {
                entry.sparse_adopt_pending = true;
            }
        }
        if self.prepared_map_pdb == pde3 {
            for link in self.prepared_map_links.as_mut_slice() {
                if link.is_leaf
                    && link.parent_entry_phys == pde0_slot
                    && link.child_phys == pte4k
                    && link.child_bytes == 0x1000
                    && !link.parent_cleared
                    && !link.sparse_adopted
                {
                    link.sparse_adopt_pending = true;
                }
            }
        }
    }

    #[inline(never)]
    fn mark_sparse_adopt_pending_by_leaf(&mut self, pde3: u64, leaf_phys: u64) {
        for entry in self.unresolved_pt_detaches.as_mut_slice() {
            if entry.pde3 == pde3
                && entry.child_phys == leaf_phys
                && entry.child_bytes == 0x1000
                && !entry.parent_cleared
                && !entry.sparse_adopted
            {
                entry.sparse_adopt_pending = true;
            }
        }
        if self.prepared_map_pdb == pde3 {
            for link in self.prepared_map_links.as_mut_slice() {
                if link.is_leaf
                    && link.child_phys == leaf_phys
                    && link.child_bytes == 0x1000
                    && !link.parent_cleared
                    && !link.sparse_adopted
                {
                    link.sparse_adopt_pending = true;
                }
            }
        }
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + ceil_4k(size))` in `pde3`
    /// (or restores `SPARSE_PTE` when `restore_sparse` is true) and invalidates the MMU TLB,
    /// reclaiming any empty engine-owned 4 KiB leaf page tables when `!restore_sparse`.
    #[inline(never)]
    pub fn unmap_in_pdb_checked(
        &mut self,
        pde3: u64,
        va_base: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        if size == 0 {
            return status::OK;
        }
        if !self.active || self.pci.is_null() || pde3 == 0 {
            return status::INVALID_STATE;
        }
        if (va_base & 0xfff) != 0 {
            return status::INVALID_ARGUMENT;
        }
        let page_count = size.div_ceil(0x1000);
        let Some(span) = page_count.checked_mul(0x1000) else {
            return status::INVALID_ARGUMENT;
        };
        let Some(va_end) = va_base.checked_add(span) else {
            return status::INVALID_ARGUMENT;
        };
        if va_end > nv_rs_core::mmu::v2_map::VA_LIMIT {
            return status::INVALID_ARGUMENT;
        }
        let prior_pte = |r: &FailedPteRestore| {
            r.pdb == pde3 && r.pde0 == 0 && r.state == PteRecoveryState::UnmapClear && (va_base..va_end).contains(&r.va)
        };
        let other_ptes = self.failed_pte_restores.iter().filter(|r| !prior_pte(r)).count();
        let Some(capacity) = other_ptes.checked_add(page_count as usize) else {
            return status::NO_MEMORY;
        };
        if !self.failed_pte_restores.reserve_total(capacity) {
            return status::NO_MEMORY;
        }
        if !restore_sparse {
            self.retry_unresolved_pt_detaches_for_pdb(pde3);
        }
        let fill_pte = if restore_sparse {
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        } else {
            0
        };
        let mut empty_tables = AutoKernelVec::<(u64, u64, u8)>::new();
        let mut mutated_pte = false;
        let mut idx = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            let slot_and_pte4k = match self.walk_v2_pte4k_with_slot_checked(pde3, va) {
                Ok(p) => p,
                Err(st) => {
                    let flush_ok =
                        self.flush_bus_checked().is_ok() && self.flush_tlb_checked(pde3).is_ok();
                    if flush_ok {
                        self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
                    } else if mutated_pte {
                        self.record_pending_unmap_invalidation(pde3);
                    }
                    return st;
                }
            };
            if let Some((pde0_slot, pte4k)) = slot_and_pte4k {
                let mut leaf_touched_sparse = false;
                for i in 0..chunk {
                    match self.pramin_write64_checked(pte4k + (pte_start + i) * 8, fill_pte) {
                        Ok(()) => {
                            mutated_pte = true;
                            if restore_sparse {
                                leaf_touched_sparse = true;
                            }
                        }
                        Err((st, may_have_stored)) => {
                            self.failed_pte_restores.retain_unordered(|r| !prior_pte(r));
                            for j in i..chunk {
                                self.record_failed_unmap_pte(pde3, 0, va + j * 0x1000, pte4k + (pte_start + j) * 8);
                            }
                            for j in idx + chunk..page_count {
                                self.record_failed_unmap_pte(pde3, 0, va_base + j * 0x1000, 0);
                            }
                            if may_have_stored {
                                mutated_pte = true;
                                if restore_sparse {
                                    leaf_touched_sparse = true;
                                }
                            }
                            if leaf_touched_sparse {
                                self.mark_sparse_adopt_pending(pde3, pde0_slot, pte4k);
                            }
                            let flush_ok = self.flush_bus_checked().is_ok()
                                && self.flush_tlb_checked(pde3).is_ok();
                            if flush_ok {
                                self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
                            } else if mutated_pte {
                                self.record_pending_unmap_invalidation(pde3);
                            }
                            return st;
                        }
                    }
                }
                if leaf_touched_sparse {
                    self.mark_sparse_adopt_pending(pde3, pde0_slot, pte4k);
                } else if !restore_sparse
                    && self.pt_4k_allocation(pte4k).is_some()
                    && (chunk == 512 || self.pte4k_all_zero_checked(pte4k).unwrap_or(false))
                    && !empty_tables
                        .0
                        .as_slice()
                        .iter()
                        .any(|&(_, t, _)| t == pte4k)
                {
                    let pde3_index = nv_rs_core::uvm::mmu_v2::va_indices_4k(va).0 as u8;
                    let _ = empty_tables.0.push((pde0_slot, pte4k, pde3_index));
                }
            }
            idx += chunk;
        }
        if let Err(st) = self.flush_bus_checked() {
            if mutated_pte {
                self.record_pending_unmap_invalidation(pde3);
            }
            return st;
        }
        if let Err(st) = self.flush_tlb_checked(pde3) {
            if mutated_pte {
                self.record_pending_unmap_invalidation(pde3);
            }
            return st;
        }
        // Checked bus flush and full ALL_VA | ALL_PDB TLB invalidation both succeeded.
        self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        self.failed_pte_restores
            .retain_unordered(|restore| restore.pdb != pde3 || !(va_base..va_end).contains(&restore.va));
        let mut reclaim_failed = self.pdb_has_unresolved_migration(pde3);
        let empty_count = empty_tables.0.as_slice().len();
        if empty_count > 0 && !reclaim_failed {
            let needed_free = self.free_pt_4k.len().checked_add(empty_count);
            let needed_quarantine = self
                .unresolved_pt_detaches
                .len()
                .checked_add(self.prepared_map_links.len())
                .and_then(|n| n.checked_add(empty_count));
            // Pre-reserve BOTH free-pool capacity and quarantine recovery capacity before
            // detaching any empty leaf table; if either reservation fails, leave the empty
            // table linked so normal unmap still succeeds without risking a lost detach record.
            let can_attempt_reclaim = match (needed_free, needed_quarantine) {
                (Some(nf), Some(nq)) => {
                    self.free_pt_4k.reserve_total(nf)
                        && self.unresolved_pt_detaches.reserve_total(nq)
                }
                _ => false,
            };
            if can_attempt_reclaim {
                let mut detached = 0usize;
                let mut detach_ok = true;
                for &(pde0_slot, _, _) in empty_tables.0.as_slice() {
                    match self.pramin_write64_checked(pde0_slot, 0) {
                        Ok(()) => detached += 1,
                        Err((_, may_have_stored)) => {
                            if may_have_stored {
                                detached += 1;
                            }
                            detach_ok = false;
                            break;
                        }
                    }
                }
                if detach_ok
                    && self.flush_bus_checked().is_ok()
                    && self.flush_tlb_checked(pde3).is_ok()
                {
                    for &(pde0_slot, pte4k, pde3_index) in empty_tables.0.as_slice() {
                        // Retire any prior quarantine record for this leaf before making it
                        // available in `free_pt_4k` so a later retry cannot double-pool it.
                        self.retire_unresolved_pt_detach(pde0_slot, pte4k);
                        if !self.reclaim_invalidated_pt(pde0_slot, pte4k, 0x1000) {
                            self.record_unresolved_pt_detach(
                                pde3, pde3_index, pde0_slot, pte4k, 0x1000, true, true, false,
                            );
                        }
                    }
                    self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
                } else {
                    reclaim_failed = true;
                    for &(pde0_slot, pte4k, pde3_index) in &empty_tables.0.as_slice()[..detached] {
                        if self
                            .pramin_write64_checked(pde0_slot, ((pte4k >> 12) << 8) | 2)
                            .is_err()
                        {
                            self.record_unresolved_pt_detach(
                                pde3, pde3_index, pde0_slot, pte4k, 0x1000, false, true, false,
                            );
                        }
                    }
                    if self.flush_bus_checked().is_err() {
                        for &(pde0_slot, pte4k, pde3_index) in
                            &empty_tables.0.as_slice()[..detached]
                        {
                            self.record_unresolved_pt_detach(
                                pde3, pde3_index, pde0_slot, pte4k, 0x1000, false, true, false,
                            );
                        }
                    }
                }
            } else {
                reclaim_failed = true;
            }
        }
        if !reclaim_failed {
            self.retry_unresolved_pt_detaches_for_pdb(pde3);
        }
        self.release_empty_pte_restore_capacity();
        status::OK
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + ceil_4k(size))` in `pde3`
    /// and invalidates the MMU TLB, reclaiming any empty engine-owned 4 KiB leaf page tables.
    #[inline(never)]
    pub fn unmap_in_pdb(&mut self, pde3: u64, va_base: u64, size: u64) -> NvStatus {
        self.unmap_in_pdb_checked(pde3, va_base, size, false)
    }

    /// Aborts any in-flight scatter-map preparation transaction, detaching and reclaiming
    /// (or quarantining) only newly prepared intermediate tables that remain all-zero and
    /// have no quarantined child records, while leaving pre-existing tables and populated/sparse
    /// branches intact. Links whose parent slot cannot be read or whose child table cannot be
    /// scanned — and ancestors retained ONLY because a child was quarantined (not because of
    /// genuine populated/sparse content) — are recorded as unresolved retry entries
    /// (`detach_started = false`, `owns_child_alloc = false`) into pre-reserved quarantine
    /// capacity so retry re-verifies emptiness before detaching.
    #[inline(never)]
    fn abort_prepared_map_links(&mut self) {
        let pde3 = self.prepared_map_pdb;
        let mut links = AutoKernelVec(core::mem::replace(
            &mut self.prepared_map_links,
            KernelVec::new(),
        ));
        self.prepared_map_pdb = 0;
        if pde3 == 0 || links.0.is_empty() || !self.active || self.pci.is_null() {
            return;
        }
        // Defensively ensure quarantine capacity covers all links in this journal
        // (already pre-reserved before each link was published).
        let _ = self
            .unresolved_pt_detaches
            .reserve_total(self.unresolved_pt_detaches.len().saturating_add(links.0.len()));
        let mut any_detach = false;
        let mut all_cleared = true;
        let link_count = links.0.len();
        for idx in (0..link_count).rev() {
            let link = links.0.as_slice()[idx];
            let retain_with_parent = |slice: &mut [CreatedPtLink]| {
                slice[idx].retain = true;
                if link.parent_link_idx != NO_CREATED_LINK {
                    if let Some(parent) = slice.get_mut(link.parent_link_idx as usize) {
                        parent.retain = true;
                    }
                }
            };
            let defer_parent = |slice: &mut [CreatedPtLink]| {
                if link.parent_link_idx != NO_CREATED_LINK {
                    if let Some(parent) = slice.get_mut(link.parent_link_idx as usize) {
                        parent.deferred_by_child = true;
                    }
                }
            };
            if link.retain {
                retain_with_parent(links.0.as_mut_slice());
                continue;
            }
            if link.deferred_by_child
                || (link.is_leaf
                    && self.table_has_failed_pte_restore(pde3, link.child_phys, link.child_bytes))
                || self.table_has_quarantined_child(link.child_phys, link.child_bytes)
            {
                // Queue failed restores and their ancestors for a fresh teardown scan.
                self.record_unresolved_pt_detach_with_sparse(
                    pde3,
                    link.pde3_index,
                    link.parent_entry_phys,
                    link.child_phys,
                    link.child_bytes,
                    false,
                    false,
                    false,
                    link.sparse_adopted,
                    link.sparse_adopt_pending,
                );
                let slice = links.0.as_mut_slice();
                slice[idx].deferred_by_child = true;
                defer_parent(slice);
                continue;
            }
            let expected = ((link.child_phys >> 12) << 8) | 2;
            let existing = match self.pramin_read64_checked(link.parent_entry_phys) {
                Ok(v) if !Self::mmu_entry_half_all_ones(v) => v,
                _ => {
                    // Parent slot unreadable or has an all-ones half: record an unresolved retry
                    // entry (`detach_started = false`, `owns_child_alloc = false`), preserving any
                    // sparse confirmation carried by the preparation journal, and defer ancestors
                    // until retry confirms whether the child is still linked and empty/sparse.
                    self.record_unresolved_pt_detach_with_sparse(
                        pde3,
                        link.pde3_index,
                        link.parent_entry_phys,
                        link.child_phys,
                        link.child_bytes,
                        false,
                        false,
                        false,
                        link.sparse_adopted,
                        link.sparse_adopt_pending,
                    );
                    let slice = links.0.as_mut_slice();
                    slice[idx].deferred_by_child = true;
                    defer_parent(slice);
                    continue;
                }
            };
            if existing != expected {
                // Already detached/reclaimed by prefix rollback or replaced: do not double-free,
                // and do not force ancestors to stay retained if they are now empty.
                links.0.as_mut_slice()[idx].retain = true;
                continue;
            }
            match self.table_all_zero_checked(link.child_phys, link.child_bytes) {
                Ok(true) => {
                    any_detach = true;
                    match self.pramin_write64_checked(link.parent_entry_phys, 0) {
                        Ok(()) => {
                            let slot = &mut links.0.as_mut_slice()[idx];
                            slot.parent_cleared = true;
                            slot.detach_started = true;
                        }
                        Err((_, may_have_stored)) => {
                            self.record_unresolved_pt_detach_with_sparse(
                                pde3,
                                link.pde3_index,
                                link.parent_entry_phys,
                                link.child_phys,
                                link.child_bytes,
                                false,
                                may_have_stored,
                                false,
                                link.sparse_adopted,
                                link.sparse_adopt_pending,
                            );
                            let slice = links.0.as_mut_slice();
                            slice[idx].detach_started = may_have_stored;
                            slice[idx].deferred_by_child = true;
                            defer_parent(slice);
                            all_cleared = false;
                        }
                    }
                }
                Ok(false) => {
                    // Populated with live PTEs, `SPARSE_PTE`, or a retained child table.
                    retain_with_parent(links.0.as_mut_slice());
                }
                Err(_) => {
                    // Child-table scan failed or read an all-ones half: record an unresolved retry
                    // entry (`detach_started = false`, `owns_child_alloc = false`), preserving any
                    // sparse confirmation carried by the preparation journal, and defer ancestors
                    // so retry re-verifies emptiness/sparse-only state before detaching.
                    self.record_unresolved_pt_detach_with_sparse(
                        pde3,
                        link.pde3_index,
                        link.parent_entry_phys,
                        link.child_phys,
                        link.child_bytes,
                        false,
                        false,
                        false,
                        link.sparse_adopted,
                        link.sparse_adopt_pending,
                    );
                    let slice = links.0.as_mut_slice();
                    slice[idx].deferred_by_child = true;
                    defer_parent(slice);
                }
            }
        }
        if !any_detach {
            return;
        }
        let retired =
            all_cleared && self.flush_bus_checked().is_ok() && self.flush_tlb_checked(pde3).is_ok();
        if retired {
            let mut need_4k = 0usize;
            let mut need_8k = 0usize;
            for link in links.0.as_slice() {
                if link.retain || link.deferred_by_child {
                    continue;
                }
                match link.child_bytes {
                    0x1000 => need_4k = need_4k.saturating_add(1),
                    0x2000 => need_8k = need_8k.saturating_add(1),
                    _ => {}
                }
            }
            let cap_4k = self
                .free_pt_4k
                .reserve_total(self.free_pt_4k.len().saturating_add(need_4k));
            let cap_8k = self
                .free_pt_8k
                .reserve_total(self.free_pt_8k.len().saturating_add(need_8k));
            if cap_4k && cap_8k {
                while let Some(link) = links.0.pop() {
                    if link.retain || link.deferred_by_child {
                        continue;
                    }
                    self.retire_unresolved_pt_detach(link.parent_entry_phys, link.child_phys);
                    if !self.reclaim_invalidated_pt(
                        link.parent_entry_phys,
                        link.child_phys,
                        link.child_bytes,
                    ) {
                        self.record_unresolved_pt_detach_with_sparse(
                            pde3,
                            link.pde3_index,
                            link.parent_entry_phys,
                            link.child_phys,
                            link.child_bytes,
                            link.parent_cleared,
                            link.detach_started,
                            false,
                            link.sparse_adopted,
                            link.sparse_adopt_pending,
                        );
                    }
                }
                let _ = self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
                return;
            }
        }
        // Quarantine in child-most-first order into pre-reserved `unresolved_pt_detaches`.
        while let Some(link) = links.0.pop() {
            if link.retain || link.deferred_by_child {
                continue;
            }
            self.record_unresolved_pt_detach_with_sparse(
                pde3,
                link.pde3_index,
                link.parent_entry_phys,
                link.child_phys,
                link.child_bytes,
                link.parent_cleared,
                link.detach_started,
                false,
                link.sparse_adopted,
                link.sparse_adopt_pending,
            );
        }
        if retired {
            let _ = self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        }
    }

    /// Starts a transactional scatter-map preparation for `[va_base, va_base + ceil_4k(size))`
    /// in `pde3`, retaining the created-link journal until [`Self::finish_prepared_v2_tables`]
    /// commits or aborts the scatter map.
    #[inline(never)]
    pub fn begin_prepared_v2_tables(&mut self, pde3: u64, va_base: u64, size: u64) -> NvStatus {
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        if !self.active || self.pci.is_null() || pde3 == 0 {
            return status::INVALID_STATE;
        }
        let page_count = size.div_ceil(0x1000);
        if page_count != 0 {
            let Some(va_end) = page_count
                .checked_mul(0x1000)
                .and_then(|span| va_base.checked_add(span))
            else {
                return status::INVALID_ARGUMENT;
            };
            if (va_base & 0xfff) != 0 || va_end > nv_rs_core::mmu::v2_map::VA_LIMIT {
                return status::INVALID_ARGUMENT;
            }
        }
        if !self.prepared_map_links.is_empty() {
            self.abort_prepared_map_links();
        }
        if page_count == 0 {
            return status::OK;
        }
        let mut created_links = AutoKernelVec::<CreatedPtLink>::new();
        match self.prepare_v2_tables_tracked(pde3, &[(va_base, page_count)], &mut created_links.0) {
            Ok(()) => {
                if !created_links.0.is_empty() {
                    self.prepared_map_pdb = pde3;
                    self.prepared_map_links =
                        core::mem::replace(&mut created_links.0, KernelVec::new());
                }
                status::OK
            }
            Err(st) => st,
        }
    }

    /// Commits or aborts the active scatter-map preparation transaction for `pde3`.
    #[inline(never)]
    pub fn finish_prepared_v2_tables(&mut self, pde3: u64, commit: bool) {
        if self.prepared_map_links.is_empty() {
            return;
        }
        if self.prepared_map_pdb != pde3 {
            debug_assert_eq!(
                self.prepared_map_pdb, pde3,
                "finish_prepared_v2_tables called with mismatched PDB"
            );
            return;
        }
        if commit {
            self.prepared_map_links.clear_and_free();
            self.prepared_map_pdb = 0;
        } else {
            self.abort_prepared_map_links();
        }
    }

    /// Pre-allocates intermediate MMU v2 page tables for `[va_base, va_base + ceil_4k(size))`
    /// without modifying any leaf PTEs. On failure, unwinds only newly created links and reclaims
    /// (or quarantines) their pages while preserving pre-existing links.
    #[inline(never)]
    #[allow(dead_code)]
    pub fn prepare_v2_tables(&mut self, pde3: u64, va_base: u64, size: u64) -> NvStatus {
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        if !self.active || self.pci.is_null() || pde3 == 0 {
            return status::INVALID_STATE;
        }
        let page_count = size.div_ceil(0x1000);
        if page_count == 0 {
            return status::OK;
        }
        if (va_base & 0xfff) != 0 {
            return status::INVALID_ARGUMENT;
        }
        let Some(span) = page_count.checked_mul(0x1000) else {
            return status::INVALID_ARGUMENT;
        };
        let Some(va_end) = va_base.checked_add(span) else {
            return status::INVALID_ARGUMENT;
        };
        if va_end > nv_rs_core::mmu::v2_map::VA_LIMIT {
            return status::INVALID_ARGUMENT;
        }
        let mut created_links = AutoKernelVec::<CreatedPtLink>::new();
        match self.prepare_v2_tables_tracked(pde3, &[(va_base, page_count)], &mut created_links.0) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + size)` in the RM-managed default VA space
    /// (or restores `SPARSE_PTE` when `restore_sparse` is true) and invalidates the MMU TLB,
    /// returning `status::OK` only when every page-table walk/write, bus flush, and TLB
    /// invalidation completes without error.
    #[inline(never)]
    pub fn unmap_rm_default_vram_checked(
        &mut self,
        va_base: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if self.rm_default_pdb == 0 {
            return status::OK;
        }
        self.unmap_in_pdb_checked(self.rm_default_pdb, va_base, size, restore_sparse)
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + size)` in the RM-managed default VA space
    /// and invalidates the MMU TLB (used to roll back partial scatter DMA mappings on error).
    #[inline(never)]
    pub fn unmap_rm_default_vram(&mut self, va_base: u64, size: u64) {
        let _ = self.unmap_rm_default_vram_checked(va_base, size, false);
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in `pde3`
    /// with explicit MMU v2 PTE attributes (`pte_kind`, `read_only`, `volatile`)
    /// and invalidates the MMU TLB. Pre-allocates intermediate page tables before writing
    /// any leaf PTEs and rolls back modified PTEs (restoring `SPARSE_PTE` when `restore_sparse`
    /// is true and the prior entry was 0) on error.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_vram_in_pdb_full(
        &mut self,
        pde3: u64,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        if !self.active || self.pci.is_null() || pde3 == 0 {
            return status::INVALID_STATE;
        }
        let page_count = size.div_ceil(0x1000);
        if page_count == 0 {
            return status::OK;
        }
        if (va_base & 0xfff) != 0 || (vram_phys & 0xfff) != 0 {
            return status::INVALID_ARGUMENT;
        }
        // `va_base` comes from the caller's dmaOffset: refuse a range that wraps or crosses
        // the 49-bit MMU v2 VA limit before any table or PTE is touched.
        let Some(span) = page_count.checked_mul(0x1000) else {
            return status::INVALID_ARGUMENT;
        };
        let Some(va_end) = va_base.checked_add(span) else {
            return status::INVALID_ARGUMENT;
        };
        if va_end > nv_rs_core::mmu::v2_map::VA_LIMIT {
            return status::INVALID_ARGUMENT;
        }
        if vram_phys
            .checked_add(span)
            .is_none_or(|end| end > nv_rs_core::mmu::v2_map::VIDMEM_PHYS_LIMIT)
        {
            return status::INVALID_ARGUMENT;
        }
        let Ok(pages_usize) = usize::try_from(page_count) else {
            return status::INVALID_ARGUMENT;
        };
        self.map_ptes_in_pdb(pde3, &[(va_base, page_count)], pages_usize, restore_sparse, |_, page| {
            default_space_vram_pte(vram_phys + page * 0x1000, pte_kind, read_only, volatile)
        })
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in `pde3`
    /// and invalidates the MMU TLB.
    #[inline(never)]
    pub fn map_vram_in_pdb(
        &mut self,
        pde3: u64,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        self.map_vram_in_pdb_full(
            pde3, va_base, vram_phys, size, pte_kind, false, false, false,
        )
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in the
    /// RM-managed default VA space with explicit MMU v2 `pte_kind`, `read_only`, and `volatile`
    /// attributes and invalidates the MMU TLB.
    #[inline(never)]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn map_rm_default_vram_with_flags(
        &mut self,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> Result<(), NvStatus> {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.uses_mmu_v2() {
            return Err(status::NOT_SUPPORTED);
        }
        if !self.active || self.pci.is_null() {
            return Err(status::INVALID_STATE);
        }
        let pde3 = self.ensure_rm_default_pdb().ok_or(status::NO_MEMORY)?;
        let st = self.map_vram_in_pdb_full(
            pde3,
            va_base,
            vram_phys,
            size,
            pte_kind,
            read_only,
            volatile,
            restore_sparse,
        );
        if st == status::OK {
            Ok(())
        } else {
            Err(st)
        }
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in the
    /// RM-managed default VA space and invalidates the MMU TLB.
    #[inline(never)]
    pub fn map_rm_default_vram(
        &mut self,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let Some(pde3) = self.ensure_rm_default_pdb() else {
            return status::NO_MEMORY;
        };
        self.map_vram_in_pdb(pde3, va_base, vram_phys, size, pte_kind)
    }

    /// Allocates and programs a live GV100 CE GPFIFO channel instance block + CCSR bind/enable.
    #[inline(never)]
    pub fn uvm_bind_ce_channel(
        &mut self,
        hw_chid: u32,
        pde3: u64,
        gpfifo_va: u64,
        gpfifo_entries: u32,
        userd_phys: u64,
    ) -> Result<u64, (NvStatus, Option<u64>)> {
        if !self.active || self.pci.is_null() || pde3 == 0 || !gpfifo_entries.is_power_of_two() {
            return Err((status::INVALID_STATE, None));
        }
        // Allocate or reuse the hidden BAR2 fault method buffer BEFORE saving
        // `self.vram_cursor` so a failure rollback can never rewind the bump
        // allocator past VRAM backing retained in `self.method_bufs`.
        let mb_group = METHOD_BUF_GROUP_UVM_BASE | hw_chid;
        let has_bar2_plan = self.bar2_plan.is_some();
        let pre_mb = if has_bar2_plan {
            self.alloc_gv100_method_buffer_single(mb_group)
                .ok_or((status::NO_MEMORY, None))?
        } else {
            0
        };
        let saved_cursor = self.vram_cursor;
        let (inst, word) = self
            .uvm_prepare_ce_instance(hw_chid, pde3, gpfifo_va, gpfifo_entries, userd_phys, pre_mb)
            .map_err(|status| {
                self.vram_cursor = saved_cursor;
                if has_bar2_plan {
                    self.unmap_bar2_method_buffers(Some(mb_group));
                }
                (status, None)
            })?;
        if !self.tracked_channels.as_slice().contains(&hw_chid)
            && self.tracked_channels.push(hw_chid).is_none()
        {
            self.vram_cursor = saved_cursor;
            if has_bar2_plan {
                self.unmap_bar2_method_buffers(Some(mb_group));
            }
            return Err((status::NO_MEMORY, None));
        }
        let bind = (|| {
            self.pci_write32_checked(CCSR_BASE + 8 * u64::from(hw_chid), word)?;
            let reg = CCSR_BASE + 4 + 8 * u64::from(hw_chid);
            let cur = self.read_uvm_ccsr_status(reg)?;
            if self.arch_mode.is_legacy_8b_runlist() && !self.arch_mode.is_pascal() {
                self.exec_legacy_mmio_checked(legacy_fifo::ccsr_enable_mmio(hw_chid, cur))?;
            } else {
                self.pci_write32_checked(reg, cur | 0x400)?;
            }
            self.read_uvm_ccsr_status(reg)?;
            Ok(())
        })();
        bind.map(|()| inst).map_err(|status| (status, Some(inst)))
    }

    fn read_uvm_ccsr_status(&self, reg: u64) -> Result<u32, NvStatus> {
        let value = self.pci_read32_checked(reg)?;
        if value == u32::MAX || value >> 20 == 0xbad {
            return Err(status::RESOURCE_LOST);
        }
        Ok(value)
    }

    #[inline(never)]
    fn uvm_prepare_ce_instance(
        &mut self,
        hw_chid: u32,
        pde3: u64,
        gpfifo_va: u64,
        gpfifo_entries: u32,
        userd_phys: u64,
        pre_mb: u64,
    ) -> Result<(u64, u32), NvStatus> {
        if !self.active || self.pci.is_null() || pde3 == 0 || !gpfifo_entries.is_power_of_two() {
            return Err(status::INVALID_STATE);
        }
        let inst = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        let mb = if pre_mb != 0 {
            pre_mb
        } else {
            let vram = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
            self.pramin_zero_checked(vram, 0x1000)?;
            vram
        };
        self.pramin_zero_checked(inst, 0x1000)?;

        let pdb_lo = ((pde3 as u32) & !0xfff) | 0xc00;
        let pdb_hi = (pde3 >> 32) as u32;
        self.pramin_write32_checked(inst + 0x200, pdb_lo)?;
        self.pramin_write32_checked(inst + 0x204, pdb_hi)?;
        self.pramin_write32_checked(inst + 0x208, 0xffff_ffff)?;
        self.pramin_write32_checked(inst + 0x20c, 0x0001_ffff)?;

        // Subcontext 0 valid with PDB.
        self.pramin_write32_checked(inst + 0x298, 0x1)?;
        self.pramin_write32_checked(inst + 0x29c, 0x0)?;
        self.pramin_write32_checked(inst + 0x2a0, pdb_lo)?;
        self.pramin_write32_checked(inst + 0x2a4, pdb_hi)?;
        for sc in 1..64u64 {
            let off = 0x2a0 + sc * 16;
            self.pramin_write32_checked(inst + off, 1)?;
            self.pramin_write32_checked(inst + off + 4, 1)?;
        }

        // RAMFC words matching `fifo::initialize_ramfc` + `fifo::userd_words` bit-for-bit.
        let userd_lo = (userd_phys as u32) | 2; // Aperture::SystemCoherent = 2
        let userd_hi = ((userd_phys >> 32) as u32) & 0xff;
        self.pramin_write32_checked(inst + 0x08, userd_lo)?;
        self.pramin_write32_checked(inst + 0x0c, userd_hi)?;
        self.pramin_write32_checked(inst + 0x10, 0xface)?;
        self.pramin_write32_checked(inst + 0x30, 0x7fff_f902)?;
        self.pramin_write32_checked(inst + 0x48, gpfifo_va as u32)?;
        self.pramin_write32_checked(
            inst + 0x4c,
            (((gpfifo_va >> 32) as u32) & 0xff) | (gpfifo_entries.trailing_zeros() << 16),
        )?;
        self.pramin_write32_checked(inst + 0x84, 0x2040_0000)?;
        self.pramin_write32_checked(inst + 0x94, 0x3000_0001)?;
        self.pramin_write32_checked(inst + 0xac, 0x0002_0000)?;
        // UVM channels are privileged (CE physical vidmem writes + MEM_OP TLB invalidates):
        // RAMFC 0xe4 = 0x20 (HCE_CTRL_PRIV) and 0xf4 = 0x1120 (bit 8 = flag_3f9 / PRIV).
        self.pramin_write32_checked(inst + 0xe4, 0x20)?;
        self.pramin_write32_checked(inst + 0xe8, hw_chid)?;
        self.pramin_write32_checked(inst + 0xf4, 0x1120)?;
        self.pramin_write32_checked(inst + 0xf8, 0x1000_3080)?;
        self.pramin_write32_checked(inst + 0xfc, 0)?;
        self.pramin_write32_checked(inst + 0x218, 0)?;
        self.pramin_write32_checked(inst + 0x220, mb as u32)?;
        self.pramin_write32_checked(inst + 0x224, (mb >> 32) as u32)?;
        self.flush_bus_checked()?;

        let bind_word = nv_rs_core::fifo::ccsr_binding(inst, Aperture::Video).map_err(|_| status::INVALID_STATE)?;
        Ok((inst, bind_word))
    }

    /// Update the UVM entries and submit the shared RM/UVM runlist.
    #[inline(never)]
    pub fn uvm_submit_ce_runlist(
        &mut self,
        runlist: u32,
        entries: &[(u16, u16, u64, u64)],
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        let mut next = KernelVec::new();
        for &src in entries.iter() {
            if next.push(src).is_none() {
                next.clear_and_free();
                return status::NO_MEMORY;
            }
        }
        let mut discarded = core::mem::replace(&mut self.uvm_rl_entries[rl], next);
        let gpu_id = self.gpu_id;
        let st = runlists.submit_runlist(self, gpu_id, runlist);
        if st != status::OK {
            core::mem::swap(&mut self.uvm_rl_entries[rl], &mut discarded);
        }
        discarded.clear_and_free();
        st
    }

    /// Phase 1 of `_nv028267rm` UVM CE channel teardown: disable channel, preempt TSG, bus flush.
    #[inline(never)]
    pub fn uvm_disable_preempt_ce_channel(&mut self, hw_tsg_id: u32, hw_chid: u32) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let retire = (|| {
            let reg = CCSR_BASE + 4 + 8 * u64::from(hw_chid);
            let cur = self.read_uvm_ccsr_status(reg)?;
            if self.arch_mode.is_legacy_8b_runlist() {
                self.exec_legacy_mmio_checked(legacy_fifo::ccsr_disable_mmio(hw_chid, cur))?;
            } else {
                self.pci_write32_checked(reg, cur | 0x800)?;
            }
            self.pci_write32_checked(TSG_PREEMPT_REG, 0x0100_0000 | (hw_tsg_id & 0xfff))?;
            let mut drained = false;
            for _ in 0..50_000 {
                let value = self.pci_read32_checked(TSG_PREEMPT_REG)?;
                if value == u32::MAX || (value >> 20) == 0xbad {
                    return Err(status::INVALID_STATE);
                }
                if value & (1 << 20) == 0 {
                    drained = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            self.flush_bus_checked()?;
            Ok(if drained { status::OK } else { status::TIMEOUT })
        })();
        retire.unwrap_or_else(|st| st)
    }

    /// Phase 2 of `_nv028267rm` UVM CE channel teardown (after runlist removal): flush runlist,
    /// snapshot channel status, unbind CCSR, and flush bus.
    #[inline(never)]
    pub fn uvm_finish_unbind_ce_channel(&mut self, hw_chid: u32) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let gpu_id = self.gpu_id;
        self.runlist_flush(gpu_id);
        let unbind = (|| {
            self.read_uvm_ccsr_status(CCSR_BASE + 4 + 8 * u64::from(hw_chid))?;
            if self.arch_mode.is_legacy_8b_runlist() {
                self.exec_legacy_mmio_checked(legacy_fifo::ccsr_unbind_mmio(hw_chid))?;
            } else {
                self.pci_write32_checked(CCSR_BASE + 8 * u64::from(hw_chid), 0)?;
            }
            if self.rd32(0x2100) != 0 {
                self.clear_pfifo_pbdma_intrs();
            }
            self.flush_bus_checked()
        })();
        if unbind.is_ok() {
            self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_UVM_BASE | hw_chid));
        }
        unbind.map_or_else(|st| st, |()| status::OK)
    }

    fn pdb_has_unresolved_migration(&self, pde3: u64) -> bool {
        let root = UvmPageDirectoryRoot { phys: pde3, vidmem: true };
        self.unresolved_pd_migrations.as_slice().iter().any(|m| m.references(root))
    }

    fn record_unresolved_pd_migration(&mut self, migration: UnresolvedPdMigration) {
        if !self.unresolved_pd_migrations.as_slice().contains(&migration) {
            let _ = self.unresolved_pd_migrations.push(migration);
        }
    }

    /// Retires abandoned page directories and migrations after a checked full invalidation.
    #[inline(never)]
    fn retry_abandoned_page_directories(&mut self) -> NvStatus {
        let Some(pdb) = self
            .unresolved_pd_migrations
            .as_slice()
            .iter()
            .find(|m| m.abandoned)
            .map(|m| m.old)
            .or_else(|| self.external_pd_roots.as_slice().iter().find(|r| r.abandoned).map(|r| r.root))
        else {
            return status::OK;
        };
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if let Err(st) = self.flush_bus_checked() {
            return st;
        }
        if let Err(st) = self.flush_tlb_for_root_checked(pdb) {
            return st;
        }
        let _ = self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        status::OK
    }

    #[inline(never)]
    fn invalidate_for_quiesced_teardown(&mut self, pending_pdb: u64) -> bool {
        let previous_stop_unconfirmed = self.pt_quiescence_unconfirmed;
        let root = self
            .unresolved_pd_migrations
            .as_slice()
            .first()
            .map(|m| m.old)
            .or_else(|| self.external_pd_roots.as_slice().first().map(|r| r.root))
            .or_else(|| {
                self.failed_pte_restores
                    .iter()
                    .find(|r| r.state.eligible_for_quiesced_stop(previous_stop_unconfirmed))
                    .map(|r| self.tlb_root(r.pdb))
            })
            .unwrap_or(UvmPageDirectoryRoot { phys: pending_pdb, vidmem: true });
        for index in 0..self.unresolved_pd_migrations.len() {
            let migration = self.unresolved_pd_migrations.as_slice()[index];
            if !migration.abandoned && !(0..3).any(|_| self.restore_migration_destination(migration).is_ok()) {
                return false;
            }
        }
        for index in 0..self.failed_pte_restores.len() {
            let restore = self.failed_pte_restores.as_slice()[index];
            if !restore.state.eligible_for_quiesced_stop(previous_stop_unconfirmed)
                || restore.state == PteRecoveryState::AwaitingInvalidation
            {
                continue;
            }
            let addr = if restore.pte_addr != 0 {
                restore.pte_addr
            } else {
                match self.unmap_leaf_checked(restore.pdb, restore.pde0, restore.va) {
                    Ok((0, _, _)) => 0,
                    Ok((table, first, _)) => table + first * 8,
                    Err(_) => continue,
                }
            };
            if addr == 0 || self.pramin_write64_checked(addr, 0).is_ok() {
                let slot = &mut self.failed_pte_restores.as_mut_slice()[index];
                slot.pte_addr = addr;
                slot.state = PteRecoveryState::AwaitingInvalidation;
            }
        }
        if root.phys != 0 {
            for _ in 0..3 {
                if self.flush_bus_checked().is_ok() && self.flush_tlb_for_root_checked(root).is_ok() {
                    self.on_full_invalidation_confirmed(PdRetirement::Quiesced { dest_restored: true });
                    self.release_empty_pte_restore_capacity();
                    break;
                }
            }
        }
        true
    }

    /// Marks unresolved PD migration records belonging to `va_space` as abandoned (all channels in
    /// `va_space` are already retired) and immediately attempts checked bus + TLB invalidation.
    /// If the flush fails transiently, the `abandoned` records remain tracked so subsequent
    /// confirmed invalidations or `deactivate()` can retry and retire them without relying on the
    /// void UVM destroy caller.
    #[inline(never)]
    pub fn uvm_retire_abandoned_pd_migrations(&mut self, va_space: u64) -> NvStatus {
        if va_space == 0 {
            return status::OK;
        }
        if !self.abandon_uvm_page_directory(va_space) {
            return status::OK;
        }
        self.retry_abandoned_page_directories()
    }

    fn abandon_uvm_page_directory(&mut self, va_space: u64) -> bool {
        let mut matched = false;
        for m in self.unresolved_pd_migrations.iter_mut() {
            if m.va_space == va_space {
                m.abandoned = true;
                matched = true;
            }
        }
        for root in self.external_pd_roots.iter_mut() {
            if root.va_space == va_space {
                root.abandoned = true;
                matched = true;
            }
        }
        matched
    }

    #[inline(never)]
    fn migrate_pde3_recovery(&mut self, old_pde3: u64, new_pde3: u64) {
        for entry in self.unresolved_pt_detaches.iter_mut() {
            if entry.pde3 == old_pde3 && entry.pde3_index == 0 {
                entry.pde3 = new_pde3;
                if entry.parent_entry_phys == old_pde3 {
                    entry.parent_entry_phys = new_pde3;
                    entry.parent_cleared = false;
                }
            }
        }
        for restore in self.failed_pte_restores.iter_mut() {
            if restore.pdb == old_pde3 && nv_rs_core::uvm::mmu_v2::va_indices_4k(restore.va).0 == 0
            {
                restore.pdb = new_pde3;
            }
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    pub fn uvm_set_registered_page_directory(
        &mut self,
        va_space: u64,
        old: UvmPageDirectoryRoot,
        new: UvmPageDirectoryRoot,
        default: UvmPageDirectoryRoot,
        recovery_pde3: u64,
        channel_insts: &[u64],
    ) -> NvStatus {
        let external = new != default;
        let existing = self.external_pd_roots.as_slice().iter().any(|r| r.va_space == va_space);
        if external && !existing && !self.external_pd_roots.reserve_one() {
            return status::NO_MEMORY;
        }
        let copy_pde3_src = (new.vidmem && external && new != old).then_some(default.phys);
        let st = self.uvm_set_page_directory(va_space, old, new, copy_pde3_src, recovery_pde3, channel_insts);
        if st == status::OK {
            self.external_pd_roots.retain_unordered(|r| r.va_space != va_space);
            if external {
                let _ = self.external_pd_roots.push(ExternalPdRoot { va_space, root: new, abandoned: false });
            }
        }
        st
    }

    /// Installs an active UVM root and optionally copies the canonical RM vidmem branch.
    ///
    /// RM's GPFIFO and channel control VAs lie in PDE3 slot 0 (0..128 TiB). On set, the RM
    /// default root supplies that slot only when the new root is vidmem-backed. Slots 1..3
    /// belong to the destination. Unset supplies no copy source because the default
    /// root already owns the RM branch. Slot-0 recovery follows the last vidmem root across
    /// sysmem to the next vidmem root.
    ///
    /// An unconfirmed rollback retains the original destination slot and blocks overlapping
    /// updates until an exact retry or a confirmed rollback during unset.
    #[inline(never)]
    pub fn uvm_set_page_directory(
        &mut self,
        va_space: u64,
        old: UvmPageDirectoryRoot,
        new: UvmPageDirectoryRoot,
        copy_pde3_src: Option<u64>,
        recovery_pde3: u64,
        channel_insts: &[u64],
    ) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if old.phys == 0 || new.phys == 0 {
            return status::INVALID_ARGUMENT;
        }
        let mut migration = UnresolvedPdMigration {
            va_space,
            old,
            new,
            copy_pde3_src,
            recovery_pde3,
            restore_new_pde3: None,
            abandoned: false,
        };
        let mut retry_idx = None;
        for (idx, m) in self.unresolved_pd_migrations.as_slice().iter().enumerate() {
            if m.same_update(&migration) {
                retry_idx = Some(idx);
            } else if m.references(old)
                || m.references(new)
                || copy_pde3_src.is_some_and(|phys| m.references(UvmPageDirectoryRoot { phys, vidmem: true }))
                || (recovery_pde3 != 0
                    && m.references(UvmPageDirectoryRoot { phys: recovery_pde3, vidmem: true }))
                || (va_space != 0 && m.va_space == va_space)
            {
                return status::INVALID_STATE;
            }
        }
        if retry_idx.is_none() && !self.unresolved_pd_migrations.reserve_one() {
            return status::NO_MEMORY;
        }
        let invalidate_new = new.vidmem && old != new;
        let mut rm_pde3_0 = 0u64;
        let mut saved_new_pde3_0 = 0u64;
        if let Some(src) = copy_pde3_src {
            rm_pde3_0 = match self.pramin_read64_checked(src) {
                Ok(v) if !Self::mmu_entry_half_all_ones(v) => v,
                Ok(_) => return status::INVALID_STATE,
                Err(st) => return st,
            };
            saved_new_pde3_0 = match self.pramin_read64_checked(new.phys) {
                Ok(v) if !Self::mmu_entry_half_all_ones(v) => v,
                Ok(_) => return status::INVALID_STATE,
                Err(st) => return st,
            };
        }
        let mut saved_insts = AutoKernelVec::<SavedInstPdb>::new();
        if !saved_insts.0.reserve_total(channel_insts.len()) {
            return status::NO_MEMORY;
        }
        for &inst in channel_insts {
            let Some((addr_200, addr_2a0)) = inst_pdb_addrs(inst) else {
                return status::INVALID_ARGUMENT;
            };
            let old_200 = match self.pramin_read64_checked(addr_200) {
                Ok(v) if !Self::mmu_entry_half_all_ones(v) => v,
                Ok(_) => return status::INVALID_STATE,
                Err(st) => return st,
            };
            let old_2a0 = match self.pramin_read64_checked(addr_2a0) {
                Ok(v) if !Self::mmu_entry_half_all_ones(v) => v,
                Ok(_) => return status::INVALID_STATE,
                Err(st) => return st,
            };
            if saved_insts
                .0
                .push(SavedInstPdb {
                    addr_200,
                    addr_2a0,
                    old_200,
                    old_2a0,
                })
                .is_none()
            {
                return status::NO_MEMORY;
            }
        }

        let mut touched_new_pde3 = false;
        let mut touched_inst_count = 0usize;
        let mut migration_err: Option<NvStatus> = None;
        if copy_pde3_src.is_some() {
            match self.pramin_write64_checked(new.phys, rm_pde3_0) {
                Ok(()) => touched_new_pde3 = true,
                Err((st, may_have_stored)) => {
                    touched_new_pde3 = may_have_stored;
                    migration_err = Some(st);
                }
            }
        }
        let pdb_val = inst_pdb_value(new);
        if migration_err.is_none() {
            for (idx, saved) in saved_insts.0.as_slice().iter().enumerate() {
                match self.pramin_write64_checked(saved.addr_200, pdb_val) {
                    Ok(()) => touched_inst_count = idx + 1,
                    Err((st, may_have_stored)) => {
                        if may_have_stored {
                            touched_inst_count = idx + 1;
                        }
                        migration_err = Some(st);
                        break;
                    }
                }
                if let Err((st, _)) = self.pramin_write64_checked(saved.addr_2a0, pdb_val) {
                    migration_err = Some(st);
                    break;
                }
            }
        }
        if migration_err.is_none() {
            if let Err(st) = self.flush_bus_checked() {
                migration_err = Some(st);
            }
        }
        if migration_err.is_none() {
            if let Err(st) = self.flush_tlb_for_root_checked(old) {
                migration_err = Some(st);
            }
        }
        if migration_err.is_none() && invalidate_new {
            if let Err(st) = self.flush_tlb_for_root_checked(new) {
                migration_err = Some(st);
            }
        }
        if let Some(st) = migration_err {
            if touched_new_pde3 || touched_inst_count > 0 {
                let mut rollback_ok = true;
                for saved in &saved_insts.0.as_slice()[..touched_inst_count] {
                    if self
                        .pramin_write64_checked(saved.addr_200, saved.old_200)
                        .is_err()
                    {
                        rollback_ok = false;
                    }
                    if self
                        .pramin_write64_checked(saved.addr_2a0, saved.old_2a0)
                        .is_err()
                    {
                        rollback_ok = false;
                    }
                }
                if touched_new_pde3
                    && self
                        .pramin_write64_checked(new.phys, saved_new_pde3_0)
                        .is_err()
                {
                    rollback_ok = false;
                }
                if rollback_ok {
                    rollback_ok = self.flush_bus_checked().is_ok()
                        && self.flush_tlb_for_root_checked(old).is_ok()
                        && (!invalidate_new || self.flush_tlb_for_root_checked(new).is_ok());
                }
                if let Some(idx) = retry_idx {
                    if touched_new_pde3 {
                        self.unresolved_pd_migrations.as_mut_slice()[idx]
                            .restore_new_pde3
                            .get_or_insert(saved_new_pde3_0);
                    }
                } else if !rollback_ok {
                    migration.restore_new_pde3 = touched_new_pde3.then_some(saved_new_pde3_0);
                    self.record_unresolved_pd_migration(migration);
                }
            }
            return st;
        }
        if new.vidmem && recovery_pde3 != 0 && recovery_pde3 != new.phys {
            self.migrate_pde3_recovery(recovery_pde3, new.phys);
        }
        self.unresolved_pd_migrations.retain_unordered(|m| !m.same_update(&migration));
        let _ = self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        status::OK
    }

    /// Confirms recovery to the registered root before restoring the RM default root.
    #[inline(never)]
    pub fn uvm_unset_page_directory(
        &mut self,
        va_space: u64,
        old: UvmPageDirectoryRoot,
        default: UvmPageDirectoryRoot,
        recovery_pde3: u64,
        channel_insts: &[u64],
    ) -> NvStatus {
        if let Some(migration) = self.unresolved_pd_migration_for_vas(va_space) {
            if migration.abandoned || migration.old != old {
                return status::INVALID_STATE;
            }
            if let Err(st) = self.restore_uvm_page_directory(migration, channel_insts) {
                return st;
            }
            self.unresolved_pd_migrations.retain_unordered(|m| *m != migration);
            self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        }
        let st = if old == default {
            status::OK
        } else {
            self.uvm_set_page_directory(va_space, old, default, None, recovery_pde3, channel_insts)
        };
        if st == status::OK {
            self.external_pd_roots.retain_unordered(|r| r.va_space != va_space);
        }
        st
    }

    fn unresolved_pd_migration_for_vas(&self, va_space: u64) -> Option<UnresolvedPdMigration> {
        self.unresolved_pd_migrations
            .as_slice()
            .iter()
            .find(|m| m.va_space == va_space)
            .copied()
    }

    #[inline(never)]
    fn restore_uvm_page_directory(
        &mut self,
        migration: UnresolvedPdMigration,
        channel_insts: &[u64],
    ) -> Result<(), NvStatus> {
        if !self.active || self.pci.is_null() {
            return Err(status::INVALID_STATE);
        }
        let pdb = inst_pdb_value(migration.old);
        for &inst in channel_insts {
            let (addr_200, addr_2a0) = inst_pdb_addrs(inst).ok_or(status::INVALID_ARGUMENT)?;
            self.pramin_write64_checked(addr_200, pdb).map_err(|(st, _)| st)?;
            self.pramin_write64_checked(addr_2a0, pdb).map_err(|(st, _)| st)?;
        }
        self.restore_migration_destination(migration)?;
        self.flush_bus_checked()?;
        self.flush_tlb_for_root_checked(migration.old)?;
        if migration.new.vidmem && migration.old != migration.new {
            self.flush_tlb_for_root_checked(migration.new)?;
        }
        Ok(())
    }

    fn restore_migration_destination(&self, migration: UnresolvedPdMigration) -> Result<(), NvStatus> {
        if let Some(entry) = migration.restore_new_pde3 {
            self.pramin_write64_checked(migration.new.phys, entry).map_err(|(st, _)| st)?;
        }
        Ok(())
    }

    /// Maps the 3 global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`)
    /// referenced by the saved golden context image into a stock-UVM-owned VRAM V2 page
    /// directory (`pde3`), walking existing PDEs via PRAMIN without clobbering any
    /// UVM-created entries, then flushes the bus and invalidates the GV100 MMU TLB.
    #[inline(never)]
    pub fn uvm_map_global_ctx_in_pde3(&mut self, pde3: u64) -> Result<(), NvStatus> {
        use nv_rs_core::uvm::mmu_v2;
        use nv_rs_core::uvm::va_space::Protection;

        if !self.active || self.pci.is_null() || pde3 == 0 {
            return Err(status::INVALID_STATE);
        }
        let globals = self.global_ctx_buffers_phys();
        let ranges = globals.map(|(va, phys, size)| (va, if phys == 0 { 0 } else { size / mmu_v2::PAGE_4K }));
        let pages = ranges.iter().map(|&(_, count)| count).sum::<u64>() as usize;
        if pages == 0 {
            return Ok(());
        }
        if !self.uses_mmu_v2() {
            return Err(status::NOT_SUPPORTED);
        }
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        let st = self.map_ptes_in_pdb(pde3, &ranges, pages, false, |range, page| {
            mmu_v2::make_pte_4k(
                globals[range].1 + page * mmu_v2::PAGE_4K,
                true,
                Protection::ReadWriteAtomic,
                true,
            )
        });
        if st != status::OK {
            return Err(st);
        }
        Ok(())
    }

    /// Builds a real 5-level GV100 V2 page directory in VRAM mapping `ctx_vram`
    /// and the global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`),
    /// commits the PDB + subcontext table + `NV_RAMIN_ENGINE_WFI_PTR` (`MODE_VIRTUAL = 4`)
    /// + `RAMFC + 0xac = 0x3_0000` into `scratch_inst`, and invalidates the MMU TLB.
    fn setup_golden_instance_block(
        &mut self,
        scratch_inst: u64,
        ctx_vram: u64,
        ctx_size: u64,
    ) -> Option<nv_rs_core::gpu::gr_golden::GlobalCtxBuffers> {
        let pde3 = self.alloc_vram(0x1000, 0x1000)?;
        let pde2 = self.alloc_vram(0x1000, 0x1000)?;
        let pde1 = self.alloc_vram(0x1000, 0x1000)?;
        let pde0 = self.alloc_vram(0x2000, 0x1000)?;
        self.pramin_zero(pde3, 0x1000);
        self.pramin_zero(pde2, 0x1000);
        self.pramin_zero(pde1, 0x1000);
        self.pramin_zero(pde0, 0x2000);

        let pde3_idx = (GOLDEN_CTX_VA >> 47) & 0x3;
        let pde2_idx = (GOLDEN_CTX_VA >> 38) & 0x1ff;
        let pde1_idx = (GOLDEN_CTX_VA >> 29) & 0x1ff;

        // V2 PDE entry in VID_MEM: ((child_phys >> 12) << 8) | 2 (matches bar1_setup.rs).
        self.pramin_write64(pde3 + pde3_idx * 8, ((pde2 >> 12) << 8) | 2);
        self.pramin_write64(pde2 + pde2_idx * 8, ((pde1 >> 12) << 8) | 2);
        self.pramin_write64(pde1 + pde1_idx * 8, ((pde0 >> 12) << 8) | 2);

        // Allocate VRAM for BUNDLE_CB (12 KiB), PAGEPOOL (128 KiB), ATTRIBUTE_CB (~9.5 MiB).
        let bundle_phys = self.alloc_vram(u64::from(GOLDEN_BUNDLE_CB_SIZE), 0x1000)?;
        self.pramin_zero(bundle_phys, u64::from(GOLDEN_BUNDLE_CB_SIZE));
        let pagepool_phys = self.alloc_vram(GOLDEN_PAGEPOOL_SIZE, 0x1000)?;
        self.pramin_zero(pagepool_phys, GOLDEN_PAGEPOOL_SIZE);
        let attrib_bytes = u64::from(GOLDEN_ATTRIB_CB_SIZE).div_ceil(0x1000) * 0x1000;
        let attrib_phys = self.alloc_vram(attrib_bytes, 0x1000)?;
        self.bundle_cb_phys = bundle_phys;
        self.pagepool_phys = pagepool_phys;
        self.attrib_cb_phys = attrib_phys;

        self.map_v2_range_in_pde0(pde0, GOLDEN_CTX_VA, ctx_vram, ctx_size)?;
        self.map_v2_range_in_pde0(
            pde0,
            GOLDEN_BUNDLE_CB_VA,
            bundle_phys,
            u64::from(GOLDEN_BUNDLE_CB_SIZE),
        )?;
        self.map_v2_range_in_pde0(
            pde0,
            GOLDEN_PAGEPOOL_VA,
            pagepool_phys,
            GOLDEN_PAGEPOOL_SIZE,
        )?;
        self.map_v2_range_in_pde0(pde0, GOLDEN_ATTRIB_CB_VA, attrib_phys, attrib_bytes)?;

        // Instance block (`_nv040832rm` + `_nv019334rm` / `_nv027693rm`).
        let pdb_lo = ((pde3 as u32) & !0xfff) | 0xc00;
        let pdb_hi = (pde3 >> 32) as u32;
        self.pramin_write32(scratch_inst + 0x200, pdb_lo);
        self.pramin_write32(scratch_inst + 0x204, pdb_hi);
        self.pramin_write32(scratch_inst + 0x208, 0xffff_ffff);
        self.pramin_write32(scratch_inst + 0x20c, 0x0001_ffff);

        let wfi_lo = ((GOLDEN_CTX_VA as u32) & !0xfff) | 0x4;
        let wfi_hi = ((GOLDEN_CTX_VA >> 32) as u32) & 0xff;
        self.pramin_write32(scratch_inst + 0x210, wfi_lo);
        self.pramin_write32(scratch_inst + 0x214, wfi_hi);

        self.pramin_write32(scratch_inst + 0x298, 0x3);
        self.pramin_write32(scratch_inst + 0x29c, 0);
        for sc in 0..64u64 {
            let off = 0x2a0 + sc * 16;
            if sc < 2 {
                self.pramin_write32(scratch_inst + off, pdb_lo);
                self.pramin_write32(scratch_inst + off + 4, pdb_hi);
            } else {
                self.pramin_write32(scratch_inst + off, 1);
                self.pramin_write32(scratch_inst + off + 4, 1);
            }
        }
        self.pramin_write32(scratch_inst + 0xac, 0x3_0000);
        self.flush_bus();

        // Invalidate MMU TLB for this PDB (`bar1_setup.rs` INVALIDATE_ENTRIES = 0x8000_00c5).
        self.wr32(MMU_INVALIDATE_PDB_REG, ((pde3 >> 12) as u32) << 4);
        self.wr32(MMU_INVALIDATE_UPPER_REG, 0);
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c5);
        for _ in 0..10_000 {
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
                break;
            }
        }
        self.flush_bus();
        Some(nv_rs_core::gpu::gr_golden::GlobalCtxBuffers {
            bundle_cb_va: GOLDEN_BUNDLE_CB_VA,
            bundle_cb_size: GOLDEN_BUNDLE_CB_SIZE,
            pagepool_va: GOLDEN_PAGEPOOL_VA,
            attrib_cb_va: GOLDEN_ATTRIB_CB_VA,
            attrib_cb_size: GOLDEN_ATTRIB_CB_SIZE,
        })
    }

    fn flush_bus_mask_checked(&self, mask: u32) -> Result<(), NvStatus> {
        self.pci_write32_checked(BUS_FLUSH_REG, 1)?;
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(BUS_FLUSH_REG)?;
            if v == u32::MAX || v >> 20 == 0xbad {
                return Err(status::INVALID_STATE);
            }
            if v & mask == 0 {
                return Ok(());
            }
        }
        Err(status::TIMEOUT)
    }

    fn flush_bus_checked(&self) -> Result<(), NvStatus> {
        self.flush_bus_mask_checked(1)
    }

    /// GV100 BAR1 flush (`0x70000 = 1`, poll `& 3 == 0` to match `bar1_setup.rs` and
    /// `bar2_setup.rs`).
    fn flush_gv100_bar1_bus_checked(&self) -> Result<(), NvStatus> {
        self.flush_bus_mask_checked(3)
    }

    fn flush_bus(&self) {
        let _ = self.flush_bus_checked();
    }

    /// W1C-clears any pending PBDMA (`0x40108`/`0x40148`), PFIFO (`0x2100`), and HUB
    /// MMU fault (`0x100e60`/`0x259c`) interrupt bits so subsequent runlists and unload
    /// see a clean PFIFO state.
    #[inline(never)]
    fn clear_pfifo_pbdma_intrs(&self) {
        if self.pci.is_null() {
            return;
        }
        for p in 0..14u64 {
            let i0 = self.rd32(0x4_0108 + p * 0x2000);
            if i0 == u32::MAX {
                return;
            }
            if i0 != 0 {
                self.wr32(0x4_0108 + p * 0x2000, i0);
            }
            let i1 = self.rd32(0x4_0148 + p * 0x2000);
            if i1 == u32::MAX {
                return;
            }
            if i1 != 0 {
                self.wr32(0x4_0148 + p * 0x2000, i1);
            }
        }
        let intr = self.rd32(0x2100);
        if intr == u32::MAX {
            return;
        }
        if intr != 0 {
            self.wr32(0x2100, intr);
        }
        let fstat = self.rd32(0x10_0e60);
        if fstat != 0 && fstat != u32::MAX {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        let fid = self.rd32(0x259c);
        if fid != 0 && fid != u32::MAX {
            self.wr32(0x259c, fid);
        }
        self.flush_bus();
    }

    /// Activates the live engine for `gpu_id` with a live PCI lease, FECS context sizes,
    /// and netlist golden-context regions. Populates `gr_ctx_vram` with a FECS-saved
    /// golden GR context image before exposing the GPU to userspace.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn activate(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        main_ctx_size: u64,
        bar1_base: u64,
        bar1_bytes: u64,
        use_dynamic_bar1: bool,
        vram_usable: u64,
        golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
        bar2_plan: &nv_rs_core::mmu::bar2_setup::Plan,
        runlists: &dyn RunlistOwner,
    ) -> Result<(), i32> {
        if self.pt_quiescence_unconfirmed {
            self.active = false;
            self.pci = core::ptr::null_mut();
            return Err(-16);
        }
        self.gpu_id = gpu_id;
        self.pci = pci;
        self.ptop_copy = None;
        #[cfg(not(nv_rs_edu_guest))]
        {
            self.pci_generation = crate::gpu_registry::generation_for_pci(pci).unwrap_or(0);
        }
        self.arch_mode = EngineArchMode::VoltaGv100;
        let ce_caps = self.rd32(u64::from(
            nv_rs_core::mmu::placement::COPY_ENGINE_0_CAPABILITIES,
        ));
        let computed_mb = if ce_caps != 0 && ce_caps != u32::MAX {
            nv_rs_core::mmu::placement::ce_fault_method_buffer_bytes(ce_caps)
        } else {
            0
        };
        self.bar2_plan = Some(*bar2_plan);
        self.bar2_hidden_next = bar2_plan.inputs().hidden_base;
        self.method_buf_bytes = if computed_mb >= 0x1000 && (computed_mb & 0xfff) == 0 {
            computed_mb
        } else {
            DEFAULT_GV100_METHOD_BUF_BYTES
        };
        self.method_bufs.clear_and_free();
        self.raw_method_bufs.clear_and_free();
        let mut hw_pce_key = 0u64;
        for i in 0..9u64 {
            hw_pce_key |= u64::from(self.rd32(0x10_4040 + i * 4) & 0xf) << (i * 4);
        }
        self.ce_pce2lce_key = hw_pce_key;
        self.ce_topo_switch_pending = false;
        self.ce_topo_hw_dirty = false;
        self.ce_topo_resubmit_mask = 0;
        self.ce_topo_gr0_sched_restore = None;
        self.ce_topo_async_sched_restore_mask = 0;
        self.ce_topo_unexposed_async_mask = 0;
        self.ce_topo_deferred_resubmit_mask = 0;
        self.ce_topo_restart_scrub = false;
        // VRAM window is reset below; previously allocated scrubber backing and pending
        // scheduling masks belong to the prior activation and must not be reused.
        self.scrub_ce = ScrubCeState::empty();
        self.reset_mig_and_pmu_defaults(false);
        self.bar1_identity_base = bar1_base;
        self.bar1_identity_bytes = bar1_bytes;
        let (vram_cursor, vram_floor, _) = gv100_vram_window(vram_usable);
        self.vram_cursor = vram_cursor;
        self.vram_floor = vram_floor;
        self.free_blocks.clear_and_free();
        self.disarm_pgraph_irq();
        self.runtime_gen = NEXT_RUNTIME_GEN.fetch_add(1, Ordering::Relaxed);
        self.used_runlists = 0;
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.free_pt_4k.clear_and_free();
        self.free_pt_8k.clear_and_free();
        self.owned_pt_4k.clear_and_free();
        self.unresolved_pt_detaches.clear_and_free();
        self.prepared_map_links.clear_and_free();
        self.prepared_map_pdb = 0;
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        self.rm_default_pdb = 0;
        for slot in self.p2p_peers.iter_mut() {
            unsafe { core::ptr::write_volatile(slot, P2pPeerSlot::empty()) };
        }
        let num_ch = self.rd32(0x2008);
        self.num_channels = if num_ch != 0 && num_ch != u32::MAX {
            num_ch
        } else {
            0x1000
        };
        self.active = false;
        self.dummy_page = 0;
        if let Some(dummy) = self.alloc_vram(0x1000, 0x1000) {
            self.pramin_zero(dummy, 0x1000);
            self.dummy_page = dummy;
        }
        let runlist_saved_cursor = self.vram_cursor;
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                self.runlist_bufs[rl][b] = core::hint::black_box(0);
            }
            self.runlist_flip[rl] = 0;
            self.runlist_pending[rl] = [false; 2];
        }
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                let Some(addr) = self.alloc_vram(RUNLIST_BYTES, 0x1000) else {
                    for clear_rl in 0..MAX_RUNLISTS {
                        for clear_b in 0..2 {
                            self.runlist_bufs[clear_rl][clear_b] = core::hint::black_box(0);
                        }
                    }
                    self.vram_cursor = runlist_saved_cursor;
                    self.pci = core::ptr::null_mut();
                    return Err(-12);
                };
                self.runlist_bufs[rl][b] = addr;
            }
        }
        let main_sz = if main_ctx_size != 0 {
            main_ctx_size
        } else {
            0x18_0000
        };
        self.gr_ctx_sizes[0] = ContextBuffer {
            size: main_sz,
            alignment: 0x1000,
        };
        self.gr_ctx_sizes[1] = ContextBuffer {
            size: 0x1000,
            alignment: 0x1000,
        };
        self.gr_ctx_count = 2;
        let mut golden_ok = false;
        if let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) {
            self.pramin_zero(ctx_vram, main_sz);
            // `_nv033210rm`: golden header word at +0x1c = 1 before FECS method 0x09.
            self.pramin_write32(ctx_vram + 0x1c, 1);
            self.gr_ctx_vram = ctx_vram;
            if let Some(scratch_inst) = self.alloc_vram(0x1000, 0x1000) {
                self.pramin_zero(scratch_inst, 0x1000);
                if let Some(global_cbs) =
                    self.setup_golden_instance_block(scratch_inst, ctx_vram, main_sz)
                {
                    GOLDEN_SCRATCH_INST.store(scratch_inst, Ordering::Release);
                    let out = nv_rs_core::gpu::gr_golden::create_golden_diag(
                        self,
                        scratch_inst,
                        golden,
                        &global_cbs,
                    );
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_GOLDEN, out.status.0);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_STEP, out.step);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_MB0, out.fecs_mailbox0);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_STAT, out.gr_status);
                    }
                    golden_ok = out.status == NvStatus::OK;
                }
            }
            self.flush_bus();
        }
        // Fail-closed: only expose live channel scheduling if golden context creation succeeded
        // and, when dynamic BAR1 mode was selected, dynamic BAR1 initialized cleanly.
        if !golden_ok {
            self.active = false;
            return Err(-5);
        }
        if use_dynamic_bar1 {
            let mut aperture = 0u64;
            if self.pci.is_null()
                || unsafe { nv_rs_pci_bar1_bytes(self.pci, &mut aperture) } != 0
                || self.init_dynamic_bar1(aperture).is_err()
            {
                self.active = false;
                return Err(-5);
            }
        }
        self.active = true;
        self.arm_pgraph_irq();
        self.enable_replayable_fault_buffer();
        self.init_scrub_ce(runlists);
        if !use_dynamic_bar1 {
            self.extend_bar1_identity_map(vram_usable);
        }
        Ok(())
    }

    /// Walks the bound GV100 BAR1 instance block (`0x1704`) -> `PDE3` -> `PDE2` -> `PDE1`
    /// in VID_MEM and returns `(pde3, pde1)`.
    #[inline(never)]
    fn read_bar1_root_dirs(&self) -> Option<(u64, u64)> {
        // Read BAR1_BLOCK (0x1704): valid bit 31, Video aperture bits 29:28 == 0, addr >> 12 in 27:0.
        let bar1_blk = self.pci_read32_checked(0x1704).ok()?;
        if (bar1_blk & 0x8000_0000) == 0 || (bar1_blk & 0x3000_0000) != 0 {
            return None;
        }
        let bar1_inst = u64::from(bar1_blk & 0x0fff_ffff) << 12;
        let pdb_q = self.uvm_read_pde_checked(bar1_inst + 0x200).ok()?;
        let pdb_lo = pdb_q as u32;
        let pdb_hi = (pdb_q >> 32) as u32;
        if (pdb_lo & 0x3) != 0 {
            return None;
        }
        let pde3 = u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32);
        if pde3 == 0 {
            return None;
        }
        let pde3_e0 = self.uvm_read_pde_checked(pde3).ok()?;
        if (pde3_e0 & 0x7) != 2 {
            return None;
        }
        let pde2 = ((pde3_e0 >> 8) & 0x0fff_ffff) << 12;
        if pde2 == 0 {
            return None;
        }
        let pde2_e0 = self.uvm_read_pde_checked(pde2).ok()?;
        if (pde2_e0 & 0x7) != 2 {
            return None;
        }
        let pde1 = ((pde2_e0 >> 8) & 0x0fff_ffff) << 12;
        (pde1 != 0).then_some((pde3, pde1))
    }

    /// Initializes dynamic BAR1 VA management on GV100 boards whose PCI BAR1 aperture
    /// is smaller than usable VRAM (e.g. Quadro GV100 256 MiB BAR1 / 32 GiB HBM2).
    #[inline(never)]
    fn init_dynamic_bar1(&mut self, aperture: u64) -> Result<(), i32> {
        self.dyn_bar1.clear_and_free();
        if self.pci.is_null() || !matches!(self.arch_mode, EngineArchMode::VoltaGv100) {
            return Err(-5);
        }
        let Some((pde3, pde1)) = self.read_bar1_root_dirs() else {
            return Err(-5);
        };
        let force_64k = force_64k_for_aperture(aperture);
        if self.dyn_bar1.alloc.init(aperture, force_64k).is_err() {
            return Err(-12);
        }
        self.dyn_bar1.pde3 = pde3;
        self.dyn_bar1.pde1 = pde1;
        unsafe { nv_rs_bringup_note(self.pci, NOTE_BAR1_DYNAMIC, (aperture >> 20) as u32) };
        Ok(())
    }

    #[inline]
    pub fn has_dynamic_bar1(&self) -> bool {
        self.active && self.dyn_bar1.alloc.is_active() && self.dyn_bar1.pde3 != 0
    }

    /// True when this engine owns any live or unretired-quarantined dynamic BAR1 hardware
    /// translation whose VRAM backing must remain pinned against reallocation and scrubbing.
    #[inline]
    pub fn has_bar1_pinned_vram(&self) -> bool {
        self.dyn_bar1.alloc.active_span_count() != 0 || !self.dyn_bar1.pending_unmap_ops.is_empty()
    }

    /// Retries any deferred dynamic BAR1 hardware unmaps so recovered hardware releases both
    /// BAR1 VA ranges and their retained VRAM backing extents.
    #[inline(never)]
    pub fn retry_bar1_pending_unmaps(&mut self) {
        if self.has_dynamic_bar1() && !self.dyn_bar1.pending_unmap_ops.is_empty() {
            self.retry_pending_dyn_bar1_unmaps();
        }
    }

    /// Visits every VRAM physical range `(base, bytes)` currently referenced by a live or
    /// unretired-quarantined dynamic BAR1 hardware translation on this engine.
    pub fn visit_bar1_pinned_vram(&self, mut visit: impl FnMut(u64, u64) -> bool) -> bool {
        if !self.dyn_bar1.alloc.visit_active_vram_ranges(&mut visit) {
            return false;
        }
        for op in self.dyn_bar1.pending_unmap_ops.as_slice() {
            if op.mapped_bytes != 0 && !visit(op.vram_phys_aligned, op.mapped_bytes) {
                return false;
            }
        }
        true
    }

    pub fn bar1_dynamic_stats(&self) -> Option<(u64, u64)> {
        if !self.has_dynamic_bar1() {
            return None;
        }
        Some((
            self.dyn_bar1.alloc.avail_bytes(),
            self.dyn_bar1.alloc.max_contiguous_avail_bytes(),
        ))
    }

    #[inline(never)]
    fn ensure_dyn_bar1_dir(&mut self, dir_idx: u32) -> Result<u64, NvStatus> {
        if dir_idx >= 512 {
            return Err(status::INVALID_ADDRESS);
        }
        let pde1_entry_addr = self.dyn_bar1.pde1 + u64::from(dir_idx) * 8;
        let cached = self
            .dyn_bar1
            .dirs
            .as_slice()
            .iter()
            .enumerate()
            .find(|(_, d)| d.dir_idx == dir_idx)
            .map(|(idx, d)| (idx, d.pde0_phys, d.pde1_linked));
        if let Some((idx, pde0_phys, pde1_linked)) = cached {
            if pde1_linked {
                return Ok(pde0_phys);
            }
            // Previous PDE1 link write failed with `may_have_stored`; establish/repair
            // the PDE1 link via a checked write before allowing leaf PTEs under this PDE0.
            self.pramin_write64_checked(pde1_entry_addr, directory_pointer(pde0_phys))
                .map_err(|(st, _)| st)?;
            self.dyn_bar1.dirs.as_mut_slice()[idx].pde1_linked = true;
            return Ok(pde0_phys);
        }
        let existing = self.uvm_read_pde_checked(pde1_entry_addr)?;
        if (existing & 0x7) == 2 {
            // Reuse `Space::init`'s pre-allocated `PDE0` (256 MiB BAR1 boards).
            let addr = ((existing >> 8) & 0x0fff_ffff) << 12;
            if addr == 0 {
                return Err(status::INVALID_STATE);
            }
            self.dyn_bar1
                .dirs
                .push(DynBar1Dir {
                    dir_idx,
                    pde0_phys: addr,
                    owned_pde0: false,
                    pde1_linked: true,
                })
                .ok_or(status::NO_MEMORY)?;
            return Ok(addr);
        }
        // Only allocate a new `PDE0` when `PDE1[dir_idx]` is empty (`0`) or the exact MMU v2
        // PDE1 sparse encoding (`BAR1_SPARSE_ENTRY == 8`, written by `bar1_setup::Space::init`).
        if existing != 0 && existing != BAR1_SPARSE_ENTRY {
            return Err(status::INVALID_STATE);
        }
        let saved_cursor = self.vram_cursor;
        let pde0 = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        for s in 0..256u64 {
            if let Err((st, _)) = self.pramin_write64_checked(pde0 + s * 16, BAR1_SPARSE_ENTRY) {
                self.vram_cursor = saved_cursor;
                return Err(st);
            }
            if let Err((st, _)) = self.pramin_write64_checked(pde0 + s * 16 + 8, 0) {
                self.vram_cursor = saved_cursor;
                return Err(st);
            }
        }
        // Record `owned_pde0 = true, pde1_linked = false` BEFORE writing `PDE1` so even a
        // torn write (`may_have_stored`) is restored to `SPARSE` by `restore_dynamic_bar1()`.
        let Some(dir_slot) = self.dyn_bar1.dirs.push(DynBar1Dir {
            dir_idx,
            pde0_phys: pde0,
            owned_pde0: true,
            pde1_linked: false,
        }) else {
            self.vram_cursor = saved_cursor;
            return Err(status::NO_MEMORY);
        };
        if let Err((st, may_have_stored)) =
            self.pramin_write64_checked(pde1_entry_addr, directory_pointer(pde0))
        {
            if !may_have_stored {
                let _ = self.dyn_bar1.dirs.pop_owned();
                self.vram_cursor = saved_cursor;
            }
            return Err(st);
        }
        self.dyn_bar1.dirs.as_mut_slice()[dir_slot].pde1_linked = true;
        Ok(pde0)
    }

    fn find_dyn_bar1_dir_pde0(&self, dir_idx: u32) -> Option<u64> {
        for d in self.dyn_bar1.dirs.as_slice() {
            if d.dir_idx == dir_idx {
                return Some(d.pde0_phys);
            }
        }
        None
    }

    fn find_dyn_bar1_slot(&self, slot_key: u32) -> Option<usize> {
        for (i, s) in self.dyn_bar1.slots.as_slice().iter().enumerate() {
            if s.slot_key == slot_key {
                return Some(i);
            }
        }
        None
    }

    #[inline(never)]
    fn ensure_dyn_bar1_slot(&mut self, slot_key: u32) -> Result<usize, NvStatus> {
        if let Some(idx) = self.find_dyn_bar1_slot(slot_key) {
            return Ok(idx);
        }
        self.dyn_bar1
            .slots
            .push(DynBar1Slot {
                slot_key,
                pt64k_phys: 0,
                pt4k_phys: 0,
                big_groups: 0,
                small_groups: 0,
                huge_active: false,
                touched: false,
            })
            .ok_or(status::NO_MEMORY)
    }

    #[inline(never)]
    fn ensure_dyn_bar1_pt64k(&mut self, slot_idx: usize) -> Result<u64, NvStatus> {
        let existing = self.dyn_bar1.slots.as_slice()[slot_idx].pt64k_phys;
        if existing != 0 {
            return Ok(existing);
        }
        let small_groups = self.dyn_bar1.slots.as_slice()[slot_idx].small_groups;
        let saved_cursor = self.vram_cursor;
        let saved_page = self.dyn_bar1.pt64k_slab_page;
        let saved_next = self.dyn_bar1.pt64k_slab_next;
        let allocated_new_page = saved_next >= 16 || saved_page == 0;
        let (slab_page, chunk_idx) = if allocated_new_page {
            let page = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
            (page, 0u8)
        } else {
            (saved_page, saved_next)
        };
        let pt64k = slab_page + u64::from(chunk_idx) * 256;
        // Preserve fall-through (`0`, NOT `SPARSE`) for any 64 KiB group already mapped in `pt4k`.
        for g in 0..32u32 {
            let entry = if (small_groups >> g) & 1 != 0 {
                0
            } else {
                BAR1_SPARSE_ENTRY
            };
            if let Err((st, _)) = self.pramin_write64_checked(pt64k + u64::from(g) * 8, entry) {
                if allocated_new_page {
                    self.vram_cursor = saved_cursor;
                }
                return Err(st);
            }
        }
        self.dyn_bar1.pt64k_slab_page = slab_page;
        self.dyn_bar1.pt64k_slab_next = chunk_idx + 1;
        self.dyn_bar1.slots.as_mut_slice()[slot_idx].pt64k_phys = pt64k;
        Ok(pt64k)
    }

    #[inline(never)]
    fn ensure_dyn_bar1_pt4k(&mut self, slot_idx: usize) -> Result<u64, NvStatus> {
        let existing = self.dyn_bar1.slots.as_slice()[slot_idx].pt4k_phys;
        if existing != 0 {
            return Ok(existing);
        }
        let saved_cursor = self.vram_cursor;
        let pt4k = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        for i in 0..512u64 {
            if let Err((st, _)) = self.pramin_write64_checked(pt4k + i * 8, BAR1_SPARSE_ENTRY) {
                self.vram_cursor = saved_cursor;
                return Err(st);
            }
        }
        self.dyn_bar1.slots.as_mut_slice()[slot_idx].pt4k_phys = pt4k;
        Ok(pt4k)
    }

    #[inline(never)]
    fn write_dyn_bar1_pde0(
        &self,
        pde0_phys: u64,
        slot_in_dir: u64,
        lo: u64,
        hi: u64,
    ) -> Result<(), NvStatus> {
        let addr = pde0_phys + slot_in_dir * 16;
        if lo == BAR1_SPARSE_ENTRY && hi == 0 {
            // Tearing down to SPARSE: write low half (`SPARSE = 8`) BEFORE clearing high half
            // so a `pt4k`-only slot never passes through a transient `(0, 0)` INVALID-PDE window.
            self.pramin_write64_checked(addr, lo)
                .map_err(|(st, _)| st)?;
            self.pramin_write64_checked(addr + 8, hi)
                .map_err(|(st, _)| st)
        } else {
            // Installing/updating: write high half (`pt4k`) before low half (`pt64k` / huge PTE).
            self.pramin_write64_checked(addr + 8, hi)
                .map_err(|(st, _)| st)?;
            self.pramin_write64_checked(addr, lo)
                .map_err(|(st, _)| st)
        }
    }

    #[inline(never)]
    fn install_dyn_bar1_op(&mut self, op: Bar1PteOp) -> Result<(), NvStatus> {
        match op.page_size {
            Bar1PageSize::M2 => {
                let mut va = op.bar1_va;
                let mut phys = op.vram_phys_aligned;
                let end = op.bar1_va.saturating_add(op.mapped_bytes);
                while va < end {
                    let slot_key = (va >> 21) as u32;
                    let dir_idx = slot_key >> 8;
                    let slot_in_dir = u64::from(slot_key & 0xff);
                    let pde0_phys = self.ensure_dyn_bar1_dir(dir_idx)?;
                    let s_idx = self.ensure_dyn_bar1_slot(slot_key)?;
                    let slot = self.dyn_bar1.slots.as_slice()[s_idx];
                    if slot.big_groups != 0 || slot.small_groups != 0 || slot.huge_active {
                        return Err(status::INVALID_STATE);
                    }
                    // Mark `touched` before writing hardware so a torn write is always restored.
                    self.dyn_bar1.slots.as_mut_slice()[s_idx].touched = true;
                    let (lo, hi) = huge_pde_words(phys, op.read_only);
                    self.write_dyn_bar1_pde0(pde0_phys, slot_in_dir, lo, hi)?;
                    self.dyn_bar1.slots.as_mut_slice()[s_idx].huge_active = true;
                    va += BAR1_PAGE_2M;
                    phys += BAR1_PAGE_2M;
                }
            }
            Bar1PageSize::K64 => {
                let mut va = op.bar1_va;
                let mut phys = op.vram_phys_aligned;
                let end = op.bar1_va.saturating_add(op.mapped_bytes);
                while va < end {
                    let slot_key = (va >> 21) as u32;
                    let dir_idx = slot_key >> 8;
                    let slot_in_dir = u64::from(slot_key & 0xff);
                    let grp = ((va >> 16) & 0x1f) as u32;
                    let pde0_phys = self.ensure_dyn_bar1_dir(dir_idx)?;
                    let s_idx = self.ensure_dyn_bar1_slot(slot_key)?;
                    if self.dyn_bar1.slots.as_slice()[s_idx].huge_active {
                        return Err(status::INVALID_STATE);
                    }
                    let pt64k = self.ensure_dyn_bar1_pt64k(s_idx)?;
                    self.pramin_write64_checked(
                        pt64k + u64::from(grp) * 8,
                        leaf_pte(phys, op.read_only),
                    )
                    .map_err(|(st, _)| st)?;
                    let (pt4k_opt, new_big) = {
                        let s = &mut self.dyn_bar1.slots.as_mut_slice()[s_idx];
                        s.big_groups |= 1u32 << grp;
                        s.touched = true;
                        ((s.small_groups != 0).then_some(s.pt4k_phys), s.big_groups)
                    };
                    let (lo, hi) = dual_pde_words((new_big != 0).then_some(pt64k), pt4k_opt);
                    self.write_dyn_bar1_pde0(pde0_phys, slot_in_dir, lo, hi)?;
                    va += BAR1_PAGE_64K;
                    phys += BAR1_PAGE_64K;
                }
            }
            Bar1PageSize::K4 => {
                let pages = op.mapped_bytes.div_ceil(BAR1_PAGE_4K);
                if pages == 0 {
                    return Err(status::INVALID_ARGUMENT);
                }
                let num_groups = op.va_bytes >> 16;
                let mut grp_off = 0u64;
                while grp_off < num_groups {
                    let va = op.bar1_va + (grp_off << 16);
                    let slot_key = (va >> 21) as u32;
                    let dir_idx = slot_key >> 8;
                    let slot_in_dir = u64::from(slot_key & 0xff);
                    let grp = ((va >> 16) & 0x1f) as u32;
                    let pde0_phys = self.ensure_dyn_bar1_dir(dir_idx)?;
                    let s_idx = self.ensure_dyn_bar1_slot(slot_key)?;
                    if self.dyn_bar1.slots.as_slice()[s_idx].huge_active {
                        return Err(status::INVALID_STATE);
                    }
                    let pt4k = self.ensure_dyn_bar1_pt4k(s_idx)?;
                    // Match stock `bar1_setup::Space::map_small` (`bar1_setup.rs:1770-1782`):
                    // entries past the descriptor's last 4 KiB page repeat from its first page
                    // via modulo-page indexing across the 64 KiB group.
                    for p in 0..16u64 {
                        let page = ((grp_off << 4) + p) % pages;
                        let pte =
                            leaf_pte(op.vram_phys_aligned + page * BAR1_PAGE_4K, op.read_only);
                        self.pramin_write64_checked(pt4k + (u64::from(grp) * 16 + p) * 8, pte)
                            .map_err(|(st, _)| st)?;
                    }
                    let (pt64k_phys, pt64k_opt) = {
                        let s = &mut self.dyn_bar1.slots.as_mut_slice()[s_idx];
                        s.small_groups |= 1u32 << grp;
                        s.touched = true;
                        (s.pt64k_phys, (s.big_groups != 0).then_some(s.pt64k_phys))
                    };
                    let (lo, hi) = dual_pde_words(pt64k_opt, Some(pt4k));
                    // Link `pt4k` into `PDE0.hi` BEFORE clearing `pt64k[grp]` to `0` (fall-through).
                    self.write_dyn_bar1_pde0(pde0_phys, slot_in_dir, lo, hi)?;
                    if pt64k_phys != 0 {
                        self.pramin_write64_checked(pt64k_phys + u64::from(grp) * 8, 0)
                            .map_err(|(st, _)| st)?;
                    }
                    grp_off += 1;
                }
            }
        }
        Ok(())
    }

    /// Re-sparsifies hardware PTEs/PDE0 for `op`. Returns `true` ONLY when every PRAMIN
    /// write succeeded; any failed slot stays quarantined (bits retained) so its BAR1 VA
    /// cannot be recycled while live hardware PTEs might still reference old VRAM.
    #[inline(never)]
    fn unmap_dyn_bar1_op(&mut self, op: Bar1PteOp) -> bool {
        let mut all_ok = true;
        match op.page_size {
            Bar1PageSize::M2 => {
                let mut va = op.bar1_va;
                let end = op.bar1_va.saturating_add(op.va_bytes);
                while va < end {
                    let slot_key = (va >> 21) as u32;
                    let dir_idx = slot_key >> 8;
                    let slot_in_dir = u64::from(slot_key & 0xff);
                    if let (Some(pde0_phys), Some(s_idx)) = (
                        self.find_dyn_bar1_dir_pde0(dir_idx),
                        self.find_dyn_bar1_slot(slot_key),
                    ) {
                        let s = self.dyn_bar1.slots.as_slice()[s_idx];
                        if s.big_groups == 0 && s.small_groups == 0 {
                            if self
                                .write_dyn_bar1_pde0(pde0_phys, slot_in_dir, BAR1_SPARSE_ENTRY, 0)
                                .is_ok()
                            {
                                self.dyn_bar1.slots.as_mut_slice()[s_idx].huge_active = false;
                            } else {
                                all_ok = false;
                            }
                        }
                    }
                    va += BAR1_PAGE_2M;
                }
            }
            Bar1PageSize::K64 => {
                let mut va = op.bar1_va;
                let end = op.bar1_va.saturating_add(op.va_bytes);
                while va < end {
                    let slot_key = (va >> 21) as u32;
                    let dir_idx = slot_key >> 8;
                    let slot_in_dir = u64::from(slot_key & 0xff);
                    let grp = ((va >> 16) & 0x1f) as u32;
                    if let Some(s_idx) = self.find_dyn_bar1_slot(slot_key) {
                        let s = self.dyn_bar1.slots.as_slice()[s_idx];
                        if s.huge_active {
                            va += BAR1_PAGE_64K;
                            continue;
                        }
                        let next_big = s.big_groups & !(1u32 << grp);
                        let mut grp_ok = true;
                        if s.pt64k_phys != 0
                            && self
                                .pramin_write64_checked(
                                    s.pt64k_phys + u64::from(grp) * 8,
                                    BAR1_SPARSE_ENTRY,
                                )
                                .is_err()
                        {
                            grp_ok = false;
                        }
                        if let Some(pde0_phys) = self.find_dyn_bar1_dir_pde0(dir_idx) {
                            let (lo, hi) = if next_big == 0 && s.small_groups == 0 {
                                (BAR1_SPARSE_ENTRY, 0)
                            } else {
                                dual_pde_words(
                                    (next_big != 0).then_some(s.pt64k_phys),
                                    (s.small_groups != 0).then_some(s.pt4k_phys),
                                )
                            };
                            if self.write_dyn_bar1_pde0(pde0_phys, slot_in_dir, lo, hi).is_err() {
                                grp_ok = false;
                            }
                        }
                        if grp_ok {
                            self.dyn_bar1.slots.as_mut_slice()[s_idx].big_groups = next_big;
                        } else {
                            all_ok = false;
                        }
                    }
                    va += BAR1_PAGE_64K;
                }
            }
            Bar1PageSize::K4 => {
                let mut va = op.bar1_va;
                let end = op.bar1_va.saturating_add(op.va_bytes);
                while va < end {
                    let slot_key = (va >> 21) as u32;
                    let dir_idx = slot_key >> 8;
                    let slot_in_dir = u64::from(slot_key & 0xff);
                    let grp = ((va >> 16) & 0x1f) as u32;
                    if let Some(s_idx) = self.find_dyn_bar1_slot(slot_key) {
                        let s = self.dyn_bar1.slots.as_slice()[s_idx];
                        if s.huge_active {
                            va += BAR1_PAGE_64K;
                            continue;
                        }
                        let next_small = s.small_groups & !(1u32 << grp);
                        let mut grp_ok = true;
                        if s.pt4k_phys != 0 {
                            for p in 0..16u64 {
                                if self
                                    .pramin_write64_checked(
                                        s.pt4k_phys + (u64::from(grp) * 16 + p) * 8,
                                        BAR1_SPARSE_ENTRY,
                                    )
                                    .is_err()
                                {
                                    grp_ok = false;
                                }
                            }
                        }
                        if s.pt64k_phys != 0
                            && self
                                .pramin_write64_checked(
                                    s.pt64k_phys + u64::from(grp) * 8,
                                    BAR1_SPARSE_ENTRY,
                                )
                                .is_err()
                        {
                            grp_ok = false;
                        }
                        if let Some(pde0_phys) = self.find_dyn_bar1_dir_pde0(dir_idx) {
                            let (lo, hi) = if s.big_groups == 0 && next_small == 0 {
                                (BAR1_SPARSE_ENTRY, 0)
                            } else {
                                dual_pde_words(
                                    (s.big_groups != 0).then_some(s.pt64k_phys),
                                    (next_small != 0).then_some(s.pt4k_phys),
                                )
                            };
                            if self.write_dyn_bar1_pde0(pde0_phys, slot_in_dir, lo, hi).is_err() {
                                grp_ok = false;
                            }
                        }
                        if grp_ok {
                            self.dyn_bar1.slots.as_mut_slice()[s_idx].small_groups = next_small;
                        } else {
                            all_ok = false;
                        }
                    }
                    va += BAR1_PAGE_64K;
                }
            }
        }
        all_ok
    }

    #[inline(never)]
    fn retry_pending_dyn_bar1_unmaps(&mut self) {
        let pending_count = self.dyn_bar1.pending_unmap_ops.len();
        if pending_count == 0 {
            return;
        }
        let mut all_hw_ok = true;
        for i in 0..pending_count {
            let op = self.dyn_bar1.pending_unmap_ops.as_slice()[i];
            if !self.unmap_dyn_bar1_op(op) {
                all_hw_ok = false;
            }
        }
        if all_hw_ok && self.invalidate_gv100_bar1(self.dyn_bar1.pde3).is_ok() {
            let hw = &mut self.dyn_bar1;
            hw.alloc.finish_unmap_va(hw.pending_unmap_ops.as_slice());
            hw.pending_unmap_ops.clear();
        }
    }

    #[inline(never)]
    fn quarantine_scratch_unmap(&mut self) {
        let hw = &mut self.dyn_bar1;
        for &op in hw.scratch_unmap.as_slice() {
            let _ = hw.pending_unmap_ops.push(op);
        }
    }

    #[inline(never)]
    fn rollback_dyn_bar1_va(&mut self, cookie: u64, out_extents: &mut KernelVec<Extent>) {
        // Allocation-free rollback for reservations that have not touched hardware PTEs.
        self.dyn_bar1.alloc.rollback_uninstalled(cookie);
        out_extents.clear();
    }

    #[inline(never)]
    fn rollback_dyn_bar1_hw(
        &mut self,
        cookie: u64,
        undo_count: usize,
        out_extents: &mut KernelVec<Extent>,
    ) {
        let mut all_hw_ok = true;
        for j in 0..undo_count {
            let undo = self.dyn_bar1.scratch_ops.as_slice()[j];
            if !self.unmap_dyn_bar1_op(undo) {
                all_hw_ok = false;
            }
        }
        let inv_ok = self.invalidate_gv100_bar1(self.dyn_bar1.pde3).is_ok();
        {
            let hw = &mut self.dyn_bar1;
            let _ = hw.alloc.begin_unmap(cookie, &mut hw.scratch_unmap);
        }
        if all_hw_ok && inv_ok {
            let hw = &mut self.dyn_bar1;
            hw.alloc.finish_unmap_va(hw.scratch_unmap.as_slice());
        } else {
            self.quarantine_scratch_unmap();
        }
        out_extents.clear();
    }

    /// Maps one or more contiguous VRAM `(phys, len)` extents into the GPU's dynamic BAR1 VA
    /// space, writing the resulting BAR1 aperture `Extent` chunks to `out_extents` and returning
    /// the immutable `bar1_cookie`.
    #[inline(never)]
    pub fn bar1_map_dynamic(
        &mut self,
        extents: &[(u64, u64)],
        read_only: bool,
        allow_discontig: bool,
        out_extents: &mut KernelVec<Extent>,
    ) -> Result<u64, NvStatus> {
        out_extents.clear();
        if !self.has_dynamic_bar1() {
            return Err(status::NOT_SUPPORTED);
        }
        self.retry_pending_dyn_bar1_unmaps();
        let cookie = {
            let hw = &mut self.dyn_bar1;
            hw.alloc.reserve(
                extents,
                read_only,
                allow_discontig,
                &mut hw.scratch_chunks,
                &mut hw.scratch_ops,
            )?
        };
        let chunk_count = self.dyn_bar1.scratch_chunks.len();
        let quarantine_need = self
            .dyn_bar1
            .pending_unmap_ops
            .len()
            .saturating_add(self.dyn_bar1.alloc.active_span_count());
        // Pre-reserve unmap scratch and quarantine capacity upfront so hardware rollback or
        // later unmap quarantine can never OOM.
        if !self.dyn_bar1.scratch_unmap.reserve_total(chunk_count)
            || !self.dyn_bar1.pending_unmap_ops.reserve_total(quarantine_need)
        {
            self.rollback_dyn_bar1_va(cookie, out_extents);
            return Err(status::NO_MEMORY);
        }
        for i in 0..chunk_count {
            let c = self.dyn_bar1.scratch_chunks.as_slice()[i];
            let Some(last) = c.bar1_offset.checked_add(c.length.saturating_sub(1)) else {
                self.rollback_dyn_bar1_va(cookie, out_extents);
                return Err(status::INVALID_ADDRESS);
            };
            if out_extents
                .push(Extent {
                    base: c.bar1_offset,
                    last,
                })
                .is_none()
            {
                self.rollback_dyn_bar1_va(cookie, out_extents);
                return Err(status::NO_MEMORY);
            }
        }
        let op_count = self.dyn_bar1.scratch_ops.len();
        if op_count != 0 {
            for i in 0..op_count {
                let op = self.dyn_bar1.scratch_ops.as_slice()[i];
                if let Err(err) = self.install_dyn_bar1_op(op) {
                    self.rollback_dyn_bar1_hw(cookie, i + 1, out_extents);
                    return Err(err);
                }
            }
            if let Err(err) = self.invalidate_gv100_bar1(self.dyn_bar1.pde3) {
                self.rollback_dyn_bar1_hw(cookie, op_count, out_extents);
                return Err(err);
            }
        }
        Ok(cookie)
    }

    /// Unmaps `cookie` from dynamic BAR1: decrements refcounts, re-sparsifies any spans whose
    /// refcount reached zero, flushes + invalidates BAR1 TLBs, and returns VA ranges only after
    /// both hardware re-sparsification and TLB invalidation succeed. Any failed unmap/invalidation
    /// — or an unmap arriving while the engine is parked in retained recovery without a PCI lease
    /// — is retained in `pending_unmap_ops` and retried once hardware is accessible again.
    #[inline(never)]
    pub fn bar1_unmap_dynamic(&mut self, cookie: u64) {
        if !self.dyn_bar1.alloc.is_active() || self.dyn_bar1.pde3 == 0 || cookie == 0 {
            return;
        }
        let hw_live = self.active && !self.pci.is_null();
        if hw_live {
            self.retry_pending_dyn_bar1_unmaps();
        }
        let found = {
            let hw = &mut self.dyn_bar1;
            matches!(hw.alloc.begin_unmap(cookie, &mut hw.scratch_unmap), Ok(true))
        };
        if !found {
            return;
        }
        let unmap_count = self.dyn_bar1.scratch_unmap.len();
        if unmap_count == 0 {
            return;
        }
        if !hw_live {
            self.quarantine_scratch_unmap();
            return;
        }
        let mut all_hw_ok = true;
        for i in 0..unmap_count {
            let op = self.dyn_bar1.scratch_unmap.as_slice()[i];
            if !self.unmap_dyn_bar1_op(op) {
                all_hw_ok = false;
            }
        }
        if all_hw_ok && self.invalidate_gv100_bar1(self.dyn_bar1.pde3).is_ok() {
            let hw = &mut self.dyn_bar1;
            hw.alloc.finish_unmap_va(hw.scratch_unmap.as_slice());
        } else {
            self.quarantine_scratch_unmap();
        }
    }

    /// Restores every `PDE0` slot / `PDE1` entry touched by dynamic BAR1 back to `SPARSE (8)`
    /// before `bar1_bringup` tears down `bar1_setup::Space`.
    ///
    /// Refuses to release dynamic BAR1 spans/pending ops or report clean teardown while any
    /// caller (e.g. an NVKMS entry) still holds a live cookie or any quarantined unmap has not
    /// yet been re-sparsified and TLB-invalidated in hardware.
    #[inline(never)]
    fn restore_dynamic_bar1(&mut self) -> Result<(), NvStatus> {
        if self.active
            && !self.pci.is_null()
            && self.dyn_bar1.pde3 != 0
            && !self.dyn_bar1.pending_unmap_ops.is_empty()
        {
            self.retry_pending_dyn_bar1_unmaps();
        }
        if self.dyn_bar1.alloc.active_span_count() != 0 {
            return Err(status::IN_USE);
        }
        if !self.dyn_bar1.pending_unmap_ops.is_empty() {
            return Err(status::INVALID_STATE);
        }
        let pde3 = self.dyn_bar1.pde3;
        let pde1 = self.dyn_bar1.pde1;
        let mut any = false;
        let mut first_err: Option<NvStatus> = None;
        if pde3 != 0 && pde1 != 0 {
            if self.pci.is_null() {
                return Err(status::INVALID_STATE);
            }
            let slot_count = self.dyn_bar1.slots.len();
            for i in 0..slot_count {
                let s = self.dyn_bar1.slots.as_slice()[i];
                if !s.touched {
                    continue;
                }
                let dir_idx = s.slot_key >> 8;
                let slot_in_dir = u64::from(s.slot_key & 0xff);
                for d in self.dyn_bar1.dirs.as_slice() {
                    if d.dir_idx == dir_idx && !d.owned_pde0 {
                        if let Err(err) = self.write_dyn_bar1_pde0(
                            d.pde0_phys,
                            slot_in_dir,
                            BAR1_SPARSE_ENTRY,
                            0,
                        ) {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                        any = true;
                        break;
                    }
                }
            }
            let dir_count = self.dyn_bar1.dirs.len();
            for i in 0..dir_count {
                let d = self.dyn_bar1.dirs.as_slice()[i];
                if d.owned_pde0 {
                    if let Err((err, _)) = self.pramin_write64_checked(
                        pde1 + u64::from(d.dir_idx) * 8,
                        BAR1_SPARSE_ENTRY,
                    ) {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                    any = true;
                }
            }
            if any {
                if let Err(err) = self.invalidate_gv100_bar1(pde3) {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        self.dyn_bar1.clear_and_free();
        Ok(())
    }

    /// Extends GV100 BAR1's 1:1 2 MiB huge-page identity map beyond `bar1_bringup`'s initial
    /// `0..2 GiB - 2 MiB` window (`dir_idx 0..=3`) to cover all usable user VRAM (`video_last + 1`),
    /// clamped to the PCI BAR1 aperture (`bar1_aperture - bar1_identity_base`).
    ///
    /// Without this, any `NV01_MEMORY_LOCAL_USER` (`0x40`) CPU BAR1 mapping — notably a second
    /// process's channel `USERD` allocated above 2 GiB VRAM after a large model is resident —
    /// lands on `SPARSE` PDE1 entries (`dir_idx >= 4`), silently dropping `GP_PUT` writes!
    #[inline(never)]
    fn extend_bar1_identity_map(&mut self, vram_usable: u64) {
        self.bar1_ext_pdb = 0;
        self.bar1_ext_pde1 = 0;
        self.bar1_ext_dir_end = 0;
        self.bar1_ext_bytes = 0;
        if !self.active
            || self.pci.is_null()
            || !matches!(self.arch_mode, EngineArchMode::VoltaGv100)
            || self.bar1_identity_base == 0
        {
            return;
        }
        let mut aperture = 0u64;
        if unsafe { nv_rs_pci_bar1_bytes(self.pci, &mut aperture) } != 0 || aperture <= 0x8000_0000
        {
            return;
        }
        let Some((pde3, pde1)) = self.read_bar1_root_dirs() else {
            return;
        };

        let (_, _, video_last) = gv100_vram_window(vram_usable);
        let max_phys = aperture.saturating_sub(self.bar1_identity_base) & !0x1f_ffff;
        let target_phys = video_last
            .saturating_add(1)
            .div_ceil(0x20_0000)
            .saturating_mul(0x20_0000)
            .min(max_phys);
        let start_va: u64 = 0x8000_0000; // dir_idx 4 (first 512 MiB PDE0 past bar1_bringup's 0..2 GiB)
        if target_phys + self.bar1_identity_base <= start_va {
            return;
        }
        let end_va = target_phys + self.bar1_identity_base;
        let mut max_dir = 4u32;
        let mut dir_va = start_va;
        let mut write_failed = false;
        while dir_va < end_va {
            let dir_idx = (dir_va >> 29) as u32;
            if dir_idx >= 512 {
                break;
            }
            let Some(pde0) = self.alloc_vram(0x1000, 0x1000) else {
                break;
            };
            if self.pramin_zero_checked(pde0, 0x1000).is_err() {
                write_failed = true;
                break;
            }
            for slot in 0..256u64 {
                let va = dir_va + (slot << 21);
                if va >= end_va {
                    break;
                }
                let phys = va - self.bar1_identity_base;
                // 2 MiB huge-page PTE in PDE0 dual entry (low 8B = PTE, high 8B = 0):
                // VALID=1 | VID_MEM(0) | VOL=0 | RO=0 | ATOMIC_DISABLE=0 | KIND=0.
                let pte_lo = ((phys >> 12) << 8) | 0x01;
                if self.pramin_write64_checked(pde0 + slot * 16, pte_lo).is_err() {
                    write_failed = true;
                    break;
                }
            }
            if write_failed {
                break;
            }
            let pde1_val = ((pde0 >> 12) << 8) | 0x02; // bar2_setup::directory_pointer(pde0)
            match self.pramin_write64_checked(pde1 + u64::from(dir_idx) * 8, pde1_val) {
                Ok(()) => {
                    max_dir = dir_idx + 1;
                }
                Err((_, may_have_stored)) => {
                    if may_have_stored {
                        max_dir = dir_idx + 1;
                    }
                    write_failed = true;
                    break;
                }
            }
            dir_va += 1u64 << 29;
        }
        self.bar1_ext_pdb = pde3;
        self.bar1_ext_pde1 = pde1;
        self.bar1_ext_dir_end = max_dir;
        if self.invalidate_gv100_bar1(pde3).is_err() || write_failed {
            return;
        }
        // Publish extended BAR1 extent only after invalidation completes so peer P2P
        // never observes an uninvalidated translation.
        self.bar1_ext_bytes = if max_dir > 4 {
            (u64::from(max_dir) << 29).min(end_va) - self.bar1_identity_base
        } else {
            0
        };
        let mapped_mib = ((u64::from(max_dir) << 29).min(end_va) - self.bar1_identity_base) >> 20;
        unsafe { nv_rs_bringup_note(self.pci, NOTE_BAR1_EXTEND, mapped_mib as u32) };
    }

    fn wait_gv100_mmu(&self, mask: u32) -> Result<(), NvStatus> {
        for _ in 0..10_000 {
            let state = self.pci_read32_checked(0x10_0c80)?;
            if state == u32::MAX || state >> 20 == 0xbad {
                return Err(status::INVALID_STATE);
            }
            if state & mask != 0 {
                return Ok(());
            }
        }
        Err(status::TIMEOUT)
    }

    /// Flushes FB writes, invalidates GV100 BAR1 HUB TLBs for VID_MEM `pdb`
    /// (`0x100cb8`/`0x100cec`/`0x100cbc = 0x8000_00c5`), and issues the stock double
    /// `NV_PBUS_FB_FLUSH` (GV100 HSHUB bug 1975028).
    #[inline(never)]
    fn invalidate_gv100_bar1(&self, pdb: u64) -> Result<(), NvStatus> {
        if self.pci.is_null() || pdb == 0 {
            return Err(status::INVALID_STATE);
        }
        self.flush_gv100_bar1_bus_checked()?;
        self.wait_gv100_mmu(0x00ff_0000)?;
        self.pci_write32_checked(MMU_INVALIDATE_PDB_REG, ((pdb >> 12) as u32) << 4)?;
        self.pci_write32_checked(MMU_INVALIDATE_UPPER_REG, ((pdb >> 40) & 0xf_ffff) as u32)?;
        self.pci_write32_checked(MMU_INVALIDATE_REG, 0x8000_00c5)?;
        self.wait_gv100_mmu(0x8000)?;
        self.flush_gv100_bar1_bus_checked()?;
        self.flush_gv100_bar1_bus_checked()
    }

    #[inline(never)]
    fn restore_bar1_extended_pde1(&mut self) -> Result<(), NvStatus> {
        if self.bar1_ext_dir_end > 4 {
            for dir_idx in 4..self.bar1_ext_dir_end {
                let slot = self.bar1_ext_pde1 + u64::from(dir_idx) * 8;
                self.pramin_write64_checked(slot, nv_rs_core::mmu::bar2_setup::SPARSE_PTE)
                    .map_err(|(st, _)| st)?;
            }
            self.invalidate_gv100_bar1(self.bar1_ext_pdb)?;
        }
        self.bar1_ext_pdb = 0;
        self.bar1_ext_pde1 = 0;
        self.bar1_ext_dir_end = 0;
        self.bar1_ext_bytes = 0;
        Ok(())
    }

    /// Initializes the internal GV100 Copy Engine (`0xC3B5`) channel on CE3 (`SCRUB_RUNLIST = 7`,
    /// reserved top TSG/ChID `0xffe`) with VRAM-resident instance block, page tables, GPFIFO,
    /// pushbuffer, USERD, and completion semaphore. Fail-closed if self-test semaphore times out.
    #[inline(never)]
    fn init_scrub_ce(&mut self, runlists: &dyn RunlistOwner) {
        if self.scrub_ce.retire_pending {
            return;
        }
        self.scrub_ce.active = false;
        self.scrub_ce.gp_put = 0;
        self.scrub_ce.seq = 0;
        if !self.active
            || self.pci.is_null()
            || !matches!(self.arch_mode, EngineArchMode::VoltaGv100)
        {
            return;
        }
        // Reuse previously allocated scrubber backing across topology-switch restarts so
        // repeated failed restarts never consume additional VRAM arena space; on initial
        // allocation, allocate the BAR2 method buffer before saving `vram_cursor` so any
        // rollback never rewinds past backing retained in `self.method_bufs`.
        let reused_backing = self.scrub_ce.inst_vram != 0
            && self.scrub_ce.userd_vram != 0
            && self.scrub_ce.gpfifo_vram != 0
            && self.scrub_ce.mb_vram != 0
            && self.scrub_ce.pde3 != 0
            && self.scrub_ce.pde0 != 0;
        let mb_va = if reused_backing {
            self.scrub_ce.mb_vram
        } else {
            let Some(va) = self.alloc_gv100_method_buffer_single(METHOD_BUF_GROUP_INTERNAL) else {
                self.scrub_ce.init_retry_pending = true;
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 5) };
                return;
            };
            va
        };
        let saved_cursor = self.vram_cursor;
        let (pde3, pde0, ring_vram, userd_vram, inst_vram) = if reused_backing {
            (
                self.scrub_ce.pde3,
                self.scrub_ce.pde0,
                self.scrub_ce.gpfifo_vram,
                self.scrub_ce.userd_vram,
                self.scrub_ce.inst_vram,
            )
        } else {
            let Some((pde3, pde0)) = self.uvm_create_vas() else {
                self.vram_cursor = saved_cursor;
                self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_INTERNAL));
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 1) };
                return;
            };
            // 3 contiguous 4 KiB pages in VRAM: GPFIFO (0x0000), pushbuffer (0x1000), semaphore (0x2000).
            let Some(ring_vram) = self.alloc_vram(0x3000, 0x1000) else {
                self.vram_cursor = saved_cursor;
                self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_INTERNAL));
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 2) };
                return;
            };
            let Some(userd_vram) = self.alloc_vram(0x1000, 0x1000) else {
                self.vram_cursor = saved_cursor;
                self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_INTERNAL));
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 3) };
                return;
            };
            let Some(inst_vram) = self.alloc_vram(0x1000, 0x1000) else {
                self.vram_cursor = saved_cursor;
                self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_INTERNAL));
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 4) };
                return;
            };
            (pde3, pde0, ring_vram, userd_vram, inst_vram)
        };
        self.pramin_zero(ring_vram, 0x3000);
        self.pramin_zero(userd_vram, 0x1000);
        self.pramin_zero(inst_vram, 0x1000);

        if self
            .map_v2_range_in_pde0(pde0, SCRUB_GPFIFO_VA, ring_vram, 0x3000)
            .is_none()
        {
            if !reused_backing {
                self.vram_cursor = saved_cursor;
                self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_INTERNAL));
            }
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 6) };
            return;
        }

        // Program GV100 privileged CE instance block (matching `uvm_bind_ce_channel`,
        // with `Aperture::Video` (0) for USERD and VRAM PDB).
        let pdb_lo = ((pde3 as u32) & !0xfff) | 0xc00;
        let pdb_hi = (pde3 >> 32) as u32;
        self.pramin_write32(inst_vram + 0x200, pdb_lo);
        self.pramin_write32(inst_vram + 0x204, pdb_hi);
        self.pramin_write32(inst_vram + 0x208, 0xffff_ffff);
        self.pramin_write32(inst_vram + 0x20c, 0x0001_ffff);
        self.pramin_write32(inst_vram + 0x298, 0x1);
        self.pramin_write32(inst_vram + 0x29c, 0x0);
        self.pramin_write32(inst_vram + 0x2a0, pdb_lo);
        self.pramin_write32(inst_vram + 0x2a4, pdb_hi);
        for sc in 1..64u64 {
            let off = 0x2a0 + sc * 16;
            self.pramin_write32(inst_vram + off, 1);
            self.pramin_write32(inst_vram + off + 4, 1);
        }
        let userd_lo = userd_vram as u32; // Aperture::Video = 0
        let userd_hi = ((userd_vram >> 32) as u32) & 0xff;
        self.pramin_write32(inst_vram + 0x08, userd_lo);
        self.pramin_write32(inst_vram + 0x0c, userd_hi);
        self.pramin_write32(inst_vram + 0x10, 0xface);
        self.pramin_write32(inst_vram + 0x30, 0x7fff_f902);
        self.pramin_write32(inst_vram + 0x48, SCRUB_GPFIFO_VA as u32);
        self.pramin_write32(
            inst_vram + 0x4c,
            (((SCRUB_GPFIFO_VA >> 32) as u32) & 0xff)
                | (SCRUB_GPFIFO_ENTRIES.trailing_zeros() << 16),
        );
        self.pramin_write32(inst_vram + 0x84, 0x2040_0000);
        self.pramin_write32(inst_vram + 0x94, 0x3000_0001);
        self.pramin_write32(inst_vram + 0xac, 0x0002_0000);
        // Privileged CE channel: HCE_CTRL_PRIV (0xe4 = 0x20) + PRIV bit 8 (0xf4 = 0x1120).
        self.pramin_write32(inst_vram + 0xe4, 0x20);
        self.pramin_write32(inst_vram + 0xe8, u32::from(SCRUB_CHID));
        self.pramin_write32(inst_vram + 0xf4, 0x1120);
        self.pramin_write32(inst_vram + 0xf8, 0x1000_3080);
        self.pramin_write32(inst_vram + 0xfc, 0);
        self.pramin_write32(inst_vram + 0x218, 0);
        self.pramin_write32(inst_vram + 0x220, mb_va as u32);
        self.pramin_write32(inst_vram + 0x224, (mb_va >> 32) as u32);
        self.flush_bus();
        if !self.flush_tlb(pde3) {
            if !reused_backing {
                self.vram_cursor = saved_cursor;
                self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_INTERNAL));
            }
            self.scrub_ce.init_retry_pending = true;
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 8) };
            return;
        }

        let Ok(bind_word) = nv_rs_core::fifo::ccsr_binding(inst_vram, Aperture::Video) else {
            if !reused_backing {
                self.vram_cursor = saved_cursor;
                self.unmap_bar2_method_buffers(Some(METHOD_BUF_GROUP_INTERNAL));
            }
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 7) };
            return;
        };
        let gpu_id = self.gpu_id;
        let _ = self.bind(gpu_id, u32::from(SCRUB_CHID), bind_word);
        let _ = self.enable(gpu_id, u32::from(SCRUB_CHID));

        self.scrub_ce.pde3 = pde3;
        self.scrub_ce.pde0 = pde0;
        self.scrub_ce.inst_vram = inst_vram;
        self.scrub_ce.userd_vram = userd_vram;
        self.scrub_ce.gpfifo_vram = ring_vram;
        self.scrub_ce.pb_vram = ring_vram + 0x1000;
        self.scrub_ce.sem_vram = ring_vram + 0x2000;
        self.scrub_ce.mb_vram = mb_va;
        self.scrub_ce.gp_put = 0;
        self.scrub_ce.seq = 0;
        self.scrub_ce.active = true;
        self.scrub_ce.retire_pending = false;

        if runlists.submit_runlist(self, gpu_id, SCRUB_RUNLIST) != status::OK {
            if self.stop_scrub_ce(runlists) {
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 8) };
            }
            return;
        }

        // Self-test: push SET_OBJECT(0xC3B5) + 1-word semaphore release (seq=1).
        let seq = 1u32;
        let dwords = unsafe {
            let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
            nv_rs_core::gpu::gv100_ce_scrub::encode_init_push(SCRUB_SEM_VA, seq, scratch)
        };
        match dwords {
            Some(n) if n > 0 => match self.scrub_ce_submit(n, seq, 100_000, runlists) {
                ScrubCeOutcome::Done => {
                    self.scrub_ce.seq = seq;
                    self.scrub_ce.init_retry_pending = false;
                    unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0) };
                }
                ScrubCeOutcome::Unavailable => {
                    self.scrub_ce.active = false;
                    self.scrub_ce.retire_pending = false;
                }
                ScrubCeOutcome::RetirePending { .. } => {
                    // Keep `retire_pending` set so the retained backing is not reused while
                    // hardware may still reference the scrubber channel.
                    self.scrub_ce.active = false;
                }
            },
            _ => {
                let retired = self.stop_scrub_ce(runlists);
                self.scrub_ce.active = false;
                if retired {
                    self.scrub_ce.retire_pending = false;
                }
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 9) };
            }
        }
    }

    /// Reads GV100 PTIMER (`TIMER_HI_REG`/`TIMER_LO_REG`) as a monotonic 64-bit nanosecond clock.
    fn read_ptimer_ns(&self) -> u64 {
        for _ in 0..8 {
            let hi1 = self.rd32(TIMER_HI_REG);
            let lo = self.rd32(TIMER_LO_REG);
            let hi2 = self.rd32(TIMER_HI_REG);
            if hi1 == hi2 {
                return (u64::from(hi1) << 32) | u64::from(lo);
            }
        }
        (u64::from(self.rd32(TIMER_HI_REG)) << 32) | u64::from(self.rd32(TIMER_LO_REG))
    }

    /// Shared `ScrubCeHw` adapter over `LiveEngine` (with optional `RunlistOwner` for
    /// full `stop_scrub_ce_with_rc` teardown; `None` for fault/CE reset-only recovery).
    fn scrub_ce_io<'a>(
        &'a mut self,
        runlists: Option<&'a dyn RunlistOwner>,
    ) -> LiveScrubCeIo<'a> {
        LiveScrubCeIo {
            engine: self,
            runlists,
        }
    }

    /// Stops, preempts, removes from runlist, and unbinds the internal CE scrubber channel
    /// (`_nv028267rm` sequence) so no in-flight memset can complete late after a failure/timeout.
    /// On `TSG_PREEMPT` (`0x2634` bit 20), `NV_PFIFO_ENG_RUNLIST(7)` bit 20, or CCSR busy
    /// timeout, runs bounded GV100 CE/PFIFO/MMU RC recovery (`#1069`, `#994`) so a dead/faulting
    /// client cannot permanently wedge `scrub_ce.retire_pending` and fail every subsequent
    /// `NV01_MEMORY_LOCAL_USER` (`0x40`) allocation with `NV_ERR_TIMEOUT` (`0x65`).
    #[inline(never)]
    fn stop_scrub_ce(&mut self, runlists: &dyn RunlistOwner) -> bool {
        self.scrub_ce.active = false;
        self.scrub_ce.retire_pending = true;
        let pci = self.pci;
        let pmc_mask = if self.ce_topo_hw_dirty {
            // Never release a CE from reset while CE topology holds reset for an unconfirmed map.
            0
        } else {
            nv_rs_core::gpu::nvlink_gv100::gv100_ce_pmc_enable_bit_for_runlist(SCRUB_RUNLIST)
        };
        let outcome = {
            let mut adapter = self.scrub_ce_io(Some(runlists));
            nv_rs_core::gpu::gv100_ce_scrub::stop_scrub_ce_with_rc(
                &mut adapter,
                SCRUB_RUNLIST,
                pmc_mask,
                50_000,
            )
        };
        if outcome.retired {
            if outcome.rc_recovered {
                unsafe {
                    nv_rs_bringup_note(
                        pci,
                        NOTE_SCRUB_CE,
                        nv_rs_core::gpu::gv100_ce_scrub::NOTE_RC_RECOVERED,
                    );
                }
            }
            self.scrub_ce.retire_pending = false;
            true
        } else {
            unsafe { nv_rs_bringup_note(pci, NOTE_SCRUB_CE, outcome.fail_code) };
            false
        }
    }

    /// Bounded single-runlist engine/PFIFO/MMU RC recovery when `preempt_group` times out during
    /// channel teardown (`#1069`, `#994`), resetting only the LCE owned by `runlist` (never
    /// unrelated copy engines) and returning `true` only when hardware confirms preempt/runlist clear.
    /// On shared GR0 (`runlist == 0`), a full runtime GR reset is requested only when
    /// `allow_shared_gr_reset` is `true` (no other bound/on-runlist group is admitted on GR0),
    /// preventing uncoordinated resets from displacing other graphics groups.
    #[inline(never)]
    fn rc_recover_preempt_timeout_local(
        &mut self,
        runlist: u32,
        allow_shared_gr_reset: bool,
    ) -> bool {
        if self.pci.is_null() || self.arch_mode != EngineArchMode::VoltaGv100 {
            return false;
        }
        let pmc_mask = if self.ce_topo_hw_dirty {
            // Never release a CE from reset while CE topology holds reset for an unconfirmed map.
            0
        } else {
            nv_rs_core::gpu::nvlink_gv100::gv100_ce_pmc_enable_bit_for_runlist(runlist)
        };
        let cleared = {
            let mut io = self.scrub_ce_io(None);
            nv_rs_core::gpu::gv100_ce_scrub::reset_ce_and_clear_faults(
                &mut io, runlist, pmc_mask, 50_000,
            )
        };
        if runlist == 0
            && allow_shared_gr_reset
            && (!cleared
                || self.rd32(0x40_0700) != 0
                || (self.rd32(0x40_9b00) & 0x8000_0000) != 0
                || (self.rd32(TSG_PREEMPT_REG) & (1 << 20)) != 0)
        {
            if unsafe { nv_rs_runtime_request_gr_reset(self.pci) } != 0 {
                // Do not treat a failed or unacknowledged runtime GR reset as completed recovery.
                return false;
            }
            let cur_ctx = self.rd32(0x40_9b00);
            if cur_ctx != u32::MAX {
                self.wr32(0x40_9b00, cur_ctx & 0x7fff_ffff);
            }
            let pgraph_cleared = self.rc_clear_pgraph_exceptions();
            self.clear_pfifo_pbdma_intrs();
            let bus_ok = self.flush_bus_checked().is_ok();
            let preempt = self.rd32(TSG_PREEMPT_REG);
            let eng_rl = self.rd32(0x2284);
            return pgraph_cleared
                && bus_ok
                && preempt != u32::MAX
                && (preempt & (1 << 20)) == 0
                && eng_rl != u32::MAX
                && (eng_rl & (1 << 20)) == 0;
        }
        cleared
    }

    /// Submits `dwords` already encoded in `SCRUB_PB_SCRATCH` to the internal GV100 CE channel,
    /// rings the GV100 usermode doorbell (`0x810090`), and polls completion semaphore == `seq`.
    #[inline(never)]
    fn scrub_ce_submit(
        &mut self,
        dwords: usize,
        seq: u32,
        timeout_us: u32,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending { submitted: false }
            };
        }
        if !self.scrub_ce.active || dwords == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        let pb_vram = self.scrub_ce.pb_vram;
        unsafe {
            let scratch = &*core::ptr::addr_of!(SCRUB_PB_SCRATCH);
            for i in 0..dwords {
                self.pramin_write32(pb_vram + (i as u64) * 4, scratch[i]);
            }
        }
        let slot = u64::from(self.scrub_ce.gp_put & (SCRUB_GPFIFO_ENTRIES - 1));
        let gp = nv_rs_core::gpu::gv100_ce_scrub::encode_gpfifo_entry(SCRUB_PB_VA, dwords as u32);
        let gp_off = self.scrub_ce.gpfifo_vram + slot * 8;
        self.pramin_write32(gp_off, gp[0]);
        self.pramin_write32(gp_off + 4, gp[1]);
        let next_put = (self.scrub_ce.gp_put + 1) & (SCRUB_GPFIFO_ENTRIES - 1);
        self.pramin_write32(self.scrub_ce.userd_vram + 0x8c, next_put);
        self.flush_bus();
        self.wr32(USERMODE_DOORBELL_REG, u32::from(SCRUB_CHID));
        self.scrub_ce.gp_put = next_put;

        let sem_vram = self.scrub_ce.sem_vram;
        // Fast non-sleeping poll for small scrubs (<= ~500 us).
        for iter in 0..256u32 {
            if self.pramin_read32(sem_vram) == seq {
                return ScrubCeOutcome::Done;
            }
            if iter >= 32 {
                unsafe { nv_rs_os_busy_us(1) };
            }
        }
        // Yielding poll bounded by GV100 PTIMER (`TIMER_HI`/`TIMER_LO`, ns) so `timeout_us`
        // is honored accurately regardless of kernel HZ without starving a CPU.
        let start_ns = self.read_ptimer_ns();
        let timeout_ns = u64::from(timeout_us).saturating_mul(1_000);
        let safety_ticks = timeout_us.div_ceil(1_000).max(10).saturating_mul(2);
        for _ in 0..safety_ticks {
            unsafe { nv_rs_os_schedule_tick() };
            if self.pramin_read32(sem_vram) == seq {
                return ScrubCeOutcome::Done;
            }
            let elapsed_ns = self.read_ptimer_ns().wrapping_sub(start_ns);
            if elapsed_ns >= timeout_ns {
                break;
            }
        }
        // Fail-closed: stop/preempt/unbind CE scrubber so timed-out work cannot zero live VRAM later.
        crate::rmapi_node::signal_hbm_instability(
            self.gpu_id,
            nv_rs_core::gpu::hbm_clock::HbmBackoffReason::CeTimeout,
        );
        if self.stop_scrub_ce(runlists) {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0001) };
            ScrubCeOutcome::Unavailable
        } else {
            ScrubCeOutcome::RetirePending { submitted: true }
        }
    }

    /// Hardware-zeroes a physical VRAM range `[dst_phys, dst_phys + bytes)` using GV100 CE `0xC3B5`.
    #[inline(never)]
    pub fn scrub_ce_memset_zero(
        &mut self,
        dst_phys: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        self.scrub_ce_chunks(bytes, runlists, |done, rem, seq, scratch| {
            nv_rs_core::gpu::gv100_ce_scrub::encode_memset_zero_push(
                dst_phys.wrapping_add(done),
                rem,
                SCRUB_SEM_VA,
                seq,
                scratch,
            )
        })
    }

    /// Hardware-copies `bytes` between physical VRAM addresses using GV100 CE `0xC3B5`.
    #[inline(never)]
    pub fn scrub_ce_copy(
        &mut self,
        dst_phys: u64,
        src_phys: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        self.scrub_ce_chunks(bytes, runlists, |done, rem, seq, scratch| {
            nv_rs_core::gpu::gv100_ce_scrub::encode_memcopy_push(
                dst_phys.wrapping_add(done),
                src_phys.wrapping_add(done),
                rem,
                SCRUB_SEM_VA,
                seq,
                scratch,
            )
        })
    }

    /// The scrub CE's chunk loop for [`Self::scrub_ce_memset_zero`] and [`Self::scrub_ce_copy`]: `encode(done, rem,
    /// seq, scratch)` builds the push for the bytes from offset `done` on (`rem` left) and returns its dword count and
    /// the bytes it covers; each push is submitted and waited for before the next.
    fn scrub_ce_chunks(
        &mut self,
        bytes: u64,
        runlists: &dyn RunlistOwner,
        encode: impl Fn(u64, u64, u32, &mut [u32]) -> Option<(usize, u64)>,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending { submitted: false }
            };
        }
        if bytes == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        if !self.scrub_ce.active
            && self.scrub_ce.init_retry_pending
            && !self.ce_topo_hw_dirty
            && !self.ce_topo_switch_pending
        {
            self.init_scrub_ce(runlists);
            if self.scrub_ce.retire_pending {
                return ScrubCeOutcome::RetirePending { submitted: false };
            }
        }
        if !self.scrub_ce.active {
            return ScrubCeOutcome::Unavailable;
        }
        let mut rem = bytes;
        while rem > 0 {
            let seq = self.scrub_ce.seq.wrapping_add(1).max(1);
            let encoded = unsafe {
                let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
                encode(bytes - rem, rem, seq, scratch)
            };
            let Some((dwords, covered)) = encoded else {
                return ScrubCeOutcome::Unavailable;
            };
            if dwords == 0 || covered == 0 {
                break;
            }
            match self.scrub_ce_submit(dwords, seq, 2_000_000, runlists) {
                ScrubCeOutcome::Done => {}
                other => return other,
            }
            self.scrub_ce.seq = seq;
            rem -= covered;
        }
        ScrubCeOutcome::Done
    }

    /// Returns a per-TSG GR MAIN context buffer in VRAM, initializing it on first use by
    /// copying the immutable FECS-saved golden context image (`gr_ctx_vram`, `_nv033210rm`).
    /// Propagates `NV_ERR_TIMEOUT` (`0x65`) when a timed-out CE scrub/copy cannot be retired so
    /// callers fail channel registration instead of binding a GR channel without its context.
    #[inline(never)]
    pub fn gr_context_buffer_for_group(
        &mut self,
        group_id: u32,
        runlists: &dyn RunlistOwner,
    ) -> Result<(u64, u64), NvStatus> {
        let main_sz = self.gr_ctx_sizes[0].size;
        if self.gr_ctx_vram == 0 || main_sz == 0 {
            return Ok((0, 0));
        }
        for slot in self.tsg_gr_ctxs.iter() {
            if slot.active && slot.group_id == group_id {
                return Ok((slot.vram, main_sz));
            }
        }
        // Resolve any already-pending CE retirement BEFORE selecting an inactive cached slot
        // or allocating fresh VRAM from the monotonic internal arena.
        if self.scrub_ce.retire_pending && !self.stop_scrub_ce(runlists) {
            return Err(NvStatus(0x65));
        }
        if let Some(pos) = self
            .tsg_gr_ctxs
            .iter()
            .position(|s| !s.active && s.vram != 0)
            .or_else(|| self.tsg_gr_ctxs.iter().position(|s| !s.active))
        {
            let vram = if self.tsg_gr_ctxs.as_slice()[pos].vram != 0 {
                self.tsg_gr_ctxs.as_slice()[pos].vram
            } else {
                match self.alloc_vram(main_sz, 0x1000) {
                    Some(v) => v,
                    None => return Err(status::NO_MEMORY),
                }
            };
            match self.scrub_ce_copy(vram, self.gr_ctx_vram, main_sz, runlists) {
                ScrubCeOutcome::Done => {}
                ScrubCeOutcome::Unavailable => {
                    self.pramin_copy(vram, self.gr_ctx_vram, main_sz);
                    self.flush_bus();
                }
                ScrubCeOutcome::RetirePending { submitted } => {
                    // Quarantine only a destination that actually received a submitted copy
                    // whose CE retirement failed; retain unsubmitted backings for reuse.
                    self.tsg_gr_ctxs.as_mut_slice()[pos].vram = if submitted { 0 } else { vram };
                    return Err(NvStatus(0x65));
                }
            }
            self.tsg_gr_ctxs.as_mut_slice()[pos] = TsgGrCtx {
                active: true,
                group_id,
                vram,
            };
            return Ok((vram, main_sz));
        }
        // Reserve the context-record slot before advancing the monotonic VRAM arena so neither
        // the `RetirePending { submitted: false }` retention path nor final insertion can drop
        // the freshly allocated backing on heap-growth failure.
        if !self.tsg_gr_ctxs.reserve_one() {
            return Err(status::NO_MEMORY);
        }
        let vram = match self.alloc_vram(main_sz, 0x1000) {
            Some(v) => v,
            None => return Err(status::NO_MEMORY),
        };
        match self.scrub_ce_copy(vram, self.gr_ctx_vram, main_sz, runlists) {
            ScrubCeOutcome::Done => {}
            ScrubCeOutcome::Unavailable => {
                self.pramin_copy(vram, self.gr_ctx_vram, main_sz);
                self.flush_bus();
            }
            ScrubCeOutcome::RetirePending { submitted } => {
                if !submitted {
                    let _ = self.tsg_gr_ctxs.push(TsgGrCtx {
                        active: false,
                        group_id: 0,
                        vram,
                    });
                }
                return Err(NvStatus(0x65));
            }
        }
        let _ = self.tsg_gr_ctxs.push(TsgGrCtx {
            active: true,
            group_id,
            vram,
        });
        Ok((vram, main_sz))
    }

    /// Returns `(va, phys, size)` triples for the 3 global GR circular buffers
    /// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) referenced by the saved golden context.
    pub fn global_ctx_buffers_phys(&self) -> [(u64, u64, u64); 3] {
        let attrib_bytes = u64::from(GOLDEN_ATTRIB_CB_SIZE).div_ceil(0x1000) * 0x1000;
        [
            (
                GOLDEN_BUNDLE_CB_VA,
                self.bundle_cb_phys,
                u64::from(GOLDEN_BUNDLE_CB_SIZE),
            ),
            (GOLDEN_PAGEPOOL_VA, self.pagepool_phys, GOLDEN_PAGEPOOL_SIZE),
            (GOLDEN_ATTRIB_CB_VA, self.attrib_cb_phys, attrib_bytes),
        ]
    }

    fn append_single_runlist_channel(&mut self, gpu: u32, channel: nv_rs_core::fifo::RunlistChannel) -> NvStatus {
        let Ok(words) = nv_rs_core::fifo::single_channel_runlist(channel) else {
            return status::INVALID_ARGUMENT;
        };
        let st = self.runlist_group(gpu, [words[0], words[1], words[2], words[3]]);
        if st != status::OK {
            return st;
        }
        self.runlist_channel(gpu, [words[4], words[5], words[6], words[7]])
    }

    fn write_runlist_entry(&mut self, words: &[u32]) -> NvStatus {
        let entry_bytes = (words.len() * 4) as u32;
        if self.runlist_write_pos + entry_bytes > 0x2_0000 {
            return status::INSUFFICIENT_RESOURCES;
        }
        let rl = self.runlist_active as usize;
        let base = self.runlist_bufs[rl][usize::from(self.runlist_flip[rl])] + u64::from(self.runlist_write_pos);
        for (i, &word) in words.iter().enumerate() {
            if let Err(st) = self.pramin_write32_checked(base + 4 * i as u64, word) {
                return st;
            }
        }
        self.runlist_write_pos += entry_bytes;
        self.runlist_entries += 1;
        status::OK
    }

    fn unbind_tracked_channels(&self) -> bool {
        let mut clean = true;
        for &ch in self.tracked_channels.as_slice() {
            clean &= self.pci_write32_checked(CCSR_BASE + 8 * u64::from(ch), 0).is_ok();
        }
        clean
    }

    fn available(&self) -> bool {
        !self.active && !self.runtime_bar1_reserved && !self.has_retirement_work()
    }

    fn has_retirement_work(&self) -> bool {
        #[cfg(not(nv_rs_edu_guest))]
        if self.deferred_bar1.is_some() || !self.removing_pci.is_null() {
            return true;
        }
        self.pt_quiescence_unconfirmed()
            || self.has_pascal_userd_bar1()
            || self.has_bar1_pinned_vram()
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn retry_retirement(&mut self, pci: *mut c_void) -> bool {
        if !self.pt_quiescence_unconfirmed()
            && !self.has_pascal_userd_bar1()
            && !self.has_bar1_pinned_vram()
        {
            return true;
        }
        self.pci = pci;
        self.active = true;
        self.deactivate()
    }

    #[inline(never)]
    pub fn deactivate(&mut self) -> bool {
        self.runtime_gen = NEXT_RUNTIME_GEN.fetch_add(1, Ordering::Relaxed);
        self.scrub_ce.active = false;
        self.scrub_ce.retire_pending = false;
        self.scrub_ce.init_retry_pending = false;
        let dyn_bar1_clean = self.restore_dynamic_bar1().is_ok();
        let ext_bar1_clean = self.restore_bar1_extended_pde1().is_ok();
        let gv100_bar1_clean = dyn_bar1_clean && ext_bar1_clean;
        self.disable_replayable_fault_buffer();
        self.disarm_pgraph_irq();
        let mut runlist_clean = self.used_runlists == 0 || (self.active && !self.pci.is_null());
        let mut scheduler_clean = true;
        let mut channels_clean = self.tracked_channels.is_empty();
        let mut runlist_preempt_issued = false;
        let mut recovery_ran = false;
        let mut gr_idle_clean = true;
        if self.active && !self.pci.is_null() {
            // Exact `_nv028267rm` teardown order (0x20 -> 0x10 -> 0x08/0x04 -> 0x01):
            // 1. Disable all channels ever bound/enabled (`0x800004 + 8*ch |= 0x800`).
            for &ch in self.tracked_channels.as_slice() {
                let reg = CCSR_BASE + 4 + 8 * u64::from(ch);
                let cur = self.rd32(reg);
                self.wr32(reg, cur | 0x800);
            }
            // 2. Preempt all TSGs ever scheduled (`_nv040364rm` + `_nv028338rm`:
            //    write `0x2634 = 0x0100_0000 | tsg`, poll `0x2634 & (1 << 20) == 0`).
            for &entry in self.tracked_tsgs.as_slice() {
                if !self.arch_mode.is_pascal() && matches!(entry.runlist, 1..=5) {
                    continue;
                }
                self.wr32(TSG_PREEMPT_REG, 0x0100_0000 | (entry.tsg_id & 0xfff));
                for _ in 0..50_000 {
                    let v = self.rd32(TSG_PREEMPT_REG);
                    if v == u32::MAX || v & (1 << 20) == 0 {
                        break;
                    }
                    unsafe { nv_rs_os_busy_us(1) };
                }
            }
            // 3. Stop & drain all used runlists (`_nv028277rm` + `_nv028181rm` + `_nv028101rm`):
            //    disable scheduling (`0x2630`), submit empty runlists (`entries = 0`),
            //    runlist preempt (`0x2638 = mask`, poll `0x2638 & mask == 0`), re-enable `0x2630`.
            if self.used_runlists != 0 {
                match self.pci_read32_checked(SCHED_DISABLE_REG) {
                    Ok(sched) if sched != u32::MAX && (sched >> 20) != 0xbad => {
                        let mut submit_ok = self
                            .pci_write32_checked(SCHED_DISABLE_REG, sched | self.used_runlists)
                            .is_ok();
                        for rl in 0..MAX_RUNLISTS {
                            if (self.used_runlists >> rl) & 1 != 0 {
                                let idx = usize::from(self.runlist_flip[rl]);
                                let buf = self.runlist_bufs[rl][idx];
                                if self.flush_bus_checked().is_err()
                                    || self
                                        .pci_write32_checked(RUNLIST_BASE_REG, (buf >> 12) as u32)
                                        .is_err()
                                    || self
                                        .pci_write32_checked(
                                            RUNLIST_SUBMIT_REG,
                                            (rl as u32) << 20,
                                        )
                                        .is_err()
                                {
                                    submit_ok = false;
                                }
                                self.runlist_flip[rl] ^= 1;
                            }
                        }
                        if submit_ok
                            && self
                                .pci_write32_checked(RUNLIST_PREEMPT_REG, self.used_runlists)
                                .is_ok()
                        {
                            runlist_preempt_issued = true;
                            let mut rl_drained = false;
                            for _ in 0..50_000 {
                                match self.pci_read32_checked(RUNLIST_PREEMPT_REG) {
                                    Ok(v) if v != u32::MAX && (v >> 20) != 0xbad => {
                                        if v & self.used_runlists == 0 {
                                            rl_drained = true;
                                            break;
                                        }
                                    }
                                    _ => break,
                                }
                                unsafe { nv_rs_os_busy_us(1) };
                            }
                            if !rl_drained {
                                runlist_clean = false;
                            }
                        } else {
                            runlist_clean = false;
                        }
                        scheduler_clean = if runlist_clean {
                            self.clear_sched_disable_mask(self.used_runlists)
                        } else {
                            false
                        };
                    }
                    _ => {
                        runlist_clean = false;
                    }
                }
            }
            // 4. Unbind all channels ever bound (`_nv027719rm`: `0x800000 + 8*ch = 0`).
            if runlist_clean && scheduler_clean {
                channels_clean = self.unbind_tracked_channels();
            }
            // If a replayable MMU fault (NV_PMC_INTR_0 bit 9 = 0x200) is pending, cancel
            // all stalled replayable faults globally (`REPLAY_CANCEL_GLOBAL` = 4 << 3) so
            // PGRAPH can drain and `gr_unload` never times out.
            let pmc0 = self.rd32(0x100);
            if pmc0 != u32::MAX && (pmc0 & 0x200) != 0 {
                recovery_ran = true;
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x00ff_0000) != 0 {
                        break;
                    }
                }
                self.wr32(0x10_0cb8, 0);
                self.wr32(0x10_0cec, 0);
                // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
                self.wr32(0x10_0cbc, 0x8000_00e3);
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x8000) != 0 {
                        break;
                    }
                }
            }
            // If a non-replayable HUB MMU fault (`0x100e60` VALID bit 31) or a stuck TSG
            // preempt (`0x2634` PENDING bit 20) is latched, reset CE0..CE8 via `NV_PMC_ENABLE`
            // and clear PFIFO/PBDMA/MMU fault status so PMU unbind (`_nv052303rm`) and ACR
            // WPR unlock never time out and leave BAR0 leaked across module reloads.
            let fstat = self.rd32(0x10_0e60);
            let tsg_preempt = self.rd32(TSG_PREEMPT_REG);
            if (fstat != u32::MAX && (fstat & 0x8000_0000) != 0)
                || (tsg_preempt != u32::MAX && (tsg_preempt & (1 << 20)) != 0)
            {
                recovery_ran = true;
                let pmc = self.rd32(0x200);
                self.wr32(
                    0x200,
                    pmc & !nv_rs_core::gpu::nvlink_gv100::PMC_ENABLE_ALL_CE,
                );
                let _ = self.rd32(0x200);
                unsafe { nv_rs_os_busy_us(20) };
                self.wr32(
                    0x200,
                    pmc | nv_rs_core::gpu::nvlink_gv100::PMC_ENABLE_ALL_CE,
                );
                let _ = self.rd32(0x200);
                unsafe { nv_rs_os_busy_us(20) };
            }
            self.clear_pfifo_pbdma_intrs();
            // If a recovery step (fault cancel or CE reset) ran after an initial runlist
            // preempt timeout, clear the runlist failure ONLY when `RUNLIST_PREEMPT_REG`
            // independently confirms that all used runlist bits have retired. Never treat
            // `wait_gr_idle()` as CE runlist retirement confirmation.
            if !runlist_clean && runlist_preempt_issued && recovery_ran {
                for _ in 0..1_000 {
                    match self.pci_read32_checked(RUNLIST_PREEMPT_REG) {
                        Ok(v) if v != u32::MAX && (v >> 20) != 0xbad => {
                            if v & self.used_runlists == 0 {
                                runlist_clean = true;
                                if !scheduler_clean {
                                    scheduler_clean =
                                        self.clear_sched_disable_mask(self.used_runlists);
                                }
                                if scheduler_clean {
                                    channels_clean = self.unbind_tracked_channels();
                                }
                                break;
                            }
                        }
                        _ => break,
                    }
                    unsafe { nv_rs_os_busy_us(1) };
                }
            }
            // Acknowledge any pending FIFO runlist/PGRAPH interrupts so PGRAPH can go idle.
            let rl_evt = self.rd32(0x2a00);
            if rl_evt != 0 {
                self.wr32(0x2a00, rl_evt);
            }
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr != 0 {
                self.wr32(0x40_0100, gr_intr);
            }
            let _ = self.rd32(0x2100);
            self.flush_bus();
            gr_idle_clean = nv_rs_core::gpu::gr_golden::wait_gr_idle(self) == NvStatus::OK;
        }
        runlist_clean &= scheduler_clean && channels_clean;
        let quiesced = runlist_clean && gr_idle_clean;
        // Keep hidden-BAR2 method-buffer mappings and plan intact while channel/runlist
        // retirement or GR idle remains unconfirmed so hardware retains its fault buffers
        // across recovery; unmap only once quiescence is confirmed.
        let bar2_method_bufs_clean = if self.active && !self.pci.is_null() && quiesced {
            self.unmap_bar2_method_buffers(None)
        } else {
            !self.has_live_or_pending_method_bufs()
        };
        if bar2_method_bufs_clean {
            self.bar2_plan = None;
            self.bar2_hidden_next = 0;
        }
        self.disarm_pgraph_irq();
        // Keep `bound_irq_handle` intact across deactivate/reactivate: `irq_adapter`
        // keeps `owner->context` bound to this `LiveEngine` slot and returns `-EBUSY`
        // on a second `nv_rs_irq_bind()` for the same handle (`arm_pgraph_irq` compares
        // `self.bound_irq_handle == raw`).
        if !self.pci.is_null() {
            for peer_id in 0..8usize {
                let slot = self.p2p_peers[peer_id];
                if slot.remote_gpu_id != 0 {
                    if slot.is_nvlink {
                        nv_rs_core::gpu::nvlink_gv100::clear_hshub_peer(self, peer_id as u8);
                    } else {
                        self.destroy_p2p_mailbox_slot(peer_id as u8);
                    }
                }
            }
        }
        for slot in self.p2p_peers.iter_mut() {
            unsafe { core::ptr::write_volatile(slot, P2pPeerSlot::empty()) };
        }
        self.nvlink_ready = false;
        self.nvlink_phy_init_done = false;
        for link in self.nvlink_links.iter_mut() {
            unsafe {
                core::ptr::write_volatile(
                    link,
                    nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo {
                        active: false,
                        remote_gpu_id: 0,
                        remote_link: 0,
                    },
                );
            }
        }
        if self.active && !self.pci.is_null() && !self.prepared_map_links.is_empty() {
            self.abort_prepared_map_links();
        }
        let has_sparse_adopt_pending = self
            .unresolved_pt_detaches
            .as_slice()
            .iter()
            .any(|e| e.sparse_adopt_pending);
        let mut retirement = PdRetirement::AbandonedOnly;
        if self.active && !self.pci.is_null() {
            let pending_pdb = if self.pending_unmap_invalidation_pdb != 0 {
                self.pending_unmap_invalidation_pdb
            } else if let Some(entry) = self
                .unresolved_pt_detaches
                .as_slice()
                .iter()
                .find(|e| e.sparse_adopt_pending && e.pde3 != 0)
            {
                entry.pde3
            } else if !self.pending_unmap_invalidation && !has_sparse_adopt_pending {
                0
            } else if self.rm_default_pdb != 0 {
                self.rm_default_pdb
            } else {
                self.vram_floor
            };
            if quiesced {
                retirement = PdRetirement::Quiesced {
                    dest_restored: self.invalidate_for_quiesced_teardown(pending_pdb),
                };
            } else {
                if pending_pdb != 0
                    && self.flush_bus_checked().is_ok()
                    && self.flush_tlb_checked(pending_pdb).is_ok()
                {
                    self.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
                }
                let _ = self.retry_abandoned_page_directories();
            }
        }
        if self.active && !self.pci.is_null() && !self.unresolved_pt_detaches.is_empty() {
            let mut pdbs = AutoKernelVec::<u64>::new();
            for &entry in self.unresolved_pt_detaches.as_slice() {
                if !pdbs.0.as_slice().contains(&entry.pde3) {
                    let _ = pdbs.0.push(entry.pde3);
                }
            }
            // Bounded cross-PDB follow-up passes: a confirmed `ALL_VA | ALL_PDB` invalidation
            // on a later PDB resolves earlier PDBs' `parent_cleared` detaches and promotes
            // `sparse_adopt_pending` leaves, which can unblock empty ancestor tables in those
            // earlier PDBs even when `promoted == 0`. Cap at 6 passes (initial + up to 5 MMU
            // v2 hierarchy levels) so termination is strictly bounded.
            for _outer_pass in 0..6 {
                let before_len = self.unresolved_pt_detaches.len();
                let mut any_full_invalidation = false;
                let mut promoted = 0usize;
                for &pdb in pdbs.0.as_slice() {
                    let (full_inv, p) = self.retry_unresolved_pt_detaches_for_pdb_impl(pdb, quiesced, retirement);
                    any_full_invalidation |= full_inv;
                    promoted = promoted.saturating_add(p);
                }
                let made_progress = self.unresolved_pt_detaches.len() < before_len
                    || any_full_invalidation
                    || promoted > 0;
                if self.unresolved_pt_detaches.is_empty() || !made_progress {
                    break;
                }
            }
        }
        let pt_clean = self.unresolved_pt_detaches.is_empty()
            && self.prepared_map_links.is_empty()
            && !self.pending_unmap_invalidation
            && self.failed_pte_restores.is_empty()
            && !self.failed_pte_restores_overflow
            && self.unresolved_pd_migrations.is_empty()
            && self.external_pd_roots.is_empty()
            && (!self.pt_quiescence_unconfirmed || (self.active && !self.pci.is_null()));
        let hw_clean = quiesced && gv100_bar1_clean && bar2_method_bufs_clean;
        self.pt_quiescence_unconfirmed = !pt_clean || !hw_clean;
        if self.pt_quiescence_unconfirmed {
            if !self.pci.is_null() {
                let pending =
                    self.unresolved_pt_detaches
                        .len()
                        .saturating_add(self.prepared_map_links.len())
                        .saturating_add(usize::from(self.pending_unmap_invalidation))
                        .saturating_add(self.failed_pte_restores.len())
                        .saturating_add(self.unresolved_pd_migrations.len())
                        .saturating_add(self.external_pd_roots.len())
                        .saturating_add(usize::from(!runlist_clean))
                        .saturating_add(usize::from(!gr_idle_clean))
                        .saturating_add(usize::from(!gv100_bar1_clean))
                        .saturating_add(usize::from(!bar2_method_bufs_clean)) as u32;
                unsafe {
                    nv_rs_bringup_note(self.pci, NOTE_PT_QUIESCENCE_UNCONFIRMED, pending);
                }
            }
        }
        if runlist_clean {
            self.used_runlists = 0;
        }
        if pt_clean && hw_clean {
            self.clear_and_free();
        } else {
            self.clear_runtime_vecs_preserving_unconfirmed(
                gr_idle_clean,
                runlist_clean,
                quiesced && bar2_method_bufs_clean,
            );
        }
        self.clear_pfifo_pbdma_intrs();
        let bar1_clean = match self.restore_pascal_userd_bar1() {
            Ok(()) => true,
            Err(error) => {
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0076, error as u32) };
                false
            }
        };
        self.active = false;
        if gr_idle_clean {
            self.gr_ctx_vram = 0;
            self.bundle_cb_phys = 0;
            self.pagepool_phys = 0;
            self.attrib_cb_phys = 0;
        }
        if gv100_bar1_clean {
            self.bar1_identity_base = 0;
            self.bar1_identity_bytes = 0;
        }
        self.rm_default_pdb = 0;
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.runtime_bar1_reserved && !self.has_retirement_work() {
            self.gpu_id = 0;
        }
        self.pci = core::ptr::null_mut();
        let retired = pt_clean && hw_clean && bar1_clean;
        if retired {
            self.uvm_lifetime = 0;
        }
        retired
    }

    /// Clears one GV100 hardware PCIe P2P Mailbox peer slot (`_nv018452rm`
    /// `busDestroyMailbox_GP100`/`GV100`).
    #[inline(never)]
    pub fn destroy_p2p_mailbox_slot(&self, peer_id: u8) {
        if self.pci.is_null() || peer_id >= 8 {
            return;
        }
        let off = u64::from(peer_id) * 0x40;
        self.wr32(0x13_9048 + off, 0);
        self.wr32(0x13_904c + off, 0);
        self.wr32(0x13_9050 + off, 0);
        self.wr32(0x13_9054 + off, 0);
        self.wr32(0x13_9058 + off, 0);
        self.wr32(0x13_905c + off, 0);
        self.wr32(0x13_92fc + off, 0);
        self.wr32(0x13_9300 + off, 0);
        self.wr32(0x13_9064 + off, 0x7_ffff);
    }

    fn tlb_root(&self, pdb_phys: u64) -> UvmPageDirectoryRoot {
        let vidmem = matches!(self.arch_mode, EngineArchMode::Maxwell(_) | EngineArchMode::Pascal(_))
            && pdb_phys >= self.vram_floor
            && pdb_phys < self.vram_floor.saturating_add(512 * 1024 * 1024);
        UvmPageDirectoryRoot { phys: pdb_phys, vidmem }
    }

    /// Issues an architecture-exact GPU MMU TLB invalidate + FB flush:
    /// - Maxwell (`GM107`–`GM206`): `_nv040940rm` + `_nv040663rm` (`0x100cb8` only, never `0x100cec`).
    /// - Pascal (`GP100`–`GP108`): `_nv040941rm` + `_nv040663rm` (`0x100cb8` + `0x100cec`).
    /// - Volta (`GV100`): existing exact GV100 sequence (unchanged).
    /// Invalidates the hardware MMU TLB for `pdb_phys`, propagating any PCI read/write,
    /// bus-flush, or hardware acknowledgement timeout error.
    #[inline(never)]
    pub fn flush_tlb_checked(&mut self, pdb_phys: u64) -> Result<(), NvStatus> {
        self.flush_tlb_for_root_checked(self.tlb_root(pdb_phys))
    }

    fn pascal_tlb_invalidate_ops(pdb: UvmPageDirectoryRoot) -> [MmioOp; 4] {
        mmu_v2_pascal::encode_tlb_invalidate_mmio(mmu_v2_pascal::TlbInvalidateParams {
            pdb_phys: pdb.phys,
            pdb_is_sysmem: !pdb.vidmem,
            all_va: true,
            all_pdb: true,
            replay_mode: 0,
            sys_membar: true,
            ack_type: 1,
            cache_level: 0,
        })
    }

    #[inline(never)]
    fn flush_tlb_for_root_checked(&mut self, pdb: UvmPageDirectoryRoot) -> Result<(), NvStatus> {
        let pdb_phys = pdb.phys;
        if !self.active || self.pci.is_null() || pdb_phys == 0 {
            return Err(status::INVALID_STATE);
        }
        let pdb_is_sysmem = !pdb.vidmem;
        match self.arch_mode {
            EngineArchMode::Maxwell(_) => {
                let ops = mmu_v1::encode_tlb_invalidate_mmio(mmu_v1::TlbInvalidateParams {
                    pdb_phys,
                    pdb_is_sysmem,
                    all_va: true,
                    all_pdb: true,
                    hubtlb_only: false,
                    sys_membar: true,
                    ack_type: 1,
                });
                // Stock order: `_nv040639rm` (PRI FIFO space), then the writes and the
                // `PRI_FIFO_EMPTY` wait of `_nv040663rm`.
                self.poll_mmu_ctrl_checked(mmu_v1::invalidate_space)?;
                for op in ops {
                    self.exec_legacy_mmio_checked(op)?;
                }
                self.flush_bus_checked()?;
                return Ok(());
            }
            EngineArchMode::Pascal(_) => {
                let ops = Self::pascal_tlb_invalidate_ops(pdb);
                self.poll_mmu_ctrl_checked(mmu_v2_pascal::invalidate_space)?;
                for op in &ops[..3] {
                    self.exec_legacy_mmio_checked(*op)?;
                }
                self.poll_mmu_ctrl_checked(mmu_v2_pascal::invalidate_done)?;
                self.flush_bus_checked()?;
                return Ok(());
            }
            EngineArchMode::VoltaGv100 | EngineArchMode::GspRm(_) => {}
        }
        self.wait_gv100_mmu(0x00ff_0000)?;
        // GV100 _nv040941rm: PDB aperture is bit 1 (0 = vidmem, 1 = sysmem).
        // ALL_PDB in the command word bypasses target selection (_nv040663rm).
        let lo = (((pdb_phys >> 12) as u32) << 4) | (u32::from(pdb_is_sysmem) << 1);
        let hi = ((pdb_phys >> 40) & 0xf_ffff) as u32;
        self.pci_write32_checked(0x10_0cb8, lo)?;
        self.pci_write32_checked(0x10_0cec, hi)?;
        self.pci_write32_checked(0x10_0cbc, 0x8000_00c3)?;
        self.wait_gv100_mmu(0x8000)?;
        // GV100 requires 2 post-invalidate membars to flush HSHUB (`uvm_volta.c:73-76`, bug 1975028).
        self.flush_bus_checked()?;
        self.flush_bus_checked()?;
        Ok(())
    }

    #[inline(never)]
    #[must_use]
    pub fn flush_tlb(&mut self, pdb_phys: u64) -> bool {
        self.flush_tlb_checked(pdb_phys).is_ok()
    }

    fn flush_tlb_diagnostic(&mut self, pdb_phys: u64) {
        if !self.arch_mode.is_pascal() || unsafe { nv_rs_pascal_tlb_ack() } != 0 {
            let _ = self.flush_tlb_checked(pdb_phys);
            return;
        }
        if !self.active || self.pci.is_null() || pdb_phys == 0 {
            return;
        }
        let ops = Self::pascal_tlb_invalidate_ops(self.tlb_root(pdb_phys));
        for op in &ops[..3] {
            if self.exec_legacy_mmio_checked(*op).is_err() {
                return;
            }
        }
        if self.poll_mmu_ctrl(|v| !mmu_v2_pascal::invalidate_done(v)) {
            self.flush_bus();
        }
    }

    /// Executes one `legacy_hal::MmioOp` against this GPU's BAR0 space with checked PCI I/O.
    #[inline(never)]
    fn exec_legacy_mmio_checked(&self, op: MmioOp) -> Result<u32, NvStatus> {
        match op {
            MmioOp::Write32 { reg, val } => {
                self.pci_write32_checked(u64::from(reg), val)?;
                Ok(0)
            }
            MmioOp::Read32 { reg } => {
                let v = self.pci_read32_checked(u64::from(reg))?;
                if v == u32::MAX || v >> 20 == 0xbad {
                    return Err(status::INVALID_STATE);
                }
                Ok(v)
            }
            MmioOp::Poll32 { reg, mask, expect } => {
                for _ in 0..10_000 {
                    let v = self.pci_read32_checked(u64::from(reg))?;
                    if v == u32::MAX || v >> 20 == 0xbad {
                        return Err(status::INVALID_STATE);
                    }
                    if (v & mask) == expect {
                        return Ok(v);
                    }
                }
                Err(status::TIMEOUT)
            }
        }
    }

    /// Reads `NV_PFB_PRI_MMU_CTRL` until `ready` (at most 10 000 reads), propagating PCI
    /// errors, bus loss, and PRI errors as distinct statuses from `TIMEOUT`.
    fn poll_mmu_ctrl_checked(&self, ready: fn(u32) -> bool) -> Result<(), NvStatus> {
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(u64::from(mmu_v2_pascal::NV_PFB_PRI_MMU_CTRL))?;
            if v == u32::MAX || v >> 20 == 0xbad {
                return Err(status::INVALID_STATE);
            }
            if ready(v) {
                return Ok(());
            }
        }
        Err(status::TIMEOUT)
    }

    /// Reads `NV_PFB_PRI_MMU_CTRL` until `ready` (at most 10 000 reads, as the legacy poll).
    fn poll_mmu_ctrl(&self, ready: fn(u32) -> bool) -> bool {
        self.poll_mmu_ctrl_checked(ready).is_ok()
    }

    /// Executes one `legacy_hal::MmioOp` against this GPU's BAR0 space.
    #[inline(never)]
    fn exec_legacy_mmio(&self, op: MmioOp) -> u32 {
        match op {
            MmioOp::Write32 { reg, val } => {
                self.wr32(u64::from(reg), val);
                0
            }
            MmioOp::Read32 { reg } => self.rd32(u64::from(reg)),
            MmioOp::Poll32 { reg, mask, expect } => {
                let mut v = 0u32;
                for _ in 0..10_000 {
                    v = self.rd32(u64::from(reg));
                    if v == u32::MAX || (v & mask) == expect {
                        break;
                    }
                }
                v
            }
        }
    }

    /// Byte-wise volatile reset of MIG and PMU loop state (avoids LLVM `memset`/`memcpy` GOT relocs).
    #[inline(never)]
    fn reset_mig_and_pmu_defaults(&mut self, active_fan: bool) {
        self.mig_mgr.hw_supported = false;
        self.mig_mgr.mig_enabled = false;
        self.mig_mgr.static_info_ready = false;
        self.mig_mgr.active_swizzle_mask = 0;
        self.mig_mgr.used_mem_slices = 0;
        self.mig_mgr.instance_count = 0;
        self.mig_mgr.ci_count = 0;
        for inst in self.mig_mgr.instances.iter_mut() {
            unsafe { core::ptr::write_volatile(&mut inst.valid, false) };
        }
        for ci in self.mig_mgr.compute_instances.iter_mut() {
            unsafe { core::ptr::write_volatile(&mut ci.valid, false) };
        }
        self.clock_perf.current_pstate = 0;
        for c in self.clock_perf.perf_counters.iter_mut() {
            unsafe { core::ptr::write_volatile(c, 0) };
        }
        self.power_policy.disabled = false;
        self.power_policy.policy_type = 1;
        self.power_policy.limit_mw = self.power_policy.default_limit_mw;
        self.fan_policy = if active_fan {
            FanPolicyState::active_default()
        } else {
            FanPolicyState::passive_board()
        };
        self.last_throttle = ThermalThrottleLevel::Nominal;
    }

    fn wait_pascal_bar1_bind(&self) -> bool {
        use nv_rs_core::mmu::bar1_setup::BIND_STATUS;

        for _ in 0..1000 {
            let Some(word) = self.read_pri_register(BIND_STATUS) else {
                return false;
            };
            if word & 3 == 0 {
                return true;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        false
    }

    fn restore_pascal_userd_bar1(&mut self) -> Result<(), i32> {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        let Some(binding) = self.pascal_userd_bar1.as_mut() else {
            return Ok(());
        };
        binding.ready = false;
        let binding = *binding;
        let userd = self.write_pascal_register(u64::from(BAR1_USERD_BASE), binding.previous_userd);
        let block = self.write_pascal_register(u64::from(BAR1_BLOCK), binding.previous_block);
        userd.and(block)?;
        if !self.pascal_userd_registers_restored() {
            return Err(-5);
        }
        self.flush_pascal_bar1()?;
        self.pascal_userd_bar1 = None;
        Ok(())
    }

    fn pascal_userd_registers_restored(&self) -> bool {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        self.pascal_userd_bar1.is_some_and(|binding| {
            self.wait_pascal_bar1_bind()
                && self.read_pri_register(BAR1_BLOCK) == Some(binding.previous_block)
                && self.read_pri_register(BAR1_USERD_BASE) == Some(binding.previous_userd)
        })
    }

    fn read_pci_checked(&self, reg: u64) -> Option<u32> {
        self.pci_read32_checked(reg).ok()
    }

    fn read_pri_register(&self, reg: u32) -> Option<u32> {
        self.read_pci_checked(u64::from(reg))
            .filter(|&value| value != u32::MAX && value >> 20 != 0xbad)
    }

    fn write_pascal_register(&self, reg: u64, value: u32) -> Result<(), i32> {
        if self.pci.is_null() {
            return Err(-19);
        }
        #[cfg(test)]
        if let Some(result) = tests::mock_pci_write32(self.pci, reg, value) {
            return result.map_err(|_| -5);
        }
        match unsafe { nv_rs_pci_write32(self.pci, reg, value) } {
            0 => Ok(()),
            error => Err(error),
        }
    }

    fn flush_pascal_bar1(&self) -> Result<(), i32> {
        self.write_pascal_register(BUS_FLUSH_REG, 1)?;
        for _ in 0..10_000 {
            let value = self.read_pri_register(BUS_FLUSH_REG as u32).ok_or(-5)?;
            if value & 3 == 0 {
                return Ok(());
            }
        }
        Err(-110)
    }

    #[inline(never)]
    fn pramin_read32_checked(&self, phys: u64) -> Option<u32> {
        let saved = self.read_pri_register(PRAMIN_WIN_REG as u32)?;
        let window = (phys >> 16) as u32;
        let word = self.write_pascal_register(PRAMIN_WIN_REG, window).ok()
            .filter(|_| self.read_pri_register(PRAMIN_WIN_REG as u32) == Some(window))
            .and_then(|_| self.read_pci_checked(PRAMIN_BASE + (phys & 0xffff)));
        self.write_pascal_register(PRAMIN_WIN_REG, saved).ok()?;
        (self.read_pri_register(PRAMIN_WIN_REG as u32) == Some(saved)).then_some(word).flatten()
    }

    #[inline(never)]
    fn pramin_zero_pascal_checked(&self, phys: u64, bytes: u64) -> Result<(), i32> {
        let saved = self.read_pri_register(PRAMIN_WIN_REG as u32).ok_or(-5)?;
        let result = (|| {
            let mut selected = None;
            for offset in (0..bytes).step_by(4) {
                let address = phys + offset;
                let window = (address >> 16) as u32;
                if selected != Some(window) {
                    self.write_pascal_register(PRAMIN_WIN_REG, window)?;
                    if self.read_pri_register(PRAMIN_WIN_REG as u32) != Some(window) {
                        return Err(-5);
                    }
                    selected = Some(window);
                }
                self.write_pascal_register(PRAMIN_BASE + (address & 0xffff), 0)?;
            }
            Ok(())
        })();
        self.write_pascal_register(PRAMIN_WIN_REG, saved)?;
        if self.read_pri_register(PRAMIN_WIN_REG as u32) != Some(saved) {
            return Err(-5);
        }
        result
    }

    /// Wait for usable MMU register state and bounded queue progress.
    fn wait_pascal_mmu(&self, mask: u32) -> Result<(), i32> {
        for _ in 0..10_000 {
            let state = self
                .read_pri_register(mmu_v2_pascal::NV_PFB_PRI_MMU_CTRL)
                .ok_or(-5)?;
            if state & mask != 0 {
                return Ok(());
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        Err(-110)
    }

    /// Publish this BAR's new, VRAM-backed root to the HUB TLB before CPU access.
    #[inline(never)]
    fn invalidate_pascal_bar1(&self, table: u64) -> Result<(), i32> {
        self.wait_pascal_mmu(mmu_v2_pascal::MMU_CTRL_PRI_FIFO_SPACE)?;
        let ops = mmu_v2_pascal::encode_tlb_invalidate_mmio(mmu_v2_pascal::TlbInvalidateParams {
            pdb_phys: table,
            pdb_is_sysmem: false,
            all_va: true,
            all_pdb: false,
            replay_mode: 0,
            sys_membar: true,
            ack_type: 1,
            cache_level: 0,
        });
        for op in &ops[..3] {
            let MmioOp::Write32 { reg, mut val } = *op else {
                return Err(-22);
            };
            if reg == mmu_v2_pascal::NV_PFB_PRI_MMU_INVALIDATE {
                val |= 1 << 2; // HUB_ONLY (BAR address space)
            }
            let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(reg), val) };
            if rc != 0 {
                return Err(rc);
            }
        }
        self.wait_pascal_mmu(mmu_v2_pascal::MMU_CTRL_PRI_FIFO_EMPTY)?;
        self.flush_pascal_bar1()
    }

    /// Verify the reserved pool before making a BAR1 USERD base visible to PFIFO.
    #[inline(never)]
    fn bind_pascal_userd_bar1(&mut self, data: u64, bytes: u64) -> Result<(), i32> {
        use nv_rs_core::gpu::legacy_hal::mmu_v2_pascal::Bar1VramSpan as Span;
        use nv_rs_core::mmu::{bar1_setup::BAR1_BLOCK, ramin};

        let reg = u64::from(BAR1_BLOCK);
        let previous = self.read_pri_register(BAR1_BLOCK).ok_or(-5)?;
        let userd_reg = u64::from(nv_rs_core::fifo::load::BAR1_USERD_BASE);
        let previous_userd = self.read_pri_register(userd_reg as u32).ok_or(-5)?;
        if self.pascal_userd_bar1.is_some()
            || previous & (1 << 31) != 0
            || previous_userd & (1 << 28) != 0
            || !self.wait_pascal_bar1_bind()
        {
            return Err(-16);
        }
        let mut aperture = 0;
        if unsafe { nv_rs_pci_bar1_bytes(self.pci, &mut aperture) } != 0
            || Span::VA + bytes > aperture
        {
            return Err(-22);
        }
        let table = self
            .alloc_vram(Span::TABLE_BYTES + Span::PAGE, Span::PAGE)
            .ok_or(-12)?;
        let layout = Span::new(table, data, bytes).ok_or(-22)?;
        let instance = table + Span::TABLE_BYTES;
        let pdb = ramin::encode_pdb(
            Some(ramin::RootDescriptor {
                dma_address: table,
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
        .map_err(|_| -22)?;
        self.pramin_zero_pascal_checked(table, Span::TABLE_BYTES + Span::PAGE)?;
        for (offset, word) in layout.directories() {
            self.pramin_write64(table + offset, word);
        }
        for page in 0..(bytes / Span::PAGE) as u16 {
            let (offset, word) = layout.pte(page).ok_or(-22)?;
            self.pramin_write64(table + offset, word);
        }
        self.pramin_write32(instance + u64::from(pdb.low.offset), pdb.low.value);
        self.pramin_write32(instance + u64::from(pdb.high.offset), pdb.high.value);
        let limit = Span::VA + bytes - 1;
        self.pramin_write64(instance + 0x208, limit);
        let samples = [(0x400, 0x73c1_0001), (bytes - 4, 0x73c1_0002)];
        for (off, value) in samples {
            self.pramin_write32(data + off, value);
        }
        let flushed = self.flush_pascal_bar1();
        let valid = flushed.is_ok()
            && self.pramin_read32_checked(instance + u64::from(pdb.low.offset))
                == Some(pdb.low.value)
            && self.pramin_read32_checked(instance + u64::from(pdb.high.offset)) == Some(pdb.high.value)
            && self.pramin_read32_checked(instance + 0x208) == Some(limit as u32)
            && self.pramin_read32_checked(instance + 0x20c) == Some((limit >> 32) as u32)
            && self.pascal_bar1_tables_match(&layout, table, bytes)
            && samples
                .iter()
                .all(|&(off, expected)| self.pramin_read32_checked(data + off) == Some(expected));
        unsafe { nv_rs_bringup_note(self.pci, 0x4c47_007a, u32::from(valid)) };
        let mapped = if valid {
            unsafe { nv_rs_pci_bar1_map(self.pci, Span::VA, bytes) }
        } else {
            -5
        };
        if mapped != 0 {
            for (off, _) in samples {
                self.pramin_write32(data + off, 0);
            }
            self.flush_bus();
            return Err(mapped);
        }

        let bind = (1 << 31) | (instance >> 12) as u32;
        let userd = (1 << 28) | (Span::VA >> 12) as u32;
        self.pascal_userd_bar1 = Some(PascalUserdBar1 {
            data,
            bytes,
            previous_block: previous,
            previous_userd,
            programmed_block: bind,
            programmed_userd: userd,
            ready: false,
        });
        let result = (|| {
            self.write_pascal_register(reg, bind)?;
            if !self.wait_pascal_bar1_bind() || self.read_pri_register(BAR1_BLOCK) != Some(bind) {
                return Err(-5);
            }
            let invalidate = self.invalidate_pascal_bar1(table);
            unsafe {
                nv_rs_bringup_note(self.pci, 0x4c47_007b, invalidate.err().unwrap_or(0) as u32)
            };
            invalidate?;
            for (off, expected) in samples {
                let mut value = 0;
                let rc = unsafe { nv_rs_pci_bar1_read32(self.pci, off, &mut value) };
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0072, value) };
                if rc != 0 || value != expected {
                    return Err(-5);
                }
                let rc = unsafe { nv_rs_pci_bar1_write32(self.pci, off, !expected) };
                if rc != 0 {
                    return Err(rc);
                }
            }
            self.flush_pascal_bar1()?;
            for (off, expected) in samples {
                let observed = self.pramin_read32_checked(data + off);
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0073, observed.unwrap_or(u32::MAX)) };
                if observed != Some(!expected) {
                    return Err(-5);
                }
            }
            Ok(())
        })();
        unsafe { nv_rs_pci_bar1_unmap(self.pci) };
        for (off, _) in samples {
            self.pramin_write32(data + off, 0);
        }
        let flushed = self.flush_pascal_bar1();
        if let Err(error) = result.and(flushed) {
            self.restore_pascal_userd_bar1()?;
            return Err(error);
        }
        if self.write_pascal_register(userd_reg, userd).is_err()
            || self.read_pri_register(userd_reg as u32) != Some(userd)
        {
            self.restore_pascal_userd_bar1()?;
            return Err(-5);
        }
        if let Some(binding) = &mut self.pascal_userd_bar1 {
            binding.ready = true;
        }
        unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0075, userd) };
        Ok(())
    }

    #[inline(never)]
    fn pascal_bar1_tables_match(
        &self,
        layout: &mmu_v2_pascal::Bar1VramSpan,
        table: u64,
        bytes: u64,
    ) -> bool {
        use mmu_v2_pascal::Bar1VramSpan as Span;

        let matches = |offset, word: u64| {
            self.pramin_read32_checked(table + offset) == Some(word as u32)
                && self.pramin_read32_checked(table + offset + 4) == Some((word >> 32) as u32)
        };
        layout
            .directories()
            .into_iter()
            .all(|(offset, word)| matches(offset, word))
            && (0..(bytes / Span::PAGE) as u16).all(|page| {
                layout
                    .pte(page)
                    .is_some_and(|(offset, word)| matches(offset, word))
            })
    }

    pub(crate) fn has_pascal_userd_bar1(&self) -> bool {
        self.pascal_userd_bar1.is_some()
    }

    fn live_pascal_userd(&self) -> Option<PascalUserdBar1> {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        let binding = self.pascal_userd_bar1?;
        (self.active
            && binding.ready
            && self.read_pri_register(BAR1_BLOCK) == Some(binding.programmed_block)
            && self.read_pri_register(BAR1_USERD_BASE) == Some(binding.programmed_userd))
            .then_some(binding)
    }

    pub(crate) fn pascal_userd_offset(&self, address: u64, length: u64, block: u32) -> Option<u64> {
        use nv_rs_core::gpu::legacy_hal::mmu_v2_pascal::Bar1VramSpan as Span;

        let binding = self.live_pascal_userd()?;
        let delta = address.checked_sub(binding.data)?;
        let slot_bytes = nv_rs_core::fifo::USERD_BYTES as u64;
        let pool_bytes = u64::from(self.num_channels) * slot_bytes;
        (length != 0
            && delta < pool_bytes
            && delta / Span::PAGE == u64::from(block)
            && length <= slot_bytes - delta % slot_bytes
            && length <= pool_bytes - delta)
            .then_some(Span::VA + delta)
    }

    #[inline(never)]
    fn init_pascal_userd_bar1(&mut self, chip: ChipId) -> Result<(), i32> {
        use nv_rs_core::gpu::mc_load::PMC_ENABLE;
        const PMC_ENABLE_PFIFO: u32 = 1 << 8;
        const PFIFO_INTR: u32 = 0x2100;
        use mmu_v2_pascal::Bar1VramSpan as Span;

        if !matches!(chip, ChipId::Gp100 | ChipId::Gp104) {
            return Ok(());
        }
        let pmc = self.read_pri_register(PMC_ENABLE).ok_or(-5)?;
        if pmc & PMC_ENABLE_PFIFO == 0 || self.read_pri_register(PFIFO_INTR).is_none() {
            return Err(-95);
        }
        let bytes = (u64::from(self.num_channels) * nv_rs_core::fifo::USERD_BYTES as u64)
            .next_multiple_of(Span::PAGE);
        if bytes == 0 || bytes > Span::VA {
            return Err(-22);
        }
        let cursor = self.vram_cursor;
        let data = self.alloc_vram(bytes, Span::PAGE).ok_or(-12)?;
        let result = self.bind_pascal_userd_bar1(data, bytes);
        if result.is_err() && self.pascal_userd_bar1.is_none() {
            self.vram_cursor = cursor;
        }
        result
    }

    /// Activates the live engine for a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`)
    /// GPU using `nv_rs_core::gpu::legacy_hal`.
    #[inline(never)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
        vram_probed: bool,
    ) -> Result<(), i32> {
        if self.pt_quiescence_unconfirmed {
            self.active = false;
            self.pci = core::ptr::null_mut();
            return Err(-16);
        }
        self.gpu_id = gpu_id;
        self.pci = pci;
        self.ptop_copy = None;
        #[cfg(not(nv_rs_edu_guest))]
        {
            self.pci_generation = crate::gpu_registry::generation_for_pci(pci).unwrap_or(0);
        }
        self.arch_mode = if profile.id.is_maxwell() {
            EngineArchMode::Maxwell(profile.id)
        } else {
            EngineArchMode::Pascal(profile.id)
        };
        self.bar2_plan = None;
        self.bar2_hidden_next = 0;
        self.method_buf_bytes = 0x1000;
        self.method_bufs.clear_and_free();
        self.raw_method_bufs.clear_and_free();
        self.num_channels = profile.max_channels;
        let (cursor, floor, _video_last) = nv_rs_core::mmu::vram::legacy_vram_window(vram_bytes);
        self.vram_floor = floor;
        self.vram_cursor = cursor;
        self.free_blocks.clear_and_free();
        if vram_probed {
            if let Err(error) = self.init_pascal_userd_bar1(profile.id) {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_0074, error as u32) };
                // On an uncertain rollback, abort before publishing the engine.
                if self.has_pascal_userd_bar1() {
                    let _ = self.restore_pascal_userd_bar1();
                    self.pci = core::ptr::null_mut();
                    if self.pascal_userd_bar1.is_none() {
                        self.gpu_id = 0;
                    }
                    return Err(error);
                }
            }
        }
        self.reset_mig_and_pmu_defaults(true);
        self.runtime_gen = NEXT_RUNTIME_GEN.fetch_add(1, Ordering::Relaxed);
        self.used_runlists = 0;
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.free_pt_4k.clear_and_free();
        self.free_pt_8k.clear_and_free();
        self.owned_pt_4k.clear_and_free();
        self.unresolved_pt_detaches.clear_and_free();
        self.prepared_map_links.clear_and_free();
        self.prepared_map_pdb = 0;
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        self.rm_default_pdb = 0;
        self.active = false;
        self.dummy_page = 0;
        if let Some(dummy) = self.alloc_vram(0x1000, 0x1000) {
            self.pramin_zero(dummy, 0x1000);
            self.dummy_page = dummy;
        }
        let runlist_saved_cursor = self.vram_cursor;
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                self.runlist_bufs[rl][b] = core::hint::black_box(0);
            }
            self.runlist_flip[rl] = 0;
            self.runlist_pending[rl] = [false; 2];
        }
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                let Some(addr) = self.alloc_vram(RUNLIST_BYTES, 0x1000) else {
                    for clear_rl in 0..MAX_RUNLISTS {
                        for clear_b in 0..2 {
                            self.runlist_bufs[clear_rl][clear_b] = core::hint::black_box(0);
                        }
                    }
                    self.vram_cursor = runlist_saved_cursor;
                    if self.has_pascal_userd_bar1() {
                        let _ = self.restore_pascal_userd_bar1();
                    }
                    self.pci = core::ptr::null_mut();
                    if self.pascal_userd_bar1.is_none() {
                        self.gpu_id = 0;
                    }
                    return Err(-12);
                };
                self.runlist_bufs[rl][b] = addr;
            }
        }
        let main_sz = if main_ctx_size != 0 {
            main_ctx_size
        } else {
            0x18_0000
        };
        self.gr_ctx_sizes[0] = ContextBuffer {
            size: main_sz,
            alignment: 0x1000,
        };
        self.gr_ctx_sizes[1] = ContextBuffer {
            size: 0x1000,
            alignment: 0x1000,
        };
        self.gr_ctx_count = 2;
        self.gr_ctx_vram = 0;
        self.bundle_cb_phys = 0;
        self.pagepool_phys = 0;
        self.attrib_cb_phys = 0;
        if let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) {
            self.pramin_zero(ctx_vram, main_sz);
            self.gr_ctx_vram = ctx_vram;
        }
        self.active = true;
        Ok(())
    }

    /// Configures MIG hardware capability based on GPU architecture family:
    /// Ampere (`GA100`+), Hopper (`GH100`), Blackwell (`GB100`+) support MIG;
    /// Volta (`GV100`), Maxwell, Pascal remain hardware-faithfully disabled.
    #[allow(dead_code)]
    pub fn configure_mig_for_arch(&mut self, family: ArchFamily) {
        let supported = matches!(
            family,
            ArchFamily::Ampere
                | ArchFamily::Hopper
                | ArchFamily::Blackwell1
                | ArchFamily::Blackwell2
                | ArchFamily::Rubin
        );
        self.mig_mgr.hw_supported = supported;
        self.mig_mgr.static_info_ready = supported;
    }

    #[allow(dead_code)]
    pub fn mig_set_mode(&mut self, enable: bool) -> NvStatus {
        match self.mig_mgr.set_mig_mode(enable) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    #[allow(dead_code)]
    pub fn mig_create_gpu_instance(
        &mut self,
        swizzle_id: u32,
        profile: MigGiProfile,
    ) -> Result<MigGpuInstance, NvStatus> {
        self.mig_mgr
            .create_gpu_instance(swizzle_id, profile)
            .map_err(NvStatus)
    }

    #[allow(dead_code)]
    pub fn mig_create_compute_instance(
        &mut self,
        gi_swizzle_id: u32,
        gpc_count: u8,
    ) -> Result<MigComputeInstance, NvStatus> {
        self.mig_mgr
            .create_compute_instance(gi_swizzle_id, gpc_count)
            .map_err(NvStatus)
    }

    #[allow(dead_code)]
    pub fn mig_get_partition(&self, swizzle_id: u32) -> Result<MigGpuInstance, NvStatus> {
        self.mig_mgr
            .get_partition_by_swizzle_id(swizzle_id)
            .map_err(NvStatus)
    }

    /// Dynamic PMU thermal/fan/power/P-state control loop tick:
    /// reads `NV_THERM_TEMP1_SENSOR_TSENSE(0)` (`0x20460`, else `0x20400`),
    /// evaluates `ThermalPolicyState`,
    /// updates `FanPolicyState` PWM curve, and steps `ClockPerfTable` P-state when throttling.
    ///
    /// Matches stock `_nv059303rm`/`_nv059099rm`: when neither sensor returns a valid
    /// reading, leaves thermal throttle, fan PWM, and P-state unchanged and returns `None` (#1469).
    #[inline(never)]
    pub fn pmu_control_tick(&mut self) -> Option<(NvTemp, ThermalThrottleLevel, u8)> {
        let raw = self.rd32(u64::from(NV_THERM_TEMP1_SENSOR_TSENSE_BASE));
        let temp = NvTemp::from_control_sensors(raw, self.rd32(0x2_0400))?;
        let level = self.thermal_policy.evaluate(temp);
        self.last_throttle = level;
        let pct = self.fan_policy.curve_pct(
            temp,
            NvTemp::from_celsius(40),
            self.thermal_policy.target_temp,
        );
        self.fan_policy.current_pct = pct;
        let target_pstate = match level {
            ThermalThrottleLevel::Nominal => 0,
            ThermalThrottleLevel::AcousticCap | ThermalThrottleLevel::HardwareSlowdown => 2,
            ThermalThrottleLevel::EmergencyShutdown => 8,
        };
        let _ = self.clock_perf.set_pstate(target_pstate);
        Some((temp, level, pct))
    }

    /// `_nv058605rm` (`0x20802609`): serialize 0x38-byte power policy status.
    #[inline(never)]
    pub fn pmu_get_power_status(&self, out: &mut [u8; 0x38]) -> NvStatus {
        match self.power_policy.serialize_status_0x38(out) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058606rm` (`0x20802620`): apply 0x38-byte power policy control and latch 16B PMU RPC.
    #[inline(never)]
    pub fn pmu_apply_power_control(&mut self, inp: &[u8; 0x38]) -> NvStatus {
        match self.power_policy.apply_control_0x38(inp) {
            Ok(rpc) => {
                self.last_pmu_rpc = rpc;
                NvStatus::OK
            }
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058570rm` (`0x20802608`): return fan cooler control mode (`0=Auto, 1=Manual, 2=Unsupported`).
    pub const fn pmu_get_fan_mode(&self) -> u8 {
        self.fan_policy.mode as u8
    }

    /// `_nv058684rm` (`0x20802607`): validate single clock domain bit.
    pub const fn pmu_validate_clock_domain(&self, domain_bit: u32) -> NvStatus {
        match self.clock_perf.validate_single_domain(domain_bit) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058506rm` (`0x20802069`): read perf counter by index (`0..5`).
    #[allow(dead_code)]
    pub const fn pmu_get_perf_counter(&self, index: u32) -> Result<u32, NvStatus> {
        match self.clock_perf.get_perf_counter(index) {
            Ok(v) => Ok(v),
            Err(code) => Err(NvStatus(code)),
        }
    }

    /// Clears GV100 PGRAPH HWW and SM/GPC/FECS ECC exception status registers via
    /// the shared stock-580.196.07 sequence (`gv100_irq_service::clear_pgraph_exceptions_into`)
    /// so `NV_PGRAPH_INTR` bit 21 (`0x200000`) deasserts and FECS can preempt cleanly.
    ///
    /// When `follow_up` is provided, any fatal exception captured for a DIFFERENT faulting
    /// context (`inst_ptr != skip_inst_ptr`) is recorded into `follow_up` before clearing so
    /// recovering one channel never silently swallows another channel's pending Xid 13.
    /// When `force_all` is `false`, clears ONLY the exception sources asserted in the
    /// strict `PGRAPH_EXCEPTION` snapshot so concurrent contexts on shared GR0 never have
    /// newly raised warp ESRs erased by unconditional broadcast clears.
    #[inline(never)]
    pub fn rc_clear_pgraph_exceptions_into(
        &mut self,
        force_all: bool,
        skip_inst_ptr: u64,
        mut follow_up: Option<&mut FatalFaultBatch>,
    ) -> PgraphClearStatus {
        if !self.active || self.pci.is_null() {
            return PgraphClearStatus::IoError;
        }
        if let Some(batch) = follow_up.as_deref_mut() {
            batch.set_gpu_id(self.gpu_id);
        }
        let mut ok = true;
        let mut capture_refused = false;
        if follow_up.is_none() {
            let mut summary = PgraphExceptionSummary::default();
            ok = clear_pgraph_exceptions_into(self, force_all, &mut summary).is_ok();
        } else if follow_up.as_deref_mut().is_some_and(|b| b.can_accept()) {
            // Strict-capture PGRAPH exception sweep: separate capture failures
            // (incomplete snapshot -> refuse destructive reset) from cleanup write
            // failures (snapshot complete -> keep GR0 reset gate available).
            let mut summary = PgraphExceptionSummary::default();
            match clear_pgraph_exceptions_capturing(self, force_all, &mut summary) {
                Ok(()) => {
                    if let Some(batch) = follow_up.as_deref_mut() {
                        batch.record_distinct(summary, skip_inst_ptr);
                    }
                }
                Err(PgraphClearPhaseError::CaptureFailed(_)) => {
                    capture_refused = true;
                    ok = false;
                }
                Err(PgraphClearPhaseError::CleanupFailed(_)) => {
                    if let Some(batch) = follow_up.as_deref_mut() {
                        batch.record_distinct(summary, skip_inst_ptr);
                    }
                    ok = false;
                }
            }
        } else {
            capture_refused = true;
            ok = false;
        }
        // Acknowledge PGRAPH_INTR and ensure PGRAPH_FIFO is enabled.
        let mut intr_cleared = false;
        for _ in 0..16 {
            let Ok(gr_intr) = self.pci_read32_checked(0x40_0100) else {
                ok = false;
                break;
            };
            if gr_intr == 0 {
                intr_cleared = true;
                break;
            }
            if gr_intr == u32::MAX {
                ok = false;
                break;
            }
            let mut ack_mask = gr_intr;
            if (gr_intr & 0x0020_0000) != 0 {
                if capture_refused || !follow_up.as_deref_mut().is_none_or(|b| b.can_accept()) {
                    ack_mask &= !0x0020_0000;
                    capture_refused = true;
                    ok = false;
                } else if follow_up.is_some() {
                    let mut iter_summary = PgraphExceptionSummary::default();
                    match clear_pgraph_exceptions_capturing(self, false, &mut iter_summary) {
                        Ok(()) => {
                            if let Some(batch) = follow_up.as_deref_mut() {
                                batch.record_distinct(iter_summary, skip_inst_ptr);
                            }
                        }
                        Err(PgraphClearPhaseError::CaptureFailed(_)) => {
                            ack_mask &= !0x0020_0000;
                            capture_refused = true;
                            ok = false;
                        }
                        Err(PgraphClearPhaseError::CleanupFailed(_)) => {
                            if let Some(batch) = follow_up.as_deref_mut() {
                                batch.record_distinct(iter_summary, skip_inst_ptr);
                            }
                            ack_mask &= !0x0020_0000;
                            ok = false;
                        }
                    }
                } else {
                    let mut iter_summary = PgraphExceptionSummary::default();
                    if clear_pgraph_exceptions_into(self, false, &mut iter_summary).is_err() {
                        ack_mask &= !0x0020_0000;
                        ok = false;
                    }
                }
            }
            if ack_mask == 0 {
                break;
            }
            if self.pci_write32_checked(0x40_0100, ack_mask).is_err() {
                ok = false;
                break;
            }
            match self.pci_read32_checked(0x40_0500) {
                Ok(ctl) if ctl != u32::MAX && (ctl & 1) == 0 => {
                    if self.pci_write32_checked(0x40_0500, ctl | 1).is_err() {
                        ok = false;
                        break;
                    }
                }
                Ok(u32::MAX) | Err(_) => {
                    ok = false;
                    break;
                }
                Ok(_) => {}
            }
        }
        let bus_ok = self.flush_bus_checked().is_ok();
        if capture_refused {
            PgraphClearStatus::CaptureRefused
        } else if bus_ok && ok && intr_cleared {
            PgraphClearStatus::Cleared
        } else {
            PgraphClearStatus::IoError
        }
    }

    #[inline(never)]
    pub fn rc_clear_pgraph_exceptions(&mut self) -> bool {
        self.rc_clear_pgraph_exceptions_into(true, 0, None) == PgraphClearStatus::Cleared
    }

    /// Clears post-fault PFIFO/PGRAPH (and, when `cancel_mmu_faults` is true, HUB MMU)
    /// exception interrupts, resets stuck PGRAPH ctxsw state (only when `allow_gr0_reset`
    /// is true, `is_faulting_context` confirms the resident context belongs to the faulting
    /// TSG, and no uncaptured fatal exception is pending), preempts `runlist`, and
    /// drains PGRAPH back to idle. Does NOT rearm the Linux IRQ handle; the caller
    /// rearms after dropping `&mut LiveEngine`. Any distinct fatal PGRAPH exception
    /// encountered before clearing is recorded into `follow_up`.
    /// Returns `(gr_status_0x400700, fecs_ctx_0x409b00, eng_status_0x2640, gr_reset_in_flight)`.
    #[inline(never)]
    pub fn rc_clear_engine_faults(
        &mut self,
        runlist: u32,
        cancel_mmu_faults: bool,
        allow_gr0_reset: bool,
        skip_inst_ptr: u64,
        is_faulting_context: &dyn Fn(u64) -> bool,
        mut follow_up: Option<&mut FatalFaultBatch>,
    ) -> (u32, u32, u32, bool) {
        const ERR_EBUSY: i32 = -16;
        const ERR_EINPROGRESS: i32 = -115;
        if !self.active || self.pci.is_null() {
            return (0, 0, 0, false);
        }
        let mut gr_reset_in_flight = is_gr_reset_in_flight(self.pci);
        let rl_bit = 1u32 << (runlist & 31);
        // 1. Disable scheduling on the faulting runlist (`0x2630`).
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched == u32::MAX {
            return (u32::MAX, u32::MAX, u32::MAX, gr_reset_in_flight);
        }
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);

        // 2. For MMU-fault recovery (`cancel_mmu_faults == true`), cancel any remaining
        //    stalled replayable faults if HUB fault bit (bit 9) is asserted, and clear
        //    `NV_PFB_PRI_MMU_FAULT_STATUS` (`0x100e60` bit 31 = VALID_CLEAR). For pure
        //    PGRAPH exceptions (Xid 13), skip global replay cancellation so unrelated
        //    workloads' pending replayable MMU faults are not cancelled.
        if cancel_mmu_faults {
            let pmc0 = self.rd32(0x100);
            if pmc0 != u32::MAX && (pmc0 & 0x200) != 0 {
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x00ff_0000) != 0 {
                        break;
                    }
                }
                self.wr32(0x10_0cb8, 0);
                self.wr32(0x10_0cec, 0);
                // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
                self.wr32(0x10_0cbc, 0x8000_00e3);
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x8000) != 0 {
                        break;
                    }
                }
            }
            let fstat = self.rd32(0x10_0e60);
            if fstat != 0 && fstat != u32::MAX {
                self.wr32(0x10_0e60, 0x8000_0000);
            }
        }
        let pre_clear = if gr_reset_in_flight {
            PgraphClearStatus::IoError
        } else {
            self.rc_clear_pgraph_exceptions_into(
                allow_gr0_reset,
                skip_inst_ptr,
                follow_up.as_deref_mut(),
            )
        };

        // 3. Isolate the faulted engine in PFIFO (`_nv028316rm` -> `_nv028297rm`):
        //    mask `NV_PFIFO_INTR_EN_0` bit 28 (`0x2140`), trigger `0x2a30 + eng*4 = 0x100`,
        //    poll & W1C `0x259c`, then restore `0x2140`.
        let eng_reg = 0x2a30u64 + u64::from(runlist & 31) * 4;
        let saved_intr_en = self.rd32(0x2140);
        if saved_intr_en == u32::MAX {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                let clear = rl_bit & !self.hbm_sched_held();
                self.wr32(SCHED_DISABLE_REG, cur_sched & !clear);
            }
            return (u32::MAX, u32::MAX, u32::MAX, gr_reset_in_flight);
        }
        self.wr32(0x2140, saved_intr_en & 0xefff_ffff);
        self.wr32(eng_reg, 0x100);
        for _ in 0..10_000 {
            let fault_id = self.rd32(0x259c);
            if fault_id == u32::MAX {
                break;
            }
            if fault_id != 0 {
                self.wr32(0x259c, fault_id);
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        self.wr32(0x2140, saved_intr_en);

        // 4. Exact 580.178.04 `_nv033167rm` (`grHaltAndReset`): if PGRAPH is still busy
        //    or stuck on a faulted context — and no unrelated TSG occupies shared GR0 and
        //    no uncaptured fatal exception is waiting for queue capacity — reset GR0 via
        //    `NV_PMC_ENABLE` bit 12 + re-run GR StateLoad (`_nv033298rm`) + PMU ACR
        //    FECS/GPCCS bootstrap (`_nv033633rm`) on the live runtime bring-up thread.
        //    Fall back to FECS ctxsw pulse ONLY when the runtime does not still own GR0
        //    (i.e. not `-EBUSY` / `-EINPROGRESS`).
        //    Skip FECS reads entirely while `gr_reset_in_flight` is true, and use a checked
        //    read so a transport error is never misread as an empty context.
        let maybe_fecs_ctx = if !gr_reset_in_flight
            && allow_gr0_reset
            && pre_clear != PgraphClearStatus::CaptureRefused
        {
            self.pci_read32_checked(0x40_9b00).ok()
        } else {
            None
        };
        if let Some(fecs_ctx) = maybe_fecs_ctx
            && nv_rs_core::gpu::gr_golden::rc_may_reset_gr(fecs_ctx, is_faulting_context)
            && (self.rd32(0x40_0700) != 0
                || (fecs_ctx & 0x8000_0000) != 0
                || (self.rd32(0x2640) & 0x8000_0000) != 0)
        {
            let reset_rc = unsafe { nv_rs_runtime_request_gr_reset(self.pci) };
            if reset_rc == ERR_EBUSY || reset_rc == ERR_EINPROGRESS {
                gr_reset_in_flight = true;
            } else {
                if reset_rc != 0 {
                    for clk_reg in [0x40_988cu64, 0x41_a88c, 0x40_8a14] {
                        let v = self.rd32(clk_reg);
                        self.wr32(clk_reg, v | 0x10);
                        let _ = self.rd32(clk_reg);
                    }
                    self.wr32(0x40_9614, 0x70);
                    unsafe { nv_rs_os_busy_us(10) };
                    let _ = self.rd32(0x40_9614);
                    self.wr32(0x40_9614, 0x770);
                    unsafe { nv_rs_os_busy_us(10) };
                    let _ = self.rd32(0x40_9614);
                    for clk_reg in [0x40_988cu64, 0x41_a88c, 0x40_8a14] {
                        let v = self.rd32(clk_reg);
                        self.wr32(clk_reg, v & !0x10);
                        let _ = self.rd32(clk_reg);
                    }
                }
                let post_clear =
                    self.rc_clear_pgraph_exceptions_into(true, skip_inst_ptr, follow_up);
                if post_clear != PgraphClearStatus::CaptureRefused {
                    let cur_ctx = self.rd32(0x40_9b00);
                    self.wr32(0x40_9b00, cur_ctx & 0x7fff_ffff);
                }
            }
        }

        // 5. Clear PFIFO engine fault state (`_nv028142rm`: `0x2a30 + eng*4 = 0`;
        //    `_nv028126rm` / `_nv028124rm`: `0x262c = 1 << runlist`), clear
        //    `NV_PFB_PRI_MMU_FAULT_STATUS` (`0x100e60`, when `cancel_mmu_faults`), and
        //    invalidate MMU TLB. Keep Linux IRQ quiesced until recovery finishes.
        self.wr32(eng_reg, 0);
        self.wr32(0x262c, rl_bit);
        self.wr32(MMU_INVALIDATE_PDB_REG, 0);
        self.wr32(MMU_INVALIDATE_UPPER_REG, 0);
        if cancel_mmu_faults {
            if self.rd32(0x10_0e60) != 0 {
                self.wr32(0x10_0e60, 0x8000_0000);
            }
            // Global HUB + GPC TLB invalidate + REPLAY_START_ACK_ALL so replayable faults
            // are un-cancelled and all TLB entries are flushed.
            self.wr32(MMU_INVALIDATE_REG, 0x8000_00d3);
            for _ in 0..10_000 {
                let v = self.rd32(MMU_INVALIDATE_REG);
                if v == u32::MAX || v & 0x8000_0000 == 0 {
                    break;
                }
            }
        }
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c3);
        for _ in 0..10_000 {
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
                break;
            }
        }
        self.flush_bus();

        // 6. Preempt the runlist (`0x2638`, skipped while runtime owns GR0 reset) and
        //    re-enable scheduling (`0x2630`).
        if !gr_reset_in_flight {
            self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
            for _ in 0..50_000 {
                let v = self.rd32(RUNLIST_PREEMPT_REG);
                if v == u32::MAX || (v & rl_bit) == 0 {
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
        }
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched != u32::MAX {
            let clear = rl_bit & !self.hbm_sched_held();
            self.wr32(SCHED_DISABLE_REG, sched & !clear);
        }

        // 7. Acknowledge PFIFO runlist and top-level PFIFO interrupts.
        let rl_evt = self.rd32(0x2a00);
        if rl_evt != 0 && rl_evt != u32::MAX {
            self.wr32(0x2a00, rl_evt);
        }
        let fifo = self.rd32(0x2100);
        if fifo != u32::MAX {
            if (fifo & 1) != 0 {
                let _ = self.rd32(0x252c);
            }
            let fifo_w1c = fifo & !0x4000_0000;
            if fifo_w1c != 0 {
                self.wr32(0x2100, fifo_w1c);
            }
        }
        self.flush_bus();
        if gr_reset_in_flight {
            (u32::MAX, u32::MAX, self.rd32(0x2640), true)
        } else {
            let _ = nv_rs_core::gpu::gr_golden::wait_gr_idle(self);
            (
                self.rd32(0x40_0700),
                self.rd32(0x40_9b00),
                self.rd32(0x2640),
                false,
            )
        }
    }

    /// Services pending PFIFO runlist events (`0x2a00`, `_nv028258rm`) and PGRAPH
    /// interrupts/SW methods (`0x400100`, `_nv032696rm` -> `_nv031677rm`:
    /// `0x023c` `_nv033593rm`, `0x0238` `_nv033606rm`, `0x0250` `_nv033585rm`).
    #[inline(never)]
    pub fn service_interrupts(&mut self) {
        if !self.active || self.pci.is_null() {
            return;
        }
        let fifo = self.rd32(0x2100);
        if fifo == u32::MAX {
            return;
        }
        if (fifo & 0x4000_0000) != 0 {
            let rl_evt = self.rd32(0x2a00);
            if rl_evt != 0 && rl_evt != u32::MAX {
                self.wr32(0x2a00, rl_evt);
            }
        }
        if (fifo & !0x4000_0000) != 0 {
            self.clear_pfifo_pbdma_intrs();
        }
        for _ in 0..64 {
            // A successful BAR read can still return a PRI error word.
            let Some(gr_intr) = self.read_pri_register(0x40_0100).filter(|&value| value != 0) else {
                break;
            };
            if (gr_intr & 0x10) != 0 {
                let trap_addr = self.rd32(0x40_0704);
                let trap_data = self.rd32(0x40_0708);
                let method = trap_addr & 0x3ffc;
                let ctl = self.rd32(0x40_0500);
                self.wr32(0x40_0500, ctl | 0x1_0000);
                match method {
                    // NVC3C0_SET_RESERVED_SW_METHOD07 (`_nv033593rm`, slot +0xb70)
                    0x023c => match trap_data & 3 {
                        1 => {
                            let v = self.rd32(0x40_7024);
                            self.wr32(0x40_7024, v & !0x0200_0000);
                        }
                        2 => {
                            let v = self.rd32(0x40_7024);
                            self.wr32(0x40_7024, v | 0x0200_0000);
                        }
                        _ => {}
                    },
                    // NVC3C0_SET_RESERVED_SW_METHOD06 (`_nv033606rm`, slot +0xb60)
                    0x0238 => {
                        let mut v = self.rd32(0x41_9bf0);
                        if (trap_data & 2) != 0 {
                            v |= 0x20;
                        } else {
                            v &= !0x20;
                        }
                        if (trap_data & 4) != 0 {
                            v |= 0x400;
                        } else {
                            v &= !0x400;
                        }
                        self.wr32(0x41_9bf0, v);
                    }
                    // NVC3C0_SET_RESERVED_SW_METHOD12 (`_nv033585rm`, slot +0xb78)
                    0x0250 => {
                        let v = self.rd32(0x41_9bf0);
                        let next = if (trap_data & 1) != 0 {
                            v | 0x1000_0000
                        } else {
                            v & !0x1000_0000
                        };
                        self.wr32(0x41_9bf0, next);
                    }
                    _ => {}
                }
                self.wr32(0x40_0100, 0x10);
            }
            let mut ack_mask = gr_intr & !0x10;
            if (gr_intr & 0x0020_0000) != 0 {
                #[cfg(not(nv_rs_edu_guest))]
                let res_epoch = if self.gpu_id != 0 {
                    unsafe { nv_rs_rmapi_pgraph_rc_reserve_slot(self.gpu_id, true) }
                } else {
                    0
                };
                #[cfg(not(nv_rs_edu_guest))]
                let has_capacity = self.gpu_id == 0 || res_epoch != 0;
                #[cfg(nv_rs_edu_guest)]
                let has_capacity = true;
                if !has_capacity {
                    ack_mask &= !0x0020_0000;
                } else {
                    let mut summary = PgraphExceptionSummary::default();
                    let clear_res = clear_pgraph_exceptions_into(self, false, &mut summary);
                    #[cfg(not(nv_rs_edu_guest))]
                    if let Some(xid) = summary.fatal_xid_code() {
                        unsafe {
                            nv_rs_rmapi_schedule_pgraph_rc_fault(
                                self.gpu_id,
                                self.runtime_gen,
                                summary.faulting_inst_ptr().unwrap_or(0),
                                xid,
                                summary.exception,
                                summary.gpc_detail,
                                summary.warp_esr,
                                res_epoch,
                            );
                        }
                    } else if res_epoch != 0 {
                        unsafe { nv_rs_rmapi_pgraph_rc_release_slots(self.gpu_id, res_epoch, 1) };
                    }
                    if clear_res.is_err() {
                        ack_mask &= !0x0020_0000;
                    }
                }
            }
            if ack_mask != 0 {
                self.wr32(0x40_0100, ack_mask);
            } else if (gr_intr & 0x10) == 0 {
                break;
            }
            let ctl = self.rd32(0x40_0500);
            if (ctl & 1) == 0 {
                self.wr32(0x40_0500, ctl | 1);
            }
        }
    }
}

impl nv_rs_core::gpu::gr_golden::Io for LiveEngine {
    fn read32(&mut self, offset: u32) -> u32 {
        self.pci_read32_checked(u64::from(offset))
            .unwrap_or(u32::MAX)
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.wr32(u64::from(offset), value);
    }
    fn delay_us(&mut self, microseconds: u32) {
        unsafe { nv_rs_os_busy_us(microseconds) };
    }
}

impl RegisterIo for LiveEngine {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.pci_read32_checked(u64::from(offset))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.pci_write32_checked(u64::from(offset), value)
    }
}

#[inline]
fn runlist_wait_loop(
    mut read_eng_rl: impl FnMut() -> Result<u32, NvStatus>,
    mut delay_1us: impl FnMut(),
) -> Result<(), NvStatus> {
    for _ in 0..50_000 {
        let v = read_eng_rl()?;
        if v == u32::MAX {
            break;
        }
        if (v & (1 << 20)) == 0 {
            return Ok(());
        }
        delay_1us();
    }
    Err(status::TIMEOUT)
}

#[inline]
fn preempt_wait_loop(
    timeout_us: Option<u32>,
    mut read_preempt: impl FnMut() -> u32,
    mut delay_1us: impl FnMut(),
) -> NvStatus {
    let budget = timeout_us.unwrap_or(50_000);
    let mut elapsed = 0u32;
    loop {
        let v = read_preempt();
        if v == u32::MAX {
            return NvStatus(0x65);
        }
        if (v & (1 << 20)) == 0 {
            return status::OK;
        }
        if elapsed >= budget {
            return NvStatus(0x65);
        }
        delay_1us();
        elapsed += 1;
    }
}

impl LiveEngine {
    /// Writes one 64-bit BAR2 PTE for `va`, returning `Ok(false)` when written through BAR2
    /// or `Ok(true)` when written through PRAMIN over BAR0 (when `allow_pramin_fallback` is
    /// set and BAR2 CPU mapping has already been torn down during deferred retirement).
    #[inline(never)]
    fn bar2_write_pte(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
        va: u64,
        pte: u64,
        allow_pramin_fallback: bool,
    ) -> Result<bool, NvStatus> {
        let at = plan
            .entry_offset(va)
            .map_err(nv_rs_core::mmu::bar2_setup::status)?;
        if crate::bar2_io::write32(self.pci, at, pte as u32).is_ok()
            && crate::bar2_io::write32(self.pci, at + 4, (pte >> 32) as u32).is_ok()
        {
            return Ok(false);
        }
        if allow_pramin_fallback {
            let phys = plan
                .entry_vram_phys(va)
                .map_err(nv_rs_core::mmu::bar2_setup::status)?;
            self.pramin_write64_checked(phys, pte)
                .map_err(|(st, _)| st)?;
            return Ok(true);
        }
        Err(NvStatus(0xffff))
    }

    /// Flushes BAR2 PTE updates and invalidates GV100's BAR2 HUB TLB (`_nv040843rm`:
    /// `INVALIDATE_BAR = 0x8000_0005` on `plan.page_directory()`).
    ///
    /// When `pramin_only` is `false`, performs the BAR2 flush-page read before the BAR0 FB flush
    /// and HUB TLB invalidate. When `pramin_only` is `true` (deferred retirement after outer
    /// BAR2 unmap), flushes and invalidates purely through BAR0 so cleanup completes even when
    /// BAR2 CPU mapping is no longer present.
    #[inline(never)]
    fn bar2_flush_and_invalidate_inner(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
        pramin_only: bool,
    ) -> Result<(), NvStatus> {
        if !pramin_only {
            if let Some(flush_va) = plan.flush_pointer_va() {
                let _ = crate::bar2_io::read32(self.pci, flush_va as u32)?;
            }
        }
        self.flush_gv100_bar1_bus_checked()?;
        self.wait_gv100_mmu(0x00ff_0000)?;
        let root = plan.page_directory();
        self.pci_write32_checked(0x10_0cb8, ((root >> 12) as u32) << 4)?;
        self.pci_write32_checked(0x10_0cec, ((root >> 40) as u32) & 0xf_ffff)?;
        self.pci_write32_checked(0x10_0cbc, 0x8000_0005)?;
        self.wait_gv100_mmu(0x8000)?;
        self.flush_gv100_bar1_bus_checked()
    }

    #[inline(never)]
    fn bar2_flush_and_invalidate(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
    ) -> Result<(), NvStatus> {
        self.bar2_flush_and_invalidate_inner(plan, false)
    }

    #[inline(never)]
    fn bar2_map_method_buf_pages(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
        va: u64,
        vram: u64,
        bytes: u32,
    ) -> Result<(), NvStatus> {
        let pages = bytes / 0x1000;
        let mut p = 0u32;
        while p < pages {
            let off = u64::from(p) * 0x1000;
            let pte = nv_rs_core::mmu::bar2_setup::page_entry(vram + off)
                .map_err(nv_rs_core::mmu::bar2_setup::status)?;
            self.bar2_write_pte(plan, va + off, pte, false)?;
            p += 1;
        }
        Ok(())
    }

    /// Sparsifies all PTEs for one method-buffer slot. Returns `(all_ok, used_pramin)`.
    #[inline(never)]
    fn bar2_unmap_method_buf_pages(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
        va: u64,
        bytes: u32,
    ) -> (bool, bool) {
        let pages = bytes / 0x1000;
        let mut p = 0u32;
        let mut all_ok = true;
        let mut used_pramin = false;
        while p < pages {
            match self.bar2_write_pte(
                plan,
                va + u64::from(p) * 0x1000,
                nv_rs_core::mmu::bar2_setup::SPARSE_PTE,
                true,
            ) {
                Ok(pramin) => used_pramin |= pramin,
                Err(_) => all_ok = false,
            }
            p += 1;
        }
        (all_ok, used_pramin)
    }

    fn has_live_or_pending_method_bufs(&self) -> bool {
        self.method_bufs
            .as_slice()
            .iter()
            .any(|s| s.in_use || s.unmap_pending || s.inv_pending)
    }

    fn flush_pending_method_buf_invalidations(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
        allow_pramin_flush: bool,
    ) -> bool {
        let any_inv = self.method_bufs.as_slice().iter().any(|s| s.inv_pending);
        if !any_inv {
            return true;
        }
        let ok = if allow_pramin_flush {
            self.bar2_flush_and_invalidate_inner(plan, false)
                .or_else(|_| self.bar2_flush_and_invalidate_inner(plan, true))
                .is_ok()
        } else {
            self.bar2_flush_and_invalidate_inner(plan, false).is_ok()
        };
        if ok {
            for slot in self.method_bufs.as_mut_slice().iter_mut() {
                if slot.inv_pending {
                    slot.inv_pending = false;
                    slot.in_use = false;
                    slot.group = 0;
                }
            }
            true
        } else {
            false
        }
    }

    #[inline(never)]
    fn rollback_method_buf_slot(&mut self, plan: &nv_rs_core::mmu::bar2_setup::Plan, idx: usize) {
        let va = {
            let Some(slot) = self.method_bufs.as_mut_slice().get_mut(idx) else {
                return;
            };
            slot.unmap_pending = true;
            slot.inv_pending = false;
            slot.in_use = true;
            slot.va
        };
        let bytes = self.method_buf_bytes;
        let (all_ok, _) = self.bar2_unmap_method_buf_pages(plan, va, bytes);
        if all_ok {
            if let Some(slot) = self.method_bufs.as_mut_slice().get_mut(idx) {
                slot.unmap_pending = false;
                slot.inv_pending = true;
            }
        }
    }

    /// Retries PTE sparsification for all slots already marked `unmap_pending`, leaving live
    /// slots untouched. Returns `(any_bar2_write, any_pramin_write)`.
    #[inline(never)]
    fn unmap_pending_method_buf_slots(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
    ) -> (bool, bool) {
        let bytes = self.method_buf_bytes;
        let len = self.method_bufs.len();
        let mut any_bar2_write = false;
        let mut any_pramin_write = false;
        for idx in 0..len {
            let (needs_unmap, va) = {
                let slot = &self.method_bufs.as_slice()[idx];
                (slot.unmap_pending, slot.va)
            };
            if needs_unmap {
                let (all_ok, pramin) = self.bar2_unmap_method_buf_pages(plan, va, bytes);
                if pramin {
                    any_pramin_write = true;
                } else {
                    any_bar2_write = true;
                }
                if all_ok {
                    let slot = &mut self.method_bufs.as_mut_slice()[idx];
                    slot.unmap_pending = false;
                    slot.inv_pending = true;
                }
            }
        }
        (any_bar2_write, any_pramin_write)
    }

    /// Allocates or recycles one `method_buf_bytes` (16 KiB on GV100) VRAM fault method buffer
    /// and writes its hidden-BAR2 PTEs without issuing the BAR2 flush/TLB invalidate yet.
    ///
    /// Recovery ownership (`self.method_bufs[idx]` with `unmap_pending = true`) is reserved
    /// BEFORE writing any hardware PTE so a partial map or rollback failure can never leave
    /// an untracked live translation or reuse its VA/VRAM backing.
    #[inline(never)]
    fn alloc_bar2_method_buf_slot(
        &mut self,
        plan: &nv_rs_core::mmu::bar2_setup::Plan,
        group: u32,
    ) -> Result<usize, NvStatus> {
        let bytes = self.method_buf_bytes;
        let bytes_u64 = u64::from(bytes);
        if bytes < 0x1000 || (bytes & 0xfff) != 0 {
            return Err(status::INVALID_STATE);
        }
        // Retry any deferred rollback/unmap cleanup from earlier I/O failures so recovered
        // BAR2 slots become reusable before falling through to new hidden-BAR2 allocation.
        if self
            .method_bufs
            .as_slice()
            .iter()
            .any(|s| s.unmap_pending || s.inv_pending)
        {
            let _ = self.unmap_pending_method_buf_slots(plan);
            let _ = self.flush_pending_method_buf_invalidations(plan, false);
        }
        let mut reuse_idx: Option<usize> = None;
        for (idx, slot) in self.method_bufs.as_slice().iter().enumerate() {
            if !slot.in_use && !slot.unmap_pending && !slot.inv_pending {
                reuse_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = reuse_idx {
            let (va, vram) = {
                let slot = &mut self.method_bufs.as_mut_slice()[idx];
                slot.group = group;
                slot.in_use = true;
                slot.unmap_pending = true;
                slot.inv_pending = false;
                (slot.va, slot.vram)
            };
            if let Err(err) = self
                .pramin_zero_checked(vram, bytes_u64)
                .and_then(|()| self.flush_bus_checked())
            {
                let slot = &mut self.method_bufs.as_mut_slice()[idx];
                slot.in_use = false;
                slot.unmap_pending = false;
                slot.group = 0;
                return Err(err);
            }
            if let Err(err) = self.bar2_map_method_buf_pages(plan, va, vram, bytes) {
                self.rollback_method_buf_slot(plan, idx);
                let _ = self.flush_pending_method_buf_invalidations(plan, false);
                return Err(err);
            }
            self.method_bufs.as_mut_slice()[idx].unmap_pending = false;
            return Ok(idx);
        }
        let hidden_base = plan.inputs().hidden_base;
        let hidden_limit = plan.inputs().hidden_limit;
        let va = self.bar2_hidden_next;
        if hidden_base == 0
            || hidden_limit < hidden_base
            || va < hidden_base
            || va
                .checked_add(bytes_u64 - 1)
                .is_none_or(|end| end > hidden_limit)
        {
            return Err(status::NO_MEMORY);
        }
        let saved_cursor = self.vram_cursor;
        let vram = self.alloc_vram(bytes_u64, 0x1000).ok_or(status::NO_MEMORY)?;
        let idx = self.method_bufs.len();
        if self
            .method_bufs
            .push(Bar2MethodBuf {
                group,
                va,
                vram,
                in_use: true,
                unmap_pending: true,
                inv_pending: false,
            })
            .is_none()
        {
            self.vram_cursor = saved_cursor;
            return Err(status::NO_MEMORY);
        }
        self.bar2_hidden_next = va + bytes_u64;
        if let Err(err) = self
            .pramin_zero_checked(vram, bytes_u64)
            .and_then(|()| self.flush_bus_checked())
        {
            // No PTEs were written yet: keep the already-recorded slot clean and reusable
            // without rewinding `bar2_hidden_next` or `vram_cursor`.
            let slot = &mut self.method_bufs.as_mut_slice()[idx];
            slot.in_use = false;
            slot.unmap_pending = false;
            slot.group = 0;
            return Err(err);
        }
        if let Err(err) = self.bar2_map_method_buf_pages(plan, va, vram, bytes) {
            self.rollback_method_buf_slot(plan, idx);
            let _ = self.flush_pending_method_buf_invalidations(plan, false);
            return Err(err);
        }
        self.method_bufs.as_mut_slice()[idx].unmap_pending = false;
        Ok(idx)
    }

    #[inline(never)]
    fn alloc_gv100_method_buffer_single(&mut self, group: u32) -> Option<u64> {
        let Some(plan) = self.bar2_plan else {
            let vram = self.alloc_vram(0x1000, 0x1000)?;
            self.pramin_zero(vram, 0x1000);
            return Some(vram);
        };
        let idx = self.alloc_bar2_method_buf_slot(&plan, group).ok()?;
        if self.bar2_flush_and_invalidate(&plan).is_err() {
            self.rollback_method_buf_slot(&plan, idx);
            let _ = self.flush_pending_method_buf_invalidations(&plan, false);
            return None;
        }
        Some(self.method_bufs.as_slice()[idx].va)
    }

    #[inline(never)]
    fn unmap_bar2_method_buffers(&mut self, group: Option<u32>) -> bool {
        let Some(plan) = self.bar2_plan else {
            return !self.has_live_or_pending_method_bufs();
        };
        for slot in self.method_bufs.as_mut_slice().iter_mut() {
            if slot.in_use && group.is_none_or(|target| slot.group == target) && !slot.inv_pending {
                slot.unmap_pending = true;
            }
        }
        let (any_bar2_write, any_pramin_write) = self.unmap_pending_method_buf_slots(&plan);
        let allow_pramin_flush = !any_bar2_write && (any_pramin_write || group.is_none());
        let inv_ok = self.flush_pending_method_buf_invalidations(&plan, allow_pramin_flush);
        if group.is_none() {
            inv_ok && !self.has_live_or_pending_method_bufs()
        } else {
            inv_ok
                && !self
                    .method_bufs
                    .as_slice()
                    .iter()
                    .any(|s| s.unmap_pending || s.inv_pending)
        }
    }
}

impl Engine for LiveEngine {
    fn present(&self, gpu: u32) -> bool {
        self.active && self.gpu_id == gpu
    }

    fn kernel_ids(&mut self, _gpu: u32) -> KernelIds {
        KernelIds {
            channel_blocks: 0,
            groups: 0,
            channels: self.num_channels,
        }
    }

    fn engine_runlist(&mut self, _gpu: u32, engine: u32) -> Option<u32> {
        // GV100 PTOP device-info table (BAR0 0x22700, verified on physical 0000:b3:00.0):
        // - Runlist 0: GR0 (0x01), CE0 (0x09), CE1 (0x0a)
        // - Runlist 1: NVDEC0 (0x13)
        // - Runlist 2: NVENC0 (0x1b)
        // - Runlist 3: SEC2 (0x26)
        // - Runlist 4: NVENC1 (0x1c)
        // - Runlist 5: NVENC2 (0x1d)
        // - Runlists 6..=12: CE2..CE8 (0x0b..=0x11)
        match engine {
            // Maxwell: CE2 (engine 11) is GRCE and shares runlist 0 with GR0.
            11 if matches!(self.arch_mode, EngineArchMode::Maxwell(_)) => Some(0),
            9..=17
                if matches!(
                    self.arch_mode,
                    EngineArchMode::Maxwell(chip) | EngineArchMode::Pascal(chip)
                        if legacy_fifo::copy_runlists_from_ptop(chip)
                ) =>
            {
                self.ptop_copy_runlists()?[(engine - 9) as usize].map(u32::from)
            }
            1 | 9 | 10 => Some(0),
            11..=17 => Some(engine - 5),
            0x13 => Some(1),
            0x1b => Some(2),
            0x26 => Some(3),
            0x1c => Some(4),
            0x1d => Some(5),
            _ => None,
        }
    }

    fn ramfc_policy(&mut self, _gpu: u32) -> RamfcPolicy {
        RamfcPolicy {
            flag_3f9: false,
            engine_mode_84c: Some(2),
            subdevice: 0,
        }
    }

    fn timestamp(&mut self, _gpu: u32) -> [u32; 2] {
        for _ in 0..8 {
            let hi1 = self.rd32(TIMER_HI_REG);
            let lo = self.rd32(TIMER_LO_REG);
            let hi2 = self.rd32(TIMER_HI_REG);
            if hi1 == hi2 {
                return [hi1, lo];
            }
        }
        [self.rd32(TIMER_HI_REG), self.rd32(TIMER_LO_REG)]
    }

    fn dummy_page(&mut self, _gpu: u32) -> Option<u64> {
        (self.dummy_page != 0).then_some(self.dummy_page)
    }

    fn default_page_dir(&mut self, _gpu: u32) -> Option<u64> {
        self.ensure_rm_default_pdb()
    }

    fn map_default_sysmem(
        &mut self,
        _gpu: u32,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        read_only: bool,
    ) -> NvStatus {
        self.map_rm_default_sysmem(va, os_token, start_page, page_count, read_only)
    }

    fn map_default_vram(
        &mut self,
        _gpu: u32,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        self.map_rm_default_vram(va, vram_phys, size, pte_kind)
    }

    fn unmap_default_vram(&mut self, _gpu: u32, va: u64, size: u64) {
        self.unmap_rm_default_vram(va, size);
    }

    fn unmap_default_vram_checked(
        &mut self,
        _gpu: u32,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        self.unmap_rm_default_vram_checked(va, size, restore_sparse)
    }

    fn prepare_space_map(&mut self, _gpu: u32, pdb_phys: u64, va: u64, size: u64) -> NvStatus {
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        let target_pdb = if pdb_phys != 0 {
            pdb_phys
        } else {
            if !self.active || self.pci.is_null() {
                return status::INVALID_STATE;
            }
            let Some(pdb) = self.ensure_rm_default_pdb() else {
                return status::NO_MEMORY;
            };
            pdb
        };
        self.begin_prepared_v2_tables(target_pdb, va, size)
    }

    fn finish_space_map(&mut self, _gpu: u32, pdb_phys: u64, commit: bool) {
        let target_pdb = if pdb_phys != 0 {
            pdb_phys
        } else {
            self.rm_default_pdb
        };
        if target_pdb != 0 {
            self.finish_prepared_v2_tables(target_pdb, commit);
        }
    }

    fn map_space_sysmem(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> NvStatus {
        self.map_sysmem_in_pdb(pdb_phys, va, os_token, start_page, page_count)
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_sysmem_with_flags(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        let target_pdb = if pdb_phys != 0 {
            pdb_phys
        } else {
            if !self.active || self.pci.is_null() {
                return status::INVALID_STATE;
            }
            let Some(pdb) = self.ensure_rm_default_pdb() else {
                return status::NO_MEMORY;
            };
            pdb
        };
        self.map_sysmem_in_pdb_full(
            target_pdb,
            va,
            os_token,
            start_page,
            page_count,
            pte_kind,
            read_only,
            volatile,
            restore_sparse,
        )
    }

    fn map_space_vram(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        self.map_vram_in_pdb(pdb_phys, va, vram_phys, size, pte_kind)
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_vram_with_flags(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !self.uses_mmu_v2() {
            return status::NOT_SUPPORTED;
        }
        let target_pdb = if pdb_phys != 0 {
            pdb_phys
        } else {
            if !self.active || self.pci.is_null() {
                return status::INVALID_STATE;
            }
            let Some(pdb) = self.ensure_rm_default_pdb() else {
                return status::NO_MEMORY;
            };
            pdb
        };
        self.map_vram_in_pdb_full(
            target_pdb,
            va,
            vram_phys,
            size,
            pte_kind,
            read_only,
            volatile,
            restore_sparse,
        )
    }

    fn unmap_space(&mut self, _gpu: u32, pdb_phys: u64, va: u64, size: u64) -> NvStatus {
        self.unmap_in_pdb(pdb_phys, va, size)
    }

    fn unmap_space_checked(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        _space_id: u64,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        self.unmap_in_pdb_checked(pdb_phys, va, size, restore_sparse)
    }

    fn clear_last_map_unconfirmed(&mut self, _gpu: u32) {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
    }

    fn take_last_map_unconfirmed(&mut self, _gpu: u32) -> bool {
        let was = self.last_map_unconfirmed;
        self.last_map_unconfirmed = false;
        was
    }

    fn take_last_map_touched_ptes(&mut self, _gpu: u32) -> bool {
        let was = self.last_map_touched_ptes;
        self.last_map_touched_ptes = false;
        was
    }

    fn last_map_unconfirmed(&self) -> bool {
        self.last_map_unconfirmed
    }

    fn method_buffers_alloc(
        &mut self,
        _gpu: u32,
        group: u32,
    ) -> Result<[u64; RUNQUEUES], NvStatus> {
        if let Some(plan) = self.bar2_plan {
            let s0 = self.alloc_bar2_method_buf_slot(&plan, group)?;
            let s1 = match self.alloc_bar2_method_buf_slot(&plan, group) {
                Ok(s) => s,
                Err(err) => {
                    self.rollback_method_buf_slot(&plan, s0);
                    let _ = self.flush_pending_method_buf_invalidations(&plan, false);
                    return Err(err);
                }
            };
            if let Err(err) = self.bar2_flush_and_invalidate(&plan) {
                self.rollback_method_buf_slot(&plan, s1);
                self.rollback_method_buf_slot(&plan, s0);
                let _ = self.flush_pending_method_buf_invalidations(&plan, false);
                return Err(err);
            }
            let slice = self.method_bufs.as_slice();
            return Ok([slice[s0].va, slice[s1].va]);
        }
        let b0 = self.alloc_block().ok_or(status::NO_MEMORY)?;
        let Some(b1) = self.alloc_block() else {
            self.release_block(b0);
            return Err(status::NO_MEMORY);
        };
        if self.raw_method_bufs.push((group, [b0, b1])).is_none() {
            self.release_block(b1);
            self.release_block(b0);
            return Err(status::NO_MEMORY);
        }
        self.pramin_zero(b0, 0x1000);
        self.pramin_zero(b1, 0x1000);
        Ok([b0, b1])
    }

    fn method_buffers_free(&mut self, _gpu: u32, group: u32) {
        for slot in self.tsg_gr_ctxs.iter_mut() {
            if slot.active && slot.group_id == group {
                slot.active = false;
            }
        }
        self.unmap_bar2_method_buffers(Some(group));
        let mut i = 0;
        while i < self.raw_method_bufs.len() {
            if self.raw_method_bufs.as_slice()[i].0 == group {
                let (_, bufs) = self.raw_method_bufs.as_slice()[i];
                let last = self.raw_method_bufs.len() - 1;
                if i != last {
                    let tail = self.raw_method_bufs.as_slice()[last];
                    self.raw_method_bufs.as_mut_slice()[i] = tail;
                }
                let _ = self.raw_method_bufs.pop();
                for b in bufs {
                    self.release_block(b);
                }
            } else {
                i += 1;
            }
        }
    }

    fn method_buffers_reuse(&mut self, _gpu: u32, _buffers: [u64; RUNQUEUES]) {
        // `method_buffers_free` owns recycling both BAR2 slots and raw VRAM blocks so
        // deferred teardown and constructor rollback recycle identically to immediate free.
    }

    fn instance_alloc(&mut self, _gpu: u32, _channel: u32) -> Result<Instance, NvStatus> {
        let addr = self.alloc_block().ok_or(status::NO_MEMORY)?;
        self.pramin_zero(addr, 0x1000);
        self.flush_bus();
        Ok(Instance {
            address: addr,
            aperture: Aperture::Video,
        })
    }

    /// Called after `unbind` (the core defers it while removal from a runlist is pending).
    fn instance_free(&mut self, gpu: u32, _channel: u32, instance: Instance) {
        if instance.aperture == Aperture::Video {
            // Invalidate any queued or in-flight deferred PGRAPH fault referencing this
            // instance address before returning the block to the free pool so a late
            // worker can never attribute an old fault to a recycled channel.
            #[cfg(not(nv_rs_edu_guest))]
            unsafe {
                nv_rs_rmapi_cancel_pgraph_rc_faults_for_inst(gpu, instance.address);
            }
            #[cfg(nv_rs_edu_guest)]
            let _ = gpu;
            self.release_block(instance.address);
        }
    }

    fn instance_begin(&mut self, _gpu: u32, _instance: Instance, _phase: Phase) -> NvStatus {
        if self.pramin_depth == 0 {
            self.saved_pramin = self.rd32(PRAMIN_WIN_REG);
        }
        self.pramin_depth += 1;
        status::OK
    }

    fn instance_end(&mut self, _gpu: u32, _instance: Instance, _phase: Phase) {
        self.flush_bus();
        self.pramin_depth = self.pramin_depth.saturating_sub(1);
        if self.pramin_depth == 0 {
            self.wr32(PRAMIN_WIN_REG, self.saved_pramin);
        }
    }

    fn instance_zero(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        bytes: u32,
    ) -> NvStatus {
        self.pramin_zero(instance.address + u64::from(offset), u64::from(bytes));
        status::OK
    }

    fn instance_write(&mut self, _gpu: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        for &(offset, val) in words {
            self.pramin_write32(instance.address + u64::from(offset), val);
        }
        status::OK
    }

    fn instance_write64(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        let base = instance.address + u64::from(offset);
        self.pramin_write32(base, value as u32);
        self.pramin_write32(base + 4, (value >> 32) as u32);
        status::OK
    }

    fn instance_flush(&mut self, _gpu: u32, _instance: Instance) {
        self.flush_bus();
    }

    fn instance_modify(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        let addr = instance.address + u64::from(offset);
        let cur = self.pramin_read32(addr);
        self.pramin_write32(addr, (cur & !clear) | set);
        status::OK
    }

    fn pascal_userd_slot(&self, _gpu: u32, channel: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        if !matches!(self.arch_mode, EngineArchMode::Pascal(ChipId::Gp100 | ChipId::Gp104)) {
            return Ok(None);
        }
        let binding = self.live_pascal_userd().ok_or(status::NOT_SUPPORTED)?;
        let offset = u64::from(channel) * nv_rs_core::fifo::USERD_BYTES as u64;
        if channel >= self.num_channels || offset >= binding.bytes {
            return Err(status::INVALID_ADDRESS);
        }
        Ok(Some((binding.data, binding.data + offset)))
    }

    #[inline(never)]
    fn clear_pascal_userd_block(&mut self, _gpu: u32, userd: u64) -> NvStatus {
        use mmu_v2_pascal::Bar1VramSpan as Span;

        let Some(binding) = self.live_pascal_userd() else {
            return status::INVALID_STATE;
        };
        let page = userd & !(Span::PAGE - 1);
        if page < binding.data || page - binding.data >= binding.bytes {
            return status::INVALID_ADDRESS;
        }
        if self.pramin_zero_pascal_checked(page, Span::PAGE).is_err()
            || self.flush_pascal_bar1().is_err()
        {
            return status::INVALID_STATE;
        }
        for offset in (0..Span::PAGE).step_by(4) {
            if self.pramin_read32_checked(page + offset) != Some(0) {
                return status::INVALID_STATE;
            }
        }
        status::OK
    }

    fn userd_clear(&mut self, _gpu: u32, address: u64, bytes: u32) -> NvStatus {
        let slot_bytes = nv_rs_core::fifo::USERD_BYTES as u64;
        let internal = self
            .pascal_userd_bar1
            .is_some_and(|binding| (binding.data..binding.data + binding.bytes).contains(&address));
        if internal && (u64::from(bytes) != slot_bytes || address % slot_bytes != 0) {
            return status::INVALID_ARGUMENT;
        }
        if internal {
            if self.pramin_zero_pascal_checked(address, slot_bytes).is_err()
                || self.flush_pascal_bar1().is_err()
                || self.pramin_read32_checked(address) != Some(0)
                || self.pramin_read32_checked(address + slot_bytes - 4) != Some(0)
            {
                return status::INVALID_STATE;
            }
        } else {
            self.pramin_zero(address, u64::from(bytes));
            self.flush_bus();
        }
        status::OK
    }

    fn bind(&mut self, _gpu: u32, channel: u32, word: u32) -> NvStatus {
        self.record_channel(channel);
        self.wr32(CCSR_BASE + 8 * u64::from(channel), word);
        status::OK
    }

    fn enable(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        self.record_channel(channel);
        let reg = CCSR_BASE + 4 + 8 * u64::from(channel);
        let cur = self.rd32(reg);
        if self.arch_mode.is_legacy_8b_runlist() && !self.arch_mode.is_pascal() {
            self.exec_legacy_mmio(legacy_fifo::ccsr_enable_mmio(channel, cur));
        } else {
            self.wr32(reg, cur | 0x400);
        }
        let _ = self.rd32(reg);
        status::OK
    }

    fn disable(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        let reg = CCSR_BASE + 4 + 8 * u64::from(channel);
        let cur = self.rd32(reg);
        if self.arch_mode.is_legacy_8b_runlist() {
            self.exec_legacy_mmio(legacy_fifo::ccsr_disable_mmio(channel, cur));
        } else {
            self.wr32(reg, cur | 0x800);
        }
        status::OK
    }

    fn channel_idle(&mut self, _gpu: u32, _channel: u32) {}

    fn unbind(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        if self.arch_mode.is_legacy_8b_runlist() {
            self.exec_legacy_mmio(legacy_fifo::ccsr_unbind_mmio(channel));
        } else if self
            .pci_write32_checked(CCSR_BASE + 8 * u64::from(channel), 0)
            .is_err()
        {
            return status::INVALID_STATE;
        }
        let intr = match self.pci_read32_checked(0x2100) {
            Ok(v) if v != u32::MAX => v,
            _ => return status::INVALID_STATE,
        };
        if intr != 0 {
            self.clear_pfifo_pbdma_intrs();
        }
        if self.flush_bus_checked().is_err() {
            return status::INVALID_STATE;
        }
        status::OK
    }

    fn channel_status(&mut self, _gpu: u32, channel: u32) -> u32 {
        self.rd32(CCSR_BASE + 4 + 8 * u64::from(channel))
    }

    fn bus_flush(&mut self, _gpu: u32) {
        self.flush_bus();
    }

    fn runlist_flush(&mut self, _gpu: u32) {
        let _ = self.rd32(0x2100);
    }

    fn runlist_wait(&mut self, _gpu: u32, runlist: u32) -> NvStatus {
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        if !self.runlist_pending[rl][0] && !self.runlist_pending[rl][1] {
            return status::OK;
        }
        let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
        match runlist_wait_loop(
            || self.pci_read32_checked(eng_rl_reg),
            || unsafe { nv_rs_os_busy_us(1) },
        ) {
            Ok(()) => {
                self.runlist_pending[rl] = [false; 2];
                status::OK
            }
            Err(st) => st,
        }
    }

    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        if self.runlist_pending[rl][0] || self.runlist_pending[rl][1] {
            let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
            let v = match self.pci_read32_checked(eng_rl_reg) {
                Ok(v) => v,
                Err(st) => return st,
            };
            if v == u32::MAX || (v & (1 << 20)) != 0 {
                return status::TIMEOUT;
            }
            self.runlist_pending[rl] = [false; 2];
        }
        self.runlist_active = runlist;
        self.runlist_write_pos = 0;
        self.runlist_entries = 0;
        if self.scrub_ce.active && runlist == SCRUB_RUNLIST {
            let st = self.append_single_runlist_channel(gpu, nv_rs_core::fifo::RunlistChannel {
                tsg: SCRUB_TSG,
                channel: SCRUB_CHID,
                runqueue: 0,
                instance_address: self.scrub_ce.inst_vram,
                instance_aperture: Aperture::Video,
                userd_address: self.scrub_ce.userd_vram,
                userd_aperture: Aperture::Video,
                timeslice_scale: 3,
                timeslice_timeout: 0x80,
            });
            if st != status::OK {
                return st;
            }
        }
        for i in 0..self.uvm_rl_entries[rl].len() {
            let (tsg, ch, inst, userd) = self.uvm_rl_entries[rl].as_slice()[i];
            let st = self.append_single_runlist_channel(gpu, nv_rs_core::fifo::RunlistChannel {
                tsg,
                channel: ch,
                runqueue: 0,
                instance_address: inst,
                instance_aperture: Aperture::Video,
                userd_address: userd,
                userd_aperture: Aperture::SystemCoherent,
                timeslice_scale: 3,
                timeslice_timeout: 0x80,
            });
            if st != status::OK {
                return st;
            }
        }
        status::OK
    }

    fn runlist_prefix_entries(&self, _gpu: u32, _runlist: u32) -> usize {
        self.runlist_entries as usize
    }

    fn runlist_max_entries(&self, _gpu: u32) -> usize {
        if self.arch_mode.is_legacy_8b_runlist() {
            0x2_0000 / 8
        } else {
            0x2_0000 / 16
        }
    }

    fn runlist_group(&mut self, _gpu: u32, header: [u32; 4]) -> NvStatus {
        let tsg_id = header[2] & 0xfff;
        let st = if self.arch_mode.is_legacy_8b_runlist() {
            let tsg_len = (header[1] & 0xff) as u8;
            let ts_scale = ((header[0] >> 16) & 0xf) as u8;
            let ts_timeout = ((header[0] >> 24) & 0xff) as u8;
            let words = if self.arch_mode.is_pascal() {
                let Some(words) = legacy_fifo::encode_pascal_runlist_tsg(tsg_id, tsg_len, ts_scale, ts_timeout) else {
                    return status::INVALID_ARGUMENT;
                };
                words
            } else {
                legacy_fifo::encode_runlist_tsg_v1(tsg_id, tsg_len, ts_scale, ts_timeout)
            };
            self.write_runlist_entry(&words)
        } else {
            self.write_runlist_entry(&header)
        };
        if st == status::OK {
            self.record_tsg(tsg_id, self.runlist_active as u8);
        }
        st
    }

    fn runlist_channel(&mut self, _gpu: u32, entry: [u32; 4]) -> NvStatus {
        if self.arch_mode.is_legacy_8b_runlist() {
            let words = if self.arch_mode.is_pascal() {
                let Some(words) = legacy_fifo::encode_pascal_runlist_channel(entry) else {
                    return status::INVALID_ARGUMENT;
                };
                words
            } else {
                legacy_fifo::encode_runlist_channel_v1(entry[2] & 0xfff)
            };
            self.write_runlist_entry(&words)
        } else {
            self.write_runlist_entry(&entry)
        }
    }

    /// Propagates checked bus-flush, PCI-write and completion-wait errors.
    /// The UVM caller restores its active entry list on any non-OK status.
    fn runlist_submit(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        let rl = runlist as usize;
        if rl >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        if let Err(st) = self.flush_bus_checked() {
            return st;
        }
        self.used_runlists |= 1u32 << rl;
        let idx = usize::from(self.runlist_flip[rl]);
        let buf = self.runlist_bufs[rl][idx];
        self.runlist_pending[rl][idx] = true;
        if let Err(st) = self
            .pci_write32_checked(RUNLIST_BASE_REG, (buf >> 12) as u32)
            .and_then(|()| self.pci_write32_checked(RUNLIST_SUBMIT_REG, (runlist << 20) | self.runlist_entries))
        {
            return st;
        }
        self.runlist_flip[rl] ^= 1;
        // Wait for PFIFO to finish parsing the new runlist before CCSR unbind.
        let st = self.runlist_wait(gpu, runlist);
        if st == status::TIMEOUT && self.arch_mode.is_pascal() {
            let pending = self.rd32(0x2284u64 + 8 * u64::from(runlist));
            unsafe {
                nv_rs_bringup_note(self.pci, 0x4c47_00de, runlist);
                nv_rs_bringup_note(self.pci, 0x4c47_00df, pending);
            }
        }
        st
    }

    fn timeslice_fields(&mut self, _gpu: u32, microseconds: u64) -> Result<(u8, u8), NvStatus> {
        let mut timeout = microseconds.max(1);
        let mut scale = 0u8;
        while timeout > 0xff && scale < 15 {
            timeout >>= 1;
            scale += 1;
        }
        Ok((timeout.min(0xff) as u8, scale))
    }

    fn set_timeslice(
        &mut self,
        _gpu: u32,
        _runlist: Option<u32>,
        _group: u32,
        _microseconds: u64,
    ) -> NvStatus {
        status::OK
    }

    fn preempt_group(
        &mut self,
        _gpu: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus {
        // Maxwell video-engine runlists (NVDEC/NVENC/SEC2, runlists 1..=5) do not support
        // hardware TSG_PREEMPT (0x2634) without running decode/encode falcon firmware.
        // PTOP-confirmed copy-engine runlists are the exception; malformed/unreadable PTOP
        // leaves the video guard in place.
        // Note: GR0 (runlist 0) and LCEs CE2..CE8 (runlists 6..=12) MUST use real hardware
        // TSG_PREEMPT (0x2634).
        if let Some(rl_u8) = self.tsg_runlist_of(group) {
            let copy_runlist_mask = if matches!(rl_u8, 1..=5)
                && matches!(self.arch_mode, EngineArchMode::Maxwell(_))
            {
                self.maxwell_copy_runlist_mask()
            } else {
                0
            };
            if legacy_fifo::skips_tsg_preempt(
                self.arch_mode.is_legacy_8b_runlist(),
                self.arch_mode.is_maxwell(),
                rl_u8,
                copy_runlist_mask,
            ) {
                let rl = rl_u8 as u32;
                let rl_bit = 1u32 << (rl & 31);
                let sched = self.rd32(SCHED_DISABLE_REG);
                self.wr32(SCHED_DISABLE_REG, sched | rl_bit);
                self.clear_pfifo_pbdma_intrs();
                let clear = rl_bit & !self.hbm_sched_held();
                self.wr32(SCHED_DISABLE_REG, (sched | rl_bit) & !clear);
                self.flush_bus();
                return status::OK;
            }
        }
        self.wr32(TSG_PREEMPT_REG, 0x0100_0000 | (group & 0xfff));
        if wait {
            let st = preempt_wait_loop(
                timeout_us,
                || self.rd32(TSG_PREEMPT_REG),
                || unsafe { nv_rs_os_busy_us(1) },
            );
            self.flush_bus();
            return st;
        }
        status::OK
    }

    fn rc_recover_preempt_timeout(
        &mut self,
        _gpu: u32,
        runlist: u32,
        allow_shared_gr_reset: bool,
    ) -> bool {
        self.rc_recover_preempt_timeout_local(runlist, allow_shared_gr_reset)
    }

    fn gr_reset_in_flight(&self, _gpu: u32) -> bool {
        if self.pci.is_null() {
            return false;
        }
        #[cfg(not(test))]
        {
            unsafe { nv_rs_runtime_gr_reset_in_flight(self.pci) }
        }
        #[cfg(test)]
        {
            false
        }
    }

    fn video_notify_begin(&mut self, _gpu: u32, _address: u64, _size: u64) -> NvStatus {
        status::OK
    }

    fn video_notify_write(
        &mut self,
        _gpu: u32,
        address: u64,
        offset: u64,
        bytes: &[u8],
    ) -> NvStatus {
        let mut i = 0usize;
        while i + 4 <= bytes.len() {
            let w = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
            self.pramin_write32(address + offset + (i as u64), w);
            i += 4;
        }
        self.flush_bus();
        status::OK
    }

    fn video_notify_end(&mut self, _gpu: u32, _address: u64) {}

    fn video_object_alloc(
        &mut self,
        _gpu: u32,
        channel: u32,
        runlist: u32,
        instance: Instance,
        _class: u32,
    ) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::OK;
        }
        // `_nv028382rm` -> `_nv019334rm` -> `_nv028292rm`:
        // 1. Disable & preempt the channel's runlist BEFORE allocating VRAM or modifying
        //    page tables / `NV_RAMIN_ENGINE_WFI_PTR_LO/HI` (0x210/0x214) / `NV_RAMFC_TARGET`
        //    (0xac |= 0x1_0000), so a bus-loss or preemption timeout never leaks `ctx_phys`
        //    or leaves orphaned page-table entries.
        let rl_bit = 1u32 << (runlist & 31);
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched == u32::MAX {
            return NvStatus(0x65); // NV_ERR_TIMEOUT
        }
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);
        self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
        let mut preempted = false;
        for _ in 0..50_000 {
            let v = self.rd32(RUNLIST_PREEMPT_REG);
            if v == u32::MAX {
                break;
            }
            if (v & rl_bit) == 0 {
                preempted = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        if !preempted {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                let clear = rl_bit & !self.hbm_sched_held();
                self.wr32(SCHED_DISABLE_REG, cur_sched & !clear);
                self.flush_bus();
            }
            return NvStatus(0x65); // NV_ERR_TIMEOUT
        }
        // 2. Allocate 4 KiB zeroed Falcon engine context buffer in VRAM and map into the
        //    channel's VA space (`PDE3` at instance + 0x200).
        let Some(ctx_phys) = self.alloc_vram(0x1000, 0x1000) else {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                let clear = rl_bit & !self.hbm_sched_held();
                self.wr32(SCHED_DISABLE_REG, cur_sched & !clear);
                self.flush_bus();
            }
            return status::NO_MEMORY;
        };
        self.pramin_zero(ctx_phys, 0x1000);
        let pdb_lo = self.pramin_read32(instance.address + 0x200);
        let pdb_hi = self.pramin_read32(instance.address + 0x204);
        let pde3 = u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32);
        let (wfi_lo, wfi_hi) = if pde3 != 0 && (pdb_lo & 0x3) == 0 {
            let va = 0x7f_fff0_0000u64 + u64::from(channel & 0xfff) * 0x1000;
            let mut created_links = AutoKernelVec::<CreatedPtLink>::new();
            if let Ok(pte4k) = self.walk_or_alloc_v2_pte4k_checked(pde3, va, &mut created_links.0) {
                let pte_idx = (va >> 12) & 0x1ff;
                self.pramin_write64(pte4k + pte_idx * 8, ((ctx_phys >> 12) << 8) | 0x01);
                self.flush_bus();
                if self.flush_tlb(pde3) {
                    (((va as u32) & !0xfff) | 0x4, ((va >> 32) as u32) & 0xff)
                } else {
                    self.pramin_write64(pte4k + pte_idx * 8, 0);
                    self.retire_created_pt_links(pde3, &mut created_links.0);
                    ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
                }
            } else {
                self.retire_created_pt_links(pde3, &mut created_links.0);
                ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
            }
        } else {
            ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
        };
        self.pramin_write32(instance.address + 0x210, wfi_lo);
        self.pramin_write32(instance.address + 0x214, wfi_hi);
        let ramfc_ac = self.pramin_read32(instance.address + 0xac);
        self.pramin_write32(instance.address + 0xac, ramfc_ac | 0x1_0000);
        self.flush_bus();
        let clear = rl_bit & !self.hbm_sched_held();
        self.wr32(SCHED_DISABLE_REG, (sched | rl_bit) & !clear);
        self.flush_bus();
        status::OK
    }

    fn gr_object_alloc(&mut self, _gpu: u32, _object: &GrObject) -> NvStatus {
        status::OK
    }

    fn gr_object_free(&mut self, _gpu: u32, _object: &GrObject) {}

    fn gr_context_buffers(
        &mut self,
        _gpu: u32,
        _group: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        let count = self.gr_ctx_count.min(CONTEXT_BUFFERS);
        for (dst, src) in buffers.iter_mut().zip(self.gr_ctx_sizes.iter()).take(count) {
            *dst = *src;
        }
        Ok(count)
    }

    fn promote_ctx(
        &mut self,
        _gpu: u32,
        _group: u32,
        _channel: u32,
        instance: Instance,
        entries: &[PromoteEntry],
    ) -> NvStatus {
        for entry in entries {
            if entry.buffer_id == 0 && entry.gpu_virt_addr != 0 {
                // Commit NV_RAMIN_ENGINE_WFI_PTR_LO/HI (0x210/0x214): `_nv027693rm`
                // writes `(va & !0xfff) | 4` (VIRTUAL=4, VID_MEM=0) and `(va >> 32) & 0xff`,
                // and `_nv028292rm` sets RAMFC +0xac bit 16 (matching `_nv019334rm`).
                let va = entry.gpu_virt_addr;
                let lo = ((va as u32) & !0xfff) | 0x4;
                let hi = ((va >> 32) as u32) & 0xff;
                self.pramin_write32(instance.address + 0x210, lo);
                self.pramin_write32(instance.address + 0x214, hi);
                let ramfc_ac = self.pramin_read32(instance.address + 0xac);
                self.pramin_write32(instance.address + 0xac, ramfc_ac | 0x1_0000);
                self.flush_bus();
            }
        }
        status::OK
    }

    fn evict_ctx(&mut self, gpu: u32, group: u32, channel: u32, instance: Instance) -> NvStatus {
        // Disable channel and preempt its TSG BEFORE clearing NV_RAMIN_ENGINE_WFI_PTR
        // (instance + 0x210/0x214), so FECS cleanly saves/unloads any resident GR context
        // instead of faulting with NV_PGRAPH_INTR_FECS_ERROR (0x80000) on later preemption.
        let _ = self.disable(gpu, channel);
        let _ = self.preempt_group(gpu, group, true, None);
        self.flush_bus();
        self.pramin_write32(instance.address + 0x210, 0x4);
        self.pramin_write32(instance.address + 0x214, 0);
        self.flush_bus();
        status::OK
    }

    fn scrub_video_memory(
        &mut self,
        _gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        if !self.active || bytes == 0 || !matches!(self.arch_mode, EngineArchMode::VoltaGv100) {
            return status::OK;
        }
        match self.scrub_ce_memset_zero(offset, bytes, runlists) {
            ScrubCeOutcome::Done => status::OK,
            ScrubCeOutcome::RetirePending { .. } => NvStatus(0x65), // NV_ERR_TIMEOUT: CE work may still be in flight
            ScrubCeOutcome::Unavailable => {
                if bytes <= 0x1_0000 {
                    self.pramin_zero(offset, bytes);
                    self.flush_bus();
                    status::OK
                } else {
                    NvStatus(0x65) // NV_ERR_TIMEOUT
                }
            }
        }
    }

    fn retry_bar1_pending_unmaps(&mut self, gpu: u32) {
        if self.gpu_id == gpu {
            LiveEngine::retry_bar1_pending_unmaps(self);
        }
    }

    fn has_bar1_pinned_vram(&self, gpu: u32) -> bool {
        self.gpu_id == gpu && LiveEngine::has_bar1_pinned_vram(self)
    }

    fn visit_bar1_pinned_vram(&self, gpu: u32, visit: &mut dyn FnMut(u64, u64) -> bool) -> bool {
        if self.gpu_id != gpu {
            return true;
        }
        LiveEngine::visit_bar1_pinned_vram(self, visit)
    }
}

/// Maximum number of concurrently active live GPUs supported by `LiveEnginePool`.
pub const MAX_LIVE_GPUS: usize = 8;

pub(crate) fn pci_read32_checked(pci: *mut c_void, offset: u64) -> Result<u32, NvStatus> {
    if pci.is_null() {
        return Err(status::INVALID_STATE);
    }
    #[cfg(test)]
    if let Some(res) = tests::mock_pci_read32(pci, offset) {
        return res;
    }
    let mut val = 0u32;
    if unsafe { nv_rs_pci_read32(pci, offset, &mut val) } != 0 {
        return Err(status::INVALID_STATE);
    }
    Ok(val)
}

pub(crate) fn pci_write32_checked(pci: *mut c_void, offset: u64, val: u32) -> Result<(), NvStatus> {
    if pci.is_null() {
        return Err(status::INVALID_STATE);
    }
    #[cfg(test)]
    if let Some(res) = tests::mock_pci_write32(pci, offset, val) {
        return res;
    }
    if unsafe { nv_rs_pci_write32(pci, offset, val) } != 0 {
        return Err(status::INVALID_STATE);
    }
    Ok(())
}

/// Multi-GPU dispatcher routing `rmapi::channel::Engine` calls by `gpu_id` to per-GPU
/// `LiveEngine` instances.
pub struct LiveEnginePool {
    engines: [LiveEngine; MAX_LIVE_GPUS],
}

impl LiveEnginePool {
    pub const fn new() -> Self {
        let mut engines = [const { LiveEngine::new() }; MAX_LIVE_GPUS];
        let mut i = 0;
        while i < MAX_LIVE_GPUS {
            engines[i].irq_ctx_slot = i as u8;
            i += 1;
        }
        Self { engines }
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_engine(&mut self, gpu_id: u32) -> Option<(u64, &mut LiveEngine)> {
        let engine = self.by_gpu_mut(gpu_id)?;
        if engine.uvm_lifetime == 0 {
            use core::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(1);
            engine.uvm_lifetime = NEXT
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .ok()?;
        }
        Some((engine.uvm_lifetime, engine))
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_lifetime_retired(&self, lifetime: u64) -> bool {
        self.engines.iter().all(|engine| engine.uvm_lifetime != lifetime)
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_engine_with_lifetime(&mut self, gpu_id: u32, lifetime: u64) -> Option<&mut LiveEngine> {
        self.by_gpu_mut(gpu_id).filter(|engine| engine.uvm_has_lifetime(lifetime))
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_retire_sysmem(
        &mut self,
        backing: nv_rs_core::uvm::interface_dispatch::UvmSysmemBacking,
        va: u64,
        bytes: u64,
        active_pde3: u64,
    ) -> bool {
        self.uvm_lifetime_retired(backing.lifetime)
            || self.uvm_engine_with_lifetime(backing.gpu_id, backing.lifetime)
                .is_some_and(|engine| engine.uvm_unmap_sysmem(backing, va, bytes, active_pde3))
    }

    pub fn by_gpu(&self, gpu_id: u32) -> Option<&LiveEngine> {
        self.engines.iter().find(|e| e.active && e.gpu_id == gpu_id)
    }

    pub fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveEngine> {
        self.engines
            .iter_mut()
            .find(|e| e.active && e.gpu_id == gpu_id)
    }

    /// Releases dynamic BAR1 `cookie` on any active or retained-recovery engine matching `gpu_id`.
    /// Because every allocator initialization draws a globally unique non-zero generation in cookie
    /// bits `[63:32]`, only the exact issuing allocator consumes `cookie`.
    #[inline(never)]
    pub fn bar1_unmap_dynamic(&mut self, gpu_id: u32, cookie: u64) {
        if cookie == 0 {
            return;
        }
        for engine in self.engines.iter_mut() {
            if engine.gpu_id == gpu_id && engine.dyn_bar1.alloc.is_active() {
                engine.bar1_unmap_dynamic(cookie);
            }
        }
    }

    pub fn any_fault_buffer_enabled(&self) -> bool {
        self.engines
            .iter()
            .any(|e| e.active && e.fault_ring.enabled)
    }

    pub fn service_all_replayable_faults(
        &mut self,
        mapper: &mut impl FaultPageMapper,
    ) -> Option<(ServiceSummary, u32)> {
        let mut total = ServiceSummary {
            raw_fetched: 0,
            coalesced_count: 0,
            pages_mapped: 0,
            already_mapped: 0,
            cancelled: 0,
            replay_issued: ReplayType::None,
            first_cancelled: None,
        };
        let mut cancelled_gpu_id = 0u32;
        let mut any = false;
        for eng in self.engines.iter_mut() {
            if eng.active && eng.fault_ring.enabled {
                if let Some(s) = eng.service_replayable_faults(mapper) {
                    any = true;
                    total.raw_fetched = total.raw_fetched.saturating_add(s.raw_fetched);
                    total.coalesced_count = total.coalesced_count.saturating_add(s.coalesced_count);
                    total.pages_mapped = total.pages_mapped.saturating_add(s.pages_mapped);
                    total.already_mapped = total.already_mapped.saturating_add(s.already_mapped);
                    total.cancelled = total.cancelled.saturating_add(s.cancelled);
                    if s.replay_issued != ReplayType::None {
                        total.replay_issued = s.replay_issued;
                    }
                    if total.first_cancelled.is_none() && s.first_cancelled.is_some() {
                        total.first_cancelled = s.first_cancelled;
                        cancelled_gpu_id = eng.gpu_id;
                    }
                }
            }
        }
        any.then_some((total, cancelled_gpu_id))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn activate(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        main_ctx_size: u64,
        bar1_base: u64,
        bar1_bytes: u64,
        use_dynamic_bar1: bool,
        vram_usable: u64,
        golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
        bar2_plan: &nv_rs_core::mmu::bar2_setup::Plan,
        runlists: &dyn RunlistOwner,
    ) -> Result<(), i32> {
        if self.has_retained_recovery(gpu_id) {
            return Err(-16);
        }
        let slot = self
            .engines
            .iter()
            .position(|e| (e.active || e.runtime_bar1_reserved) && e.gpu_id == gpu_id)
            .or_else(|| self.engines.iter().position(LiveEngine::available))
            .ok_or(-28)?;
        self.engines[slot].activate(
            gpu_id,
            pci,
            main_ctx_size,
            bar1_base,
            bar1_bytes,
            use_dynamic_bar1,
            vram_usable,
            golden,
            bar2_plan,
            runlists,
        )
    }

    #[inline(never)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
        vram_probed: bool,
    ) -> Result<(), i32> {
        if self.by_gpu(gpu_id).is_some() {
            return Ok(());
        }
        if self.pt_quiescence_unconfirmed(gpu_id) {
            return Err(-16);
        }
        // A failed retirement retains the binding and GPU identity, but no
        // PCI pointer. Retry only on a fresh lease and after a read-only
        // check that the old BAR1 registers have already been restored.
        if let Some(engine) = self
            .engines
            .iter_mut()
            .find(|e| e.gpu_id == gpu_id && e.has_pascal_userd_bar1())
        {
            engine.pci = pci;
            let restored =
                engine.pascal_userd_registers_restored() && engine.flush_pascal_bar1().is_ok();
            engine.pci = core::ptr::null_mut();
            if !restored {
                return Err(-16);
            }
            engine.pascal_userd_bar1 = None;
            if core::mem::take(&mut engine.uvm_lifetime) != 0 {
                #[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
                crate::uvm_interface_ffi::queue_backing_reclaim();
            }
            engine.gpu_id = 0;
        }
        let engine = self
            .engines
            .iter_mut()
            .find(|e| e.available())
            .ok_or(-28)?;
        engine.activate_legacy(gpu_id, pci, profile, main_ctx_size, vram_bytes, vram_probed)
    }

    /// Runs one dynamic PMU thermal/fan/power/P-state control tick across all active GPUs.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn pmu_control_tick_all(&mut self) {
        for eng in self.engines.iter_mut() {
            if eng.active && !eng.pci.is_null() {
                let _ = eng.pmu_control_tick();
            }
        }
    }

    /// Handles live PMU & MIG subdevice controls (`0x20802609`, `0x20802620`, `0x20802608`,
    /// `0x20802607`, `0x20803801`) on an active `LiveEngine`.
    /// Returns `Some(NvStatus)` if handled by the live engine, or `None` to fall through.
    #[inline(never)]
    pub fn handle_pmu_mig_control(
        &mut self,
        gpu_id: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Option<NvStatus> {
        let eng = if gpu_id != 0 {
            self.by_gpu_mut(gpu_id)?
        } else {
            self.engines.iter_mut().find(|e| e.active)?
        };
        let _ = legacy_hal::chip::profile_for_chip; // keep legacy_hal import cleanly used
        match cmd {
            // NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_STATUS (`_nv058605rm`, 0x38 bytes)
            0x2080_2609 if params.len() >= 0x38 => {
                let _ = eng.pmu_control_tick();
                let mut buf = [0u8; 0x38];
                let st = eng.pmu_get_power_status(&mut buf);
                if st == NvStatus::OK {
                    for (i, &b) in buf.iter().enumerate() {
                        params[i] = core::hint::black_box(b);
                    }
                }
                Some(st)
            }
            // NV2080_CTRL_CMD_PMGR_PWR_POLICY_SET_CONTROL (`_nv058606rm`, 0x38 bytes)
            0x2080_2620 if params.len() >= 0x38 => {
                let mut buf = [0u8; 0x38];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = core::hint::black_box(params[i]);
                }
                Some(eng.pmu_apply_power_control(&buf))
            }
            // NV2080_CTRL_CMD_THERMAL_COOLER_GET_MODE (`_nv058570rm`)
            0x2080_2608 if !params.is_empty() => {
                let _ = eng.pmu_control_tick();
                params[0] = eng.pmu_get_fan_mode();
                Some(NvStatus::OK)
            }
            // NV2080_CTRL_CMD_CLK_VALIDATE_DOMAIN (`_nv058684rm`)
            0x2080_2607 if params.len() >= 4 => {
                let dom = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                Some(eng.pmu_validate_clock_domain(dom))
            }
            // NV2080_CTRL_CMD_GPU_GET_MIG_MODE / KMIGMGR active query (`_nv041838rm`, 4 bytes)
            // Must NOT hijack 1928-byte `NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO` (`_nv057954rm`).
            0x2080_3801 if params.len() == 4 => {
                let flags = u32::from(eng.mig_mgr.is_mig_active())
                    | (u32::from(eng.mig_mgr.hw_supported) << 1);
                let b = flags.to_le_bytes();
                params[0] = b[0];
                params[1] = b[1];
                params[2] = b[2];
                params[3] = b[3];
                Some(NvStatus::OK)
            }
            _ => None,
        }
    }

    #[inline(never)]
    pub fn deactivate_gpu(&mut self, gpu_id: u32) -> bool {
        let mut all_clean = true;
        for eng in self.engines.iter_mut() {
            if eng.active && eng.gpu_id != gpu_id {
                for link in eng.nvlink_links.iter_mut() {
                    if link.remote_gpu_id == gpu_id {
                        link.active = false;
                        link.remote_gpu_id = 0;
                        link.remote_link = 0;
                    }
                }
            }
        }
        for eng in self.engines.iter_mut() {
            if eng.gpu_id == gpu_id && (eng.active || !eng.pci.is_null()) {
                if !eng.deactivate() {
                    all_clean = false;
                }
            }
        }
        all_clean && !self.has_retained_recovery(gpu_id)
    }

    #[allow(dead_code)]
    pub fn pt_quiescence_unconfirmed(&self, gpu_id: u32) -> bool {
        self.engines
            .iter()
            .any(|e| e.gpu_id == gpu_id && e.pt_quiescence_unconfirmed())
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn reserve_runtime_bar1(&mut self, gpu_id: u32, generation: u64) -> Result<usize, i32> {
        if self.has_retained_recovery(gpu_id) {
            return Err(-16);
        }
        let slot = self.engines.iter()
            .position(|engine| engine.active && engine.gpu_id == gpu_id && engine.pci_generation == generation)
            .or_else(|| self.engines.iter().position(LiveEngine::available))
            .ok_or(-28)?;
        let engine = &mut self.engines[slot];
        engine.gpu_id = gpu_id;
        engine.pci_generation = generation;
        engine.runtime_bar1_reserved = true;
        Ok(slot)
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn complete_runtime_bar1(
        &mut self,
        slot: usize,
        deferred: Option<crate::bar1_bringup::DeferredRuntimeHold>,
    ) {
        let engine = &mut self.engines[slot];
        engine.deferred_bar1 = deferred;
        engine.runtime_bar1_reserved = false;
        if !engine.active && !engine.has_retirement_work() {
            engine.gpu_id = 0;
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn confirm_runtime_bar2_disabled(&mut self, slot: usize) {
        if let Some(hold) = self.engines[slot].deferred_bar1.as_mut() {
            hold.confirm_bar2_disabled();
        }
    }

    fn retains_recovery(engine: &LiveEngine, gpu_id: u32) -> bool {
        engine.gpu_id == gpu_id
            && !engine.active
            && engine.has_retirement_work()
    }

    pub(crate) fn has_retained_recovery(&self, gpu_id: u32) -> bool {
        self.engines.iter().any(|engine| Self::retains_recovery(engine, gpu_id))
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    pub(crate) fn retry_retained_recovery(&mut self, gpu_id: u32, pci: *mut c_void, generation: u64) -> bool {
        if pci.is_null() || generation == 0 {
            return false;
        }
        #[cfg(test)]
        let removed = tests::mock_pci_removed(pci).unwrap_or_else(|| unsafe { nv_rs_pci_is_removed(pci) });
        #[cfg(not(test))]
        let removed = unsafe { nv_rs_pci_is_removed(pci) };
        if removed {
            return false;
        }
        let mut clean = true;
        for engine in &mut self.engines {
            if !Self::retains_recovery(engine, gpu_id) {
                continue;
            }
            if engine.pci_generation != generation || !engine.removing_pci.is_null() {
                clean = false;
                continue;
            }
            if let Some(mut bar1) = engine.deferred_bar1.take() {
                let retired = bar1.finish_deferred_runtime_hold(pci, || engine.retry_retirement(pci));
                if retired.is_err() {
                    engine.gpu_id = gpu_id;
                    engine.deferred_bar1 = Some(bar1);
                    clean = false;
                } else {
                    engine.gpu_id = 0;
                }
            } else {
                clean &= engine.retry_retirement(pci);
            }
        }
        clean
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn defer_pci_removal(&mut self, gpu_id: u32, generation: u64, pci: *mut c_void) -> bool {
        let Some(engine) = self.engines.iter_mut().find(|engine| {
            Self::retains_recovery(engine, gpu_id) && engine.pci_generation == generation
        }) else {
            return false;
        };
        engine.removing_pci = pci;
        true
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn has_removed_pci(&self, gpu_id: u32) -> bool {
        self.engines.iter().any(|engine| engine.gpu_id == gpu_id && !engine.removing_pci.is_null())
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    pub(crate) fn retire_removed_pci(
        &mut self,
        gpu_id: u32,
        mut drain_dma: impl FnMut(*mut c_void) -> bool,
    ) -> bool {
        let mut drained = true;
        for engine in &mut self.engines {
            if engine.gpu_id != gpu_id || engine.removing_pci.is_null() {
                continue;
            }
            if !drain_dma(engine.removing_pci) {
                drained = false;
                continue;
            }
            if let Some(mut bar1) = engine.deferred_bar1.take() {
                bar1.retire_removed();
            }
            engine.clear_and_free();
            engine.bar1_ext_pdb = 0;
            engine.bar1_ext_pde1 = 0;
            engine.bar1_ext_dir_end = 0;
            engine.bar1_ext_bytes = 0;
            engine.pascal_userd_bar1 = None;
            engine.pt_quiescence_unconfirmed = false;
            engine.uvm_lifetime = 0;
            engine.removing_pci = core::ptr::null_mut();
            engine.gpu_id = 0;
        }
        drained
    }

    #[cfg(all(test, not(nv_rs_edu_guest)))]
    pub(crate) fn with_test_unmap_recovery(&mut self, gpu_id: u32, check: impl FnOnce(&mut Self)) {
        self.set_test_unmap_recovery(gpu_id);
        check(self);
        self.clear_test_engine();
    }

    #[cfg(all(test, not(nv_rs_edu_guest)))]
    pub(crate) fn set_test_unmap_recovery(&mut self, gpu_id: u32) {
        let engine = &mut self.engines[0];
        engine.gpu_id = gpu_id;
        engine.record_pending_unmap_invalidation(0x1000);
        assert!(!engine.deactivate());
    }

    #[cfg(all(test, not(nv_rs_edu_guest)))]
    pub(crate) fn clear_test_engine(&mut self) {
        self.engines[0].clear_and_free();
        self.engines[0] = LiveEngine::new();
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn retry_abandoned_uvm_page_directories(&mut self) -> bool {
        let mut pending = false;
        for engine in self.engines.iter_mut().filter(|engine| engine.active) {
            pending |= engine.retry_abandoned_page_directories() != status::OK;
        }
        pending
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_system_root_in_use(&self, gpu_id: u32, root: UvmPageDirectoryRoot) -> bool {
        self.engines.iter().filter(|e| e.gpu_id == gpu_id).any(|e| {
            e.external_pd_roots.iter().any(|r| r.root == root)
                || e.unresolved_pd_migrations.iter().any(|m| m.old == root || m.new == root)
        })
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn uvm_fb_backing_in_use(&self, gpu_id: u32, phys: core::ops::Range<u64>) -> bool {
        let contains_root = |root: UvmPageDirectoryRoot| root.vidmem && phys.contains(&root.phys);
        self.engines.iter().filter(|e| e.gpu_id == gpu_id).any(|e| {
            e.external_pd_roots.as_slice().iter().any(|r| contains_root(r.root))
                || e.unresolved_pd_migrations.as_slice().iter().any(|m| {
                    contains_root(m.old)
                        || contains_root(m.new)
                        || (m.recovery_pde3 != 0 && phys.contains(&m.recovery_pde3))
                        || m.copy_pde3_src.is_some_and(|src| phys.contains(&src))
                })
                || e.unresolved_pt_detaches.as_slice().iter().any(|d| phys.contains(&d.pde3))
                || e.failed_pte_restores.as_slice().iter().any(|r| phys.contains(&r.pdb))
                || (e.pending_unmap_invalidation
                    && (e.pending_unmap_invalidation_overflow || phys.contains(&e.pending_unmap_invalidation_pdb)))
                || e.pending_unmap_invalidation_pdbs.as_slice().iter().any(|pdb| phys.contains(pdb))
        })
    }

    /// Marks any matching unresolved PD migration on an inactive engine as `abandoned` and
    /// returns `true` if any inactive engine for `gpu_id` holds retained recovery state matching
    /// `va_space` or `old_pde3`.
    pub(crate) fn mark_inactive_abandoned_and_check_recovery_for_vas(
        &mut self,
        gpu_id: u32,
        va_space: u64,
        old_pde3: u64,
    ) -> bool {
        let mut has_matching_recovery = false;
        for e in self.engines.iter_mut() {
            if e.active || e.gpu_id != gpu_id {
                continue;
            }
            if va_space != 0 && e.abandon_uvm_page_directory(va_space) {
                has_matching_recovery = true;
            }
            if old_pde3 != 0
                && (e
                    .unresolved_pt_detaches
                    .as_slice()
                    .iter()
                    .any(|d| d.pde3 == old_pde3)
                    || e.failed_pte_restores
                        .as_slice()
                        .iter()
                        .any(|r| r.pdb == old_pde3)
                    || e.has_pending_unmap_invalidation_for(old_pde3))
            {
                has_matching_recovery = true;
            }
        }
        has_matching_recovery
    }

    /// Marks `gpu_id` as MINION-ready and automatically discovers & trains all GV100
    /// NVLink 2.0 peer links across all currently active `nvlink_ready` GPUs.
    #[inline(never)]
    pub fn set_nvlink_ready_and_train(&mut self, gpu_id: u32, runlists: &dyn RunlistOwner) {
        use nv_rs_core::gpu::nvlink_gv100 as nvl;
        if let Some(eng) = self.by_gpu_mut(gpu_id) {
            eng.nvlink_ready = true;
        } else {
            return;
        }
        let ready_count = self
            .engines
            .iter()
            .filter(|e| e.active && e.nvlink_ready)
            .count();
        if ready_count < 2 {
            return;
        }

        // 1a. Exact GV100 `_nv038279rm` (`ioctrlSetupLinkPlls_GV100`) + `nvlink_initialize.c` order —
        //     run ONCE per GPU (`!eng.nvlink_phy_init_done`) so probing later GPUs never re-sends
        //     INITPLL/INITPHY to already-initialized PLL pairs or links waiting in HWCFG/ACTIVE:
        //     - Step 0: INITRXTERM (0x05) on links in INIT (enables RX termination for peer RX_DET).
        //     - Step 1 (`_nv047367rm`): INITPLL (0x20, 25.78125 Gbps) ONLY on PLL master links (0, 2, 4)
        //       when neither master nor slave is already in SWCFG/ACTIVE.
        //     - Step 2 (`_nv037939rm`): IOCTRL+0x800 |= 0x40.
        //     - Step 3 (`_nv038543rm` -> `_nv021147rm`): GV100 TX clock switch to PLL via
        //       `0x132410 |= 0x1000`, `0x22424 = (rd & 0xffffc3f8) | 0x1c17`,
        //       `0x132420 + link*0x10 &= !1`, poll `(0x132424 + link*0x10) & 0x20 == 0`.
        //     - Step 4: INITPHY (1) on links still in INIT (0).
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                if nvl::link_state(eng, link) == nvl::LINK_STATE_INIT {
                    let _ = nvl::send_dlcmd(eng, link, nvl::DLCMD_INITRXTERM, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
            for &master in &nvl::GV100_PLL_MASTER_LINKS {
                let slave = master + 1;
                let st_m = nvl::link_state(eng, master);
                let st_s = nvl::link_state(eng, slave);
                let pll_in_use = st_m == nvl::LINK_STATE_SWCFG
                    || st_m == nvl::LINK_STATE_ACTIVE
                    || st_s == nvl::LINK_STATE_SWCFG
                    || st_s == nvl::LINK_STATE_ACTIVE;
                if !pll_in_use {
                    let _ = nvl::send_dlcmd(eng, master, nvl::DLCMD_INITPLL, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
            // `_nv037939rm`: IOCTRL+0x800 |= 0x40 between INITPLL and clk switch.
            nvl::enable_ioctrl_pll_clk(eng);
            // `_nv038543rm` -> `_nv021147rm`: GV100 NVLink TX clock switch to PLL.
            nvl::enable_nvlink_refclk(eng, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
        }
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                if nvl::link_state(eng, link) == nvl::LINK_STATE_INIT {
                    let _ = nvl::send_dlcmd(eng, link, nvl::DLCMD_INITPHY, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        // 1b. RXCAL (`_nv038447rm`): enable RXCAL on newly-initialized links not yet in SWCFG/ACTIVE,
        //     wait 200 us, poll done.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                let st = nvl::link_state(eng, link);
                if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                    nvl::start_rxcal(eng, link);
                }
            }
        }
        unsafe { nv_rs_os_busy_us(200) };
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                let st = nvl::link_state(eng, link);
                if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                    let _ = nvl::wait_rxcal_done(eng, link, 20, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        // 1c. TX_DATA_READY (`_nv037898rm`): INITLANEENABLE (3) -> INITDLPL (4) on newly-initialized
        //     links not yet in SWCFG/ACTIVE (covers both fresh-boot INIT and reload-stale HWCFG).
        for &cmd in &[nvl::DLCMD_INITLANEENABLE, nvl::DLCMD_INITDLPL] {
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                    continue;
                }
                for link in 0..6u8 {
                    let st = nvl::link_state(eng, link);
                    if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                        let _ = nvl::send_dlcmd(eng, link, cmd, |us| unsafe {
                            nv_rs_os_busy_us(us);
                        });
                    }
                }
            }
        }
        // 1d. Init NVLTLC (`_nv038166rm`) + per-link NVLMIF (`_nv038151rm`) on newly-initialized
        //     GPUs, then request SWCFG/SAFE (0xf0014 / 0xf0024). Also nudge any non-active link
        //     on previously-initialized GPUs that dropped back to INIT (0) without touching PLL/PHY.
        //     Per `nvlink_initialize.c`, do NOT write TX_SAFE (0x64) before SWCFG.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            if !eng.nvlink_phy_init_done {
                for link in 0..6u8 {
                    let st = nvl::link_state(eng, link);
                    nvl::init_tlc(eng, link);
                    nvl::init_mif(eng, link);
                    if st == nvl::LINK_STATE_ACTIVE {
                        nvl::request_active_to_safe(eng, link);
                    } else if st != nvl::LINK_STATE_SWCFG {
                        nvl::request_safe_state(eng, link);
                    }
                }
                eng.nvlink_phy_init_done = true;
            } else {
                for link in 0..6u8 {
                    if !eng.nvlink_links[link as usize].active
                        && nvl::link_state(eng, link) == nvl::LINK_STATE_INIT
                    {
                        nvl::request_safe_state(eng, link);
                    }
                }
            }
        }
        // Wait 100 ms for newly paired physical links to complete HWCFG -> SAFE (SWCFG == 2).
        for _ in 0..100u32 {
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 2. Write unique AN0 discovery tokens on every SAFE non-ACTIVE link.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                if !eng.nvlink_links[link as usize].active
                    && nvl::link_state(eng, link) == nvl::LINK_STATE_SWCFG
                {
                    let tok = nvl::make_discovery_token(gid, link);
                    let _ = nvl::write_discovery_token(eng, link, tok, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        for _ in 0..20u32 {
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 3. Read AN0 discovery tokens and record newly discovered remote peers.
        let mut newly_discovered = false;
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                if !eng.nvlink_links[link as usize].active
                    && nvl::link_state(eng, link) == nvl::LINK_STATE_SWCFG
                {
                    if let Some(tok) =
                        nvl::read_discovery_token(eng, link, |us| unsafe { nv_rs_os_busy_us(us) })
                    {
                        if let Some((rem_gpu, rem_link)) = nvl::parse_discovery_token(tok) {
                            if rem_gpu != gid {
                                eng.nvlink_links[link as usize].remote_gpu_id = rem_gpu;
                                eng.nvlink_links[link as usize].remote_link = rem_link;
                                newly_discovered = true;
                            }
                        }
                    }
                }
            }
        }
        if newly_discovered {
            // 3b. Run GV100 MINION link negotiation & equalization (`_nv038499rm` modes
            //     0x13/0x14/0x16 -> DLCMD 0x0d INITNEGOTIATE, 0x0e INITOPTIMIZE, 0x0f POST_INITOPTIMIZE)
            //     simultaneously across both ends of all newly discovered links before SAFE -> HS.
            for &dlcmd in &[
                nvl::DLCMD_INITNEGOTIATE,
                nvl::DLCMD_INITOPTIMIZE,
                nvl::DLCMD_POST_INITOPTIMIZE,
            ] {
                for eng in self.engines.iter_mut() {
                    if !(eng.active && eng.nvlink_ready) {
                        continue;
                    }
                    for link in 0..6u8 {
                        let info = eng.nvlink_links[link as usize];
                        if !info.active && info.remote_gpu_id != 0 {
                            nvl::start_dlcmd(eng, link, dlcmd);
                        }
                    }
                }
                for _ in 0..500u32 {
                    let mut all_ready = true;
                    for eng in self.engines.iter_mut() {
                        if !(eng.active && eng.nvlink_ready) {
                            continue;
                        }
                        for link in 0..6u8 {
                            let info = eng.nvlink_links[link as usize];
                            if !info.active && info.remote_gpu_id != 0 {
                                if !nvl::dlcmd_is_ready(eng, link) {
                                    all_ready = false;
                                }
                            }
                        }
                    }
                    if all_ready {
                        break;
                    }
                    unsafe { nv_rs_os_busy_us(1000) };
                }
            }

            // 4a. Issue NON-BLOCKING sublink SAFE -> HS (0x04) simultaneously on all discovered links.
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        nvl::start_sublink_hs(eng, link);
                    }
                }
            }
            // Poll SUBLINK_CHANGE status (bits 1:0 == 0 -> DONE, 1 -> BUSY, 2 -> FAULT, `_nv038539rm`)
            // up to 500 ms before SAFE -> ACTIVE.
            for _ in 0..500u32 {
                let mut all_hs = true;
                for eng in self.engines.iter_mut() {
                    if !(eng.active && eng.nvlink_ready) {
                        continue;
                    }
                    for link in 0..6u8 {
                        let info = eng.nvlink_links[link as usize];
                        if !info.active && info.remote_gpu_id != 0 {
                            if (nvl::sublink_change_status(eng, link) & 0x3) == 1 {
                                all_hs = false;
                            }
                        }
                    }
                }
                if all_hs {
                    break;
                }
                unsafe { nv_rs_os_busy_us(1000) };
            }
            // 4b. Issue NON-BLOCKING link SAFE -> ACTIVE (0xf0034) simultaneously on all discovered links.
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        nvl::request_active_state(eng, link);
                    }
                }
            }

            // 5. Poll up to 500 ms until discovered links reach ACTIVE (state == 3).
            for _ in 0..500u32 {
                let mut all_up = true;
                for eng in self.engines.iter_mut() {
                    if !(eng.active && eng.nvlink_ready) {
                        continue;
                    }
                    for link in 0..6u8 {
                        let info = eng.nvlink_links[link as usize];
                        if !info.active && info.remote_gpu_id != 0 {
                            if nvl::link_state(eng, link) != nvl::LINK_STATE_ACTIVE {
                                all_up = false;
                            }
                        }
                    }
                }
                if all_up {
                    break;
                }
                unsafe { nv_rs_os_busy_us(1000) };
            }

            // 6. Finalize active flags and log every newly trained link.
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                let gid = eng.gpu_id;
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        let st = nvl::link_state(eng, link);
                        if st == nvl::LINK_STATE_ACTIVE {
                            eng.nvlink_links[link as usize].active = true;
                        } else {
                            eng.nvlink_links[link as usize].remote_gpu_id = 0;
                            eng.nvlink_links[link as usize].remote_link = 0;
                        }
                        unsafe {
                            nv_rs_nvlink_link_log(
                                gid,
                                u32::from(link),
                                info.remote_gpu_id,
                                u32::from(info.remote_link),
                                u32::from(st),
                                u32::from(nvl::LINK_STATE_ACTIVE),
                            );
                        }
                    }
                }
            }
        }

        // 7. Reprogram GV100 CE PCE2LCE topology for the actual discovered peer count,
        //    including retrying any previously unconfirmed switch independently of new discovery.
        self.reconfigure_ce_topologies(runlists, &mut |_| {});
    }

    /// Returns `true` if any active NVLink-ready engine still has an unconfirmed CE topology
    /// switch, dirty CE hardware state, pending scheduler restoration, runlist resubmission,
    /// or scrubber restart.
    pub fn any_ce_topology_pending(&self) -> bool {
        self.engines.iter().any(|eng| {
            eng.active
                && eng.nvlink_ready
                && Self::has_pending_ce_topology(eng)
        })
    }

    fn has_pending_ce_topology(eng: &LiveEngine) -> bool {
        eng.ce_topo_switch_pending
            || eng.ce_topo_hw_dirty
            || eng.ce_topo_resubmit_mask != 0
            || eng.ce_topo_gr0_sched_restore.is_some()
            || eng.ce_topo_async_sched_restore_mask != 0
            || eng.ce_topo_deferred_resubmit_mask != 0
            || eng.ce_topo_restart_scrub
            || eng.scrub_ce.pending_sched_restore_mask != 0
    }

    fn read_bar0_valid(eng: &LiveEngine, reg: u64) -> Option<u32> {
        let v = eng.pci_read32_checked(reg).ok()?;
        if v == u32::MAX || (v >> 20) == 0xbad {
            None
        } else {
            Some(v)
        }
    }

    /// Returns `NV_PFIFO_SCHED_DISABLE` (`0x2630`) bits currently held by RMAPI/CE
    /// recovery on `gpu_id` so HBM pause release never clears bits owned by CE/RC recovery.
    #[cfg(not(nv_rs_edu_guest))]
    pub fn other_sched_held_mask(&self, gpu_id: u32) -> u32 {
        let Some(eng) = self.engines.iter().find(|e| e.active && e.gpu_id == gpu_id) else {
            return 0;
        };
        let mut mask = eng.scrub_ce.pending_sched_restore_mask
            | eng.ce_topo_async_sched_restore_mask
            | eng.ce_topo_unexposed_async_mask;
        if eng.ce_topo_hw_dirty {
            // Async CE runlists 6..=12 (`GV100_ASYNC_CE_RUNLIST_MASK`).
            mask |= 0x1fc0;
        }
        if eng.ce_topo_gr0_sched_restore.is_some() {
            mask |= 1;
        }
        mask
    }

    fn restore_sched_disable_bit(eng: &LiveEngine, bit: u32, disabled: bool) -> bool {
        if !disabled && (eng.hbm_sched_held() & bit) != 0 {
            return false;
        }
        let Some(sched_now) = Self::read_bar0_valid(eng, SCHED_DISABLE_REG) else {
            return false;
        };
        let want = if disabled {
            sched_now | bit
        } else {
            sched_now & !bit
        };
        if eng.pci_write32_checked(SCHED_DISABLE_REG, want).is_err() {
            return false;
        }
        Self::read_bar0_valid(eng, SCHED_DISABLE_REG)
            .is_some_and(|after| ((after & bit) != 0) == disabled)
    }

    fn finish_gr0_sched_restore(eng: &mut LiveEngine, orig_gr0_disabled: bool) {
        eng.ce_topo_gr0_sched_restore = None;
        if (eng.ce_topo_deferred_resubmit_mask & 1) != 0 {
            eng.ce_topo_deferred_resubmit_mask &= !1;
            if !orig_gr0_disabled {
                eng.ce_topo_resubmit_mask |= 1;
            }
        }
    }
    /// Retries any pending GV100 CE topology switch, failed CE reset recovery, unconfirmed
    /// runlist resubmission, or scrubber restart on active engines without requiring another
    /// GPU activation pass. Invokes `on_ce_changed(gpu_id)` for each GPU whose CE hardware
    /// map changed or remained dirty so RMAPI facts are reconciled.
    #[inline(never)]
    pub fn retry_pending_ce_topology(
        &mut self,
        runlists: &dyn RunlistOwner,
        mut on_ce_changed: impl FnMut(u32),
    ) {
        if self.any_ce_topology_pending() {
            self.reconfigure_ce_topologies(runlists, &mut on_ce_changed);
        }
    }

    #[inline(never)]
    fn reconfigure_ce_topologies(
        &mut self,
        runlists: &dyn RunlistOwner,
        on_ce_changed: &mut impl FnMut(u32),
    ) {
        use nv_rs_core::gpu::nvlink_gv100 as nvl;
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            let mut peer_ids = [0u32; 6];
            let mut peer_counts = [0u32; 6];
            let mut num_peers = 0usize;
            for link in 0..6usize {
                let info = eng.nvlink_links[link];
                if info.active && info.remote_gpu_id != 0 {
                    let mut found = false;
                    for p in 0..num_peers {
                        if peer_ids[p] == info.remote_gpu_id {
                            peer_counts[p] += 1;
                            found = true;
                            break;
                        }
                    }
                    if !found && num_peers < 6 {
                        peer_ids[num_peers] = info.remote_gpu_id;
                        peer_counts[num_peers] = 1;
                        num_peers += 1;
                    }
                }
            }
            let has_pending_recovery = Self::has_pending_ce_topology(eng);
            if num_peers > 0 || has_pending_recovery {
                let mut max_links = 0u32;
                for p in 0..num_peers {
                    if peer_counts[p] > max_links {
                        max_links = peer_counts[p];
                    }
                }
                let fused_off = nvl::nvlink_is_fused_off(eng);
                let topo =
                    nvl::select_gv100_pce2lce_topology(fused_off, 0, max_links, num_peers as u32);
                let exposed_async = ((topo.expose_ce_mask & 0xfc) >> 2) << 6;
                let mut topo_key = 0u64;
                for i in 0..9usize {
                    topo_key |= u64::from(topo.pce2lce[i] & 0xf) << (i * 4);
                }
                // First reconcile any outstanding channel RC scheduler-disable holds whose
                // runlist no longer has bound/retiring client, UVM, or scrubber entries so
                // safe retirement always restores the runlist before topology clears pending state.
                if eng.scrub_ce.pending_sched_restore_mask != 0 {
                    let pending = eng.scrub_ce.pending_sched_restore_mask;
                    let orig = eng.scrub_ce.pending_sched_orig_mask;
                    for rl in 0..13u32 {
                        let bit = 1u32 << rl;
                        if (pending & bit) == 0 {
                            continue;
                        }
                        let scrub_busy = rl == SCRUB_RUNLIST
                            && (eng.scrub_ce.active || eng.scrub_ce.retire_pending);
                        let uvm_busy = !eng.uvm_rl_entries[rl as usize].is_empty();
                        if scrub_busy || uvm_busy || runlists.has_client_entries(gid, rl) {
                            continue;
                        }
                        // While CE hardware is dirty after an unconfirmed topology switch,
                        // topology recovery still owns keeping async CE runlists (6..=12)
                        // disabled until the map is verified: release the RC hold once the
                        // disable bit is confirmed set without re-enabling the runlist.
                        let is_async_ce = (6..=12).contains(&rl);
                        if eng.ce_topo_hw_dirty && is_async_ce {
                            if Self::read_bar0_valid(eng, SCHED_DISABLE_REG)
                                .is_some_and(|s| (s & bit) != 0)
                            {
                                eng.scrub_ce.pending_sched_restore_mask &= !bit;
                                eng.scrub_ce.pending_sched_orig_mask &= !bit;
                            }
                            continue;
                        }
                        let orig_disabled = (orig & bit) != 0;
                        if Self::restore_sched_disable_bit(eng, bit, orig_disabled) {
                            eng.scrub_ce.pending_sched_restore_mask &= !bit;
                            eng.scrub_ce.pending_sched_orig_mask &= !bit;
                        }
                    }
                }
                let needs_switch = eng.ce_topo_switch_pending
                    || eng.ce_topo_hw_dirty
                    || eng.ce_pce2lce_key != topo_key
                    || !nvl::gv100_pce2lce_matches(eng, topo);
                if needs_switch {
                    // Async LCEs 2..=8 map to GV100 runlists 6..=12 (`rl = 4 + lce`).
                    // Determine live CE runlist ownership from current RM channels (including
                    // `retire_pending` bound channels) plus active UVM paging channels rather
                    // than sticky `used_runlists`, so freed LCE6 channels do not block shrink
                    // and active UVM channels on runlist 7 are never misclassified as scrubber-only.
                    const GV100_ASYNC_CE_RUNLIST_MASK: u32 = 0x7fu32 << 6;
                    let scrub_owned = eng.scrub_ce.active || eng.scrub_ce.retire_pending;
                    let mut user_ce_runlists = 0u32;
                    for rl in 6..=12u32 {
                        let has_uvm = !eng.uvm_rl_entries[rl as usize].is_empty();
                        if runlists.has_client_entries(gid, rl) || has_uvm {
                            user_ce_runlists |= 1u32 << rl;
                        }
                    }
                    let removed_lces = (!topo.expose_ce_mask) & 0xff;
                    let removed_runlists = (removed_lces >> 2) << 6;
                    eng.ce_topo_switch_pending = true;
                    // Never shrink PCE2LCE out from under a client that currently owns a live
                    // or unretired channel on a soon-to-be-stubbed LCE (#735).
                    if (user_ce_runlists & removed_runlists) == 0 {
                        if eng.scrub_ce.active || eng.scrub_ce.init_retry_pending {
                            eng.ce_topo_restart_scrub = true;
                        }
                        let quiesced = !scrub_owned || eng.stop_scrub_ce(runlists);
                        if quiesced {
                            let gr_active_bit: u32 = if runlists.has_client_entries(gid, 0) {
                                1
                            } else {
                                0
                            };
                            let disable_mask = GV100_ASYNC_CE_RUNLIST_MASK | gr_active_bit;
                            let sched0_opt = Self::read_bar0_valid(eng, SCHED_DISABLE_REG);
                            let mut preempt_ok = false;
                            if let Some(sched0) = sched0_opt {
                                if gr_active_bit != 0 && eng.ce_topo_gr0_sched_restore.is_none() {
                                    // Record the true original GR0 disable bit: when channel RC
                                    // already holds bit 0, derive from `pending_sched_orig_mask`;
                                    // when HBM itself paused an enabled GR0, treat it as enabled
                                    // rather than recording HBM's temporary pause as original.
                                    let orig_gr0_disabled =
                                        if (eng.scrub_ce.pending_sched_restore_mask & 1) != 0 {
                                            (eng.scrub_ce.pending_sched_orig_mask & 1) != 0
                                        } else if (eng.hbm_sched_pause_owned() & 1) != 0 {
                                            false
                                        } else {
                                            (sched0 & 1) != 0
                                        };
                                    eng.ce_topo_gr0_sched_restore = Some(orig_gr0_disabled);
                                }
                                preempt_ok = eng
                                    .pci_write32_checked(SCHED_DISABLE_REG, sched0 | disable_mask)
                                    .is_ok();
                                if preempt_ok {
                                    preempt_ok = Self::read_bar0_valid(eng, SCHED_DISABLE_REG)
                                        .is_some_and(|s| (s & disable_mask) == disable_mask);
                                }
                                if preempt_ok {
                                    let active_to_preempt = user_ce_runlists | gr_active_bit;
                                    if active_to_preempt != 0 {
                                        preempt_ok = false;
                                        // Record the resubmit obligation before issuing the
                                        // preempt write so even a preempt timeout, bus-error
                                        // write, or failed map switch resubmits any affected
                                        // runlists once their scheduler bits are restored.
                                        eng.ce_topo_deferred_resubmit_mask |= active_to_preempt;
                                        if eng
                                            .pci_write32_checked(
                                                RUNLIST_PREEMPT_REG,
                                                active_to_preempt,
                                            )
                                            .is_ok()
                                        {
                                            for _ in 0..20_000u32 {
                                                let Some(v) =
                                                    Self::read_bar0_valid(eng, RUNLIST_PREEMPT_REG)
                                                else {
                                                    break;
                                                };
                                                if (v & active_to_preempt) == 0 {
                                                    preempt_ok = true;
                                                    break;
                                                }
                                                unsafe { nv_rs_os_busy_us(1) };
                                            }
                                        }
                                    }
                                }
                            }
                            if preempt_ok {
                                // Mark hardware dirty before touching PMC_ENABLE / PCE2LCE so
                                // CE queries never publish `Loaded` until reset release and
                                // scheduling restoration are confirmed.
                                eng.ce_topo_hw_dirty = true;
                                on_ce_changed(gid);
                                let switched = {
                                    let mut checked_io = CheckedBar0Io(eng);
                                    nvl::reset_and_configure_gv100_ce_pce2lce(
                                        &mut checked_io,
                                        topo,
                                        |us| unsafe { nv_rs_os_busy_us(us) },
                                    )
                                    .is_ok()
                                };
                                if switched {
                                    // Honor any outstanding channel RC scheduler-disable holds:
                                    // never clear a bit still owned by RC recovery.
                                    let rc_held =
                                        eng.scrub_ce.pending_sched_restore_mask | eng.hbm_sched_held();
                                    let confirmed_async = exposed_async & !rc_held;
                                    let gr0_restore = if (rc_held & 1) == 0 {
                                        eng.ce_topo_gr0_sched_restore
                                    } else {
                                        None
                                    };
                                    let mut sched_ok = false;
                                    if let Some(sched_now) =
                                        Self::read_bar0_valid(eng, SCHED_DISABLE_REG)
                                    {
                                        let mut target_sched =
                                            (sched_now & !confirmed_async) | rc_held;
                                        if let Some(orig_gr0_disabled) = gr0_restore {
                                            if orig_gr0_disabled {
                                                target_sched |= 1;
                                            } else {
                                                target_sched &= !1;
                                            }
                                        }
                                        if eng
                                            .pci_write32_checked(SCHED_DISABLE_REG, target_sched)
                                            .is_ok()
                                        {
                                            if let Some(after) =
                                                Self::read_bar0_valid(eng, SCHED_DISABLE_REG)
                                            {
                                                let async_ok = (after & confirmed_async) == 0;
                                                let gr0_ok = match gr0_restore {
                                                    Some(orig_disabled) => {
                                                        ((after & 1) != 0) == orig_disabled
                                                    }
                                                    None => true,
                                                };
                                                sched_ok = async_ok && gr0_ok;
                                            }
                                        }
                                    }
                                    if sched_ok {
                                        eng.ce_pce2lce_key = topo_key;
                                        // Hardware map verification and non-held scheduler
                                        // restoration succeeded: mark the hardware switch itself
                                        // complete so subsequent escapes do not re-stop the
                                        // scrubber or preempt active runlists while waiting for
                                        // any surviving channel RC holds to clear. Deferred
                                        // scheduler restores and their runlist resubmissions are
                                        // retried independently below.
                                        eng.ce_topo_hw_dirty = false;
                                        eng.ce_topo_switch_pending = false;
                                        let deferred_async = exposed_async & rc_held;
                                        let deferred_gr0 = if (rc_held & 1) != 0
                                            && eng.ce_topo_gr0_sched_restore == Some(false)
                                        {
                                            1
                                        } else {
                                            0
                                        };
                                        let deferred_mask = deferred_async | deferred_gr0;
                                        eng.ce_topo_async_sched_restore_mask = deferred_async;
                                        eng.ce_topo_unexposed_async_mask =
                                            GV100_ASYNC_CE_RUNLIST_MASK & !exposed_async;
                                        if (rc_held & 1) == 0 {
                                            eng.ce_topo_gr0_sched_restore = None;
                                        }
                                        // Track all preempted client/UVM/GR runlists for
                                        // confirmed resubmission once their scheduler bit is
                                        // restored (immediately or after RC hold release), and
                                        // prune obsolete obligations now that the new map committed.
                                        let preempted = user_ce_runlists | gr_active_bit;
                                        let reenable_mask = confirmed_async
                                            | if gr0_restore == Some(false) { 1 } else { 0 };
                                        eng.ce_topo_resubmit_mask = (eng.ce_topo_resubmit_mask
                                            & (exposed_async | 1))
                                            | ((preempted | eng.ce_topo_deferred_resubmit_mask)
                                                & reenable_mask);
                                        eng.ce_topo_deferred_resubmit_mask =
                                            (eng.ce_topo_deferred_resubmit_mask | preempted)
                                                & deferred_mask;
                                    }
                                } else if let Some(orig_gr0_disabled) =
                                    eng.ce_topo_gr0_sched_restore
                                {
                                    // Unconfirmed reset: keep `ce_topo_hw_dirty` and
                                    // `ce_topo_switch_pending` set with CE runlists stopped;
                                    // restore GR0 only when not held by channel RC recovery.
                                    if ((eng.scrub_ce.pending_sched_restore_mask
                                        | eng.hbm_sched_held())
                                        & 1)
                                        == 0
                                        && Self::restore_sched_disable_bit(
                                            eng,
                                            1,
                                            orig_gr0_disabled,
                                        )
                                    {
                                        Self::finish_gr0_sched_restore(eng, orig_gr0_disabled);
                                    }
                                }
                            } else if let Some(sched0) = sched0_opt {
                                // Preempt or disable confirmation failed: restore prior scheduling
                                // bits not currently held by channel RC recovery and verify before
                                // treating hardware as clean.
                                let rc_held = eng.scrub_ce.pending_sched_restore_mask | eng.hbm_sched_held();
                                let restore_target = sched0 | rc_held;
                                let verify_mask = disable_mask & !rc_held;
                                let restore_after = if eng
                                    .pci_write32_checked(SCHED_DISABLE_REG, restore_target)
                                    .is_ok()
                                {
                                    Self::read_bar0_valid(eng, SCHED_DISABLE_REG).filter(|&after| {
                                        (after & verify_mask) == (restore_target & verify_mask)
                                    })
                                } else {
                                    None
                                };
                                if let Some(after) = restore_after {
                                    // Promote any preempted async CE runlists whose scheduler bits
                                    // were confirmed restored to enabled, and drop any that were
                                    // already disabled before this attempt.
                                    let restored_async_enabled =
                                        verify_mask & GV100_ASYNC_CE_RUNLIST_MASK & !sched0;
                                    let promote =
                                        eng.ce_topo_deferred_resubmit_mask & restored_async_enabled;
                                    eng.ce_topo_deferred_resubmit_mask &=
                                        !(promote | (verify_mask & GV100_ASYNC_CE_RUNLIST_MASK & sched0));
                                    eng.ce_topo_resubmit_mask |= promote;
                                    if (rc_held & 1) == 0 {
                                        if let Some(orig_gr0_disabled) =
                                            eng.ce_topo_gr0_sched_restore
                                        {
                                            if ((after & 1) != 0) == orig_gr0_disabled {
                                                Self::finish_gr0_sched_restore(
                                                    eng,
                                                    orig_gr0_disabled,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    eng.ce_topo_hw_dirty = true;
                                    on_ce_changed(gid);
                                }
                            }
                        }
                    }
                }
                // Independently retry any unresolved GR0 or exposed-async-CE scheduler restore
                // obligations (once not held by channel RC recovery), post-switch runlist
                // resubmissions, and pending scrubber restarts without repeating the hardware
                // topology switch. GR0 is restored and resubmitted even while CE hardware is
                // dirty so a failed CE reset does not leave graphics stalled.
                if let Some(orig_gr0_disabled) = eng.ce_topo_gr0_sched_restore {
                    if ((eng.scrub_ce.pending_sched_restore_mask | eng.hbm_sched_held()) & 1) == 0
                        && Self::restore_sched_disable_bit(eng, 1, orig_gr0_disabled)
                    {
                        Self::finish_gr0_sched_restore(eng, orig_gr0_disabled);
                    }
                }
                if !eng.ce_topo_hw_dirty && eng.ce_topo_async_sched_restore_mask != 0 {
                    // Do not prune deferred masks against an uncommitted target topology:
                    // obsolete obligations are discarded only when a new topology commits.
                    let rc_held = eng.scrub_ce.pending_sched_restore_mask | eng.hbm_sched_held();
                    let ready = eng.ce_topo_async_sched_restore_mask & !rc_held;
                    if ready != 0 {
                        if let Some(sched_now) = Self::read_bar0_valid(eng, SCHED_DISABLE_REG) {
                            let target_sched = (sched_now & !ready) | rc_held;
                            if eng
                                .pci_write32_checked(SCHED_DISABLE_REG, target_sched)
                                .is_ok()
                                && Self::read_bar0_valid(eng, SCHED_DISABLE_REG)
                                    .is_some_and(|after| (after & ready) == 0)
                            {
                                eng.ce_topo_async_sched_restore_mask &= !ready;
                                let promote = eng.ce_topo_deferred_resubmit_mask & ready;
                                eng.ce_topo_deferred_resubmit_mask &= !promote;
                                eng.ce_topo_resubmit_mask |= promote;
                            }
                        }
                    }
                }
                if !eng.ce_topo_hw_dirty && eng.ce_topo_deferred_resubmit_mask != 0 {
                    let rc_held = eng.scrub_ce.pending_sched_restore_mask | eng.hbm_sched_held();
                    let gr0_mask = if eng.ce_topo_gr0_sched_restore.is_some() {
                        !1u32
                    } else {
                        !0u32
                    };
                    let unblocked = eng.ce_topo_deferred_resubmit_mask
                        & !rc_held
                        & !eng.ce_topo_async_sched_restore_mask
                        & gr0_mask;
                    if unblocked != 0 {
                        eng.ce_topo_deferred_resubmit_mask &= !unblocked;
                        eng.ce_topo_resubmit_mask |= unblocked;
                    }
                }
                if eng.ce_topo_resubmit_mask != 0 {
                    let rc_held = eng.scrub_ce.pending_sched_restore_mask | eng.hbm_sched_held();
                    let mut remaining = 0u32;
                    for rl in 0..13u32 {
                        let bit = 1u32 << rl;
                        if (eng.ce_topo_resubmit_mask & bit) == 0 {
                            continue;
                        }
                        let blocked = (rc_held & bit) != 0
                            || (rl != 0 && eng.ce_topo_hw_dirty)
                            || (rl == 0 && eng.ce_topo_gr0_sched_restore.is_some());
                        if blocked || runlists.submit_runlist(eng, gid, rl) != status::OK {
                            remaining |= bit;
                        }
                    }
                    eng.ce_topo_resubmit_mask = remaining;
                }
                if !eng.ce_topo_hw_dirty && eng.ce_topo_restart_scrub {
                    let scrub_bit = 1u32 << SCRUB_RUNLIST;
                    let scrub_held = ((eng.scrub_ce.pending_sched_restore_mask
                        | eng.hbm_sched_held())
                        & scrub_bit)
                        != 0;
                    if !scrub_held && (!eng.scrub_ce.retire_pending || eng.stop_scrub_ce(runlists))
                    {
                        eng.init_scrub_ce(runlists);
                        if eng.scrub_ce.active {
                            eng.ce_topo_restart_scrub = false;
                        }
                    }
                }
            }
        }
    }

    /// Returns the 6-bit mask of ACTIVE NVLinks from `local_gpu` to `remote_gpu`.
    pub fn nvlink_mask_between(&self, local_gpu: u32, remote_gpu: u32) -> u8 {
        let Some(eng) = self.by_gpu(local_gpu) else {
            return 0;
        };
        let mut mask = 0u8;
        for (idx, link) in eng.nvlink_links.iter().enumerate() {
            if link.active && link.remote_gpu_id == remote_gpu {
                mask |= 1u8 << idx;
            }
        }
        mask
    }

    /// Reads the 11 GV100 CE mapping registers (`PCE2LCE(0..8)` + `GRCE(0..1)`) with a bounded
    /// 3-attempt retry so a single transient BAR0 read hiccup does not invalidate the mapping.
    fn read_ce_snapshot_words(eng: &LiveEngine) -> Option<[u32; 11]> {
        if eng.pci.is_null()
            || eng.ce_topo_hw_dirty
            || eng.ce_topo_resubmit_mask != 0
            || eng.ce_topo_gr0_sched_restore.is_some()
            || eng.ce_topo_async_sched_restore_mask != 0
            || eng.ce_topo_deferred_resubmit_mask != 0
            || eng.scrub_ce.pending_sched_restore_mask != 0
        {
            return None;
        }
        let ce_regs = nv_rs_core::rmapi::providers::kernel_ce::REGISTERS;
        for attempt in 0..3u32 {
            let mut ce_words = [0u32; 11];
            let mut ce_valid = true;
            for (i, &reg) in ce_regs.iter().enumerate() {
                match Self::read_bar0_valid(eng, u64::from(reg)) {
                    Some(v) => ce_words[i] = v,
                    None => {
                        ce_valid = false;
                        break;
                    }
                }
            }
            if ce_valid {
                return Some(ce_words);
            }
            if attempt < 2 {
                unsafe { nv_rs_os_busy_us(10) };
            }
        }
        None
    }

    /// Iterates over all active engines with their `(gpu_id, active_mask, links, ce_words)`.
    /// `ce_words` is `None` whenever bounded CE register snapshot reads fail or return
    /// `u32::MAX` (bus loss) so callers never publish an unreadable snapshot as `CeState::Loaded`.
    /// Reads the live BAR0 CE register snapshot for `gpu_id` if its runtime engine is active.
    pub fn ce_snapshot_for_gpu(&self, gpu_id: u32) -> Option<[u32; 11]> {
        self.by_gpu(gpu_id).and_then(Self::read_ce_snapshot_words)
    }

    pub fn for_each_nvlink_state(
        &self,
        mut f: impl FnMut(
            u32,
            u32,
            [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo; 6],
            Option<[u32; 11]>,
        ),
    ) {
        for eng in self.engines.iter() {
            if !eng.active {
                continue;
            }
            let mut mask = 0u32;
            for (idx, link) in eng.nvlink_links.iter().enumerate() {
                if link.active {
                    mask |= 1u32 << idx;
                }
            }
            let ce_words = Self::read_ce_snapshot_words(eng);
            f(eng.gpu_id, mask, eng.nvlink_links, ce_words);
        }
    }

    #[inline(never)]
    pub fn service_interrupts_for_gpu(&mut self, gpu_id: u32) {
        if let Some(eng) = self.by_gpu_mut(gpu_id) {
            eng.service_interrupts();
        }
    }

    /// Programs one direction of the GV100 hardware PCIe P2P Mailbox (`_nv039581rm` ->
    /// `_nv018646rm` on `local`, `_nv018649rm` + `_nv039666rm` on `remote`).
    #[inline(never)]
    fn program_p2p_mailbox_one_way(
        local: &LiveEngine,
        bar0_l: u64,
        peer_l: u8,
        remote: &LiveEngine,
        bar0_r: u64,
        bar1_r: u64,
        peer_r: u8,
    ) {
        let local_to_remote = bar0_l.wrapping_add(0x13_9000);
        let remote_to_local = bar0_r.wrapping_add(0x13_9000);
        let remote_bar1_off = u64::from(peer_r) * 0x1_0000;
        let wmbox_addr = bar1_r.wrapping_add(remote_bar1_off);
        let off_l = u64::from(peer_l) * 0x40;
        let off_r = u64::from(peer_r) * 0x40;

        // 1. `0x20800a71` -> `_nv018646rm` (`busSetupMailboxLocal_GP100`/`GV100`) on `local`:
        let rreqmb = remote_to_local.wrapping_add(off_r).wrapping_add(0x68);
        let wreqmb = remote_to_local.wrapping_add(off_r).wrapping_add(0x70);
        local.wr32(0x13_9048 + off_l, rreqmb as u32);
        local.wr32(0x13_904c + off_l, (rreqmb >> 32) as u32);
        local.wr32(0x13_9050 + off_l, wmbox_addr as u32);
        local.wr32(0x13_9054 + off_l, (wmbox_addr >> 32) as u32);
        local.wr32(0x13_9058 + off_l, wreqmb as u32);
        local.wr32(0x13_905c + off_l, (wreqmb >> 32) as u32);
        let local_wmbox_lo = local.rd32(0x13_9040 + off_l);
        let local_wmbox_hi = local.rd32(0x13_9044 + off_l);
        let local_wmbox = (u64::from(local_wmbox_hi) << 32) | u64::from(local_wmbox_lo);

        // 2. `0x20800a72` -> `_nv018649rm` (`busSetupMailboxRemote_GP100`/`GV100`) on `remote`:
        let bar1_slot_cfg = (((remote_bar1_off >> 16) as u32) * 2) & 0x7_fffe;
        let rresp = local_to_remote
            .wrapping_add(0x1000)
            .wrapping_add(u64::from(peer_l) * 0x100);
        remote.wr32(0x13_9064 + off_r, bar1_slot_cfg);
        remote.wr32(0x13_92fc + off_r, rresp as u32);
        remote.wr32(0x13_9300 + off_r, (rresp >> 32) as u32);

        // 3. `_nv039666rm` (`kbusWriteP2PMailbox_GP100`/`GV100`) on `remote`:
        let _ = remote.rd32(0x13_9068 + off_r);
        remote.wr32(0x13_9068 + off_r, local_wmbox as u32);
        remote.wr32(0x13_906c + off_r, (local_wmbox >> 32) as u32);
    }

    /// Returns the assigned hardware peer ID (`0..7`) on `local_gpu` targeting `remote_gpu`,
    /// if a PCIe P2P Mailbox link is already active.
    pub fn peer_id_for(&self, local_gpu: u32, remote_gpu: u32) -> Option<u8> {
        let eng = self.by_gpu(local_gpu)?;
        eng.p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == remote_gpu && s.refcount > 0)
            .map(|idx| idx as u8)
    }

    /// Allocates peer IDs and programs the bidirectional GV100 hardware PCIe P2P Mailbox
    /// (`_nv039348rm` -> `_nv039581rm` in both directions) between `gpu_a` and `gpu_b`.
    #[inline(never)]
    pub fn setup_p2p_mailbox(
        &mut self,
        gpu_a: u32,
        bar0_a: u64,
        bar1_a: u64,
        gpu_b: u32,
        bar0_b: u64,
        bar1_b: u64,
    ) -> Option<(u8, u8)> {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let idx_a = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_a)?;
        let idx_b = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_b)?;
        if idx_a == idx_b {
            return None;
        }
        if let Some(peer_a) = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == gpu_b && s.refcount > 0)
        {
            let peer_b = self.engines[idx_a].p2p_peers[peer_a].remote_peer_id as usize;
            if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                self.engines[idx_a].p2p_peers[peer_a].refcount = self.engines[idx_a].p2p_peers
                    [peer_a]
                    .refcount
                    .saturating_add(1);
                self.engines[idx_b].p2p_peers[peer_b].refcount = self.engines[idx_b].p2p_peers
                    [peer_b]
                    .refcount
                    .saturating_add(1);
                return Some((peer_a as u8, peer_b as u8));
            }
        }
        let peer_a = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == 0)? as u8;
        let peer_b = self.engines[idx_b]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == 0)? as u8;

        let mask_a = self.nvlink_mask_between(gpu_a, gpu_b);
        let mask_b = self.nvlink_mask_between(gpu_b, gpu_a);
        let use_nvlink = mask_a != 0 && mask_b != 0;

        if use_nvlink {
            let apply_hshub =
                |eng: &mut LiveEngine, peer_id: u8, link_mask: u8| -> (u32, u32, u32) {
                    use nv_rs_core::gpu::nvlink_gv100 as nvl;
                    let mask = u32::from(link_mask & nvl::GV100_LINK_MASK);
                    let mut c0 = eng.rd32(u64::from(nvl::HSHUB_CONFIG0));
                    let mut c1 = eng.rd32(u64::from(nvl::HSHUB_CONFIG1));
                    let mut c2 = eng.rd32(u64::from(nvl::HSHUB_CONFIG2));
                    let c6 = eng.rd32(0x001f_bc18);
                    c0 &= !(1u32 << (16 + u32::from(peer_id)));
                    if peer_id < 4 {
                        let shift = u32::from(peer_id) * 8;
                        c1 = (c1 & !(0xffu32 << shift)) | (mask << shift);
                    } else {
                        let shift = u32::from(peer_id - 4) * 8;
                        c2 = (c2 & !(0xffu32 << shift)) | (mask << shift);
                    }
                    let rc = unsafe { nv_rs_runtime_request_hshub_update(eng.pci, c0, c1, c2, c6) };
                    if rc != 0 {
                        // Fallback direct write when PMU is not booted/enforcing priv level.
                        let _ = nvl::program_hshub_peer(eng, peer_id, link_mask);
                    }
                    let _ = nvl::set_use_nvlink_peer(eng, peer_id, true);
                    (
                        eng.rd32(u64::from(nvl::HSHUB_CONFIG0)),
                        eng.rd32(u64::from(nvl::HSHUB_CONFIG1)),
                        eng.rd32(u64::from(nvl::HSHUB_NUM_ACTIVE_LTCS)),
                    )
                };
            let (c0a, c1a, c2a) = apply_hshub(&mut self.engines[idx_a], peer_a, mask_a);
            let (c0b, c1b, c2b) = apply_hshub(&mut self.engines[idx_b], peer_b, mask_b);
            unsafe {
                nv_rs_nvlink_hshub_log(gpu_a, u32::from(peer_a), u32::from(mask_a), c0a, c1a, c2a);
                nv_rs_nvlink_hshub_log(gpu_b, u32::from(peer_b), u32::from(mask_b), c0b, c1b, c2b);
            }
        } else {
            Self::program_p2p_mailbox_one_way(
                &self.engines[idx_a],
                bar0_a,
                peer_a,
                &self.engines[idx_b],
                bar0_b,
                bar1_b,
                peer_b,
            );
            Self::program_p2p_mailbox_one_way(
                &self.engines[idx_b],
                bar0_b,
                peer_b,
                &self.engines[idx_a],
                bar0_a,
                bar1_a,
                peer_a,
            );
        }

        self.engines[idx_a].p2p_peers[peer_a as usize] = P2pPeerSlot {
            remote_gpu_id: gpu_b,
            remote_peer_id: peer_b,
            refcount: 1,
            is_nvlink: use_nvlink,
        };
        self.engines[idx_b].p2p_peers[peer_b as usize] = P2pPeerSlot {
            remote_gpu_id: gpu_a,
            remote_peer_id: peer_a,
            refcount: 1,
            is_nvlink: use_nvlink,
        };
        Some((peer_a, peer_b))
    }

    /// Decrements the refcount on the P2P Mailbox link between `gpu_a` and `gpu_b` and
    /// tears down both hardware slots (`_nv018452rm`) when the refcount reaches 0.
    #[inline(never)]
    pub fn teardown_p2p_mailbox(&mut self, gpu_a: u32, gpu_b: u32) {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return;
        }
        let Some(idx_a) = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_a)
        else {
            return;
        };
        let Some(idx_b) = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_b)
        else {
            return;
        };
        if let Some(peer_a) = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == gpu_b && s.refcount > 0)
        {
            let peer_b = self.engines[idx_a].p2p_peers[peer_a].remote_peer_id as usize;
            let new_rc = self.engines[idx_a].p2p_peers[peer_a]
                .refcount
                .saturating_sub(1);
            self.engines[idx_a].p2p_peers[peer_a].refcount = new_rc;
            if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                self.engines[idx_b].p2p_peers[peer_b].refcount = new_rc;
            }
            if new_rc == 0 {
                let clear_hshub = |eng: &mut LiveEngine, peer_id: u8| {
                    use nv_rs_core::gpu::nvlink_gv100 as nvl;
                    if peer_id >= 8 {
                        return;
                    }
                    let mut c0 = eng.rd32(u64::from(nvl::HSHUB_CONFIG0));
                    let mut c1 = eng.rd32(u64::from(nvl::HSHUB_CONFIG1));
                    let mut c2 = eng.rd32(u64::from(nvl::HSHUB_CONFIG2));
                    let c6 = eng.rd32(u64::from(nvl::HSHUB_CONFIG6));
                    c0 |= 1u32 << (16 + u32::from(peer_id));
                    if peer_id < 4 {
                        c1 &= !(0xffu32 << (u32::from(peer_id) * 8));
                    } else {
                        c2 &= !(0xffu32 << (u32::from(peer_id - 4) * 8));
                    }
                    let rc = unsafe { nv_rs_runtime_request_hshub_update(eng.pci, c0, c1, c2, c6) };
                    if rc != 0 {
                        nvl::clear_hshub_peer(eng, peer_id);
                    }
                };
                if self.engines[idx_a].p2p_peers[peer_a].is_nvlink {
                    clear_hshub(&mut self.engines[idx_a], peer_a as u8);
                } else {
                    self.engines[idx_a].destroy_p2p_mailbox_slot(peer_a as u8);
                }
                self.engines[idx_a].p2p_peers[peer_a] = P2pPeerSlot::empty();
                if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                    if self.engines[idx_b].p2p_peers[peer_b].is_nvlink {
                        clear_hshub(&mut self.engines[idx_b], peer_b as u8);
                    } else {
                        self.engines[idx_b].destroy_p2p_mailbox_slot(peer_b as u8);
                    }
                    self.engines[idx_b].p2p_peers[peer_b] = P2pPeerSlot::empty();
                }
            }
        }
    }

    #[inline(never)]
    pub fn shutdown_quiesced(&mut self) -> bool {
        let mut retired = true;
        for eng in self.engines.iter_mut() {
            if eng.active {
                retired &= eng.deactivate();
            }
            if eng.has_retirement_work() || eng.runtime_bar1_reserved {
                retired = false;
            } else {
                eng.clear_and_free();
            }
        }
        retired
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn clear_and_free(&mut self) {
        for eng in self.engines.iter_mut() {
            eng.clear_and_free();
        }
    }

    #[inline(never)]
    pub fn flush_gpu_tlb_all(&mut self, pdb_phys: u64) {
        let _ = self.flush_gpu_tlb_completed(0, pdb_phys);
    }

    /// [`Self::flush_gpu_tlb_all`] / per-GPU TLB invalidate, telling whether it issued an
    /// invalidate to any engine and whether every one it issued completed ([`LiveEngine::flush_tlb`]:
    /// `false` on a timed-out poll or a failed register access).
    #[inline(never)]
    pub fn flush_gpu_tlb_completed(&mut self, gpu_id: u32, pdb_phys: u64) -> (bool, bool) {
        let mut issued = false;
        let mut completed = true;
        if pdb_phys == 0 {
            return (issued, completed);
        }
        if gpu_id != 0 {
            if let Some(eng) = self.by_gpu_mut(gpu_id) {
                issued = true;
                completed = eng.flush_tlb(pdb_phys);
            }
        } else {
            for eng in self.engines.iter_mut() {
                if eng.active {
                    issued = true;
                    completed &= eng.flush_tlb(pdb_phys);
                }
            }
        }
        (issued, completed)
    }
}

impl Engine for LiveEnginePool {
    fn present(&self, gpu: u32) -> bool {
        self.by_gpu(gpu).is_some()
    }

    fn kernel_ids(&mut self, gpu: u32) -> KernelIds {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.kernel_ids(gpu),
            None => KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 0,
            },
        }
    }

    fn engine_runlist(&mut self, gpu: u32, engine: u32) -> Option<u32> {
        self.by_gpu_mut(gpu)?.engine_runlist(gpu, engine)
    }

    fn ramfc_policy(&mut self, gpu: u32) -> RamfcPolicy {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.ramfc_policy(gpu),
            None => RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: Some(2),
                subdevice: 0,
            },
        }
    }

    fn timestamp(&mut self, gpu: u32) -> [u32; 2] {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.timestamp(gpu),
            None => [0, 0],
        }
    }

    fn dummy_page(&mut self, gpu: u32) -> Option<u64> {
        self.by_gpu_mut(gpu)?.dummy_page(gpu)
    }

    fn method_buffers_alloc(&mut self, gpu: u32, group: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.method_buffers_alloc(gpu, group),
            None => Err(status::INVALID_STATE),
        }
    }

    fn method_buffers_free(&mut self, gpu: u32, group: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.method_buffers_free(gpu, group);
        }
    }

    fn method_buffers_reuse(&mut self, gpu: u32, buffers: [u64; RUNQUEUES]) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.method_buffers_reuse(gpu, buffers);
        }
    }

    fn instance_alloc(&mut self, gpu: u32, channel: u32) -> Result<Instance, NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_alloc(gpu, channel),
            None => Err(status::INVALID_STATE),
        }
    }

    fn instance_free(&mut self, gpu: u32, channel: u32, instance: Instance) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_free(gpu, channel, instance);
        }
    }

    fn channel_retired(&mut self, _gpu: u32) {
        #[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
        crate::uvm_interface_ffi::notify_backing_retirement();
    }

    fn instance_begin(&mut self, gpu: u32, instance: Instance, phase: Phase) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_begin(gpu, instance, phase),
            None => status::INVALID_STATE,
        }
    }

    fn instance_end(&mut self, gpu: u32, instance: Instance, phase: Phase) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_end(gpu, instance, phase);
        }
    }

    fn instance_zero(&mut self, gpu: u32, instance: Instance, offset: u32, bytes: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_zero(gpu, instance, offset, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn instance_write(&mut self, gpu: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_write(gpu, instance, words),
            None => status::INVALID_STATE,
        }
    }

    fn instance_write64(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_write64(gpu, instance, offset, value),
            None => status::INVALID_STATE,
        }
    }

    fn instance_flush(&mut self, gpu: u32, instance: Instance) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_flush(gpu, instance);
        }
    }

    fn instance_modify(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_modify(gpu, instance, offset, clear, set),
            None => status::INVALID_STATE,
        }
    }

    fn userd_block_available(&self, gpu: u32, block: u32, owner: u64) -> bool {
        self.by_gpu(gpu).is_none_or(|engine| {
            !engine.has_pascal_userd_bar1()
                || unsafe { nv_rs_rmapi_userd_block_available(gpu, block, owner) }
        })
    }

    fn pascal_userd_slot(&self, gpu: u32, channel: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        self.by_gpu(gpu)
            .ok_or(status::NOT_SUPPORTED)?
            .pascal_userd_slot(gpu, channel)
    }

    fn clear_pascal_userd_block(&mut self, gpu: u32, userd: u64) -> NvStatus {
        self.by_gpu_mut(gpu)
            .map_or(status::INVALID_STATE, |engine| {
                engine.clear_pascal_userd_block(gpu, userd)
            })
    }

    fn userd_clear(&mut self, gpu: u32, address: u64, bytes: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.userd_clear(gpu, address, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn bind(&mut self, gpu: u32, channel: u32, word: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.bind(gpu, channel, word),
            None => status::INVALID_STATE,
        }
    }

    fn enable(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.enable(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn disable(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.disable(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn channel_idle(&mut self, gpu: u32, channel: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.channel_idle(gpu, channel);
        }
    }

    fn unbind(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.unbind(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn channel_status(&mut self, gpu: u32, channel: u32) -> u32 {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.channel_status(gpu, channel),
            None => 0,
        }
    }

    fn bus_flush(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.bus_flush(gpu);
        }
    }

    fn runlist_flush(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.runlist_flush(gpu);
        }
    }

    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_begin(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_wait(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_wait(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_prefix_entries(&self, gpu: u32, runlist: u32) -> usize {
        self.by_gpu(gpu)
            .map_or(0, |e| e.runlist_prefix_entries(gpu, runlist))
    }

    fn runlist_max_entries(&self, gpu: u32) -> usize {
        self.by_gpu(gpu)
            .map_or(0x2_0000 / 16, |e| e.runlist_max_entries(gpu))
    }

    fn runlist_group(&mut self, gpu: u32, header: [u32; 4]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_group(gpu, header),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_channel(&mut self, gpu: u32, entry: [u32; 4]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_channel(gpu, entry),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_submit(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_submit(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn timeslice_fields(&mut self, gpu: u32, microseconds: u64) -> Result<(u8, u8), NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.timeslice_fields(gpu, microseconds),
            None => Err(status::INVALID_STATE),
        }
    }

    fn set_timeslice(
        &mut self,
        gpu: u32,
        runlist: Option<u32>,
        group: u32,
        microseconds: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.set_timeslice(gpu, runlist, group, microseconds),
            None => status::INVALID_STATE,
        }
    }

    fn preempt_group(
        &mut self,
        gpu: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.preempt_group(gpu, group, wait, timeout_us),
            None => status::INVALID_STATE,
        }
    }

    fn rc_recover_preempt_timeout(
        &mut self,
        gpu: u32,
        runlist: u32,
        allow_shared_gr_reset: bool,
    ) -> bool {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.rc_recover_preempt_timeout_local(runlist, allow_shared_gr_reset),
            None => false,
        }
    }

    fn gr_reset_in_flight(&self, gpu: u32) -> bool {
        match self.by_gpu(gpu) {
            Some(e) => e.gr_reset_in_flight(gpu),
            None => false,
        }
    }

    fn video_notify_begin(&mut self, gpu: u32, address: u64, size: u64) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_notify_begin(gpu, address, size),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_write(
        &mut self,
        gpu: u32,
        address: u64,
        offset: u64,
        bytes: &[u8],
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_notify_write(gpu, address, offset, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_end(&mut self, gpu: u32, address: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.video_notify_end(gpu, address);
        }
    }

    fn video_object_alloc(
        &mut self,
        gpu: u32,
        channel: u32,
        runlist: u32,
        instance: Instance,
        class: u32,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_object_alloc(gpu, channel, runlist, instance, class),
            None => status::OK,
        }
    }
    fn gr_object_alloc(&mut self, gpu: u32, object: &GrObject) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.gr_object_alloc(gpu, object),
            None => status::INVALID_STATE,
        }
    }

    fn gr_object_free(&mut self, gpu: u32, object: &GrObject) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.gr_object_free(gpu, object);
        }
    }

    fn gr_context_buffers(
        &mut self,
        gpu: u32,
        group: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.gr_context_buffers(gpu, group, buffers),
            None => Err(status::INVALID_STATE),
        }
    }

    fn promote_ctx(
        &mut self,
        gpu: u32,
        group: u32,
        channel: u32,
        instance: Instance,
        entries: &[PromoteEntry],
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.promote_ctx(gpu, group, channel, instance, entries),
            None => status::INVALID_STATE,
        }
    }

    fn evict_ctx(&mut self, gpu: u32, group: u32, channel: u32, instance: Instance) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.evict_ctx(gpu, group, channel, instance),
            None => status::INVALID_STATE,
        }
    }

    fn scrub_video_memory(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        self.scrub_video_memory_for_kind(gpu, offset, bytes, 0, runlists)
    }

    fn scrub_video_memory_for_kind(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        pte_kind: u8,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        if bytes == 0 {
            return status::OK;
        }
        let clear_cbc = nv_rs_core::rmapi::memory::is_turing_compressible_kind(pte_kind);
        #[cfg(not(nv_rs_edu_guest))]
        if !clear_cbc {
            match crate::gsp_route::zero_video(gpu, offset, bytes) {
                Some(true) => return status::OK,
                Some(false) => return NvStatus(0x65), // NV_ERR_TIMEOUT
                None => {}
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        if self.by_gpu_mut(gpu).is_none()
            && crate::gsp_bringup::has_scrub_provider_locked(gpu, clear_cbc)
        {
            return crate::gsp_bringup::scrub_video_memory_for_kind_locked(
                gpu, offset, bytes, clear_cbc,
            );
        }
        if clear_cbc {
            return status::NOT_SUPPORTED;
        }
        match self.by_gpu_mut(gpu) {
            Some(e) => e.scrub_video_memory(gpu, offset, bytes, runlists),
            #[cfg(nv_rs_edu_guest)]
            None => status::OK,
            #[cfg(not(nv_rs_edu_guest))]
            None => status::INVALID_STATE,
        }
    }

    /// Background scrub-on-free hook. Dispatches to the GSP CE scrubber only when the
    /// session has an active CE channel (`scrub_ce.active`); until follow-up GSP channel
    /// bring-up activates `SCRUB_CE_CLIENT`, `has_async_scrub_ready_locked` returns `false`.
    fn async_scrub_video_memory(&mut self, gpu: u32, offset: u64, bytes: u64) {
        #[cfg(not(nv_rs_edu_guest))]
        if self.by_gpu_mut(gpu).is_none()
            && crate::gsp_bringup::has_async_scrub_ready_locked(gpu)
        {
            crate::gsp_bringup::async_scrub_video_memory_locked(gpu, offset, bytes);
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = (gpu, offset, bytes);
    }

    fn video_scrub_active(&mut self, gpu: u32) -> bool {
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::scrub_active(gpu);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
            false
        }
    }

    fn video_scrub_submit(&mut self, gpu: u32, offset: u64, bytes: u64) -> bool {
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::scrub_submit(gpu, offset, bytes);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu, offset, bytes);
            false
        }
    }

    fn video_scrub_chunks(&mut self, gpu: u32) -> usize {
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _ = gpu;
            return crate::gsp_route::scrub_chunks();
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
            0
        }
    }

    fn video_scrub_chunk(&mut self, gpu: u32, index: usize) -> (u64, u64, u32) {
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _ = gpu;
            return crate::gsp_route::scrub_chunk(index);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu, index);
            (0, 0, 0)
        }
    }

    fn video_scrub_wait(&mut self, gpu: u32, seq: u32) -> NvStatus {
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_route::scrub_wait(gpu, seq) {
                return status::OK;
            }
            return status::INSUFFICIENT_RESOURCES;
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu, seq);
            status::OK
        }
    }

    fn video_scrub_retire(&mut self, gpu: u32) {
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::gsp_route::scrub_retire(gpu);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
        }
    }

    fn video_scrub_sample(&mut self, gpu: u32) -> Option<u32> {
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::scrub_sample(gpu);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
            Some(0)
        }
    }

    fn video_scrub_take_fault(&mut self, gpu: u32) -> Option<bool> {
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::scrub_take_fault(gpu);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
            None
        }
    }

    fn video_scrub_retired_clean(&mut self, gpu: u32) -> bool {
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::scrub_retired_clean(gpu);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
            true
        }
    }

    fn video_scrub_sync_zero(&mut self, gpu: u32, offset: u64, bytes: u64) -> NvStatus {
        #[cfg(not(nv_rs_edu_guest))]
        {
            return match crate::gsp_route::scrub_sync_zero(gpu, offset, bytes) {
                Some(true) => status::OK,
                Some(false) => NvStatus(0x65),
                None => status::NOT_SUPPORTED,
            };
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu, offset, bytes);
            status::NOT_SUPPORTED
        }
    }

    fn video_scrub_rearm(&mut self, gpu: u32) -> bool {
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::scrub_rearm(gpu);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
            false
        }
    }

    fn retry_bar1_pending_unmaps(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            LiveEngine::retry_bar1_pending_unmaps(e);
        }
    }

    fn has_bar1_pinned_vram(&self, gpu: u32) -> bool {
        self.engines
            .iter()
            .any(|e| e.gpu_id == gpu && LiveEngine::has_bar1_pinned_vram(e))
    }

    fn visit_bar1_pinned_vram(&self, gpu: u32, visit: &mut dyn FnMut(u64, u64) -> bool) -> bool {
        for e in &self.engines {
            if e.gpu_id == gpu && !LiveEngine::visit_bar1_pinned_vram(e, &mut *visit) {
                return false;
            }
        }
        true
    }

    fn p2p_mailbox_setup(
        &mut self,
        gpu_a: u32,
        bar0_a: u64,
        bar1_a: u64,
        gpu_b: u32,
        bar0_b: u64,
        bar1_b: u64,
    ) -> Option<(u8, u8)> {
        if !unsafe { crate::rmapi_node::p2p_transport_allowed(gpu_a, gpu_b) } {
            return None;
        }
        self.setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b)
    }

    fn p2p_mailbox_teardown(&mut self, gpu_a: u32, gpu_b: u32) {
        self.teardown_p2p_mailbox(gpu_a, gpu_b);
    }

    fn default_page_dir(&mut self, gpu: u32) -> Option<u64> {
        self.by_gpu_mut(gpu).and_then(|e| e.default_page_dir(gpu))
    }

    fn map_default_sysmem(
        &mut self,
        gpu: u32,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        read_only: bool,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_default_sysmem(gpu, va, os_token, start_page, page_count, read_only),
            None => status::OK,
        }
    }

    fn map_default_vram(
        &mut self,
        gpu: u32,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_default_vram(gpu, va, vram_phys, size, pte_kind),
            None => status::OK,
        }
    }

    fn unmap_default_vram(&mut self, gpu: u32, va: u64, size: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.unmap_default_vram(gpu, va, size);
        }
    }

    fn unmap_default_vram_checked(
        &mut self,
        gpu: u32,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if let Some(e) = self.by_gpu_mut(gpu) {
            return e.unmap_default_vram_checked(gpu, va, size, restore_sparse);
        }
        if self.has_retained_recovery(gpu) {
            return status::INVALID_STATE;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_route::take_pre_unmapped_dma(gpu, 0, 0, va, size) {
                return status::OK;
            }
            if let Some(st) =
                crate::gsp_route::ga10x_unmap_default_root(gpu, va, size, restore_sparse)
            {
                return st;
            }
        }
        // Fail closed when no live engine slot retired these PTEs.
        status::NOT_SUPPORTED
    }

    fn defers_dma_map_commit(&self, gpu: u32) -> bool {
        if self.by_gpu(gpu).is_some() {
            return false;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::gsp_route::ga10x_gpu(gpu)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            false
        }
    }

    fn prepare_space_map(&mut self, gpu: u32, pdb_phys: u64, va: u64, size: u64) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.prepare_space_map(gpu, pdb_phys, va, size),
            None => {
                #[cfg(not(nv_rs_edu_guest))]
                let gsp_pdb_ok =
                    pdb_phys == 0 || crate::gsp_route::ga10x_has_vas_root(gpu, pdb_phys);
                #[cfg(nv_rs_edu_guest)]
                let gsp_pdb_ok = pdb_phys == 0;
                if !gsp_pdb_ok {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
        }
    }

    fn finish_space_map(&mut self, gpu: u32, pdb_phys: u64, commit: bool) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.finish_space_map(gpu, pdb_phys, commit);
        }
    }

    fn unmap_space(&mut self, gpu: u32, pdb_phys: u64, va: u64, size: u64) -> NvStatus {
        self.unmap_space_checked(gpu, pdb_phys, 0, va, size, false)
    }

    fn unmap_space_checked(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        space_id: u64,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if let Some(e) = self.by_gpu_mut(gpu) {
            return e.unmap_space_checked(gpu, pdb_phys, space_id, va, size, restore_sparse);
        }
        if self.has_retained_recovery(gpu) {
            return status::INVALID_STATE;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_route::take_pre_unmapped_dma(gpu, pdb_phys, space_id, va, size) {
                return status::OK;
            }
            if let Some(st) = crate::gsp_route::ga10x_unmap_root(
                gpu,
                pdb_phys,
                space_id,
                va,
                size,
                restore_sparse,
            ) {
                return st;
            }
        }
        status::NOT_SUPPORTED
    }

    fn map_space_sysmem(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_sysmem(gpu, pdb_phys, va, os_token, start_page, page_count),
            None => status::NOT_SUPPORTED,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_sysmem_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_sysmem_with_flags(
                gpu,
                pdb_phys,
                va,
                os_token,
                start_page,
                page_count,
                pte_kind,
                read_only,
                volatile,
                restore_sparse,
            ),
            None => {
                #[cfg(not(nv_rs_edu_guest))]
                let gsp_pdb_ok =
                    pdb_phys == 0 || crate::gsp_route::ga10x_has_vas_root(gpu, pdb_phys);
                #[cfg(nv_rs_edu_guest)]
                let gsp_pdb_ok = pdb_phys == 0;
                if !gsp_pdb_ok || !nv_rs_core::rmapi::memory::sysmem_map_kind_ok(pte_kind) {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
        }
    }

    fn map_space_vram(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_vram(gpu, pdb_phys, va, vram_phys, size, pte_kind),
            None => status::NOT_SUPPORTED,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_vram_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_vram_with_flags(
                gpu,
                pdb_phys,
                va,
                vram_phys,
                size,
                pte_kind,
                read_only,
                volatile,
                restore_sparse,
            ),
            None => {
                #[cfg(not(nv_rs_edu_guest))]
                let gsp_pdb_ok =
                    pdb_phys == 0 || crate::gsp_route::ga10x_has_vas_root(gpu, pdb_phys);
                #[cfg(nv_rs_edu_guest)]
                let gsp_pdb_ok = pdb_phys == 0;
                if !gsp_pdb_ok {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
        }
    }

    fn clear_last_map_unconfirmed(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.clear_last_map_unconfirmed(gpu);
        }
    }

    fn take_last_map_unconfirmed(&mut self, gpu: u32) -> bool {
        self.by_gpu_mut(gpu)
            .is_some_and(|e| e.take_last_map_unconfirmed(gpu))
    }

    fn take_last_map_touched_ptes(&mut self, gpu: u32) -> bool {
        self.by_gpu_mut(gpu)
            .is_some_and(|e| e.take_last_map_touched_ptes(gpu))
    }

    fn last_map_unconfirmed(&self) -> bool {
        self.engines
            .iter()
            .any(|e| e.active && e.last_map_unconfirmed())
    }

    fn address_space_active(&self, gpu: u32) -> bool {
        if self.by_gpu(gpu).is_some() {
            return true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_route::ga10x_gpu(gpu) {
            return true;
        }
        false
    }

    fn space_active(&self, gpu: u32, pdb_phys: u64, space_id: u64) -> bool {
        if self.by_gpu(gpu).is_some() || self.has_retained_recovery(gpu) {
            return true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::ga10x_space_active(gpu, pdb_phys, space_id);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (pdb_phys, space_id);
            false
        }
    }

    fn space_retired(&self, gpu: u32, pdb_phys: u64, space_id: u64) -> bool {
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::gsp_route::ga10x_space_retired(gpu, pdb_phys, space_id)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu, pdb_phys, space_id);
            false
        }
    }
}

/// Encodes a GV100 MMU v2 4 KiB coherent sysmem PTE (`NV_MMU_VER2_PTE_*`) with `read_only`
/// (bit 6) and `volatile` (bit 3) attributes.
#[cfg(test)]
fn default_space_sysmem_pte(phys: u64, read_only: bool, volatile: bool) -> u64 {
    nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 2, 0, read_only, volatile)
}

/// Encodes a GV100 MMU v2 4 KiB VRAM PTE (`NV_MMU_VER2_PTE_*`) with `pte_kind` (bits 63:56),
/// `read_only` (bit 6), and `volatile` (bit 3) attributes.
pub(crate) const fn default_space_vram_pte(
    phys: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> u64 {
    nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 0, pte_kind, read_only, volatile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::{Cell, RefCell};
    use std::collections::BTreeMap;

    fn test_gv100_bar2_plan() -> nv_rs_core::mmu::bar2_setup::Plan {
        nv_rs_core::mmu::bar2_setup::Plan::new(nv_rs_core::mmu::bar2_setup::Inputs {
            visible_limit: 0x1ff_ffff,
            hidden_base: 0x200_0000,
            hidden_limit: 0xa09_0fff,
            rm_aperture_limit: 0xff_ffff,
            reserved_base: 0x7_fffa_0000,
            default_window: 0x7_fff0_0000,
            flush_page: 0x7_fdf7_f000,
            verify_page: 0x7_fdf7_e000,
        })
        .unwrap()
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_bringup_note(_pci: *mut c_void, _code: u32, _value: u32) {}

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_gv100_irq_diag_log(
        _gpu_id: u32,
        _kind: u32,
        _a: u32,
        _b: u32,
        _c: u32,
        _d: u32,
    ) {
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_uvm_fault_poll_stop() {}

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_pgraph_rc_reserve_slot(_gpu_id: u32, _mark_poll_retry: bool) -> u64 {
        1
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_pgraph_rc_release_slots(
        _gpu_id: u32,
        _reservation_epoch: u64,
        _slots: u32,
    ) {
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_pgraph_rc_request_poll(_gpu_id: u32) {}

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_schedule_pgraph_rc_fault(
        _gpu_id: u32,
        _runtime_gen: u64,
        _inst_ptr: u64,
        _xid_code: u32,
        _ex_mask: u32,
        _detail: u32,
        _warp_esr: u32,
        _reservation_epoch: u64,
    ) {
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_cancel_pgraph_rc_faults_for_inst(_gpu_id: u32, _inst_ptr: u64) {}

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_live_pci_irq() -> bool {
        false
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_uvm_alloc_fault_ring(
        _gpu_id: u32,
        _phys: *mut u64,
        _cpu: *mut *mut c_void,
        _dev: *mut *mut c_void,
        _entries: *mut u32,
    ) -> i32 {
        -19
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32 {
        if ACTIVE_MOCK_PCI.with(|c| c.get() == pci) {
            let sz = MOCK_PRAMIN.with(|m| {
                m.borrow_mut().as_mut().and_then(|p| {
                    p.bar1_bytes_queries += 1;
                    p.bar1_bytes
                })
            });
            if let Some(sz) = sz {
                if !bytes.is_null() {
                    unsafe { *bytes = sz };
                }
                return 0;
            }
        }
        -19
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_pci_bar2_read32(pci: *mut c_void, _offset: u64, value: *mut u32) -> i32 {
        if ACTIVE_MOCK_PCI.with(|c| c.get() == pci)
            && MOCK_PRAMIN.with(|m| m.borrow().as_ref().is_some_and(|p| !p.removed))
        {
            if !value.is_null() {
                unsafe { *value = 0 };
            }
            return 0;
        }
        -19
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_pci_bar2_write32(pci: *mut c_void, _offset: u64, _value: u32) -> i32 {
        if ACTIVE_MOCK_PCI.with(|c| c.get() == pci)
            && MOCK_PRAMIN.with(|m| m.borrow().as_ref().is_some_and(|p| !p.removed))
        {
            return 0;
        }
        -19
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_os_busy_us(_microseconds: u32) {}

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_os_schedule_tick() {}

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_pascal_tlb_ack() -> u32 {
        MOCK_PRAMIN.with(|m| m.borrow().as_ref().map_or(1, |p| p.pascal_tlb_ack))
    }

    struct MockPramin {
        win: u32,
        removed: bool,
        vram: BTreeMap<u64, u32>,
        bar1_bytes: Option<u64>,
        bar1_bytes_queries: usize,
        bar1_block: u32,
        bar2_block: u32,
        bar2_unbind_stalled: bool,
        bar2_bind_status: u32,
        reject_sysmem_flush_restore: bool,
        fail_bar1_read: bool,
        fail_bar1_write: bool,
        sysmem_flush_addr: u32,
        require_sysmem_flush: bool,
        mmu_ctrl_val: u32,
        pascal_tlb_ack: u32,
        mmu_ctrl_post_trigger_val: Option<u32>,
        tlb_flushes: usize,
        tlb_pdb_low: u32,
        tlb_pdb_high: u32,
        tlb_commands: Vec<(u32, u32, u32)>,
        fail_tlb_flush: bool,
        fail_tlb_remaining: usize,
        fail_tlb_after: Option<usize>,
        bus_flush_readback: u32,
        bus_flush_readback_after_first: Option<u32>,
        bus_flush_pending_reads: usize,
        bus_flushes: usize,
        fail_bus_flush_after: Option<usize>,
        fail_write_phys: Option<u64>,
        fail_write_remaining: Option<usize>,
        skip_fail_write_hits: usize,
        fail_read_phys: Option<u64>,
        fail_read_remaining: usize,
        ones_read_phys: Option<u64>,
        ones_read_skip: usize,
        ones_read_remaining: usize,
        fail_pramin_win_read_after_write_fail: bool,
        fail_pramin_win_read_armed: bool,
        fail_window_restore_after_zeroing: Option<u64>,
        fail_window_restore_armed: bool,
        fecs_golden_ok: bool,
        fecs_last_method: u32,
        sched_disabled: u32,
        fail_sched_restore_read: bool,
        fail_sched_restore_write: bool,
        runlist_writes: Vec<(u64, u32)>,
        ccsr_writes: Vec<(u64, u32)>,
        ccsr_unbinds: Vec<u64>,
        ccsr_disables: Vec<u64>,
        fail_ccsr_write: Option<u64>,
        fail_runlist_write: Option<u64>,
        runlist_status: u32,
        runlist_status_reads: usize,
        runlist_preempt_val: u32,
        fail_runlist_preempt_write: bool,
        tsg_preempt_read: Result<u32, NvStatus>,
        fail_tsg_preempt_write: bool,
        clear_runlist_preempt_on_ce_reset: bool,
        hub_fault_status: u32,
        gr_busy_forever: bool,
        fail_gr_cur_ctx_read: bool,
        forward_pci_command: bool,
        fail_sysmem_flush_write_val: Option<u32>,
    }

    impl MockPramin {
        fn new() -> Self {
            Self {
                win: 0,
                removed: false,
                vram: BTreeMap::new(),
                bar1_bytes: None,
                bar1_bytes_queries: 0,
                bar1_block: 0,
                bar2_block: 0,
                bar2_unbind_stalled: false,
                bar2_bind_status: 0,
                reject_sysmem_flush_restore: false,
                fail_bar1_read: false,
                fail_bar1_write: false,
                sysmem_flush_addr: 0,
                require_sysmem_flush: false,
                mmu_ctrl_val: 0x0001_8000,
                pascal_tlb_ack: 1,
                mmu_ctrl_post_trigger_val: None,
                tlb_flushes: 0,
                tlb_pdb_low: 0,
                tlb_pdb_high: 0,
                tlb_commands: Vec::new(),
                fail_tlb_flush: false,
                fail_tlb_remaining: 0,
                fail_tlb_after: None,
                bus_flush_readback: 0,
                bus_flush_readback_after_first: None,
                bus_flush_pending_reads: 0,
                bus_flushes: 0,
                fail_bus_flush_after: None,
                fail_write_phys: None,
                fail_write_remaining: None,
                skip_fail_write_hits: 0,
                fail_read_phys: None,
                fail_read_remaining: 0,
                ones_read_phys: None,
                ones_read_skip: 0,
                ones_read_remaining: 0,
                fail_pramin_win_read_after_write_fail: false,
                fail_pramin_win_read_armed: false,
                fail_window_restore_after_zeroing: None,
                fail_window_restore_armed: false,
                fecs_golden_ok: false,
                fecs_last_method: 0,
                sched_disabled: 0,
                fail_sched_restore_read: false,
                fail_sched_restore_write: false,
                runlist_writes: Vec::new(),
                ccsr_writes: Vec::new(),
                ccsr_unbinds: Vec::new(),
                ccsr_disables: Vec::new(),
                fail_ccsr_write: None,
                fail_runlist_write: None,
                runlist_status: 0,
                runlist_status_reads: 0,
                runlist_preempt_val: 0,
                fail_runlist_preempt_write: false,
                tsg_preempt_read: Ok(0),
                fail_tsg_preempt_write: false,
                clear_runlist_preempt_on_ce_reset: false,
                hub_fault_status: 0,
                gr_busy_forever: false,
                fail_gr_cur_ctx_read: false,
                forward_pci_command: false,
                fail_sysmem_flush_write_val: None,
            }
        }

        fn read64(&self, phys: u64) -> u64 {
            let lo = *self.vram.get(&phys).unwrap_or(&0);
            let hi = *self.vram.get(&(phys + 4)).unwrap_or(&0);
            u64::from(lo) | (u64::from(hi) << 32)
        }

        fn write64(&mut self, phys: u64, val: u64) {
            self.vram.insert(phys, val as u32);
            self.vram.insert(phys + 4, (val >> 32) as u32);
        }

        fn pci_read32(&mut self, offset: u64) -> Result<u32, NvStatus> {
            if offset == PRAMIN_WIN_REG {
                if self.fail_pramin_win_read_armed {
                    return Err(status::INVALID_STATE);
                }
                return Ok(self.win);
            }
            if offset == 0x1704 {
                if self.fail_bar1_read {
                    return Err(status::INVALID_STATE);
                }
                return Ok(self.bar1_block);
            }
            if offset == 0x1714 {
                return Ok(self.bar2_block);
            }
            if offset == 0x1710 {
                return Ok(self.bar2_bind_status);
            }
            if offset == 0x10_0c10 {
                return Ok(if self.reject_sysmem_flush_restore && self.sysmem_flush_addr == 0x1234 {
                    0xbad0_1234
                } else {
                    self.sysmem_flush_addr
                });
            }
            if offset == BUS_FLUSH_REG {
                if self.bus_flush_pending_reads > 0 {
                    self.bus_flush_pending_reads -= 1;
                    return Ok(0x2);
                }
                if self.bus_flushes > 1 {
                    if let Some(v) = self.bus_flush_readback_after_first {
                        return Ok(v);
                    }
                }
                return Ok(self.bus_flush_readback);
            }
            if offset == SCHED_DISABLE_REG {
                if self.sched_disabled != 0 && self.fail_sched_restore_read {
                    return Err(status::INVALID_STATE);
                }
                return Ok(self.sched_disabled);
            }
            if offset == 0x2284 {
                self.runlist_status_reads += 1;
                return Ok(self.runlist_status);
            }
            if offset == RUNLIST_PREEMPT_REG {
                return Ok(self.runlist_preempt_val);
            }
            if offset == TSG_PREEMPT_REG {
                return self.tsg_preempt_read;
            }
            if offset == 0x10_0e60 {
                return Ok(self.hub_fault_status);
            }
            if self.fail_gr_cur_ctx_read
                && offset as u32 == nv_rs_core::gpu::gr_golden::GR_CUR_CTX
            {
                return Err(status::INVALID_STATE);
            }
            if self.gr_busy_forever {
                use nv_rs_core::gpu::gr_golden as gg;
                match offset as u32 {
                    gg::GR_STATUS => return Ok(1),
                    gg::GR_CUR_CTX => return Ok(0x8000_0001),
                    gg::PMC_ENABLE => return Ok(gg::PMC_ENABLE_GR),
                    gg::GR_ACTIVITY_PENDING => return Ok(1),
                    _ => {}
                }
            }
            if offset == 0x10_0c80 {
                if self.fail_tlb_flush {
                    return Err(status::INVALID_STATE);
                }
                return Ok(self.mmu_ctrl_val);
            }
            if offset == MMU_INVALIDATE_REG {
                if self.fail_tlb_flush {
                    return Err(status::INVALID_STATE);
                }
                return Ok(0);
            }
            if (PRAMIN_BASE..PRAMIN_BASE + 0x10_0000).contains(&offset) {
                let phys = (u64::from(self.win) << 16) + (offset - PRAMIN_BASE);
                if let Some(target) = self.fail_read_phys {
                    if (phys == target || phys == target + 4) && self.fail_read_remaining > 0 {
                        self.fail_read_remaining -= 1;
                        return Err(status::INVALID_STATE);
                    }
                }
                if let Some(target) = self.ones_read_phys {
                    if phys == target || phys == target + 4 {
                        if self.ones_read_skip > 0 {
                            self.ones_read_skip -= 1;
                        } else if self.ones_read_remaining > 0 {
                            self.ones_read_remaining -= 1;
                            return Ok(u32::MAX);
                        }
                    }
                }
                return Ok(*self.vram.get(&phys).unwrap_or(&0));
            }
            if self.fecs_golden_ok {
                use nv_rs_core::gpu::gr_golden as gg;
                match offset as u32 {
                    gg::PMC_ENABLE => return Ok(gg::PMC_ENABLE_GR),
                    gg::FE_CTXSW_HALT_REG => return Ok(0x1800),
                    gg::GR_CLK_GATE_CTRL => return Ok(0xfe07_bfe7),
                    gg::FECS_MAILBOX0 => {
                        return Ok(match self.fecs_last_method {
                            gg::FECS_METHOD_BIND => 0x10,
                            gg::FECS_METHOD_GOLDEN_SAVE | gg::FECS_METHOD_SAVE => 0x01,
                            _ => 0,
                        });
                    }
                    _ => {}
                }
            }
            Ok(0)
        }

        fn pci_write32(&mut self, offset: u64, val: u32) -> Result<(), NvStatus> {
            use nv_rs_core::gpu::gr_golden as gg;
            if offset as u32 == gg::FECS_METHOD_PUSH {
                self.fecs_last_method = val;
                return Ok(());
            }
            if offset == PRAMIN_WIN_REG {
                if core::mem::take(&mut self.fail_window_restore_armed) {
                    return Err(status::INVALID_STATE);
                }
                self.win = val;
                return Ok(());
            }
            if offset == 0x200 && self.clear_runlist_preempt_on_ce_reset {
                self.runlist_preempt_val = 0;
                return Ok(());
            }
            if offset == SCHED_DISABLE_REG {
                if val == 0 && self.fail_sched_restore_write {
                    return Err(status::INVALID_STATE);
                }
                self.sched_disabled = val;
                return Ok(());
            }
            if self.fail_ccsr_write == Some(offset) {
                self.fail_ccsr_write = None;
                return Err(status::INVALID_STATE);
            }
            if (CCSR_BASE..CCSR_BASE + 8 * 4096).contains(&offset) {
                self.ccsr_writes.push((offset, val));
            }
            if (CCSR_BASE..CCSR_BASE + 8 * 4096).contains(&offset) && offset % 8 == 0 && val == 0 {
                self.ccsr_unbinds.push(offset);
            }
            if (CCSR_BASE..CCSR_BASE + 8 * 4096).contains(&offset) && offset % 8 == 4 && val & 0x800 != 0 {
                self.ccsr_disables.push(offset);
            }
            if matches!(offset, RUNLIST_BASE_REG | RUNLIST_SUBMIT_REG) {
                self.runlist_writes.push((offset, val));
                if self.fail_runlist_write == Some(offset) {
                    return Err(status::INVALID_STATE);
                }
            }
            if offset == RUNLIST_PREEMPT_REG && self.fail_runlist_preempt_write {
                return Err(status::INVALID_STATE);
            }
            if offset == TSG_PREEMPT_REG && core::mem::take(&mut self.fail_tsg_preempt_write) {
                return Err(status::INVALID_STATE);
            }
            if offset == 0x1704 {
                if self.fail_bar1_write {
                    return Err(status::INVALID_STATE);
                }
                self.bar1_block = val;
            }
            if offset == 0x1714 && !self.bar2_unbind_stalled {
                self.bar2_block = val;
            }
            if offset == 0x10_0c10 {
                if self.fail_sysmem_flush_write_val == Some(val) {
                    return Err(status::INVALID_STATE);
                }
                self.sysmem_flush_addr = val;
            }
            if offset == BUS_FLUSH_REG {
                if self
                    .fail_bus_flush_after
                    .is_some_and(|n| self.bus_flushes >= n)
                {
                    return Err(status::INVALID_STATE);
                }
                self.bus_flushes += 1;
                return Ok(());
            }
            if offset == 0x10_0cb8 {
                self.tlb_pdb_low = val;
            }
            if offset == 0x10_0cec {
                self.tlb_pdb_high = val;
            }
            if offset == MMU_INVALIDATE_REG {
                self.tlb_commands.push((self.tlb_pdb_low, self.tlb_pdb_high, val));
                if self.fail_tlb_remaining > 0 {
                    self.fail_tlb_remaining -= 1;
                    return Err(status::INVALID_STATE);
                }
                let fail = (self.require_sysmem_flush && val & 0x40 != 0 && self.sysmem_flush_addr == 0x1234)
                    || self.fail_tlb_flush
                    || self.fail_tlb_after.is_some_and(|n| self.tlb_flushes >= n);
                if fail {
                    return Err(status::INVALID_STATE);
                }
                if let Some(next_ctrl) = self.mmu_ctrl_post_trigger_val.take() {
                    self.mmu_ctrl_val = next_ctrl;
                }
                self.tlb_flushes += 1;
                return Ok(());
            }
            if (PRAMIN_BASE..PRAMIN_BASE + 0x10_0000).contains(&offset) {
                let phys = (u64::from(self.win) << 16) + (offset - PRAMIN_BASE);
                if let Some(target) = self.fail_write_phys {
                    if phys == target || phys == target + 4 {
                        if self.skip_fail_write_hits > 0 {
                            self.skip_fail_write_hits -= 1;
                        } else if self.fail_write_remaining != Some(0) {
                            if let Some(remaining) = &mut self.fail_write_remaining {
                                *remaining -= 1;
                            }
                            if self.fail_pramin_win_read_after_write_fail {
                                self.fail_pramin_win_read_armed = true;
                            }
                            return Err(status::INVALID_STATE);
                        }
                    }
                }
                if val == 0 {
                    self.vram.remove(&phys);
                } else {
                    self.vram.insert(phys, val);
                }
                if let Some(pte) = self.fail_window_restore_after_zeroing {
                    if phys == pte + 4 && self.read64(pte) == 0 {
                        self.fail_window_restore_after_zeroing = None;
                        self.fail_window_restore_armed = true;
                    }
                }
                return Ok(());
            }
            Ok(())
        }
    }

    std::thread_local! {
        static ACTIVE_MOCK_PCI: Cell<*mut c_void> = const { Cell::new(core::ptr::null_mut()) };
        static MOCK_PRAMIN: RefCell<Option<MockPramin>> = const { RefCell::new(None) };
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(super) fn mock_pci_removed(pci: *mut c_void) -> Option<bool> {
        if ACTIVE_MOCK_PCI.with(|c| c.get() != pci) {
            return None;
        }
        MOCK_PRAMIN.with(|m| m.borrow().as_ref().map(|p| p.removed))
    }

    pub(super) fn mock_pci_read32(pci: *mut c_void, offset: u64) -> Option<Result<u32, NvStatus>> {
        if ACTIVE_MOCK_PCI.with(|c| c.get() != pci) {
            return None;
        }
        MOCK_PRAMIN.with(|m| {
            let mut borrow = m.borrow_mut();
            let p = borrow.as_mut()?;
            if p.forward_pci_command && offset == 0x88004 {
                return None;
            }
            Some(p.pci_read32(offset))
        })
    }

    pub(super) fn mock_pci_write32(
        pci: *mut c_void,
        offset: u64,
        val: u32,
    ) -> Option<Result<(), NvStatus>> {
        if ACTIVE_MOCK_PCI.with(|c| c.get() != pci) {
            return None;
        }
        MOCK_PRAMIN.with(|m| m.borrow_mut().as_mut().map(|p| p.pci_write32(offset, val)))
    }

    struct MockPraminGuard(*mut c_void);

    impl MockPraminGuard {
        fn install() -> Self {
            Self::install_for(0x1000 as *mut c_void)
        }

        fn install_for(token: *mut c_void) -> Self {
            let mut mock = MockPramin::new();
            mock.forward_pci_command = token != (0x1000 as *mut c_void);
            MOCK_PRAMIN.with(|m| *m.borrow_mut() = Some(mock));
            ACTIVE_MOCK_PCI.with(|c| c.set(token));
            Self(token)
        }

        fn pci(&self) -> *mut c_void {
            self.0
        }

        fn with<R>(&self, f: impl FnOnce(&mut MockPramin) -> R) -> R {
            MOCK_PRAMIN.with(|m| f(m.borrow_mut().as_mut().expect("mock pramin installed")))
        }
    }

    impl Drop for MockPraminGuard {
        fn drop(&mut self) {
            ACTIVE_MOCK_PCI.with(|c| c.set(core::ptr::null_mut()));
            MOCK_PRAMIN.with(|m| *m.borrow_mut() = None);
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn first_open_finishes_deferred_bar1_through_pramin_after_engine_retirement() {
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
            fn fixture_live_dma() -> u32;
        }

        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        let mock = MockPraminGuard::install_for(pci);
        let mut pool = LiveEnginePool::new();
        let gpu = 7;
        let generation = 1;
        let (hold, pte, root) = crate::bar1_bringup::runtime_hold_fixture();
        let slot = pool.reserve_runtime_bar1(gpu, generation).unwrap();
        let engine = &mut pool.engines[slot];
        engine.active = true;
        engine.pci = pci;
        engine.record_pending_unmap_invalidation(0x1000);
        let bound = 0x8000_0100;
        mock.with(|m| {
            m.win = 7;
            m.bar1_block = bound;
            m.sysmem_flush_addr = 0x1234;
            m.fail_tlb_flush = true;
            m.vram.insert(root, 0x8002);
            m.vram.insert(pte, 0x0004_0001);
        });

        assert!(!pool.deactivate_gpu(gpu));
        pool.complete_runtime_bar1(slot, Some(hold));
        mock.with(|m| m.require_sysmem_flush = true);
        let recover = |pool: &mut LiveEnginePool| {
            crate::rmapi_node::check_runtime_recovery(pool, gpu, pci, generation)
        };
        assert_eq!(recover(&mut pool), Err(-16));
        assert_eq!(mock.with(|m| (m.bar1_block, m.read64(pte))), (bound, 0x0004_0001));

        // Fail a late directory write after the huge PTE has been replaced with sparse.
        mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_write_phys = Some(root);
        });
        assert_eq!(recover(&mut pool), Err(-16));
        assert_eq!(mock.with(|m| (m.bar1_block, m.read64(pte))), (bound, 0));
        assert_eq!(unsafe { fixture_live_dma() }, 0);
        assert_eq!(mock.with(|m| m.sysmem_flush_addr), 0x1234);

        mock.with(|m| m.fail_write_phys = None);
        assert_eq!(recover(&mut pool), Ok(true));
        assert_eq!(recover(&mut pool), Ok(false));
        assert_eq!(mock.with(|m| (m.bar1_block, m.read64(root), m.win, m.sysmem_flush_addr)), (0x100, 0, 7, 0x1234));
        assert!(mock.with(|m| m.tlb_commands.contains(&(((root >> 12) as u32) << 4, 0, 0x8000_00c5))));
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn with_deferred_bar1(
        check: impl FnOnce(&MockPraminGuard, &mut LiveEnginePool, usize, u64, u64),
    ) {
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
            fn fixture_live_dma() -> u32;
        }

        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        let mock = MockPraminGuard::install_for(pci);
        let mut pool = LiveEnginePool::new();
        let slot = pool.reserve_runtime_bar1(7, 1).unwrap();
        let engine = &mut pool.engines[slot];
        engine.active = true;
        engine.pci = pci;
        assert!(pool.deactivate_gpu(7));
        assert_eq!(pool.engines[slot].gpu_id, 7);
        assert!(!pool.engines[slot].available());

        let (hold, pte, root) = crate::bar1_bringup::runtime_hold_fixture();
        pool.complete_runtime_bar1(slot, Some(hold));
        mock.with(|m| {
            m.win = 7;
            m.bar1_block = 0x8000_0100;
            m.vram.insert(root, 0x8002);
            m.vram.insert(pte, 0x0004_0001);
        });

        check(&mock, &mut pool, slot, pte, root);
        assert!(!pool.has_retained_recovery(7));
        assert_eq!(unsafe { fixture_live_dma() }, 0);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn deferred_bar1_waits_for_bar2_disable_after_slots_are_retired() {
        with_deferred_bar1(|mock, pool, slot, pte, _| {
            pool.engines[slot].deferred_bar1.as_mut().unwrap().require_bar2_disable_for_test();
            mock.with(|m| {
                m.bar2_block = 0x8000_0200;
                m.bar2_unbind_stalled = true;
            });
            let recover = |pool: &mut LiveEnginePool| {
                crate::rmapi_node::check_runtime_recovery(pool, 7, mock.pci(), 1)
            };

            assert_eq!(recover(pool), Err(-16));
            assert!(pool.has_retained_recovery(7));
            assert_eq!(mock.with(|m| (m.bar2_block, m.read64(pte))), (0x8000_0200, 0x0004_0001));

            mock.with(|m| {
                m.bar2_unbind_stalled = false;
                m.bar2_bind_status = 4;
            });
            assert_eq!(recover(pool), Err(-16));
            assert!(pool.has_retained_recovery(7));
            assert_eq!(mock.with(|m| (m.bar2_block, m.read64(pte))), (0x200, 0x0004_0001));

            mock.with(|m| m.bar2_bind_status = 0);
            assert_eq!(recover(pool), Ok(true));
            assert_eq!(mock.with(|m| (m.bar2_block, m.read64(pte))), (0x200, 0));
        });
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn deferred_bar1_waits_for_mmu_queue_and_ack() {
        with_deferred_bar1(|mock, pool, slot, pte, root| {
            let recover = |pool: &mut LiveEnginePool| {
                crate::rmapi_node::check_runtime_recovery(pool, 7, mock.pci(), 1)
            };
            let va = pool.engines[slot].deferred_bar1.as_mut().unwrap().mapped_va_for_test();
            assert!(va.is_some());
            for (control, submitted) in [(0x8000, false), (0x1_0000, true)] {
                mock.with(|m| {
                    m.mmu_ctrl_val = control;
                    m.tlb_commands.clear();
                });
                assert_eq!(recover(pool), Err(-16));
                let hold = pool.engines[slot].deferred_bar1.as_mut().unwrap();
                assert_eq!(hold.mapped_va_for_test(), va);
                mock.with(|m| {
                    assert_eq!(m.bar1_block, 0x8000_0100);
                    assert_eq!(m.read64(root), 0x8002);
                    assert_eq!(m.read64(pte), nv_rs_core::mmu::bar2_setup::SPARSE_PTE);
                    assert_eq!(!m.tlb_commands.is_empty(), submitted);
                });
            }
            mock.with(|m| m.mmu_ctrl_val = 0x1_8000);
            assert_eq!(recover(pool), Ok(true));
            assert_eq!(mock.with(|m| (m.bar1_block, m.read64(root))), (0x100, 0));
        });
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn clean_engine_retirement_keeps_bar1_pending_until_unbind_succeeds() {
        with_deferred_bar1(|mock, pool, slot, _, root| {
            let recover = |pool: &mut LiveEnginePool, generation| {
                crate::rmapi_node::check_runtime_recovery(pool, 7, mock.pci(), generation)
            };
            assert_eq!(recover(pool, 2), Err(-16));
            assert_eq!(mock.with(|m| m.read64(root)), 0x8002);
            for (read, write) in [(true, false), (false, true)] {
                mock.with(|m| {
                    m.fail_bar1_read = read;
                    m.fail_bar1_write = write;
                });
                assert_eq!(recover(pool, 1), Err(-16));
                let hold = pool.engines[slot].deferred_bar1.as_mut().unwrap();
                assert!(hold.mapped_va_for_test().is_none());
                assert_eq!(mock.with(|m| (m.bar1_block, m.read64(root))), (0x8000_0100, 0));
            }
            mock.with(|m| m.fail_bar1_write = false);
            assert_eq!(recover(pool, 1), Ok(true));
            assert_eq!(recover(pool, 1), Ok(false));
            assert_eq!(mock.with(|m| m.bar1_block), 0x100);
        });
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn deferred_bar1_retry_restores_the_original_pramin_selector() {
        with_deferred_bar1(|mock, pool, _, _, root| {
            let recover = |pool: &mut LiveEnginePool| {
                crate::rmapi_node::check_runtime_recovery(pool, 7, mock.pci(), 1)
            };
            mock.with(|m| m.fail_window_restore_after_zeroing = Some(root));
            assert_eq!(recover(pool), Err(-16));
            assert_eq!(mock.with(|m| m.win), (root >> 16) as u32);
            assert_eq!(recover(pool), Ok(true));
            assert_eq!(mock.with(|m| (m.win, m.bar1_block)), (7, 0x100));
        });
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn pci_remove_drops_deferred_bar1_only_after_matching_generation_and_dma_drain() {
        let mock = MockPraminGuard::install();
        let gpu = 7;
        let mut pool = LiveEnginePool::new();
        let (hold, _, _) = crate::bar1_bringup::runtime_hold_fixture();
        let engine = &mut pool.engines[0];
        engine.gpu_id = gpu;
        engine.pci_generation = 1;
        engine.deferred_bar1 = Some(hold);
        mock.with(|m| m.removed = true);

        assert!(!pool.defer_pci_removal(gpu, 2, mock.pci()));
        assert!(pool.defer_pci_removal(gpu, 1, mock.pci()));
        assert!(!pool.retire_removed_pci(gpu, |_| false));
        assert!(pool.engines[0].deferred_bar1.is_some());
        assert!(pool.retire_removed_pci(gpu, |pci| pci == mock.pci()));
        assert!(pool.engines[0].deferred_bar1.is_none());
        assert!(!pool.has_retained_recovery(gpu));
        assert!(mock.with(|m| m.vram.is_empty() && m.tlb_commands.is_empty() && m.bus_flushes == 0));
    }

    #[unsafe(export_name = "nv_rs_rmapi_os_page_dma")]
    extern "C" fn test_os_page_dma(_gpu: u32, token: u64, index: u64, out: *mut u64) -> u32 {
        unsafe { out.write(token + index * 0x1000) };
        0
    }

    #[test]
    fn v2_engine_pte_writes_match_core_for_4k_64k_and_2m_ranges() {
        use nv_rs_core::mmu::v2_map::{
            APERTURE_SYSMEM_COHERENT, APERTURE_VIDMEM, PAGE_2M, PAGE_4K, PAGE_64K, encode_v2_pte,
        };

        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut engine = LiveEngine::new();
        engine.active = true;
        engine.pci = mock.pci();
        engine.arch_mode = EngineArchMode::VoltaGv100;
        engine.vram_floor = floor;
        engine.vram_cursor = cursor;
        let root = engine.ensure_rm_default_pdb().unwrap();

        let va = 0x2_0000_0000;
        let base = 0x1_2340_0000;
        for size in [PAGE_4K, PAGE_64K, PAGE_2M] {
            for pte_kind in [0, 0x06, 0x09, 0x0f, 0xff] {
                for (read_only, volatile) in [(false, false), (false, true), (true, false), (true, true)] {
                    for aperture in [APERTURE_VIDMEM, APERTURE_SYSMEM_COHERENT] {
                        let count = size / PAGE_4K;
                        let mapped = if aperture == APERTURE_VIDMEM {
                            engine.map_vram_in_pdb_full(root, va, base, size, pte_kind, read_only, volatile, false)
                        } else {
                            engine.map_sysmem_in_pdb_full(
                                root, va, base, 0, count, pte_kind, read_only, volatile, false,
                            )
                        };
                        assert_eq!(mapped, status::OK);
                        let pt = engine.walk_v2_pte4k_checked(root, va).unwrap().unwrap();
                        mock.with(|m| {
                            for index in 0..count {
                                let phys = base + index * PAGE_4K;
                                let expected = encode_v2_pte(phys, aperture, pte_kind, read_only, volatile);
                                assert_eq!(m.read64(pt + index * 8), expected, "{size:#x} {aperture} {pte_kind:#x} {index}");
                            }
                        });
                    }
                }
            }
        }
        engine.clear_and_free();
    }

    #[test]
    fn preempt_wait_honors_manual_timeout_budget_and_default() {
        let mut sleeps = 0u32;
        let st_5ms = preempt_wait_loop(Some(5_000), || 1 << 20, || sleeps += 1);
        assert_eq!(st_5ms, NvStatus(0x65));
        assert_eq!(sleeps, 5_000);

        let mut zero_sleeps = 0u32;
        let st_0 = preempt_wait_loop(Some(0), || 1 << 20, || zero_sleeps += 1);
        assert_eq!(st_0, NvStatus(0x65));
        assert_eq!(zero_sleeps, 0);

        let ok_sleeps = Cell::new(0u32);
        let st_ok = preempt_wait_loop(
            Some(5_000),
            || if ok_sleeps.get() >= 3 { 0 } else { 1 << 20 },
            || ok_sleeps.set(ok_sleeps.get() + 1),
        );
        assert_eq!(st_ok, status::OK);
        assert_eq!(ok_sleeps.get(), 3);

        let mut def_sleeps = 0u32;
        let st_def = preempt_wait_loop(None, || 1 << 20, || def_sleeps += 1);
        assert_eq!(st_def, NvStatus(0x65));
        assert_eq!(def_sleeps, 50_000);
    }

    #[test]
    fn runlist_wait_loop_clears_or_times_out() {
        let sleeps = Cell::new(0u32);
        assert_eq!(
            runlist_wait_loop(
                || Ok(if sleeps.get() >= 2 { 0 } else { 1 << 20 }),
                || sleeps.set(sleeps.get() + 1),
            ),
            Ok(())
        );
        assert_eq!(sleeps.get(), 2);

        let mut timeout_sleeps = 0u32;
        assert_eq!(
            runlist_wait_loop(|| Ok(1 << 20), || timeout_sleeps += 1),
            Err(status::TIMEOUT)
        );
        assert_eq!(
            runlist_wait_loop(|| Err(status::INVALID_STATE), || unreachable!()),
            Err(status::INVALID_STATE)
        );
        assert_eq!(timeout_sleeps, 50_000);
    }

    #[test]
    fn uvm_runlist_submission_requires_checked_writes_and_completion() {
        let mock = MockPraminGuard::install();
        let expected_writes = [(RUNLIST_BASE_REG, 0x40), (RUNLIST_SUBMIT_REG, 0)];
        let runlists = nv_rs_core::rmapi::channel::Table::new();
        for (fail_offset, writes) in [(BUS_FLUSH_REG, 0), (RUNLIST_BASE_REG, 1), (RUNLIST_SUBMIT_REG, 2)] {
            let mut eng = LiveEngine::new();
            eng.active = true;
            eng.pci = mock.pci();
            eng.runlist_bufs[0] = [0x4_0000, 0x6_0000];
            mock.with(|m| {
                m.fail_bus_flush_after = (fail_offset == BUS_FLUSH_REG).then_some(m.bus_flushes);
                m.fail_runlist_write = Some(fail_offset);
                m.runlist_writes.clear();
                m.runlist_status_reads = 0;
            });

            assert_eq!(eng.uvm_submit_ce_runlist(0, &[], &runlists), status::INVALID_STATE);
            assert_eq!(mock.with(|m| m.runlist_writes.clone()), expected_writes[..writes]);
            assert_eq!(mock.with(|m| m.runlist_status_reads), 0);
            assert_eq!(eng.runlist_pending[0], [writes != 0, false]);

            if writes != 0 {
                mock.with(|m| m.runlist_status = 1 << 20);
                assert_eq!(eng.uvm_submit_ce_runlist(0, &[], &runlists), status::TIMEOUT);
                assert_eq!(eng.runlist_pending[0], [true, false]);
            }
            mock.with(|m| {
                m.fail_bus_flush_after = None;
                m.fail_runlist_write = None;
                m.runlist_status = 0;
                m.runlist_status_reads = 0;
            });
            assert_eq!(eng.uvm_submit_ce_runlist(0, &[], &runlists), status::OK);
            assert_eq!(mock.with(|m| m.runlist_status_reads), 1 + usize::from(writes != 0));
            assert_eq!(eng.runlist_pending[0], [false; 2]);
            eng.clear_and_free();
        }
    }

    #[test]
    fn uvm_runlist_update_keeps_rm_channel_in_submitted_buffer() {
        const RM_CHID: u32 = 19;
        const UVM_CHID: u16 = 70;
        const RUNLIST: u32 = 3;
        struct RmRunlists;

        impl RunlistOwner for RmRunlists {
            fn submit_runlist(&self, engine: &mut dyn Engine, gpu: u32, runlist: u32) -> NvStatus {
                let st = engine.runlist_begin(gpu, runlist);
                if st != status::OK {
                    return st;
                }
                let st = engine.runlist_group(gpu, [0x8000_0001, 1, 5, 0]);
                if st != status::OK {
                    return st;
                }
                let st = engine.runlist_channel(gpu, [0x1_0000, 0, RM_CHID, 0]);
                if st != status::OK {
                    return st;
                }
                engine.runlist_submit(gpu, runlist)
            }
        }

        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 4;
        eng.pci = mock.pci();
        eng.runlist_bufs[RUNLIST as usize] = [0x4_0000, 0x6_0000];
        assert_eq!(RmRunlists.submit_runlist(&mut eng, 4, RUNLIST), status::OK);

        let uvm = [(10, UVM_CHID, 0x2_0000, 0x3_0000)];
        assert_eq!(eng.uvm_submit_ce_runlist(RUNLIST, &uvm, &RmRunlists), status::OK);
        mock.with(|m| {
            assert_eq!(&m.runlist_writes[2..], &[
                (RUNLIST_BASE_REG, 0x60),
                (RUNLIST_SUBMIT_REG, (RUNLIST << 20) | 4),
            ]);
            assert_eq!(m.read64(0x6_0018) as u32 & 0xfff, u32::from(UVM_CHID));
            assert_eq!(m.read64(0x6_0038) as u32 & 0xfff, RM_CHID);
        });

        mock.with(|m| m.fail_runlist_write = Some(RUNLIST_SUBMIT_REG));
        assert_eq!(eng.uvm_submit_ce_runlist(RUNLIST, &[], &RmRunlists), status::INVALID_STATE);
        assert_eq!(eng.uvm_rl_entries[RUNLIST as usize].as_slice(), &uvm);

        mock.with(|m| m.fail_runlist_write = None);
        assert_eq!(eng.uvm_submit_ce_runlist(RUNLIST, &[], &RmRunlists), status::OK);
        mock.with(|m| {
            assert_eq!(&m.runlist_writes[6..], &[
                (RUNLIST_BASE_REG, 0x40),
                (RUNLIST_SUBMIT_REG, (RUNLIST << 20) | 2),
            ]);
            assert_eq!(m.read64(0x4_0018) as u32 & 0xfff, RM_CHID);
        });
        eng.clear_and_free();
    }

    #[test]
    fn map_preflight_keeps_rollback_journal_reserved_after_detach_confirmation() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000;
        let old_va = va + 0x20_0000;
        assert_eq!(eng.map_vram_in_pdb(pdb, va, 0x40_0000, 0x1000, 0), status::OK);
        assert_eq!(eng.map_vram_in_pdb(pdb, old_va, 0x50_0000, 0x1000, 0), status::OK);
        let (slot, leaf) = eng.walk_v2_pte4k_with_slot_checked(pdb, old_va).unwrap().unwrap();
        eng.pramin_write64_checked(slot, 0).unwrap();
        assert!(eng.unresolved_pt_detaches.reserve_one());
        eng.record_unresolved_pt_detach(pdb, 0, slot, leaf, 0x1000, true, true, false);

        assert!(eng.failed_pte_restores.reserve_one());
        let reserved = eng.failed_pte_restores.cap();
        let mut created = AutoKernelVec::new();
        assert_eq!(eng.prepare_v2_tables_tracked(pdb, &[(va, 1)], &mut created.0), Ok(()));
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.free_pt_4k.as_slice().contains(&leaf));
        assert_eq!(eng.failed_pte_restores.cap(), reserved);
        assert_eq!(eng.map_vram_in_pdb(pdb, va, 0x60_0000, 0x1000, 0), status::OK);
        assert_eq!(eng.failed_pte_restores.cap(), 0);
        eng.clear_and_free();
    }

    #[test]
    fn completed_map_and_unmap_release_pte_restore_capacity_when_empty() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000;

        assert_eq!(eng.map_vram_in_pdb(pdb, va, 0x40_0000, 0x1000, 0), status::OK);
        assert_eq!(eng.failed_pte_restores.cap(), 0);

        let (_, pte) = eng.walk_v2_pte4k_with_slot_checked(pdb, va).unwrap().unwrap();
        let restore = FailedPteRestore { pdb, pde0: 0, va, pte_addr: pte, state: PteRecoveryState::MapRollback };
        assert!(eng.failed_pte_restores.push(restore).is_some());
        let restore_capacity = eng.failed_pte_restores.cap();
        assert_eq!(eng.map_vram_in_pdb(pdb, va + 0x1000, 0x40_1000, 0x1000, 0), status::OK);
        assert_eq!(eng.unmap_in_pdb(pdb, va + 0x1000, 0x1000), status::OK);
        assert_eq!(eng.failed_pte_restores.as_slice(), &[restore]);
        assert_eq!(eng.failed_pte_restores.cap(), restore_capacity);

        assert_eq!(eng.unmap_in_pdb(pdb, va, 0x1000), status::OK);
        assert!(eng.failed_pte_restores.is_empty());
        assert_eq!(eng.failed_pte_restores.cap(), 0);
        eng.clear_and_free();
    }

    #[test]
    fn live_engine_unmap_default_vram_checked_and_sysmem_flags_contracts() {
        let mut eng = LiveEngine::new();
        // Inactive LiveEngine fails closed on nonzero unmap and accepts zero-size unmap.
        assert_eq!(
            eng.unmap_default_vram_checked(1, 0x1_0000, 0, false),
            status::OK
        );
        assert_eq!(
            eng.unmap_default_vram_checked(1, 0x1_0000, 0x1000, false),
            status::INVALID_STATE
        );
        // MMU v2 LiveEngine supports explicit PDBs, sysmem pte_kind, read_only, volatile, and
        // restore_sparse — failing with INVALID_STATE when inactive (not NOT_SUPPORTED).
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x06, false, true, false),
            status::INVALID_STATE
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x00, true, true, false),
            status::INVALID_STATE
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x00, false, false, true),
            status::INVALID_STATE
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0x2000, 0x1_0000, 1, 0, 1, 0x00, false, true, false),
            status::INVALID_STATE
        );
        assert_eq!(
            eng.map_space_vram_with_flags(1, 0, 0x1_0000, 0x2_0000, 0x1000, 0xfe, true, true, true),
            status::INVALID_STATE
        );
        assert_eq!(
            eng.map_space_vram_with_flags(
                1, 0x2000, 0x1_0000, 0x2_0000, 0x1000, 0xfe, false, false, false
            ),
            status::INVALID_STATE
        );

        // `last_map_unconfirmed` and `last_map_touched_ptes` lifecycle on LiveEngine.
        assert!(!eng.last_map_unconfirmed());
        assert!(!eng.take_last_map_touched_ptes(1));
        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        assert!(eng.last_map_unconfirmed());
        assert!(eng.take_last_map_unconfirmed(1));
        assert!(!eng.last_map_unconfirmed());
        assert!(eng.take_last_map_touched_ptes(1));
        assert!(!eng.take_last_map_touched_ptes(1));
        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        eng.clear_last_map_unconfirmed(1);
        assert!(!eng.last_map_unconfirmed());
        assert!(!eng.take_last_map_touched_ptes(1));

        // Verify MMU v2 PTE encoding bits for default-space sysmem & VRAM (`read_only` bit 6,
        // `volatile` bit 3, `APERTURE` bits 2:1, `VALID` bit 0, `KIND` bits 63:56).
        let phys = 0x0012_3450_0000u64;
        let addr_bits = (phys >> 12) << 8;
        assert_eq!(
            default_space_sysmem_pte(phys, false, false),
            addr_bits | 0x05
        );
        assert_eq!(
            default_space_sysmem_pte(phys, false, true),
            addr_bits | 0x0d
        );
        assert_eq!(
            default_space_sysmem_pte(phys, true, false),
            addr_bits | 0x45
        );
        assert_eq!(default_space_sysmem_pte(phys, true, true), addr_bits | 0x4d);
        let kind_bits = 0xfeu64 << 56;
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, false, false),
            kind_bits | addr_bits | 0x01
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, false, true),
            kind_bits | addr_bits | 0x09
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, true, false),
            kind_bits | addr_bits | 0x41
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, true, true),
            kind_bits | addr_bits | 0x49
        );

        // LiveEnginePool allows GA10x default-root generic sysmem (0x06) and VRAM flags when
        // GSP-routed (no LiveEngine entry), while rejecting unrepresentable kinds and unknown
        // nonzero PDBs, returning OK on default-root unmap when no GPU or GSP session exists,
        // and failing closed with NOT_SUPPORTED when retirement on an explicit PDB cannot be
        // confirmed.
        let mut pool = LiveEnginePool::new();
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                false,
                true,
                false
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                true,
                false,
                true
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x08,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0x2000_0000,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.map_space_vram_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                0x4000_0000,
                0x1000,
                0x06,
                true,
                true,
                true
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_vram_with_flags(
                0x1060,
                0x2000_0000,
                0x1_2000_0000,
                0x4000_0000,
                0x1000,
                0x06,
                false,
                false,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0, false),
            status::OK
        );
        #[cfg(not(nv_rs_edu_guest))]
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0x1000, false),
            status::OK
        );
        #[cfg(nv_rs_edu_guest)]
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );
        // LiveEnginePool prepare_space_map allows GA10x default-root and fails closed on
        // unknown explicit PDBs.
        assert_eq!(
            pool.prepare_space_map(0x1060, 0, 0x1_2000_0000, 0x1000),
            status::OK
        );
        assert_eq!(
            pool.prepare_space_map(0x1060, 0x2000_0000, 0x1_2000_0000, 0x1000),
            status::NOT_SUPPORTED
        );
        // An explicit non-zero PDB with no live engine or active GSP VAS cannot confirm
        // retirement and must fail closed with NOT_SUPPORTED.
        assert_eq!(
            pool.unmap_space_checked(0x1060, 0x2000_0000, 1, 0x1_2000_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );
    }

    #[test]
    fn alloc_vram_pt_preserves_headroom_and_reuses_reclaimed_4k_tables() {
        let mut eng = LiveEngine::new();
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1100_2000;

        // First two 4 KiB PT allocations succeed down to vram_floor + 16 MiB.
        let p1 = eng.alloc_vram_pt(0x1000).unwrap();
        let p2 = eng.alloc_vram_pt(0x1000).unwrap();
        assert_eq!((p1, p2), (0x1100_1000, 0x1100_0000));
        // Next PT allocation stops at the 16 MiB reserve, leaving general alloc_vram headroom.
        assert_eq!(eng.alloc_vram_pt(0x1000), None);
        assert!(eng.alloc_vram(0x10_0000, 0x1000).is_some());

        // Reclaimed 4 KiB tables pushed into free_pt_4k are reused even at the reserve boundary.
        assert!(eng.free_pt_4k.push(p1).is_some());
        assert_eq!(eng.alloc_vram_pt(0x1000), Some(p1));
        assert_eq!(eng.alloc_vram_pt(0x1000), None);
        eng.clear_and_free();
    }

    #[test]
    fn clamped_pascal_default_root_allocates_down_to_vram_floor() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = nv_rs_core::mmu::vram::legacy_vram_window(128 * 1024 * 1024);
        assert_eq!(floor, 112 * 1024 * 1024);
        assert_eq!(cursor, 124 * 1024 * 1024);

        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::Pascal(ChipId::Gp100);
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;

        assert_eq!(eng.pt_floor(true), floor);
        assert_eq!(eng.pt_floor(false), floor + PT_RESERVE_BYTES);
        // Explicit-PDB page tables still honor the 16 MiB headroom reserve.
        assert_eq!(eng.alloc_vram_pt_for_root(0x1000, false), None);

        // Default-root PDB and its full 4-level child chain allocate down to `vram_floor`.
        let pde3 = eng.ensure_rm_default_pdb().expect("default pdb");
        assert!(pde3 >= floor && pde3 < cursor);
        assert_eq!(
            eng.map_rm_default_vram(0x1_0000_0000, 0x20_0000, 0x1000, 0),
            status::OK
        );

        // Direct default-root PT allocation continues all the way down to `vram_floor`.
        eng.vram_cursor = floor + 0x5000;
        let pde2 = eng.alloc_vram_pt_for_root(0x1000, true).unwrap();
        let pde1 = eng.alloc_vram_pt_for_root(0x1000, true).unwrap();
        let pde0 = eng.alloc_vram_pt_for_root(0x2000, true).unwrap();
        let pte4k = eng.alloc_vram_pt_for_root(0x1000, true).unwrap();
        assert_eq!(
            (pde2, pde1, pde0, pte4k),
            (floor + 0x4000, floor + 0x3000, floor + 0x1000, floor)
        );
        assert_eq!(eng.alloc_vram_pt_for_root(0x1000, true), None);
        eng.clear_and_free();
    }

    #[test]
    fn invalid_v2_ranges_preserve_tables_and_journals() {
        use nv_rs_core::mmu::v2_map::{VA_LIMIT, VIDMEM_PHYS_LIMIT};

        const PAGE: u64 = 0x1000;
        const VRAM: u64 = 0x40_0000;
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;
        let pdb = eng.ensure_rm_default_pdb().unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pdb, PAGE, VRAM, PAGE, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng.begin_prepared_v2_tables(pdb, 0x20_0000, PAGE),
            status::OK
        );
        assert!(!eng.prepared_map_links.is_empty());
        let free_4k = [eng.alloc_vram_pt_for_root(PAGE, true).unwrap()];
        let free_8k = [eng.alloc_vram_pt_for_root(2 * PAGE, true).unwrap()];
        eng.free_pt_4k.push(free_4k[0]).unwrap();
        eng.free_pt_8k.push(free_8k[0]).unwrap();

        let vram = mock.with(|m| m.vram.clone());
        let flushes = mock.with(|m| (m.bus_flushes, m.tlb_flushes));
        let cursor = eng.vram_cursor;
        let owned_4k = eng.owned_pt_4k.as_slice().to_vec();
        let pool_caps =
            |eng: &LiveEngine| (eng.free_pt_4k.cap(), eng.free_pt_8k.cap(), eng.owned_pt_4k.cap());
        let pool_capacities = pool_caps(&eng);
        let detach_cap = eng.unresolved_pt_detaches.cap();
        let prepared = eng.prepared_map_links.as_slice().to_vec();
        let pte_table = eng.walk_v2_pte4k_checked(pdb, PAGE).unwrap().unwrap();
        assert!(eng
            .failed_pte_restores
            .push(FailedPteRestore {
                pdb,
                pde0: 0,
                va: PAGE,
                pte_addr: pte_table + 8,
                state: PteRecoveryState::MapRollback,
            })
            .is_some());
        let failed_restores = eng.failed_pte_restores.as_slice().to_vec();
        let restore_cap = eng.failed_pte_restores.cap();
        let prepared_cap = eng.prepared_map_links.cap();
        let check = |st, eng: &LiveEngine, op, va, extent: u64| {
            let context = format!("{op} base={va:#x} extent={extent:#x}");
            assert_eq!(st, status::INVALID_ARGUMENT, "{context}");
            mock.with(|m| {
                assert!(m.vram == vram, "{context}: page-table contents changed");
                assert_eq!((m.bus_flushes, m.tlb_flushes), flushes, "{context}");
            });
            assert_eq!(
                (eng.vram_cursor, eng.rm_default_pdb),
                (cursor, pdb),
                "{context}"
            );
            assert_eq!(eng.free_pt_4k.as_slice(), free_4k, "{context}");
            assert_eq!(eng.free_pt_8k.as_slice(), free_8k, "{context}");
            assert_eq!(eng.owned_pt_4k.as_slice(), owned_4k, "{context}");
            assert_eq!(pool_caps(eng), pool_capacities, "{context}");
            assert_eq!(eng.prepared_map_pdb, pdb, "{context}");
            assert_eq!(eng.prepared_map_links.as_slice(), prepared, "{context}");
            assert_eq!(eng.prepared_map_links.cap(), prepared_cap, "{context}");
            assert_eq!(
                eng.failed_pte_restores.as_slice(),
                failed_restores,
                "{context}"
            );
            assert_eq!(eng.failed_pte_restores.cap(), restore_cap, "{context}");
            assert!(eng.unresolved_pt_detaches.is_empty(), "{context}");
            assert_eq!(eng.unresolved_pt_detaches.cap(), detach_cap, "{context}");
            assert!(!eng.pending_unmap_invalidation, "{context}");
            assert_eq!(eng.pending_unmap_invalidation_pdb, 0, "{context}");
            assert!(
                !eng.last_map_touched_ptes && !eng.last_map_unconfirmed,
                "{context}"
            );
        };

        for (va, size) in [
            (PAGE + 1, PAGE),
            (PAGE + 8, PAGE),
            (PAGE, u64::MAX),
            (u64::MAX - 0xfff, PAGE),
            (u64::MAX - 0x1fff, 3 * PAGE),
            (VA_LIMIT - PAGE, 2 * PAGE),
            (VA_LIMIT, PAGE),
        ] {
            let pages = size.div_ceil(PAGE);
            check(
                eng.map_sysmem_in_pdb_full(pdb, va, 1, 0, pages, 0, false, true, false),
                &eng,
                "map_sysmem_in_pdb_full",
                va,
                pages,
            );
            check(
                eng.map_vram_in_pdb_full(pdb, va, VRAM, size, 0, false, false, false),
                &eng,
                "map_vram_in_pdb_full",
                va,
                size,
            );
            check(
                eng.begin_prepared_v2_tables(pdb, va, size),
                &eng,
                "begin_prepared_v2_tables",
                va,
                size,
            );
            check(
                eng.prepare_v2_tables(pdb, va, size),
                &eng,
                "prepare_v2_tables",
                va,
                size,
            );
            check(
                eng.unmap_in_pdb_checked(pdb, va, size, false),
                &eng,
                "unmap_in_pdb_checked",
                va,
                size,
            );
        }
        check(
            eng.map_sysmem_in_pdb_full(pdb, PAGE, 1, 0, u64::MAX, 0, false, true, false),
            &eng,
            "map_sysmem_in_pdb_full",
            PAGE,
            u64::MAX,
        );
        for (phys, size) in [
            (VRAM + 8, PAGE),
            (u64::MAX - 0xfff, PAGE),
            (u64::MAX - 0x1fff, 3 * PAGE),
            (VIDMEM_PHYS_LIMIT - PAGE, 2 * PAGE),
            (VIDMEM_PHYS_LIMIT, PAGE),
        ] {
            check(
                eng.map_vram_in_pdb_full(pdb, PAGE, phys, size, 0, false, false, false),
                &eng,
                "map_vram_in_pdb_full (physical base)",
                phys,
                size,
            );
        }
        eng.finish_prepared_v2_tables(pdb, false);
        eng.clear_and_free();
    }

    #[test]
    fn preflight_failure_detaches_only_new_links_and_reclaims_or_quarantines() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        // Allocate explicit PDB `pde3` and pre-populate the last 2 MiB slot of PDE0[0]
        // (`va = 0x1fe0_0000`, i3=0, i2=0, i1=0, i0=255).
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(eng.prepare_v2_tables(pde3, 0x1fe0_0000, 0x1000), status::OK);

        let e3_0 = mock.with(|m| m.read64(pde3));
        assert_eq!(e3_0 & 0x7, 0x2);
        let pde2 = (e3_0 >> 8) << 12;
        let e2_0 = mock.with(|m| m.read64(pde2));
        assert_eq!(e2_0 & 0x7, 0x2);
        let pde1 = (e2_0 >> 8) << 12;
        let e1_0 = mock.with(|m| m.read64(pde1));
        assert_eq!(e1_0 & 0x7, 0x2);
        let pde0_0 = (e1_0 >> 8) << 12;
        let e0_255 = mock.with(|m| m.read64(pde0_0 + 255 * 16 + 8));
        assert_eq!(e0_255 & 0x7, 0x2);

        // Leave exactly 12 KiB above the 16 MiB explicit-PDB reserve: enough for Chunk 1
        // (`va = 0x2000_0000`, i1=1, i0=0) to allocate a new 8 KiB PDE0 + 4 KiB PTE4K,
        // forcing Chunk 2 (`va = 0x2020_0000`, i1=1, i0=1) to fail with NO_MEMORY.
        let pt_floor = eng.pt_floor(false);
        eng.vram_cursor = pt_floor + 0x3000;
        let flushes_before = mock.with(|m| m.tlb_flushes);

        assert_eq!(
            eng.map_vram_in_pdb_full(
                pde3,
                0x1fe0_0000,
                0x40_0000,
                0x60_0000,
                0,
                false,
                false,
                false
            ),
            status::NO_MEMORY
        );
        assert!(!eng.last_map_touched_ptes);
        assert!(!eng.last_map_unconfirmed);

        // Pre-existing links remain untouched.
        assert_eq!(mock.with(|m| m.read64(pde3)), e3_0);
        assert_eq!(mock.with(|m| m.read64(pde2)), e2_0);
        assert_eq!(mock.with(|m| m.read64(pde1)), e1_0);
        assert_eq!(mock.with(|m| m.read64(pde0_0 + 255 * 16 + 8)), e0_255);

        // Newly created links for i1=1 (`pde0_1`) and its child `pte4k_1` are detached,
        // TLB invalidation ran, and both pages were returned to the free pools.
        assert_eq!(mock.with(|m| m.read64(pde1 + 8)), 0);
        assert!(mock.with(|m| m.tlb_flushes) > flushes_before);
        assert_eq!(eng.free_pt_8k.as_slice(), &[pt_floor + 0x1000]);
        assert_eq!(eng.free_pt_4k.as_slice(), &[pt_floor]);
        assert!(eng.unresolved_pt_detaches.is_empty());

        // Repeat with TLB flush failing during rollback: pages must NOT be returned to free
        // pools prematurely and must be quarantined until a later retry confirms invalidation.
        mock.with(|m| m.fail_tlb_flush = true);
        assert_eq!(
            eng.prepare_v2_tables(pde3, 0x1fe0_0000, 0x60_0000),
            status::NO_MEMORY
        );
        assert_eq!(mock.with(|m| m.read64(pde1 + 8)), 0);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.free_pt_8k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);

        // Once TLB invalidation recovers, the next call on `pde3` drains quarantine and
        // returns both tables to the free pools.
        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(eng.prepare_v2_tables(pde3, 0x1fe0_0000, 0x1000), status::OK);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(eng.free_pt_4k.as_slice(), &[pt_floor]);
        assert_eq!(eng.free_pt_8k.as_slice(), &[pt_floor + 0x1000]);
        eng.clear_and_free();
    }

    #[test]
    fn unmap_failed_reclaim_detach_quarantines_and_recovers_on_retry() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x0)
            .unwrap()
            .unwrap();

        // Allow the first TLB flush (leaf PTE retirement) and first pde0_slot write (detach),
        // then fail the second TLB flush (reclaim invalidation) and the restore write to pde0_slot.
        let base_flushes = mock.with(|m| m.tlb_flushes);
        mock.with(|m| {
            m.fail_tlb_after = Some(base_flushes + 1);
            m.fail_write_phys = Some(pde0_slot);
            m.skip_fail_write_hits = 2; // 2 dwords for the initial 64-bit clear write
        });

        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
            status::OK
        );
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), 0);
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].child_phys, pte4k);

        // Clear fault injection and issue a subsequent unmap: quarantine retries and reclaims `pte4k`.
        mock.with(|m| {
            m.fail_tlb_after = None;
            m.fail_write_phys = None;
            m.skip_fail_write_hits = 0;
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
            status::OK
        );
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k]);
        eng.clear_and_free();
    }

    #[test]
    fn maxwell_uvm_unmap_retries_failed_pte_clear_across_pde_boundary() {
        let mock = MockPraminGuard::install();
        mock.with(|m| m.mmu_ctrl_val = 0x0001_8000);
        let mut eng = LiveEngine::new();
        eng.active      = true;
        eng.pci         = mock.pci();
        eng.arch_mode   = EngineArchMode::Maxwell(ChipId::Gm204);
        eng.vram_floor  = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;
        let (pde3, pde0) = eng.uvm_create_vas().unwrap();
        let va = (1 << 26) - 0x1000;
        assert_eq!(eng.uvm_map_range(pde3, pde0, va, 0x8000, 0x3000, false), Some(Ok(())));
        let (last, first, adjacent) = mock.with(|m| {
            let last = mmu_v1::decode_pde_multi(m.read64(pde3)).addr_small + 0x3fff * 8;
            let first = mmu_v1::decode_pde_multi(m.read64(pde3 + 8)).addr_small;
            let adjacent = m.read64(first + 8);
            assert_ne!(m.read64(last), 0);
            assert_ne!(m.read64(first), 0);
            assert_ne!(adjacent, 0);
            m.fail_write_phys = Some(first);
            m.tlb_commands.clear();
            (last, first, adjacent)
        });
        assert_eq!(eng.uvm_unmap_range(pde3, pde0, va, 0x2000, pde3), status::INVALID_STATE);
        mock.with(|m| {
            assert_eq!(m.read64(last), 0);
            assert_ne!(m.read64(first), 0);
            assert!(m.tlb_commands.is_empty());
            m.fail_write_phys = None;
        });
        assert_eq!(eng.uvm_unmap_range(pde3, pde0, va, 0x2000, pde3), status::OK);
        mock.with(|m| {
            assert_eq!((m.read64(last), m.read64(first)), (0, 0));
            assert_eq!(m.read64(first + 8), adjacent);
            assert_eq!(m.tlb_commands.len(), 1);
        });
    }

    #[test]
    fn uses_mmu_v2_and_unconfirmed_map_tracking_match_arch() {
        let mut eng = LiveEngine::new();
        assert!(eng.uses_mmu_v2());
        eng.arch_mode = EngineArchMode::Pascal(ChipId::Gp100);
        assert!(eng.uses_mmu_v2());
        eng.arch_mode = EngineArchMode::GspRm(ArchFamily::Ampere);
        assert!(eng.uses_mmu_v2());
        eng.arch_mode = EngineArchMode::Maxwell(ChipId::Gm204);
        assert!(!eng.uses_mmu_v2());

        assert_eq!(
            eng.prepare_space_map(0, 0x2000, 0x1000, 0x1000),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_vram(0, 0x2000, 0x1000, 0x4000, 0x1000, 0),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_sysmem(0, 0x2000, 0x1000, 1, 0, 1),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.unmap_space(0, 0x2000, 0x1000, 0x1000),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.unmap_space_checked(0, 0x2000, 1, 0x1000, 0x1000, true),
            status::NOT_SUPPORTED
        );

        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        assert!(eng.last_map_unconfirmed());
        assert!(eng.take_last_map_unconfirmed(0));
        assert!(!eng.last_map_unconfirmed());
        assert!(eng.take_last_map_touched_ptes(0));
        assert!(!eng.take_last_map_touched_ptes(0));
        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        eng.clear_last_map_unconfirmed(0);
        assert!(!eng.last_map_unconfirmed());
        assert!(!eng.take_last_map_touched_ptes(0));
    }

    #[test]
    fn uvm_v2_maps_and_unmaps_only_inside_the_installed_pde0_window() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active      = true;
        eng.pci         = mock.pci();
        eng.arch_mode   = EngineArchMode::VoltaGv100;
        eng.vram_floor  = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let (pde3, pde0) = eng.uvm_create_vas().unwrap();
        let base = 0x1_0000_0000;
        let end = 0x1_2000_0000;
        let last = end - 0x1000;
        assert_eq!(eng.uvm_map_range(pde3, pde0, base, 0x8000, 0x1000, false), Some(Ok(())));
        assert_eq!(eng.uvm_map_range(pde3, pde0, last, 0x9000, 0x1000, false), Some(Ok(())));
        let (first_pte, last_pte, before, flushes) = mock.with(|m| {
            let first_pte = (m.read64(pde0 + 8) >> 8) << 12;
            let last_pte = ((m.read64(pde0 + 255 * 16 + 8) >> 8) << 12) + 511 * 8;
            assert_eq!((m.read64(first_pte), m.read64(last_pte)), (0x80d, 0x90d));
            m.fail_read_phys = Some(pde0 + 8);
            m.fail_read_remaining = 1;
            (first_pte, last_pte, m.vram.clone(), m.tlb_flushes)
        });

        for (va, bytes) in [
            (0x0fff_f000, 0x2000),
            (base - (end - base), 0x1000),
            (base - 0x1000, 0x2000),
            (end, 0x1000),
            (last, 0x1001),
            (base, 0),
            (base + 1, 0x1000),
            (base, u64::MAX),
            (u64::MAX & !0xfff, 0x1000),
        ] {
            assert_eq!(eng.uvm_map_range(pde3, pde0, va, 0xa000, bytes, false), None);
            assert_eq!(eng.uvm_unmap_range(pde3, pde0, va, bytes, 0), status::INVALID_ARGUMENT);
        }
        assert_eq!(eng.uvm_map_pages(pde3, pde0, end, &[0xa000]), None);
        assert_eq!(eng.uvm_map_pages(pde3, pde0, last, &[0xa000, 0xb000]), None);
        mock.with(|m| {
            assert_eq!(m.vram, before);
            assert_eq!(m.tlb_flushes, flushes);
            assert_eq!(m.fail_read_remaining, 1);
            m.fail_read_remaining = 0;
        });

        assert_eq!(eng.uvm_map_pages(pde3, pde0, last, &[0xa000]), Some(Ok(())));
        assert_eq!(mock.with(|m| m.read64(last_pte)), 0xa0d);
        assert_eq!(eng.uvm_unmap_range(pde3, pde0, last, 0x1000, 0), status::OK);
        assert_eq!(mock.with(|m| (m.read64(first_pte), m.read64(last_pte))), (0x80d, 0));
    }

    #[test]
    fn maxwell_default_page_dir_allocates_v1_root_while_v2_ops_reject() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::Maxwell(ChipId::Gm204);
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        // Active Maxwell engine with VRAM returns a 16 KiB zeroed MMU v1 default root.
        let root = eng.default_page_dir(0).expect("maxwell default root");
        assert_eq!(root, 0x11ff_c000);
        assert_eq!(root & 0xfff, 0);
        assert_eq!(eng.vram_cursor, root);
        // Repeated lookup returns the cached root without reallocating.
        assert_eq!(eng.default_page_dir(0), Some(root));
        assert_eq!(eng.vram_cursor, root);

        // MMU v2 operations still reject Maxwell without modifying the default root.
        assert_eq!(
            eng.prepare_space_map(0, 0, 0x1_0000, 0x1000),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_default_vram(0, 0x1_0000, 0x40_0000, 0x1000, 0),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_default_sysmem(0, 0x1_0000, 1, 0, 1, false),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_vram_with_flags(
                0, 0, 0x1_0000, 0x40_0000, 0x1000, 0, false, false, false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(0, 0, 0x1_0000, 1, 0, 1, 0, false, true, false),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.unmap_default_vram_checked(0, 0x1_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );
        assert_eq!(eng.vram_cursor, root);

        // Insufficient VRAM for the 16 KiB Maxwell root fails cleanly with None.
        let mut oom_eng = LiveEngine::new();
        oom_eng.active = true;
        oom_eng.pci = mock.pci();
        oom_eng.arch_mode = EngineArchMode::Maxwell(ChipId::Gm204);
        oom_eng.vram_floor = 0x1000_0000;
        oom_eng.vram_cursor = 0x1000_3000;
        assert_eq!(oom_eng.default_page_dir(0), None);
        assert_eq!(oom_eng.vram_cursor, 0x1000_3000);
        eng.clear_and_free();
    }

    #[test]
    fn quarantine_capacity_prereserved_before_link_publish_and_unmap_reclaim() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let cursor_before_preflight = eng.vram_cursor;

        // Part A: if quarantine capacity reservation fails during preflight, no child link is
        // published and no VRAM is consumed. (Allow 1 alloc for `created_links.reserve_one`,
        // then fail `unresolved_pt_detaches.reserve_total`.)
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(1);
            assert_eq!(eng.prepare_v2_tables(pde3, 0x0, 0x1000), status::NO_MEMORY);
        }
        assert_eq!(mock.with(|m| m.read64(pde3)), 0);
        assert_eq!(eng.vram_cursor, cursor_before_preflight);
        assert!(eng.unresolved_pt_detaches.is_empty());

        // Part B: map 1 page cleanly, then fail quarantine reserve during unmap reclaim.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x0)
            .unwrap()
            .unwrap();
        let expected_pde0 = ((pte4k >> 12) << 8) | 2;
        // Pre-reserve `free_pt_4k` and drop prior quarantine capacity so only
        // `unresolved_pt_detaches` needs to grow, then allow 1 allocation for
        // `empty_tables.push` and fail `unresolved_pt_detaches.reserve_total`.
        assert!(eng.free_pt_4k.reserve_total(1));
        assert!(eng.failed_pte_restores.reserve_total(1));
        eng.unresolved_pt_detaches.clear_and_free();
        assert_eq!(eng.unresolved_pt_detaches.cap(), 0);
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(1);
            assert_eq!(
                eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
                status::OK
            );
        }
        // Leaf PTE is cleared, but empty leaf table stays linked because quarantine reserve failed.
        assert_eq!(mock.with(|m| m.read64(pte4k)), 0);
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), expected_pde0);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.unresolved_pt_detaches.is_empty());

        // Part C: once preflight has reserved quarantine capacity before publishing links,
        // failing free-pool growth during `retire_created_pt_links` still preserves every
        // detached page in `unresolved_pt_detaches` under complete `kvzalloc` OOM.
        eng.free_pt_4k.clear_and_free();
        eng.free_pt_8k.clear_and_free();
        let mut created = AutoKernelVec::<CreatedPtLink>::new();
        let pte4k_new = eng
            .walk_or_alloc_v2_pte4k_checked(pde3, 0x2000_0000, &mut created.0)
            .unwrap();
        assert_eq!(created.0.len(), 2); // new pde0 + new pte4k
        eng.pending_unmap_invalidation = true;
        eng.pending_unmap_invalidation_pdb = pde3;
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            eng.retire_created_pt_links(pde3, &mut created.0);
        }
        assert!(created.0.is_empty());
        assert!(!eng.pending_unmap_invalidation);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert!(eng
            .unresolved_pt_detaches
            .as_slice()
            .iter()
            .any(|e| e.child_phys == pte4k_new));
        // Recovery drains quarantine once memory pressure clears.
        assert_eq!(eng.prepare_v2_tables(pde3, 0x0, 0x1000), status::OK);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.free_pt_4k.as_slice().contains(&pte4k_new));
        assert_eq!(eng.free_pt_8k.len(), 1);
        eng.clear_and_free();
    }

    #[test]
    fn unmap_confirmed_reclaim_retires_quarantine_record_and_prevents_double_free() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x0)
            .unwrap()
            .unwrap();
        let expected_pde0 = ((pte4k >> 12) << 8) | 2;

        // Unmap #1: leaf PTE clear + TLB flush #1 succeed, detach succeeds, reclaim TLB flush #2
        // fails, restore of `pde0_slot` succeeds, and the post-restore bus flush fails ->
        // leaf remains linked AND is recorded in `unresolved_pt_detaches` with `parent_cleared=false`.
        let base_tlb = mock.with(|m| m.tlb_flushes);
        let base_bus = mock.with(|m| m.bus_flushes);
        mock.with(|m| {
            m.fail_tlb_after = Some(base_tlb + 1);
            // Bus flush 1: after leaf PTE clear. Bus flushes 2 & 3: inside GV100
            // `flush_tlb_checked` #1. Bus flush 4: after detach write.
            // Bus flush 5: after restore write (fails!).
            m.fail_bus_flush_after = Some(base_bus + 4);
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
            status::OK
        );
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), expected_pde0);
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].child_phys, pte4k);
        assert!(!eng.unresolved_pt_detaches.as_slice()[0].parent_cleared);

        // Unmap #2 with reclaim still failing (TLB flush #2 fails): quarantine record is RETAINED
        // and `pte4k` is NOT pushed to `free_pt_4k`.
        let base_tlb2 = mock.with(|m| m.tlb_flushes);
        mock.with(|m| {
            m.fail_bus_flush_after = None;
            m.fail_tlb_after = Some(base_tlb2 + 1);
            // Skip quarantine retry via transient read failure on `pde0_slot` (1 dword read fails).
            m.fail_read_phys = Some(pde0_slot);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
            status::OK
        );
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), expected_pde0);
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);

        // Unmap #3: quarantine retry skips the record (transient read failure on `pde0_slot`),
        // then the unmap walk itself detaches `pte4k`, confirms invalidation, retires the
        // matching quarantine record, and pushes `pte4k` to `free_pt_4k` ONCE.
        mock.with(|m| {
            m.fail_tlb_after = None;
            m.fail_bus_flush_after = None;
            m.fail_read_phys = Some(pde0_slot);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
            status::OK
        );
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), 0);
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k]);
        assert!(eng.unresolved_pt_detaches.is_empty());

        // Reassign `pte4k` to a second address space `pde3_other`, then trigger another pass on
        // `pde3`: `pte4k` must NEVER be double-pooled while live in `pde3_other`.
        let pde3_other = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3_other, 0x0, 0x80_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
            status::OK
        );
        assert!(eng.free_pt_4k.is_empty());
        eng.clear_and_free();
    }

    #[test]
    fn scatter_prepare_abort_reclaims_unused_tables_and_preserves_existing_and_sparse() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        // Pre-existing mapping at VA 0x0 (slot 0 of PDE0[0]).
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (slot0, pte4k_0) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x0)
            .unwrap()
            .unwrap();
        let slot0_val = mock.with(|m| m.read64(slot0));
        let pte0_val = mock.with(|m| m.read64(pte4k_0));

        // Case A: scatter `prepare_space_map` allocates tables for [0x20_0000, 0x60_0000),
        // then extent 0 fails allocating `old_ptes` before touching any leaf PTE ->
        // `finish_space_map(..., false)` reclaims both newly linked tables while preserving slot 0.
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x20_0000, 0x40_0000),
            status::OK
        );
        assert_eq!(eng.prepared_map_links.len(), 2);
        let (slot1, pte4k_1) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x20_0000)
            .unwrap()
            .unwrap();
        let (slot2, pte4k_2) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x40_0000)
            .unwrap()
            .unwrap();
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(
                eng.map_space_vram_with_flags(
                    0, pde3, 0x20_0000, 0x80_0000, 0x1000, 0, false, false, false
                ),
                status::NO_MEMORY
            );
        }
        assert!(!eng.last_map_touched_ptes);
        eng.finish_space_map(0, pde3, false);
        assert!(eng.prepared_map_links.is_empty());
        assert_eq!(mock.with(|m| m.read64(slot1)), 0);
        assert_eq!(mock.with(|m| m.read64(slot2)), 0);
        assert!(eng.free_pt_4k.as_slice().contains(&pte4k_1));
        assert!(eng.free_pt_4k.as_slice().contains(&pte4k_2));
        // Pre-existing mapping untouched.
        assert_eq!(mock.with(|m| m.read64(slot0)), slot0_val);
        assert_eq!(mock.with(|m| m.read64(pte4k_0)), pte0_val);

        // Case B: mid-scatter failure with `restore_sparse = true` across a new PDE0[1]
        // ([0x2000_0000, 0x2040_0000)): extent 0 is mapped and then unmapped with
        // `restore_sparse = true` (leaving `SPARSE_PTE` in `pte4k_a`), while extent 1's
        // untouched `pte4k_b` is reclaimed on `finish_space_map(..., false)`.
        eng.free_pt_4k.clear_len();
        eng.free_pt_8k.clear_len();
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x2000_0000, 0x40_0000),
            status::OK
        );
        assert_eq!(eng.prepared_map_links.len(), 3); // new pde0_1 + pte4k_a + pte4k_b
        let (slot_a, pte4k_a) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2000_0000)
            .unwrap()
            .unwrap();
        let (slot_b, pte4k_b) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2020_0000)
            .unwrap()
            .unwrap();
        assert_eq!(
            eng.map_space_vram_with_flags(
                0,
                pde3,
                0x2000_0000,
                0x90_0000,
                0x1000,
                0,
                false,
                false,
                true
            ),
            status::OK
        );
        assert_eq!(
            eng.unmap_space_checked(0, pde3, 0, 0x2000_0000, 0x1000, true),
            status::OK
        );
        eng.finish_space_map(0, pde3, false);
        assert!(eng.prepared_map_links.is_empty());
        // `pte4k_a` and its `SPARSE_PTE` stay linked; untouched `pte4k_b` is detached & reclaimed.
        assert_ne!(mock.with(|m| m.read64(slot_a)), 0);
        assert_eq!(
            mock.with(|m| m.read64(pte4k_a)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert_eq!(mock.with(|m| m.read64(slot_b)), 0);
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_b]);
        assert!(eng.free_pt_8k.is_empty());

        // Case C: mid-scatter failure with `restore_sparse = false` across a new PDE0[2]
        // ([0x4000_0000, 0x4040_0000)): prefix unmap reclaims `pte4k_c`, then abort reclaims
        // `pte4k_d` AND the now-empty `pde0_2` without double-freeing `pte4k_c`.
        eng.free_pt_4k.clear_len();
        eng.free_pt_8k.clear_len();
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x4000_0000, 0x40_0000),
            status::OK
        );
        assert_eq!(eng.prepared_map_links.len(), 3);
        let pde0_2 = eng.prepared_map_links.as_slice()[0].child_phys;
        let (_, pte4k_c) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x4000_0000)
            .unwrap()
            .unwrap();
        let (_, pte4k_d) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x4020_0000)
            .unwrap()
            .unwrap();
        assert_eq!(
            eng.map_space_vram_with_flags(
                0,
                pde3,
                0x4000_0000,
                0xa0_0000,
                0x1000,
                0,
                false,
                false,
                false
            ),
            status::OK
        );
        assert_eq!(
            eng.unmap_space_checked(0, pde3, 0, 0x4000_0000, 0x1000, false),
            status::OK
        );
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_c]);
        eng.finish_space_map(0, pde3, false);
        assert!(eng.prepared_map_links.is_empty());
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_c, pte4k_d]);
        assert_eq!(eng.free_pt_8k.as_slice(), &[pde0_2]);
        assert!(eng
            .walk_v2_pte4k_checked(pde3, 0x4000_0000)
            .unwrap()
            .is_none());
        assert!(eng
            .walk_v2_pte4k_checked(pde3, 0x4020_0000)
            .unwrap()
            .is_none());

        // Case D: commit clears the preparation journal while keeping prepared tables linked.
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x6000_0000, 0x1000),
            status::OK
        );
        assert!(!eng.prepared_map_links.is_empty());
        eng.finish_space_map(0, pde3, true);
        assert!(eng.prepared_map_links.is_empty());
        assert!(eng
            .walk_v2_pte4k_checked(pde3, 0x6000_0000)
            .unwrap()
            .is_some());
        eng.clear_and_free();
    }

    #[test]
    fn rollback_map_failure_restore_sparse_retains_populated_branch_and_retires_untouched() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        // Subcase A: 2-page remap across 2 MiB boundary (`0x1ff_f000` -> `0x200_0000`) with
        // `restore_sparse = true`, where slot 0 has a pre-existing valid PTE and preflight
        // allocates a brand-new leaf for slot 1. Page 1 read fails after page 0 is written ->
        // page 0's prior PTE is restored AND the untouched slot-1 leaf is retired.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x1ff_f000, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (_, pte4k_0) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x1ff_f000)
            .unwrap()
            .unwrap();
        let orig_pte_0 = mock.with(|m| m.read64(pte4k_0 + 511 * 8));
        // Predict the exact physical address `alloc_vram_pt_tracked` will hand to slot 1's leaf.
        let predicted_pte4k_1 = eng.vram_cursor - 0x1000;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_1);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x1ff_f000, 0x80_0000, 0x2000, 0, false, false, true),
            status::INVALID_STATE
        );
        assert!(!eng.last_map_unconfirmed);
        assert_eq!(mock.with(|m| m.read64(pte4k_0 + 511 * 8)), orig_pte_0);
        assert!(eng
            .walk_v2_pte4k_checked(pde3, 0x200_0000)
            .unwrap()
            .is_none());
        assert_eq!(eng.free_pt_4k.as_slice(), &[predicted_pte4k_1]);

        // Subcase B: brand-new PDE0[1] + two newly created leaf tables across 2 MiB boundary
        // (`0x201f_f000` -> `0x2020_0000`) with `restore_sparse = true`. Page 0 is written into
        // `pte4k_a` (restored to `SPARSE_PTE`), page 1 read fails on untouched `pte4k_b` ->
        // `pde0_1` and `pte4k_a` stay linked, while untouched `pte4k_b` is retired to `free_pt_4k`.
        eng.free_pt_4k.clear_len();
        eng.free_pt_8k.clear_len();
        // Allocation order in Pass 1: pde0_1 (0x2000), pte4k_a (0x1000), pte4k_b (0x1000).
        let predicted_pde0_1 = eng.vram_cursor - 0x2000;
        let predicted_pte4k_a = predicted_pde0_1 - 0x1000;
        let predicted_pte4k_b = predicted_pte4k_a - 0x1000;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_b);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x201f_f000, 0x90_0000, 0x2000, 0, false, false, true),
            status::INVALID_STATE
        );
        assert!(!eng.last_map_unconfirmed);
        assert_eq!(
            eng.walk_v2_pte4k_checked(pde3, 0x201f_f000).unwrap(),
            Some(predicted_pte4k_a)
        );
        assert_eq!(
            mock.with(|m| m.read64(predicted_pte4k_a + 511 * 8)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x2020_0000).unwrap(), None);
        assert_eq!(eng.free_pt_4k.as_slice(), &[predicted_pte4k_b]);
        assert!(eng.free_pt_8k.is_empty());

        // Subcase C: when rollback TLB invalidation fails (`last_map_unconfirmed == true`),
        // preserve the retirement skip for ALL newly created links.
        eng.free_pt_4k.clear_len();
        let predicted_pte4k_c = eng.vram_cursor - 0x1000;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_c);
            m.fail_read_remaining = 1;
            m.fail_tlb_flush = true;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x201f_f000, 0xa0_0000, 0x2000, 0, false, false, true),
            status::INVALID_STATE
        );
        assert!(eng.last_map_unconfirmed);
        assert_eq!(
            eng.walk_v2_pte4k_checked(pde3, 0x2020_0000).unwrap(),
            Some(predicted_pte4k_c)
        );
        assert!(eng.free_pt_4k.is_empty());
        eng.clear_and_free();
    }

    #[test]
    fn mark_retained_created_links_o1_leaf_index_retains_ancestors_and_retires_sibling_across_2m() {
        // Direct unit check on `mark_retained_created_links`: O(1) `created_leaf_idx` lookup
        // plus O(links) `parent_link_idx` propagation retains only the restored leaf and its
        // ancestor chain while leaving untouched sibling leaves and sibling subtrees unretained.
        let mut links = AutoKernelVec::<CreatedPtLink>::new();
        // idx 0: pde2 (root parent pre-existed)
        assert!(links
            .0
            .push(CreatedPtLink {
                parent_entry_phys: 0x1000,
                child_phys: 0x2000,
                child_bytes: 0x1000,
                parent_link_idx: NO_CREATED_LINK,
                pde3_index: 0,
                parent_cleared: false,
                retain: false,
                deferred_by_child: false,
                is_leaf: false,
                detach_started: false,
                sparse_adopted: false,
                sparse_adopt_pending: false,
            })
            .is_some());
        // idx 1: pde1 -> parent idx 0 (pde2)
        assert!(links
            .0
            .push(CreatedPtLink {
                parent_entry_phys: 0x2000,
                child_phys: 0x3000,
                child_bytes: 0x1000,
                parent_link_idx: 0,
                pde3_index: 0,
                parent_cleared: false,
                retain: false,
                deferred_by_child: false,
                is_leaf: false,
                detach_started: false,
                sparse_adopted: false,
                sparse_adopt_pending: false,
            })
            .is_some());
        // idx 2: pde0_a -> parent idx 1 (pde1)
        assert!(links
            .0
            .push(CreatedPtLink {
                parent_entry_phys: 0x3000,
                child_phys: 0x4000,
                child_bytes: 0x2000,
                parent_link_idx: 1,
                pde3_index: 0,
                parent_cleared: false,
                retain: false,
                deferred_by_child: false,
                is_leaf: false,
                detach_started: false,
                sparse_adopted: false,
                sparse_adopt_pending: false,
            })
            .is_some());
        // idx 3: pte4k_a0 -> parent idx 2 (pde0_a) [restored non-zero PTE]
        assert!(links
            .0
            .push(CreatedPtLink {
                parent_entry_phys: 0x4008,
                child_phys: 0x6000,
                child_bytes: 0x1000,
                parent_link_idx: 2,
                pde3_index: 0,
                parent_cleared: false,
                retain: false,
                deferred_by_child: false,
                is_leaf: true,
                detach_started: false,
                sparse_adopted: false,
                sparse_adopt_pending: false,
            })
            .is_some());
        // idx 4: pte4k_a1 -> parent idx 2 (pde0_a) [untouched sibling across 2 MiB boundary]
        assert!(links
            .0
            .push(CreatedPtLink {
                parent_entry_phys: 0x4018,
                child_phys: 0x7000,
                child_bytes: 0x1000,
                parent_link_idx: 2,
                pde3_index: 0,
                parent_cleared: false,
                retain: false,
                deferred_by_child: false,
                is_leaf: true,
                detach_started: false,
                sparse_adopted: false,
                sparse_adopt_pending: false,
            })
            .is_some());
        // idx 5: pde0_b -> parent idx 1 (pde1) [untouched sibling subtree]
        assert!(links
            .0
            .push(CreatedPtLink {
                parent_entry_phys: 0x3008,
                child_phys: 0x8000,
                child_bytes: 0x2000,
                parent_link_idx: 1,
                pde3_index: 0,
                parent_cleared: false,
                retain: false,
                deferred_by_child: false,
                is_leaf: false,
                detach_started: false,
                sparse_adopted: false,
                sparse_adopt_pending: false,
            })
            .is_some());
        // idx 6: pte4k_b0 -> parent idx 5 (pde0_b) [untouched sibling subtree leaf]
        assert!(links
            .0
            .push(CreatedPtLink {
                parent_entry_phys: 0x8008,
                child_phys: 0xa000,
                child_bytes: 0x1000,
                parent_link_idx: 5,
                pde3_index: 0,
                parent_cleared: false,
                retain: false,
                deferred_by_child: false,
                is_leaf: true,
                detach_started: false,
                sparse_adopted: false,
                sparse_adopt_pending: false,
            })
            .is_some());

        let mut old_ptes = AutoKernelVec::<JournaledPte>::new();
        // Pre-existing leaf PTE (`NO_CREATED_LINK`) must not retain any created link.
        assert!(old_ptes
            .0
            .push(JournaledPte {
                va: 0,
                pte_addr: 0x0500,
                prev: 0x1234,
                created_leaf_idx: NO_CREATED_LINK,
            })
            .is_some());
        // Restored zero PTE with `restore_sparse = false` must not retain `pte4k_a1`.
        assert!(old_ptes
            .0
            .push(JournaledPte {
                va: 0,
                pte_addr: 0x7000,
                prev: 0,
                created_leaf_idx: 4,
            })
            .is_some());
        // Restored non-zero PTE in `pte4k_a0` retains `pte4k_a0`, `pde0_a`, `pde1`, `pde2`.
        assert!(old_ptes
            .0
            .push(JournaledPte {
                va: 0,
                pte_addr: 0x6000,
                prev: nv_rs_core::mmu::bar2_setup::SPARSE_PTE,
                created_leaf_idx: 3,
            })
            .is_some());

        LiveEngine::mark_retained_created_links(&old_ptes.0, &mut links.0, false);
        let retained: [bool; 7] = [
            links.0.as_slice()[0].retain,
            links.0.as_slice()[1].retain,
            links.0.as_slice()[2].retain,
            links.0.as_slice()[3].retain,
            links.0.as_slice()[4].retain,
            links.0.as_slice()[5].retain,
            links.0.as_slice()[6].retain,
        ];
        assert_eq!(retained, [true, true, true, true, false, false, false]);

        // End-to-end check across a 2 MiB boundary mixing a pre-existing chunk (slot 0),
        // a newly created subtree (pde0_1 -> pte4k_a restored to SPARSE_PTE, pte4k_b untouched),
        // and a second untouched newly created leaf across the next 2 MiB boundary.
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        // Pre-populate VA `0x1ff_f000` (last page of PDE0[0] slot 0).
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x1ff_f000, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        // Map 3 chunks starting at `0x1ff_f000`:
        // - Chunk 0 (`0x1ff_f000`, 1 page): pre-existing leaf
        // - Chunk 1 (`0x200_0000`, 512 pages): new leaf `pte4k_1` (all 512 pages written -> SPARSE_PTE)
        // - Chunk 2 (`0x0220_0000`, 1 page): new leaf `pte4k_2` (fails read -> untouched sibling retired)
        let predicted_pte4k_1 = eng.vram_cursor - 0x1000;
        let predicted_pte4k_2 = predicted_pte4k_1 - 0x1000;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_2);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(
                pde3,
                0x1ff_f000,
                0x80_0000,
                (1 + 512 + 1) * 0x1000,
                0,
                false,
                false,
                true,
            ),
            status::INVALID_STATE
        );
        assert!(!eng.last_map_unconfirmed);
        assert_eq!(
            eng.walk_v2_pte4k_checked(pde3, 0x200_0000).unwrap(),
            Some(predicted_pte4k_1)
        );
        assert_eq!(
            mock.with(|m| m.read64(predicted_pte4k_1)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x0220_0000).unwrap(), None);
        assert_eq!(eng.free_pt_4k.as_slice(), &[predicted_pte4k_2]);
        eng.clear_and_free();
    }

    #[test]
    fn abort_prepared_map_links_unreadable_quarantines_and_retry_verifies_empty_before_detach() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        // Anchor PDE2/PDE1/PDE0[0] so subsequent prepares isolate new PDE0[1..3] subtrees.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // Case A: parent-slot read fails during `abort_prepared_map_links` under `kvzalloc` OOM
        // -> pre-reserved quarantine captures BOTH the unreadable leaf (`detach_started = false`)
        // AND its deferred ancestor `pde0_1` (retained only because `pte4k_a` could not be
        // checked), untouched sibling `pte4k_b` is reclaimed, and a later retry verifies emptiness
        // before detaching and reclaiming BOTH `pte4k_a` and `pde0_1`.
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x2000_0000, 0x40_0000),
            status::OK
        );
        assert_eq!(eng.prepared_map_links.len(), 3); // pde0_1, pte4k_a, pte4k_b
        let pde0_1 = eng.prepared_map_links.as_slice()[0].child_phys;
        let (slot_a, pte4k_a) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2000_0000)
            .unwrap()
            .unwrap();
        let (slot_b, pte4k_b) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2020_0000)
            .unwrap()
            .unwrap();
        assert!(eng.free_pt_4k.reserve_total(1));
        mock.with(|m| {
            m.fail_read_phys = Some(slot_a);
            m.fail_read_remaining = 1;
        });
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            eng.finish_space_map(0, pde3, false);
        }
        assert!(eng.prepared_map_links.is_empty());
        // Sibling `pte4k_b` was detached & reclaimed; unreadable `pte4k_a` and its deferred
        // ancestor `pde0_1` are both quarantined with `detach_started = false` and stay linked.
        assert_eq!(mock.with(|m| m.read64(slot_b)), 0);
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_b]);
        assert!(eng.free_pt_8k.is_empty());
        assert_ne!(mock.with(|m| m.read64(slot_a)), 0);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        let q = eng.unresolved_pt_detaches.as_slice()[0];
        assert_eq!(q.parent_entry_phys, slot_a);
        assert_eq!(q.child_phys, pte4k_a);
        assert!(!q.parent_cleared);
        assert!(!q.detach_started);
        assert!(!q.owns_child_alloc);
        let q_parent = eng.unresolved_pt_detaches.as_slice()[1];
        assert_eq!(q_parent.child_phys, pde0_1);
        assert!(!q_parent.parent_cleared);
        assert!(!q_parent.detach_started);
        assert!(!q_parent.owns_child_alloc);

        // Retry after read fault clears: verifies `pte4k_a` is all-zero, detaches `slot_a`,
        // then verifies `pde0_1` is all-zero, detaches `pde0_1`, flushes TLB, and reclaims BOTH.
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(mock.with(|m| m.read64(slot_a)), 0);
        assert!(eng.free_pt_4k.as_slice().contains(&pte4k_a));
        assert_eq!(eng.free_pt_8k.as_slice(), &[pde0_1]);

        // Case B: parent-slot read returns all-ones (`u64::MAX`) during abort for a leaf that
        // was ALREADY detached and reclaimed by prefix unmap -> retry sees `existing != expected`
        // with `!detach_started && !owns_child_alloc` and retires the leaf record WITHOUT
        // double-freeing `pte4k_c`, while reclaiming the now-empty deferred ancestor `pde0_2`.
        eng.free_pt_4k.clear_len();
        eng.free_pt_8k.clear_len();
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x4000_0000, 0x20_0000),
            status::OK
        );
        let pde0_2 = eng.prepared_map_links.as_slice()[0].child_phys;
        let (slot_c, pte4k_c) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x4000_0000)
            .unwrap()
            .unwrap();
        assert_eq!(
            eng.map_space_vram_with_flags(
                0,
                pde3,
                0x4000_0000,
                0x80_0000,
                0x1000,
                0,
                false,
                false,
                false
            ),
            status::OK
        );
        assert_eq!(
            eng.unmap_space_checked(0, pde3, 0, 0x4000_0000, 0x1000, false),
            status::OK
        );
        assert_eq!(mock.with(|m| m.read64(slot_c)), 0);
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_c]);
        // Simulate `pte4k_c` already being popped and reassigned elsewhere before abort runs.
        assert_eq!(eng.free_pt_4k.pop(), Some(pte4k_c));
        mock.with(|m| {
            m.ones_read_phys = Some(slot_c);
            m.ones_read_remaining = 2; // both 32-bit halves -> u64::MAX
        });
        eng.finish_space_map(0, pde3, false);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert!(!eng.unresolved_pt_detaches.as_slice()[0].detach_started);
        assert!(!eng.unresolved_pt_detaches.as_slice()[0].owns_child_alloc);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[1].child_phys, pde0_2);
        mock.with(|m| {
            m.ones_read_phys = None;
            m.ones_read_remaining = 0;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.unresolved_pt_detaches.is_empty());
        // Must NOT double-free `pte4k_c` back into `free_pt_4k`, while reclaiming empty `pde0_2`.
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.free_pt_8k.as_slice(), &[pde0_2]);

        // Case C: child-table scan fails during `abort_prepared_map_links`, then a later map
        // populates `pte4k_d` before retry succeeds -> retry re-verifies `pte4k_d` and its
        // deferred ancestor `pde0_3`, sees both are non-empty, retires both quarantine entries,
        // and leaves the populated subtree linked & live!
        eng.free_pt_4k.clear_len();
        eng.free_pt_8k.clear_len();
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x6000_0000, 0x20_0000),
            status::OK
        );
        let pde0_3 = eng.prepared_map_links.as_slice()[0].child_phys;
        let (slot_d, pte4k_d) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x6000_0000)
            .unwrap()
            .unwrap();
        let expected_slot_d = ((pte4k_d >> 12) << 8) | 2;
        mock.with(|m| {
            m.fail_read_phys = Some(pte4k_d + 8);
            m.fail_read_remaining = 1;
        });
        eng.finish_space_map(0, pde3, false);
        assert!(eng.prepared_map_links.is_empty());
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.free_pt_8k.is_empty());
        assert_eq!(mock.with(|m| m.read64(slot_d)), expected_slot_d);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        let qd = eng.unresolved_pt_detaches.as_slice()[0];
        assert_eq!(qd.parent_entry_phys, slot_d);
        assert_eq!(qd.child_phys, pte4k_d);
        assert!(!qd.parent_cleared);
        assert!(!qd.detach_started);
        assert!(!qd.owns_child_alloc);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[1].child_phys, pde0_3);

        // Skip the retry inside `map_vram_in_pdb_full` via a 1-shot read fault on `slot_d` so
        // the map populates `pte4k_d` while the quarantine records are still pending.
        mock.with(|m| {
            m.fail_read_phys = Some(slot_d);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(
                pde3,
                0x6000_0000,
                0x90_0000,
                0x1000,
                0,
                false,
                false,
                false,
            ),
            status::OK
        );
        let live_pte_d = mock.with(|m| m.read64(pte4k_d));
        assert_ne!(live_pte_d, 0);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);

        // Clear fault injection and run retry: populated `pte4k_d` and its ancestor `pde0_3`
        // must stay tracked (never dropped while still linked with nonzero entries), keep
        // `slot_d` and `live_pte_d` intact, and never pool either table until unmapped.
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert_eq!(mock.with(|m| m.read64(slot_d)), expected_slot_d);
        assert_eq!(mock.with(|m| m.read64(pte4k_d)), live_pte_d);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.free_pt_8k.is_empty());
        // Once the live mapping is unmapped, both `pte4k_d` and `pde0_3` reclaim cleanly.
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x6000_0000, 0x1000, false),
            status::OK
        );
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(mock.with(|m| m.read64(slot_d)), 0);
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_d]);
        assert_eq!(eng.free_pt_8k.as_slice(), &[pde0_3]);
        eng.clear_and_free();
    }

    #[test]
    fn unconfirmed_child_publication_recycles_after_confirmed_tlb_invalidation() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        // Anchor PDE2/PDE1/PDE0[0] via slot 0 (`va = 0x0`).
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (slot0, _) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x0)
            .unwrap()
            .unwrap();
        // Slot 1 inside the same PDE0[0] covers `va = 0x20_0000`.
        let slot1 = slot0 + 16;
        let predicted_pte4k_1 = eng.vram_cursor - 0x1000;

        // First parent write fails after `may_have_stored = true` WITHOUT storing into VRAM
        // (`slot1` remains 0), and rollback's `pramin_write64_checked(slot1, 0)` fails to read
        // `PRAMIN_WIN_REG` (`may_have_stored = false`), quarantining with `detach_started = false`
        // and `owns_child_alloc = true`.
        mock.with(|m| {
            m.fail_write_phys = Some(slot1);
            m.fail_pramin_win_read_after_write_fail = true;
        });
        assert_eq!(
            eng.prepare_v2_tables(pde3, 0x20_0000, 0x1000),
            status::INVALID_STATE
        );
        assert_eq!(mock.with(|m| m.read64(slot1)), 0);
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        let q = eng.unresolved_pt_detaches.as_slice()[0];
        assert_eq!(q.parent_entry_phys, slot1);
        assert_eq!(q.child_phys, predicted_pte4k_1);
        assert!(!q.parent_cleared);
        assert!(!q.detach_started);
        assert!(q.owns_child_alloc);

        // Retry #1: PRAMIN reads succeed (reading `slot1 == 0`), but TLB invalidation fails ->
        // `predicted_pte4k_1` MUST NOT be recycled yet and the record must stay queued.
        mock.with(|m| {
            m.fail_write_phys = None;
            m.fail_pramin_win_read_after_write_fail = false;
            m.fail_pramin_win_read_armed = false;
            m.fail_tlb_flush = true;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert!(eng.unresolved_pt_detaches.as_slice()[0].parent_cleared);
        assert!(eng.unresolved_pt_detaches.as_slice()[0].owns_child_alloc);

        // Retry #2: TLB invalidation succeeds -> `predicted_pte4k_1` is returned to `free_pt_4k`
        // and the quarantine record is retired.
        mock.with(|m| m.fail_tlb_flush = false);
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(eng.free_pt_4k.as_slice(), &[predicted_pte4k_1]);
        eng.clear_and_free();
    }

    #[test]
    fn half_failed_parent_slot_and_all_ones_child_scan_preserve_quarantine_records() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x2000_0000, 0x20_0000),
            status::OK
        );
        let pde0_1 = eng.prepared_map_links.as_slice()[0].child_phys;
        let (slot_a, pte4k_a) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2000_0000)
            .unwrap()
            .unwrap();
        let expected_slot_a = ((pte4k_a >> 12) << 8) | 2;

        // Abort with lower-half all-ones (`0x0000_0000_FFFF_FFFF`) on `slot_a`: must treat as
        // unreadable and quarantine both `pte4k_a` and deferred ancestor `pde0_1`.
        mock.with(|m| {
            m.ones_read_phys = Some(slot_a);
            m.ones_read_skip = 0;
            m.ones_read_remaining = 1;
        });
        eng.finish_space_map(0, pde3, false);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert_eq!(mock.with(|m| m.read64(slot_a)), expected_slot_a);

        // Retry with lower-half all-ones on `slot_a`: must preserve both records (never drop).
        mock.with(|m| {
            m.ones_read_phys = Some(slot_a);
            m.ones_read_skip = 0;
            m.ones_read_remaining = 1;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert!(eng.free_pt_4k.is_empty());

        // Retry with upper-half all-ones (`0xFFFF_FFFF_xxxx_xxxx`) on `slot_a`: must preserve both.
        mock.with(|m| {
            m.ones_read_phys = Some(slot_a);
            m.ones_read_skip = 1;
            m.ones_read_remaining = 1;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert!(eng.free_pt_4k.is_empty());

        // Child-table scan returning `u64::MAX` or a half-all-ones word must return `Err`
        // (unconfirmed), NOT `Ok(false)`, so retry preserves quarantine records.
        mock.with(|m| {
            m.ones_read_phys = Some(pte4k_a + 16);
            m.ones_read_skip = 0;
            m.ones_read_remaining = 2;
        });
        assert_eq!(
            eng.table_all_zero_checked(pte4k_a, 0x1000),
            Err(status::INVALID_STATE)
        );
        mock.with(|m| {
            m.ones_read_phys = Some(pte4k_a + 16);
            m.ones_read_skip = 1;
            m.ones_read_remaining = 1;
        });
        assert_eq!(
            eng.table_all_zero_checked(pte4k_a, 0x1000),
            Err(status::INVALID_STATE)
        );
        mock.with(|m| {
            m.ones_read_phys = Some(pte4k_a + 16);
            m.ones_read_skip = 0;
            m.ones_read_remaining = 2;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.free_pt_8k.is_empty());

        // Once reads recover, retry reclaims both `pte4k_a` and `pde0_1`.
        mock.with(|m| {
            m.ones_read_phys = None;
            m.ones_read_skip = 0;
            m.ones_read_remaining = 0;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_a]);
        assert_eq!(eng.free_pt_8k.as_slice(), &[pde0_1]);

        // Genuine nonzero entries (live PTE and `SPARSE_PTE`) still return `Ok(false)`.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x4000_0000, 0x80_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (_, pte4k_live) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x4000_0000)
            .unwrap()
            .unwrap();
        assert_eq!(eng.table_all_zero_checked(pte4k_live, 0x1000), Ok(false));
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x4000_0000, 0x1000, true),
            status::OK
        );
        assert_eq!(
            mock.with(|m| m.read64(pte4k_live)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert_eq!(eng.table_all_zero_checked(pte4k_live, 0x1000), Ok(false));
        eng.clear_and_free();
    }

    #[test]
    fn deferred_ancestor_reclaimed_after_child_resolves_and_preserved_if_populated() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // Part A: `pde0_1` deferred behind unreadable `pte4k_a` resolves in a single retry call
        // even if `pde0_1` appears BEFORE `pte4k_a` in `unresolved_pt_detaches` (multi-pass).
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x2000_0000, 0x20_0000),
            status::OK
        );
        let pde0_1 = eng.prepared_map_links.as_slice()[0].child_phys;
        let (_, pte4k_a) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2000_0000)
            .unwrap()
            .unwrap();
        mock.with(|m| {
            m.ones_read_phys = Some(pte4k_a + 8);
            m.ones_read_skip = 0;
            m.ones_read_remaining = 2; // all-ones child-table read
        });
        eng.finish_space_map(0, pde3, false);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        // Reverse order so parent (`pde0_1`) precedes child (`pte4k_a`).
        eng.unresolved_pt_detaches.as_mut_slice().swap(0, 1);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].child_phys, pde0_1);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[1].child_phys, pte4k_a);

        mock.with(|m| {
            m.ones_read_phys = None;
            m.ones_read_remaining = 0;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_a]);
        assert_eq!(eng.free_pt_8k.as_slice(), &[pde0_1]);
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x2000_0000).unwrap(), None);

        // Part B: sibling leaf holds `SPARSE_PTE`, while second leaf is unreadable during abort ->
        // `pde0_2` is genuinely retained (NOT queued for retry), and after retry reclaims the
        // empty unreadable leaf, `pde0_2` and the sparse leaf remain linked and live.
        eng.free_pt_4k.clear_len();
        eng.free_pt_8k.clear_len();
        assert_eq!(
            eng.prepare_space_map(0, pde3, 0x4000_0000, 0x40_0000),
            status::OK
        );
        let pde0_2 = eng.prepared_map_links.as_slice()[0].child_phys;
        let (slot_b, pte4k_b) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x4000_0000)
            .unwrap()
            .unwrap();
        let (slot_c, pte4k_c) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x4020_0000)
            .unwrap()
            .unwrap();
        assert_eq!(
            eng.map_space_vram_with_flags(
                0,
                pde3,
                0x4000_0000,
                0x80_0000,
                0x1000,
                0,
                false,
                false,
                true
            ),
            status::OK
        );
        assert_eq!(
            eng.unmap_space_checked(0, pde3, 0, 0x4000_0000, 0x1000, true),
            status::OK
        );
        mock.with(|m| {
            m.fail_read_phys = Some(slot_c);
            m.fail_read_remaining = 1;
        });
        eng.finish_space_map(0, pde3, false);
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].child_phys, pte4k_c);

        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(mock.with(|m| m.read64(slot_c)), 0);
        assert_ne!(mock.with(|m| m.read64(slot_b)), 0);
        assert_eq!(
            mock.with(|m| m.read64(pte4k_b)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert_eq!(eng.free_pt_4k.as_slice(), &[pte4k_c]);
        assert!(!eng.free_pt_8k.as_slice().contains(&pde0_2));
        eng.clear_and_free();
    }

    #[test]
    fn unconfirmed_rollback_queues_created_links_for_recovery_after_unmap_and_retry() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // Subcase A: direct explicit-PDB map creates `[pde0_1, pte4k_a, pte4k_b]` across a 2 MiB
        // boundary (`0x201f_f000` -> `0x2020_0000`), writes page 0 into `pte4k_a`, fails reading
        // `pte4k_b`, and fails the rollback write to `pte4k_a` -> `last_map_unconfirmed == true`,
        // live PTE stays in `pte4k_a`, and all 3 created links are handed to `unresolved_pt_detaches`.
        let predicted_pde0_1 = eng.vram_cursor - 0x2000;
        let predicted_pte4k_a = predicted_pde0_1 - 0x1000;
        let predicted_pte4k_b = predicted_pte4k_a - 0x1000;
        let pte_a_addr = predicted_pte4k_a + 511 * 8;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_b);
            m.fail_read_remaining = 1;
            m.fail_write_phys = Some(pte_a_addr);
            // 2 dwords for Pass-1 `pramin_zero_checked` + 2 dwords for Pass-2 PTE write ->
            // fail the rollback write back to `pte_a_addr`.
            m.skip_fail_write_hits = 4;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x201f_f000, 0x90_0000, 0x2000, 0, false, false, false),
            status::INVALID_STATE
        );
        assert!(eng.last_map_unconfirmed);
        assert_ne!(mock.with(|m| m.read64(pte_a_addr)), 0);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.free_pt_8k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 3);
        for &entry in eng.unresolved_pt_detaches.as_slice() {
            assert!(!entry.parent_cleared);
            assert!(!entry.detach_started);
            assert!(!entry.owns_child_alloc);
        }

        // Subsequent checked unmap clears the leftover PTE in `pte4k_a`, reclaims `pte4k_b` and
        // `pte4k_a`, AND reclaims the now-empty `pde0_1` via post-unmap retry.
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_write_phys = None;
            m.skip_fail_write_hits = 0;
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x201f_f000, 0x2000, false),
            status::OK
        );
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.free_pt_4k.as_slice().contains(&predicted_pte4k_a));
        assert!(eng.free_pt_4k.as_slice().contains(&predicted_pte4k_b));
        assert_eq!(eng.free_pt_8k.as_slice(), &[predicted_pde0_1]);
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x201f_f000).unwrap(), None);
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x2020_0000).unwrap(), None);

        // Subcase B: rollback clears PTEs cleanly but fails TLB invalidation
        // (`last_map_unconfirmed == true`) -> all 3 created tables are queued and reclaimed once
        // TLB invalidation recovers and retry runs.
        eng.free_pt_4k.clear_len();
        eng.free_pt_8k.clear_len();
        let predicted_pde0_2 = eng.vram_cursor - 0x2000;
        let predicted_pte4k_c = predicted_pde0_2 - 0x1000;
        let predicted_pte4k_d = predicted_pte4k_c - 0x1000;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_d);
            m.fail_read_remaining = 1;
            m.fail_tlb_flush = true;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x401f_f000, 0xa0_0000, 0x2000, 0, false, false, false),
            status::INVALID_STATE
        );
        assert!(eng.last_map_unconfirmed);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.free_pt_8k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 3);

        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_tlb_flush = false;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.free_pt_4k.as_slice().contains(&predicted_pte4k_c));
        assert!(eng.free_pt_4k.as_slice().contains(&predicted_pte4k_d));
        assert_eq!(eng.free_pt_8k.as_slice(), &[predicted_pde0_2]);
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x401f_f000).unwrap(), None);
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x4020_0000).unwrap(), None);
        eng.clear_and_free();
    }

    #[test]
    fn sparse_unmap_skips_prewalk_retry_and_writes_sparse_pte_into_quarantined_leaf() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        // Anchor PDE2/PDE1/PDE0[0] so `0x201f_f000..0x2020_1000` allocates a fresh PDE0[1]
        // plus two leaf tables (`pte4k_1`, `pte4k_2`) across the 2 MiB boundary.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        let predicted_pde0_1 = eng.vram_cursor - 0x2000;
        let predicted_pte4k_1 = predicted_pde0_1 - 0x1000;
        let predicted_pte4k_2 = predicted_pte4k_1 - 0x1000;
        // Two-page sparse map (`restore_sparse = true`) writes page 0 into `pte4k_1`, fails
        // reading `pte4k_2`, and fails rollback TLB invalidation -> `pte4k_1` and `pde0_1` are
        // retained (page 0 restored to `SPARSE_PTE`), while untouched empty `pte4k_2` is queued
        // in `unresolved_pt_detaches` while still linked in `pde0_1`.
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_2);
            m.fail_read_remaining = 1;
            m.fail_tlb_flush = true;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x201f_f000, 0x90_0000, 0x2000, 0, false, false, true),
            status::INVALID_STATE
        );
        assert!(eng.last_map_unconfirmed);
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert_eq!(
            eng.unresolved_pt_detaches.as_slice()[0].child_phys,
            predicted_pte4k_2
        );
        assert!(!eng.unresolved_pt_detaches.as_slice()[0].parent_cleared);
        assert_eq!(
            mock.with(|m| m.read64(predicted_pte4k_1 + 511 * 8)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert_eq!(mock.with(|m| m.read64(predicted_pte4k_2)), 0);

        // Once I/O recovers, a sparse unmap (`restore_sparse = true`) over the two-page range
        // MUST skip the pre-walk retry so `pte4k_2` is not detached before the walk writes
        // `SPARSE_PTE` into it, and post-walk retry must keep `pte4k_2` linked and intact.
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_tlb_flush = false;
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x201f_f000, 0x2000, true),
            status::OK
        );
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(
            eng.walk_v2_pte4k_checked(pde3, 0x2020_0000).unwrap(),
            Some(predicted_pte4k_2)
        );
        assert_eq!(
            mock.with(|m| m.read64(predicted_pte4k_1 + 511 * 8)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert_eq!(
            mock.with(|m| m.read64(predicted_pte4k_2)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        // Subsequent non-sparse unmap of an unrelated range must also keep `pte4k_2` linked.
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x0, 0x1000, false),
            status::OK
        );
        assert_eq!(
            eng.walk_v2_pte4k_checked(pde3, 0x2020_0000).unwrap(),
            Some(predicted_pte4k_2)
        );
        assert_eq!(
            mock.with(|m| m.read64(predicted_pte4k_2)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        eng.clear_and_free();
    }

    #[test]
    fn post_unmap_retry_retains_populated_failed_rollback_leaf_and_ancestor_until_unmapped() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        // Anchor PDE2/PDE1/PDE0[0] and map an unrelated page in the same PDB.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x8000_0000, 0x50_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // Failed direct map across a 2 MiB boundary leaves a live PTE in `pte4k_a` and queues
        // `[pte4k_b, pte4k_a, pde0_1]` in `unresolved_pt_detaches`.
        let predicted_pde0_1 = eng.vram_cursor - 0x2000;
        let predicted_pte4k_a = predicted_pde0_1 - 0x1000;
        let predicted_pte4k_b = predicted_pte4k_a - 0x1000;
        let pte_a_addr = predicted_pte4k_a + 511 * 8;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_b);
            m.fail_read_remaining = 1;
            m.fail_write_phys = Some(pte_a_addr);
            m.skip_fail_write_hits = 4;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x201f_f000, 0x90_0000, 0x2000, 0, false, false, false),
            status::INVALID_STATE
        );
        assert!(eng.last_map_unconfirmed);
        assert_ne!(mock.with(|m| m.read64(pte_a_addr)), 0);
        assert_eq!(eng.unresolved_pt_detaches.len(), 3);

        // Clear faults and run an UNRELATED unmap in the same PDB: empty `pte4k_b` is reclaimed,
        // while populated `pte4k_a` and its ancestor `pde0_1` MUST stay in
        // `unresolved_pt_detaches` (never dropped by post-unmap retry).
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_write_phys = None;
            m.skip_fail_write_hits = 0;
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x8000_0000, 0x1000, false),
            status::OK
        );
        assert!(eng.free_pt_4k.as_slice().contains(&predicted_pte4k_b));
        assert!(!eng.free_pt_4k.as_slice().contains(&predicted_pte4k_a));
        assert!(eng.free_pt_8k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert!(
            eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.child_phys == predicted_pte4k_a)
        );
        assert!(
            eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.child_phys == predicted_pde0_1)
        );

        // An unrelated map in the same PDB must also retain `[pte4k_a, pde0_1]`.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x8000_0000, 0x60_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);

        // Once the failed range itself is unmapped, BOTH `pte4k_a` AND its now-empty ancestor
        // `pde0_1` are detached and reclaimed cleanly!
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x201f_f000, 0x1000, false),
            status::OK
        );
        assert!(eng.failed_pte_restores.is_empty());
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.free_pt_4k.as_slice().contains(&predicted_pte4k_a));
        assert_eq!(eng.free_pt_8k.as_slice(), &[predicted_pde0_1]);
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, 0x201f_f000).unwrap(), None);
        eng.clear_and_free();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn pending_unmap_invalidation_pins_framebuffer_backing_on_its_gpu() {
        let mut pool = LiveEnginePool::new();
        let engine = &mut pool.engines[0];
        engine.gpu_id = 7;
        engine.pending_unmap_invalidation = true;
        engine.pending_unmap_invalidation_pdb = 0x1000;
        engine.pending_unmap_invalidation_pdbs.push(0x2000).unwrap();
        assert!(pool.uvm_fb_backing_in_use(7, 0x1000..0x2000));
        assert!(pool.uvm_fb_backing_in_use(7, 0x2000..0x3000));
        assert!(!pool.uvm_fb_backing_in_use(7, 0x3000..0x4000));
        assert!(!pool.uvm_fb_backing_in_use(8, 0x1000..0x2000));
        pool.engines[0].pending_unmap_invalidation_overflow = true;
        assert!(pool.uvm_fb_backing_in_use(7, 0x3000..0x4000));
        assert!(!pool.uvm_fb_backing_in_use(8, 0x3000..0x4000));
        pool.clear_and_free();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn pascal_bar1_recovery_retires_lifetime_after_confirmed_restore() {
        const GPU: u32 = 7;
        let mock = MockPraminGuard::install();
        let mut pool = LiveEnginePool::new();
        let gp100 = legacy_hal::chip::profile_for_chip(ChipId::Gp100);
        let engine = &mut pool.engines[0];
        engine.gpu_id = GPU;
        engine.active = true;
        let (old_lifetime, engine) = pool.uvm_engine(GPU).unwrap();
        engine.active = false;
        engine.pascal_userd_bar1 = Some(PascalUserdBar1 {
            data: 0x4000,
            bytes: 0x1000,
            previous_block: 0,
            previous_userd: 0,
            programmed_block: 0x8000_0004,
            programmed_userd: 1,
            ready: false,
        });

        mock.with(|m| m.bar1_block = 0x8000_0004);
        let activate = |pool: &mut LiveEnginePool| pool.activate_legacy(GPU, mock.pci(), gp100, 0x1000, 0x1_0000_0000, false);
        assert_eq!(activate(&mut pool), Err(-16));
        assert_eq!(pool.engines[0].gpu_id, GPU);
        assert!(!pool.uvm_lifetime_retired(old_lifetime));

        mock.with(|m| {
            m.bar1_block = 0;
            m.fail_bus_flush_after = Some(m.bus_flushes);
        });
        assert_eq!(activate(&mut pool), Err(-16));
        assert!(!pool.uvm_lifetime_retired(old_lifetime));

        mock.with(|m| m.fail_bus_flush_after = None);
        assert_eq!(activate(&mut pool), Ok(()));
        assert!(pool.uvm_lifetime_retired(old_lifetime));
        assert_ne!(pool.uvm_engine(GPU).unwrap().0, old_lifetime);
        pool.clear_and_free();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn first_open_keeps_reused_pt_generation_until_detach_invalidation() {
        let mock = MockPraminGuard::install();
        let mut pool = LiveEnginePool::new();
        let eng = &mut pool.engines[0];
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        eng.active = true;
        eng.gpu_id = 7;
        eng.pci_generation = 1;
        eng.pci = mock.pci();
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let leaf = eng.alloc_vram_pt(0x1000).unwrap();
        assert!(eng.reclaim_invalidated_pt(0x2000, leaf, 0x1000));
        assert_eq!(eng.alloc_vram_pt(0x1000), Some(leaf));
        assert!(eng.unresolved_pt_detaches.reserve_one());
        eng.record_unresolved_pt_detach(0x1000, 0, 0x2000, leaf, 0x1000, true, true, true);
        let generation = eng.unresolved_pt_detaches.as_slice()[0].child_generation;
        assert_ne!(generation, 0);

        mock.with(|m| m.fail_tlb_flush = true);
        assert!(!pool.deactivate_gpu(7));
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, 7, mock.pci(), 1), Err(-16));
        assert_eq!(pool.engines[0].unresolved_pt_detaches.as_slice()[0].child_generation, generation);
        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, 7, mock.pci(), 1), Ok(true));
        assert!(pool.engines[0].unresolved_pt_detaches.is_empty());
        assert_eq!(pool.engines[0].owned_pt_4k.cap(), 0);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn first_open_retries_failed_restore_in_existing_leaf_before_unpinning() {
        let mock = MockPraminGuard::install();
        let mut pool = LiveEnginePool::new();
        let eng = &mut pool.engines[0];
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        eng.active = true;
        eng.gpu_id = 7;
        eng.pci_generation = 1;
        eng.pci = mock.pci();
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000;
        assert_eq!(eng.map_space_vram_with_flags(0, pdb, va, 0x40_0000, 0x1000, 0, false, false, false), status::OK);
        let (_, leaf) = eng.walk_v2_pte4k_with_slot_checked(pdb, va).unwrap().unwrap();
        let stale_pte = leaf + 8;
        let existing_pte = mock.with(|m| {
            m.fail_tlb_remaining = 1;
            m.fail_write_phys = Some(stale_pte);
            m.skip_fail_write_hits = 2;
            m.read64(leaf)
        });
        assert_eq!(eng.map_space_vram_with_flags(0, pdb, va + 0x1000, 0x50_0000, 0x1000, 0, false, false, false), status::INVALID_STATE);
        assert_ne!(mock.with(|m| m.read64(stale_pte)), 0);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(!eng.pending_unmap_invalidation);
        assert_eq!(eng.failed_pte_restores.len(), 1);
        let (lifetime, _) = pool.uvm_engine(7).unwrap();

        assert!(!pool.deactivate_gpu(7));
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, 7, mock.pci(), 1), Err(-16));
        assert_ne!(mock.with(|m| m.read64(stale_pte)), 0);
        assert!(!pool.uvm_lifetime_retired(lifetime));

        mock.with(|m| {
            m.fail_write_phys = None;
            m.fail_tlb_flush = true;
        });
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, 7, mock.pci(), 1), Err(-16));
        assert_eq!(mock.with(|m| m.read64(stale_pte)), 0);
        assert!(!pool.uvm_lifetime_retired(lifetime));

        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, 7, mock.pci(), 1), Ok(true));
        assert!(pool.uvm_lifetime_retired(lifetime));
        assert_eq!(mock.with(|m| m.read64(leaf)), existing_pte);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn first_open_does_not_restore_bar1_on_replacement_at_same_slot() {
        let original = MockPraminGuard::install();
        let mut pool = LiveEnginePool::new();
        let eng = &mut pool.engines[0];
        eng.active = true;
        eng.gpu_id = 7;
        eng.pci_generation = 1;
        eng.pci = original.pci();
        eng.bar1_ext_pdb = 0x1000_1000;
        eng.bar1_ext_pde1 = 0x1000_0000;
        eng.bar1_ext_dir_end = 5;
        eng.bar1_ext_bytes = 0x8000_0000;
        let pde1_slot = eng.bar1_ext_pde1 + 4 * 8;
        original.with(|m| m.fail_write_phys = Some(pde1_slot));
        assert!(!pool.deactivate_gpu(7));
        original.with(|m| m.removed = true);
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, 7, original.pci(), 1), Err(-16));

        let released_token = original.pci();
        drop(original);
        let replacement = MockPraminGuard::install();
        assert_eq!(replacement.pci(), released_token);
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, 7, replacement.pci(), 2), Err(-16));
        assert_eq!(replacement.with(|m| m.read64(pde1_slot)), 0);
        assert!(replacement.with(|m| m.tlb_commands.is_empty()));
        pool.clear_and_free();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn pci_removal_retires_retained_backings_after_dma_drain() {
        let original = MockPraminGuard::install();
        let mut pool = LiveEnginePool::new();
        let gpu_id = 7;
        let engine = &mut pool.engines[0];
        engine.active = true;
        engine.gpu_id = gpu_id;
        engine.pci_generation = 1;
        engine.pci = original.pci();
        engine.arch_mode = EngineArchMode::Pascal(ChipId::Gp100);
        engine.pascal_userd_bar1 = Some(PascalUserdBar1 {
            data: 0x4000,
            bytes: 0x1000,
            previous_block: 0,
            previous_userd: 0,
            programmed_block: 0x8000_0004,
            programmed_userd: 1,
            ready: false,
        });
        let (lifetime, engine) = pool.uvm_engine(gpu_id).unwrap();
        engine.record_pending_unmap_invalidation(0x1000);
        original.with(|m| m.fail_bus_flush_after = Some(m.bus_flushes));
        assert!(!pool.deactivate_gpu(gpu_id));
        assert!(pool.engines[0].has_pascal_userd_bar1());
        assert!(!pool.defer_pci_removal(gpu_id, 2, original.pci()));
        assert!(pool.defer_pci_removal(gpu_id, 1, original.pci()));
        assert!(!pool.retire_removed_pci(gpu_id, |pci| {
            assert_eq!(pci, original.pci());
            false
        }));
        assert!(!pool.uvm_lifetime_retired(lifetime));

        let old_pci = original.pci();
        drop(original);
        let replacement = MockPraminGuard::install();
        assert_eq!(replacement.pci(), old_pci);
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, gpu_id, replacement.pci(), 2), Err(-16));
        assert!(pool.retire_removed_pci(gpu_id, |pci| pci == old_pci));
        assert!(pool.uvm_lifetime_retired(lifetime));
        assert_eq!(crate::rmapi_node::check_runtime_recovery(&mut pool, gpu_id, replacement.pci(), 2), Ok(false));
        assert!(replacement.with(|m| m.tlb_commands.is_empty() && m.bar1_block == 0 && m.bus_flushes == 0));
        let profile = legacy_hal::chip::profile_for_chip(ChipId::Gp100);
        assert_eq!(pool.activate_legacy(gpu_id, replacement.pci(), profile, 0x1000, 0x1_0000_0000, false), Ok(()));
        assert_ne!(pool.uvm_engine(gpu_id).unwrap().0, lifetime);
        pool.clear_and_free();
    }

    #[test]
    fn verified_detach_invalidation_on_another_pdb_retires_only_cleared_ptes() {
        for fail_clear in [false, true] {
            let mock = MockPraminGuard::install();
            let mut engine = LiveEngine::new();
            let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
            engine.active = true;
            engine.gpu_id = 7;
            engine.pci = mock.pci();
            engine.vram_floor = floor;
            engine.vram_cursor = cursor;
            let pdb_a = engine.alloc_vram(0x1000, 0x1000).unwrap();
            let pdb_b = engine.alloc_vram(0x1000, 0x1000).unwrap();
            let va = 0x2000_0000;
            assert_eq!(engine.map_vram_in_pdb(pdb_a, va, 0x40_0000, 0x3000, 0), status::OK);
            assert_eq!(engine.map_vram_in_pdb(pdb_b, va, 0x50_0000, 0x1000, 0), status::OK);
            let (_, pte_a) = engine.walk_v2_pte4k_with_slot_checked(pdb_a, va).unwrap().unwrap();
            let (slot_b, leaf_b) = engine.walk_v2_pte4k_with_slot_checked(pdb_b, va).unwrap().unwrap();
            assert_eq!(engine.pramin_write64_checked(leaf_b, 0), Ok(()));
            for offset in [0, 8] {
                assert!(engine.failed_pte_restores.push(FailedPteRestore {
                    pdb: pdb_a,
                    pde0: 0,
                    va: va + offset / 8 * 0x1000,
                    pte_addr: pte_a + offset,
                    state: PteRecoveryState::MapRollback,
                }).is_some());
            }
            engine.record_unresolved_pt_detach(pdb_b, 0, slot_b, leaf_b, 0x1000, false, true, false);
            engine.pt_quiescence_unconfirmed = true;
            mock.with(|m| {
                m.tlb_commands.clear();
                m.fail_tlb_remaining = 3;
                m.fail_write_phys = fail_clear.then_some(pte_a);
            });
            assert_eq!(engine.deactivate(), !fail_clear);
            assert_eq!(engine.failed_pte_restores.len(), usize::from(fail_clear));
            mock.with(|m| {
                assert_eq!(m.read64(pte_a) != 0, fail_clear);
                assert_eq!(m.read64(pte_a + 8), 0);
                assert_eq!(m.read64(slot_b), 0);
                assert_eq!(m.tlb_commands.len(), 4);
                assert_ne!(m.tlb_commands[2].0, m.tlb_commands[3].0);
                assert_eq!(m.tlb_commands[3].2 & 3, 3);
                m.fail_write_phys = None;
            });

            if fail_clear {
                assert_eq!(engine.failed_pte_restores.as_slice()[0].pte_addr, pte_a);
                engine.active = true;
                engine.pci = mock.pci();
                assert!(engine.deactivate());
                assert_eq!(mock.with(|m| m.read64(pte_a)), 0);
            }
            assert!(engine.failed_pte_restores.is_empty());
        }
    }

    #[test]
    fn uvm_unmap_range_records_all_uncleared_ptes_across_failure_until_cleared() {
        check_quiesced_pte_recovery(true);
    }

    #[test]
    fn first_quiesced_stop_retries_uncleared_ptes_after_mmio_recovers() {
        check_quiesced_pte_recovery(false);
    }

    fn check_quiesced_pte_recovery(fail_first_stop: bool) {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut pool = LiveEnginePool::new();
        let (lt, pde3, pde0, pte_addrs, va_base) = {
            let eng = &mut pool.engines[0];
            eng.active = true;
            eng.gpu_id = 62;
            eng.pci_generation = 1;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;
            let (lt, eng) = pool.uvm_engine(62).unwrap();
            let (pde3, pde0) = eng.uvm_create_vas().unwrap();
            let va_base = 0x1_0000_0000u64;
            // Map 4 pages across 2 PDE0 slots (pages 0..=1 at end of slot 0, pages 2..=3 at start of slot 1)
            // or 4 contiguous pages starting at va_base + 510 * 0x1000.
            let span_va = va_base + 510 * 0x1000;
            assert_eq!(
                eng.uvm_map_pages(pde3, pde0, span_va, &[0x20_0000, 0x21_0000, 0x22_0000, 0x23_0000]),
                Some(Ok(()))
            );
            let pte_addrs: Vec<u64> = (0..4)
                .map(|i| {
                    let va = span_va + i * 0x1000;
                    let slot = (va >> 21) & 0xff;
                    let pde0_slot = pde0 + slot * 16 + 8;
                    let leaf = (mock.with(|m| m.read64(pde0_slot)) >> 8) << 12;
                    leaf + ((va >> 12) & 0x1ff) * 8
                })
                .collect();
            (lt, pde3, pde0, pte_addrs, span_va)
        };

        {
            let eng = &mut pool.engines[0];
            let before = pte_addrs.iter().map(|&pte| mock.with(|m| m.read64(pte))).collect::<Vec<_>>();
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(eng.uvm_unmap_range(pde3, pde0, va_base, 4 * 0x1000, 0), status::NO_MEMORY);
            assert!(eng.failed_pte_restores.is_empty());
            assert_eq!(pte_addrs.iter().map(|&pte| mock.with(|m| m.read64(pte))).collect::<Vec<_>>(), before);
        }

        mock.with(|m| {
            m.fail_write_phys = Some(pte_addrs[1]);
            m.fail_read_phys = Some(pde0 + 16 + 8);
            m.fail_read_remaining = usize::MAX;
        });
        {
            let eng = &mut pool.engines[0];
            assert_eq!(
                eng.uvm_unmap_range(pde3, pde0, va_base, 4 * 0x1000, 0),
                status::INVALID_STATE
            );
            assert_eq!(mock.with(|m| m.read64(pte_addrs[0])), 0);
            assert_ne!(mock.with(|m| m.read64(pte_addrs[1])), 0);
            assert_ne!(mock.with(|m| m.read64(pte_addrs[2])), 0);
            assert_ne!(mock.with(|m| m.read64(pte_addrs[3])), 0);
            assert_eq!(eng.failed_pte_restores.len(), 3);
            assert_eq!(
                eng.failed_pte_restores.as_slice().iter().map(|r| (r.va, r.pte_addr)).collect::<Vec<_>>(),
                [(va_base + 0x1000, pte_addrs[1]), (va_base + 0x2000, 0), (va_base + 0x3000, 0)]
            );

            // A subsequent confirmed full invalidation clears `pending_unmap_invalidation`,
            // yet `failed_pte_restores` keeps all 3 uncleared entries so `pt_clean` stays false
            // and `uvm_lifetime` stays pinned on `deactivate()`.
            assert_eq!(eng.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly), 0);
            assert!(!eng.pending_unmap_invalidation);
            assert_eq!(eng.failed_pte_restores.len(), 3);
            assert!(!eng.pt_quiescence_unconfirmed());
        }
        if fail_first_stop {
            assert!(!pool.deactivate_gpu(62));
            assert!(pool.engines[0].pt_quiescence_unconfirmed());
            assert!(!pool.uvm_lifetime_retired(lt));
        }

        mock.with(|m| {
            m.fail_write_phys = None;
            m.fail_read_phys = None;
        });
        if fail_first_stop {
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(&mut pool, 62, mock.pci(), 1),
                Ok(true)
            );
        } else {
            assert!(pool.deactivate_gpu(62));
        }
        assert!(pool.uvm_lifetime_retired(lt));
        for &pte in &pte_addrs {
            assert_eq!(mock.with(|m| m.read64(pte)), 0);
        }
        assert!(pool.engines[0].failed_pte_restores.is_empty());
        pool.clear_and_free();
    }

    #[test]
    fn deactivate_with_undrainable_quarantine_latches_quiescence_and_blocks_window_reuse() {
        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _rl: u32) -> NvStatus {
                status::OK
            }
        }

        let mock = MockPraminGuard::install();
        let gp100 = legacy_hal::chip::profile_for_chip(ChipId::Gp100);
        let golden = nv_rs_core::gpu::gr_golden::GoldenRegions::default();
        let runlists = DummyRunlists;

        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 7;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng.prepare_space_map(7, pde3, 0x2000_0000, 0x20_0000),
            status::OK
        );
        // Fail TLB invalidation during abort and keep it failing across `deactivate()` so
        // quarantine cannot drain at shutdown.
        mock.with(|m| m.fail_tlb_flush = true);
        eng.finish_space_map(7, pde3, false);
        assert!(!eng.unresolved_pt_detaches.is_empty());

        let clean = eng.deactivate();
        assert!(!clean);
        assert!(eng.pt_quiescence_unconfirmed());
        assert!(!eng.active);
        assert!(eng.pci.is_null());
        assert_eq!(eng.gpu_id, 7);
        assert!(!eng.unresolved_pt_detaches.is_empty());
        let cursor_at_deactivate = eng.vram_cursor;
        let floor_at_deactivate = eng.vram_floor;

        let bar2_plan = test_gv100_bar2_plan();
        // Even after I/O recovers, `activate()` and `activate_legacy()` must NOT silently reset
        // the VRAM allocation window or discard quarantine until quiescence is confirmed.
        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(
            eng.activate(
                7,
                mock.pci(),
                0x1000,
                0,
                0,
                false,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Err(-16)
        );
        assert!(!eng.active);
        assert!(eng.pci.is_null());
        assert!(eng.pt_quiescence_unconfirmed());
        assert_eq!(eng.vram_cursor, cursor_at_deactivate);
        assert_eq!(eng.vram_floor, floor_at_deactivate);
        assert!(!eng.unresolved_pt_detaches.is_empty());
        assert_eq!(
            eng.activate_legacy(7, mock.pci(), gp100, 0x1000, 0x1000_0000, false),
            Err(-16)
        );
        assert!(!eng.active);
        assert_eq!(eng.vram_cursor, cursor_at_deactivate);
        assert_eq!(eng.vram_floor, floor_at_deactivate);
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x2000_0000, 0x80_0000, 0x1000, 0, false, false, false),
            status::INVALID_STATE
        );

        eng.clear_and_free();

        let mut pool = LiveEnginePool::new();
        assert_eq!(
            pool.activate_legacy(7, mock.pci(), gp100, 0x1000, 0x1_0000_0000, false),
            Ok(())
        );
        let pool_eng = pool.by_gpu_mut(7).unwrap();
        let pool_pde3 = pool_eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            pool_eng.map_vram_in_pdb_full(pool_pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            pool_eng.prepare_space_map(7, pool_pde3, 0x2000_0000, 0x20_0000),
            status::OK
        );
        mock.with(|m| m.fail_tlb_flush = true);
        pool_eng.finish_space_map(7, pool_pde3, false);
        assert!(!pool.deactivate_gpu(7));
        assert!(pool.pt_quiescence_unconfirmed(7));
        assert!(pool.by_gpu(7).is_none());

        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(
            pool.activate_legacy(7, mock.pci(), gp100, 0x1000, 0x1_0000_0000, false),
            Err(-16)
        );
        // A different GPU still activates in another pool slot.
        assert_eq!(
            pool.activate_legacy(8, mock.pci(), gp100, 0x1000, 0x1_0000_0000, false),
            Ok(())
        );
        assert!(pool.deactivate_gpu(8));
        pool.clear_and_free();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn legacy_runtime_open_proceeds_after_teardown_invalidation() {
        let mock = MockPraminGuard::install();
        let gp100 = legacy_hal::chip::profile_for_chip(ChipId::Gp100);
        let mut pool = LiveEnginePool::new();
        let gpu = 7;
        let generation = 1;
        let activate = |pool: &mut LiveEnginePool| {
            pool.activate_legacy(gpu, mock.pci(), gp100, 0x1000, 0x1_0000_0000, false)
        };

        assert_eq!(activate(&mut pool), Ok(()));
        let engine = pool.by_gpu_mut(gpu).unwrap();
        engine.pci_generation = generation;
        engine.record_pending_unmap_invalidation(0x1000);
        mock.with(|m| m.fail_tlb_flush = true);
        assert!(!pool.deactivate_gpu(gpu));

        let open = |pool: &mut LiveEnginePool| {
            crate::rmapi_node::check_runtime_recovery(pool, gpu, mock.pci(), generation)?;
            activate(pool)
        };
        assert_eq!(open(&mut pool), Err(-16));
        assert!(pool.pt_quiescence_unconfirmed(gpu));
        assert!(pool.by_gpu(gpu).is_none());

        let flushes = mock.with(|m| {
            m.fail_tlb_flush = false;
            m.tlb_flushes
        });
        assert_eq!(open(&mut pool), Ok(()));
        assert!(mock.with(|m| m.tlb_flushes) > flushes);
        assert!(!pool.pt_quiescence_unconfirmed(gpu));
        assert!(pool.by_gpu(gpu).is_some());
        assert!(pool.deactivate_gpu(gpu));
    }

    #[test]
    fn deactivate_quarantines_unconfirmed_sparse_restore_and_reclaims_empty_tables() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 11;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // Direct explicit-PDB map across a 2 MiB boundary (`0x201f_f000..0x2020_1000`) creates
        // `[pde0_1, pte4k_a, pte4k_b]`, writes page 0 into `pte4k_a`, fails reading `pte4k_b`
        // (leaving `pte4k_b` empty), and fails rolling back `pte_a_addr` (leaving `pte4k_a`
        // populated with a live nonzero PTE).
        let predicted_pde0_1 = eng.vram_cursor - 0x2000;
        let predicted_pte4k_a = predicted_pde0_1 - 0x1000;
        let predicted_pte4k_b = predicted_pte4k_a - 0x1000;
        let pte_a_addr = predicted_pte4k_a + 511 * 8;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_b);
            m.fail_read_remaining = 1;
            m.fail_write_phys = Some(pte_a_addr);
            m.skip_fail_write_hits = 4;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x201f_f000, 0x90_0000, 0x2000, 0, false, false, true),
            status::INVALID_STATE
        );
        assert_eq!(eng.unresolved_pt_detaches.len(), 3);
        let live_pte_a = mock.with(|m| m.read64(pte_a_addr));
        assert_ne!(live_pte_a, 0);

        // Clear all fault injection before teardown so PRAMIN reads and TLB flushes succeed.
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_write_phys = None;
            m.skip_fail_write_hits = 0;
            m.fail_tlb_flush = false;
        });
        let (slot_a, _) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x201f_f000)
            .unwrap()
            .unwrap();
        let (slot_b, _) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2020_0000)
            .unwrap()
            .unwrap();
        let expected_slot_a = ((predicted_pte4k_a >> 12) << 8) | 2;
        let flushes_before = mock.with(|m| m.tlb_flushes);

        // Teardown MUST detach and reclaim the empty leaf (`pte4k_b`), but MUST retain the
        // populated failed-rollback leaf (`pte4k_a`) and its ancestor (`pde0_1`), return `false`,
        // and keep `pt_quiescence_unconfirmed == true`.
        let clean = eng.deactivate();
        assert!(!clean);
        assert!(eng.pt_quiescence_unconfirmed());
        assert_eq!(eng.gpu_id, 11);
        assert!(mock.with(|m| m.tlb_flushes) > flushes_before);
        assert_eq!(mock.with(|m| m.read64(slot_b)), 0);
        assert_eq!(mock.with(|m| m.read64(slot_a)), expected_slot_a);
        assert_eq!(mock.with(|m| m.read64(pte_a_addr)), live_pte_a);
        assert_eq!(eng.unresolved_pt_detaches.len(), 2);
        assert!(
            eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.child_phys == predicted_pte4k_a)
        );
        assert!(
            eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.child_phys == predicted_pde0_1)
        );
        assert!(
            !eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.child_phys == predicted_pte4k_b)
        );
        eng.clear_and_free();
    }

    #[test]
    fn unquiesced_teardown_keeps_sparse_tables_linked_and_detaches_empty_tables() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let parent = eng.alloc_vram_pt(0x1000).unwrap();
        let sparse = eng.alloc_vram_pt(0x1000).unwrap();
        let empty = eng.alloc_vram_pt(0x1000).unwrap();
        let sparse_pde = ((sparse >> 12) << 8) | 2;
        eng.pramin_write64(parent, sparse_pde);
        eng.pramin_write64(parent + 8, ((empty >> 12) << 8) | 2);
        eng.pramin_write64(sparse, nv_rs_core::mmu::bar2_setup::SPARSE_PTE);
        assert!(eng.unresolved_pt_detaches.reserve_total(2));
        eng.record_unresolved_pt_detach_with_sparse(
            pdb, 0, parent, sparse, 0x1000, false, false, true, true, false,
        );
        eng.record_unresolved_pt_detach(pdb, 0, parent + 8, empty, 0x1000, false, false, true);
        mock.with(|m| m.gr_busy_forever = true);

        assert!(!eng.deactivate());

        assert_eq!(mock.with(|m| m.read64(parent)), sparse_pde);
        assert_eq!(mock.with(|m| m.read64(parent + 8)), 0);
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        eng.clear_and_free();
    }

    #[test]
    fn pool_gv100_activate_refuses_quarantined_gpu() {
        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _rl: u32) -> NvStatus {
                status::OK
            }
        }

        let mock = MockPraminGuard::install();
        mock.with(|m| m.fecs_golden_ok = true);
        let golden = nv_rs_core::gpu::gr_golden::GoldenRegions::default();
        let bar2_plan = test_gv100_bar2_plan();
        let runlists = DummyRunlists;

        let mut pool = LiveEnginePool::new();
        assert_eq!(
            pool.activate(
                7,
                mock.pci(),
                0x1000,
                0,
                0,
                false,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        let eng = pool.by_gpu_mut(7).unwrap();
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng.prepare_space_map(7, pde3, 0x2000_0000, 0x20_0000),
            status::OK
        );
        mock.with(|m| m.fail_tlb_flush = true);
        eng.finish_space_map(7, pde3, false);
        assert!(!pool.deactivate_gpu(7));
        assert!(pool.pt_quiescence_unconfirmed(7));
        assert!(pool.by_gpu(7).is_none());

        // Even after TLB flush recovers, GV100 `LiveEnginePool::activate` must return `Err(-16)`
        // rather than silently succeeding while quarantine is latched.
        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(
            pool.activate(
                7,
                mock.pci(),
                0x1000,
                0,
                0,
                false,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Err(-16)
        );
        assert!(pool.by_gpu(7).is_none());
        assert!(pool.pt_quiescence_unconfirmed(7));

        pool.clear_and_free();
    }

    #[test]
    fn sparse_unmap_adopted_leaf_reclaims_on_deactivate_and_allows_reactivation() {
        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _rl: u32) -> NvStatus {
                status::OK
            }
        }

        let mock = MockPraminGuard::install();
        mock.with(|m| m.fecs_golden_ok = true);
        let golden = nv_rs_core::gpu::gr_golden::GoldenRegions::default();
        let runlists = DummyRunlists;

        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 12;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = 0x1000_0000;
        eng.vram_cursor = 0x1200_0000;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        let predicted_pde0_1 = eng.vram_cursor - 0x2000;
        let predicted_pte4k_1 = predicted_pde0_1 - 0x1000;
        let predicted_pte4k_2 = predicted_pte4k_1 - 0x1000;
        mock.with(|m| {
            m.fail_read_phys = Some(predicted_pte4k_2);
            m.fail_read_remaining = 1;
            m.fail_tlb_flush = true;
        });
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, 0x201f_f000, 0x90_0000, 0x2000, 0, false, false, true),
            status::INVALID_STATE
        );
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert!(!eng.unresolved_pt_detaches.as_slice()[0].sparse_adopted);

        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_tlb_flush = false;
        });
        let (slot_2, _) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, 0x2020_0000)
            .unwrap()
            .unwrap();
        // Confirmed sparse unmap marks `pte4k_2` as `sparse_adopted` while keeping it linked
        // during active runtime so `SPARSE_PTE` remains active.
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, 0x201f_f000, 0x2000, true),
            status::OK
        );
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert!(eng.unresolved_pt_detaches.as_slice()[0].sparse_adopted);
        assert_eq!(
            eng.walk_v2_pte4k_checked(pde3, 0x2020_0000).unwrap(),
            Some(predicted_pte4k_2)
        );
        assert_eq!(
            mock.with(|m| m.read64(predicted_pte4k_2)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );

        // Teardown verifies every entry in `pte4k_2` is `0` or `SPARSE_PTE`, detaches `slot_2`,
        // confirms flush + TLB invalidation, and returns `true` so reactivation succeeds.
        let flushes_before = mock.with(|m| m.tlb_flushes);
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(eng.gpu_id, 0);
        assert!(mock.with(|m| m.tlb_flushes) > flushes_before);
        assert_eq!(mock.with(|m| m.read64(slot_2)), 0);

        let bar2_plan = test_gv100_bar2_plan();
        assert_eq!(
            eng.activate(
                12,
                mock.pci(),
                0x1000,
                0,
                0,
                false,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        assert!(eng.active);
        assert!(eng.deactivate());

        // Safety check: if a `sparse_adopted` leaf ALSO retains a live non-sparse PTE,
        // `deactivate()` MUST NOT detach it and must still latch `pt_quiescence_unconfirmed`.
        mock.with(|m| m.vram.clear());
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 13;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = 0x1000_0000;
        eng2.vram_cursor = 0x1200_0000;
        let pde3_2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng2.map_vram_in_pdb_full(pde3_2, 0x0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let pde0_b = eng2.vram_cursor - 0x2000;
        let pte4k_b1 = pde0_b - 0x1000;
        let pte4k_b2 = pte4k_b1 - 0x1000;
        mock.with(|m| {
            m.fail_read_phys = Some(pte4k_b2);
            m.fail_read_remaining = 1;
            m.fail_tlb_flush = true;
        });
        assert_eq!(
            eng2.map_vram_in_pdb_full(pde3_2, 0x201f_f000, 0x90_0000, 0x2000, 0, false, false, true),
            status::INVALID_STATE
        );
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_tlb_flush = false;
        });
        assert_eq!(
            eng2.unmap_in_pdb_checked(pde3_2, 0x2020_0000, 0x1000, true),
            status::OK
        );
        assert!(eng2.unresolved_pt_detaches.as_slice()[0].sparse_adopted);
        // Map a live non-sparse PTE into slot 1 of the same `sparse_adopted` leaf.
        assert_eq!(
            eng2.map_vram_in_pdb_full(pde3_2, 0x2020_1000, 0xa0_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert!(!eng2.deactivate());
        assert!(eng2.pt_quiescence_unconfirmed());
        assert_eq!(eng2.unresolved_pt_detaches.len(), 1);
        eng2.clear_and_free();
    }

    #[test]
    fn sparse_unmap_resolves_restored_parent_link_after_failed_reclaim() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 1;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000u64;

        // Map one 4 KiB page so an engine-owned 4 KiB leaf is created and linked.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va)
            .unwrap()
            .expect("leaf present");

        // Trigger a non-sparse unmap whose PTE flush succeeds (1 bus flush + 2 TLB-end bus flushes
        // = 3 bus flushes), then the reclaim detach bus flush fails, the parent PDE is restored,
        // and the restore bus flush ALSO fails -> quarantined with `detach_started = true`,
        // `parent_cleared = false`, parent slot still pointing to `pte4k`.
        let flushes_before = mock.with(|m| m.bus_flushes);
        mock.with(|m| m.fail_bus_flush_after = Some(flushes_before + 3));
        assert_eq!(eng.unmap_in_pdb_checked(pde3, va, 0x1000, false), status::OK);
        mock.with(|m| m.fail_bus_flush_after = None);

        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        let rec = eng.unresolved_pt_detaches.as_slice()[0];
        assert_eq!(rec.parent_entry_phys, pde0_slot);
        assert_eq!(rec.child_phys, pte4k);
        assert!(!rec.parent_cleared);
        assert!(rec.detach_started);
        assert!(!rec.sparse_adopted);
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), ((pte4k >> 12) << 8) | 2);

        // I/O recovers; a confirmed sparse unmap writes SPARSE_PTE into the restored leaf and
        // adopts the quarantine record despite `detach_started == true`.
        assert_eq!(eng.unmap_in_pdb_checked(pde3, va, 0x1000, true), status::OK);
        assert_eq!(
            mock.with(|m| m.read64(pte4k)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert!(eng.unresolved_pt_detaches.as_slice()[0].sparse_adopted);
        assert!(!eng.unresolved_pt_detaches.as_slice()[0].sparse_adopt_pending);

        // A live PTE in the same leaf must STILL block reclamation during `deactivate()`.
        assert_eq!(
            eng.map_vram_in_pdb_full(
                pde3,
                va + 0x1000,
                0x50_0000,
                0x1000,
                0,
                false,
                false,
                false
            ),
            status::OK
        );
        eng.retry_unresolved_pt_detaches_for_pdb_impl(pde3, true, PdRetirement::AbandonedOnly);
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), ((pte4k >> 12) << 8) | 2);

        // Once the live PTE is converted to SPARSE_PTE, `deactivate()` reclaims the leaf cleanly.
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, va + 0x1000, 0x1000, true),
            status::OK
        );
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), 0);
        eng.clear_and_free();
    }

    #[test]
    fn sparse_adoption_tracks_index_64_plus_in_place_without_allocation() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 1;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000u64;

        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va)
            .unwrap()
            .expect("leaf present");

        // Pre-populate 65 unrelated dummy quarantine records so our real leaf lands at index 65
        // (beyond the old 64-bit inline bitmask).
        for i in 0..65u64 {
            eng.record_unresolved_pt_detach(
                pde3 + 0x10_0000 + i * 0x1000,
                0,
                0x1000 + i * 8,
                0x20_0000 + i * 0x1000,
                0x1000,
                false,
                false,
                false,
            );
        }
        eng.record_unresolved_pt_detach(pde3, 0, pde0_slot, pte4k, 0x1000, false, true, false);
        assert_eq!(eng.unresolved_pt_detaches.len(), 66);

        // Failed TLB flush must NOT certify adoption yet, but preserves `sparse_adopt_pending`
        // so a later confirmed full bus flush + TLB invalidation can promote it.
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(eng.unmap_in_pdb_checked(pde3, va, 0x1000, true), status::OK);
        assert!(!eng.unresolved_pt_detaches.as_slice()[65].sparse_adopted);
        assert!(eng.unresolved_pt_detaches.as_slice()[65].sparse_adopt_pending);
        assert!(eng.pending_unmap_invalidation);

        // Confirmed sparse unmap certifies entry at index 65 in-place without heap allocation.
        mock.with(|m| m.fail_tlb_flush = false);
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(eng.unmap_in_pdb_checked(pde3, va, 0x1000, true), status::OK);
        }
        assert!(eng.unresolved_pt_detaches.as_slice()[65].sparse_adopted);
        assert!(!eng.unresolved_pt_detaches.as_slice()[65].sparse_adopt_pending);

        // Teardown retry for `pde3` reclaims the adopted leaf at index 65 cleanly.
        eng.retry_unresolved_pt_detaches_for_pdb_impl(pde3, true, PdRetirement::AbandonedOnly);
        assert_eq!(eng.unresolved_pt_detaches.len(), 65);
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), 0);
        eng.clear_and_free();
    }

    #[test]
    fn pending_unmap_invalidation_enforced_during_deactivate() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);

        // (a) `unmap_in_pdb_checked` mutates PTEs and fails TLB invalidation with no quarantine
        // records; if `deactivate()` also cannot confirm bus flush + TLB invalidation, teardown
        // fails and latches `pt_quiescence_unconfirmed` across teardown.
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 11;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000u64;
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(eng.unmap_in_pdb_checked(pde3, va, 0x1000, false), status::OK);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.pending_unmap_invalidation);
        assert_eq!(eng.pending_unmap_invalidation_pdb, pde3);

        assert!(!eng.deactivate());
        assert!(eng.pt_quiescence_unconfirmed());
        assert!(eng.pending_unmap_invalidation);
        assert_eq!(eng.gpu_id, 11);

        eng.clear_and_free();

        // (b) If bus flush + TLB invalidation recovers before `deactivate()`, `deactivate()`
        // executes the checked invalidation and reports clean teardown.
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 12;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pde3_2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(
            eng2.map_vram_in_pdb_full(pde3_2, va, 0x50_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng2.unmap_in_pdb_checked(pde3_2, va, 0x1000, false),
            status::OK
        );
        assert!(eng2.pending_unmap_invalidation);
        let flushes_before = mock.with(|m| {
            m.fail_tlb_flush = false;
            m.tlb_flushes
        });
        assert!(eng2.deactivate());
        assert!(!eng2.pt_quiescence_unconfirmed());
        assert!(!eng2.pending_unmap_invalidation);
        assert!(mock.with(|m| m.tlb_flushes) > flushes_before);
        eng2.clear_and_free();
    }

    #[test]
    fn checked_unmap_keeps_uncleared_ptes_after_confirmed_invalidations() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x20_0000 - 3 * 0x1000;
        let other_va = 0x40_0000;
        assert_eq!(eng.map_vram_in_pdb(pdb, va, 0x40_0000, 5 * 0x1000, 0), status::OK);
        assert_eq!(eng.map_vram_in_pdb(pdb, other_va, 0x60_0000, 0x1000, 0), status::OK);
        let first_pte = eng.walk_v2_pte4k_checked(pdb, va).unwrap().unwrap() + 509 * 8;
        let next_leaf = eng.walk_v2_pte4k_checked(pdb, 0x20_0000).unwrap().unwrap();
        let flushes = mock.with(|m| m.tlb_flushes);
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(eng.unmap_in_pdb_checked(pdb, va, 5 * 0x1000, false), status::NO_MEMORY);
            assert_eq!(mock.with(|m| m.tlb_flushes), flushes);
            assert_ne!(mock.with(|m| m.read64(first_pte)), 0);
        }
        mock.with(|m| m.fail_write_phys = Some(first_pte + 8));
        assert_eq!(eng.unmap_in_pdb_checked(pdb, va, 5 * 0x1000, false), status::INVALID_STATE);
        assert_eq!(mock.with(|m| m.tlb_flushes), flushes + 1);
        assert!(!eng.pending_unmap_invalidation);
        assert_eq!(mock.with(|m| m.read64(first_pte)), 0);
        assert_ne!(mock.with(|m| m.read64(first_pte + 8)), 0);
        let restores = eng.failed_pte_restores.as_slice().to_vec();
        assert_eq!(
            restores.iter().map(|r| (r.pdb, r.va, r.state)).collect::<Vec<_>>(),
            core::array::from_fn::<_, 4, _>(|i| (pdb, va + (i as u64 + 1) * 0x1000, PteRecoveryState::UnmapClear))
        );
        assert_eq!(eng.unmap_in_pdb_checked(pdb, other_va, 0x1000, false), status::OK);
        assert_eq!(eng.failed_pte_restores.as_slice(), restores);

        mock.with(|m| m.fail_write_phys = None);
        assert!(eng.deactivate());
        assert!(eng.failed_pte_restores.is_empty());
        for pte in [first_pte + 8, first_pte + 16, next_leaf, next_leaf + 8] {
            assert_eq!(mock.with(|m| m.read64(pte)), 0);
        }
        eng.clear_and_free();
    }

    #[test]
    fn failing_walk_unmap_recovery_flush_clears_earlier_invalidation_debt() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 21;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va1 = 0x2000_0000u64;
        let va2 = 0x2020_0000u64;

        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va1, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va2, 0x50_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // First unmap mutates PTEs and fails TLB invalidation -> records debt.
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(eng.unmap_in_pdb_checked(pde3, va1, 0x1000, false), status::OK);
        assert!(eng.pending_unmap_invalidation);
        assert_eq!(eng.pending_unmap_invalidation_pdb, pde3);

        // Second unmap fails its page-table walk (`pde3` read error) AFTER TLB invalidation
        // recovers; its recovery bus flush + ALL_VA|ALL_PDB TLB invalidation both succeed, so
        // earlier invalidation debt must be cleared while still returning the walk error.
        mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_read_phys = Some(pde3);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, va2, 0x1000, false),
            status::INVALID_STATE
        );
        assert!(!eng.pending_unmap_invalidation);
        assert_eq!(eng.pending_unmap_invalidation_pdb, 0);

        // Even if TLB flush later fails at teardown, no spurious debt remains to block `deactivate`.
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
            m.fail_tlb_flush = true;
        });
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        eng.clear_and_free();
    }

    #[test]
    fn failed_sparse_unmap_flush_reclaims_at_deactivate_unless_live_pte_remains() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);

        // (a) Sparse unmap writes `SPARSE_PTE` into a quarantined 4 KiB leaf, then TLB
        // invalidation fails. Once MMIO recovers, `deactivate()` runs the pending invalidation
        // FIRST, promotes `sparse_adopt_pending` -> `sparse_adopted`, verifies every entry is
        // zero or `SPARSE_PTE`, and reclaims the leaf cleanly (`pt_clean == true`).
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 22;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000u64;

        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va)
            .unwrap()
            .expect("leaf present");
        eng.record_unresolved_pt_detach(pde3, 0, pde0_slot, pte4k, 0x1000, false, true, false);

        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(eng.unmap_in_pdb_checked(pde3, va, 0x1000, true), status::OK);
        assert_eq!(
            mock.with(|m| m.read64(pte4k)),
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        );
        assert!(eng.pending_unmap_invalidation);
        assert!(!eng.unresolved_pt_detaches.as_slice()[0].sparse_adopted);
        assert!(eng.unresolved_pt_detaches.as_slice()[0].sparse_adopt_pending);

        mock.with(|m| m.fail_tlb_flush = false);
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        assert!(!eng.pending_unmap_invalidation);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(mock.with(|m| m.read64(pde0_slot)), 0);
        assert_eq!(eng.gpu_id, 0);
        eng.clear_and_free();

        // (b) Same failed sparse-unmap flush, except a live PTE remains in slot 1 of the same
        // leaf: `deactivate()` MUST still block reclamation and latch `pt_quiescence_unconfirmed`.
        mock.with(|m| m.vram.clear());
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 23;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pde3_2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng2.map_vram_in_pdb_full(pde3_2, va, 0x40_0000, 0x2000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot2, pte4k2) = eng2
            .walk_v2_pte4k_with_slot_checked(pde3_2, va)
            .unwrap()
            .expect("leaf present");
        eng2.record_unresolved_pt_detach(pde3_2, 0, pde0_slot2, pte4k2, 0x1000, false, true, false);

        // Sparse-unmap only page 0 (leaving page 1 live), with TLB flush failing.
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng2.unmap_in_pdb_checked(pde3_2, va, 0x1000, true),
            status::OK
        );
        assert!(eng2.unresolved_pt_detaches.as_slice()[0].sparse_adopt_pending);

        // Even after MMIO recovers and `deactivate()` flushes the TLB, slot 1 is still a live
        // PTE, so the leaf MUST NOT be detached or reclaimed.
        mock.with(|m| m.fail_tlb_flush = false);
        assert!(!eng2.deactivate());
        assert!(eng2.pt_quiescence_unconfirmed());
        assert_eq!(eng2.unresolved_pt_detaches.len(), 1);
        assert_eq!(
            mock.with(|m| m.read64(pde0_slot2)),
            ((pte4k2 >> 12) << 8) | 2
        );
        eng2.clear_and_free();
    }

    #[test]
    fn bus_flush_rejects_pri_errors() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.pci = mock.pci();
        for word in [0xbadf_0000, u32::MAX] {
            mock.with(|m| m.bus_flush_readback = word);
            assert_eq!(eng.flush_bus_checked(), Err(status::INVALID_STATE));
        }
        mock.with(|m| m.bus_flush_readback = 0);
        assert_eq!(eng.flush_bus_checked(), Ok(()));
    }

    #[test]
    fn pascal_legacy_ack_only_applies_to_diagnostic_flush() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::Pascal(ChipId::Gp100);
        let pdb = 0x1000;

        mock.with(|m| {
            m.pascal_tlb_ack = 0;
            m.mmu_ctrl_val = 0x0001_0000;
        });
        eng.flush_tlb_diagnostic(pdb);
        assert_eq!(mock.with(|m| (m.tlb_flushes, m.bus_flushes)), (1, 1));

        assert!(!eng.flush_tlb(pdb));
        assert_eq!(mock.with(|m| (m.tlb_flushes, m.bus_flushes)), (2, 1));

        mock.with(|m| m.mmu_ctrl_val = 0x0001_8000);
        assert_eq!(eng.flush_tlb_checked(pdb), Ok(()));
        assert_eq!(mock.with(|m| (m.tlb_flushes, m.bus_flushes)), (3, 2));
    }

    #[test]
    fn pascal_flush_tlb_checked_requires_mmu_ctrl_bit15_set() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = nv_rs_core::mmu::vram::legacy_vram_window(0x1_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 24;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::Pascal(ChipId::Gp100);
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000u64;

        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // Error-class PRI read (`0xbad` in bits 31:20) must be rejected before issuing a trigger,
        // even though bits 23:16 are non-zero.
        let flushes_before_bad = mock.with(|m| {
            m.mmu_ctrl_val = 0xbadf_1000;
            m.tlb_flushes
        });
        assert_eq!(eng.flush_tlb_checked(pde3), Err(status::INVALID_STATE));
        assert_eq!(mock.with(|m| m.tlb_flushes), flushes_before_bad);

        // Bit 15 set with FIFO-space bits 23:16 clear (`0x0000_8000`) must time out in the
        // pre-trigger poll without submitting an invalidate trigger.
        let flushes_before_no_space = mock.with(|m| {
            m.mmu_ctrl_val = 0x0000_8000;
            m.tlb_flushes
        });
        assert_eq!(eng.flush_tlb_checked(pde3), Err(status::TIMEOUT));
        assert_eq!(mock.with(|m| m.tlb_flushes), flushes_before_no_space);

        // Bit 15 == 0 (`PRI_FIFO_EMPTY_FALSE`, space available in bits 23:16) means invalidate is
        // still queued -> `flush_tlb_checked` must time out and keep `pending_unmap_invalidation`.
        mock.with(|m| m.mmu_ctrl_val = 0x0001_0000);
        assert_eq!(eng.flush_tlb_checked(pde3), Err(status::TIMEOUT));
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, va, 0x1000, false),
            status::TIMEOUT
        );
        assert!(eng.pending_unmap_invalidation);
        assert_eq!(eng.pending_unmap_invalidation_pdb, pde3);

        // Teardown while bit 15 stays 0 must fail closed and retain `pending_unmap_invalidation`.
        assert!(!eng.deactivate());
        assert!(eng.pt_quiescence_unconfirmed());
        assert!(eng.pending_unmap_invalidation);
        eng.clear_and_free();

        // The pre-trigger FIFO-space sample and the post-trigger empty sample are independent.
        mock.with(|m| {
            m.vram.clear();
            m.mmu_ctrl_val = 0x0001_8000;
        });
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 25;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::Pascal(ChipId::Gp100);
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pde3_2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng2.map_vram_in_pdb_full(pde3_2, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        mock.with(|m| m.mmu_ctrl_val = 0x0001_0000);
        assert_eq!(
            eng2.unmap_in_pdb_checked(pde3_2, va, 0x1000, false),
            status::TIMEOUT
        );
        assert!(eng2.pending_unmap_invalidation);

        mock.with(|m| m.mmu_ctrl_post_trigger_val = Some(0x0000_8000));
        assert_eq!(eng2.flush_tlb_checked(pde3_2), Ok(()));
        mock.with(|m| {
            m.mmu_ctrl_val = 0x0001_0000;
            m.mmu_ctrl_post_trigger_val = Some(0x0000_8000);
        });
        assert_eq!(eng2.unmap_in_pdb_checked(pde3_2, va, 0x1000, false), status::OK);
        assert!(!eng2.pending_unmap_invalidation);
        assert!(eng2.deactivate());
        assert!(!eng2.pt_quiescence_unconfirmed());
        assert!(!eng2.pending_unmap_invalidation);
        eng2.clear_and_free();
    }

    #[test]
    fn detach_retry_invalidate_clears_teardown_debt_and_reclaims_promoted_sparse_leaf() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let va_empty = 0x2000_0000u64;
        let va_sparse = 0x2020_0000u64;

        // (a) Initial teardown pending invalidation fails, then MMIO recovers during detach retry:
        // reclaiming the empty leaf confirms a full bus+TLB invalidate, which clears
        // `pending_unmap_invalidation` AND promotes a second `sparse_adopt_pending` leaf so it is
        // freshly scanned, detached, invalidated, and reclaimed cleanly (`pt_clean == true`).
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 26;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va_empty, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va_sparse, 0x50_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (slot_empty, pte_empty) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va_empty)
            .unwrap()
            .expect("empty leaf present");
        let (slot_sparse, pte_sparse) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va_sparse)
            .unwrap()
            .expect("sparse leaf present");
        eng.record_unresolved_pt_detach(pde3, 0, slot_empty, pte_empty, 0x1000, false, true, false);
        eng.record_unresolved_pt_detach(
            pde3,
            0,
            slot_sparse,
            pte_sparse,
            0x1000,
            false,
            true,
            false,
        );

        // Clear leaf 1 to zero and write SPARSE_PTE into leaf 2 while TLB invalidation fails.
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng.unmap_in_pdb_checked(pde3, va_empty, 0x1000, false),
            status::OK
        );
        assert_ne!(
            eng.unmap_in_pdb_checked(pde3, va_sparse, 0x1000, true),
            status::OK
        );
        assert!(eng.pending_unmap_invalidation);
        assert!(eng.unresolved_pt_detaches.as_slice()[1].sparse_adopt_pending);
        assert!(!eng.unresolved_pt_detaches.as_slice()[1].sparse_adopted);

        // Fail ONLY the initial pending invalidation in `deactivate()`, then let detach retries
        // succeed so leaf 1's detach invalidation clears debt and promotes leaf 2.
        let (attempts_before, flushes_before) = mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 3;
            (m.tlb_commands.len(), m.tlb_flushes)
        });
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        assert!(!eng.pending_unmap_invalidation);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(mock.with(|m| m.read64(slot_empty)), 0);
        assert_eq!(mock.with(|m| m.read64(slot_sparse)), 0);
        assert_eq!(mock.with(|m| m.tlb_commands.len()), attempts_before + 5);
        assert_eq!(mock.with(|m| m.tlb_flushes), flushes_before + 2);
        eng.clear_and_free();

        // (b) Same recovery path, except the `sparse_adopt_pending` leaf still holds a live PTE
        // in slot 1: debt clears and the empty leaf reclaims, while the live PTE still blocks
        // reclamation of the promoted sparse leaf.
        mock.with(|m| {
            m.vram.clear();
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 0;
        });
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 27;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pde3_2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng2.map_vram_in_pdb_full(pde3_2, va_empty, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng2.map_vram_in_pdb_full(
                pde3_2, va_sparse, 0x50_0000, 0x2000, 0, false, false, false
            ),
            status::OK
        );
        let (slot_empty2, pte_empty2) = eng2
            .walk_v2_pte4k_with_slot_checked(pde3_2, va_empty)
            .unwrap()
            .expect("empty leaf present");
        let (slot_sparse2, pte_sparse2) = eng2
            .walk_v2_pte4k_with_slot_checked(pde3_2, va_sparse)
            .unwrap()
            .expect("sparse leaf present");
        eng2.record_unresolved_pt_detach(
            pde3_2,
            0,
            slot_empty2,
            pte_empty2,
            0x1000,
            false,
            true,
            false,
        );
        eng2.record_unresolved_pt_detach(
            pde3_2,
            0,
            slot_sparse2,
            pte_sparse2,
            0x1000,
            false,
            true,
            false,
        );

        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng2.unmap_in_pdb_checked(pde3_2, va_empty, 0x1000, false),
            status::OK
        );
        assert_ne!(
            eng2.unmap_in_pdb_checked(pde3_2, va_sparse, 0x1000, true),
            status::OK
        );
        mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 3;
        });
        assert!(!eng2.deactivate());
        assert!(eng2.pt_quiescence_unconfirmed());
        assert!(!eng2.pending_unmap_invalidation);
        assert_eq!(mock.with(|m| m.read64(slot_empty2)), 0);
        assert_eq!(eng2.unresolved_pt_detaches.len(), 1);
        assert!(eng2.unresolved_pt_detaches.as_slice()[0].sparse_adopted);
        assert_eq!(
            mock.with(|m| m.read64(slot_sparse2)),
            ((pte_sparse2 >> 12) << 8) | 2
        );
        eng2.clear_and_free();

        // (c) Cross-PDB ordering: `pdb_sparse` appears BEFORE `pdb_empty` in `unresolved_pt_detaches`.
        // After the initial teardown invalidate fails, `pdb_empty`'s detach retry confirms a full
        // invalidate and promotes `pdb_sparse`'s leaf; `deactivate()`'s follow-up pass reclaims it.
        mock.with(|m| {
            m.vram.clear();
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 0;
        });
        let mut eng3 = LiveEngine::new();
        eng3.active = true;
        eng3.gpu_id = 28;
        eng3.pci = mock.pci();
        eng3.arch_mode = EngineArchMode::VoltaGv100;
        eng3.vram_floor = floor;
        eng3.vram_cursor = cursor;
        let pdb_sparse = eng3.alloc_vram(0x1000, 0x1000).unwrap();
        let pdb_empty = eng3.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng3.map_vram_in_pdb_full(
                pdb_sparse, va_sparse, 0x50_0000, 0x1000, 0, false, false, false
            ),
            status::OK
        );
        assert_eq!(
            eng3.map_vram_in_pdb_full(
                pdb_empty, va_empty, 0x40_0000, 0x1000, 0, false, false, false
            ),
            status::OK
        );
        let (slot_s3, pte_s3) = eng3
            .walk_v2_pte4k_with_slot_checked(pdb_sparse, va_sparse)
            .unwrap()
            .expect("sparse leaf present");
        let (slot_e3, pte_e3) = eng3
            .walk_v2_pte4k_with_slot_checked(pdb_empty, va_empty)
            .unwrap()
            .expect("empty leaf present");
        eng3.record_unresolved_pt_detach(
            pdb_sparse, 0, slot_s3, pte_s3, 0x1000, false, true, false,
        );
        eng3.record_unresolved_pt_detach(pdb_empty, 0, slot_e3, pte_e3, 0x1000, false, true, false);

        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng3.unmap_in_pdb_checked(pdb_sparse, va_sparse, 0x1000, true),
            status::OK
        );
        assert_ne!(
            eng3.unmap_in_pdb_checked(pdb_empty, va_empty, 0x1000, false),
            status::OK
        );
        mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 3;
        });
        assert!(eng3.deactivate());
        assert!(!eng3.pt_quiescence_unconfirmed());
        assert!(!eng3.pending_unmap_invalidation);
        assert!(eng3.unresolved_pt_detaches.is_empty());
        assert_eq!(mock.with(|m| m.read64(slot_s3)), 0);
        assert_eq!(mock.with(|m| m.read64(slot_e3)), 0);
        eng3.clear_and_free();
    }

    #[test]
    fn pascal_flush_tlb_checked_rejects_pri_error_ack_word() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = nv_rs_core::mmu::vram::legacy_vram_window(0x1_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 29;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::Pascal(ChipId::Gp100);
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000u64;

        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        // Valid FIFO-space read (`0x0001_0000`) passes the pre-trigger poll and submits the
        // trigger, then the post-trigger acknowledgement read returns a PRI error-class word
        // with bit 15 set (`0xbadf_8000`). `poll_mmu_ctrl_checked` must reject it with
        // `INVALID_STATE` rather than accepting bit 15 as a valid acknowledgement.
        let flushes_before = mock.with(|m| {
            m.mmu_ctrl_val = 0x0001_0000;
            m.mmu_ctrl_post_trigger_val = Some(0xbadf_8000);
            m.tlb_flushes
        });
        assert_eq!(eng.flush_tlb_checked(pde3), Err(status::INVALID_STATE));
        assert_eq!(mock.with(|m| m.tlb_flushes), flushes_before + 1);

        // Control: same valid FIFO-space read followed by a valid bit-15-set acknowledgement
        // (`0x0001_8000`) succeeds cleanly.
        mock.with(|m| {
            m.mmu_ctrl_val = 0x0001_0000;
            m.mmu_ctrl_post_trigger_val = Some(0x0001_8000);
        });
        assert_eq!(eng.flush_tlb_checked(pde3), Ok(()));
        assert_eq!(mock.with(|m| m.tlb_flushes), flushes_before + 2);
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        eng.clear_and_free();
    }

    #[test]
    fn scatter_prefix_unmap_retires_failed_restore_outside_prefix_on_reclaimed_leaf() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x2000_0000;
        assert_eq!(eng.prepare_space_map(0, pdb, va, 0x2000), status::OK);
        assert_eq!(
            eng.map_space_vram_with_flags(0, pdb, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let leaf = eng
            .walk_v2_pte4k_with_slot_checked(pdb, va)
            .unwrap()
            .unwrap()
            .1;
        let next_pte = leaf + 8;
        mock.with(|m| {
            m.fail_tlb_remaining = 1;
            m.fail_window_restore_after_zeroing = Some(next_pte);
        });
        assert_ne!(
            eng.map_space_vram_with_flags(
                0,
                pdb,
                va + 0x1000,
                0x50_0000,
                0x1000,
                0,
                false,
                false,
                false
            ),
            status::OK
        );
        assert_eq!(mock.with(|m| m.read64(next_pte)), 0);
        assert_eq!(eng.failed_pte_restores.len(), 1);
        assert_eq!(eng.failed_pte_restores.as_slice()[0].va, va + 0x1000);

        assert_eq!(
            eng.unmap_space_checked(0, pdb, 0, va, 0x1000, false),
            status::OK
        );
        eng.finish_space_map(0, pdb, false);
        assert!(eng.free_pt_4k.as_slice().contains(&leaf));
        assert!(eng.failed_pte_restores.is_empty());
        assert!(eng.deactivate());
        eng.clear_and_free();
    }

    #[test]
    fn later_pdb_full_invalidation_resolves_earlier_parent_cleared_detach_and_ancestors() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let va = 0x2000_0000u64;

        // (a) PDB A has an empty leaf (`pde0_slot_a -> pte4k_a`) plus its ancestor (`pde1_slot_a
        // -> pde0_a`) quarantined, and PDB B has an empty leaf (`pde0_slot_b -> pte4k_b`)
        // quarantined, with ZERO sparse promotions. Running PDB A's retry with a one-shot TLB
        // fault clears both `pde0_slot_a` and `pde1_slot_a` (`parent_cleared = true`) while
        // leaving both records queued; running PDB B's retry then confirms an `ALL_VA | ALL_PDB`
        // bus+TLB invalidate whose cross-PDB sweep in `on_full_invalidation_confirmed` immediately
        // reclaims BOTH PDB A's leaf AND its ancestor BEFORE `deactivate()` is even called.
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 30;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb_a = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let pdb_b = eng.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng.map_vram_in_pdb_full(pdb_a, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng.map_vram_in_pdb_full(pdb_b, va, 0x50_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot_a, pte4k_a) = eng
            .walk_v2_pte4k_with_slot_checked(pdb_a, va)
            .unwrap()
            .expect("pdb_a leaf present");
        let (pde0_slot_b, pte4k_b) = eng
            .walk_v2_pte4k_with_slot_checked(pdb_b, va)
            .unwrap()
            .expect("pdb_b leaf present");

        // Locate PDB A's PDE1 slot pointing to `pde0_a` so we also exercise ancestor follow-up.
        let i3 = (va >> 47) & 0x3;
        let pde2_a = (mock.with(|m| m.read64(pdb_a + i3 * 8)) >> 8) << 12;
        let i2 = (va >> 38) & 0x1ff;
        let pde1_a = (mock.with(|m| m.read64(pde2_a + i2 * 8)) >> 8) << 12;
        let i1 = (va >> 29) & 0x1ff;
        let pde1_slot_a = pde1_a + i1 * 8;
        let pde0_a = (mock.with(|m| m.read64(pde1_slot_a)) >> 8) << 12;
        assert!(pde0_slot_a >= pde0_a && pde0_slot_a < pde0_a + 0x2000);

        // Zero both leaves directly so both are empty and ready to detach.
        assert_eq!(eng.pramin_write64_checked(pte4k_a, 0), Ok(()));
        assert_eq!(eng.pramin_write64_checked(pte4k_b, 0), Ok(()));
        assert!(eng
            .failed_pte_restores
            .push(FailedPteRestore {
                pdb: pdb_a,
                pde0: 0,
                va,
                pte_addr: pte4k_a,
                state: PteRecoveryState::MapRollback,
            })
            .is_some());
        eng.record_unresolved_pt_detach(pdb_a, 0, pde0_slot_a, pte4k_a, 0x1000, false, true, false);
        eng.record_unresolved_pt_detach(pdb_a, 0, pde1_slot_a, pde0_a, 0x2000, false, false, false);
        eng.record_unresolved_pt_detach(pdb_b, 0, pde0_slot_b, pte4k_b, 0x1000, false, true, false);

        // Fail ONLY PDB A's TLB invalidate so PDB A clears both `pde0_slot_a` and `pde1_slot_a`
        // (`parent_cleared = true`) but retains both records in `unresolved_pt_detaches`.
        mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 1;
        });
        eng.retry_unresolved_pt_detaches_for_pdb_impl(pdb_a, true, PdRetirement::AbandonedOnly);
        assert_eq!(eng.failed_pte_restores.len(), 1);
        assert_eq!(eng.unresolved_pt_detaches.len(), 3);
        assert!(eng
            .unresolved_pt_detaches
            .as_slice()
            .iter()
            .any(|e| e.pde3 == pdb_a && e.child_phys == pte4k_a && e.parent_cleared));
        assert!(eng
            .unresolved_pt_detaches
            .as_slice()
            .iter()
            .any(|e| e.pde3 == pdb_a && e.child_phys == pde0_a && e.parent_cleared));

        // Clear the TLB fault and run ONLY PDB B's per-PDB retry (BEFORE calling `deactivate()`).
        // PDB B's confirmed `ALL_VA | ALL_PDB` invalidation MUST sweep and reclaim BOTH PDB A's
        // cleared leaf AND its cleared ancestor immediately during B's retry.
        mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 0;
        });
        eng.retry_unresolved_pt_detaches_for_pdb(pdb_b);
        assert!(
            !eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.pde3 == pdb_a),
            "PDB B's confirmed ALL_VA|ALL_PDB invalidation must sweep both PDB A's leaf and ancestor before deactivate()"
        );
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.free_pt_4k.as_slice().contains(&pte4k_a));
        assert!(eng.failed_pte_restores.is_empty());
        assert!(eng.free_pt_8k.as_slice().contains(&pde0_a));
        assert!(eng.free_pt_4k.as_slice().contains(&pte4k_b));

        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(mock.with(|m| m.read64(pde0_slot_a)), 0);
        assert_eq!(mock.with(|m| m.read64(pde1_slot_a)), 0);
        assert_eq!(mock.with(|m| m.read64(pde0_slot_b)), 0);
        eng.clear_and_free();

        // (b) An unconfirmed parent clear (`parent_cleared == false`, e.g., PRAMIN write to
        // `pde0_slot_a` keeps failing) MUST remain retained even after PDB B confirms an
        // `ALL_VA | ALL_PDB` invalidation.
        mock.with(|m| {
            m.vram.clear();
            m.fail_tlb_flush = false;
            m.fail_tlb_remaining = 0;
            m.fail_write_phys = None;
        });
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 31;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pdb_a2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        let pdb_b2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng2.map_vram_in_pdb_full(pdb_a2, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng2.map_vram_in_pdb_full(pdb_b2, va, 0x50_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (slot_a2, pte_a2) = eng2
            .walk_v2_pte4k_with_slot_checked(pdb_a2, va)
            .unwrap()
            .expect("pdb_a2 leaf present");
        let (slot_b2, pte_b2) = eng2
            .walk_v2_pte4k_with_slot_checked(pdb_b2, va)
            .unwrap()
            .expect("pdb_b2 leaf present");
        assert_eq!(eng2.pramin_write64_checked(pte_a2, 0), Ok(()));
        assert_eq!(eng2.pramin_write64_checked(pte_b2, 0), Ok(()));
        eng2.record_unresolved_pt_detach(pdb_a2, 0, slot_a2, pte_a2, 0x1000, false, true, false);
        eng2.record_unresolved_pt_detach(pdb_b2, 0, slot_b2, pte_b2, 0x1000, false, true, false);

        mock.with(|m| m.fail_write_phys = Some(slot_a2));
        assert!(!eng2.deactivate());
        assert!(eng2.pt_quiescence_unconfirmed());
        assert_eq!(eng2.unresolved_pt_detaches.len(), 1);
        assert_eq!(eng2.unresolved_pt_detaches.as_slice()[0].pde3, pdb_a2);
        assert!(!eng2.unresolved_pt_detaches.as_slice()[0].parent_cleared);
        assert_eq!(
            mock.with(|m| m.read64(slot_a2)),
            ((pte_a2 >> 12) << 8) | 2
        );
        assert_eq!(mock.with(|m| m.read64(slot_b2)), 0);
        eng2.clear_and_free();

        // (c) A still-live PTE in PDB A's leaf MUST also remain retained and linked even after
        // PDB B confirms an `ALL_VA | ALL_PDB` invalidation.
        mock.with(|m| {
            m.vram.clear();
            m.fail_write_phys = None;
        });
        let mut eng3 = LiveEngine::new();
        eng3.active = true;
        eng3.gpu_id = 32;
        eng3.pci = mock.pci();
        eng3.arch_mode = EngineArchMode::VoltaGv100;
        eng3.vram_floor = floor;
        eng3.vram_cursor = cursor;
        let pdb_a3 = eng3.alloc_vram(0x1000, 0x1000).unwrap();
        let pdb_b3 = eng3.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng3.map_vram_in_pdb_full(pdb_a3, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert_eq!(
            eng3.map_vram_in_pdb_full(pdb_b3, va, 0x50_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (slot_a3, pte_a3) = eng3
            .walk_v2_pte4k_with_slot_checked(pdb_a3, va)
            .unwrap()
            .expect("pdb_a3 leaf present");
        let (slot_b3, pte_b3) = eng3
            .walk_v2_pte4k_with_slot_checked(pdb_b3, va)
            .unwrap()
            .expect("pdb_b3 leaf present");
        // Leave `pte_a3` with a live PTE; zero only `pte_b3`.
        assert_eq!(eng3.pramin_write64_checked(pte_b3, 0), Ok(()));
        eng3.record_unresolved_pt_detach(pdb_a3, 0, slot_a3, pte_a3, 0x1000, false, true, false);
        eng3.record_unresolved_pt_detach(pdb_b3, 0, slot_b3, pte_b3, 0x1000, false, true, false);

        assert!(!eng3.deactivate());
        assert!(eng3.pt_quiescence_unconfirmed());
        assert_eq!(eng3.unresolved_pt_detaches.len(), 1);
        assert_eq!(eng3.unresolved_pt_detaches.as_slice()[0].pde3, pdb_a3);
        assert!(!eng3.unresolved_pt_detaches.as_slice()[0].parent_cleared);
        assert_eq!(
            mock.with(|m| m.read64(slot_a3)),
            ((pte_a3 >> 12) << 8) | 2
        );
        assert_eq!(mock.with(|m| m.read64(slot_b3)), 0);
        eng3.clear_and_free();
    }

    #[test]
    fn cleared_leaf_record_does_not_defer_reused_parent_table_retry_in_another_pdb() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let va = 0x2000_0000u64;

        // (a) Simulate a stale `parent_cleared == true` 4 KiB leaf record from PDB A whose
        // `parent_entry_phys` aliases a reused 8 KiB PDE0 table now owned by PDB C. PDB C's
        // detach retry must NOT be deferred by the already-cleared PDB A record.
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 33;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb_a = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let pdb_c = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let stale_leaf_a = eng.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng.map_vram_in_pdb_full(pdb_c, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot_c, pte4k_c) = eng
            .walk_v2_pte4k_with_slot_checked(pdb_c, va)
            .unwrap()
            .expect("pdb_c leaf present");
        let i3 = (va >> 47) & 0x3;
        let pde2_c = (mock.with(|m| m.read64(pdb_c + i3 * 8)) >> 8) << 12;
        let i2 = (va >> 38) & 0x1ff;
        let pde1_c = (mock.with(|m| m.read64(pde2_c + i2 * 8)) >> 8) << 12;
        let i1 = (va >> 29) & 0x1ff;
        let pde1_slot_c = pde1_c + i1 * 8;
        let pde0_c = (mock.with(|m| m.read64(pde1_slot_c)) >> 8) << 12;
        assert!(pde0_slot_c >= pde0_c && pde0_slot_c < pde0_c + 0x2000);

        // Detach PDB C's leaf so `pde0_c` is all-zero and ready to detach.
        assert_eq!(eng.pramin_write64_checked(pte4k_c, 0), Ok(()));
        assert_eq!(eng.pramin_write64_checked(pde0_slot_c, 0), Ok(()));

        // Insert PDB A's stale `parent_cleared == true` leaf record BEFORE PDB C's ancestor
        // record, with `parent_entry_phys` lying inside `[pde0_c, pde0_c + 0x2000)`.
        let stale_parent_slot = pde0_c + 0x18;
        eng.record_unresolved_pt_detach(
            pdb_a,
            0,
            stale_parent_slot,
            stale_leaf_a,
            0x1000,
            true,
            true,
            true,
        );
        eng.record_unresolved_pt_detach(pdb_c, 0, pde1_slot_c, pde0_c, 0x2000, false, false, false);
        assert!(!eng.table_has_quarantined_child(pde0_c, 0x2000));

        eng.retry_unresolved_pt_detaches_for_pdb(pdb_c);
        assert_eq!(mock.with(|m| m.read64(pde1_slot_c)), 0);
        assert!(
            !eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.pde3 == pdb_c),
            "stale parent_cleared record from PDB A must not defer PDB C's detach retry"
        );
        assert!(eng.free_pt_8k.as_slice().contains(&pde0_c));
        assert!(eng.free_pt_4k.as_slice().contains(&stale_leaf_a));
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.deactivate());
        eng.clear_and_free();

        // (b) Control: an UN-CLEARED (`parent_cleared == false`) child record in the same PDB
        // MUST still defer its parent table's detach retry so parent-write ordering stays intact.
        mock.with(|m| m.vram.clear());
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 34;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pdb_d = eng2.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng2.map_vram_in_pdb_full(pdb_d, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (pde0_slot_d, pte4k_d) = eng2
            .walk_v2_pte4k_with_slot_checked(pdb_d, va)
            .unwrap()
            .expect("pdb_d leaf present");
        let pde2_d = (mock.with(|m| m.read64(pdb_d + i3 * 8)) >> 8) << 12;
        let pde1_d = (mock.with(|m| m.read64(pde2_d + i2 * 8)) >> 8) << 12;
        let pde1_slot_d = pde1_d + i1 * 8;
        let pde0_d = (mock.with(|m| m.read64(pde1_slot_d)) >> 8) << 12;

        // Leave `pte4k_d` populated with its live PTE and queue ancestor BEFORE child with
        // `parent_cleared == false`: `pde0_d` must remain deferred and linked.
        eng2.record_unresolved_pt_detach(
            pdb_d,
            0,
            pde1_slot_d,
            pde0_d,
            0x2000,
            false,
            false,
            false,
        );
        eng2.record_unresolved_pt_detach(
            pdb_d,
            0,
            pde0_slot_d,
            pte4k_d,
            0x1000,
            false,
            false,
            false,
        );
        assert!(eng2.table_has_quarantined_child(pde0_d, 0x2000));

        eng2.retry_unresolved_pt_detaches_for_pdb(pdb_d);
        assert_eq!(
            mock.with(|m| m.read64(pde1_slot_d)),
            ((pde0_d >> 12) << 8) | 2
        );
        assert_eq!(eng2.unresolved_pt_detaches.len(), 2);
        eng2.clear_and_free();
    }

    #[test]
    fn failed_map_rollback_invalidation_persists_into_deactivate_and_keeps_restore_failure_distinct() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let va = 0x2000_0000u64;

        // (a) Existing leaf: both map invalidate and rollback invalidate fail -> no new links
        // allocated, yet `pending_unmap_invalidation` persists after RM consumes `last_map_unconfirmed`,
        // forcing `deactivate()` to retry and fail closed while TLB flush still fails.
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 41;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng.map_vram_in_pdb_full(pdb, va, 0x10_0000, 0x1000, 0, false, false, false),
            status::OK
        );

        mock.with(|m| m.fail_tlb_flush = true);
        let st = eng.map_vram_in_pdb_full(pdb, va, 0x20_0000, 0x1000, 0, false, false, false);
        assert_ne!(st, status::OK);
        assert!(eng.last_map_unconfirmed);
        assert!(eng.pending_unmap_invalidation);
        assert_eq!(eng.pending_unmap_invalidation_pdb, pdb);
        assert!(eng.unresolved_pt_detaches.is_empty());

        // RM consumes `last_map_unconfirmed`; teardown debt must remain intact.
        assert!(eng.take_last_map_unconfirmed(41));
        assert!(!eng.last_map_unconfirmed);
        assert!(eng.pending_unmap_invalidation);

        // `deactivate()` retries invalidate while TLB flush still fails -> returns `false`.
        assert!(!eng.deactivate());
        assert!(eng.pt_quiescence_unconfirmed());

        // (b) When TLB flush recovers before `deactivate()`, `deactivate()` retries and succeeds.
        mock.with(|m| {
            m.vram.clear();
            m.fail_tlb_flush = false;
        });
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 42;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pdb2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng2.map_vram_in_pdb_full(pdb2, va, 0x10_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng2.map_vram_in_pdb_full(pdb2, va, 0x20_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert!(eng2.take_last_map_unconfirmed(42));
        assert!(eng2.pending_unmap_invalidation);
        mock.with(|m| m.fail_tlb_flush = false);
        assert!(eng2.deactivate());
        assert!(!eng2.pt_quiescence_unconfirmed());

        // (c) Failed PTE restoration with successful rollback invalidate keeps `last_map_unconfirmed`
        // set for RM (distinct from invalidation debt) without spuriously setting `pending_unmap_invalidation`.
        mock.with(|m| m.vram.clear());
        let mut eng3 = LiveEngine::new();
        eng3.active = true;
        eng3.gpu_id = 43;
        eng3.pci = mock.pci();
        eng3.arch_mode = EngineArchMode::VoltaGv100;
        eng3.vram_floor = floor;
        eng3.vram_cursor = cursor;
        let pdb3 = eng3.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(
            eng3.map_vram_in_pdb_full(pdb3, va, 0x10_0000, 0x2000, 0, false, false, false),
            status::OK
        );
        let (_, pte4k3) = eng3
            .walk_v2_pte4k_with_slot_checked(pdb3, va)
            .unwrap()
            .unwrap();
        // Fail the second page's map write after writing page 0, and also fail page 0's rollback restore.
        let mut old_ptes = AutoKernelVec::<JournaledPte>::new();
        assert!(old_ptes
            .0
            .push(JournaledPte {
                va,
                pte_addr: pte4k3,
                prev: 0xdead_beef,
                created_leaf_idx: NO_CREATED_LINK,
            })
            .is_some());
        mock.with(|m| {
            m.fail_write_phys = Some(pte4k3);
            m.skip_fail_write_hits = 0;
        });
        assert!(eng3.failed_pte_restores.reserve_one());
        eng3.rollback_old_ptes(pdb3, &mut old_ptes.0, false);
        mock.with(|m| m.fail_write_phys = None);
        assert!(
            eng3.last_map_unconfirmed,
            "failed PTE restore must preserve last_map_unconfirmed even when rollback invalidate succeeds"
        );
        assert!(
            !eng3.pending_unmap_invalidation,
            "successful rollback invalidate must not leave stale invalidation debt"
        );
        assert!(eng3.take_last_map_unconfirmed(43));
        eng3.on_full_invalidation_confirmed(PdRetirement::AbandonedOnly);
        assert!(!eng3.deactivate());
        assert!(eng3.pt_quiescence_unconfirmed());
    }

    #[test]
    fn successful_map_clears_earlier_unmap_invalidation_debt_and_failed_map_preserves_status() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let va = 0x2000_0000u64;

        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 44;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(
            eng.map_vram_in_pdb_full(pdb, va, 0x10_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        // Unmap mutates PTEs but TLB invalidate fails -> sets `pending_unmap_invalidation`.
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng.unmap_in_pdb_checked(pdb, va, 0x1000, false),
            status::OK
        );
        assert!(eng.pending_unmap_invalidation);

        // A failed map (TLB flush still failing) preserves the failure status and debt.
        let fail_st = eng.map_vram_in_pdb_full(pdb, va, 0x20_0000, 0x1000, 0, false, false, false);
        assert_ne!(fail_st, status::OK);
        assert!(eng.pending_unmap_invalidation);

        // Once TLB flush recovers, a successful map clears the earlier invalidation debt.
        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(
            eng.map_vram_in_pdb_full(pdb, va, 0x20_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        assert!(
            !eng.pending_unmap_invalidation,
            "successful map with confirmed bus+ALL_VA|ALL_PDB flush must clear prior invalidation debt"
        );

        // Even if TLB flush fails again at shutdown, no stale debt blocks clean deactivation.
        mock.with(|m| m.fail_tlb_flush = true);
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
    }

    #[test]
    fn scatter_abort_transfers_sparse_confirmation_to_quarantine_and_blocks_live_ptes() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let va = 0x2000_0000u64;

        // (a) Scatter prepare -> map page 0 -> sparse unmap rollback confirms SPARSE_PTE in
        // prepared leaf -> abort hits transient parent-slot read error and queues leaf + ancestors
        // -> reads recover -> `deactivate()` freshly verifies zero-or-sparse and reclaims cleanly.
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 45;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();

        assert_eq!(eng.begin_prepared_v2_tables(pdb, va, 0x2000), status::OK);
        assert!(!eng.prepared_map_links.is_empty());
        assert_eq!(
            eng.map_vram_in_pdb_full(pdb, va, 0x10_0000, 0x1000, 0, false, false, true),
            status::OK
        );
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pdb, va)
            .unwrap()
            .expect("prepared leaf present");
        assert_eq!(
            eng.unmap_in_pdb_checked(pdb, va, 0x1000, true),
            status::OK
        );
        assert!(
            eng.prepared_map_links
                .as_slice()
                .iter()
                .any(|l| l.child_phys == pte4k && l.sparse_adopted && !l.sparse_adopt_pending),
            "prepared leaf must carry confirmed sparse_adopted after confirmed sparse unmap"
        );

        // Inject transient parent-slot read failure during scatter abort.
        mock.with(|m| {
            m.fail_read_phys = Some(pde0_slot);
            m.fail_read_remaining = 1;
        });
        eng.finish_prepared_v2_tables(pdb, false);
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
        });
        assert!(
            eng.unresolved_pt_detaches
                .as_slice()
                .iter()
                .any(|e| e.child_phys == pte4k && e.sparse_adopted && !e.parent_cleared),
            "abort must transfer sparse_adopted into the quarantined detach record"
        );
        // Active-runtime retry must keep the sparse leaf linked.
        eng.retry_unresolved_pt_detaches_for_pdb(pdb);
        assert!(!eng.unresolved_pt_detaches.is_empty());
        // Teardown verifies every PTE is 0/SPARSE_PTE, detaches, invalidates, and reclaims cleanly.
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());

        // (b) Control: if a live PTE is present in that sparse_adopted leaf at teardown,
        // reclamation must remain blocked and `deactivate()` must return `false`.
        mock.with(|m| m.vram.clear());
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 46;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let pdb2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(eng2.begin_prepared_v2_tables(pdb2, va, 0x2000), status::OK);
        assert_eq!(
            eng2.map_vram_in_pdb_full(pdb2, va, 0x10_0000, 0x2000, 0, false, false, true),
            status::OK
        );
        let (pde0_slot2, pte4k2) = eng2
            .walk_v2_pte4k_with_slot_checked(pdb2, va)
            .unwrap()
            .expect("prepared leaf 2 present");
        // Sparse-unmap only page 0, leaving page 1 live!
        assert_eq!(
            eng2.unmap_in_pdb_checked(pdb2, va, 0x1000, true),
            status::OK
        );
        mock.with(|m| {
            m.fail_read_phys = Some(pde0_slot2);
            m.fail_read_remaining = 1;
        });
        eng2.finish_prepared_v2_tables(pdb2, false);
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
        });
        assert!(eng2
            .unresolved_pt_detaches
            .as_slice()
            .iter()
            .any(|e| e.child_phys == pte4k2 && e.sparse_adopted));
        assert!(
            !eng2.deactivate(),
            "live PTE in a sparse_adopted leaf must still block reclamation and fail teardown"
        );
        assert!(eng2.pt_quiescence_unconfirmed());
        eng2.clear_and_free();
    }

    #[test]
    fn sysmem_unmap_retry_retires_failed_clear_after_root_change() {
        use nv_rs_core::uvm::interface_dispatch::UvmSysmemBacking;

        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let (old, pde0) = eng.uvm_create_vas().unwrap();
        let new = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x1_0000_0000;
        let backing = UvmSysmemBacking { cpu_ptr: 0, gpu_id: 0, pde3: old, pde0, lifetime: 0 };
        assert_eq!(eng.uvm_map_range(old, pde0, va, 0x20_0000, 0x2000, false), Some(Ok(())));

        let table = eng.unmap_leaf_checked(old, pde0, va).unwrap().0;
        mock.with(|m| m.fail_write_phys = Some(table));
        assert!(!eng.uvm_unmap_sysmem(backing, va, 0x2000, old));
        assert_eq!(eng.failed_pte_restores.len(), 2);
        let unrelated = FailedPteRestore {
            pdb: old,
            pde0,
            va: va + 0x2000,
            pte_addr: table + 16,
            state: PteRecoveryState::UnmapClear,
        };
        assert!(eng.failed_pte_restores.push(unrelated).is_some());

        mock.with(|m| m.fail_write_phys = None);
        assert_eq!(
            eng.uvm_set_page_directory(1, video_root(old), video_root(new), Some(old), old, &[]),
            status::OK
        );
        assert!(eng.failed_pte_restores.iter().all(|record| record.pdb == new));

        assert!(eng.uvm_unmap_sysmem(backing, va, 0x2000, new));
        assert_eq!(mock.with(|m| (m.read64(table), m.read64(table + 8))), (0, 0));
        assert_eq!(eng.failed_pte_restores.as_slice(), &[FailedPteRestore { pdb: new, ..unrelated }]);
    }

    #[test]
    fn migrated_page_directory_never_reclaims_a_reused_leaf() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let old = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let new = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0;
        let new_va = 0x20_0000;

        assert_eq!(
            eng.map_vram_in_pdb_full(old, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (slot, leaf) = eng
            .walk_v2_pte4k_with_slot_checked(old, va)
            .unwrap()
            .unwrap();
        assert!(eng.unresolved_pt_detaches.reserve_one());
        eng.record_unresolved_pt_detach(old, 0, slot, leaf, 0x1000, false, true, false);

        let old_record = eng.unresolved_pt_detaches.as_slice()[0];
        assert!(eng
            .failed_pte_restores
            .push(FailedPteRestore {
                pdb: old,
                pde0: 0,
                va,
                pte_addr: leaf,
                state: PteRecoveryState::MapRollback,
            })
            .is_some());

        assert_eq!(eng.uvm_set_page_directory(1, video_root(old), video_root(new), Some(old), old, &[]), status::OK);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].pde3, new);
        assert_eq!(eng.failed_pte_restores.as_slice()[0].pdb, new);
        assert_eq!(eng.unmap_in_pdb_checked(new, va, 0x1000, false), status::OK);
        assert_eq!(eng.free_pt_4k.as_slice(), &[leaf]);
        assert!(eng.failed_pte_restores.is_empty());
        assert_eq!(
            eng.map_vram_in_pdb_full(new, new_va, 0x80_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (new_slot, reused) = eng
            .walk_v2_pte4k_with_slot_checked(new, new_va)
            .unwrap()
            .unwrap();
        assert_ne!(slot, new_slot);
        assert_eq!(leaf, reused);

        eng.retry_unresolved_pt_detaches_for_pdb(old);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.unresolved_pt_detaches.push(old_record).is_some());
        eng.retry_unresolved_pt_detaches_for_pdb(old);
        assert!(eng.free_pt_4k.is_empty());
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert_eq!(
            eng.unmap_in_pdb_checked(new, new_va, 0x1000, false),
            status::OK
        );
        assert_eq!(eng.free_pt_4k.as_slice(), &[leaf]);
        eng.clear_and_free();
    }

    #[test]
    fn uvm_set_page_directory_checked_migration_retains_recovery_on_failure() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut pool = LiveEnginePool::new();
        let eng = &mut pool.engines[0];
        eng.active = true;
        eng.gpu_id = 9;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let old = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let new = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let inst0 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let inst1 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0u64;
        let orig_pdb_val = u64::from(((old as u32) & !0xfff) | 0xc00) | ((old >> 32) << 32);
        let orig_new_entry = 0x0000_1234_5678_0000u64;
        eng.pramin_write64(new, orig_new_entry);
        for inst in [inst0, inst1] {
            eng.pramin_write64(inst + 0x200, orig_pdb_val);
            eng.pramin_write64(inst + 0x2a0, orig_pdb_val);
        }

        assert_eq!(
            eng.map_vram_in_pdb_full(old, va, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let (slot, leaf) = eng
            .walk_v2_pte4k_with_slot_checked(old, va)
            .unwrap()
            .unwrap();
        assert!(eng.unresolved_pt_detaches.reserve_one());
        eng.record_unresolved_pt_detach(old, 0, slot, leaf, 0x1000, false, true, false);
        assert!(eng
            .failed_pte_restores
            .push(FailedPteRestore {
                pdb: old,
                pde0: 0,
                va,
                pte_addr: leaf,
                state: PteRecoveryState::MapRollback,
            })
            .is_some());

        // 1. Preflight read failure on `old_pde3[0]` performs zero HW writes and preserves `old`.
        const VAS_1: u64 = 0x1001;
        mock.with(|m| {
            m.fail_read_phys = Some(old);
            m.fail_read_remaining = 1;
        });
        assert_eq!(
            eng.uvm_set_page_directory(VAS_1, video_root(old), video_root(new), Some(old), old, &[inst0, inst1]),
            status::INVALID_STATE
        );
        assert_eq!(mock.with(|m| m.read64(new)), orig_new_entry);
        assert_eq!(mock.with(|m| m.read64(inst0 + 0x200)), orig_pdb_val);
        assert!(eng.unresolved_pd_migrations.is_empty());
        assert!(!eng.pt_quiescence_unconfirmed);
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
        });

        // 2. Transient invalidation failure after updating `new[0]`, `inst0`, and `inst1`:
        //    rollback restores every modified entry and confirms invalidation, leaving no debt.
        mock.with(|m| m.fail_tlb_remaining = 1);
        assert_eq!(
            eng.uvm_set_page_directory(VAS_1, video_root(old), video_root(new), Some(old), old, &[inst0, inst1]),
            status::INVALID_STATE
        );
        assert_eq!(mock.with(|m| m.read64(inst0 + 0x200)), orig_pdb_val);
        assert_eq!(mock.with(|m| m.read64(inst0 + 0x2a0)), orig_pdb_val);
        assert_eq!(mock.with(|m| m.read64(inst1 + 0x200)), orig_pdb_val);
        assert_eq!(mock.with(|m| m.read64(inst1 + 0x2a0)), orig_pdb_val);
        assert_eq!(mock.with(|m| m.read64(new)), orig_new_entry);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].pde3, old);
        assert_eq!(eng.failed_pte_restores.as_slice()[0].pdb, old);
        assert!(eng.unresolved_pd_migrations.is_empty());
        assert!(!eng.pt_quiescence_unconfirmed);

        // 3. Partial 2-channel failure (`inst0` updated, `inst1` write & rollback both fail)
        //    records `(VAS_1, old, new)` in `unresolved_pd_migrations`, rejects a different
        //    replacement `old -> alt` before writing HW, and blocks PT reclaim through BOTH roots.
        let alt = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let orig_alt_entry = 0x0000_2222_3333_0000u64;
        eng.pramin_write64(alt, orig_alt_entry);
        mock.with(|m| m.fail_write_phys = Some(inst1 + 0x200));
        assert_eq!(
            eng.uvm_set_page_directory(VAS_1, video_root(old), video_root(new), Some(old), old, &[inst0, inst1]),
            status::INVALID_STATE
        );
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].pde3, old);
        assert_eq!(eng.failed_pte_restores.as_slice()[0].pdb, old);
        assert_eq!(
            eng.unresolved_pd_migrations.as_slice(),
            &[UnresolvedPdMigration {
                va_space: VAS_1,
                old: video_root(old),
                new: video_root(new),
                copy_pde3_src: Some(old),
                recovery_pde3: old,
                restore_new_pde3: Some(orig_new_entry),
                abandoned: false,
            }]
        );
        mock.with(|m| m.fail_write_phys = None);
        // Conflicting migration `old -> alt` AND wrong-aperture retry (`vidmem=false`) must both
        // be refused before any HW write.
        assert_eq!(
            eng.uvm_set_page_directory(VAS_1, video_root(old), video_root(alt), Some(old), old, &[inst0, inst1]),
            status::INVALID_STATE
        );
        assert_eq!(mock.with(|m| m.read64(alt)), orig_alt_entry);
        assert_eq!(
            eng.uvm_set_page_directory(VAS_1, video_root(old), system_root(new), None, old, &[inst0, inst1]),
            status::INVALID_STATE
        );
        assert_eq!(
            eng.uvm_set_page_directory(VAS_1, video_root(old), video_root(new), None, old, &[inst0, inst1]),
            status::INVALID_STATE
        );
        assert_eq!(eng.unresolved_pd_migrations.len(), 1);
        assert_eq!(eng.unmap_in_pdb_checked(old, va, 0x1000, false), status::OK);
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);
        eng.retry_unresolved_pt_detaches_for_pdb(old);
        eng.retry_unresolved_pt_detaches_for_pdb(new);
        assert!(eng.free_pt_4k.is_empty());
        assert_eq!(eng.unresolved_pt_detaches.len(), 1);

        // 4. Exact retry of `(VAS_1, old, new, vidmem=true)` (without any manual latch clearing)
        //    moves recovery records to `new`, clears `unresolved_pd_migrations`, allows reclaim
        //    on `new`, and deactivates cleanly.
        assert_eq!(
            eng.uvm_set_page_directory(VAS_1, video_root(old), video_root(new), Some(old), old, &[inst0, inst1]),
            status::OK
        );
        assert!(eng.unresolved_pd_migrations.is_empty());
        assert!(!eng.pt_quiescence_unconfirmed);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].pde3, new);
        eng.retry_unresolved_pt_detaches_for_pdb(new);
        assert_eq!(eng.free_pt_4k.as_slice(), &[leaf]);
        assert!(eng.unresolved_pt_detaches.is_empty());
        assert!(eng.failed_pte_restores.is_empty());
        assert!(pool.deactivate_gpu(9));
        assert!(!pool.has_retained_recovery(9));

        // 5. Abandoned VA-space teardown marks `(VAS_2, old2, new2)` as `abandoned`: even if the
        //    initial retirement flush fails transiently (and the void UVM caller never retries),
        //    once MMIO recovers `deactivate_gpu` automatically retries & clears the abandoned
        //    record so reactivation is not blocked.
        const VAS_2: u64 = 0x1002;
        const VAS_UNRELATED: u64 = 0x1099;
        let mut pool2 = LiveEnginePool::new();
        let eng2 = &mut pool2.engines[0];
        eng2.active = true;
        eng2.gpu_id = 10;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        let old2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        let new2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        let inst2 = eng2.alloc_vram(0x1000, 0x1000).unwrap();
        mock.with(|m| m.fail_tlb_flush = true);
        assert_eq!(
            eng2.uvm_set_page_directory(VAS_2, video_root(old2), video_root(new2), Some(old2), old2, &[inst2]),
            status::INVALID_STATE
        );
        assert_eq!(eng2.unresolved_pd_migrations.len(), 1);
        // Abandonment fails while TLB flush still fails, marking the record `abandoned = true`.
        assert_eq!(
            eng2.uvm_retire_abandoned_pd_migrations(VAS_2),
            status::INVALID_STATE
        );
        assert_eq!(eng2.unresolved_pd_migrations.len(), 1);
        assert!(eng2.unresolved_pd_migrations.as_slice()[0].abandoned);
        // Once MMIO recovers for a single checked full invalidation (`fail_tlb_after` allows
        // exactly 1 TLB flush), `deactivate_gpu` retires the abandoned record cleanly.
        mock.with(|m| {
            m.fail_tlb_flush = false;
            m.fail_tlb_after = Some(m.tlb_flushes + 1);
        });
        assert!(pool2.deactivate_gpu(10));
        assert!(!pool2.has_retained_recovery(10));
        assert!(pool2.engines[0].unresolved_pd_migrations.is_empty());
        mock.with(|m| m.fail_tlb_after = None);

        // 6. Non-abandoned migration on a channel-free VA space: when hardware is quiesced and
        //    MMIO has recovered, `deactivate_gpu` retires it before releasing the PCI lease.
        let eng2 = &mut pool2.engines[0];
        eng2.active = true;
        eng2.gpu_id = 10;
        eng2.pci = mock.pci();
        mock.with(|m| m.fail_tlb_flush = true);
        assert_eq!(
            eng2.uvm_set_page_directory(VAS_2, video_root(old2), video_root(new2), Some(old2), old2, &[]),
            status::INVALID_STATE
        );
        assert_eq!(eng2.unresolved_pd_migrations.len(), 1);
        assert!(!eng2.unresolved_pd_migrations.as_slice()[0].abandoned);
        mock.with(|m| m.fail_tlb_flush = false);
        assert!(pool2.deactivate_gpu(10));
        assert!(!pool2.has_retained_recovery(10));
        assert!(pool2.engines[0].unresolved_pd_migrations.is_empty());

        // 7. When TLB invalidation STILL fails at `shutdown_quiesced()`, recovery debt is preserved
        //    (including multiple PDBs with pending unmap invalidation), and inactive-engine VAS
        //    recovery check refuses each affected PDB without blocking unrelated VA spaces.
        let eng2 = &mut pool2.engines[0];
        eng2.active = true;
        eng2.gpu_id = 10;
        eng2.pci = mock.pci();
        let pdb_a = 0x2000_0000u64;
        let pdb_b = 0x2000_1000u64;
        let pdb_unrelated = 0x2000_2000u64;
        mock.with(|m| m.fail_tlb_flush = true);
        assert_eq!(
            eng2.uvm_set_page_directory(VAS_2, video_root(old2), video_root(new2), Some(old2), old2, &[inst2]),
            status::INVALID_STATE
        );
        eng2.record_pending_unmap_invalidation(pdb_a);
        eng2.record_pending_unmap_invalidation(pdb_b);
        assert!(!pool2.shutdown_quiesced());
        assert!(!pool2.shutdown_quiesced());
        mock.with(|m| m.fail_tlb_flush = false);
        assert!(pool2.has_retained_recovery(10));
        assert_eq!(pool2.engines[0].unresolved_pd_migrations.len(), 1);
        assert!(!pool2.mark_inactive_abandoned_and_check_recovery_for_vas(
            10,
            VAS_UNRELATED,
            pdb_unrelated
        ));
        assert!(pool2.mark_inactive_abandoned_and_check_recovery_for_vas(10, VAS_UNRELATED, pdb_a));
        assert!(pool2.mark_inactive_abandoned_and_check_recovery_for_vas(10, VAS_UNRELATED, pdb_b));
        assert!(pool2.mark_inactive_abandoned_and_check_recovery_for_vas(10, VAS_2, old2));
        assert!(pool2.engines[0].unresolved_pd_migrations.as_slice()[0].abandoned);
        pool2.engines[0].clear_and_free();
    }

    fn video_root(phys: u64) -> UvmPageDirectoryRoot {
        UvmPageDirectoryRoot { phys, vidmem: true }
    }

    fn system_root(phys: u64) -> UvmPageDirectoryRoot {
        UvmPageDirectoryRoot { phys, vidmem: false }
    }

    #[test]
    fn deactivate_retires_migration_on_the_unmap_invalidation() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        let old = 0x2000_0000;
        let new = 0x2000_1000;
        assert!(eng.unresolved_pd_migrations.reserve_one());
        eng.record_unresolved_pd_migration(UnresolvedPdMigration {
            va_space: 1,
            old: video_root(old),
            new: video_root(new),
            copy_pde3_src: None,
            recovery_pde3: old,
            restore_new_pde3: None,
            abandoned: false,
        });
        eng.record_pending_unmap_invalidation(old);
        mock.with(|m| m.fail_tlb_after = Some(1));

        assert!(eng.deactivate());

        assert_eq!(mock.with(|m| m.tlb_flushes), 1);
        assert!(eng.unresolved_pd_migrations.is_empty());
        assert!(!eng.pending_unmap_invalidation);
        assert!(!eng.pt_quiescence_unconfirmed);
        eng.clear_and_free();
    }

    #[test]
    fn quiesced_teardown_retries_migration_destination_restore() {
        for failures in [1, 3] {
            let mock = MockPraminGuard::install();
            let mut eng = LiveEngine::new();
            eng.active = true;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            let old = video_root(0x2000_0000);
            let new = video_root(0x2000_1000);
            let saved = 0x2345_6702;
            let installed = 0x1234_5602;
            eng.pramin_write64(new.phys, installed);
            assert!(eng.unresolved_pd_migrations.reserve_one());
            eng.record_unresolved_pd_migration(UnresolvedPdMigration {
                va_space: 1,
                old,
                new,
                copy_pde3_src: None,
                recovery_pde3: old.phys,
                restore_new_pde3: Some(saved),
                abandoned: false,
            });
            mock.with(|m| {
                m.fail_write_phys = Some(new.phys);
                m.fail_write_remaining = Some(failures);
            });
            let retired = failures == 1;

            assert_eq!(eng.deactivate(), retired);

            assert_eq!(mock.with(|m| m.fail_write_remaining), Some(0));
            assert_eq!(mock.with(|m| m.read64(new.phys)), if retired { saved } else { installed });
            assert_eq!(eng.unresolved_pd_migrations.is_empty(), retired);
            assert_eq!(eng.pt_quiescence_unconfirmed(), !retired);
            eng.clear_and_free();
        }
    }

    #[test]
    fn quiesced_teardown_retries_invalidation_for_copy_source_detaches() {
        for failed_flushes in [1, 3] {
            let mock = MockPraminGuard::install();
            let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
            let mut eng = LiveEngine::new();
            eng.active = true;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;
            let copy_src = eng.alloc_vram(0x1000, 0x1000).unwrap();
            let child    = eng.alloc_vram_pt(0x1000).unwrap();
            assert!(eng.unresolved_pt_detaches.reserve_one());
            eng.record_unresolved_pt_detach(copy_src, 0, copy_src, child, 0x1000, true, true, false);
            assert!(eng.unresolved_pd_migrations.reserve_one());
            eng.record_unresolved_pd_migration(UnresolvedPdMigration {
                va_space: 1,
                old: video_root(0x2000_0000),
                new: video_root(0x2000_1000),
                copy_pde3_src: Some(copy_src),
                recovery_pde3: 0x2000_0000,
                restore_new_pde3: None,
                abandoned: false,
            });
            mock.with(|m| m.fail_tlb_remaining = failed_flushes);

            let retired = failed_flushes == 1;
            assert_eq!(eng.deactivate(), retired);

            assert_eq!(mock.with(|m| m.tlb_commands.len()), if retired { 2 } else { 3 });
            assert_eq!(eng.unresolved_pd_migrations.is_empty(), retired);
            assert_eq!(eng.unresolved_pt_detaches.is_empty(), retired);
            assert_eq!(eng.pt_quiescence_unconfirmed(), !retired);
            eng.clear_and_free();
        }
    }

    #[test]
    fn quiesced_detach_invalidation_retires_restored_roots() {
        for fail_restore in [false, true] {
            let mock = MockPraminGuard::install();
            let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
            let mut eng = LiveEngine::new();
            eng.active = true;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;
            let pdb = eng.alloc_vram(0x1000, 0x1000).unwrap();
            let child = eng.alloc_vram_pt(0x1000).unwrap();
            assert!(eng.unresolved_pt_detaches.reserve_one());
            eng.record_unresolved_pt_detach(pdb, 0, pdb, child, 0x1000, true, true, false);
            let old = video_root(0x2000_0000);
            let new = video_root(0x2000_1000);
            let saved = 0x2345_6702;
            let installed = 0x1234_5602;
            eng.pramin_write64(new.phys, installed);
            assert!(eng.unresolved_pd_migrations.reserve_one());
            eng.record_unresolved_pd_migration(UnresolvedPdMigration {
                va_space: 1,
                old,
                new,
                copy_pde3_src: Some(old.phys),
                recovery_pde3: old.phys,
                restore_new_pde3: Some(saved),
                abandoned: false,
            });
            assert!(eng.external_pd_roots.push(ExternalPdRoot { va_space: 1, root: old, abandoned: false }).is_some());
            mock.with(|m| {
                m.fail_write_phys = fail_restore.then_some(new.phys);
                m.fail_tlb_remaining = if fail_restore { 0 } else { 3 };
            });

            assert_eq!(eng.deactivate(), !fail_restore);

            mock.with(|m| {
                assert_eq!(m.tlb_commands.len(), if fail_restore { 1 } else { 4 });
                assert_eq!(m.read64(new.phys), if fail_restore { installed } else { saved });
            });
            assert!(eng.unresolved_pt_detaches.is_empty());
            assert_eq!(eng.unresolved_pd_migrations.is_empty(), !fail_restore);
            assert_eq!(eng.external_pd_roots.is_empty(), !fail_restore);
            eng.clear_and_free();
        }
    }

    #[test]
    fn quiesced_teardown_preserves_unrestored_destination_slot() {
        for fail_restore in [false, true] {
            let mock = MockPraminGuard::install();
            let mut eng = LiveEngine::new();
            eng.active = true;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            let old = video_root(0x2000_0000);
            let new = video_root(0x2000_1000);
            let saved_entry = 0x2345_6702;
            let installed_entry = 0x1234_5602;
            eng.pramin_write64(new.phys, installed_entry);
            assert!(eng.unresolved_pd_migrations.reserve_one());
            let migration = UnresolvedPdMigration {
                va_space: 1,
                old,
                new,
                copy_pde3_src: Some(old.phys),
                recovery_pde3: old.phys,
                restore_new_pde3: Some(saved_entry),
                abandoned: false,
            };
            eng.record_unresolved_pd_migration(migration);
            eng.record_pending_unmap_invalidation(old.phys);
            mock.with(|m| m.fail_write_phys = fail_restore.then_some(new.phys));

            assert_eq!(eng.deactivate(), !fail_restore);

            assert_eq!(eng.pt_quiescence_unconfirmed(), fail_restore);
            let expected = if fail_restore { &[migration][..] } else { &[] };
            assert_eq!(eng.unresolved_pd_migrations.as_slice(), expected);
            assert_eq!(mock.with(|m| m.read64(new.phys)), if fail_restore { installed_entry } else { saved_entry });
            eng.clear_and_free();
        }
    }

    #[test]
    fn uvm_page_directory_rejects_invalid_channel_instances_before_writing() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        let old = video_root(0x1000);
        let new = video_root(0x2000);
        eng.pramin_write64(old.phys, 0x1234_5602);
        eng.pramin_write64(new.phys, 0x2345_6702);

        for inst in [0, 0x3004, u64::MAX - 0x100] {
            assert_eq!(
                eng.uvm_set_page_directory(1, old, new, Some(old.phys), old.phys, &[0x3000, inst]),
                status::INVALID_ARGUMENT
            );
        }

        mock.with(|m| {
            assert_eq!(m.read64(new.phys), 0x2345_6702);
            assert_eq!(m.read64(0x3200), 0);
            assert!(m.tlb_commands.is_empty());
        });
        eng.clear_and_free();
    }

    #[test]
    fn abandoned_migration_retry_retires_after_one_invalidation() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        assert!(eng.unresolved_pd_migrations.reserve_one());
        eng.record_unresolved_pd_migration(UnresolvedPdMigration {
            va_space: 1,
            old: video_root(0x2000_0000),
            new: video_root(0x2000_1000),
            copy_pde3_src: None,
            recovery_pde3: 0x2000_0000,
            restore_new_pde3: None,
            abandoned: false,
        });
        mock.with(|m| m.fail_tlb_remaining = 1);
        assert_eq!(eng.uvm_retire_abandoned_pd_migrations(1), status::INVALID_STATE);
        assert!(eng.unresolved_pd_migrations.as_slice()[0].abandoned);
        mock.with(|m| m.fail_tlb_after = Some(1));

        assert_eq!(eng.retry_abandoned_page_directories(), status::OK);

        assert_eq!(mock.with(|m| m.tlb_flushes), 1);
        assert!(eng.unresolved_pd_migrations.is_empty());
        eng.clear_and_free();
    }

    #[test]
    fn uvm_page_directory_aperture_changes_preserve_vidmem_entry_and_roll_back_to_sysmem() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;

        let old = video_root(eng.alloc_vram(0x1000, 0x1000).unwrap());
        let new = video_root(eng.alloc_vram(0x1000, 0x1000).unwrap());
        let insts = [eng.alloc_vram(0x1000, 0x1000).unwrap(), eng.alloc_vram(0x1000, 0x1000).unwrap()];
        let sys1 = system_root(old.phys);
        let sys2 = system_root(0x122_0034_5000);
        let new_entry = 0x2345_6702;
        assert_eq!(
            eng.map_vram_in_pdb_full(old.phys, 0, 0x40_0000, 0x1000, 0, false, false, false),
            status::OK
        );
        let orig_entry = mock.with(|m| m.read64(old.phys));
        eng.pramin_write64(new.phys, new_entry);
        for inst in insts {
            eng.pramin_write64(inst + 0x200, old.phys | 0xc00);
            eng.pramin_write64(inst + 0x2a0, old.phys | 0xc00);
        }
        let assert_inst_pdb = |expected| mock.with(|m| {
            for inst in insts {
                assert_eq!(m.read64(inst + 0x200), expected);
                assert_eq!(m.read64(inst + 0x2a0), expected);
            }
        });
        let (parent, child) = eng.walk_v2_pte4k_with_slot_checked(old.phys, 0).unwrap().unwrap();
        assert!(eng.unresolved_pt_detaches.reserve_one());
        eng.record_unresolved_pt_detach(old.phys, 0, parent, child, 0x1000, false, true, false);
        let take_commands = || mock.with(|m| core::mem::take(&mut m.tlb_commands));
        take_commands();
        let old_command = ((old.phys >> 8) as u32, 0, 0x8000_00c3);
        let sys1_command = (old_command.0 | 2, 0, 0x8000_00c3);
        let sys2_command = (0x2200_3452, 1, 0x8000_00c3);
        let new_command = ((new.phys >> 8) as u32, 0, 0x8000_00c3);
        const VAS: u64 = 1;

        mock.with(|m| {
            m.fail_read_phys = Some(old.phys);
            m.fail_read_remaining = 1;
        });
        assert_eq!(eng.uvm_set_page_directory(VAS, old, sys1, None, old.phys, &insts), status::OK);
        assert_eq!(take_commands(), [old_command]);
        assert_inst_pdb(sys1.phys | 0xc02);
        assert_eq!(eng.uvm_set_page_directory(VAS, sys1, sys2, None, old.phys, &insts), status::OK);
        assert_eq!(take_commands(), [sys1_command]);
        assert_inst_pdb(sys2.phys | 0xc02);
        assert_eq!(mock.with(|m| m.fail_read_remaining), 1);

        mock.with(|m| {
            m.fail_read_phys = Some(sys2.phys);
            m.fail_tlb_remaining = 1;
        });
        assert_eq!(eng.uvm_set_page_directory(VAS, sys2, new, Some(old.phys), old.phys, &insts), status::INVALID_STATE);
        assert_eq!(take_commands(), [sys2_command, sys2_command, new_command]);
        assert_inst_pdb(sys2.phys | 0xc02);
        assert_eq!(mock.with(|m| m.read64(new.phys)), new_entry);
        assert!(eng.unresolved_pd_migrations.is_empty());

        mock.with(|m| m.fail_tlb_flush = true);
        assert_eq!(eng.uvm_set_page_directory(VAS, sys2, new, Some(old.phys), old.phys, &insts), status::INVALID_STATE);
        assert_eq!(eng.unresolved_pd_migrations.as_slice(), &[UnresolvedPdMigration {
            va_space: VAS,
            old: sys2,
            new,
            copy_pde3_src: Some(old.phys),
            recovery_pde3: old.phys,
            restore_new_pde3: Some(new_entry),
            abandoned: false,
        }]);
        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(eng.uvm_set_page_directory(VAS, video_root(sys2.phys), new, Some(old.phys), old.phys, &insts), status::INVALID_STATE);
        assert!(take_commands().is_empty());
        assert_inst_pdb(sys2.phys | 0xc02);

        assert_eq!(eng.uvm_set_page_directory(VAS, sys2, new, Some(old.phys), old.phys, &insts), status::OK);
        assert_eq!(take_commands(), [sys2_command, new_command]);
        assert_eq!(eng.unresolved_pt_detaches.as_slice()[0].pde3, new.phys);
        assert_eq!(eng.walk_v2_pte4k_with_slot_checked(new.phys, 0), Ok(Some((parent, child))));
        assert_inst_pdb(new.phys | 0xc00);
        mock.with(|m| {
            assert_eq!(m.read64(new.phys), orig_entry);
            assert_eq!(m.read64(old.phys), orig_entry);
            assert_eq!(m.fail_read_remaining, 1);
            m.fail_read_phys = Some(new.phys);
        });
        assert_eq!(eng.uvm_set_page_directory(VAS, new, new, None, new.phys, &insts), status::OK);
        assert_eq!(take_commands(), [new_command]);
        assert!(eng.unresolved_pd_migrations.is_empty());
        eng.clear_and_free();
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    struct UvmFfiFixture {
        pool: *mut LiveEnginePool,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    impl UvmFfiFixture {
        const GPU_ID: u32 = 42;

        fn new() -> Self {
            let lock = crate::rmapi_node::lock_test_engine_pool();
            Self { pool: crate::rmapi_node::test_engine_pool(), _lock: lock }
        }

        fn create_volta_channel_vas(&self, mock: &MockPraminGuard) -> u64 {
            let (pde3, pde0) = unsafe {
                let eng = &mut (*self.pool).engines[0];
                eng.active          = true;
                eng.gpu_id          = Self::GPU_ID;
                eng.pci             = mock.pci();
                eng.arch_mode       = EngineArchMode::VoltaGv100;
                eng.vram_floor      = 0x1000_0000;
                eng.vram_cursor     = 0x1200_0000;
                eng.runlist_bufs[0] = [0x4_0000, 0x6_0000];
                eng.uvm_create_vas().unwrap()
            };
            self.create_vas(pde3, pde0)
        }

        fn create_vas(&self, default: u64, pde0: u64) -> u64 {
            self.create_vas_with_parents(default, pde0).0
        }

        /// Adds the fixture GPU to `node` as GPU 0 and opens it.
        fn add_rm_gpu(node: &mut crate::rmapi_node::Node) {
            use nv_rs_abi::{CardInfo, Wire};
            use nv_rs_core::rmapi::{gpu::GpuFacts, system::Gpu};
            let mut card = CardInfo::decode(&[0; CardInfo::SIZE]).unwrap();
            card.gpu_id = Self::GPU_ID;
            node.gpus
                .add(Gpu {
                    card,
                    extra: 0,
                    excluded: false,
                    attached: None,
                    facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0)),
                    opens: 0,
                })
                .unwrap();
            node.gpus.open(0).unwrap();
        }

        /// Registers `client` (creator pid 0) and its `objects` `(parent, handle, class)` with the RM
        /// server, so a stored bridge handle passes the dup-time owner recheck. Returns that owner.
        fn bridge_client(
            node: &mut crate::rmapi_node::Node,
            client: u32,
            objects: &[(u32, u32, u32)],
        ) -> nv_rs_core::uvm::interface_dispatch::BridgeOwner {
            use nv_rs_core::rmapi::server::{Alloc, Caller, NoObjects};
            let caller = Caller { owner: 1, pid: 0, admin: true, gpu_access: 1, pinned: false };
            let mut root = Alloc { root: client, parent: 0, new: client, class: 0x41, flags: 0 };
            assert_eq!(node.server.alloc(&caller, &mut root, false, &mut [], &mut NoObjects), status::OK);
            for &(parent, handle, class) in objects {
                let mut handle = handle;
                node.server.alloc_internal_resource(client, parent, &mut handle, class).unwrap();
            }
            nv_rs_core::uvm::interface_dispatch::BridgeOwner {
                pid: 0,
                admin: true,
                client_pid: 0,
                object_id: 0,
            }
        }

        fn create_vas_with_parents(&self, default: u64, pde0: u64) -> (u64, u64, u64) {
            use crate::uvm_interface_ffi::test_iface_registry;
            use nv_rs_core::uvm::interface_dispatch::UvmGpuDescriptor;

            let uuid = [42; 16];
            unsafe {
                let reg = test_iface_registry();
                let mut gpu = UvmGpuDescriptor::tesla_v100_32gb(uuid);
                gpu.gpu_id = Self::GPU_ID;
                gpu.bar0_vaddr = 0x1000_0000;
                reg.add_probed_gpu(gpu).unwrap();
                let (sess, _) = reg.session_create().unwrap();
                let dev = reg.device_create(sess, &uuid).unwrap();
                let (vas, _) = reg.address_space_create(dev, 0, 1 << 49, false).unwrap();
                let lifetime = (*self.pool).uvm_engine(Self::GPU_ID).map_or(0, |(lifetime, _)| lifetime);
                reg.set_vas_hw_pdb(vas, default, pde0, lifetime);
                (vas, dev, sess)
            }
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    impl Drop for UvmFfiFixture {
        fn drop(&mut self) {
            use crate::uvm_interface_ffi::{nv_rs_uvm_reclaim_backings, test_iface_registry};
            use crate::uvm_interface_ffi::new_iface_registry;

            unsafe {
                let eng = &mut (*self.pool).engines[0];
                eng.clear_and_free();
                *eng = LiveEngine::new();
                *test_iface_registry() = new_iface_registry();
                nv_rs_uvm_reclaim_backings();
            }
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_page_directory_ffi_keeps_dma_backing_when_teardown_wins_before_reclaim() {
        use crate::rmapi_node::{test_after_next_node_unlock, test_engine_pool};
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_address_space_destroy, nv_rs_uvm_iface_set_page_directory, nv_rs_uvm_reclaim_backings,
            test_system_root_backings, test_system_root_dma,
        };

        for retiring in [false, true] {
            let mock = MockPraminGuard::install();
            let fixture = UvmFfiFixture::new();
            let default = 0x2000_0000;
            unsafe {
                let eng = &mut (*fixture.pool).engines[0];
                eng.active = true;
                eng.gpu_id = UvmFfiFixture::GPU_ID;
                eng.pci = mock.pci();
                eng.arch_mode = EngineArchMode::VoltaGv100;
            }
            let vas = fixture.create_vas(default, default + 0x1000);
            if retiring {
                let iface = unsafe { crate::uvm_interface_ffi::test_iface_registry() };
                use nv_rs_core::uvm::interface_dispatch::UvmChannelScope;
                assert_eq!(iface.begin_channel_scope_destroy(UvmChannelScope::AddressSpace(vas)), Ok(()));
            } else {
                test_after_next_node_unlock(|| {
                    assert!(unsafe { (*test_engine_pool()).deactivate_gpu(UvmFfiFixture::GPU_ID) });
                });
            }

            let phys = 0x1000_0000;
            let mut dma = 0;
            assert_eq!(
                unsafe { nv_rs_uvm_iface_set_page_directory(vas, phys, 4, false, 0, &mut dma) },
                if retiring { status::INVALID_STATE.0 } else { status::OK.0 }
            );
            assert_eq!(dma, if retiring { 0 } else { test_system_root_dma(phys) });
            assert_eq!(test_system_root_backings(), usize::from(!retiring));
            if retiring {
                assert_eq!(unsafe { crate::uvm_interface_ffi::nv_rs_uvm_iface_unset_page_directory(vas) }, status::OK.0);
                continue;
            }
            unsafe { nv_rs_uvm_reclaim_backings() };
            assert_eq!(test_system_root_backings(), 1);
            assert_eq!(unsafe { nv_rs_uvm_iface_address_space_destroy(vas) }, status::OK.0);
            assert_eq!(test_system_root_backings(), 0);
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_duplicated_rm_space_pins_system_root_until_rm_revoke() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_address_space_destroy, nv_rs_uvm_iface_bind_channel_resources,
            nv_rs_uvm_iface_release_channel, nv_rs_uvm_iface_set_page_directory,
            nv_rs_uvm_iface_unset_page_directory, nv_rs_uvm_reclaim_backings, test_iface_registry,
            test_system_root_backings, test_system_root_dma,
        };
        use nv_rs_core::rmapi::{
            channel::{self, NoEngine, PageDir},
            gpu::Bound,
            memory::{self, NoOs},
            server::{Caller, ObjectRef, Objects, Scope},
            vaspace::FLAG_EXTERNALLY_OWNED,
        };

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let rm = crate::rmapi_node::test_rmapi_node();
        let node = unsafe { &mut *rm.node };
        let gpu_id = UvmFfiFixture::GPU_ID;
        UvmFfiFixture::add_rm_gpu(node);
        let client = 1;
        let dev = 2;
        let vas = 3;
        let alias = 4;
        {
            let mut bound = Bound {
                classes: &mut node.classes, gpus: &mut node.gpus,
                os: &mut NoOs, engine: &mut NoEngine, nested: &mut [],
            };
            let caller = Caller { owner: 1, pid: 0, admin: true, gpu_access: 1, pinned: false };
            let scope = Scope { caller: &caller, owner_of: &|_| Some(1), isolation_of: &|_| Some(1), internal: &|_, _| None };
            let mut construct = |parent, handle, class, params: &mut [u8]| {
                let object = ObjectRef { client, handle, parent, class, internal_class: class };
                assert_eq!(bound.construct(&object, nv_rs_core::resources::lookup(class).unwrap(), params, &scope), status::OK);
            };
            construct(client, dev, 0x80, &mut [0; 0x38]);
            let mut params = [0; 0x38];
            params[4..8].copy_from_slice(&FLAG_EXTERNALLY_OWNED.to_le_bytes());
            construct(dev, vas, 0x90f1, &mut params);
        }
        assert_eq!(node.classes.dup_space(client, vas, client, alias), status::OK);
        // The class entry a real dup (`Node::dup_object`) records next to the duplicated space.
        let mut dup_entry = node.classes.find(client, vas).unwrap();
        dup_entry.handle = alias;
        node.classes.insert_entry(dup_entry).unwrap();
        let (group, share, channel, userd) = (5u32, 6u32, 7u32, 8u32);
        let owner = UvmFfiFixture::bridge_client(
            node,
            client,
            &[
                (client, dev, 0x80),
                (dev, vas, 0x90f1),
                (dev, alias, 0x90f1),
                (dev, group, channel::CLASS_GROUP),
                (group, share, channel::CLASS_SHARE),
                (group, channel, channel::CLASS_CHANNEL),
            ],
        );
        let (uvm_vas, uvm_alias) = unsafe {
            let registry = test_iface_registry();
            let mut gpu = nv_rs_core::uvm::interface_dispatch::UvmGpuDescriptor::tesla_v100_32gb([42; 16]);
            gpu.gpu_id = gpu_id;
            registry.add_probed_gpu(gpu).unwrap();
            let (session, _) = registry.session_create().unwrap();
            let device = registry.device_create(session, &[42; 16]).unwrap();
            let uvm_vas = registry.dup_address_space(device, client, vas, owner).unwrap().0;
            let uvm_alias = registry.dup_address_space(device, client, alias, owner).unwrap().0;
            (uvm_vas, uvm_alias)
        };
        let phys = 0x1000_0000;
        let mut dma = 0;

        unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            eng.active = true;
            eng.gpu_id = gpu_id;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
        }
        assert_eq!(unsafe { nv_rs_uvm_iface_set_page_directory(uvm_vas, phys, 4, false, 0, &mut dma) }, status::OK.0);
        assert_eq!(dma, test_system_root_dma(phys));
        let previous = PageDir { address: dma, entries: 4, sysmem: true };
        assert_eq!(unsafe { (*rm.node).classes.page_directory(client, alias) }, Some(previous));
        assert_eq!(
            unsafe { crate::rmapi_node::set_vaspace_page_directory(client, vas, None, true) },
            status::BUSY_RETRY,
        );
        assert_eq!(unsafe { (*rm.node).classes.page_directory(client, vas) }, Some(previous));
        let mut failed_dma = 0;
        mock.with(|m| m.mmu_ctrl_post_trigger_val = Some(0x0001_0000));
        assert_eq!(
            unsafe { nv_rs_uvm_iface_set_page_directory(uvm_vas, phys + 0x1000, 8, false, 0, &mut failed_dma) },
            status::TIMEOUT.0
        );
        assert_eq!(failed_dma, 0);
        assert_eq!(unsafe { (*rm.node).classes.page_directory(client, alias) }, Some(previous));
        assert_eq!(unsafe { test_iface_registry().vas_hw_roots(uvm_vas).unwrap().2.phys }, dma);
        assert_eq!(test_system_root_backings(), 1);
        mock.with(|m| m.mmu_ctrl_val = 0x0001_8000);

        let inst = {
            let node = unsafe { &mut *rm.node };
            let eng = unsafe { &mut (*fixture.pool).engines[0] };
            let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
            eng.active       = true;
            eng.gpu_id       = gpu_id;
            eng.pci          = mock.pci();
            eng.arch_mode    = EngineArchMode::VoltaGv100;
            eng.num_channels = 4096;
            eng.vram_floor   = floor;
            eng.vram_cursor  = cursor;
            let userd_address = eng.alloc_vram(0x1000, 0x1000).unwrap();
            node.classes.memory.insert(memory::Object {
                client, handle: userd, gpu: gpu_id, size: 0x1000, p2p: 0, device_read_only: false, duped: false,
                backing: memory::Backing::Video {
                    offset: userd_address, bytes: 0x1000, page: 0x1000, pte_kind: 0, scatter_id: 0,
                },
            }).unwrap();
            let mut bound = Bound {
                classes: &mut node.classes, gpus: &mut node.gpus,
                os: &mut NoOs, engine: eng, nested: &mut [],
            };
            let caller = Caller { owner: 1, pid: 0, admin: true, gpu_access: 1, pinned: false };
            let scope = Scope {
                caller: &caller, owner_of: &|_| Some(1), isolation_of: &|_| Some(1),
                internal: &|_, class| Some(0x100 + class),
            };
            let mut construct = |parent, handle, class, params: &mut [u8]| {
                let object = ObjectRef { client, handle, parent, class, internal_class: class };
                assert_eq!(bound.construct(&object, nv_rs_core::resources::lookup(class).unwrap(), params, &scope), status::OK);
            };
            let mut group_params = [0; channel::GROUP_PARAMS];
            group_params[12..16].copy_from_slice(&1u32.to_le_bytes());
            construct(dev, group, channel::CLASS_GROUP, &mut group_params);
            let mut share_params = [0; channel::SHARE_PARAMS];
            share_params[..4].copy_from_slice(&vas.to_le_bytes());
            construct(group, share, channel::CLASS_SHARE, &mut share_params);
            let mut channel_params = [0; channel::CHANNEL_PARAMS];
            channel_params[8..16].copy_from_slice(&0x20_0000u64.to_le_bytes());
            channel_params[0x10..0x14].copy_from_slice(&1024u32.to_le_bytes());
            channel_params[0x18..0x1c].copy_from_slice(&share.to_le_bytes());
            channel_params[0x20..0x24].copy_from_slice(&userd.to_le_bytes());
            construct(group, channel, channel::CLASS_CHANNEL, &mut channel_params);
            node.classes.channels.channel(client, channel).unwrap().instance.address
        };
        let retained = unsafe { test_iface_registry().retain_channel(uvm_vas, client, channel, owner).unwrap() };
        assert_eq!(unsafe { nv_rs_uvm_iface_bind_channel_resources(retained, &0, &0x40_0000, 1) }, status::OK.0);
        assert!(unsafe { (*rm.node).classes.channels.channel(client, channel).unwrap().context_bound });
        assert_eq!(mock.with(|p| p.read64(inst + 0x210)), 0x40_0004);
        assert_eq!(unsafe { nv_rs_uvm_iface_release_channel(retained) }, status::OK.0);
        unsafe { (*rm.node).classes.channels.channel_free(&mut (*fixture.pool).engines[0], client, channel) };

        assert_eq!(unsafe { nv_rs_uvm_iface_address_space_destroy(uvm_vas) }, status::OK.0);
        unsafe { (*rm.node).classes.remove_space(client, vas) };
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(test_system_root_backings(), 1);

        assert_eq!(unsafe { nv_rs_uvm_iface_unset_page_directory(uvm_alias) }, status::OK.0);
        assert_eq!(unsafe { (*rm.node).classes.page_directory(client, alias) }, None);
        assert_eq!(test_system_root_backings(), 0);
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_channel_allocate_ffi_rejects_hardware_binding_to_system_root() {
        use crate::uvm_interface_ffi::{nv_rs_uvm_iface_channel_allocate, test_iface_registry};
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};
        use nv_rs_core::uvm::interface_dispatch::NV_ERR_NOT_SUPPORTED;

        let fixture = UvmFfiFixture::new();
        let vas = fixture.create_vas(0x2000_0000, 0x2000_1000);
        let tsg = unsafe {
            let reg = test_iface_registry();
            reg.set_page_directory(vas, 0x1000_0000, 4, false, 0).unwrap();
            reg.tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 }).unwrap()
        };
        let allocate = |num_gp_fifo_entries, userd_phys| {
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries, gp_fifo_loc: 1, gp_put_loc: 1 };
            let (mut channel, mut runlist, mut chid, mut bar0) = (0, 0, 0, 0);
            let result = unsafe {
                nv_rs_uvm_iface_channel_allocate(
                    tsg, &params, userd_phys, 0x4000, 0x1000,
                    &mut channel, &mut runlist, &mut chid, &mut bar0,
                )
            };
            (result, channel)
        };

        assert_eq!(allocate(3, 0x3000), (status::INVALID_ARGUMENT.0, 0));
        assert_eq!(allocate(1024, 0x3000), (NV_ERR_NOT_SUPPORTED.0, 0));
        assert_eq!(allocate(1024, 0), (status::OK.0, tsg + 1));
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_channel_allocate_ffi_rejects_hardware_binding_without_roots() {
        use crate::uvm_interface_ffi::{nv_rs_uvm_iface_channel_allocate, test_iface_registry};
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        for (pde3, pde0) in [(0, 0), (0, 0x2000_1000), (0x2000_0000, 0)] {
            let fixture = UvmFfiFixture::new();
            let vas = fixture.create_vas(pde3, pde0);
            let tsg = unsafe {
                test_iface_registry()
                    .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                    .unwrap()
            };
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
            let allocate = |userd_phys| {
                let (mut channel, mut runlist, mut chid, mut bar0) = (u64::MAX, 0, 0, u64::MAX);
                let st = unsafe {
                    nv_rs_uvm_iface_channel_allocate(
                        tsg, &params, userd_phys, 0x4000, 0x1000,
                        &mut channel, &mut runlist, &mut chid, &mut bar0,
                    )
                };
                (st, channel, bar0)
            };

            let (st, channel, _) = allocate(0x3000);
            assert_eq!((st, channel), (status::INVALID_STATE.0, 0));
            assert!(!unsafe { test_iface_registry().has_channel(tsg + 1) });
            assert_eq!(allocate(0), (status::OK.0, tsg + 2, 0));
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_channel_ffi_keeps_channel_registered_until_parent_retry_succeeds() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_destroy, nv_rs_uvm_iface_filter_live_channels,
            nv_rs_uvm_iface_tsg_destroy, nv_rs_uvm_reclaim_backings, test_iface_registry,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            eng.active = true;
            eng.gpu_id = UvmFfiFixture::GPU_ID;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.runlist_bufs[0] = [0x4_0000, 0x6_0000];

        }
        let vas = fixture.create_vas(0x2000_0000, 0x2000_1000);
        let (tsg, channel, sibling, params) = unsafe {
            let reg = test_iface_registry();
            let tsg = reg.tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 }).unwrap();
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
            let channel = reg.channel_allocate(tsg, params).unwrap();
            let sibling = reg.channel_allocate(tsg, params).unwrap();
            let lifetime = reg.vas_hw_lifetime(vas);
            reg.channel_set_gpfifo_mapping(channel, UvmFfiFixture::GPU_ID, lifetime, 0x2000_0000, 0x2000_1000, 0x1_0000_0000, 0x1000);
            reg.channel_set_hw(channel, UvmFfiFixture::GPU_ID, 0, 1, 0x1000, 0x2000).unwrap();
            reg.channel_set_hw(sibling, UvmFfiFixture::GPU_ID, 0, 1, 0x3000, 0x4000).unwrap();
            reg.channel_set_gpfifo_mapping(sibling, UvmFfiFixture::GPU_ID, lifetime, 0x2000_0000, 0x2000_1000, 0x1_0000_1000, 0x1000);
            (tsg, channel, sibling, params)
        };

        let live_channels = || {
            let handles = [0, channel, sibling];
            let mut live = [u8::MAX; 3];
            assert_eq!(
                unsafe { nv_rs_uvm_iface_filter_live_channels(handles.as_ptr(), handles.len(), live.as_mut_ptr()) },
                status::OK.0
            );
            live
        };

        for (read, fail_write, expected) in [
            (Ok(0), true, status::INVALID_STATE),
            (Err(status::INVALID_STATE), false, status::INVALID_STATE),
            (Ok(u32::MAX), false, status::INVALID_STATE),
            (Ok(0xbad0_0000), false, status::INVALID_STATE),
            (Ok(1 << 20), false, status::TIMEOUT),
        ] {
            mock.with(|m| {
                m.tsg_preempt_read = read;
                m.fail_tsg_preempt_write = fail_write;
            });
            assert_eq!(unsafe { nv_rs_uvm_iface_channel_destroy(channel) }, expected.0);
            assert_eq!(live_channels(), [0, 2, 1]);
            assert!(mock.with(|m| m.runlist_writes.is_empty()));
        }
        mock.with(|m| m.tsg_preempt_read = Ok(0));

        mock.with(|m| m.fail_runlist_write = Some(RUNLIST_SUBMIT_REG));
        assert_eq!(unsafe { nv_rs_uvm_iface_channel_destroy(channel) }, status::INVALID_STATE.0);
        assert_eq!(mock.with(|m| m.runlist_writes.last().copied()), Some((RUNLIST_SUBMIT_REG, 2)));
        assert_eq!(live_channels(), [0, 2, 1]);
        assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(tsg) }, status::INVALID_STATE.0);
        assert_eq!(live_channels(), [0, 2, 2]);
        assert_eq!(unsafe { test_iface_registry() }.channel_allocate(tsg, params), Err(status::INVALID_STATE));

        mock.with(|m| m.fail_runlist_write = None);
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(live_channels(), [0, 0, 0]);
        assert_eq!(unsafe { test_iface_registry() }.channel_allocate(tsg, params), Err(status::INVALID_OBJECT_HANDLE));
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_channel_ffi_retires_gpfifo_mapping_before_releasing_channel() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_channel_destroy,
            nv_rs_uvm_iface_filter_live_channels, nv_rs_uvm_iface_set_page_directory,
            nv_rs_uvm_iface_tsg_destroy, test_iface_registry,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        for fail_invalidation in [false, true] {
            let mock = MockPraminGuard::install();
            let fixture = UvmFfiFixture::new();
            let (pde3, pde0, current_pde3) = unsafe {
                let eng = &mut (*fixture.pool).engines[0];
                let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
                eng.active = true;
                eng.gpu_id = UvmFfiFixture::GPU_ID;
                eng.pci = mock.pci();
                eng.arch_mode = EngineArchMode::VoltaGv100;
                eng.vram_floor = floor;
                eng.vram_cursor = cursor;
                eng.runlist_bufs[0] = [0x4_0000, 0x6_0000];
                let (pde3, pde0) = eng.uvm_create_vas().unwrap();
                let current_pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
                (pde3, pde0, current_pde3)
            };
            let vas = fixture.create_vas(pde3, pde0);
            let tsg = unsafe {
                test_iface_registry()
                    .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                    .unwrap()
            };
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
            let (mut channel, mut runlist, mut chid, mut bar0) = (0, 0, 0, 0);
            assert_eq!(
                unsafe {
                    nv_rs_uvm_iface_channel_allocate(
                        tsg, &params, 0x4000, 0x8000, 0x2000,
                        &mut channel, &mut runlist, &mut chid, &mut bar0,
                    )
                },
                status::OK.0
            );
            assert_eq!((runlist, chid, bar0), (0, 64, 0x1000_0000));

            let pte4k = mock.with(|m| {
                let pte4k = (m.read64(pde0 + 8) >> 8) << 12;
                assert_eq!(m.read64(pte4k), 0x80d);
                assert_eq!(m.read64(pte4k + 8), 0x90d);
                pte4k
            });
            let mut dma = 0;
            assert_eq!(
                unsafe { nv_rs_uvm_iface_set_page_directory(vas, current_pde3, 4, true, 0, &mut dma) },
                status::OK.0
            );
            assert_eq!(dma, current_pde3);
            let live = || {
                let mut live = u8::MAX;
                assert_eq!(
                    unsafe { nv_rs_uvm_iface_filter_live_channels(&channel, 1, &mut live) },
                    status::OK.0
                );
                u8::from(live != 0)
            };
            assert_eq!(live(), 1);

            let mapped_cmd = ((pde3 >> 8) as u32 | 2, 0, 0x8000_00c3);
            let active_cmd = ((current_pde3 >> 8) as u32 | 2, 0, 0x8000_00c3);
            mock.with(|m| m.tlb_commands.clear());
            if fail_invalidation {
                mock.with(|m| m.fail_tlb_after = Some(m.tlb_flushes + 1));
                assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(tsg) }, status::INVALID_STATE.0);
                assert_eq!(live(), 1);
                assert_eq!(unsafe { test_iface_registry().channel_hw_info(channel) }, None);
                let runlist_writes = mock.with(|m| {
                    assert_eq!(m.tlb_commands, [mapped_cmd, active_cmd]);
                    assert_eq!((m.read64(pte4k), m.read64(pte4k + 8)), (0, 0));
                    m.tlb_commands.clear();
                    m.runlist_writes.len()
                });
                unsafe { (*fixture.pool).engines[0].active = false };
                assert_eq!(unsafe { nv_rs_uvm_iface_channel_destroy(channel) }, status::INVALID_STATE.0);
                assert_eq!(live(), 1);
                unsafe { (*fixture.pool).engines[0].active = true };
                mock.with(|m| m.fail_tlb_after = None);
                assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(tsg) }, status::OK.0);
                assert_eq!(mock.with(|m| m.runlist_writes.len()), runlist_writes);
            } else {
                assert_eq!(unsafe { nv_rs_uvm_iface_channel_destroy(channel) }, status::OK.0);
            }
            mock.with(|m| {
                assert_eq!((m.read64(pte4k), m.read64(pte4k + 8)), (0, 0));
                assert_eq!(m.tlb_commands, [mapped_cmd, active_cmd]);
            });
            assert_eq!(live(), 0);
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_channel_ffi_returns_setup_error_and_retains_pages_until_rollback_is_confirmed() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_filter_live_channels,
            nv_rs_uvm_iface_retain_channel_pages, nv_rs_uvm_iface_tsg_destroy, nv_rs_uvm_reclaim_backings,
            test_iface_registry,
            TEST_FREED_BRIDGE_PAGES,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        for (fail_bind, fail_rollback) in [(false, false), (false, true), (true, false), (true, true)] {
            let mock = MockPraminGuard::install();
            let fixture = UvmFfiFixture::new();
            let (pde3, pde0) = unsafe {
                let eng = &mut (*fixture.pool).engines[0];
                eng.active      = true;
                eng.gpu_id      = UvmFfiFixture::GPU_ID;
                eng.pci         = mock.pci();
                eng.arch_mode   = EngineArchMode::VoltaGv100;
                eng.vram_floor  = 0x1000_0000;
                eng.vram_cursor = 0x1200_0000;
                let roots = eng.uvm_create_vas().unwrap();
                if fail_bind {
                    eng.vram_floor = eng.vram_cursor - 0x1000;
                }
                roots
            };
            mock.with(|m| {
                if fail_rollback {
                    m.fail_tlb_after = Some(m.tlb_flushes + usize::from(fail_bind));
                } else if !fail_bind {
                    m.fail_tlb_remaining = 1;
                }
            });
            let vas = fixture.create_vas(pde3, pde0);
            let tsg = unsafe {
                test_iface_registry()
                    .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                    .unwrap()
            };
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
            let (mut channel, mut runlist, mut chid, mut bar0) = (u64::MAX, 0, 0, 0);
            assert_eq!(
                unsafe {
                    nv_rs_uvm_iface_channel_allocate(
                        tsg, &params, 0x4000, 0x8000, 0x2000,
                        &mut channel, &mut runlist, &mut chid, &mut bar0,
                    )
                },
                if fail_bind { status::NO_MEMORY.0 } else { status::INVALID_STATE.0 }
            );

            let allocated = tsg + 1;
            let live = || {
                let mut live = u8::MAX;
                assert_eq!(
                    unsafe { nv_rs_uvm_iface_filter_live_channels(&allocated, 1, &mut live) },
                    status::OK.0
                );
                u8::from(live != 0)
            };
            assert_eq!(channel, if fail_rollback { allocated } else { 0 });
            assert_eq!(live(), u8::from(fail_rollback));
            assert_eq!((runlist, chid, bar0), (0, 0, 0));
            let reg = unsafe { test_iface_registry() };
            assert_eq!(reg.channel_hw_info(allocated), None);
            assert_eq!(
                reg.channel_gpfifo_mapping(allocated),
                fail_rollback.then_some((UvmFfiFixture::GPU_ID, pde3, pde3, pde0, 0x1_0000_0000, 0x2000))
            );

            let handed_off = [(0x4000, 0x1000), (0x8000, 0x2000)];
            let handoff = || unsafe { nv_rs_uvm_iface_retain_channel_pages(allocated, 0x4000, 0x1000, 0x8000, 0x2000) };
            let take_freed = || TEST_FREED_BRIDGE_PAGES.with_borrow_mut(core::mem::take);
            assert!(take_freed().is_empty());
            if fail_rollback {
                assert_eq!(handoff(), status::OK.0);
                assert_eq!(handoff(), status::OK.0);
                assert!(take_freed().is_empty());
                assert_eq!(unsafe { test_iface_registry() }.channel_destroy(allocated), NvStatus::STATE_IN_USE);
                assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(tsg) }, status::INVALID_STATE.0);
                assert_eq!(live(), 1);
                assert!(take_freed().is_empty());
            }
            mock.with(|m| {
                let pte4k = (m.read64(pde0 + 8) >> 8) << 12;
                assert_ne!(pte4k, 0);
                assert_eq!((m.read64(pte4k), m.read64(pte4k + 8)), (0, 0));
                assert!(m.runlist_writes.is_empty());
                m.fail_tlb_after = None;
            });
            if fail_rollback && !fail_bind {
                unsafe {
                    assert!((*fixture.pool).deactivate_gpu(UvmFfiFixture::GPU_ID));
                    nv_rs_uvm_reclaim_backings();
                }
                assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(tsg) }, status::INVALID_OBJECT_HANDLE.0);
            } else {
                assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(tsg) }, status::OK.0);
            }
            assert_eq!(live(), 0);
            if !fail_rollback {
                assert_eq!(handoff(), status::OK.0);
            }
            assert_eq!(take_freed(), handed_off);
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_channel_ffi_rejects_unavailable_map_and_failed_runlist_submission() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_filter_live_channels,
            nv_rs_uvm_iface_retain_channel_pages, nv_rs_uvm_iface_tsg_destroy,
            nv_rs_uvm_reclaim_backings, test_iface_registry, TEST_FREED_BRIDGE_PAGES,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let vas = fixture.create_volta_channel_vas(&mock);
        let tsg = unsafe {
            test_iface_registry()
                .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                .unwrap()
        };
        let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
        let allocate = |userd, gpfifo| {
            let (mut channel, mut runlist, mut chid, mut bar0) = (u64::MAX, 0, 0, 0);
            let st = unsafe {
                nv_rs_uvm_iface_channel_allocate(
                    tsg, &params, userd, gpfifo, 0x2000,
                    &mut channel, &mut runlist, &mut chid, &mut bar0,
                )
            };
            (st, channel, runlist, chid, bar0)
        };
        let assert_live = |channel, expected| {
            let mut live = u8::MAX;
            assert_eq!(
                unsafe { nv_rs_uvm_iface_filter_live_channels(&channel, 1, &mut live) },
                status::OK.0
            );
            assert_eq!(u8::from(live != 0), expected);
        };

        unsafe { (*fixture.pool).engines[0].active = false };
        assert_eq!(allocate(0x4000, 0x8000), (status::INVALID_STATE.0, 0, 0, 0, 0));
        assert_live(tsg + 1, 0);

        unsafe { (*fixture.pool).engines[0].active = true };
        mock.with(|m| m.fail_ccsr_write = Some(CCSR_BASE + 4 + 8 * 64));
        assert_eq!(allocate(0x4000, 0x8000), (status::INVALID_STATE.0, 0, 0, 0, 0));
        assert_live(tsg + 2, 0);

        mock.with(|m| m.fail_runlist_write = Some(RUNLIST_SUBMIT_REG));
        let (st, pending, runlist, chid, bar0) = allocate(0x4000, 0x8000);
        assert_eq!((st, runlist, chid, bar0), (status::INVALID_STATE.0, 0, 0, 0));
        assert_ne!(pending, 0);
        assert_live(pending, 1);
        let gpu = UvmFfiFixture::GPU_ID;
        let lifetime = unsafe { test_iface_registry() }.vas_hw_lifetime(vas);
        assert_eq!(unsafe { test_iface_registry() }.channel_hw_info(pending), Some((gpu, 0, 32, 64)));
        assert!(unsafe { test_iface_registry() }.channel_gpfifo_mapping(pending).is_some());
        assert_eq!(
            unsafe { nv_rs_uvm_iface_retain_channel_pages(pending, 0x4000, 0x1000, 0x8000, 0x2000) },
            status::OK.0,
        );
        let take_freed = || TEST_FREED_BRIDGE_PAGES.with_borrow_mut(core::mem::take);
        assert!(take_freed().is_empty());

        mock.with(|m| m.fail_ccsr_write = Some(CCSR_BASE + 4 + 8 * 65));
        let (st, partial_bind, runlist, chid, bar0) = allocate(0x5000, 0xa000);
        assert_eq!((st, runlist, chid, bar0), (status::INVALID_STATE.0, 0, 0, 0));
        assert_live(partial_bind, 1);
        assert_eq!(unsafe { test_iface_registry() }.channel_hw_info(partial_bind), Some((gpu, 0, 32, 65)));

        mock.with(|m| m.fail_runlist_write = None);
        let (st, survivor, runlist, chid, bar0) = allocate(0x6000, 0xc000);
        assert_eq!((st, runlist, chid, bar0), (status::OK.0, 0, 66, 0x1000_0000));
        assert_live(survivor, 1);
        let mut runlist = [(0, 0, 0, 0); 3];
        let mut insts = [0; 3];
        let iface = unsafe { test_iface_registry() };
        assert_eq!(iface.collect_vas_channel_insts(vas, &mut insts), 3);
        assert_eq!(iface.collect_runlist_channels(gpu, lifetime, 0, &mut runlist), 1);
        assert_eq!(runlist[0], (32, 66, insts[2], 0x6000));
        assert_eq!(mock.with(|m| m.runlist_writes.last().copied()), Some((RUNLIST_SUBMIT_REG, 2)));
        assert!(take_freed().is_empty());

        assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(tsg) }, status::OK.0);
        assert_live(pending, 0);
        assert_live(partial_bind, 0);
        assert_live(survivor, 1);
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_live(survivor, 0);
        assert_eq!(take_freed(), [(0x4000, 0x1000), (0x8000, 0x2000)]);
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_bridge_exit_handoff_retires_active_channel_before_freeing_pages() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_retain_channel_pages,
            nv_rs_uvm_reclaim_backings, test_iface_registry,
            TEST_BACKING_RECLAIM_QUEUE_COUNT, TEST_FREED_BRIDGE_PAGES,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};
        use nv_rs_core::uvm::interface_dispatch::UvmChannelState;

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let vas = fixture.create_volta_channel_vas(&mock);
        let tsg = unsafe { test_iface_registry() }
            .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 }).unwrap();
        let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
        let (mut channel, mut runlist, mut chid, mut bar0) = (0, 0, 0, 0);
        assert_eq!(unsafe {
            nv_rs_uvm_iface_channel_allocate(
                tsg, &params, 0x4000, 0x8000, 0x2000,
                &mut channel, &mut runlist, &mut chid, &mut bar0,
            )
        }, status::OK.0);
        let channel_state = || unsafe { test_iface_registry() }.channel_state(channel);
        let slot = unsafe { test_iface_registry() }.channel_slot_index(channel);
        assert!(matches!(channel_state(), UvmChannelState::Active));

        let handoff = || unsafe { nv_rs_uvm_iface_retain_channel_pages(channel, 0x4000, 0x1000, 0x8000, 0x2000) };
        let take_freed = || TEST_FREED_BRIDGE_PAGES.with_borrow_mut(core::mem::take);
        let queued_before = TEST_BACKING_RECLAIM_QUEUE_COUNT.get();
        assert_eq!(handoff(), status::OK.0);
        assert!(matches!(channel_state(), UvmChannelState::Retiring));
        assert_eq!(handoff(), status::OK.0);
        assert_eq!(TEST_BACKING_RECLAIM_QUEUE_COUNT.get(), queued_before + 1);
        assert!(take_freed().is_empty());

        mock.with(|m| m.tsg_preempt_read = Err(status::INVALID_STATE));
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(matches!(channel_state(), UvmChannelState::Retiring));
        assert!(take_freed().is_empty());

        mock.with(|m| m.tsg_preempt_read = Ok(0));
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(matches!(channel_state(), UvmChannelState::Missing));
        assert_eq!(take_freed(), [(0x4000, 0x1000), (0x8000, 0x2000)]);

        let replacement = unsafe { test_iface_registry() }.channel_allocate(tsg, params).unwrap();
        assert_ne!(replacement, channel);
        assert_eq!(unsafe { test_iface_registry() }.channel_slot_index(replacement), slot);
        assert_eq!(
            unsafe { nv_rs_uvm_iface_retain_channel_pages(channel, 0x5000, 0x1000, 0xa000, 0x2000) },
            status::OK.0,
        );
        assert_eq!(take_freed(), [(0x5000, 0x1000), (0xa000, 0x2000)]);
        assert!(matches!(unsafe { test_iface_registry() }.channel_state(replacement), UvmChannelState::Active));
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_channel_retirement_batches_resume_after_stalled_channels() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_address_space_destroy, nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_device_destroy,
            nv_rs_uvm_iface_session_destroy, nv_rs_uvm_iface_tsg_destroy, nv_rs_uvm_reclaim_backings, test_iface_registry,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};
        use nv_rs_core::uvm::interface_dispatch::{UvmChannelScope, UvmChannelState, UvmDestroyParent};

        for scope_index in 0..4 {
            let mock = MockPraminGuard::install();
            let fixture = UvmFfiFixture::new();
            let (pde3, pde0) = unsafe {
                let eng = &mut (*fixture.pool).engines[0];
                eng.active = true;
                eng.gpu_id = UvmFfiFixture::GPU_ID;
                eng.pci = mock.pci();
                eng.arch_mode = EngineArchMode::VoltaGv100;
                eng.vram_floor = 0x1000_0000;
                eng.vram_cursor = 0x1200_0000;
                eng.runlist_bufs[0] = [0x4_0000, 0x6_0000];
                eng.uvm_create_vas().unwrap()
            };
            let (vas, device, session) = fixture.create_vas_with_parents(pde3, pde0);
            let tsg = unsafe { test_iface_registry() }
                .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 }).unwrap();
            let scopes = [
                UvmChannelScope::Tsg(tsg),
                UvmChannelScope::AddressSpace(vas),
                UvmChannelScope::Parent(UvmDestroyParent::Device(device)),
                UvmChannelScope::Parent(UvmDestroyParent::Session(session)),
            ];
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
            let channels: [(u64, u64); 5] = core::array::from_fn(|i| {
                let (mut channel, mut runlist, mut chid, mut bar0) = (0, 0, 0, 0);
                let phys = 0x8000 + i as u64 * 0x3000;
                assert_eq!(unsafe {
                    nv_rs_uvm_iface_channel_allocate(
                        tsg, &params, phys, phys + 0x1000, 0x2000,
                        &mut channel, &mut runlist, &mut chid, &mut bar0,
                    )
                }, status::OK.0);
                (channel, CCSR_BASE + 4 + 8 * u64::from(chid))
            });
            let assert_attempted = |indices: &[usize]| {
                let expected: Vec<_> = indices.iter().map(|&i| channels[i].1).collect();
                assert_eq!(mock.with(|m| core::mem::take(&mut m.ccsr_disables)), expected);
            };

            mock.with(|m| {
                m.ccsr_disables.clear();
                m.tsg_preempt_read = Err(status::INVALID_STATE);
            });
            unsafe {
                match scopes[scope_index] {
                    UvmChannelScope::Tsg(h) => assert_eq!(nv_rs_uvm_iface_tsg_destroy(h), status::INVALID_STATE.0),
                    UvmChannelScope::AddressSpace(h) => assert_eq!(nv_rs_uvm_iface_address_space_destroy(h), status::INVALID_STATE.0),
                    UvmChannelScope::Parent(UvmDestroyParent::Device(h)) => nv_rs_uvm_iface_device_destroy(h),
                    UvmChannelScope::Parent(UvmDestroyParent::Session(h)) => assert_eq!(nv_rs_uvm_iface_session_destroy(h), status::INVALID_STATE.0),
                }
            }
            assert_attempted(&[0, 1]);
            assert!(channels.iter().all(|&(ch, _)| matches!(
                unsafe { test_iface_registry() }.channel_state(ch), UvmChannelState::Retiring
            )));
            // Scoped destroy does not overwrite the worker's saved cursor (0 -> [0, 1] -> [2, 3]).
            unsafe { nv_rs_uvm_reclaim_backings() };
            assert_attempted(&[0, 1]);
            unsafe { nv_rs_uvm_reclaim_backings() };
            assert_attempted(&[2, 3]);
            // A second scoped destroy while the worker cursor is at slot 2 must not reset it.
            if scope_index == 0 {
                let extra_tsg = unsafe { test_iface_registry() }
                    .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                    .unwrap();
                let mut extra_channels = [0u64; 3];
                let mut extra_ccsr = [0u64; 3];
                for i in 0..3 {
                    let (mut runlist, mut chid, mut bar0) = (0, 0, 0);
                    let phys = 0x20000 + i as u64 * 0x3000;
                    assert_eq!(unsafe {
                        nv_rs_uvm_iface_channel_allocate(
                            extra_tsg, &params, phys, phys + 0x1000, 0x2000,
                            &mut extra_channels[i], &mut runlist, &mut chid, &mut bar0,
                        )
                    }, status::OK.0);
                    extra_ccsr[i] = CCSR_BASE + 4 + 8 * u64::from(chid);
                }
                mock.with(|m| m.ccsr_disables.clear());
                assert_eq!(unsafe { nv_rs_uvm_iface_tsg_destroy(extra_tsg) }, status::INVALID_STATE.0);
                assert_eq!(mock.with(|m| core::mem::take(&mut m.ccsr_disables)), extra_ccsr[..2]);
                mock.with(|m| m.tsg_preempt_read = Ok(0));
                unsafe { nv_rs_uvm_reclaim_backings() };
                assert_eq!(
                    mock.with(|m| core::mem::take(&mut m.ccsr_disables)),
                    vec![channels[4].1, extra_ccsr[0]]
                );
                for _ in 0..5 {
                    unsafe { nv_rs_uvm_reclaim_backings() };
                }
                assert!(channels.iter().all(|&(ch, _)| !unsafe { test_iface_registry() }.has_channel(ch)));
                assert!(extra_channels.iter().all(|&ch| !unsafe { test_iface_registry() }.has_channel(ch)));
                assert_eq!(unsafe { test_iface_registry() }.channel_allocate(tsg, params), Err(status::INVALID_OBJECT_HANDLE));
                assert!(unsafe { test_iface_registry() }.vas_hw_roots(vas).is_some());
                continue;
            }
            mock.with(|m| m.tsg_preempt_read = Ok(0));
            for indices in [&[4, 0][..], &[1, 2], &[3]] {
                unsafe { nv_rs_uvm_reclaim_backings() };
                assert_attempted(indices);
                assert!(indices.iter().all(|&i| !unsafe { test_iface_registry() }.has_channel(channels[i].0)));
            }
            assert_eq!(unsafe { test_iface_registry() }.channel_allocate(tsg, params), Err(status::INVALID_OBJECT_HANDLE));
            assert_eq!(unsafe { test_iface_registry() }.vas_hw_roots(vas).is_some(), scope_index == 0);
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_session_destroy_returns_busy_retry_when_deferred_beyond_batch_limit() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_session_destroy, nv_rs_uvm_reclaim_backings,
            test_iface_registry,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};
        use nv_rs_core::uvm::interface_dispatch::{MAX_UVM_SESSIONS, MAX_UVM_SESSION_COMPLETIONS, UvmChannelState};

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let (pde3, pde0) = unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            eng.active = true;
            eng.gpu_id = UvmFfiFixture::GPU_ID;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = 0x1000_0000;
            eng.vram_cursor = 0x1200_0000;
            eng.runlist_bufs[0] = [0x4_0000, 0x6_0000];
            eng.uvm_create_vas().unwrap()
        };
        let (vas, _device, session) = fixture.create_vas_with_parents(pde3, pde0);
        let tsg = unsafe { test_iface_registry() }
            .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
            .unwrap();
        let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
        let channels: [u64; 3] = core::array::from_fn(|i| {
            let (mut channel, mut runlist, mut chid, mut bar0) = (0, 0, 0, 0);
            let phys = 0x8000 + i as u64 * 0x3000;
            assert_eq!(
                unsafe {
                    nv_rs_uvm_iface_channel_allocate(
                        tsg,
                        &params,
                        phys,
                        phys + 0x1000,
                        0x2000,
                        &mut channel,
                        &mut runlist,
                        &mut chid,
                        &mut bar0,
                    )
                },
                status::OK.0
            );
            channel
        });

        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(session) },
            status::BUSY_RETRY.0
        );
        assert!(!unsafe { test_iface_registry() }.has_channel(channels[0]));
        assert!(!unsafe { test_iface_registry() }.has_channel(channels[1]));
        assert!(matches!(
            unsafe { test_iface_registry() }.channel_state(channels[2]),
            UvmChannelState::Retiring
        ));

        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(!unsafe { test_iface_registry() }.has_channel(channels[2]));
        assert!(unsafe { test_iface_registry() }.vas_hw_roots(vas).is_none());
        assert!(!unsafe { test_iface_registry() }.has_session(session));
        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(session) }, status::OK.0);
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(session) },
            status::INVALID_OBJECT_HANDLE.0
        );
        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(0) }, status::INVALID_OBJECT_HANDLE.0);

        let (session, _) = unsafe { test_iface_registry() }.session_create().unwrap();
        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(session) }, status::OK.0);
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(session) },
            status::INVALID_OBJECT_HANDLE.0
        );

        // An unacknowledged completion record must survive >= 64 later acknowledged completions.
        let defer = |base_phys: u64| {
            let (vas_n, _dev_n, sess_n) = fixture.create_vas_with_parents(pde3, pde0);
            let tsg_n = unsafe { test_iface_registry() }
                .tsg_allocate(vas_n, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                .unwrap();
            for i in 0..3u64 {
                let (mut ch, mut rl, mut id, mut bar0) = (0, 0, 0, 0);
                let phys = base_phys + i * 0x3000;
                assert_eq!(
                    unsafe {
                        nv_rs_uvm_iface_channel_allocate(
                            tsg_n,
                            &params,
                            phys,
                            phys + 0x1000,
                            0x2000,
                            &mut ch,
                            &mut rl,
                            &mut id,
                            &mut bar0,
                        )
                    },
                    status::OK.0
                );
            }
            assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(sess_n) }, status::BUSY_RETRY.0);
            sess_n
        };
        let complete = |base_phys| {
            let session = defer(base_phys);
            unsafe { nv_rs_uvm_reclaim_backings() };
            session
        };
        let session_a = complete(0x20000);
        assert!(!unsafe { test_iface_registry() }.has_session(session_a));
        for round in 0..64u64 {
            let session_b = complete(0x40000 + round * 0x10000);
            assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(session_b) }, status::OK.0);
            assert_eq!(
                unsafe { nv_rs_uvm_iface_session_destroy(session_b) },
                status::INVALID_OBJECT_HANDLE.0
            );
        }
        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(session_a) }, status::OK.0);
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(session_a) },
            status::INVALID_OBJECT_HANDLE.0
        );

        let held: [u64; MAX_UVM_SESSION_COMPLETIONS] =
            core::array::from_fn(|i| complete(0x100_0000 + i as u64 * 0x10000));
        let live: [u64; MAX_UVM_SESSIONS - 1] =
            core::array::from_fn(|_| unsafe { test_iface_registry() }.session_create().unwrap().0);
        let deferred = defer(0x200_0000);
        assert!(unsafe { test_iface_registry() }.has_session(deferred));
        assert_eq!(
            unsafe { test_iface_registry() }.session_create().err(),
            Some(status::INSUFFICIENT_RESOURCES)
        );
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(unsafe { test_iface_registry() }.has_session(deferred));
        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(deferred) }, status::OK.0);
        assert!(!unsafe { test_iface_registry() }.has_session(deferred));
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(deferred) },
            status::INVALID_OBJECT_HANDLE.0
        );
        let (replacement, _) = unsafe { test_iface_registry() }.session_create().unwrap();
        for handle in held.iter().chain(&live).copied().chain([replacement]) {
            assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(handle) }, status::OK.0);
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_session_destroy_retry_retires_channel_with_full_completion_table() {
        use crate::uvm_interface_ffi::{nv_rs_uvm_iface_session_destroy, test_iface_registry};
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};
        use nv_rs_core::uvm::interface_dispatch::{
            MAX_UVM_SESSION_COMPLETIONS, UvmChannelScope, UvmChannelState, UvmDestroyParent,
        };

        let fixture = UvmFfiFixture::new();
        let (vas, _, session) = fixture.create_vas_with_parents(0, 0);
        let iface = unsafe { test_iface_registry() };
        let tsg = iface.tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 }).unwrap();
        let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
        let channel = iface.channel_allocate(tsg, params).unwrap();
        let held: [u64; MAX_UVM_SESSION_COMPLETIONS] = core::array::from_fn(|_| {
            let (handle, _) = iface.session_create().unwrap();
            iface.begin_channel_scope_destroy(UvmChannelScope::Parent(UvmDestroyParent::Session(handle))).unwrap();
            assert_eq!(iface.complete_retiring_session(handle, |_| {}), status::OK);
            handle
        });
        iface.begin_channel_scope_destroy(UvmChannelScope::Parent(UvmDestroyParent::Session(session))).unwrap();
        assert!(iface.session_is_retiring(session));
        assert!(matches!(iface.channel_state(channel), UvmChannelState::Retiring));

        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(session) }, status::OK.0);
        let iface = unsafe { test_iface_registry() };
        assert!(!iface.has_channel(channel));
        assert!(!iface.has_session(session));
        assert!(!iface.take_completed_retiring_session(session));
        for handle in held {
            assert!(iface.take_completed_retiring_session(handle));
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_session_destroy_retry_observes_completion_until_bridge_exit() {
        use crate::uvm_interface_ffi::{
            clear_iface_storage, nv_rs_uvm_iface_release_session_completions,
            nv_rs_uvm_iface_session_destroy, nv_rs_uvm_reclaim_backings, test_iface_registry,
        };
        use nv_rs_core::uvm::interface_dispatch::{UvmChannelScope, UvmDestroyParent};

        let _fixture = UvmFfiFixture::new();
        let defer = || {
            let iface = unsafe { test_iface_registry() };
            let (session, _) = iface.session_create().unwrap();
            let scope = UvmChannelScope::Parent(UvmDestroyParent::Session(session));
            iface.begin_channel_scope_destroy(scope).unwrap();
            session
        };

        let acknowledged = defer();
        let unacknowledged = defer();
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(acknowledged) }, status::OK.0);
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(acknowledged) },
            status::INVALID_OBJECT_HANDLE.0
        );

        let retiring = defer();
        unsafe { nv_rs_uvm_iface_release_session_completions() };
        assert!(unsafe { test_iface_registry() }.has_session(retiring));
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(unacknowledged) },
            status::INVALID_OBJECT_HANDLE.0
        );
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(!unsafe { test_iface_registry() }.has_session(retiring));
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(retiring) },
            status::INVALID_OBJECT_HANDLE.0
        );

        let next = defer();
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(unsafe { nv_rs_uvm_iface_session_destroy(next) }, status::OK.0);

        let retiring_at_shutdown = defer();
        unsafe {
            clear_iface_storage();
            nv_rs_uvm_reclaim_backings();
        }
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(retiring_at_shutdown) },
            status::INVALID_OBJECT_HANDLE.0
        );
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_root_reclaim_retries_checked_invalidation_on_active_engine() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_address_space_destroy, nv_rs_uvm_iface_set_page_directory, nv_rs_uvm_reclaim_backings,
            test_iface_registry, test_system_root_backings,
        };

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let (pde3, pde0) = unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            eng.active = true;
            eng.gpu_id = UvmFfiFixture::GPU_ID;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = 0x1000_0000;
            eng.vram_cursor = 0x1200_0000;
            eng.uvm_create_vas().unwrap()
        };
        let vas = fixture.create_vas(pde3, pde0);
        let mut dma = 0;
        assert_eq!(
            unsafe { nv_rs_uvm_iface_set_page_directory(vas, 0x1000_0000, 4, false, 0, &mut dma) },
            status::OK.0,
        );
        mock.with(|m| m.fail_tlb_remaining = 1);
        assert_eq!(unsafe { nv_rs_uvm_iface_address_space_destroy(vas) }, status::INVALID_STATE.0);
        assert!(unsafe { test_iface_registry() }.vas_hw_roots(vas).is_none());
        let pinned = || unsafe { (*fixture.pool).uvm_system_root_in_use(UvmFfiFixture::GPU_ID, system_root(dma)) };
        assert!(pinned());
        assert_eq!(test_system_root_backings(), 1);

        let flushes = mock.with(|m| {
            m.fail_tlb_remaining = 1;
            m.tlb_commands.len()
        });
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(mock.with(|m| m.tlb_commands.len()), flushes + 1);
        assert!(pinned());
        assert_eq!(test_system_root_backings(), 1);

        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(mock.with(|m| m.tlb_commands.len()), flushes + 2);
        assert!(!pinned());
        assert_eq!(test_system_root_backings(), 0);
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_reclaim_finishes_teardown_when_the_last_channel_retires() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_address_space_destroy, nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_device_destroy,
            nv_rs_uvm_iface_filter_live_channels, nv_rs_uvm_iface_retain_channel_pages, nv_rs_uvm_iface_session_destroy,
            nv_rs_uvm_iface_set_page_directory, nv_rs_uvm_reclaim_backings, reclaim_retired_engine_backings,
            test_iface_registry, test_system_root_backings, TEST_FREED_BRIDGE_PAGES,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        use nv_rs_core::uvm::interface_dispatch::{UvmChannelState, NV_ERR_INVALID_OBJECT_HANDLE};

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Destroy {
            AddressSpace,
            Device,
            Session,
        }

        const GPU: u32 = UvmFfiFixture::GPU_ID;
        for (destroy, retire_engine, keep_failing) in [
            (Destroy::AddressSpace, false, false),
            (Destroy::AddressSpace, false, true),
            (Destroy::AddressSpace, true, false),
            (Destroy::Device, false, true),
            (Destroy::Session, false, true),
        ] {
            let mock = MockPraminGuard::install();
            let fixture = UvmFfiFixture::new();
            let (pde3, pde0) = unsafe {
                let engine = &mut (*fixture.pool).engines[0];
                engine.active = true;
                engine.gpu_id = GPU;
                engine.pci = mock.pci();
                engine.arch_mode = EngineArchMode::VoltaGv100;
                engine.vram_floor = 0x1000_0000;
                engine.vram_cursor = 0x1200_0000;
                engine.runlist_bufs[0] = [0x4_0000, 0x6_0000];
                crate::rmapi_node::uvm_hw_create_vas(GPU).map(|(pde3, pde0, _)| (pde3, pde0)).unwrap()
            };
            let (vas, device, session) = fixture.create_vas_with_parents(pde3, pde0);
            let tsg_params = UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 };
            let tsg = unsafe { test_iface_registry() }.tsg_allocate(vas, tsg_params).unwrap();
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
            let allocate = |userd, gpfifo| {
                let (mut channel, mut runlist, mut chid, mut bar0) = (0, 0, 0, 0);
                assert_eq!(
                    unsafe {
                        nv_rs_uvm_iface_channel_allocate(
                            tsg, &params, userd, gpfifo, 0x2000, &mut channel, &mut runlist, &mut chid, &mut bar0,
                        )
                    },
                    status::OK.0,
                );
                channel
            };
            let pending = allocate(0x4000, 0x8000);
            let sibling = allocate(0x5000, 0xa000);
            let take_freed = || TEST_FREED_BRIDGE_PAGES.with_borrow_mut(core::mem::take);
            let mut dma = 0;
            assert_eq!(
                unsafe { nv_rs_uvm_iface_set_page_directory(vas, 0x1000_0000, 4, false, 0, &mut dma) },
                status::OK.0,
            );
            assert_eq!(test_system_root_backings(), 1);
            unsafe {
                let engine = &mut (*fixture.pool).engines[0];
                assert!(engine.unresolved_pd_migrations.reserve_one());
                engine.record_unresolved_pd_migration(UnresolvedPdMigration {
                    va_space: vas,
                    old: system_root(dma),
                    new: video_root(pde3),
                    copy_pde3_src: None,
                    recovery_pde3: pde3,
                    restore_new_pde3: None,
                    abandoned: false,
                });
            }
            let expected = mock.with(|m| {
                if retire_engine {
                    m.mmu_ctrl_post_trigger_val = Some(0x1_0000);
                    status::TIMEOUT
                } else {
                    m.fail_tlb_remaining = 1;
                    status::INVALID_STATE
                }
            });
            unsafe {
                match destroy {
                    Destroy::AddressSpace => assert_eq!(nv_rs_uvm_iface_address_space_destroy(vas), expected.0),
                    Destroy::Device => nv_rs_uvm_iface_device_destroy(device),
                    Destroy::Session => assert_eq!(nv_rs_uvm_iface_session_destroy(session), expected.0),
                }
            }
            let mut state = u8::MAX;
            assert_eq!(
                unsafe { nv_rs_uvm_iface_filter_live_channels(&pending, 1, &mut state) },
                status::OK.0
            );
            assert_eq!(state, UvmChannelState::Retiring as u8);
            assert_eq!(
                unsafe { nv_rs_uvm_iface_retain_channel_pages(pending, 0x4000, 0x1000, 0x8000, 0x2000) },
                status::OK.0
            );
            let iface = unsafe { test_iface_registry() };
            assert!(iface.vas_hw_roots(vas).is_some());
            assert_eq!(iface.has_channel(sibling), retire_engine);
            assert!(iface.channel_hw_info(sibling).is_none());
            assert!(iface.has_channel(pending));
            assert!(iface.channel_hw_info(pending).is_none());
            assert!(iface.channel_gpfifo_mapping(pending).is_some());
            if destroy != Destroy::AddressSpace {
                assert_eq!(iface.address_space_create(device, 0, 0x1000, false).unwrap_err(), status::INVALID_STATE);
            }
            if destroy == Destroy::Session {
                assert_eq!(iface.device_create(session, &[42; 16]), Err(status::INVALID_STATE));
            }
            assert_eq!(iface.tsg_allocate(vas, tsg_params), Err(status::INVALID_STATE));
            assert_eq!(iface.channel_allocate(tsg, params), Err(status::INVALID_STATE));
            assert_eq!(test_system_root_backings(), 1);
            assert!(!unsafe { &(*fixture.pool).engines[0] }.unresolved_pd_migrations.as_slice()[0].abandoned);

            assert!(take_freed().is_empty());
            if keep_failing {
                mock.with(|m| m.fail_tlb_remaining = 1);
                unsafe { nv_rs_uvm_reclaim_backings() };
                assert_eq!(mock.with(|m| m.fail_tlb_remaining), 0);
                let iface = unsafe { test_iface_registry() };
                assert!(iface.channel_gpfifo_mapping(pending).is_some());
                assert!(iface.vas_hw_roots(vas).is_some());
                assert!(take_freed().is_empty());
                assert_eq!(test_system_root_backings(), 1);
            }
            if retire_engine {
                mock.with(|m| m.mmu_ctrl_val = 0x1_8000);
                unsafe {
                    assert!((*fixture.pool).deactivate_gpu(GPU));
                    reclaim_retired_engine_backings();
                }
            } else {
                unsafe { nv_rs_uvm_reclaim_backings() };
                assert!(unsafe { &(*fixture.pool).engines[0] }.active);
            }
            let iface = unsafe { test_iface_registry() };
            assert!(!iface.has_channel(pending));
            assert!(!iface.has_channel(sibling));
            assert!(iface.vas_hw_roots(vas).is_none());
            assert_eq!(iface.device_hw_ids(device).is_some(), destroy == Destroy::AddressSpace);
            if destroy == Destroy::Session {
                assert_eq!(iface.device_create(session, &[42; 16]), Err(NV_ERR_INVALID_OBJECT_HANDLE));
            }
            assert!(unsafe { &(*fixture.pool).engines[0] }.unresolved_pd_migrations.is_empty());
            assert_eq!(test_system_root_backings(), 0);
            assert_eq!(take_freed(), [(0x4000, 0x1000), (0x8000, 0x2000)]);
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_native_va_space_rejects_operations_after_engine_restart() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_memory_alloc_sys,
            nv_rs_uvm_iface_set_page_directory, nv_rs_uvm_iface_unset_page_directory, test_iface_registry,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuAllocInfo, UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        const GPU: u32 = UvmFfiFixture::GPU_ID;
        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let start = || unsafe {
            let engine = &mut (*fixture.pool).engines[0];
            engine.active = true;
            engine.gpu_id = GPU;
            engine.pci = mock.pci();
            engine.arch_mode = EngineArchMode::VoltaGv100;
            engine.vram_floor = 0x1000_0000;
            engine.vram_cursor = 0x1200_0000;
            crate::rmapi_node::uvm_hw_create_vas(GPU).unwrap()
        };
        let (pde3, pde0, first_lifetime) = start();
        let vas = fixture.create_vas(pde3, pde0);
        let tsg = unsafe {
            test_iface_registry()
                .tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                .unwrap()
        };
        let check_stale = || unsafe {
            let mut alloc_info: UvmGpuAllocInfo = core::mem::zeroed();
            let mut va = u64::MAX;
            assert_eq!(
                nv_rs_uvm_iface_memory_alloc_sys(vas, 0x1000, &0x8000, 1, &mut va, &mut alloc_info, 0),
                status::INVALID_STATE.0
            );
            assert_eq!(va, 0);
            let params = UvmGpuChannelAllocParams { num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1 };
            let (mut channel, mut runlist, mut chid, mut bar0) = (u64::MAX, 0, 0, 0);
            assert_eq!(
                nv_rs_uvm_iface_channel_allocate(
                    tsg, &params, 0x4000, 0x8000, 0x2000, &mut channel, &mut runlist, &mut chid, &mut bar0,
                ),
                status::INVALID_STATE.0
            );
            assert_eq!((channel, runlist, chid, bar0), (0, 0, 0, 0));
            assert_eq!(
                crate::rmapi_node::uvm_hw_bind_ce_channel(GPU, first_lifetime, 64, pde3, 0x1_0000_0000, 1024, 0x4000),
                Err((status::INVALID_STATE, None))
            );
            let mut dma = 0;
            assert_eq!(nv_rs_uvm_iface_set_page_directory(vas, 0x9000, 4, true, 0, &mut dma), status::INVALID_STATE.0);
            assert_eq!(nv_rs_uvm_iface_unset_page_directory(vas), status::INVALID_STATE.0);
            assert_eq!(dma, 0);
        };

        assert!(unsafe { (*fixture.pool).deactivate_gpu(GPU) });
        check_stale();
        let (new_pde3, new_pde0, second_lifetime) = start();
        assert_eq!((new_pde3, new_pde0), (pde3, pde0));
        assert_ne!(first_lifetime, second_lifetime);
        let before = mock.with(|m| (m.vram.clone(), m.tlb_commands.len(), m.runlist_writes.len()));
        let cursor = unsafe { (*fixture.pool).engines[0].vram_cursor };
        check_stale();
        assert_eq!(mock.with(|m| (m.vram.clone(), m.tlb_commands.len(), m.runlist_writes.len())), before);
        assert_eq!(unsafe { (*fixture.pool).engines[0].vram_cursor }, cursor);
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_sysmem_ffi_holds_the_va_until_a_failed_map_retires() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_memory_alloc_sys, nv_rs_uvm_iface_memory_free, nv_rs_uvm_reclaim_backings,
            test_iface_registry,
        };
        use nv_rs_core::uvm::interface_abi::UvmGpuAllocInfo;
        use nv_rs_core::uvm::interface_dispatch::UVM_HW_PDE0_WINDOW_BASE;

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let (pde3, pde0) = unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            eng.active = true;
            eng.gpu_id = UvmFfiFixture::GPU_ID;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = 0x1000_0000;
            eng.vram_cursor = 0x1200_0000;
            eng.uvm_create_vas().unwrap()
        };
        let vas = fixture.create_vas(pde3, pde0);
        let alloc = || {
            let mut va = u64::MAX;
            let mut info: UvmGpuAllocInfo = unsafe { core::mem::zeroed() };
            let st = unsafe { nv_rs_uvm_iface_memory_alloc_sys(vas, 0x1000, &0x8000, 1, &mut va, &mut info, 0) };
            assert_eq!(info.h_phys_handle != 0, st == status::OK.0);
            (st, va)
        };
        let next_va = || unsafe { test_iface_registry().alloc_internal_gpu_va(UvmFfiFixture::GPU_ID, 0x1000, 0x1000) };
        assert_eq!(alloc(), (status::OK.0, UVM_HW_PDE0_WINDOW_BASE));
        assert_eq!(next_va(), Some(UVM_HW_PDE0_WINDOW_BASE + 0x1000));
        unsafe { nv_rs_uvm_iface_memory_free(vas, UVM_HW_PDE0_WINDOW_BASE) };
        assert_eq!(next_va(), Some(UVM_HW_PDE0_WINDOW_BASE));

        mock.with(|m| m.fail_tlb_after = Some(m.tlb_flushes));
        assert_eq!(alloc(), (status::INVALID_STATE.0, 0));
        assert_eq!(next_va(), Some(UVM_HW_PDE0_WINDOW_BASE + 0x1000));
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(next_va(), Some(UVM_HW_PDE0_WINDOW_BASE + 0x1000));
        for retire_engine in [false, true] {
            mock.with(|m| m.fail_tlb_after = None);
            unsafe {
                if retire_engine {
                    assert!((*fixture.pool).deactivate_gpu(UvmFfiFixture::GPU_ID));
                }
                nv_rs_uvm_reclaim_backings();
            }
            assert_eq!(next_va(), Some(UVM_HW_PDE0_WINDOW_BASE));
            if !retire_engine {
                mock.with(|m| m.fail_tlb_after = Some(m.tlb_flushes));
                assert_eq!(alloc(), (status::INVALID_STATE.0, 0));
                assert_eq!(next_va(), Some(UVM_HW_PDE0_WINDOW_BASE + 0x1000));
            }
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_bind_channel_resources_ffi_rejects_system_root_before_context_binding() {
        use crate::uvm_interface_ffi::{nv_rs_uvm_iface_bind_channel_resources, test_iface_registry};
        use nv_rs_core::uvm::interface_dispatch::NV_ERR_NOT_SUPPORTED;

        use nv_rs_core::rmapi::{
            channel::NoEngine,
            gpu::Bound,
            memory::NoOs,
            server::{Caller, ObjectRef, Objects, Scope},
        };

        let fixture = UvmFfiFixture::new();
        let rm = crate::rmapi_node::test_rmapi_node();
        let node = unsafe { &mut *rm.node };
        UvmFfiFixture::add_rm_gpu(node);
        let (client, dev) = (1, 2);
        {
            let mut bound = Bound {
                classes: &mut node.classes, gpus: &mut node.gpus,
                os: &mut NoOs, engine: &mut NoEngine, nested: &mut [],
            };
            let caller = Caller { owner: 1, pid: 0, admin: true, gpu_access: 1, pinned: false };
            let scope = Scope { caller: &caller, owner_of: &|_| Some(1), isolation_of: &|_| Some(1), internal: &|_, _| None };
            let object = ObjectRef { client, handle: dev, parent: client, class: 0x80, internal_class: 0x80 };
            assert_eq!(bound.construct(&object, nv_rs_core::resources::lookup(0x80).unwrap(), &mut [0; 0x38], &scope), status::OK);
        }
        let owner = UvmFfiFixture::bridge_client(node, client, &[(client, dev, 0x80)]);
        let vas = fixture.create_vas(0x2000_0000, 0x2000_1000);
        let channel = unsafe {
            let reg = test_iface_registry();
            reg.set_page_directory(vas, 0x1000_0000, 4, false, 0).unwrap();
            reg.retain_channel(vas, client, dev, owner).unwrap()
        };

        assert_eq!(
            unsafe { nv_rs_uvm_iface_bind_channel_resources(channel, &1, &0x4000, 1) },
            NV_ERR_NOT_SUPPORTED.0
        );
        // A handle stored by a caller the server does not let share the object is refused first.
        let stranger = unsafe {
            test_iface_registry()
                .retain_channel(vas, client, dev, nv_rs_core::uvm::interface_dispatch::BridgeOwner::default())
                .unwrap()
        };
        assert_eq!(
            unsafe { nv_rs_uvm_iface_bind_channel_resources(stranger, &1, &0x4000, 1) },
            status::INSUFFICIENT_PERMISSIONS.0
        );
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_bind_channel_resources_propagates_global_ctx_map_failure_and_rolls_back() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_bind_channel_resources, nv_rs_uvm_iface_release_channel,
            test_iface_registry,
        };
        use nv_rs_core::rmapi::{
            channel,
            gpu::Bound,
            memory::{self, NoOs},
            server::{Caller, ObjectRef, Objects, Scope},
        };

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let rm = crate::rmapi_node::test_rmapi_node();
        let node = unsafe { &mut *rm.node };
        let gpu_id = UvmFfiFixture::GPU_ID;
        UvmFfiFixture::add_rm_gpu(node);

        let (client, dev, vas, group, share, ch, userd) = (1u32, 2u32, 3u32, 5u32, 6u32, 7u32, 8u32);
        let (pde3, pde0, bundle_phys, pagepool_phys, inst) = unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
            eng.active = true;
            eng.gpu_id = gpu_id;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.num_channels = 4096;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;
            let (pde3, pde0) = eng.uvm_create_vas().unwrap();
            let bundle_phys = eng
                .alloc_vram(u64::from(GOLDEN_BUNDLE_CB_SIZE), 0x1000)
                .unwrap();
            let pagepool_phys = eng.alloc_vram(GOLDEN_PAGEPOOL_SIZE, 0x1000).unwrap();
            eng.bundle_cb_phys = bundle_phys;
            eng.pagepool_phys = pagepool_phys;
            eng.attrib_cb_phys = 0;

            let userd_address = eng.alloc_vram(0x1000, 0x1000).unwrap();
            node.classes
                .memory
                .insert(memory::Object {
                    client,
                    handle: userd,
                    gpu: gpu_id,
                    size: 0x1000,
                    p2p: 0,
                    device_read_only: false,
                    duped: false,
                    backing: memory::Backing::Video {
                        offset: userd_address,
                        bytes: 0x1000,
                        page: 0x1000,
                        pte_kind: 0,
                        scatter_id: 0,
                    },
                })
                .unwrap();
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut NoOs,
                engine: eng,
                nested: &mut [],
            };
            let caller = Caller {
                owner: 1,
                pid: 0,
                admin: true,
                gpu_access: 1,
                pinned: false,
            };
            let scope = Scope {
                caller: &caller,
                owner_of: &|_| Some(1),
                isolation_of: &|_| Some(1),
                internal: &|_, class| Some(0x100 + class),
            };
            let mut construct = |parent, handle, class, params: &mut [u8]| {
                let object = ObjectRef {
                    client,
                    handle,
                    parent,
                    class,
                    internal_class: class,
                };
                assert_eq!(
                    bound.construct(
                        &object,
                        nv_rs_core::resources::lookup(class).unwrap(),
                        params,
                        &scope,
                    ),
                    status::OK
                );
            };
            construct(client, dev, 0x80, &mut [0; 0x38]);
            construct(dev, vas, 0x90f1, &mut [0; 0x38]);
            let mut group_params = [0; channel::GROUP_PARAMS];
            group_params[12..16].copy_from_slice(&1u32.to_le_bytes());
            construct(dev, group, channel::CLASS_GROUP, &mut group_params);
            let mut share_params = [0; channel::SHARE_PARAMS];
            share_params[..4].copy_from_slice(&vas.to_le_bytes());
            construct(group, share, channel::CLASS_SHARE, &mut share_params);
            let mut channel_params = [0; channel::CHANNEL_PARAMS];
            channel_params[8..16].copy_from_slice(&0x20_0000u64.to_le_bytes());
            channel_params[0x10..0x14].copy_from_slice(&1024u32.to_le_bytes());
            channel_params[0x18..0x1c].copy_from_slice(&share.to_le_bytes());
            channel_params[0x20..0x24].copy_from_slice(&userd.to_le_bytes());
            construct(group, ch, channel::CLASS_CHANNEL, &mut channel_params);
            let inst = node
                .classes
                .channels
                .channel(client, ch)
                .unwrap()
                .instance
                .address;
            (pde3, pde0, bundle_phys, pagepool_phys, inst)
        };
        let owner = UvmFfiFixture::bridge_client(
            node,
            client,
            &[
                (client, dev, 0x80),
                (dev, vas, 0x90f1),
                (dev, group, channel::CLASS_GROUP),
                (group, share, channel::CLASS_SHARE),
                (group, ch, channel::CLASS_CHANNEL),
            ],
        );
        let uvm_vas = fixture.create_vas(pde3, pde0);
        let retained = unsafe { test_iface_registry().retain_channel(uvm_vas, client, ch, owner).unwrap() };

        let floor = unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            assert!(eng.free_pt_4k.is_empty());
            let floor = eng.vram_floor;
            eng.vram_floor = eng.vram_cursor - 0x1000;
            floor
        };
        assert_eq!(
            unsafe { nv_rs_uvm_iface_bind_channel_resources(retained, &0, &0x40_0000, 1) },
            status::NO_MEMORY.0
        );
        unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            eng.vram_floor = floor;
            assert!(!node.classes.channels.channel(client, ch).unwrap().context_bound);
            for va in [GOLDEN_BUNDLE_CB_VA, GOLDEN_PAGEPOOL_VA] {
                assert_eq!(eng.walk_v2_pte4k_checked(pde3, va), Ok(None));
            }
        }

        let mut tlb_before = mock.with(|m| m.tlb_flushes);
        mock.with(|m| m.fail_tlb_after = Some(tlb_before));
        assert_eq!(
            unsafe { nv_rs_uvm_iface_bind_channel_resources(retained, &0, &0x40_0000, 1) },
            status::INVALID_STATE.0
        );
        unsafe {
            assert!(!node.classes.channels.channel(client, ch).unwrap().context_bound);
            assert_eq!(mock.with(|p| p.read64(inst + 0x210)), 0);
            let eng = &(*fixture.pool).engines[0];
            assert!(eng.pending_unmap_invalidation);
            assert!(!eng.unresolved_pt_detaches.is_empty());
            for va in [GOLDEN_BUNDLE_CB_VA, GOLDEN_PAGEPOOL_VA] {
                let leaf = eng.walk_v2_pte4k_checked(pde3, va).unwrap().unwrap();
                assert_eq!(mock.with(|m| m.read64(leaf + ((va >> 12) & 0x1ff) * 8)), 0);
            }
        }

        // After recovery, binding succeeds, retires the quarantine, promotes context, and maps both buffers.
        mock.with(|m| m.fail_tlb_after = None);
        tlb_before = mock.with(|m| m.tlb_flushes);
        assert_eq!(
            unsafe { nv_rs_uvm_iface_bind_channel_resources(retained, &0, &0x40_0000, 1) },
            status::OK.0
        );
        assert!(mock.with(|m| m.tlb_flushes) > tlb_before);
        unsafe {
            assert!(node.classes.channels.channel(client, ch).unwrap().context_bound);
            assert_eq!(mock.with(|p| p.read64(inst + 0x210)), 0x40_0004);
            let eng = &(*fixture.pool).engines[0];
            let b_leaf = eng.walk_v2_pte4k_checked(pde3, GOLDEN_BUNDLE_CB_VA).unwrap().unwrap();
            let b_pte = mock.with(|m| m.read64(b_leaf + ((GOLDEN_BUNDLE_CB_VA >> 12) & 0x1ff) * 8));
            assert_eq!((b_pte >> 8) << 12, bundle_phys);
            let p_leaf = eng.walk_v2_pte4k_checked(pde3, GOLDEN_PAGEPOOL_VA).unwrap().unwrap();
            let p_pte = mock.with(|m| m.read64(p_leaf + ((GOLDEN_PAGEPOOL_VA >> 12) & 0x1ff) * 8));
            assert_eq!((p_pte >> 8) << 12, pagepool_phys);
            assert_eq!(nv_rs_uvm_iface_release_channel(retained), status::OK.0);
            node.classes
                .channels
                .channel_free(&mut (*fixture.pool).engines[0], client, ch);
        }
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn owned_sysmem_reclaim_queues_delayed_retry_on_active_engine_unmap_failure() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_memory_alloc_sys, nv_rs_uvm_iface_memory_free,
            nv_rs_uvm_reclaim_backings, TEST_FREED_OWNED_SYSMEM, TEST_RETIREMENT_RETRY_COUNT,
        };
        use nv_rs_core::uvm::interface_abi::UvmGpuAllocInfo;

        unsafe extern "C" {
            fn nv_rs_uvm_kvzalloc(bytes: usize) -> *mut c_void;
        }

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let (pde3, pde0) = unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
            eng.active = true;
            eng.gpu_id = UvmFfiFixture::GPU_ID;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;
            eng.uvm_create_vas().unwrap()
        };
        let vas = fixture.create_vas(pde3, pde0);
        let cpu_ptr = unsafe { nv_rs_uvm_kvzalloc(4096) } as usize;
        assert_ne!(cpu_ptr, 0);
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let page = 0x20_0000u64;
        let mut va = 0u64;
        assert_eq!(
            unsafe { nv_rs_uvm_iface_memory_alloc_sys(vas, 4096, &page, 1, &mut va, &mut info, cpu_ptr) },
            status::OK.0
        );

        TEST_FREED_OWNED_SYSMEM.with_borrow_mut(|v| v.clear());
        TEST_RETIREMENT_RETRY_COUNT.with(|c| c.set(0));
        mock.with(|m| m.fail_tlb_flush = true);
        unsafe { nv_rs_uvm_iface_memory_free(vas, va) };
        assert!(TEST_FREED_OWNED_SYSMEM.with_borrow(|v| v.is_empty()));

        // Worker pass fails on the matching active engine: backing stays pinned and delayed retry is queued.
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(TEST_FREED_OWNED_SYSMEM.with_borrow(|v| v.is_empty()));
        assert_eq!(TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()), 1);

        // Once unmap succeeds, backing is freed and no further delayed retry is queued.
        mock.with(|m| m.fail_tlb_flush = false);
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(TEST_FREED_OWNED_SYSMEM.with_borrow(|v| v.clone()), [cpu_ptr]);
        assert_eq!(TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()), 1);
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn deferred_parent_finalization_retries_failed_access_bits_free_only_for_owning_session() {
        use crate::gsp_bringup::{
            set_test_access_bits_session, take_test_access_bits_calls, TestAccessBitsSessionState,
        };
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_channel_allocate, nv_rs_uvm_iface_session_destroy,
            nv_rs_uvm_reclaim_backings, test_iface_registry, TEST_RETIREMENT_RETRY_COUNT,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let (pde3, pde0) = unsafe {
            let eng = &mut (*fixture.pool).engines[0];
            eng.active = true;
            eng.gpu_id = UvmFfiFixture::GPU_ID;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = 0x1000_0000;
            eng.vram_cursor = 0x1200_0000;
            eng.runlist_bufs[0] = [0x4_0000, 0x6_0000];
            eng.uvm_create_vas().unwrap()
        };

        // Case 1: Deferred parent finalization retries failed GSP free while owning session is active,
        // then discards the retry record upon success.
        let (vas1, dev1, sess1) = fixture.create_vas_with_parents(pde3, pde0);
        let ab1 = unsafe {
            let reg = test_iface_registry();
            let h = reg.access_bits_buf_alloc(dev1).unwrap();
            assert!(reg.access_bits_buf_set_gsp_backed(dev1, h, 101));
            let tsg = reg
                .tsg_allocate(vas1, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                .unwrap();
            let params = UvmGpuChannelAllocParams {
                num_gp_fifo_entries: 1024,
                gp_fifo_loc: 1,
                gp_put_loc: 1,
            };
            let (mut ch, mut rl, mut chid, mut bar0) = (0, 0, 0, 0);
            assert_eq!(
                nv_rs_uvm_iface_channel_allocate(
                    tsg, &params, 0x8000, 0x9000, 0x2000, &mut ch, &mut rl, &mut chid, &mut bar0,
                ),
                status::OK.0
            );
            h as u32
        };

        set_test_access_bits_session(Some(TestAccessBitsSessionState {
            gpu_id: UvmFfiFixture::GPU_ID,
            session_gen: 101,
            handle: ab1,
            free_status: status::TIMEOUT,
            calls: Vec::new(),
        }));
        TEST_RETIREMENT_RETRY_COUNT.with(|c| c.set(0));
        mock.with(|m| m.tsg_preempt_read = Err(status::INVALID_STATE));
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(sess1) },
            status::INVALID_STATE.0
        );
        mock.with(|m| m.tsg_preempt_read = Ok(0));
        TEST_RETIREMENT_RETRY_COUNT.with(|c| c.set(0));
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(take_test_access_bits_calls(), [(UvmFfiFixture::GPU_ID, 101, ab1)]);
        assert_eq!(TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()), 1);

        // Retry with same session succeeding discards the record.
        set_test_access_bits_session(Some(TestAccessBitsSessionState {
            gpu_id: UvmFfiFixture::GPU_ID,
            session_gen: 101,
            handle: ab1,
            free_status: status::OK,
            calls: Vec::new(),
        }));
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(take_test_access_bits_calls(), [(UvmFfiFixture::GPU_ID, 101, ab1)]);
        assert_eq!(TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()), 1);
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(take_test_access_bits_calls().is_empty());

        // Case 2: If the owning session retires and a replacement session starts on the same GPU,
        // the pending free record is discarded and NEVER replayed against the replacement session.
        let (vas2, dev2, sess2) = fixture.create_vas_with_parents(pde3, pde0);
        let ab2 = unsafe {
            let reg = test_iface_registry();
            let h = reg.access_bits_buf_alloc(dev2).unwrap();
            assert!(reg.access_bits_buf_set_gsp_backed(dev2, h, 202));
            let tsg = reg
                .tsg_allocate(vas2, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 })
                .unwrap();
            let params = UvmGpuChannelAllocParams {
                num_gp_fifo_entries: 1024,
                gp_fifo_loc: 1,
                gp_put_loc: 1,
            };
            let (mut ch, mut rl, mut chid, mut bar0) = (0, 0, 0, 0);
            assert_eq!(
                nv_rs_uvm_iface_channel_allocate(
                    tsg, &params, 0xc000, 0xd000, 0x2000, &mut ch, &mut rl, &mut chid, &mut bar0,
                ),
                status::OK.0
            );
            h as u32
        };

        set_test_access_bits_session(Some(TestAccessBitsSessionState {
            gpu_id: UvmFfiFixture::GPU_ID,
            session_gen: 202,
            handle: ab2,
            free_status: status::TIMEOUT,
            calls: Vec::new(),
        }));
        mock.with(|m| m.tsg_preempt_read = Err(status::INVALID_STATE));
        assert_eq!(
            unsafe { nv_rs_uvm_iface_session_destroy(sess2) },
            status::INVALID_STATE.0
        );
        mock.with(|m| m.tsg_preempt_read = Ok(0));
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert_eq!(take_test_access_bits_calls(), [(UvmFfiFixture::GPU_ID, 202, ab2)]);

        set_test_access_bits_session(Some(TestAccessBitsSessionState {
            gpu_id: UvmFfiFixture::GPU_ID,
            session_gen: 203,
            handle: ab2,
            free_status: status::OK,
            calls: Vec::new(),
        }));
        unsafe { nv_rs_uvm_reclaim_backings() };
        assert!(take_test_access_bits_calls().is_empty());
        set_test_access_bits_session(None);
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn uvm_page_directory_ffi_recovers_unset_and_preserves_rm_branch() {
        use crate::uvm_interface_ffi::{
            nv_rs_uvm_iface_memory_alloc_fb, nv_rs_uvm_iface_memory_alloc_sys,
            nv_rs_uvm_iface_memory_cpu_map, nv_rs_uvm_iface_memory_free,
            nv_rs_uvm_iface_set_page_directory, nv_rs_uvm_iface_unset_page_directory,
            test_iface_registry, test_system_root_backings, test_system_root_dma,
        };
        use nv_rs_core::uvm::interface_abi::{UvmGpuAllocInfo, UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};
        use nv_rs_core::uvm::interface_dispatch::{NV_ERR_INVALID_OBJECT_HANDLE, NV_ERR_NOT_SUPPORTED};

        const GPU_ID: u32 = UvmFfiFixture::GPU_ID;
        const PAGES: [u64; 1] = [0x1000];
        const EXPECTED_ALLOC_VA: u64 = 0x1_0000_0000;

        let mock = MockPraminGuard::install();
        let fixture = UvmFfiFixture::new();
        let pool = fixture.pool;
        let (default, target, inst, pde0) = unsafe {
            let eng = &mut (*pool).engines[0];
            let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
            eng.active = true;
            eng.gpu_id = GPU_ID;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;
            let (default, pde0) = eng.uvm_create_vas().unwrap();
            let target = eng.alloc_vram(0x1000, 0x1000).unwrap();
            let inst   = eng.alloc_vram(0x1000, 0x1000).unwrap();
            eng.pramin_write64(inst + 0x200, default | 0xc00);
            eng.pramin_write64(inst + 0x2a0, default | 0xc00);
            for slot in 0..4 {
                eng.pramin_write64(target + slot * 8, 0x3456_7802 + slot * 0x100);
            }
            (default, target, inst, pde0)
        };
        let vas = fixture.create_vas(default, pde0);
        let channel = unsafe {
            let reg = test_iface_registry();
            let tsg = reg.tsg_allocate(vas, UvmGpuTsgAllocParams { engine_type: 1, engine_index: 0 }).unwrap();
            let channel = reg.channel_allocate(tsg, UvmGpuChannelAllocParams {
                num_gp_fifo_entries: 1024, gp_fifo_loc: 1, gp_put_loc: 1,
            }).unwrap();
            reg.channel_set_hw(channel, GPU_ID, 0, 1, inst, 0x2000).unwrap();
            channel
        };

        let set = |phys, vidmem| {
            let mut dma = 0;
            let result = unsafe { nv_rs_uvm_iface_set_page_directory(vas, phys, 4, vidmem, 0, &mut dma) };
            let expected = if vidmem { phys } else { test_system_root_dma(phys) };
            assert_eq!(dma, if result == status::OK.0 { expected } else { 0 });
            NvStatus(result)
        };
        let unset = || NvStatus(unsafe { nv_rs_uvm_iface_unset_page_directory(vas) });
        let active = || unsafe { test_iface_registry().vas_hw_roots(vas).unwrap().2 };
        let default_slot = mock.with(|m| m.read64(default));

        mock.with(|m| {
            m.fail_tlb_remaining = 1;
            m.fail_write_phys = Some(inst + 0x200);
            m.skip_fail_write_hits = 2;
        });
        assert_eq!(set(target, true), status::INVALID_STATE);
        assert_eq!(active(), video_root(default));
        assert_eq!(mock.with(|m| m.read64(inst + 0x200)), target | 0xc00);

        unsafe { (*pool).engines[0].active = false };
        assert_eq!(unset(), status::INVALID_STATE);
        unsafe { (*pool).engines[0].active = true };
        mock.with(|m| {
            m.fail_write_phys = None;
            m.fail_tlb_remaining = 1;
        });
        assert_eq!(unset(), status::INVALID_STATE);
        assert_eq!(active(), video_root(default));
        assert_eq!(unset(), status::OK);
        mock.with(|m| {
            assert_eq!(m.read64(inst + 0x200), default | 0xc00);
            assert_eq!(m.read64(inst + 0x2a0), default | 0xc00);
            assert_eq!(m.read64(target), 0x3456_7802);
        });
        let commands = mock.with(|m| m.tlb_commands.len());
        assert_eq!(unset(), status::OK);
        assert_eq!(mock.with(|m| m.tlb_commands.len()), commands);

        let sysmem_phys = 0x1000_0000;
        let sysmem = system_root(test_system_root_dma(sysmem_phys));
        mock.with(|m| {
            m.fail_tlb_remaining = 1;
            m.fail_write_phys = Some(inst + 0x200);
            m.skip_fail_write_hits = 2;
        });
        assert_eq!(set(sysmem_phys, false), status::INVALID_STATE);
        assert_eq!(active(), video_root(default));
        assert_eq!(test_system_root_backings(), 1);
        assert_eq!(mock.with(|m| m.read64(inst + 0x200)), inst_pdb_value(sysmem));
        mock.with(|m| m.fail_write_phys = None);
        assert_eq!(unset(), status::OK);
        assert_eq!(test_system_root_backings(), 0);

        assert_eq!(set(sysmem_phys, false), status::OK);
        assert_eq!(active(), sysmem);
        assert_eq!(test_system_root_backings(), 1);
        mock.with(|m| m.fail_tlb_remaining = 1);
        assert_eq!(unset(), status::INVALID_STATE);
        assert_eq!(test_system_root_backings(), 1);
        let mut va = 0;
        let mut info: UvmGpuAllocInfo = unsafe { core::mem::zeroed() };
        assert_eq!(unsafe {
            nv_rs_uvm_iface_memory_alloc_sys(vas, 0x1000, PAGES.as_ptr(), 1, &mut va, &mut info, 0)
        }, NV_ERR_NOT_SUPPORTED.0);
        assert_eq!(unsafe {
            nv_rs_uvm_iface_memory_alloc_sys(vas, 0, PAGES.as_ptr(), 1, &mut va, &mut info, 0)
        }, status::INVALID_ARGUMENT.0);
        assert_eq!(va, 0);
        assert_eq!(info.h_phys_handle, 0);
        let mut cpu = 0;
        assert_eq!(unsafe { nv_rs_uvm_iface_memory_cpu_map(vas, EXPECTED_ALLOC_VA, 0x1000, &mut cpu) },
            NV_ERR_INVALID_OBJECT_HANDLE.0);

        assert_eq!(set(target, true), status::OK);
        assert_eq!(active(), video_root(target));
        assert_eq!(test_system_root_backings(), 0);
        mock.with(|m| {
            assert_eq!(m.read64(target), default_slot);
            for slot in 1..4 {
                assert_eq!(m.read64(target + slot * 8), 0x3456_7802 + slot * 0x100);
            }
            assert_eq!(m.read64(inst + 0x200), target | 0xc00);
            assert_eq!(m.read64(inst + 0x2a0), target | 0xc00);
        });
        unsafe { (*pool).engines[0].pramin_write64(target, 0x4567_8902) };
        assert_eq!(unset(), status::OK);
        assert_eq!(active(), video_root(default));
        mock.with(|m| {
            assert_eq!(m.read64(default), default_slot);
            assert_eq!(m.read64(target), 0x4567_8902);
            assert_eq!(m.read64(inst + 0x200), default | 0xc00);
            assert_eq!(m.read64(inst + 0x2a0), default | 0xc00);
        });

        info.b_contiguous_phys_alloc = 1;
        assert_eq!(unsafe { nv_rs_uvm_iface_memory_alloc_fb(vas, 0x2000, &mut va, &mut info) }, status::OK.0);
        let original_offset = info.gpu_phys_offset;
        assert_eq!(set(original_offset + 0x1000, true), status::OK);
        unsafe { nv_rs_uvm_iface_memory_free(vas, va) };
        assert_eq!(unsafe { nv_rs_uvm_iface_memory_cpu_map(vas, va, 0x2000, &mut cpu) },
            NV_ERR_INVALID_OBJECT_HANDLE.0);

        let mut gap = info;
        gap.b_contiguous_phys_alloc = 0;
        unsafe { test_iface_registry().memory_alloc_sys(vas, (1 << 32) - 0x2000, &mut gap).unwrap() };
        assert_eq!(unsafe { nv_rs_uvm_iface_memory_alloc_fb(vas, 0x2000, &mut va, &mut info) }, status::OK.0);
        assert_eq!(info.gpu_phys_offset, original_offset + 0x2000);
        unsafe { nv_rs_uvm_iface_memory_free(vas, va) };

        assert_eq!(unset(), status::OK);
        assert!(!unsafe { test_iface_registry().reclaim_pending_fb_frees(|_, _| true) });

        unsafe { test_iface_registry().memory_alloc_sys(vas, (1 << 32) - 0x4000, &mut gap).unwrap() };
        assert_eq!(unsafe { nv_rs_uvm_iface_memory_alloc_fb(vas, 0x2000, &mut va, &mut info) }, status::OK.0);
        assert_eq!(info.gpu_phys_offset, original_offset);
        assert_eq!(set(original_offset + 0x1000, true), status::OK);
        mock.with(|m| m.fail_tlb_flush = true);
        assert!(!unsafe { (*pool).deactivate_gpu(GPU_ID) });
        assert_eq!(unset(), status::INVALID_STATE);
        unsafe { nv_rs_uvm_iface_memory_free(vas, va) };
        unsafe {
            let reg = test_iface_registry();
            assert_eq!(reg.channel_destroy(channel), status::OK);
            assert_eq!(reg.address_space_destroy(vas), status::OK);
            assert!(reg.reclaim_pending_fb_frees(|_, _| true));
            assert_eq!(reg.memory_cpu_map(vas, va, 0x2000), Err(NV_ERR_INVALID_OBJECT_HANDLE));
        }
    }

    #[test]
    fn uvm_set_page_directory_migrates_more_than_32_channels() {
        use nv_rs_core::uvm::interface_abi::{UvmGpuChannelAllocParams, UvmGpuTsgAllocParams};
        use crate::uvm_interface_ffi::new_iface_registry;
        use nv_rs_core::uvm::interface_dispatch::UvmGpuDescriptor;

        const COUNT: usize = 40;
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        let old = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let new = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let mut reg = new_iface_registry();
        let uuid = [0x42u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(dev, 0, 1u64 << 49, false)
            .unwrap();
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 1024,
            gp_fifo_loc: 1,
            gp_put_loc: 1,
        };
        let mut expected_insts = [0u64; COUNT];
        for slot in expected_insts.iter_mut() {
            let inst = eng.alloc_vram(0x1000, 0x1000).unwrap();
            *slot = inst;
            let ch = reg.channel_allocate(tsg, ch_params).unwrap();
            reg.channel_set_hw(ch, 1, 0, 1, inst, 0x2000).unwrap();
        }
        // Exercise the production `UVM_INST_SCRATCH_LEN` collector directly so shrinking its
        // capacity below 40 fails this test.
        let mut scratch = [0u64; crate::uvm_interface_ffi::UVM_INST_SCRATCH_LEN];
        let collected = crate::uvm_interface_ffi::collect_vas_channel_insts_into_scratch(
            &reg,
            vas,
            &mut scratch,
        );
        assert_eq!(collected.len(), COUNT);

        assert_eq!(
            eng.uvm_set_page_directory(vas, video_root(old), video_root(new), Some(old), old, collected),
            status::OK
        );
        let expected_pdb = u64::from(((new as u32) & !0xfff) | 0xc00) | ((new >> 32) << 32);
        for &inst in &expected_insts {
            assert_eq!(mock.with(|m| m.read64(inst + 0x200)), expected_pdb);
            assert_eq!(mock.with(|m| m.read64(inst + 0x2a0)), expected_pdb);
        }
        eng.clear_and_free();
    }

    #[test]
    fn extend_bar1_identity_map_withholds_extent_and_tracks_range_on_write_failure() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x1_0000_0000);
        for fail_pde1_link in [false, true] {
            mock.with(|m| *m = MockPramin::new());
            let mut eng = LiveEngine::new();
            eng.active = true;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.bar1_identity_base = 0x20_0000;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;

            let bar1_inst = eng.alloc_vram(0x1000, 0x1000).unwrap();
            let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
            let pde2 = eng.alloc_vram(0x1000, 0x1000).unwrap();
            let pde1 = eng.alloc_vram(0x1000, 0x1000).unwrap();
            let pde1_slot4 = pde1 + 4 * 8;
            let pde1_slot5 = pde1 + 5 * 8;
            let next_pde0 = (eng.vram_cursor - 0x1000) & !0xfff;
            mock.with(|m| {
                m.bar1_bytes = Some(0x1_0000_0000);
                m.bar1_block = 0x8000_0000 | ((bar1_inst >> 12) as u32);
            });
            eng.pramin_write64(bar1_inst + 0x200, pde3);
            eng.pramin_write64(pde3, ((pde2 >> 12) << 8) | 0x2);
            eng.pramin_write64(pde2, ((pde1 >> 12) << 8) | 0x2);
            eng.pramin_write64(pde1_slot4, nv_rs_core::mmu::bar2_setup::SPARSE_PTE);
            eng.pramin_write64(pde1_slot5, nv_rs_core::mmu::bar2_setup::SPARSE_PTE);

            mock.with(|m| {
                if fail_pde1_link {
                    // Fail the PDE1 link write after the low half stores (`may_have_stored == true`).
                    m.fail_write_phys = Some(pde1_slot4);
                    m.skip_fail_write_hits = 1;
                } else {
                    // Fail a PDE0 entry write before touching `pde1_slot4`.
                    m.fail_write_phys = Some(next_pde0 + 16);
                    m.skip_fail_write_hits = 2; // both halves of the zeroed entry
                }
            });
            eng.extend_bar1_identity_map(0x1_0000_0000);
            let phys = (4 << 29) - eng.bar1_identity_base;
            let expected = nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 0, 0, false, false);
            assert_eq!(mock.with(|m| m.read64(next_pde0)), expected);
            assert_eq!(mock.with(|m| m.read64(next_pde0 + 8)), 0);


            // Never publish `bar1_ext_bytes` when a PDE0/PDE1 write failed.
            assert_eq!(eng.bar1_ext_bytes, 0);
            assert_eq!(eng.bar1_ext_pdb, pde3);
            assert_eq!(eng.bar1_ext_pde1, pde1);
            if fail_pde1_link {
                // `pde1_slot4` may have stored: `bar1_ext_dir_end` must include directory 4 so
                // `restore_bar1_extended_pde1` clears it back to `SPARSE_PTE`.
                assert_eq!(eng.bar1_ext_dir_end, 5);
            } else {
                // Failed in PDE0 before touching `pde1_slot4`: slot 4 stayed sparse.
                assert_eq!(eng.bar1_ext_dir_end, 4);
                assert_eq!(
                    mock.with(|m| m.read64(pde1_slot4)),
                    nv_rs_core::mmu::bar2_setup::SPARSE_PTE
                );
            }

            mock.with(|m| {
                m.fail_write_phys = None;
                m.skip_fail_write_hits = 0;
            });
            assert_eq!(eng.restore_bar1_extended_pde1(), Ok(()));
            assert_eq!(
                mock.with(|m| m.read64(pde1_slot4)),
                nv_rs_core::mmu::bar2_setup::SPARSE_PTE
            );
            assert_eq!(eng.bar1_ext_dir_end, 0);
            eng.clear_and_free();
        }
    }

    #[test]
    fn gv100_bar1_flush_requires_both_low_bits_clear() {
        let mock = MockPraminGuard::install();
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.bar1_ext_pdb = 0x1000_1000;
        eng.bar1_ext_pde1 = 0x1000_0000;
        eng.bar1_ext_dir_end = 5;
        eng.bar1_ext_bytes = 0x8000_0000;

        // `0x2` (bit 0 clear, bit 1 set) keeps GV100 BAR1 flushes pending, while preserving
        // `flush_bus_checked()`'s bit-0 contract for other callers.
        mock.with(|m| m.bus_flush_readback = 0x2);
        assert_eq!(eng.flush_bus_checked(), Ok(()));
        assert_eq!(
            eng.invalidate_gv100_bar1(eng.bar1_ext_pdb),
            Err(status::TIMEOUT)
        );

        // Pre-invalidation flush clears (`0x0`), but final flush stays at `0x2`:
        // `restore_bar1_extended_pde1` must fail with `TIMEOUT` and retain extension state.
        mock.with(|m| {
            m.bus_flushes = 0;
            m.bus_flush_readback = 0x0;
            m.bus_flush_readback_after_first = Some(0x2);
        });
        assert_eq!(eng.restore_bar1_extended_pde1(), Err(status::TIMEOUT));
        assert_eq!(eng.bar1_ext_dir_end, 5);
        assert_eq!(eng.bar1_ext_pdb, 0x1000_1000);

        // Once bit 1 clears (`0x2` -> `0x0`), `invalidate_gv100_bar1` and
        // `restore_bar1_extended_pde1` complete with `Ok(())`.
        mock.with(|m| {
            m.bus_flushes = 0;
            m.bus_flush_readback = 0x0;
            m.bus_flush_readback_after_first = None;
            m.bus_flush_pending_reads = 2;
        });
        assert_eq!(eng.invalidate_gv100_bar1(eng.bar1_ext_pdb), Ok(()));
        assert_eq!(mock.with(|m| m.bus_flush_pending_reads), 0);
        assert_eq!(eng.restore_bar1_extended_pde1(), Ok(()));
        assert_eq!(eng.bar1_ext_dir_end, 0);
        assert_eq!(eng.bar1_ext_bytes, 0);
        eng.clear_and_free();
    }

    #[test]
    fn gv100_bar1_restore_failure_retains_range_and_blocks_slot_reuse() {
        let mock = MockPraminGuard::install();
        let gp100 = legacy_hal::chip::profile_for_chip(ChipId::Gp100);
        for fail_write in [true, false] {
            let mut pool = LiveEnginePool::new();
            let eng = &mut pool.engines[0];
            eng.active = true;
            eng.gpu_id = 7;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.bar1_ext_pdb = 0x1000_1000;
            eng.bar1_ext_pde1 = 0x1000_0000;
            eng.bar1_ext_dir_end = 5;
            eng.bar1_ext_bytes = 0x8000_0000;
            let pde1_slot = eng.bar1_ext_pde1 + 4 * 8;
            mock.with(|m| {
                m.fail_write_phys = fail_write.then_some(pde1_slot);
                m.fail_bus_flush_after = (!fail_write).then_some(m.bus_flushes);
            });

            assert!(!pool.deactivate_gpu(7));
            let eng = &pool.engines[0];
            assert!(eng.pt_quiescence_unconfirmed());
            assert_eq!(eng.bar1_ext_pde1 + 4 * 8, pde1_slot);
            assert_eq!(eng.bar1_ext_pdb, 0x1000_1000);
            assert_eq!(eng.bar1_ext_dir_end, 5);
            assert_eq!(eng.bar1_ext_bytes, 0x8000_0000);
            assert_eq!(
                pool.activate_legacy(7, mock.pci(), gp100, 0x1000, 0x1_0000_0000, false),
                Err(-16)
            );
        }
        mock.with(|m| {
            m.fail_write_phys = None;
            m.fail_bus_flush_after = None;
        });
    }

    #[test]
    fn scheduler_restore_failure_retains_runlists_and_dma_retirement() {
        let mock = MockPraminGuard::install();
        let gpu = 7;
        let runlist = 1 << 3;
        for (fail_read, fail_write) in [(true, false), (false, true), (false, false)] {
            let mut pool = LiveEnginePool::new();
            let eng = &mut pool.engines[0];
            eng.active = true;
            eng.gpu_id = gpu;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.used_runlists = runlist;
            mock.with(|m| {
                m.sched_disabled = 0;
                m.fail_sched_restore_read = fail_read;
                m.fail_sched_restore_write = fail_write;
            });
            let failed = fail_read || fail_write;
            assert_eq!(pool.deactivate_gpu(gpu), !failed);
            assert_eq!(
                pool.engines[0].used_runlists,
                if failed { runlist } else { 0 }
            );
            assert_eq!(pool.pt_quiescence_unconfirmed(gpu), failed);
            assert_eq!(pool.space_active(gpu, 0x1000, 1), failed);
            assert_eq!(pool.space_active(gpu, 0, 0), failed);
            let expected = if failed {
                status::INVALID_STATE
            } else {
                status::NOT_SUPPORTED
            };
            assert_eq!(
                pool.unmap_space_checked(gpu, 0x1000, 1, 0, 0x1000, false),
                expected
            );
            assert_eq!(
                pool.unmap_space_checked(gpu, 0, 0, 0, 0x1000, false),
                expected
            );
            let default_expected = if !failed && cfg!(not(nv_rs_edu_guest)) {
                status::OK
            } else {
                expected
            };
            assert_eq!(
                pool.unmap_default_vram_checked(gpu, 0, 0x1000, false),
                default_expected
            );
            assert_eq!(
                pool.unmap_space_checked(gpu, 0x1000, 1, 0, 0, false),
                status::OK
            );
            assert_eq!(
                pool.unmap_default_vram_checked(gpu, 0, 0, false),
                status::OK
            );
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn first_open_retries_retained_runlist_and_invalidation_before_unbind_and_lifetime_retirement() {
        use crate::rmapi_node::check_runtime_recovery;

        const GPU: u32 = 47;
        const CHANNEL: u32 = 13;
        let mock = MockPraminGuard::install();
        let mut pool = LiveEnginePool::new();
        let eng = &mut pool.engines[0];
        eng.active = true;
        eng.gpu_id = GPU;
        eng.pci_generation = 1;
        eng.pci = mock.pci();
        eng.used_runlists = 1 << 3;
        eng.runlist_bufs[3] = [0x4_0000, 0x6_0000];
        eng.record_channel(CHANNEL);
        eng.record_tsg(21, 3);
        eng.record_pending_unmap_invalidation(0x1000);
        let (lifetime, _) = pool.uvm_engine(GPU).unwrap();
        mock.with(|m| {
            m.fail_runlist_write = Some(RUNLIST_SUBMIT_REG);
            m.fail_tlb_flush = true;
        });

        assert!(!pool.deactivate_gpu(GPU));
        assert!(pool.has_retained_recovery(GPU));
        assert!(!pool.uvm_lifetime_retired(lifetime));
        assert!(mock.with(|m| m.ccsr_unbinds.is_empty()));

        mock.with(|m| {
            m.fail_runlist_write = None;
            m.runlist_preempt_val = 1 << 3;
            m.removed = true;
        });
        let writes = mock.with(|m| m.runlist_writes.len());
        assert_eq!(check_runtime_recovery(&mut pool, GPU, mock.pci(), 1), Err(-16));
        assert_eq!(mock.with(|m| m.runlist_writes.len()), writes);
        mock.with(|m| m.removed = false);
        assert_eq!(check_runtime_recovery(&mut pool, GPU, mock.pci(), 1), Err(-16));
        let eng = &pool.engines[0];
        assert!(!eng.active && eng.pci.is_null());
        assert_eq!(eng.tracked_channels.as_slice(), &[CHANNEL]);
        assert_eq!(eng.tracked_tsgs.as_slice()[0].tsg_id, 21);
        assert!(!pool.uvm_lifetime_retired(lifetime));
        assert!(mock.with(|m| m.ccsr_unbinds.is_empty()));

        mock.with(|m| {
            m.hub_fault_status = 0x8000_0000;
            m.clear_runlist_preempt_on_ce_reset = true;
        });
        assert_eq!(check_runtime_recovery(&mut pool, GPU, mock.pci(), 1), Err(-16));
        assert!(!pool.uvm_lifetime_retired(lifetime));
        assert!(pool.engines[0].tracked_channels.is_empty());
        assert_eq!(mock.with(|m| m.ccsr_unbinds.clone()), [CCSR_BASE + 8 * u64::from(CHANNEL)]);

        mock.with(|m| m.fail_tlb_flush = false);
        assert_eq!(check_runtime_recovery(&mut pool, GPU, mock.pci(), 1), Ok(true));
        assert!(!pool.has_retained_recovery(GPU));
        assert!(pool.uvm_lifetime_retired(lifetime));
        let eng = &pool.engines[0];
        assert_eq!(eng.gpu_id, 0);
        assert!(!eng.active && eng.pci.is_null());
        assert_eq!(mock.with(|m| m.ccsr_unbinds.len()), 1);
    }

    #[test]
    fn deactivate_fails_on_runlist_preempt_timeout_and_gr_idle_timeout_and_clears_on_ce_recovery() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);

        // (a) Stuck CE runlist preempt (GR idle is OK) -> `deactivate()` returns `false`,
        // latches `pt_quiescence_unconfirmed`, preserves `used_runlists` & `gpu_id`, and blocks reuse.
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 47;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        eng.used_runlists = 1 << 3; // CE runlist 3
        mock.with(|m| {
            m.runlist_preempt_val = 1 << 3;
            m.clear_runlist_preempt_on_ce_reset = false;
            m.hub_fault_status = 0;
            m.gr_busy_forever = false;
        });
        assert!(
            !eng.deactivate(),
            "stuck CE runlist preempt must fail deactivate even when GR is idle"
        );
        assert!(eng.pt_quiescence_unconfirmed());
        assert_eq!(eng.used_runlists, 1 << 3);
        assert_eq!(eng.gpu_id, 47);
        eng.clear_and_free();

        // (b) Initial CE runlist preempt times out, then CE reset recovery clears RUNLIST_PREEMPT_REG
        // -> independent confirmation clears the failure and `deactivate()` returns `true`.
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 48;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        eng2.used_runlists = 1 << 3;
        mock.with(|m| {
            m.runlist_preempt_val = 1 << 3;
            m.clear_runlist_preempt_on_ce_reset = true;
            m.hub_fault_status = 0x8000_0000;
            m.gr_busy_forever = false;
        });
        assert!(
            eng2.deactivate(),
            "independent RUNLIST_PREEMPT_REG confirmation after CE reset recovery must allow clean stop"
        );
        assert!(!eng2.pt_quiescence_unconfirmed());
        assert_eq!(eng2.used_runlists, 0);

        // (c) GR idle timeout with no PT/BAR1/runlist debt -> `deactivate()` returns `false`,
        // latches `pt_quiescence_unconfirmed`, and preserves GR context VRAM state across teardown.
        let mut eng3 = LiveEngine::new();
        eng3.active = true;
        eng3.gpu_id = 49;
        eng3.pci = mock.pci();
        eng3.arch_mode = EngineArchMode::VoltaGv100;
        eng3.vram_floor = floor;
        eng3.vram_cursor = cursor;
        eng3.gr_ctx_vram = 0x7_f000_0000;
        eng3.bundle_cb_phys = 0x7_f010_0000;
        mock.with(|m| {
            m.runlist_preempt_val = 0;
            m.clear_runlist_preempt_on_ce_reset = false;
            m.hub_fault_status = 0;
            m.gr_busy_forever = true;
        });
        assert!(
            !eng3.deactivate(),
            "GR idle timeout must not report a clean stop"
        );
        assert!(eng3.pt_quiescence_unconfirmed());
        assert_eq!(eng3.gr_ctx_vram, 0x7_f000_0000);
        assert_eq!(eng3.bundle_cb_phys, 0x7_f010_0000);
        assert_eq!(eng3.gpu_id, 49);
        eng3.clear_and_free();
        mock.with(|m| m.gr_busy_forever = false);
    }

    #[test]
    fn failed_first_scatter_extent_sparse_rollback_tracks_sparse_across_abort_read_error() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 51;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va = 0x1000_0000u64;
        // Prepare a 2-page scatter map, then fail the first extent on page 2 after writing page 1
        // so `rollback_old_ptes` restores `SPARSE_PTE` on page 1 and confirms invalidation.
        assert_eq!(eng.begin_prepared_v2_tables(pde3, va, 0x2000), status::OK);
        let (pde0_slot, pte4k) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va)
            .unwrap()
            .unwrap();
        let page1_pte = pte4k + (((va + 0x1000) >> 12) & 0x1ff) * 8;
        mock.with(|m| {
            m.fail_write_phys = Some(page1_pte);
            m.skip_fail_write_hits = 0;
        });
        assert_ne!(
            eng.map_vram_in_pdb_full(pde3, va, 0x20_0000, 0x2000, 0, false, false, true),
            status::OK
        );
        mock.with(|m| m.fail_write_phys = None);
        // The prepared leaf must already have been promoted to `sparse_adopted` by rollback's
        // confirmed bus+TLB invalidation.
        assert!(
            eng.prepared_map_links
                .as_slice()
                .iter()
                .any(|l| l.is_leaf && l.child_phys == pte4k && l.sparse_adopted),
            "rollback restoring SPARSE_PTE + confirming invalidation must promote prepared leaf to sparse_adopted"
        );
        // Transient parent-slot read failure during scatter abort must queue the leaf WITH
        // `sparse_adopted == true`, keep it linked during runtime, and reclaim cleanly on deactivate.
        mock.with(|m| {
            m.fail_read_phys = Some(pde0_slot);
            m.fail_read_remaining = 2;
        });
        eng.abort_prepared_map_links();
        mock.with(|m| {
            m.fail_read_phys = None;
            m.fail_read_remaining = 0;
        });
        assert!(eng
            .unresolved_pt_detaches
            .as_slice()
            .iter()
            .any(|e| e.child_phys == pte4k && e.sparse_adopted));
        // Runtime retry keeps sparse leaf linked.
        eng.retry_unresolved_pt_detaches_for_pdb(pde3);
        assert_eq!(
            mock.with(|m| m.read64(pde0_slot)),
            ((pte4k >> 12) << 8) | 2,
            "sparse leaf must remain linked during runtime"
        );
        // Teardown freshly verifies only 0/SPARSE_PTE, detaches, invalidates, and succeeds cleanly.
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
    }

    #[test]
    fn scatter_abort_confirmed_invalidation_clears_pending_unmap_invalidation_debt() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 52;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let va0 = 0x2000_0000u64;
        // Prepare two distinct 2 MiB leaves (va0 and va0 + 2 MiB) in one scatter transaction.
        assert_eq!(
            eng.begin_prepared_v2_tables(pde3, va0, 0x40_0000),
            status::OK
        );
        let (pde0_slot0, pte4k0) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va0)
            .unwrap()
            .unwrap();
        let (pde0_slot1, _pte4k1) = eng
            .walk_v2_pte4k_with_slot_checked(pde3, va0 + 0x20_0000)
            .unwrap()
            .unwrap();
        // Map leaf 0, then sparse-unmap leaf 0 with TLB flush failing so `pending_unmap_invalidation`
        // is set and leaf 0 has `sparse_adopt_pending`.
        assert_eq!(
            eng.map_vram_in_pdb_full(pde3, va0, 0x30_0000, 0x1000, 0, false, false, true),
            status::OK
        );
        mock.with(|m| m.fail_tlb_flush = true);
        assert_ne!(
            eng.unmap_in_pdb_checked(pde3, va0, 0x1000, true),
            status::OK
        );
        assert!(eng.pending_unmap_invalidation);
        // TLB flush recovers before scatter abort: abort retains sparse leaf 0, detaches untouched
        // sibling leaf 1, and confirms both bus + TLB flushes -> must clear `pending_unmap_invalidation`.
        mock.with(|m| m.fail_tlb_flush = false);
        eng.abort_prepared_map_links();
        assert!(
            !eng.pending_unmap_invalidation,
            "scatter abort confirming bus + ALL_VA|ALL_PDB TLB flush must clear pending_unmap_invalidation"
        );
        assert_eq!(
            mock.with(|m| m.read64(pde0_slot0)),
            ((pte4k0 >> 12) << 8) | 2,
            "sparse leaf 0 must stay linked during runtime"
        );
        assert_eq!(
            mock.with(|m| m.read64(pde0_slot1)),
            0,
            "untouched sibling leaf 1 must be detached"
        );
        // Even if TLB flush later fails during deactivate, no stale invalidation debt remains.
        mock.with(|m| m.fail_tlb_flush = true);
        assert!(eng.deactivate());
        assert!(!eng.pt_quiescence_unconfirmed());
        mock.with(|m| m.fail_tlb_flush = false);
    }

    #[test]
    fn deactivate_rejects_failed_preempt_write_pri_error_readbacks_and_failed_gr_read() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);

        // (a) Failed RUNLIST_PREEMPT_REG write with clear status readback (`0`) must NOT report clean.
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 53;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;
        eng.used_runlists = 1 << 3;
        mock.with(|m| {
            m.runlist_preempt_val = 0;
            m.fail_runlist_preempt_write = true;
            m.clear_runlist_preempt_on_ce_reset = false;
            m.hub_fault_status = 0x8000_0000; // even if recovery runs, preempt was never issued
            m.gr_busy_forever = false;
            m.fail_gr_cur_ctx_read = false;
        });
        assert!(
            !eng.deactivate(),
            "failed RUNLIST_PREEMPT_REG write must keep teardown unconfirmed even if register reads 0"
        );
        assert!(eng.pt_quiescence_unconfirmed());
        assert_eq!(eng.used_runlists, 1 << 3);

        // (b) PRI error readback `0xbadf_0000` (bit 7 is 0!) on `used_runlists = 1 << 7` must be
        //     rejected by BOTH initial and post-recovery runlist-drain polls.
        let mut eng2 = LiveEngine::new();
        eng2.active = true;
        eng2.gpu_id = 54;
        eng2.pci = mock.pci();
        eng2.arch_mode = EngineArchMode::VoltaGv100;
        eng2.vram_floor = floor;
        eng2.vram_cursor = cursor;
        eng2.used_runlists = 1 << 7;
        mock.with(|m| {
            m.runlist_preempt_val = 0xbadf_0000;
            m.fail_runlist_preempt_write = false;
            m.clear_runlist_preempt_on_ce_reset = false;
            m.hub_fault_status = 0x8000_0000; // triggers recovery + second poll
            m.gr_busy_forever = false;
            m.fail_gr_cur_ctx_read = false;
        });
        assert!(
            !eng2.deactivate(),
            "PRI error readback 0xbadf_0000 must never be accepted as drained runlist"
        );
        assert!(eng2.pt_quiescence_unconfirmed());
        assert_eq!(eng2.used_runlists, 1 << 7);

        // (c) Failed PCI MMIO read of `GR_CUR_CTX` must never be treated as idle (`0`).
        let mut eng3 = LiveEngine::new();
        eng3.active = true;
        eng3.gpu_id = 55;
        eng3.pci = mock.pci();
        eng3.arch_mode = EngineArchMode::VoltaGv100;
        eng3.vram_floor = floor;
        eng3.vram_cursor = cursor;
        eng3.used_runlists = 1 << 7;
        mock.with(|m| {
            m.runlist_preempt_val = 0;
            m.fail_runlist_preempt_write = false;
            m.hub_fault_status = 0;
            m.gr_busy_forever = false;
            m.fail_gr_cur_ctx_read = true;
        });
        assert_eq!(
            nv_rs_core::gpu::gr_golden::Io::read32(
                &mut eng3,
                nv_rs_core::gpu::gr_golden::GR_CUR_CTX
            ),
            u32::MAX,
            "failed GR_CUR_CTX PCI read must return failure sentinel u32::MAX, not 0"
        );
        assert!(
            !eng3.deactivate(),
            "failed GR_CUR_CTX read must fail deactivate instead of reporting clean stop"
        );
        assert!(eng3.pt_quiescence_unconfirmed());

        // (d) Genuine read of 0 on both RUNLIST_PREEMPT_REG and GR_CUR_CTX still reports clean stop.
        let mut eng4 = LiveEngine::new();
        eng4.active = true;
        eng4.gpu_id = 56;
        eng4.pci = mock.pci();
        eng4.arch_mode = EngineArchMode::VoltaGv100;
        eng4.vram_floor = floor;
        eng4.vram_cursor = cursor;
        eng4.used_runlists = 1 << 7;
        mock.with(|m| {
            m.runlist_preempt_val = 0;
            m.fail_runlist_preempt_write = false;
            m.hub_fault_status = 0;
            m.gr_busy_forever = false;
            m.fail_gr_cur_ctx_read = false;
        });
        assert!(
            eng4.deactivate(),
            "successful preempt write + genuine 0 readback must report clean stop"
        );
        assert!(!eng4.pt_quiescence_unconfirmed());
        assert_eq!(eng4.used_runlists, 0);
    }

    #[test]
    fn uvm_unmap_pte_error_records_invalidation_debt_and_pins_lifetime_until_flushed() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut pool = LiveEnginePool::new();
        for (slot, gpu_id) in [(0, 57u32), (1, 58u32)] {
            let eng = &mut pool.engines[slot];
            eng.active = true;
            eng.gpu_id = gpu_id;
            eng.pci = mock.pci();
            eng.arch_mode = EngineArchMode::VoltaGv100;
            eng.vram_floor = floor;
            eng.vram_cursor = cursor;
        }

        // Case 1: PTE write failure records invalidation debt for both `pde3` and `extra_tlb_pde3`.
        // If TLB invalidation fails during `deactivate()`, `uvm_lifetime` remains pinned.
        let (lt0, pde3_0, pde0_0, extra_0) = {
            let (lifetime, eng) = pool.uvm_engine(57).unwrap();
            let (pde3, pde0) = eng.uvm_create_vas().unwrap();
            let (extra_pde3, _) = eng.uvm_create_vas().unwrap();
            let va = 0x1_0000_0000u64;
            assert_eq!(
                eng.uvm_map_pages(pde3, pde0, va, &[0x20_0000]),
                Some(Ok(()))
            );
            let pde0_slot = pde0 + ((va >> 21) & 0xff) * 16 + 8;
            let pte4k = ((mock.with(|m| m.read64(pde0_slot)) >> 8) << 12) + ((va >> 12) & 0x1ff) * 8;
            mock.with(|m| m.fail_write_phys = Some(pte4k));
            assert_eq!(
                eng.uvm_unmap_range(pde3, pde0, va, 0x1000, extra_pde3),
                status::INVALID_STATE
            );
            assert!(eng.pending_unmap_invalidation);
            assert!(eng.has_pending_unmap_invalidation_for(pde3));
            assert!(eng.has_pending_unmap_invalidation_for(extra_pde3));
            mock.with(|m| {
                m.fail_write_phys = None;
                m.fail_tlb_flush = true;
            });
            assert!(!eng.deactivate());
            mock.with(|m| m.fail_tlb_flush = false);
            (lifetime, pde3, pde0, extra_pde3)
        };
        assert!(!pool.uvm_lifetime_retired(lt0));
        let backing0 = nv_rs_core::uvm::interface_dispatch::UvmSysmemBacking {
            gpu_id: 57,
            lifetime: lt0,
            pde3: pde3_0,
            pde0: pde0_0,
            cpu_ptr: 0,
        };
        assert!(!pool.uvm_retire_sysmem(backing0, 0x1_0000_0000, 0x1000, extra_0));

        // Case 2: Both checked invalidations must succeed before an unmap retry clears debt.
        let (lt1, pde3_1, pde0_1, extra_1) = {
            let (lifetime, eng) = pool.uvm_engine(58).unwrap();
            let (pde3, pde0) = eng.uvm_create_vas().unwrap();
            let (extra_pde3, _) = eng.uvm_create_vas().unwrap();
            let va = 0x1_0000_0000u64;
            assert_eq!(
                eng.uvm_map_pages(pde3, pde0, va, &[0x21_0000]),
                Some(Ok(()))
            );
            let pde0_slot = pde0 + ((va >> 21) & 0xff) * 16 + 8;
            let pte4k = ((mock.with(|m| m.read64(pde0_slot)) >> 8) << 12) + ((va >> 12) & 0x1ff) * 8;
            mock.with(|m| m.fail_write_phys = Some(pte4k));
            assert_eq!(
                eng.uvm_unmap_range(pde3, pde0, va, 0x1000, extra_pde3),
                status::INVALID_STATE
            );
            mock.with(|m| {
                m.fail_write_phys = None;
                m.fail_tlb_after = Some(m.tlb_flushes + 1);
            });
            assert_ne!(eng.uvm_unmap_range(pde3, pde0, va, 0x1000, extra_pde3), status::OK);
            assert!(eng.has_pending_unmap_invalidation_for(pde3));
            assert!(eng.has_pending_unmap_invalidation_for(extra_pde3));
            mock.with(|m| m.fail_tlb_after = None);
            assert_eq!(eng.uvm_unmap_range(pde3, pde0, va, 0x1000, extra_pde3), status::OK);
            assert!(!eng.pending_unmap_invalidation);
            assert!(eng.deactivate());
            (lifetime, pde3, pde0, extra_pde3)
        };
        assert!(pool.uvm_lifetime_retired(lt1));
        let backing1 = nv_rs_core::uvm::interface_dispatch::UvmSysmemBacking {
            gpu_id: 58,
            lifetime: lt1,
            pde3: pde3_1,
            pde0: pde0_1,
            cpu_ptr: 0,
        };
        assert!(pool.uvm_retire_sysmem(backing1, 0x1_0000_0000, 0x1000, extra_1));
    }

    #[test]
    fn walk_and_unmap_reject_nonzero_pde0_low_half_and_non_absent_pdes() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 59;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let pde2 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let pde1 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let pde0 = eng.alloc_vram(0x2000, 0x1000).unwrap();
        eng.pramin_zero(pde3, 0x1000);
        eng.pramin_zero(pde2, 0x1000);
        eng.pramin_zero(pde1, 0x1000);
        eng.pramin_zero(pde0, 0x2000);
        eng.pramin_write64(pde3, ((pde2 >> 12) << 8) | 0x2);
        eng.pramin_write64(pde2, ((pde1 >> 12) << 8) | 0x2);
        eng.pramin_write64(pde1, ((pde0 >> 12) << 8) | 0x2);

        // Slot 0: BAR1 identity-extension layout — 2 MiB PTE in low half, zero high half.
        let va_2m = 0x0u64;
        let pte_2m = ((0x8000_0000u64 >> 12) << 8) | 0x01;
        eng.pramin_write64(pde0, pte_2m);
        eng.pramin_write64(pde0 + 8, 0);

        assert_eq!(
            eng.walk_v2_pte4k_with_slot_checked(pde3, va_2m),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            eng.walk_v2_pte4k_checked(pde3, va_2m),
            Err(status::NOT_SUPPORTED)
        );
        for (size, restore_sparse) in [
            (0x1000, false),
            (0x1000, true),
            (0x20_0000, false),
            (0x20_0000, true),
        ] {
            assert_eq!(
                eng.unmap_in_pdb_checked(pde3, va_2m, size, restore_sparse),
                status::NOT_SUPPORTED
            );
            assert_eq!(mock.with(|m| m.read64(pde0)), pte_2m);
        }
        // `prepare_v2_tables` / `map_vram_in_pdb_full` must also refuse to link a 4K table under
        // a PDE0 slot with an active 2 MiB PTE.
        assert_eq!(
            eng.prepare_v2_tables(pde3, va_2m, 0x1000),
            status::NOT_SUPPORTED
        );
        assert_eq!(mock.with(|m| m.read64(pde0 + 8)), 0);
        // Non-zero low half must prevent PDE0 reclamation.
        assert_eq!(eng.table_all_zero_checked(pde0, 0x2000), Ok(false));

        // Slot 1: 64 KiB page table in low half AND valid 4 KiB table in high half.
        let va_64k_and_4k = 0x20_0000u64;
        let pt_big = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let pt_4k = eng.alloc_vram(0x1000, 0x1000).unwrap();
        eng.pramin_zero(pt_big, 0x1000);
        eng.pramin_zero(pt_4k, 0x1000);
        eng.pramin_write64(pde0 + 16, ((pt_big >> 12) << 8) | 0x2);
        eng.pramin_write64(pde0 + 16 + 8, ((pt_4k >> 12) << 8) | 0x2);
        assert_eq!(
            eng.walk_v2_pte4k_with_slot_checked(pde3, va_64k_and_4k),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, va_64k_and_4k, 0x1000, false),
            status::NOT_SUPPORTED
        );

        // Slot 2: SPARSE_PTE in low half, zero high half.
        let va_sparse_lo = 0x40_0000u64;
        eng.pramin_write64(pde0 + 2 * 16, nv_rs_core::mmu::bar2_setup::SPARSE_PTE);
        eng.pramin_write64(pde0 + 2 * 16 + 8, 0);
        assert_eq!(
            eng.walk_v2_pte4k_with_slot_checked(pde3, va_sparse_lo),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, va_sparse_lo, 0x1000, false),
            status::NOT_SUPPORTED
        );

        // Slot 3: genuinely empty PDE0 entry (0, 0) still counts as unmapped and returns OK.
        let va_empty = 0x60_0000u64;
        assert_eq!(eng.walk_v2_pte4k_with_slot_checked(pde3, va_empty), Ok(None));
        assert_eq!(eng.walk_v2_pte4k_checked(pde3, va_empty), Ok(None));
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, va_empty, 0x1000, false),
            status::OK
        );

        // Slot 4: all-ones half in low half returns Err(INVALID_STATE).
        let va_ones_lo = 0x80_0000u64;
        for sentinel in [0xffff_ffff_0000_0000u64, 0x0000_0000_ffff_ffffu64, u64::MAX] {
            eng.pramin_write64(pde0 + 4 * 16, sentinel);
            assert_eq!(
                eng.walk_v2_pte4k_with_slot_checked(pde3, va_ones_lo),
                Err(status::INVALID_STATE)
            );
            assert_eq!(
                eng.unmap_in_pdb_checked(pde3, va_ones_lo, 0x1000, false),
                status::INVALID_STATE
            );
        }

        // Non-zero non-vidmem PDE1 entry (SPARSE_PTE) also fails closed instead of Ok(None).
        let va_sparse_pde1 = 0x2000_0000u64;
        eng.pramin_write64(pde1 + 8, nv_rs_core::mmu::bar2_setup::SPARSE_PTE);
        assert_eq!(
            eng.walk_v2_pte4k_with_slot_checked(pde3, va_sparse_pde1),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            eng.unmap_in_pdb_checked(pde3, va_sparse_pde1, 0x1000, false),
            status::NOT_SUPPORTED
        );

        eng.clear_and_free();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn deferred_bar1_rejects_pri_errors_when_snapshotting_and_restoring_the_flush_register() {
        unsafe extern "C" {
            fn fixture_live_dma() -> u32;
            fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
        }
        with_deferred_bar1(|mock, pool, slot, pte, _| {
            let pci = mock.pci();
            let recover = |pool: &mut LiveEnginePool| {
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1)
            };
            assert_eq!(unsafe { nv_rs_pci_bus_master(pci, true) }, 0);
            mock.with(|m| m.sysmem_flush_addr = 0xbad0_1234);

            assert_eq!(recover(pool), Err(-16));
            assert_eq!(mock.with(|m| m.read64(pte)), 0x0004_0001);
            assert_eq!(unsafe { fixture_live_dma() }, 0);
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(4));

            mock.with(|m| m.sysmem_flush_addr = 0x1234);
            pool.engines[slot].deferred_bar1.as_mut().unwrap()
                .seed_programmed_flush_for_test(pci, 0x1234, true);
            mock.with(|m| m.reject_sysmem_flush_restore = true);
            assert_eq!(recover(pool), Err(-16));
            assert!(unsafe { fixture_live_dma() } > 0);
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(0));

            mock.with(|m| m.reject_sysmem_flush_restore = false);
            assert_eq!(recover(pool), Ok(true));
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(4));
        });
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn deferred_bar1_retry_preserves_current_bus_master_when_retiring_retained_flush() {
        unsafe extern "C" {
            fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
        }

        // Case 1: Retained flush snapshot recorded Bus Master OFF (`master_was_on = false`),
        // then resume enabled Bus Master before retry -> retry must keep Bus Master ON.
        with_deferred_bar1(|mock, pool, slot, _, root| {
            let pci = mock.pci();
            mock.with(|m| {
                m.sysmem_flush_addr = 0x1234;
                m.fail_sysmem_flush_write_val = Some(0x1234);
            });
            assert_eq!(unsafe { nv_rs_pci_bus_master(pci, false) }, 0);
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(0));
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1),
                Err(-16)
            );
            // Retry 1 failed while retiring RuntimeFlush, leaving a retained flush with
            // `master_was_on == false`. Now resume re-enables Bus Master before retry 2.
            assert_eq!(unsafe { nv_rs_pci_bus_master(pci, true) }, 0);
            mock.with(|m| {
                m.fail_sysmem_flush_write_val = None;
                m.vram.insert(root, 0x8002);
            });
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1),
                Ok(true)
            );
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(4));
            let _ = slot;
        });

        // Case 2: Retained flush snapshot recorded Bus Master ON (`master_was_on = true`),
        // then Bus Master was disabled before retry (and flush was not yet retired) ->
        // retry must keep Bus Master OFF.
        with_deferred_bar1(|mock, pool, _, _, root| {
            let pci = mock.pci();
            assert_eq!(unsafe { nv_rs_pci_bus_master(pci, true) }, 0);
            mock.with(|m| {
                m.sysmem_flush_addr = 0x1234;
                m.fail_sysmem_flush_write_val = Some(0x1234);
            });
            // Fail on the initial flush write or use a staged flush where retire has not
            // disabled Bus Master? Trigger failure during flush restore, then test Case 3
            // (retire_disabled_master = true keeps ON), and test Case 2 via staged master_was_on.
            // First: Case 3 (retire disabled Bus Master on attempt 1 and failed -> attempt 2
            // without external change must restore Bus Master ON).
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1),
                Err(-16)
            );
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(0));
            mock.with(|m| {
                m.fail_sysmem_flush_write_val = None;
                m.vram.insert(root, 0x8002);
            });
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1),
                Ok(true)
            );
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(4));
        });

        // Case 2b: Retained flush recorded `master_was_on = true` without retiring yet,
        // and Bus Master is OFF before retry -> retry must keep Bus Master OFF.
        with_deferred_bar1(|mock, pool, slot, _, _| {
            let pci = mock.pci();
            assert_eq!(unsafe { nv_rs_pci_bus_master(pci, true) }, 0);
            pool.engines[slot]
                .deferred_bar1
                .as_mut()
                .unwrap()
                .seed_programmed_flush_for_test(pci, 0x1234, true);
            assert_eq!(unsafe { nv_rs_pci_bus_master(pci, false) }, 0);
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1),
                Ok(true)
            );
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(0));
        });

        // Case 4: `nv_rs_pci_bus_master(pci, false)` clears Bus Master and returns `-EBUSY`
        // (`-16`) due to pending DMA drain; retry must preserve `master_was_on = true`, keep
        // flush backing intact until drain succeeds, and restore Bus Master ON.
        with_deferred_bar1(|mock, pool, slot, _, root| {
            let pci = mock.pci();
            assert_eq!(unsafe { nv_rs_pci_bus_master(pci, true) }, 0);
            mock.with(|m| m.sysmem_flush_addr = 0x1234);
            crate::bar1_bringup::set_fail_bus_master_disable_after_clear_for_test(true);
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1),
                Err(-16)
            );
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(0));
            assert_ne!(mock.with(|m| m.sysmem_flush_addr), 0x1234);
            assert!(pool.engines[slot].deferred_bar1.is_some());
            mock.with(|m| m.vram.insert(root, 0x8002));
            assert_eq!(
                crate::rmapi_node::check_runtime_recovery(pool, 7, pci, 1),
                Ok(true)
            );
            assert_eq!(mock.with(|m| m.sysmem_flush_addr), 0x1234);
            assert_eq!(pci_read32_checked(pci, 0x88004), Ok(4));
        });
    }

    #[test]
    fn uvm_bind_ce_channel_oom_on_tracking_restores_cursor_without_ccsr_write() {
        let mock = MockPraminGuard::install();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 61;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_floor = floor;
        eng.vram_cursor = cursor;

        let pde3 = eng.alloc_vram(0x1000, 0x1000).unwrap();
        let cursor_before = eng.vram_cursor;

        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(
                eng.uvm_bind_ce_channel(64, pde3, 0x1_0000_0000, 1024, 0x20_0000),
                Err((status::NO_MEMORY, None))
            );
        }
        assert_eq!(eng.vram_cursor, cursor_before);
        assert!(eng.tracked_channels.is_empty());
        assert!(mock.with(|m| m.ccsr_writes.is_empty() && m.ccsr_unbinds.is_empty() && m.ccsr_disables.is_empty()));

        // Normal bind succeeds and records the channel; re-binding the same hw_chid
        // hits the duplicate check without allocating even under OOM.
        let inst = eng
            .uvm_bind_ce_channel(64, pde3, 0x1_0000_0000, 1024, 0x20_0000)
            .unwrap();
        assert_ne!(inst, 0);
        assert_eq!(eng.tracked_channels.as_slice(), &[64]);
        let expected_bind_reg = CCSR_BASE + 8 * 64;
        let expected_enable_reg = CCSR_BASE + 4 + 8 * 64;
        let expected_bind_word = nv_rs_core::fifo::ccsr_binding(inst, Aperture::Video).unwrap();
        mock.with(|m| {
            assert_eq!(
                m.ccsr_writes,
                &[
                    (expected_bind_reg, expected_bind_word),
                    (expected_enable_reg, 0x400),
                ]
            );
        });
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert!(eng
                .uvm_bind_ce_channel(64, pde3, 0x1_0000_0000, 1024, 0x20_0000)
                .is_ok());
        }
        eng.clear_and_free();
    }

    #[test]
    fn activate_and_activate_legacy_fail_when_runlist_buffer_alloc_fails() {
        let mock = MockPraminGuard::install();
        let gp100 = legacy_hal::chip::profile_for_chip(ChipId::Gp100);

        // 32 MiB VRAM limit -> 3 MiB legacy window (< 32 * 128 KiB = 4 MiB runlists).
        // Seed stale runlist_bufs to verify failed reuse clears them and restores vram_cursor.
        let mut legacy = LiveEngine::new();
        legacy.runlist_bufs = [[0xdead_0000; 2]; MAX_RUNLISTS];
        let err = legacy.activate_legacy(70, mock.pci(), gp100, 0x1000, 32 * 1024 * 1024, false);
        assert_eq!(err, Err(-12));
        assert!(!legacy.active);
        assert!(legacy.pci.is_null());
        assert_eq!(legacy.gpu_id, 0);
        let (expected_cursor, _, _) = nv_rs_core::mmu::vram::legacy_vram_window(32 * 1024 * 1024);
        assert_eq!(legacy.vram_cursor, expected_cursor - 0x1000);
        assert!(legacy.runlist_bufs.iter().flatten().all(|&a| a == 0));

        // GV100 activate with insufficient VRAM for 32 runlist buffers also fails before active.
        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _rl: u32) -> NvStatus {
                status::OK
            }
        }
        let mut gv100 = LiveEngine::new();
        gv100.runlist_bufs = [[0xbeef_0000; 2]; MAX_RUNLISTS];
        let golden = nv_rs_core::gpu::gr_golden::GoldenRegions {
            sw_bundle_init: &[],
            sw_ctx_load: &[],
            sw_method_init: &[],
            sw_veid_bundle_init: &[],
            gpc_tpc_counts: [0; 32],
            gpc_count: 0,
            tpc_count: 0,
        };
        let bar2_plan = test_gv100_bar2_plan();
        let runlists = DummyRunlists;
        let err = gv100.activate(
            71,
            mock.pci(),
            0x1000,
            0,
            0,
            false,
            12 * 1024 * 1024,
            &golden,
            &bar2_plan,
            &runlists,
        );
        assert_eq!(err, Err(-12));
        assert!(!gv100.active);
        assert!(gv100.pci.is_null());
        let (gv_cursor, _, _) = gv100_vram_window(12 * 1024 * 1024);
        assert_eq!(gv100.vram_cursor, gv_cursor - 0x1000);
        assert!(gv100.runlist_bufs.iter().flatten().all(|&a| a == 0));
    }

    #[test]
    fn gv100_activate_dynamic_bar1_fails_closed_when_aperture_query_fails() {
        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _rl: u32) -> NvStatus {
                status::OK
            }
        }

        let mock = MockPraminGuard::install();
        // Install a valid BAR1 instance block -> PDE3 -> PDE2 -> PDE1 chain so activation
        // failure is isolated strictly to the failing BAR1 aperture query (and proven by the
        // control activation below against the exact same root).
        let bar1_inst = 0x10_0000u64;
        let pde3 = 0x10_1000u64;
        let pde2 = 0x10_2000u64;
        let pde1 = 0x10_3000u64;
        mock.with(|m| {
            m.fecs_golden_ok = true;
            m.bar1_bytes = None;
            m.bar1_block = 0x8000_0000 | ((bar1_inst >> 12) as u32);
            m.write64(bar1_inst + 0x200, pde3);
            m.write64(pde3, ((pde2 >> 12) << 8) | 0x2);
            m.write64(pde2, ((pde1 >> 12) << 8) | 0x2);
        });
        let golden = nv_rs_core::gpu::gr_golden::GoldenRegions::default();
        let bar2_plan = test_gv100_bar2_plan();
        let runlists = DummyRunlists;
        let mut eng = LiveEngine::new();

        // Failing aperture query must fail closed with Err(-5) without activating the engine.
        let err = eng.activate(
            72,
            mock.pci(),
            0x1000,
            0,
            0,
            true,
            0x4_0000_0000,
            &golden,
            &bar2_plan,
            &runlists,
        );
        assert_eq!(err, Err(-5));
        assert_eq!(mock.with(|m| m.bar1_bytes_queries), 1);
        assert!(!eng.active);
        assert!(!eng.has_dynamic_bar1());

        // Control: with the exact same BAR1 root and a valid 256 MiB aperture query, activation
        // succeeds and enables dynamic BAR1.
        mock.with(|m| m.bar1_bytes = Some(0x1000_0000));
        assert_eq!(
            eng.activate(
                72,
                mock.pci(),
                0x1000,
                0,
                0,
                true,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        assert_eq!(mock.with(|m| m.bar1_bytes_queries), 2);
        assert!(eng.active);
        assert!(eng.has_dynamic_bar1());
        assert!(eng.deactivate());
        eng.clear_and_free();
    }

    #[test]
    fn gv100_bar1_walkers_reject_half_all_ones_pramin_reads() {
        let mock = MockPraminGuard::install();
        let bar1_inst = 0x10_0000u64;
        let pde3 = 0x10_1000u64;
        let pde2 = 0x10_2000u64;
        let pde1 = 0x10_3000u64;
        let pde0 = 0x10_4000u64;
        let valid_pde3_e0 = ((pde2 >> 12) << 8) | 0x2;
        let valid_pde2_e0 = ((pde1 >> 12) << 8) | 0x2;
        let valid_pde1_e0 = ((pde0 >> 12) << 8) | 0x2;

        mock.with(|m| {
            m.bar1_block = 0x8000_0000 | ((bar1_inst >> 12) as u32);
            m.write64(bar1_inst + 0x200, pde3);
            m.write64(pde3, valid_pde3_e0);
            m.write64(pde2, valid_pde2_e0);
        });

        let mut eng = LiveEngine::new();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_cursor = cursor;
        eng.vram_floor = floor;

        // Baseline: valid BAR1 root resolves cleanly.
        assert_eq!(eng.read_bar1_root_dirs(), Some((pde3, pde1)));

        // Half-all-ones high word on PDB, PDE3, or PDE2 must be rejected before pointer derivation.
        mock.with(|m| m.write64(bar1_inst + 0x200, 0xffff_ffff_0000_0000 | pde3));
        assert_eq!(eng.read_bar1_root_dirs(), None);
        mock.with(|m| m.write64(bar1_inst + 0x200, pde3));

        mock.with(|m| m.write64(pde3, 0xffff_ffff_0000_0000 | valid_pde3_e0));
        assert_eq!(eng.read_bar1_root_dirs(), None);
        // Zero child address (`PDE3[0] == 0x2`) and IS_PTE bit-0 tag (`tag == 3`) must be rejected
        // BEFORE reading address 0 (seed a valid PDE2 at VRAM 0 to prove it is never read).
        mock.with(|m| {
            m.write64(0, valid_pde2_e0);
            m.write64(pde3, 0x2);
        });
        assert_eq!(eng.read_bar1_root_dirs(), None);
        mock.with(|m| m.write64(pde3, valid_pde3_e0 | 0x1));
        assert_eq!(eng.read_bar1_root_dirs(), None);
        mock.with(|m| m.write64(pde3, valid_pde3_e0));

        mock.with(|m| m.write64(pde2, 0xffff_ffff_0000_0000 | valid_pde2_e0));
        assert_eq!(eng.read_bar1_root_dirs(), None);
        mock.with(|m| m.write64(pde2, 0x2));
        assert_eq!(eng.read_bar1_root_dirs(), None);
        mock.with(|m| m.write64(pde2, valid_pde2_e0 | 0x1));
        assert_eq!(eng.read_bar1_root_dirs(), None);
        mock.with(|m| m.write64(pde2, valid_pde2_e0));

        assert_eq!(eng.init_dynamic_bar1(0x1000_0000), Ok(()));
        assert_eq!(eng.dyn_bar1.pde3, pde3);
        assert_eq!(eng.dyn_bar1.pde1, pde1);

        // Half-all-ones high word, IS_PTE bit-0 (`tag == 3`), zero-addr directory (`0x2`), and
        // unexpected non-empty/non-sparse encodings on PDE1[0] must fail with INVALID_STATE
        // without caching a directory or allocating VRAM.
        let cursor_before = eng.vram_cursor;
        for bad in [
            0xffff_ffff_0000_0000 | valid_pde1_e0,
            0xffff_ffff_0000_0000,
            valid_pde1_e0 | 0x1,
            0x2,
            0x4,
            0x10,
        ] {
            mock.with(|m| m.write64(pde1, bad));
            assert_eq!(eng.ensure_dyn_bar1_dir(0), Err(status::INVALID_STATE));
            assert!(eng.dyn_bar1.dirs.is_empty());
            assert_eq!(eng.vram_cursor, cursor_before);
        }

        // Control: valid borrowed PDE1[0] resolves and caches cleanly, and empty (`0`) or exact
        // sparse (`BAR1_SPARSE_ENTRY == 8`) PDE1 entries allocate and link fresh PDE0 tables.
        mock.with(|m| {
            m.write64(pde1, valid_pde1_e0);
            m.write64(pde1 + 8, BAR1_SPARSE_ENTRY);
            m.write64(pde1 + 16, 0);
        });
        assert_eq!(eng.ensure_dyn_bar1_dir(0), Ok(pde0));
        let new_sparse_pde0 = eng
            .ensure_dyn_bar1_dir(1)
            .expect("sparse PDE1 entry (8) must allocate a fresh PDE0");
        assert_ne!(new_sparse_pde0, 0);
        let new_empty_pde0 = eng
            .ensure_dyn_bar1_dir(2)
            .expect("empty PDE1 entry (0) must allocate a fresh PDE0");
        assert_ne!(new_empty_pde0, 0);
        assert_ne!(new_sparse_pde0, new_empty_pde0);
        assert_eq!(eng.dyn_bar1.dirs.len(), 3);
        eng.clear_and_free();
    }

    #[test]
    fn gv100_dynamic_bar1_k4_tail_repeats_mapped_pages_like_stock() {
        use nv_rs_core::rmapi::memory::Extent;

        let mock = MockPraminGuard::install();
        let bar1_inst = 0x10_0000u64;
        let pde3 = 0x10_1000u64;
        let pde2 = 0x10_2000u64;
        let pde1 = 0x10_3000u64;
        let pde0 = 0x10_4000u64;
        mock.with(|m| {
            m.bar1_block = 0x8000_0000 | ((bar1_inst >> 12) as u32);
            m.write64(bar1_inst + 0x200, pde3);
            m.write64(pde3, ((pde2 >> 12) << 8) | 0x2);
            m.write64(pde2, ((pde1 >> 12) << 8) | 0x2);
            m.write64(pde1, ((pde0 >> 12) << 8) | 0x2);
        });

        let mut eng = LiveEngine::new();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        eng.gpu_id = 83;
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_cursor = cursor;
        eng.vram_floor = floor;
        assert_eq!(eng.init_dynamic_bar1(0x1000_0000), Ok(()));

        let mut out = KernelVec::<Extent>::new();
        // 1. 3-page (12 KiB) 4 KiB-granularity RW mapping: all 16 entries of the 64 KiB group
        //    must repeat `[0, 1, 2]` modulo 3 (exact parity with `bar1_setup.rs:1770-1782`).
        let cookie3 = eng
            .bar1_map_dynamic(&[(0x12_3000, 0x3000)], false, false, &mut out)
            .expect("3-page K4 BAR1 map must succeed");
        let va3 = out.as_slice()[0].base;
        let grp3 = ((va3 >> 16) & 0x1f) as u64;
        let pt4k_phys = eng.dyn_bar1.slots.as_slice()[0].pt4k_phys;
        assert_ne!(pt4k_phys, 0);
        mock.with(|m| {
            for p in 0..16u64 {
                let got = m.read64(pt4k_phys + (grp3 * 16 + p) * 8);
                let expected = leaf_pte(0x12_3000 + (p % 3) * BAR1_PAGE_4K, false);
                assert_eq!(got, expected, "K4 3-page entry {p} must match stock modulo-page indexing");
            }
        });

        // 2. 1-page (4 KiB) RO mapping: all 16 entries must repeat page 0 with read-only set.
        let cookie1 = eng
            .bar1_map_dynamic(&[(0x20_1000, 0x1000)], true, false, &mut out)
            .expect("1-page RO K4 BAR1 map must succeed");
        let va1 = out.as_slice()[0].base;
        let grp1 = ((va1 >> 16) & 0x1f) as u64;
        mock.with(|m| {
            for p in 0..16u64 {
                let got = m.read64(pt4k_phys + (grp1 * 16 + p) * 8);
                let expected = leaf_pte(0x20_1000, true);
                assert_eq!(got, expected, "K4 1-page RO entry {p} must repeat page 0");
            }
        });

        // 3. Unmapping both cookies re-sparsifies all 16 entries of each group.
        eng.bar1_unmap_dynamic(cookie3);
        eng.bar1_unmap_dynamic(cookie1);
        mock.with(|m| {
            for grp in [grp3, grp1] {
                for p in 0..16u64 {
                    assert_eq!(m.read64(pt4k_phys + (grp * 16 + p) * 8), BAR1_SPARSE_ENTRY);
                }
            }
        });

        out.clear_and_free();
        eng.clear_and_free();
    }

    #[test]
    fn gv100_dynamic_bar1_failed_install_and_unmap_retain_vram_until_retired() {
        use nv_rs_core::rmapi::memory::{self, Extent, VideoRegion};

        let mock = MockPraminGuard::install();
        let bar1_inst = 0x10_0000u64;
        let pde3 = 0x10_1000u64;
        let pde2 = 0x10_2000u64;
        let pde1 = 0x10_3000u64;
        let pde0 = 0x10_4000u64;
        let gpu_id = 73u32;

        mock.with(|m| {
            m.bar1_block = 0x8000_0000 | ((bar1_inst >> 12) as u32);
            m.write64(bar1_inst + 0x200, pde3);
            m.write64(pde3, ((pde2 >> 12) << 8) | 0x2);
            m.write64(pde2, ((pde1 >> 12) << 8) | 0x2);
            m.write64(pde1, ((pde0 >> 12) << 8) | 0x2);
        });

        let mut eng = LiveEngine::new();
        let (cursor, floor, _) = gv100_vram_window(0x4_0000_0000);
        eng.gpu_id = gpu_id;
        eng.active = true;
        eng.pci = mock.pci();
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.vram_cursor = cursor;
        eng.vram_floor = floor;
        assert_eq!(eng.init_dynamic_bar1(0x1000_0000), Ok(()));

        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff, // 16 MiB
        };
        let make_req = |size: u64| {
            let mut blk = [0u8; memory::PARAMS];
            blk[0..4].copy_from_slice(&1u32.to_le_bytes());
            blk[24..28].copy_from_slice(&((2u32 << 27) | (2u32 << 23)).to_le_bytes());
            blk[64..72].copy_from_slice(&size.to_le_bytes());
            blk
        };

        let mut table: memory::Table<crate::rmapi_node::kernel_alloc::KernelAlloc> =
            memory::Table::new();
        let mut out = KernelVec::<Extent>::new();

        // 1. Failed installation + failed rollback (no cookie returned): hardware PTEs were
        //    installed for `[0x0, 0x20_0000)` and queued in `pending_unmap_ops`. Even with zero
        //    RM memory objects left in `table`, RM's VRAM allocator and heap stats MUST retain
        //    `[0x0, 0x20_0000)` until hardware cleanup completes.
        mock.with(|m| m.fail_tlb_flush = true);
        assert_eq!(
            eng.bar1_map_dynamic(&[(0x0, 0x20_0000)], false, false, &mut out),
            Err(status::INVALID_STATE)
        );
        assert!(out.is_empty());
        assert!(eng.has_bar1_pinned_vram());
        assert!(!eng.dyn_bar1.pending_unmap_ops.is_empty());

        let mut req = make_req(0x20_0000);
        let granted = table
            .video_alloc_for_arch_with_engine(&mut eng, gpu_id, &mut req, &region, false)
            .expect("allocation must skip quarantined VRAM range");
        assert_eq!(
            granted.offset, 0x20_0000,
            "failed-install BAR1 quarantine must block reuse of [0x0, 0x20_0000)"
        );
        assert_eq!(
            table.video_allocated_bytes_with_engine(&mut eng, gpu_id),
            Ok(0x20_0000)
        );
        assert!(Engine::bar1_pins_overlap_vram(&eng, gpu_id, 0x0, 0x1f_ffff));

        // Hardware recovers: next VRAM allocation retries and retires pending BAR1 cleanup,
        // releasing `[0x0, 0x20_0000)` back to the allocator.
        mock.with(|m| m.fail_tlb_flush = false);
        let mut req_recovered = make_req(0x20_0000);
        let granted_recovered = table
            .video_alloc_for_arch_with_engine(&mut eng, gpu_id, &mut req_recovered, &region, false)
            .expect("allocation after hardware recovery must succeed");
        assert_eq!(granted_recovered.offset, 0x0);
        assert!(!eng.has_bar1_pinned_vram());
        assert!(eng.dyn_bar1.pending_unmap_ops.is_empty());

        // 2. Successful map followed by failed unmap (final NVKMS/RM release without waiting on
        //    retirement): both the active span and the post-failure quarantined op must retain
        //    `[0x0, 0x20_0000)` against reuse until a later retry succeeds.
        let cookie = eng
            .bar1_map_dynamic(&[(0x0, 0x20_0000)], false, false, &mut out)
            .expect("map with healthy TLB must succeed");
        assert!(eng.has_bar1_pinned_vram());
        let mut req_active = make_req(0x20_0000);
        let granted_active = table
            .video_alloc_for_arch_with_engine(&mut eng, gpu_id, &mut req_active, &region, false)
            .expect("allocation while BAR1 span active must skip pinned range");
        assert_eq!(granted_active.offset, 0x20_0000);

        mock.with(|m| m.fail_tlb_flush = true);
        eng.bar1_unmap_dynamic(cookie);
        assert!(eng.has_bar1_pinned_vram());
        assert!(!eng.dyn_bar1.pending_unmap_ops.is_empty());
        let mut req_unmap_q = make_req(0x20_0000);
        let granted_unmap_q = table
            .video_alloc_for_arch_with_engine(&mut eng, gpu_id, &mut req_unmap_q, &region, false)
            .expect("allocation during unmap quarantine must skip quarantined range");
        assert_eq!(granted_unmap_q.offset, 0x20_0000);

        mock.with(|m| m.fail_tlb_flush = false);
        let mut req_final = make_req(0x20_0000);
        let granted_final = table
            .video_alloc_for_arch_with_engine(&mut eng, gpu_id, &mut req_final, &region, false)
            .expect("allocation after unmap quarantine drains must reclaim [0x0, 0x20_0000)");
        assert_eq!(granted_final.offset, 0x0);
        assert!(!eng.has_bar1_pinned_vram());

        out.clear_and_free();
        eng.clear_and_free();
    }

    #[test]
    fn gv100_dynamic_bar1_cross_slot_reactivation_ignores_stale_nvkms_cookie() {
        use nv_rs_core::rmapi::memory::Extent;

        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _rl: u32) -> NvStatus {
                status::OK
            }
        }

        let mock = MockPraminGuard::install();
        let bar1_inst = 0x10_0000u64;
        let pde3 = 0x10_1000u64;
        let pde2 = 0x10_2000u64;
        let pde1 = 0x10_3000u64;
        let pde0 = 0x10_4000u64;
        mock.with(|m| {
            m.fecs_golden_ok = true;
            m.bar1_bytes = Some(0x1000_0000);
            m.bar1_block = 0x8000_0000 | ((bar1_inst >> 12) as u32);
            m.write64(bar1_inst + 0x200, pde3);
            m.write64(pde3, ((pde2 >> 12) << 8) | 0x2);
            m.write64(pde2, ((pde1 >> 12) << 8) | 0x2);
            m.write64(pde1, ((pde0 >> 12) << 8) | 0x2);
        });

        let golden = nv_rs_core::gpu::gr_golden::GoldenRegions::default();
        let bar2_plan = test_gv100_bar2_plan();
        let runlists = DummyRunlists;
        let mut pool = LiveEnginePool::new();
        let mut out = KernelVec::<Extent>::new();
        const GPU_A: u32 = 81;
        const GPU_B: u32 = 82;

        // 1. Activate GPU_A (lands in slot 0) and create a dynamic BAR1 lease `old_cookie`.
        assert_eq!(
            pool.activate(
                GPU_A,
                mock.pci(),
                0x1000,
                0,
                0,
                true,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        assert_eq!(pool.engines[0].gpu_id, GPU_A);
        let old_cookie = pool
            .by_gpu_mut(GPU_A)
            .unwrap()
            .bar1_map_dynamic(&[(0x0, 0x20_0000)], false, false, &mut out)
            .expect("initial GPU_A BAR1 map must succeed");

        // 2. While `old_cookie` is still live, `deactivate_gpu` MUST fail and retain slot 0;
        //    only after PCI hot-removal retires the dead device (`retire_removed_pci`) can slot 0
        //    be released, occupied by GPU_B, and GPU_A reactivated in slot 1 with `new_cookie`.
        pool.engines[0].pci_generation = 1;
        assert!(!pool.deactivate_gpu(GPU_A));
        assert!(pool.has_retained_recovery(GPU_A));
        assert!(pool.defer_pci_removal(GPU_A, 1, mock.pci()));
        assert!(pool.retire_removed_pci(GPU_A, |_| true));
        assert_eq!(
            pool.activate(
                GPU_B,
                mock.pci(),
                0x1000,
                0,
                0,
                true,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        assert_eq!(pool.engines[0].gpu_id, GPU_B);
        assert_eq!(
            pool.activate(
                GPU_A,
                mock.pci(),
                0x1000,
                0,
                0,
                true,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        assert_eq!(pool.engines[1].gpu_id, GPU_A);
        let new_cookie = pool
            .by_gpu_mut(GPU_A)
            .unwrap()
            .bar1_map_dynamic(&[(0x0, 0x20_0000)], false, false, &mut out)
            .expect("successor GPU_A BAR1 map in slot 1 must succeed");
        assert_ne!(old_cookie, new_cookie);

        // 3. Final free of a surviving NVKMS entry from the removed activation passes
        //    `(GPU_A, old_cookie)` to the pool: must NOT retire slot 1's live `new_cookie` lease.
        let avail_before = pool.by_gpu(GPU_A).unwrap().bar1_dynamic_stats().unwrap().0;
        pool.bar1_unmap_dynamic(GPU_A, old_cookie);
        assert_eq!(
            pool.by_gpu(GPU_A).unwrap().bar1_dynamic_stats().unwrap().0,
            avail_before
        );
        assert!(Engine::has_bar1_pinned_vram(&pool, GPU_A));

        // 4. Releasing `new_cookie` retires slot 1's lease cleanly.
        pool.bar1_unmap_dynamic(GPU_A, new_cookie);
        assert!(!Engine::has_bar1_pinned_vram(&pool, GPU_A));

        assert!(pool.deactivate_gpu(GPU_A));
        assert!(pool.deactivate_gpu(GPU_B));
        out.clear_and_free();
        for eng in pool.engines.iter_mut() {
            eng.clear_and_free();
        }
    }

    #[test]
    fn gv100_dynamic_bar1_live_cookie_blocks_teardown_until_released_and_retried() {
        use nv_rs_core::rmapi::memory::Extent;

        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _rl: u32) -> NvStatus {
                status::OK
            }
        }

        let mock = MockPraminGuard::install();
        let bar1_inst = 0x10_0000u64;
        let pde3 = 0x10_1000u64;
        let pde2 = 0x10_2000u64;
        let pde1 = 0x10_3000u64;
        let pde0 = 0x10_4000u64;
        mock.with(|m| {
            m.fecs_golden_ok = true;
            m.bar1_bytes = Some(0x1000_0000);
            m.bar1_block = 0x8000_0000 | ((bar1_inst >> 12) as u32);
            m.write64(bar1_inst + 0x200, pde3);
            m.write64(pde3, ((pde2 >> 12) << 8) | 0x2);
            m.write64(pde2, ((pde1 >> 12) << 8) | 0x2);
            m.write64(pde1, ((pde0 >> 12) << 8) | 0x2);
        });

        let golden = nv_rs_core::gpu::gr_golden::GoldenRegions::default();
        let bar2_plan = test_gv100_bar2_plan();
        let runlists = DummyRunlists;
        let mut pool = LiveEnginePool::new();
        let mut out = KernelVec::<Extent>::new();
        const GPU_A: u32 = 84;

        // 1. Activate GPU_A and create two overlapping NVKMS dynamic BAR1 cookies sharing 1 span.
        assert_eq!(
            pool.activate(
                GPU_A,
                mock.pci(),
                0x1000,
                0,
                0,
                true,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        pool.engines[0].pci_generation = 1;
        let cookie1 = pool
            .by_gpu_mut(GPU_A)
            .unwrap()
            .bar1_map_dynamic(&[(0x0, 0x20_0000)], false, false, &mut out)
            .expect("first BAR1 map must succeed");
        let bar1_va = out.as_slice()[0].base;
        let slot_in_dir = (bar1_va >> 21) & 0xff;
        let cookie2 = pool
            .by_gpu_mut(GPU_A)
            .unwrap()
            .bar1_map_dynamic(&[(0x0, 0x20_0000)], false, false, &mut out)
            .expect("second overlapping BAR1 map must succeed");
        assert_eq!(pool.engines[0].dyn_bar1.alloc.active_span_count(), 1);
        let pde0_installed = mock.with(|m| m.read64(pde0 + slot_in_dir * 16));
        assert_ne!(pde0_installed, BAR1_SPARSE_ENTRY);

        // 2. Deactivation while NVKMS still holds `cookie1` and `cookie2` MUST NOT report clean,
        //    MUST keep the span & hardware PDE intact, and MUST block reactivation (`-EBUSY`).
        assert!(!pool.deactivate_gpu(GPU_A));
        assert!(pool.has_retained_recovery(GPU_A));
        assert!(Engine::has_bar1_pinned_vram(&pool, GPU_A));
        assert_eq!(pool.engines[0].dyn_bar1.alloc.active_span_count(), 1);
        assert_eq!(
            mock.with(|m| m.read64(pde0 + slot_in_dir * 16)),
            pde0_installed
        );
        assert_eq!(
            pool.activate(
                GPU_A,
                mock.pci(),
                0x1000,
                0,
                0,
                true,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Err(-16)
        );
        assert!(!pool.retry_retained_recovery(GPU_A, mock.pci(), 1));

        // 3. Releasing `cookie1` while parked drops refcount 2 -> 1; retirement is still blocked.
        pool.bar1_unmap_dynamic(GPU_A, cookie1);
        assert_eq!(pool.engines[0].dyn_bar1.alloc.active_span_count(), 1);
        assert!(pool.engines[0].dyn_bar1.pending_unmap_ops.is_empty());
        assert!(!pool.retry_retained_recovery(GPU_A, mock.pci(), 1));

        // 4. Releasing `cookie2` while parked consumes the last cookie and quarantines the span in
        //    `pending_unmap_ops` so VRAM stays pinned until hardware PTEs are cleared + flushed.
        pool.bar1_unmap_dynamic(GPU_A, cookie2);
        assert_eq!(pool.engines[0].dyn_bar1.alloc.active_span_count(), 0);
        assert_eq!(pool.engines[0].dyn_bar1.pending_unmap_ops.len(), 1);
        assert!(Engine::has_bar1_pinned_vram(&pool, GPU_A));
        assert!(pool.has_retained_recovery(GPU_A));

        // 5. While hardware TLB invalidation fails, retirement retry keeps `pending_unmap_ops`
        //    and VRAM pinned.
        mock.with(|m| m.fail_tlb_flush = true);
        assert!(!pool.retry_retained_recovery(GPU_A, mock.pci(), 1));
        assert_eq!(pool.engines[0].dyn_bar1.pending_unmap_ops.len(), 1);
        assert!(Engine::has_bar1_pinned_vram(&pool, GPU_A));
        assert!(pool.has_retained_recovery(GPU_A));

        // 6. Once hardware recovers, retirement retry clears the quarantined PTE, restores PDE0 to
        //    SPARSE, releases VRAM + slot 0, and permits clean reactivation.
        mock.with(|m| m.fail_tlb_flush = false);
        assert!(pool.retry_retained_recovery(GPU_A, mock.pci(), 1));
        assert_eq!(
            mock.with(|m| m.read64(pde0 + slot_in_dir * 16)),
            BAR1_SPARSE_ENTRY
        );
        assert!(!pool.has_retained_recovery(GPU_A));
        assert!(!Engine::has_bar1_pinned_vram(&pool, GPU_A));
        assert_eq!(pool.engines[0].gpu_id, 0);
        assert_eq!(
            pool.activate(
                GPU_A,
                mock.pci(),
                0x1000,
                0,
                0,
                true,
                0x4_0000_0000,
                &golden,
                &bar2_plan,
                &runlists,
            ),
            Ok(())
        );
        assert!(pool.deactivate_gpu(GPU_A));
        out.clear_and_free();
        for eng in pool.engines.iter_mut() {
            eng.clear_and_free();
        }
    }

    #[test]
    fn scrub_video_memory_for_kind_fails_closed_without_provider() {
        let mut pool = LiveEnginePool::new();
        let runlists = nv_rs_core::rmapi::channel::Table::new();
        const UNREGISTERED_GPU: u32 = 0x00fa_0001;

        assert_eq!(
            Engine::scrub_video_memory_for_kind(&mut pool, UNREGISTERED_GPU, 0x1000, 0, 0, &runlists),
            status::OK
        );
        assert_eq!(
            Engine::scrub_video_memory_for_kind(
                &mut pool,
                UNREGISTERED_GPU,
                0x1000,
                0x1000,
                0,
                &runlists
            ),
            status::INVALID_STATE
        );
        assert_eq!(
            Engine::scrub_video_memory(&mut pool, UNREGISTERED_GPU, 0x1000, 0x1000, &runlists),
            status::INVALID_STATE
        );
        assert_eq!(
            Engine::scrub_video_memory_for_kind(
                &mut pool,
                UNREGISTERED_GPU,
                0x1000,
                0x1000,
                0x08,
                &runlists
            ),
            status::NOT_SUPPORTED
        );
    }

    /// `map_rm_default_sysmem` routes through `map_rm_default_sysmem_with_flags`: the two
    /// refuse the same engine states with the same status.
    #[test]
    fn map_rm_default_sysmem_routes_through_the_flags_helper() {
        const PAGE: u64 = 0x1000;
        let mut eng = LiveEngine::new();
        assert_eq!(
            eng.map_rm_default_sysmem_with_flags(PAGE, 1, 0, 1, true, true, false),
            Err(status::INVALID_STATE)
        );
        assert_eq!(
            eng.map_rm_default_sysmem(PAGE, 1, 0, 1, true),
            status::INVALID_STATE
        );
        eng.arch_mode = EngineArchMode::Maxwell(ChipId::Gm204);
        assert_eq!(
            eng.map_rm_default_sysmem_with_flags(PAGE, 1, 0, 1, false, true, false),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            eng.map_rm_default_sysmem(PAGE, 1, 0, 1, false),
            status::NOT_SUPPORTED
        );
    }
}
