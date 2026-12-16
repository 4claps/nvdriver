//! PCI probe's Rust-owned preparation state. This is not engine readiness.
use crate::dma::LinuxDma;
use core::{
    cell::{Cell, UnsafeCell},
    ffi::c_void,
    mem,
    ptr::{self, NonNull},
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};
use nv_rs_core::hardware::{self, BootRegisters};
unsafe extern "C" {
    fn nv_rs_pci_retain_devinit_dma(pci: *mut c_void);
    fn nv_rs_pci_drain_removed_dma(pci: *mut c_void) -> i32;
    fn nv_rs_pci_power_get(pci: *mut c_void) -> i32;
    fn nv_rs_pci_power_put(pci: *mut c_void);
    fn nv_rs_gpu_module_get() -> bool;
    fn nv_rs_gpu_module_put();
    fn nv_rs_gpu_module_init_committed() -> bool;
    fn nv_rs_is_runtime_kthread() -> bool;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_write32_unless_suspend_revoked(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_dsn(pci: *mut c_void) -> u64;
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_bar0_info(
        pci: *mut c_void,
        mapped: *mut u64,
        physical: *mut u64,
        bytes: *mut u64,
    ) -> i32;
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProbeInfo {
    pub vendor: u16,
    pub device: u16,
    pub subvendor: u16,
    pub subdevice: u16,
    pub boot0: u32,
    pub boot1: u32,
    pub boot42: u32,
}
/// Immutable facts captured from this driver's actual retained Linux PCI
/// device before publication. The GPU ID is distinct from an RM instance or
/// device-group ID, and from the private generation-tagged storage key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciIdentity {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub is_virtfn: bool,
}
impl PciIdentity {
    /// Exact580 gpuGenerate32BitId value and gpuEncodeDomainBusDevice layout.
    /// Function is deliberately not encoded. The original high-domain Hyper-V
    /// diagnostic is a separate registration prerequisite, not executed here.
    pub const fn gpu_id(self) -> u32 {
        ((self.domain & 0xffff) << 16) | ((self.bus as u32) << 8) | self.slot as u32
    }
    pub const fn domain_bus_device(self) -> u64 {
        ((self.domain as u64) << 32) | ((self.bus as u64) << 8) | self.slot as u64
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DevinitProgress {
    Fresh,
    Idle,
    LaunchIncomplete,
    BusPending,
    DmaRetained,
}

/// Pending GV100 PMU VOLT rollback state when an operator-requested `v100_p0_volt_uv`
/// override raised the LOGIC rail and teardown could not safely finish stepping it back
/// down to `target_uv` (e.g. because P0 clock restore stayed incomplete or a PMU RPC failed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingPmuVoltRestore {
    pub cur_uv: u32,
    pub target_uv: u32,
}

pub struct KernelGpu {
    // One base reference belongs to the PCI driver until removal's last action.
    lifetime: AtomicU32,
    pm: PmState,
    cleanup: Option<Cleanup>,
    pci: NonNull<c_void>,
    dma: Option<LinuxDma>,
    retained_devinit_dma: Cell<Option<LinuxDma>>,
    devinit_progress: Cell<DevinitProgress>,
    boot: BootRegisters,
    device: u16,
    architecture: u32,
    implementation: u32,
    pci_identity: Option<PciIdentity>,
    pci_dsn: u64,
    // Only the actual operation mutex grants mutable access while leases live.
    // The opaque CPU graph contains no GpuLease back to its own containing GPU.
    software: UnsafeCell<Option<SoftwareOwner>>,
    // Retained stock GP100 HBMPLL coefficient (0 = no pending restore) so a failed
    // shutdown restore or unverified tune cannot drop the factory baseline across opens.
    gp100_hbm_baseline: AtomicU32,
    // Monotonic owner generation & verified 128-bit silicon fuse UUID for GV100
    // cross-rebind P0/VOLT recovery authority.
    gv100_owner_gen: u64,
    gv100_silicon_uuid: Cell<Option<[u8; 16]>>,
    gv100_slot_owned: Cell<bool>,
    // Retained GV100 P0 baseline and/or pending PMU VOLT rollback when a session teardown
    // could not confirm full restoration, so a subsequent session or device removal can retry.
    retained_gv100_p0: Cell<Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>>,
    retained_gv100_pmu_volt: Cell<Option<PendingPmuVoltRestore>>,
    retained_gv100_idle_pcie_gen: Cell<Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>>,
}

/// Exact `nv_pm_action_t` values from 580.178.04 `rm_power_management` (`0x6ee4bd0`)
/// and `_nv000816rm`: `0 = HIBERNATE`, `1 = STANDBY`, `2 = RESUME`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmAction {
    Hibernate = 0,
    Standby = 1,
    Resume = 2,
}

impl PmAction {
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Hibernate),
            1 => Some(Self::Standby),
            2 => Some(Self::Resume),
            _ => None,
        }
    }
}

/// Bitflags in `PmState::flags`, matching 580.178.04 `NV_FLAG_SUSPENDED`,
/// `_nv000816rm` hibernate flag (`lVar8 + 0x1e0`), and `_nv000768rm` RTD3
/// runtime-suspended flag (`OBJGPU + 0x95b`).
pub const PM_FLAG_SUSPENDED: u32 = 1 << 0;
pub const PM_FLAG_HIBERNATED: u32 = 1 << 1;
pub const PM_FLAG_RUNTIME_SUSPENDED: u32 = 1 << 2;
pub const PM_FLAG_RUNTIME_ENGINES_SAVED: u32 = 1 << 3;
/// System resume failed before restoring hardware to D0 (device remained in D3hot);
/// preserves suspended state and `restart_runtime` intent so either a subsequent
/// system resume or a runtime PM wakeup retries power-on cleanly.
pub const PM_FLAG_RESUME_FAILED: u32 = 1 << 4;

/// Resume output flag bits returned to the Linux PCI PM adapter.
pub const PM_RESUME_FLAG_FROM_HIBERNATE: u32 = 1 << 0;
pub const PM_RESUME_FLAG_RESTART_RUNTIME: u32 = 1 << 1;
pub const PM_RESUME_FLAG_FROM_SYSTEM: u32 = 1 << 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuspendDecision {
    /// Device is already suspended; `suspend_count` was incremented (nested S3/S4).
    Nested,
    /// Caller must notify modeset suspend, quiesce engines, and save PCI state.
    Perform,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeDecision {
    /// Device is not suspended; no-op.
    AlreadyRunning,
    /// Nested suspend depth decremented but still > 0; stay suspended.
    NestedRemaining,
    /// Caller must restore PCI state, restart engines if requested, finish resume, and notify modeset.
    Perform {
        from_hibernate: bool,
        restart_runtime: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeSuspendDecision {
    Noop,
    Perform,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeResumeDecision {
    Noop,
    Perform { restart_runtime: bool },
}

/// Per-GPU S3/S4 + RTD3 dynamic power management state machine.
pub struct PmState {
    flags: AtomicU32,
    suspend_count: AtomicU32,
    transitions: AtomicU32,
}

impl PmState {
    pub const fn new() -> Self {
        Self {
            flags: AtomicU32::new(0),
            suspend_count: AtomicU32::new(0),
            transitions: AtomicU32::new(0),
        }
    }

    /// Evaluates RTD3 preservation policy via `nv_rs_core::gpu::rtd3_pm::Rtd3PmController`
    /// and records the chosen `VramPreservationMode` in `flags[17:16]`
    /// (1 = SelfRefresh, 2 = EvacuateToSysmem).
    pub fn evaluate_rtd3_policy(&self, used_vram_bytes: u64, active_clients: u32) -> u32 {
        let mut ctrl = nv_rs_core::gpu::rtd3_pm::Rtd3PmController::new();
        let mode = match ctrl.evaluate_rtd3_entry(used_vram_bytes, active_clients) {
            Ok(_) => match ctrl.preservation_mode {
                nv_rs_core::gpu::rtd3_pm::VramPreservationMode::None => 0,
                nv_rs_core::gpu::rtd3_pm::VramPreservationMode::SelfRefresh => 1,
                nv_rs_core::gpu::rtd3_pm::VramPreservationMode::EvacuateToSysmem => 2,
            },
            Err(_) => 0,
        };
        let prev = self.flags.load(Ordering::Acquire);
        self.flags.store(
            (prev & !(0x3 << 16)) | ((mode & 0x3) << 16),
            Ordering::Release,
        );
        mode
    }

    pub fn flags(&self) -> u32 {
        self.flags.load(Ordering::Acquire)
    }

    pub fn is_suspended(&self) -> bool {
        self.flags() & PM_FLAG_SUSPENDED != 0
    }

    pub fn is_runtime_suspended(&self) -> bool {
        self.flags() & PM_FLAG_RUNTIME_SUSPENDED != 0
    }

    pub fn has_resume_failed(&self) -> bool {
        self.flags() & PM_FLAG_RESUME_FAILED != 0
    }

    pub fn suspend_count(&self) -> u32 {
        self.suspend_count.load(Ordering::Acquire)
    }

    pub fn transitions(&self) -> u32 {
        self.transitions.load(Ordering::Acquire)
    }

    /// Mirrors 580.178.04 `nvidia_suspend` (`nv.c:4499-4545`) and `_nv000816rm`.
    pub fn begin_suspend(
        &self,
        action: PmAction,
        runtime_was_active: bool,
    ) -> Result<SuspendDecision, i32> {
        if matches!(action, PmAction::Resume) {
            return Err(-22);
        }
        let cur = self.flags.load(Ordering::Acquire);
        if cur & PM_FLAG_SUSPENDED != 0 {
            if cur & PM_FLAG_RESUME_FAILED != 0 && self.suspend_count.load(Ordering::Acquire) == 0 {
                let mut next = cur & !PM_FLAG_RESUME_FAILED;
                if matches!(action, PmAction::Hibernate) {
                    next |= PM_FLAG_HIBERNATED;
                }
                if runtime_was_active {
                    next |= PM_FLAG_RUNTIME_ENGINES_SAVED;
                }
                self.flags.store(next, Ordering::Release);
                return Ok(SuspendDecision::Nested);
            }
            let incremented =
                self.suspend_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1));
            return match incremented {
                Ok(_) => Ok(SuspendDecision::Nested),
                Err(_) => Err(-75),
            };
        }
        let mut next = PM_FLAG_SUSPENDED;
        if matches!(action, PmAction::Hibernate) {
            next |= PM_FLAG_HIBERNATED;
        }
        if runtime_was_active || (cur & PM_FLAG_RUNTIME_ENGINES_SAVED != 0) {
            next |= PM_FLAG_RUNTIME_ENGINES_SAVED;
        }
        self.flags.store(next, Ordering::Release);
        Ok(SuspendDecision::Perform)
    }

    /// Rolls back a failed `begin_suspend`, matching `nv_pmops_suspend`/`nv_pmops_freeze`.
    pub fn rollback_suspend(&self) {
        self.flags.store(0, Ordering::Release);
        self.suspend_count.store(0, Ordering::Release);
    }

    /// Mirrors 580.178.04 `nvidia_resume` (`nv.c:4575-4594`) and `_nv000816rm`.
    pub fn begin_resume(&self) -> ResumeDecision {
        let cur = self.flags.load(Ordering::Acquire);
        if cur & PM_FLAG_SUSPENDED == 0 {
            return ResumeDecision::AlreadyRunning;
        }
        if self
            .suspend_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            .is_ok()
        {
            return ResumeDecision::NestedRemaining;
        }
        ResumeDecision::Perform {
            from_hibernate: cur & PM_FLAG_HIBERNATED != 0,
            restart_runtime: cur & PM_FLAG_RUNTIME_ENGINES_SAVED != 0,
        }
    }

    pub fn finish_resume(&self) {
        self.flags.store(0, Ordering::Release);
        self.transitions.fetch_add(1, Ordering::AcqRel);
    }

    /// Records that a system resume failed before restoring hardware to D0 (leaving
    /// the GPU in D3hot). Keeps `PM_FLAG_SUSPENDED`, `PM_FLAG_HIBERNATED`, and
    /// `PM_FLAG_RUNTIME_ENGINES_SAVED` intact while setting `PM_FLAG_RESUME_FAILED`
    /// so either a subsequent system resume or a runtime PM wakeup retries power-on.
    pub fn fail_resume(&self) {
        let _ = self
            .flags
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur & PM_FLAG_SUSPENDED != 0 {
                    Some(cur | PM_FLAG_RESUME_FAILED)
                } else {
                    None
                }
            });
    }

    /// Mirrors 580.178.04 `rm_transition_dynamic_power(enter=true)` (`0x6ee4ee0`)
    /// and `_nv000768rm`: returns `-EAGAIN` (`-11`) when active leases hold the GPU.
    pub fn runtime_suspend(
        &self,
        active_refs: u32,
        runtime_was_active: bool,
    ) -> Result<RuntimeSuspendDecision, i32> {
        let cur = self.flags.load(Ordering::Acquire);
        if cur & (PM_FLAG_SUSPENDED | PM_FLAG_RUNTIME_SUSPENDED) != 0 {
            return Ok(RuntimeSuspendDecision::Noop);
        }
        if active_refs > 1 {
            return Err(-11);
        }
        let mut next = cur | PM_FLAG_RUNTIME_SUSPENDED;
        if runtime_was_active {
            next |= PM_FLAG_RUNTIME_ENGINES_SAVED;
        }
        self.flags.store(next, Ordering::Release);
        Ok(RuntimeSuspendDecision::Perform)
    }

    /// Begins RTD3 dynamic runtime resume (`rm_transition_dynamic_power(enter=false)`).
    /// Preserves `PM_FLAG_RUNTIME_SUSPENDED` (or failed system-resume
    /// `PM_FLAG_SUSPENDED | PM_FLAG_RESUME_FAILED`) and `PM_FLAG_RUNTIME_ENGINES_SAVED`
    /// until [`Self::finish_runtime_resume`] commits the transition after PCI power-on
    /// and retained-DMA recovery succeed.
    pub fn begin_runtime_resume(&self) -> RuntimeResumeDecision {
        let cur = self.flags.load(Ordering::Acquire);
        let failed_sys_resume = cur & (PM_FLAG_SUSPENDED | PM_FLAG_RESUME_FAILED)
            == (PM_FLAG_SUSPENDED | PM_FLAG_RESUME_FAILED)
            && self.suspend_count.load(Ordering::Acquire) == 0;
        if !failed_sys_resume
            && (cur & PM_FLAG_SUSPENDED != 0 || cur & PM_FLAG_RUNTIME_SUSPENDED == 0)
        {
            return RuntimeResumeDecision::Noop;
        }
        let restart_runtime = cur & PM_FLAG_RUNTIME_ENGINES_SAVED != 0;
        RuntimeResumeDecision::Perform { restart_runtime }
    }

    /// Commits a runtime resume begun by [`Self::begin_runtime_resume`] after hardware
    /// power-on and retained-DMA recovery have succeeded.
    pub fn finish_runtime_resume(&self) {
        let suspend_count_zero = self.suspend_count.load(Ordering::Acquire) == 0;
        if self
            .flags
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let normal_rtd3 =
                    cur & PM_FLAG_SUSPENDED == 0 && cur & PM_FLAG_RUNTIME_SUSPENDED != 0;
                let failed_sys_resume = suspend_count_zero
                    && cur & (PM_FLAG_SUSPENDED | PM_FLAG_RESUME_FAILED)
                        == (PM_FLAG_SUSPENDED | PM_FLAG_RESUME_FAILED);
                if normal_rtd3 || failed_sys_resume {
                    Some(0)
                } else {
                    None
                }
            })
            .is_ok()
        {
            self.transitions.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Mirrors 580.178.04 `rm_transition_dynamic_power(enter=false)` (`0x6ee4ee0`).
    /// Commits the transition immediately; callers that can fail and leave the device
    /// in D3hot (such as retained-DMA recovery in `nv_rs_pmops_runtime_resume`) must
    /// use [`Self::begin_runtime_resume`] + [`Self::finish_runtime_resume`].
    pub fn runtime_resume(&self) -> RuntimeResumeDecision {
        let decision = self.begin_runtime_resume();
        if matches!(decision, RuntimeResumeDecision::Perform { .. }) {
            self.finish_runtime_resume();
        }
        decision
    }
}
/// Linear private per-device CPU graph. Finish releases the instance only AFTER
/// graph children and DMA have closed; failed phases retain the exact owner.
pub(crate) struct SoftwareOwner {
    pub allocation: NonNull<c_void>,
    pub operations: &'static SoftwareOperations,
}
pub(crate) struct SoftwareOperations {
    pub close_children: unsafe fn(NonNull<c_void>) -> Result<(), i32>,
    pub finish: unsafe fn(NonNull<c_void>) -> Result<(), i32>,
}
/// Internal OS-mapping facts, not permission to dereference the kernel address.
/// Actual accesses still go through the owning GPU's checked register backend.
pub struct Bar0Mapping {
    pub kernel_base: core::num::NonZeroU64,
    pub physical: u64,
    pub bytes: u64,
}
const MANAGED: u32 = 1 << 29;
const REMOVED: u32 = 1 << 30;
const CLOSED: u32 = 1 << 31;
const REFERENCES: u32 = MANAGED - 1;
#[derive(Clone, Copy)]
struct Cleanup {
    owner: *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    retry: unsafe extern "C" fn(*mut c_void),
    operation: Option<Operation>,
}
#[derive(Clone, Copy)]
struct Operation {
    lock: unsafe extern "C" fn(*mut c_void) -> i32,
    unlock: unsafe extern "C" fn(*mut c_void),
}
/// Owns GPU storage lifetime, not hardware readiness or an operational GPU lock.
/// It intentionally is not Send/Sync. Leaking it retains storage/resources.
/// Final Drop runs in a live module context: active VFS/probe/removal callback
/// or a worker joined by module exit. !Send alone does not establish that rule.
pub struct GpuLease {
    raw: NonNull<KernelGpu>,
    pinned_module: bool,
}
impl GpuLease {
    /// # Safety
    /// The caller retains this exact same-GPU operation guard and does not
    /// expose or recursively borrow the software cell. The descriptor owns its
    /// allocation, retains failed cleanup, and contains no self-pinning lease.
    pub(crate) unsafe fn install_software(
        &self,
        guard: &mut LockedGpuRegisters,
        owner: SoftwareOwner,
    ) -> Result<(), (i32, SoftwareOwner)> {
        unsafe {
            if !guard.matches_gpu(self) {
                return Err((-19, owner));
            }
            let slot = &mut *(*self.raw.as_ptr()).software.get();
            if slot.is_some() {
                return Err((-17, owner));
            }
            *slot = Some(owner);
            Ok(())
        }
    }
    /// # Safety
    /// Same scoped-exclusive operation contract as install_software. The
    /// returned allocation is internal typed storage, never a UAPI pointer.
    pub(crate) unsafe fn software_allocation(
        &self,
        guard: &mut LockedGpuRegisters,
        operations: &'static SoftwareOperations,
    ) -> Result<NonNull<c_void>, i32> {
        unsafe {
            if !guard.matches_gpu(self) || self.removed() {
                return Err(-19);
            }
            let owner = (&*(*self.raw.as_ptr()).software.get()).as_ref().ok_or(-2)?;
            if !core::ptr::eq(owner.operations, operations) {
                return Err(-22);
            }
            Ok(owner.allocation)
        }
    }
    /// Exact retained storage identity, including probe generation. Two live
    /// leases prevent either allocation from being freed/reused. This grants
    /// no readiness and remains true for leases to the same retired owner.
    pub fn same_owner(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
    /// Snapshot under the same operation guard used for initialization. This
    /// metadata does not retain a mapping after the GPU lease is dropped and
    /// must never be copied to a userspace control response.
    pub fn bar0_mapping(&self) -> Result<Bar0Mapping, i32> {
        if self.removed() {
            return Err(-19);
        }
        let (mut mapped, mut physical, mut bytes) = (0, 0, 0);
        let error = unsafe {
            nv_rs_pci_bar0_info(
                (*self.raw.as_ptr()).pci.as_ptr(),
                &mut mapped,
                &mut physical,
                &mut bytes,
            )
        };
        if error != 0 {
            return Err(error);
        }
        Ok(Bar0Mapping {
            kernel_base: core::num::NonZeroU64::new(mapped).ok_or(-19)?,
            physical,
            bytes,
        })
    }
    pub fn pci_identity(&self) -> Result<PciIdentity, i32> {
        if self.removed() {
            return Err(-19);
        }
        unsafe { (*self.raw.as_ptr()).pci_identity.ok_or(-95) }
    }
    pub fn boot(&self) -> Result<BootRegisters, i32> {
        if self.removed() {
            return Err(-19);
        }
        unsafe { Ok((*self.raw.as_ptr()).boot) }
    }
    /// Returns any retained GP100 HBMPLL baseline still awaiting verified restore.
    pub(crate) fn gp100_hbm_baseline(&self) -> Option<nv_rs_core::gpu::hbm_clock::HbmCoeff> {
        let raw = unsafe {
            (*self.raw.as_ptr())
                .gp100_hbm_baseline
                .load(Ordering::Acquire)
        };
        if raw == 0 {
            None
        } else {
            Some(nv_rs_core::gpu::hbm_clock::HbmCoeff(raw))
        }
    }
    /// Reserves a module-lifetime baseline retention slot BEFORE any GP100 HBMPLL write.
    /// Returns `false` if the retention table is full (caller must leave the GPU at stock).
    pub(crate) fn reserve_gp100_hbm_slot(&self) -> bool {
        unsafe {
            let Some(id) = (*self.raw.as_ptr()).pci_identity else {
                return false;
            };
            let dsn = nv_rs_pci_dsn((*self.raw.as_ptr()).pci.as_ptr());
            let boot0 = (*self.raw.as_ptr()).boot.boot0;
            reserve_gp100_baseline_slot(id, dsn, boot0)
        }
    }
    /// Releases a previously reserved (uncommitted) GP100 HBMPLL retention slot when no
    /// clock change was applied.
    pub(crate) fn release_unused_gp100_hbm_slot(&self) {
        unsafe {
            if (*self.raw.as_ptr())
                .gp100_hbm_baseline
                .load(Ordering::Acquire)
                != 0
            {
                return;
            }
            if let Some(id) = (*self.raw.as_ptr()).pci_identity {
                clear_retained_gp100_baseline(id);
            }
        }
    }
    /// Records the stock GP100 HBMPLL baseline if no unrestored baseline is already retained.
    pub(crate) fn record_gp100_hbm_baseline(&self, coeff: nv_rs_core::gpu::hbm_clock::HbmCoeff) {
        if coeff.0 == 0 {
            return;
        }
        unsafe {
            let _ = (*self.raw.as_ptr()).gp100_hbm_baseline.compare_exchange(
                0,
                coeff.0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            if let Some(id) = (*self.raw.as_ptr()).pci_identity {
                let dsn = nv_rs_pci_dsn((*self.raw.as_ptr()).pci.as_ptr());
                let boot0 = (*self.raw.as_ptr()).boot.boot0;
                let _ = retain_gp100_baseline_for_identity(id, dsn, boot0, coeff.0);
            }
        }
    }
    /// Clears the retained GP100 HBMPLL baseline once hardware restore has been verified.
    pub(crate) fn clear_gp100_hbm_baseline(&self) {
        unsafe {
            (*self.raw.as_ptr())
                .gp100_hbm_baseline
                .store(0, Ordering::Release);
            if let Some(id) = (*self.raw.as_ptr()).pci_identity {
                clear_retained_gp100_baseline(id);
            }
        }
    }
    /// # Safety
    /// storage is pinned until its installed cleanup callback destroys it.
    /// Caller serializes first lookup with PCI removal/close, or holds another
    /// lease. No whole-object &mut reference may coexist with active leases.
    /// Caller executes in an active module context (file/probe/removal, or an
    /// exit-joined worker); release of the final module reference occurs there.
    pub unsafe fn acquire_pinned(storage: *mut KernelGpu) -> Result<Self, i32> {
        unsafe {
            if !valid(storage) {
                return Err(-22);
            }
            let pin_module = !nv_rs_is_runtime_kthread();
            if pin_module && !nv_rs_gpu_module_get() {
                return Err(-19);
            }
            let counter = &*ptr::addr_of!((*storage).lifetime);
            let acquired = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                if state & (REMOVED | CLOSED) != 0
                    || state & REFERENCES == 0
                    || state & REFERENCES == REFERENCES
                    || state & MANAGED == 0
                {
                    None
                } else {
                    Some(state + 1)
                }
            });
            if let Err(state) = acquired {
                if pin_module {
                    nv_rs_gpu_module_put();
                }
                return Err(
                    if state & (REMOVED | CLOSED) != 0 || state & REFERENCES == 0 {
                        -19
                    } else if state & REFERENCES == REFERENCES {
                        -75
                    } else {
                        -95
                    },
                );
            }
            Ok(Self {
                raw: NonNull::new_unchecked(storage),
                pinned_module: pin_module,
            })
        }
    }
    pub fn try_clone(&self) -> Result<Self, i32> {
        unsafe { Self::acquire_pinned(self.raw.as_ptr()) }
    }
    pub fn hardware_ready(&self) -> bool {
        unsafe {
            let p = self.raw.as_ptr();
            (&*ptr::addr_of!((*p).lifetime)).load(Ordering::Acquire) & (REMOVED | CLOSED) == 0
                && (*p).hardware_ready()
        }
    }
    pub fn matches_pci(&self, pci: *mut c_void) -> bool {
        self.pci_token() == pci
    }
    pub(crate) fn pci_token(&self) -> *mut c_void {
        unsafe { (*self.raw.as_ptr()).pci.as_ptr() }
    }
    pub(crate) fn matches_storage(&self, storage: *mut KernelGpu) -> bool {
        self.raw.as_ptr() == storage
    }
    /// Acquire adapter power before entering the RM thread and API phases.
    /// # Safety
    /// The caller holds the device-open gate. Removal joins that gate before
    /// disabling PCI access. The lease pins the PCI owner through power put.
    pub(crate) unsafe fn with_open_power<R>(&self, body: impl FnOnce() -> R) -> Result<R, i32> {
        unsafe {
            self.identity()?;
            let _power = PowerReference::acquire((*self.raw.as_ptr()).pci)?;
            self.identity()?;
            Ok(body())
        }
    }
    /// Immutable boot-derived architecture/implementation admitted at probe.
    /// GV100 uses raw0x14, not RM control-architecture0x140. This does not prove
    /// PF/VF runtime selection, actual HAL factory construction, or readiness.
    pub fn identity(&self) -> Result<(u32, u32), i32> {
        if self.removed() {
            return Err(-19);
        }
        unsafe {
            let gpu = self.raw.as_ptr();
            Ok(((*gpu).architecture, (*gpu).implementation))
        }
    }
    pub(crate) fn device(&self) -> Result<u16, i32> {
        if self.removed() {
            return Err(-19);
        }
        Ok(unsafe { (*self.raw.as_ptr()).device })
    }
    fn removed(&self) -> bool {
        unsafe {
            (&*ptr::addr_of!((*self.raw.as_ptr()).lifetime)).load(Ordering::Acquire)
                & (REMOVED | CLOSED)
                != 0
        }
    }
    /// Acquire an owned process-context register backend. The GPU cleanup
    /// owner retains its PCI lease until this cloned GPU/module lease drains.
    /// This does not establish engine readiness or acquire a HAL operation lock.
    ///
    /// # Safety
    /// Caller selects the actual physical HAL and holds its operation/access
    /// policy lock for subsequent register sequences. Register writes must be
    /// valid for actual GPU initialization/mapping/IRQ state; this guard grants
    /// lifetime only. Removal must quiesce engines/IRQs before owner teardown.
    /// Preserve an active module execution context through final guard Drop,
    /// exactly as required for the underlying GpuLease.
    pub unsafe fn register_io(&self) -> Result<GpuRegisters, i32> {
        let gpu = self.try_clone()?;
        Ok(GpuRegisters { gpu })
    }
    /// Acquire this owner's process-context sequence mutex and an owned GPU
    /// lease. Removal blocks new acquisitions, then drains this mutex before
    /// marking PCI removed. Recursive acquisition on the same task is forbidden.
    ///
    /// # Safety
    /// Same actual HAL/access-policy and module-context requirements as
    /// register_io. The mutex serializes this owner's operations only; it is
    /// not the original RM global/multi-GPU lock hierarchy or a readiness token.
    /// Must run in sleepable context, with no spinlock or RCU read-side section.
    /// Drop must occur on the acquiring task. Registry/operation/PCI lock order
    /// must be consistent; do not acquire a removal-held registry lock inside.
    pub unsafe fn lock_register_io(&self) -> Result<LockedGpuRegisters, i32> {
        unsafe {
            let registers = self.register_io()?;
            let cleanup = (*registers.gpu.raw.as_ptr()).cleanup.ok_or(-95)?;
            let operation = cleanup.operation.ok_or(-95)?;
            let status = (operation.lock)(cleanup.owner);
            if status != 0 {
                return Err(status);
            }
            // Acquisition may have slept while removal marked GPU removed.
            if registers.gpu.removed() {
                (operation.unlock)(cleanup.owner);
                return Err(-19);
            }
            Ok(LockedGpuRegisters {
                registers,
                owner: cleanup.owner,
                unlock: operation.unlock,
            })
        }
    }
}

pub struct LockedGpuRegisters {
    registers: GpuRegisters,
    owner: *mut c_void,
    unlock: unsafe extern "C" fn(*mut c_void),
}
struct PowerReference(NonNull<c_void>);
impl PowerReference {
    unsafe fn acquire(pci: NonNull<c_void>) -> Result<Self, i32> {
        unsafe {
            let status = nv_rs_pci_power_get(pci.as_ptr());
            if status != 0 {
                return Err(status);
            }
            Ok(Self(pci))
        }
    }
}
impl Drop for PowerReference {
    fn drop(&mut self) {
        unsafe { nv_rs_pci_power_put(self.0.as_ptr()) };
    }
}

impl LockedGpuRegisters {
    /// Execute a sleepable adapter operation under a temporary PCI runtime
    /// power reference. The reference is always released before unlocking.
    /// # Safety
    /// The caller has admitted this device for PCI runtime resume. Hardware
    /// callbacks must not reacquire this operation mutex. This does not
    /// establish GPU engine readiness or implement the RM power policy.
    pub unsafe fn with_power<R>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, i32> {
        unsafe {
            self.registers.gpu.identity()?;
            let pci = (*self.registers.gpu.raw.as_ptr()).pci;
            let _power = PowerReference::acquire(pci)?;
            self.registers.gpu.identity()?;
            Ok(operation(self))
        }
    }

    /// Exact retained owner identity only; this grants no hardware readiness.
    pub fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        self.registers.gpu.same_owner(gpu)
    }
    pub(crate) fn pci_token(&self) -> *mut c_void {
        self.registers.gpu.pci_token()
    }
    pub(crate) fn devinit_progress(&self) -> &Cell<DevinitProgress> {
        unsafe { &(*self.registers.gpu.raw.as_ptr()).devinit_progress }
    }
    pub(crate) fn retain_devinit_dma(&mut self, dma: LinuxDma) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_devinit_dma.set(Some(dma));
            (*gpu).devinit_progress.set(DevinitProgress::DmaRetained);
            nv_rs_pci_retain_devinit_dma((*gpu).pci.as_ptr());
        }
    }
    /// Retries claiming any waiting durable GV100 recovery record for this die if the
    /// probe-time fuse read failed transiently, without allocating a brand-new slot.
    pub(crate) fn try_claim_retained_gv100_recovery(&mut self) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            if (*gpu).gv100_slot_owned.get()
                || (*gpu).boot.boot0 != nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100
                || !has_any_waiting_gv100_recovery()
            {
                return;
            }
            let uuid = read_or_cached_gv100_silicon_uuid(gpu);
            let (p0, volt, pcie, claimed) = claim_retained_gv100_recovery_payload_on_probe(
                uuid,
                (*gpu).boot.boot0,
                (*gpu).gv100_owner_gen,
            );
            if claimed {
                (*gpu).gv100_slot_owned.set(true);
                if p0.is_some() && (*gpu).retained_gv100_p0.get().is_none() {
                    (*gpu).retained_gv100_p0.set(p0);
                }
                if volt.is_some() && (*gpu).retained_gv100_pmu_volt.get().is_none() {
                    (*gpu).retained_gv100_pmu_volt.set(volt);
                }
                if pcie.is_some() && (*gpu).retained_gv100_idle_pcie_gen.get().is_none() {
                    (*gpu).retained_gv100_idle_pcie_gen.set(pcie);
                }
            }
        }
    }
    /// Secures a verified 128-bit hardware silicon identity and reserves recovery capacity
    /// in `RETAINED_GV100_RECOVERY` BEFORE any GV100 P0 clock or PMU VOLT write.
    ///
    /// Returns `false` if this card's silicon UUID cannot be verified or all 32 recovery
    /// slots are occupied by other GPUs; callers must leave the GPU untuned on `false`.
    pub(crate) fn reserve_gv100_recovery_slot(&mut self) -> bool {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            if (*gpu).boot.boot0 != nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100 {
                return false;
            }
            if (*gpu).gv100_slot_owned.get() {
                return is_gv100_slot_owned_by((*gpu).gv100_owner_gen);
            }
            let Some(uuid) = read_or_cached_gv100_silicon_uuid(gpu) else {
                return false;
            };
            let (ok, p0, volt, pcie) = reserve_gv100_recovery_payload_for_owner(
                uuid,
                (*gpu).boot.boot0,
                (*gpu).gv100_owner_gen,
            );
            if ok {
                (*gpu).gv100_slot_owned.set(true);
                if p0.is_some() && (*gpu).retained_gv100_p0.get().is_none() {
                    (*gpu).retained_gv100_p0.set(p0);
                }
                if volt.is_some() && (*gpu).retained_gv100_pmu_volt.get().is_none() {
                    (*gpu).retained_gv100_pmu_volt.set(volt);
                }
                if pcie.is_some() && (*gpu).retained_gv100_idle_pcie_gen.get().is_none() {
                    (*gpu).retained_gv100_idle_pcie_gen.set(pcie);
                }
            }
            ok
        }
    }
    /// Releases a clean GV100 recovery reservation (and its `THIS_MODULE` pin) once
    /// teardown has confirmed that both P0 clocks and PMU VOLT are back at baseline.
    /// Leaves the slot and module pin intact if any P0 or PMU VOLT recovery remains pending.
    #[inline(never)]
    pub(crate) fn release_clean_gv100_recovery_slot(&mut self) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            if !(*gpu).gv100_slot_owned.get()
                || (*gpu).retained_gv100_p0.get().is_some()
                || (*gpu).retained_gv100_pmu_volt.get().is_some()
                || (*gpu).retained_gv100_idle_pcie_gen.get().is_some()
            {
                return;
            }
            handoff_gv100_recovery_at_removal((*gpu).gv100_owner_gen, None, None, None);
            (*gpu).gv100_slot_owned.set(false);
        }
    }
    /// Retires any superseded GV100 recovery record (and releases its `THIS_MODULE` pin)
    /// for this verified physical die after a hardware cold reset (`REG_DEVINIT_COMPLETED`
    /// bit 1 observed clear before Devinit).
    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    pub(crate) fn retire_gv100_recovery_after_verified_reset(&mut self) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            if (*gpu).boot.boot0 != nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100 {
                return;
            }
            if !(*gpu).gv100_slot_owned.get() {
                if !has_any_waiting_gv100_recovery() {
                    return;
                }
                let uuid = read_or_cached_gv100_silicon_uuid(gpu);
                retire_waiting_gv100_recovery_after_verified_reset(
                    uuid,
                    (*gpu).boot.boot0,
                    (*gpu).gv100_owner_gen,
                );
                return;
            }
            (*gpu).retained_gv100_p0.set(None);
            (*gpu).retained_gv100_pmu_volt.set(None);
            (*gpu).retained_gv100_idle_pcie_gen.set(None);
            self.release_clean_gv100_recovery_slot();
        }
    }
    pub(crate) fn retained_gv100_p0(&self) -> Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State> {
        unsafe { (*self.registers.gpu.raw.as_ptr()).retained_gv100_p0.get() }
    }
    pub(crate) fn retain_gv100_p0(&mut self, saved: nv_rs_core::gpu::gv100_p0_boost::SavedP0State) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_gv100_p0.set(Some(saved));
            sync_durable_gv100_recovery(gpu);
        }
    }
    pub(crate) fn clear_retained_gv100_p0(&mut self) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_gv100_p0.set(None);
            sync_durable_gv100_recovery(gpu);
        }
    }
    pub(crate) fn retained_gv100_pmu_volt(&self) -> Option<PendingPmuVoltRestore> {
        unsafe {
            (*self.registers.gpu.raw.as_ptr())
                .retained_gv100_pmu_volt
                .get()
        }
    }
    pub(crate) fn retain_gv100_pmu_volt(&mut self, pending: PendingPmuVoltRestore) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_gv100_pmu_volt.set(Some(pending));
            sync_durable_gv100_recovery(gpu);
        }
    }
    pub(crate) fn clear_retained_gv100_pmu_volt(&mut self) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_gv100_pmu_volt.set(None);
            sync_durable_gv100_recovery(gpu);
        }
    }
    pub(crate) fn retained_gv100_idle_pcie_gen(
        &self,
    ) -> Option<nv_rs_core::gpu::pcie_bif::PcieSpeed> {
        unsafe {
            (*self.registers.gpu.raw.as_ptr())
                .retained_gv100_idle_pcie_gen
                .get()
        }
    }
    pub(crate) fn retain_gv100_idle_pcie_gen(
        &mut self,
        speed: nv_rs_core::gpu::pcie_bif::PcieSpeed,
    ) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_gv100_idle_pcie_gen.set(Some(speed));
            sync_durable_gv100_recovery(gpu);
        }
    }
    pub(crate) fn clear_retained_gv100_idle_pcie_gen(&mut self) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_gv100_idle_pcie_gen.set(None);
            sync_durable_gv100_recovery(gpu);
        }
    }
    pub(crate) fn probe_inputs(&self) -> Result<(PciIdentity, BootRegisters), i32> {
        Ok((
            self.registers.gpu.pci_identity()?,
            self.registers.gpu.boot()?,
        ))
    }
    pub fn read(&mut self, offset: u32) -> Result<u32, i32> {
        self.registers.read(offset)
    }
    pub fn write(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        self.registers.write(offset, value)
    }
    pub fn write_unless_suspend_revoked(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        self.registers.write_unless_suspend_revoked(offset, value)
    }
}
impl Drop for LockedGpuRegisters {
    fn drop(&mut self) {
        // Rust drops registers afterwards: release the embedded C mutex before
        // the final GPU lease can destroy its containing owner/storage.
        unsafe { (self.unlock)(self.owner) }
    }
}
impl nv_rs_core::gpu::registers::RegisterIo for LockedGpuRegisters {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        self.read(offset).map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        self.write(offset, value)
            .map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
}

/// Owns GPU storage, the transitive PCI lease and module code through every
/// process-context MMIO call. No raw PCI pointer or escaping LinuxPci lease is
/// exposed. Non-Send/non-Sync, like its GpuLease. Same final module-context
/// contract as GpuLease applies to Drop. HAL/RMW serialization stays required.
pub struct GpuRegisters {
    gpu: GpuLease,
}
impl GpuRegisters {
    pub fn read(&mut self, offset: u32) -> Result<u32, i32> {
        if self.gpu.removed() {
            return Err(-19);
        }
        let pci = unsafe { (*self.gpu.raw.as_ptr()).pci.as_ptr() };
        let mut value = 0;
        let status = unsafe { nv_rs_pci_read32(pci, u64::from(offset), &mut value) };
        if status == 0 {
            Ok(value)
        } else {
            Err(status)
        }
    }
    pub fn write(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        self.write_through(nv_rs_pci_write32, offset, value)
    }
    pub fn write_unless_suspend_revoked(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        self.write_through(nv_rs_pci_write32_unless_suspend_revoked, offset, value)
    }
    /// One BAR0 write through the C adapter's `write`: -ENODEV once the GPU is removed, else its status.
    fn write_through(
        &mut self,
        write: unsafe extern "C" fn(*mut c_void, u64, u32) -> i32,
        offset: u32,
        value: u32,
    ) -> Result<(), i32> {
        if self.gpu.removed() {
            return Err(-19);
        }
        let pci = unsafe { (*self.gpu.raw.as_ptr()).pci.as_ptr() };
        match unsafe { write(pci, u64::from(offset), value) } {
            0 => Ok(()),
            error => Err(error),
        }
    }
}
impl nv_rs_core::gpu::registers::RegisterIo for GpuRegisters {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        self.read(offset).map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        self.write(offset, value)
            .map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
}
impl Drop for GpuLease {
    fn drop(&mut self) {
        unsafe {
            release(self.raw.as_ptr());
            if self.pinned_module {
                nv_rs_gpu_module_put();
            }
        }
    }
}
/// Caller consumes exactly one live reference and makes no further storage access.
unsafe fn release(storage: *mut KernelGpu) {
    unsafe {
        let previous = (&*ptr::addr_of!((*storage).lifetime)).fetch_sub(1, Ordering::AcqRel);
        if previous & REFERENCES == 1 && previous & REMOVED != 0 {
            finish_removed(storage);
        }
    }
}
unsafe fn finish_removed(storage: *mut KernelGpu) {
    unsafe {
        let Ok(prev_state) = (&*ptr::addr_of!((*storage).lifetime)).try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |state| {
                if state & CLOSED == 0 && state & REMOVED != 0 && state & REFERENCES == 0 {
                    Some(state | CLOSED)
                } else {
                    None
                }
            },
        ) else {
            return;
        };
        let managed = prev_state & MANAGED;
        // No live lease or driver reference exists now. Only here may &mut form.
        let result = (&mut *storage).close_resources();
        let cleanup = (*storage).cleanup;
        if result.is_ok() {
            ptr::drop_in_place(storage);
            if let Some(c) = cleanup {
                (c.destroy)(c.owner);
            }
        } else {
            // Transfer a reference to the cleanup worker before scheduling it.
            (&*ptr::addr_of!((*storage).lifetime))
                .store(managed | REMOVED | 1, Ordering::Release);
            if let Some(c) = cleanup {
                (c.retry)(c.owner);
            }
        }
    }
}
impl KernelGpu {
    /// # Safety
    /// pci is an owning Linux nv_rs_pci lease for the device described by info.
    /// The caller serializes probe/remove and has not enabled engine DMA/IRQs.
    pub unsafe fn prepare(pci: *mut c_void, info: ProbeInfo) -> Result<Self, i32> {
        unsafe {
            if pci.is_null()
                || info.vendor != 0x10de
                || hardware::product(info.device, info.subvendor, info.subdevice).is_none()
            {
                return Err(-19);
            }
            if info.boot0 == u32::MAX
                || (info.boot0 >> 20) == 0xbad
                || info.boot42 == u32::MAX
                || (info.boot42 >> 20) == 0xbad
            {
                return Err(-19);
            }
            let architecture = (info.boot42 >> 24) & 63;
            let implementation = (info.boot42 >> 20) & 15;
            let soc = hardware::soc_key(info.boot0);
            // Tuple admission does not establish a live HAL factory or hardware
            // state. Never fabricate factory slots/readiness from this match.
            if !hardware::CHIPS.iter().any(|t| {
                if t.soc == 0 {
                    info.boot42 != 0
                        && t.architecture != 0
                        && t.architecture == architecture
                        && t.implementation == implementation
                } else {
                    t.soc == soc
                }
            }) {
                return Err(-95);
            }
            // Original PCI probe begins with a conservative 32-bit DMA mask. A
            // verified chip/platform capability must widen it before wider use.
            let dma = LinuxDma::from_owned_pci(pci, 32).map_err(|e| e.0)?;
            Ok(Self {
                lifetime: AtomicU32::new(1),
                pm: PmState::new(),
                cleanup: None,
                pci: NonNull::new_unchecked(pci),
                dma: Some(dma),
                retained_devinit_dma: Cell::new(None),
                devinit_progress: Cell::new(DevinitProgress::Fresh),
                boot: BootRegisters {
                    boot0: info.boot0,
                    boot1: info.boot1,
                    boot42: info.boot42,
                },
                device: info.device,
                architecture,
                implementation,
                pci_identity: None,
                pci_dsn: 0,
                software: UnsafeCell::new(None),
                gp100_hbm_baseline: AtomicU32::new(0),
                gv100_owner_gen: NEXT_GV100_OWNER_GEN.fetch_add(1, Ordering::Relaxed),
                gv100_silicon_uuid: Cell::new(None),
                gv100_slot_owned: Cell::new(false),
                retained_gv100_p0: Cell::new(None),
                retained_gv100_pmu_volt: Cell::new(None),
                retained_gv100_idle_pcie_gen: Cell::new(None),
            })
        }
    }
    pub fn close(&mut self) -> Result<(), i32> {
        // For ordinary exclusively-owned Rust values only. Pinned C storage
        // uses nv_rs_gpu_close, which checks references BEFORE forming &mut.
        if self.cleanup.is_some() {
            return Err(-16);
        }
        claim_base_close(&self.lifetime)?;
        let result = self.close_resources();
        if result.is_err() {
            self.lifetime.store(1, Ordering::Release);
        }
        result
    }
    fn close_resources(&mut self) -> Result<(), i32> {
        let pending_hbm = self.gp100_hbm_baseline.load(Ordering::Acquire);
        if pending_hbm != 0 {
            let dsn = if self.pci_dsn != 0 {
                self.pci_dsn
            } else {
                unsafe { nv_rs_pci_dsn(self.pci.as_ptr()) }
            };
            let retained = match self.pci_identity {
                Some(id) => {
                    retain_gp100_baseline_for_identity(id, dsn, self.boot.boot0, pending_hbm)
                }
                None => false,
            };
            if !retained {
                // Never free the only copy of an unrestored stock coefficient if retention failed.
                return Err(-5);
            }
        }
        // Hand off any still-owned GV100 recovery slot once if removal did not already
        // consume it (e.g. direct close without `nv_rs_gpu_retry_gv100_p0_restore`).
        // Because capacity is pre-reserved before any P0/VOLT write and ownership is
        // guarded by `gv100_owner_gen`, this releases clean reservations, preserves pending
        // state without blocking DMA teardown, and can never republish after a newer owner
        // has claimed the slot.
        if self.gv100_slot_owned.replace(false) {
            let pending_p0 = self.retained_gv100_p0.take();
            let pending_volt = self.retained_gv100_pmu_volt.take();
            let pending_pcie = self.retained_gv100_idle_pcie_gen.take();
            handoff_gv100_recovery_at_removal(
                self.gv100_owner_gen,
                pending_p0,
                pending_volt,
                pending_pcie,
            );
        }
        if let Some(owner) = self.software.get_mut().as_ref() {
            unsafe { (owner.operations.close_children)(owner.allocation)? };
        }
        self.close_dma()?;
        if let Some(owner) = self.software.get_mut().as_ref() {
            unsafe { (owner.operations.finish)(owner.allocation)? };
            *self.software.get_mut() = None;
        }
        Ok(())
    }
    fn close_dma(&mut self) -> Result<(), i32> {
        if let Some(dma) = self.retained_devinit_dma.get_mut().as_mut() {
            let status = unsafe { nv_rs_pci_drain_removed_dma(self.pci.as_ptr()) };
            if status != 0 {
                return Err(status);
            }
            unsafe { dma.force_close() }.map_err(|error| error.0)?;
            self.retained_devinit_dma.set(None);
        }
        let Some(dma) = self.dma.take() else {
            return Ok(());
        };
        match dma.close() {
            Ok(()) => Ok(()),
            Err(failure) => {
                self.dma = Some(failure.backend);
                Err(failure.error.0)
            }
        }
    }
    pub const fn hardware_ready(&self) -> bool {
        false
    }
    pub const fn boot(&self) -> BootRegisters {
        self.boot
    }
    pub const fn device(&self) -> u16 {
        self.device
    }
    pub const fn architecture(&self) -> (u32, u32) {
        (self.architecture, self.implementation)
    }
    /// Writes `self` field-by-field into uninitialized `storage` so LLVM never
    /// synthesizes a bulk `memcpy` call (forbidden by the kernel module gate).
    unsafe fn write_into(self, storage: *mut Self) {
        unsafe {
            ptr::write(ptr::addr_of_mut!((*storage).lifetime), self.lifetime);
            ptr::write(ptr::addr_of_mut!((*storage).pm), self.pm);
            ptr::write(ptr::addr_of_mut!((*storage).cleanup), self.cleanup);
            ptr::write(ptr::addr_of_mut!((*storage).pci), self.pci);
            ptr::write(ptr::addr_of_mut!((*storage).dma), self.dma);
            ptr::write(
                ptr::addr_of_mut!((*storage).retained_devinit_dma),
                self.retained_devinit_dma,
            );
            ptr::write(ptr::addr_of_mut!((*storage).devinit_progress), self.devinit_progress);
            ptr::write(ptr::addr_of_mut!((*storage).boot), self.boot);
            ptr::write(ptr::addr_of_mut!((*storage).device), self.device);
            ptr::write(
                ptr::addr_of_mut!((*storage).architecture),
                self.architecture,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).implementation),
                self.implementation,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).pci_identity),
                self.pci_identity,
            );
            ptr::write(ptr::addr_of_mut!((*storage).pci_dsn), self.pci_dsn);
            ptr::write(ptr::addr_of_mut!((*storage).software), self.software);
            ptr::write(
                ptr::addr_of_mut!((*storage).gp100_hbm_baseline),
                self.gp100_hbm_baseline,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).gv100_owner_gen),
                self.gv100_owner_gen,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).gv100_silicon_uuid),
                self.gv100_silicon_uuid,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).gv100_slot_owned),
                self.gv100_slot_owned,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).retained_gv100_p0),
                self.retained_gv100_p0,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).retained_gv100_pmu_volt),
                self.retained_gv100_pmu_volt,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).retained_gv100_idle_pcie_gen),
                self.retained_gv100_idle_pcie_gen,
            );
        }
    }
}

/// # Safety
/// The C probe exclusively owns valid initialized storage, before publishing
/// any registry entry or exposing a lease. Facts come from its retained PCI
/// device. No lookup or other reference to storage may race this initialization.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_set_probe_identity(
    storage: *mut KernelGpu,
    domain: u32,
    bus: u32,
    slot: u32,
    function: u32,
    flags: u32,
) -> i32 {
    unsafe {
        if !valid(storage) || bus > 255 || slot > 31 || function > 7 || flags & !1 != 0 {
            return -22;
        }
        if (*storage).lifetime.load(Ordering::Acquire) & !MANAGED != 1 {
            return -16;
        }
        if (*storage).pci_identity.is_some() {
            return -17;
        }
        let id = PciIdentity {
            domain,
            bus: bus as u8,
            slot: slot as u8,
            function: function as u8,
            is_virtfn: flags & 1 != 0,
        };
        (*storage).pci_identity = Some(id);
        let dsn = nv_rs_pci_dsn((*storage).pci.as_ptr());
        (*storage).pci_dsn = dsn;
        let boot0 = (*storage).boot.boot0;
        let retained = load_retained_gp100_baseline_verified(id, dsn, boot0);
        if retained != 0 {
            let _ = (&*ptr::addr_of!((*storage).gp100_hbm_baseline)).compare_exchange(
                0,
                retained,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        if boot0 == nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100
            && has_any_waiting_gv100_recovery()
        {
            let silicon_uuid = read_or_cached_gv100_silicon_uuid(storage);
            let mut devinit_word = 0u32;
            let verified_cold_reset = nv_rs_pci_read32(
                (*storage).pci.as_ptr(),
                u64::from(nv_rs_core::gpu::vbios_devinit::REG_DEVINIT_COMPLETED),
                &mut devinit_word,
            ) == 0
                && is_verified_cold_reset_word(devinit_word);
            if verified_cold_reset {
                retire_waiting_gv100_recovery_after_verified_reset(
                    silicon_uuid,
                    boot0,
                    (*storage).gv100_owner_gen,
                );
            } else {
                let (retained_p0, retained_volt, retained_pcie, claimed) =
                    claim_retained_gv100_recovery_payload_on_probe(
                        silicon_uuid,
                        boot0,
                        (*storage).gv100_owner_gen,
                    );
                if claimed {
                    (*storage).gv100_slot_owned.set(true);
                    if retained_p0.is_some() {
                        (*storage).retained_gv100_p0.set(retained_p0);
                    }
                    if retained_volt.is_some() {
                        (*storage).retained_gv100_pmu_volt.set(retained_volt);
                    }
                    if retained_pcie.is_some() {
                        (*storage).retained_gv100_idle_pcie_gen.set(retained_pcie);
                    }
                }
            }
        }
        0
    }
}
fn claim_base_close(counter: &AtomicU32) -> Result<(), i32> {
    counter
        .compare_exchange(1, CLOSED, Ordering::AcqRel, Ordering::Acquire)
        .map(|_| ())
        .map_err(|state| if state & CLOSED != 0 { -22 } else { -16 })
}
fn valid<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize).is_multiple_of(mem::align_of::<T>())
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_state_size() -> usize {
    mem::size_of::<KernelGpu>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_state_align() -> usize {
    mem::align_of::<KernelGpu>()
}
/// # Safety
/// Pointers refer to correctly sized kernel allocations; storage is uninitialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_prepare(
    pci: *mut c_void,
    info: *const ProbeInfo,
    storage: *mut KernelGpu,
) -> i32 {
    unsafe {
        if !valid(info) || !valid(storage) {
            return -22;
        }
        match KernelGpu::prepare(pci, ptr::read(info)) {
            Ok(gpu) => {
                gpu.write_into(storage);
                0
            }
            Err(error) => error,
        }
    }
}
/// # Safety
/// Same storage/PCI contract as prepare; owner callbacks remain live until the
/// final GPU reference is destroyed, and destroy frees this pinned storage.
/// Optional lock/unlock are supplied as a pair. A nonzero lock result must not
/// retain its mutex; success must remain locked until the matching unlock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_prepare_owned(
    pci: *mut c_void,
    info: *const ProbeInfo,
    storage: *mut KernelGpu,
    owner: *mut c_void,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    retry: Option<unsafe extern "C" fn(*mut c_void)>,
    lock: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    unlock: Option<unsafe extern "C" fn(*mut c_void)>,
) -> i32 {
    unsafe {
        if !valid(info) || !valid(storage) || owner.is_null() {
            return -22;
        }
        let (Some(destroy), Some(retry)) = (destroy, retry) else {
            return -22;
        };
        let operation = match (lock, unlock) {
            (Some(lock), Some(unlock)) => Some(Operation { lock, unlock }),
            (None, None) => None,
            _ => return -22,
        };
        match KernelGpu::prepare(pci, ptr::read(info)) {
            Ok(mut gpu) => {
                gpu.lifetime = AtomicU32::new(MANAGED | 1);
                gpu.cleanup = Some(Cleanup {
                    owner,
                    destroy,
                    retry,
                    operation,
                });
                gpu.write_into(storage);
                0
            }
            Err(error) => error,
        }
    }
}
/// # Safety
/// Storage is live through a base reference or lease; caller serializes legacy
/// base close with first lookup. Managed owner storage always returns Busy and
/// must use owner_remove/final-reference cleanup. Unmanaged quiescent storage
/// may be destroyed on success. No &mut is formed on the Busy path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_close(storage: *mut KernelGpu) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        if (*storage).cleanup.is_some() {
            return -16;
        }
        if let Err(e) = claim_base_close(&*ptr::addr_of!((*storage).lifetime)) {
            return e;
        }
        match (&mut *storage).close_resources() {
            Ok(()) => {
                ptr::drop_in_place(storage);
                0
            }
            Err(e) => {
                (&*ptr::addr_of!((*storage).lifetime)).store(1, Ordering::Release);
                e
            }
        }
    }
}
/// # Safety
/// Called only during exclusive probe setup before publishing storage/leases.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_set_cleanup(
    storage: *mut KernelGpu,
    owner: *mut c_void,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    retry: Option<unsafe extern "C" fn(*mut c_void)>,
) -> i32 {
    unsafe {
        if !valid(storage) || owner.is_null() {
            return -22;
        }
        let (Some(destroy), Some(retry)) = (destroy, retry) else {
            return -22;
        };
        if (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire) != 1 {
            return -16;
        }
        if (*storage).cleanup.is_some() {
            return -16;
        }
        ptr::write(
            ptr::addr_of_mut!((*storage).cleanup),
            Some(Cleanup {
                owner,
                destroy,
                retry,
                operation: None,
            }),
        );
        (&*ptr::addr_of!((*storage).lifetime)).store(MANAGED | 1, Ordering::Release);
        0
    }
}
/// # Safety
/// Driver still owns its base reference. Blocks new acquisitions/readiness.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_mark_removed(storage: *mut KernelGpu) {
    unsafe {
        (&*ptr::addr_of!((*storage).lifetime)).fetch_or(REMOVED, Ordering::AcqRel);
    }
}
/// # Safety
/// PCI/IRQ access has been quiesced/marked removed. Consume the driver base
/// reference exactly once, as the caller's LAST access to its cleanup context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_release_driver(storage: *mut KernelGpu) {
    unsafe {
        nv_rs_gpu_mark_removed(storage);
        release(storage);
    }
}
/// # Safety
/// Called by the serialized cleanup worker holding the retained retry reference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_retry_cleanup(storage: *mut KernelGpu) {
    unsafe {
        release(storage);
    }
}

/// The caller retains the PCI token and serializes register access for the operation.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn with_pci_registers<T>(
    pci: *mut c_void,
    op: impl FnOnce(&mut DirectPciRegIo) -> T,
) -> T {
    op(&mut DirectPciRegIo(pci))
}

pub(crate) struct DirectPciRegIo(*mut c_void);

impl nv_rs_core::gpu::registers::RegisterIo for DirectPciRegIo {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        let mut value = 0u32;
        if unsafe { nv_rs_pci_read32(self.0, u64::from(offset), &mut value) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        if unsafe { nv_rs_pci_write32(self.0, u64::from(offset), value) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(())
    }
}

struct RetainedGp100Baseline {
    bdf_key: AtomicU64,
    dsn: AtomicU64,
    boot0: AtomicU32,
    baseline: AtomicU32,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_RETAINED_GP100: RetainedGp100Baseline = RetainedGp100Baseline {
    bdf_key: AtomicU64::new(0),
    dsn: AtomicU64::new(0),
    boot0: AtomicU32::new(0),
    baseline: AtomicU32::new(0),
};

/// Module-lifetime table (32 slots, matching the C runtime owner table) preserving unrestored
/// GP100 stock HBMPLL baselines across PCI removal/re-probe. Recovery on re-probe requires a
/// verified non-zero PCIe Device Serial Number (DSN) and matching `PMC_BOOT_0` so a replacement
/// card at the same PCI BDF can never inherit another card's HBM coefficient.
static RETAINED_GP100_BASELINES: [RetainedGp100Baseline; 32] = [EMPTY_RETAINED_GP100; 32];

const fn gp100_bdf_key(id: PciIdentity) -> u64 {
    (1u64 << 63)
        | ((id.domain as u64) << 16)
        | ((id.bus as u64) << 8)
        | ((id.slot as u64) << 3)
        | (id.function as u64)
}

fn reserve_gp100_baseline_slot(id: PciIdentity, dsn: u64, boot0: u32) -> bool {
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            return true;
        }
    }
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot
            .bdf_key
            .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            slot.baseline.store(0, Ordering::Release);
            return true;
        }
    }
    false
}

fn retain_gp100_baseline_for_identity(id: PciIdentity, dsn: u64, boot0: u32, baseline: u32) -> bool {
    if baseline == 0 {
        return true;
    }
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            let _ = slot
                .baseline
                .compare_exchange(0, baseline, Ordering::AcqRel, Ordering::Acquire);
            return true;
        }
    }
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot
            .bdf_key
            .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            slot.baseline.store(baseline, Ordering::Release);
            return true;
        }
    }
    false
}

/// Imports a retained GP100 baseline ONLY when the newly probed device presents a non-zero
/// PCIe Device Serial Number (DSN) matching the retained record and the same `PMC_BOOT_0`.
/// If the driver cannot establish that the card is the same physical device (absent or
/// mismatched DSN, or different silicon), the stale record is rejected and never applied to
/// a replacement GPU.
fn load_retained_gp100_baseline_verified(id: PciIdentity, dsn: u64, boot0: u32) -> u32 {
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            let stored_dsn = slot.dsn.load(Ordering::Acquire);
            let stored_boot0 = slot.boot0.load(Ordering::Acquire);
            if dsn != 0 && stored_dsn == dsn && stored_boot0 == boot0 {
                return slot.baseline.load(Ordering::Acquire);
            }
            // Cannot verify this card is the same physical device (different card or no DSN):
            // reject and retire the stale BDF record so it is never written to a replacement card.
            slot.baseline.store(0, Ordering::Release);
            slot.dsn.store(0, Ordering::Release);
            slot.boot0.store(0, Ordering::Release);
            slot.bdf_key.store(0, Ordering::Release);
            return 0;
        }
    }
    0
}

fn clear_retained_gp100_baseline(id: PciIdentity) {
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.baseline.store(0, Ordering::Release);
            slot.dsn.store(0, Ordering::Release);
            slot.boot0.store(0, Ordering::Release);
            slot.bdf_key.store(0, Ordering::Release);
            return;
        }
    }
}

#[derive(Clone, Copy)]
struct RetainedGv100Slot {
    occupied: bool,
    owner_gen: u64,
    silicon_uuid: [u8; 16],
    boot0: u32,
    reserved: bool,
    module_pinned: bool,
    p0_baseline: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    pmu_volt: Option<PendingPmuVoltRestore>,
    idle_pcie_gen: Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
}

const EMPTY_RETAINED_GV100: RetainedGv100Slot = RetainedGv100Slot {
    occupied: false,
    owner_gen: 0,
    silicon_uuid: [0u8; 16],
    boot0: 0,
    reserved: false,
    module_pinned: false,
    p0_baseline: None,
    pmu_volt: None,
    idle_pcie_gen: None,
};

struct RetainedGv100Table(UnsafeCell<[RetainedGv100Slot; 32]>);
unsafe impl Sync for RetainedGv100Table {}

/// Module-lifetime table (32 slots, matching `RETAINED_GP100_BASELINES`) preserving
/// unrestored GV100 P0 baselines and pending PMU VOLT rollbacks across `KernelGpu`
/// destruction, PCI removal/re-probe, and PCI bus renumbering/slot swaps.
///
/// GV100 cards do not expose a PCIe Device Serial Number capability (`pci_get_dsn() == 0`),
/// so waiting slots are keyed purely by the 128-bit BAR0 silicon fuse UUID
/// (`try_compute_gpu_uuid_from_fuses`, non-zero) plus `PMC_BOOT_0` (`BOOT0_GV100`), never
/// by PCI BDF. Capacity and a `THIS_MODULE` reference (`nv_rs_gpu_module_get`) are reserved
/// BEFORE any P0/VOLT write: every occupied slot holds exactly one module pin, preventing
/// `rmmod` from entering `module_exit` and discarding the only recovery baseline until the
/// matching die reconciles and teardown confirms both P0 clocks and PMU VOLT are cleanly
/// restored, or a verified hardware cold reset (`REG_DEVINIT_COMPLETED` bit 1 clear) retires
/// the superseded pre-reset record for that verified die. Probing another GPU (or an
/// unreadable PRI bus) never deletes a displaced die's waiting record; a permanently removed
/// die with unrestored clocks/voltage intentionally keeps the module pinned until host
/// reboot, matching `nv_rs_pci_retain_devinit_dma` (`gpu_owner.c`). Active slot mutations
/// and handoffs are authorized solely by monotonic `owner_gen` so a superseded owner can
/// never republish or clear a record after a newer probe has claimed it.
static NEXT_GV100_OWNER_GEN: AtomicU64 = AtomicU64::new(1);
static RETAINED_GV100_LOCK: AtomicBool = AtomicBool::new(false);
static RETAINED_GV100_RECOVERY: RetainedGv100Table =
    RetainedGv100Table(UnsafeCell::new([EMPTY_RETAINED_GV100; 32]));

fn real_gv100_module_get() -> bool {
    // Refuse GV100 tuning/recovery pins until nvidia_rs_init has committed past its
    // final fallible step so an init-error unwind cannot discard an unrestored baseline.
    unsafe { nv_rs_gpu_module_init_committed() && nv_rs_gpu_module_get() }
}

fn real_gv100_module_put() {
    unsafe { nv_rs_gpu_module_put() }
}

struct Gv100RetentionGuard;
impl Gv100RetentionGuard {
    fn lock() -> Self {
        while RETAINED_GV100_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for Gv100RetentionGuard {
    fn drop(&mut self) {
        RETAINED_GV100_LOCK.store(false, Ordering::Release);
    }
}

unsafe fn read_or_cached_gv100_silicon_uuid(gpu: *mut KernelGpu) -> Option<[u8; 16]> {
    unsafe {
        if let Some(u) = (*gpu).gv100_silicon_uuid.get() {
            return Some(u);
        }
        let pci = (*gpu).pci.as_ptr();
        let computed = nv_rs_core::rmapi::gpu::try_compute_gpu_uuid_from_fuses(|off| {
            let mut v = 0u32;
            (nv_rs_pci_read32(pci, off, &mut v) == 0).then_some(v)
        })
        .filter(|u| *u != [0u8; 16]);
        if computed.is_some() {
            (*gpu).gv100_silicon_uuid.set(computed);
        }
        computed
    }
}

fn has_any_waiting_gv100_recovery() -> bool {
    let _guard = Gv100RetentionGuard::lock();
    let slots = unsafe { &*RETAINED_GV100_RECOVERY.0.get() };
    slots.iter().any(|slot| slot.occupied && !slot.reserved)
}

/// Returns `true` when `REG_DEVINIT_COMPLETED` (`0x2240c`) reads a valid non-PRI-error
/// register value with `DEVINIT_COMPLETED_BIT` (bit 1) clear, proving a hardware cold reset
/// wiped prior P0 clock and PMU VOLT overrides.
pub(crate) const fn is_verified_cold_reset_word(word: u32) -> bool {
    word != u32::MAX
        && (word >> 20) != 0xbad
        && (word & nv_rs_core::gpu::vbios_devinit::DEVINIT_COMPLETED_BIT) == 0
}

/// Retires a waiting GV100 recovery record (and releases its `THIS_MODULE` pin) for this
/// verified physical die after a hardware cold reset superseded the pre-reset clock/voltage
/// session. Never touches unverifiable reads, active (`reserved`) slots, newer owners, or
/// any other die's waiting record.
#[inline(never)]
fn retire_waiting_gv100_recovery_after_verified_reset_with_hooks(
    silicon_uuid: Option<[u8; 16]>,
    boot0: u32,
    owner_gen: u64,
    module_put: fn(),
) -> bool {
    if owner_gen == 0 || boot0 != nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100 {
        return false;
    }
    let Some(uuid) = silicon_uuid.filter(|u| *u != [0u8; 16]) else {
        return false;
    };
    let (retired, need_put) = {
        let _guard = Gv100RetentionGuard::lock();
        let slots = unsafe { &mut *RETAINED_GV100_RECOVERY.0.get() };
        let mut outcome = (false, false);
        for slot in slots.iter_mut() {
            if slot.occupied && !slot.reserved && slot.silicon_uuid == uuid && slot.boot0 == boot0 {
                if slot.owner_gen <= owner_gen {
                    let was_pinned = slot.module_pinned;
                    *slot = EMPTY_RETAINED_GV100;
                    outcome = (true, was_pinned);
                }
                break;
            }
        }
        outcome
    };
    if need_put {
        module_put();
    }
    retired
}

fn retire_waiting_gv100_recovery_after_verified_reset(
    silicon_uuid: Option<[u8; 16]>,
    boot0: u32,
    owner_gen: u64,
) -> bool {
    retire_waiting_gv100_recovery_after_verified_reset_with_hooks(
        silicon_uuid,
        boot0,
        owner_gen,
        real_gv100_module_put,
    )
}

fn is_gv100_slot_owned_by(owner_gen: u64) -> bool {
    if owner_gen == 0 {
        return false;
    }
    let _guard = Gv100RetentionGuard::lock();
    let slots = unsafe { &*RETAINED_GV100_RECOVERY.0.get() };
    slots.iter().any(|slot| {
        slot.occupied && slot.owner_gen == owner_gen && slot.reserved && slot.module_pinned
    })
}

/// Reserves a recovery slot and pins `THIS_MODULE` for `owner_gen` before any GV100 P0 or
/// PMU VOLT write.
///
/// Keyed purely by `(silicon_uuid, boot0)`:
/// - Rejects zero/unverifiable `silicon_uuid`, `owner_gen == 0`, or non-GV100 `boot0`.
/// - Refuses if module init has not committed or the module is already unloading
///   (`module_get()` returns `false`).
/// - Reuses an existing waiting slot for the same `(silicon_uuid, boot0)` (inheriting its
///   pending recovery state and existing module pin) or accepts an idempotent call by the
///   same `owner_gen`.
/// - Refuses if a newer owner superseded `owner_gen` or a different live owner holds the
///   same `(silicon_uuid, boot0)` slot.
/// - Never evicts or deletes any other die's waiting record; returns `(false, None, None)`
///   if all 32 slots are occupied so callers leave the GPU untuned instead of risking an
///   unrecoverable close or module unload.
#[inline(never)]
fn reserve_gv100_recovery_payload_with_hooks(
    silicon_uuid: [u8; 16],
    boot0: u32,
    owner_gen: u64,
    module_get: fn() -> bool,
    module_put: fn(),
) -> (
    bool,
    Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    Option<PendingPmuVoltRestore>,
    Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
) {
    if silicon_uuid == [0u8; 16]
        || owner_gen == 0
        || boot0 != nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100
    {
        return (false, None, None, None);
    }
    if !module_get() {
        return (false, None, None, None);
    }
    let (result, need_put) = {
        let _guard = Gv100RetentionGuard::lock();
        let slots = unsafe { &mut *RETAINED_GV100_RECOVERY.0.get() };
        let mut outcome = None;
        for slot in slots.iter_mut() {
            if slot.occupied && slot.silicon_uuid == silicon_uuid && slot.boot0 == boot0 {
                if slot.owner_gen > owner_gen || (slot.reserved && slot.owner_gen != owner_gen) {
                    outcome = Some(((false, None, None, None), true));
                } else {
                    let already_pinned = slot.module_pinned;
                    slot.owner_gen = owner_gen;
                    slot.reserved = true;
                    slot.module_pinned = true;
                    outcome = Some((
                        (true, slot.p0_baseline, slot.pmu_volt, slot.idle_pcie_gen),
                        already_pinned,
                    ));
                }
                break;
            }
        }
        if let Some(res) = outcome {
            res
        } else {
            let mut allocated = false;
            for slot in slots.iter_mut() {
                if !slot.occupied {
                    *slot = RetainedGv100Slot {
                        occupied: true,
                        owner_gen,
                        silicon_uuid,
                        boot0,
                        reserved: true,
                        module_pinned: true,
                        p0_baseline: None,
                        pmu_volt: None,
                        idle_pcie_gen: None,
                    };
                    allocated = true;
                    break;
                }
            }
            if allocated {
                ((true, None, None, None), false)
            } else {
                ((false, None, None, None), true)
            }
        }
    };
    if need_put {
        module_put();
    }
    result
}

#[cfg(test)]
fn reserve_gv100_recovery_slot_with_hooks(
    silicon_uuid: [u8; 16],
    boot0: u32,
    owner_gen: u64,
    module_get: fn() -> bool,
    module_put: fn(),
) -> (
    bool,
    Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    Option<PendingPmuVoltRestore>,
) {
    let (ok, p0, volt, _) = reserve_gv100_recovery_payload_with_hooks(
        silicon_uuid,
        boot0,
        owner_gen,
        module_get,
        module_put,
    );
    (ok, p0, volt)
}

fn reserve_gv100_recovery_payload_for_owner(
    silicon_uuid: [u8; 16],
    boot0: u32,
    owner_gen: u64,
) -> (
    bool,
    Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    Option<PendingPmuVoltRestore>,
    Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
) {
    reserve_gv100_recovery_payload_with_hooks(
        silicon_uuid,
        boot0,
        owner_gen,
        real_gv100_module_get,
        real_gv100_module_put,
    )
}

/// Claims a waiting GV100 recovery record on probe ONLY when `boot0 == BOOT0_GV100`,
/// `owner_gen != 0`, and `silicon_uuid` is verified non-zero and matches a waiting slot's
/// `(silicon_uuid, boot0)`.
///
/// Matches across any PCI BDF so bus renumbering or hotplug slot swaps still reconcile the
/// right physical die. Never deletes or unpins any other die's waiting record; if no waiting
/// slot matches (or `silicon_uuid` is `None` / `[0; 16]`), returns `(None, None, None, false)`
/// and leaves every slot and module pin intact.
#[inline(never)]
fn claim_retained_gv100_recovery_payload_on_probe(
    silicon_uuid: Option<[u8; 16]>,
    boot0: u32,
    owner_gen: u64,
) -> (
    Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    Option<PendingPmuVoltRestore>,
    Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
    bool,
) {
    if owner_gen == 0 || boot0 != nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100 {
        return (None, None, None, false);
    }
    let Some(uuid) = silicon_uuid.filter(|u| *u != [0u8; 16]) else {
        return (None, None, None, false);
    };
    let _guard = Gv100RetentionGuard::lock();
    let slots = unsafe { &mut *RETAINED_GV100_RECOVERY.0.get() };
    for slot in slots.iter_mut() {
        if slot.occupied && !slot.reserved && slot.silicon_uuid == uuid && slot.boot0 == boot0 {
            if slot.owner_gen > owner_gen {
                break;
            }
            slot.owner_gen = owner_gen;
            slot.reserved = true;
            return (slot.p0_baseline, slot.pmu_volt, slot.idle_pcie_gen, true);
        }
    }
    (None, None, None, false)
}

#[cfg(test)]
fn claim_retained_gv100_recovery_on_probe(
    silicon_uuid: Option<[u8; 16]>,
    boot0: u32,
    owner_gen: u64,
) -> (
    Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    Option<PendingPmuVoltRestore>,
    bool,
) {
    let (p0, volt, _, ok) =
        claim_retained_gv100_recovery_payload_on_probe(silicon_uuid, boot0, owner_gen);
    (p0, volt, ok)
}

/// Updates the pending payload in `owner_gen`'s reserved slot without releasing the
/// reservation or its module pin (keeping capacity guaranteed for subsequent runtime
/// sessions on this device). A superseded, handed-off, or non-owning caller cannot mutate
/// the slot.
fn update_gv100_recovery_payload_for_owner(
    owner_gen: u64,
    p0_baseline: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    pmu_volt: Option<PendingPmuVoltRestore>,
    idle_pcie_gen: Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
) -> bool {
    if owner_gen == 0 {
        return false;
    }
    let _guard = Gv100RetentionGuard::lock();
    let slots = unsafe { &mut *RETAINED_GV100_RECOVERY.0.get() };
    for slot in slots.iter_mut() {
        if slot.occupied && slot.owner_gen == owner_gen {
            if !slot.reserved {
                return false;
            }
            slot.p0_baseline = p0_baseline;
            slot.pmu_volt = pmu_volt;
            slot.idle_pcie_gen = idle_pcie_gen;
            return true;
        }
    }
    false
}

#[cfg(test)]
fn update_gv100_recovery_for_owner(
    owner_gen: u64,
    p0_baseline: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    pmu_volt: Option<PendingPmuVoltRestore>,
) -> bool {
    update_gv100_recovery_payload_for_owner(owner_gen, p0_baseline, pmu_volt, None)
}

/// Final one-time handoff when `owner_gen` leaves hardware (clean teardown, PCI removal,
/// or close):
/// - If no state is pending, frees the reserved slot cleanly and releases its `THIS_MODULE` pin.
/// - If P0, PMU VOLT, or idle PCIe link state remains pending, marks `reserved = false`, keeps
///   `module_pinned` held so `rmmod` returns `-EBUSY` instead of discarding the only recovery
///   baseline, and leaves the verified record durable for a matching re-probe at any PCI BDF.
/// - If the slot was already handed off (`!slot.reserved`) or a newer owner already claimed
///   it (`slot.owner_gen != owner_gen`), does nothing so a retired owner can never republish,
///   clear, or unpin a waiting or re-claimed record.
#[inline(never)]
fn handoff_gv100_recovery_payload_at_removal_with_hooks(
    owner_gen: u64,
    p0_baseline: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    pmu_volt: Option<PendingPmuVoltRestore>,
    idle_pcie_gen: Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
    module_put: fn(),
) {
    if owner_gen == 0 {
        return;
    }
    let need_put = {
        let _guard = Gv100RetentionGuard::lock();
        let slots = unsafe { &mut *RETAINED_GV100_RECOVERY.0.get() };
        let mut put = false;
        for slot in slots.iter_mut() {
            if slot.occupied && slot.owner_gen == owner_gen {
                if !slot.reserved {
                    break;
                }
                if p0_baseline.is_none() && pmu_volt.is_none() && idle_pcie_gen.is_none() {
                    put = slot.module_pinned;
                    *slot = EMPTY_RETAINED_GV100;
                } else {
                    slot.p0_baseline = p0_baseline;
                    slot.pmu_volt = pmu_volt;
                    slot.idle_pcie_gen = idle_pcie_gen;
                    slot.reserved = false;
                }
                break;
            }
        }
        put
    };
    if need_put {
        module_put();
    }
}

#[cfg(test)]
fn handoff_gv100_recovery_at_removal_with_hooks(
    owner_gen: u64,
    p0_baseline: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    pmu_volt: Option<PendingPmuVoltRestore>,
    module_put: fn(),
) {
    handoff_gv100_recovery_payload_at_removal_with_hooks(
        owner_gen,
        p0_baseline,
        pmu_volt,
        None,
        module_put,
    );
}

fn handoff_gv100_recovery_at_removal(
    owner_gen: u64,
    p0_baseline: Option<nv_rs_core::gpu::gv100_p0_boost::SavedP0State>,
    pmu_volt: Option<PendingPmuVoltRestore>,
    idle_pcie_gen: Option<nv_rs_core::gpu::pcie_bif::PcieSpeed>,
) {
    handoff_gv100_recovery_payload_at_removal_with_hooks(
        owner_gen,
        p0_baseline,
        pmu_volt,
        idle_pcie_gen,
        real_gv100_module_put,
    );
}

unsafe fn sync_durable_gv100_recovery(gpu: *mut KernelGpu) -> bool {
    unsafe {
        if !(*gpu).gv100_slot_owned.get() {
            return false;
        }
        let p0 = (*gpu).retained_gv100_p0.get();
        let volt = (*gpu).retained_gv100_pmu_volt.get();
        let pcie = (*gpu).retained_gv100_idle_pcie_gen.get();
        update_gv100_recovery_payload_for_owner((*gpu).gv100_owner_gen, p0, volt, pcie)
    }
}

/// Retries restoring any retained GV100 P0 baseline during device teardown while the PCI
/// operation mutex is held and BAR0 is still mapped, then hands off any remaining pending
/// P0 baseline or PMU VOLT rollback once into `RETAINED_GV100_RECOVERY` (consuming the
/// removing owner's local copy so a delayed final `close_resources` can never republish
/// stale state after a re-probe) or frees the reservation when completely clean.
///
/// Returns:
/// - `0` when no GV100 P0 or PMU VOLT recovery remains pending;
/// - `-5` (`-EIO`) when GV100 P0 restoration remained `Incomplete` (baseline handed off);
/// - `-11` (`-EAGAIN`) when P0 clocks are restored but a raised PMU VOLT override still
///   awaits a live PMU session to step voltage back down (rollback record handed off).
/// # Safety
/// `storage` is a live `KernelGpu` whose owner holds the serialized operation lock
/// before `nv_rs_pci_mark_removed` tears down register access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_retry_gv100_p0_restore(storage: *mut KernelGpu) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        if let Some(saved_p0) = (*storage).retained_gv100_p0.get() {
            let mut io = DirectPciRegIo((*storage).pci.as_ptr());
            if nv_rs_core::gpu::gv100_p0_boost::restore_gv100_p0(
                &mut io,
                saved_p0,
                |us| nv_rs_os_busy_us(us),
            ) == nv_rs_core::gpu::gv100_p0_boost::P0RestoreOutcome::Restored
            {
                (*storage).retained_gv100_p0.set(None);
            }
        }
        if let Some(orig_speed) = (*storage).retained_gv100_idle_pcie_gen.get() {
            let mut io = DirectPciRegIo((*storage).pci.as_ptr());
            let bif = nv_rs_core::gpu::pcie_bif::PcieBifState::new(
                nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen3,
            );
            if matches!(
                bif.transition_link_speed_with_retrain_tracked(
                    &mut io,
                    orig_speed,
                    orig_speed,
                    |us| nv_rs_os_busy_us(us),
                ),
                Ok((_, after)) if after >= orig_speed
            ) {
                (*storage).retained_gv100_idle_pcie_gen.set(None);
            }
        }
        let rem_p0 = (*storage).retained_gv100_p0.take();
        let rem_volt = (*storage).retained_gv100_pmu_volt.take();
        let rem_pcie = (*storage).retained_gv100_idle_pcie_gen.take();
        if (*storage).gv100_slot_owned.replace(false) {
            handoff_gv100_recovery_at_removal(
                (*storage).gv100_owner_gen,
                rem_p0,
                rem_volt,
                rem_pcie,
            );
        }
        if rem_p0.is_some() || rem_pcie.is_some() {
            -5
        } else if rem_volt.is_some() {
            -11
        } else {
            0
        }
    }
}

/// Retries restoring any retained GP100 HBMPLL stock baseline during device teardown
/// while the PCI operation mutex is held and BAR0 is still mapped.
/// Returns `0` when no restore was pending or restore succeeded, or `-5` (`-EIO`) when
/// restore failed (in which case the stock coefficient is persisted in `RETAINED_GP100_BASELINES`
/// so it outlives `KernelGpu` storage across removal/re-probe).
/// # Safety
/// `storage` is a live `KernelGpu` whose owner holds the serialized operation lock
/// before `nv_rs_pci_mark_removed` tears down register access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_retry_gp100_hbm_restore(storage: *mut KernelGpu) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let baseline = (&*ptr::addr_of!((*storage).gp100_hbm_baseline)).load(Ordering::Acquire);
        if baseline == 0 {
            return 0;
        }
        let mut io = DirectPciRegIo((*storage).pci.as_ptr());
        if nv_rs_core::gpu::hbm_clock::restore_hbm_for_profile(
            &mut io,
            &nv_rs_core::gpu::hbm_clock::PROFILE_GP100,
            nv_rs_core::gpu::hbm_clock::HbmCoeff(baseline),
            |us| nv_rs_os_busy_us(us),
        ) {
            (&*ptr::addr_of!((*storage).gp100_hbm_baseline)).store(0, Ordering::Release);
            if let Some(id) = (*storage).pci_identity {
                clear_retained_gp100_baseline(id);
            }
            0
        } else {
            if let Some(id) = (*storage).pci_identity {
                let dsn = nv_rs_pci_dsn((*storage).pci.as_ptr());
                let _ = retain_gp100_baseline_for_identity(
                    id,
                    dsn,
                    (*storage).boot.boot0,
                    baseline,
                );
            }
            -5
        }
    }
}

/// Begin S3 (`action = 1`, Standby) or S4 (`action = 0`, Hibernate) suspend.
/// Returns `1` when caller must perform hardware/modeset suspend, `0` when
/// already suspended (nested refcount incremented), or negative errno.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_suspend_begin(
    storage: *mut KernelGpu,
    action: u32,
    runtime_was_active: bool,
    out_gpu_id: *mut u32,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let Some(pm_action) = PmAction::from_u32(action) else {
            return -22;
        };
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        let gpu_id = (*storage).pci_identity.map_or(0, PciIdentity::gpu_id);
        if !out_gpu_id.is_null() {
            ptr::write(out_gpu_id, gpu_id);
        }
        match (&*ptr::addr_of!((*storage).pm)).begin_suspend(pm_action, runtime_was_active) {
            Ok(SuspendDecision::Nested) => 0,
            Ok(SuspendDecision::Perform) => 1,
            Err(errno) => errno,
        }
    }
}

/// Roll back a failed suspend transition.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_suspend_rollback(storage: *mut KernelGpu) {
    unsafe {
        if !valid(storage) {
            return;
        }
        (&*ptr::addr_of!((*storage).pm)).rollback_suspend();
    }
}

/// Begin S3/S4 resume. Returns `1` when caller must restore PCI/hardware and
/// call `nv_rs_gpu_pm_resume_finish`, `0` for no-op / nested remaining, or `< 0`.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_resume_begin(
    storage: *mut KernelGpu,
    out_flags: *mut u32,
    out_gpu_id: *mut u32,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        if !out_gpu_id.is_null() {
            let gpu_id = (*storage).pci_identity.map_or(0, PciIdentity::gpu_id);
            ptr::write(out_gpu_id, gpu_id);
        }
        match (&*ptr::addr_of!((*storage).pm)).begin_resume() {
            ResumeDecision::AlreadyRunning | ResumeDecision::NestedRemaining => {
                if !out_flags.is_null() {
                    ptr::write(out_flags, 0);
                }
                0
            }
            ResumeDecision::Perform {
                from_hibernate,
                restart_runtime,
            } => {
                if !out_flags.is_null() {
                    let mut flags = 0u32;
                    if from_hibernate {
                        flags |= PM_RESUME_FLAG_FROM_HIBERNATE;
                    }
                    if restart_runtime {
                        flags |= PM_RESUME_FLAG_RESTART_RUNTIME;
                    }
                    ptr::write(out_flags, flags);
                }
                1
            }
        }
    }
}

/// Complete S3/S4 resume after hardware & runtime engines are back online.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_resume_finish(storage: *mut KernelGpu) {
    unsafe {
        if !valid(storage) {
            return;
        }
        (&*ptr::addr_of!((*storage).pm)).finish_resume();
    }
}

/// Record a failed S3/S4 resume that left the device powered down in D3hot,
/// preserving suspended / `restart_runtime` state so a subsequent system or
/// runtime resume retries power-on cleanly.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_resume_fail(storage: *mut KernelGpu) {
    unsafe {
        if !valid(storage) {
            return;
        }
        (&*ptr::addr_of!((*storage).pm)).fail_resume();
    }
}

/// RTD3 dynamic runtime suspend (`nv_pmops_runtime_suspend` -> `rm_transition_dynamic_power`).
/// Returns `1` to perform D3hot transition, `0` for no-op, `-11` (`-EAGAIN`) if
/// active leases hold the GPU, or negative errno.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_runtime_suspend(
    storage: *mut KernelGpu,
    runtime_was_active: bool,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        let refs = state & REFERENCES;
        let pm = &*ptr::addr_of!((*storage).pm);
        let _ = pm.evaluate_rtd3_policy(0, refs);
        match pm.runtime_suspend(refs, runtime_was_active) {
            Ok(RuntimeSuspendDecision::Noop) => 0,
            Ok(RuntimeSuspendDecision::Perform) => 1,
            Err(errno) => errno,
        }
    }
}

/// Begin RTD3 dynamic runtime resume (`nv_pmops_runtime_resume`).
/// Returns `1` when caller must restore D0, recover retained DMA, restart runtime
/// engines if `out_flags & PM_RESUME_FLAG_RESTART_RUNTIME`, and then call
/// `nv_rs_gpu_pm_runtime_resume_finish`; `0` for no-op; or `< 0`.
/// Preserves `PM_FLAG_RUNTIME_SUSPENDED` and `PM_FLAG_RUNTIME_ENGINES_SAVED` until
/// `nv_rs_gpu_pm_runtime_resume_finish` is called so a failed power-on / retained-DMA
/// recovery can be retried on a subsequent runtime resume.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_runtime_resume_begin(
    storage: *mut KernelGpu,
    out_flags: *mut u32,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        let pm = &*ptr::addr_of!((*storage).pm);
        let from_system = pm.flags() & PM_FLAG_RESUME_FAILED != 0;
        match pm.begin_runtime_resume() {
            RuntimeResumeDecision::Noop => {
                if !out_flags.is_null() {
                    ptr::write(out_flags, 0);
                }
                0
            }
            RuntimeResumeDecision::Perform { restart_runtime } => {
                if !out_flags.is_null() {
                    let mut flags = if restart_runtime {
                        PM_RESUME_FLAG_RESTART_RUNTIME
                    } else {
                        0
                    };
                    if from_system {
                        flags |= PM_RESUME_FLAG_FROM_SYSTEM;
                    }
                    ptr::write(out_flags, flags);
                }
                1
            }
        }
    }
}

/// Complete RTD3 dynamic runtime resume after PCI power-on and retained-DMA recovery succeed.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_runtime_resume_finish(storage: *mut KernelGpu) {
    unsafe {
        if !valid(storage) {
            return;
        }
        (&*ptr::addr_of!((*storage).pm)).finish_runtime_resume();
    }
}

/// RTD3 dynamic runtime resume (`nv_pmops_runtime_resume`), committing immediately.
/// Returns `1` when caller must restore D0 and restart runtime engines if
/// `out_flags & PM_RESUME_FLAG_RESTART_RUNTIME`, `0` for no-op, or `< 0`.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_runtime_resume(
    storage: *mut KernelGpu,
    out_flags: *mut u32,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        match (&*ptr::addr_of!((*storage).pm)).runtime_resume() {
            RuntimeResumeDecision::Noop => {
                if !out_flags.is_null() {
                    ptr::write(out_flags, 0);
                }
                0
            }
            RuntimeResumeDecision::Perform { restart_runtime } => {
                if !out_flags.is_null() {
                    let flags = if restart_runtime {
                        PM_RESUME_FLAG_RESTART_RUNTIME
                    } else {
                        0
                    };
                    ptr::write(out_flags, flags);
                }
                1
            }
        }
    }
}

/// Query whether the GPU is currently in system S3/S4 suspend.
/// # Safety
/// `storage` is a live `KernelGpu` or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_is_suspended(storage: *const KernelGpu) -> bool {
    unsafe {
        if !valid(storage) {
            return false;
        }
        (&*ptr::addr_of!((*storage).pm)).is_suspended()
    }
}

/// Query whether the GPU is currently in RTD3 runtime suspend.
/// # Safety
/// `storage` is a live `KernelGpu` or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_is_runtime_suspended(storage: *const KernelGpu) -> bool {
    unsafe {
        if !valid(storage) {
            return false;
        }
        (&*ptr::addr_of!((*storage).pm)).is_runtime_suspended()
    }
}

/// Query whether a prior system S3/S4 resume failed before restoring hardware to D0
/// (`PM_FLAG_RESUME_FAILED`). Used by `nv_rs_pmops_prepare` with `DPM_FLAG_SMART_PREPARE`
/// to disable `direct_complete` so the next system suspend/resume cycle retries resume.
/// # Safety
/// `storage` is a live `KernelGpu` or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_has_resume_failed(storage: *const KernelGpu) -> bool {
    unsafe {
        if !valid(storage) {
            return false;
        }
        (&*ptr::addr_of!((*storage).pm)).has_resume_failed()
    }
}

const _: () = assert!(mem::size_of::<ProbeInfo>() == 20);

#[cfg(test)]
mod pm_tests {
    use super::*;

    #[test]
    fn s3_standby_resume_and_nested_count() {
        let pm = PmState::new();
        assert!(!pm.is_suspended());
        assert_eq!(pm.begin_resume(), ResumeDecision::AlreadyRunning);
        assert_eq!(pm.begin_suspend(PmAction::Resume, false), Err(-22));

        assert_eq!(
            pm.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        assert!(pm.is_suspended());
        assert_eq!(pm.suspend_count(), 0);

        // Nested suspend increments suspend_count without repeating hardware teardown.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Nested)
        );
        assert_eq!(pm.suspend_count(), 1);

        // First resume decrements nested depth and stays suspended.
        assert_eq!(pm.begin_resume(), ResumeDecision::NestedRemaining);
        assert!(pm.is_suspended());
        assert_eq!(pm.suspend_count(), 0);

        // Final resume performs hardware restore with saved runtime flag.
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert_eq!(pm.transitions(), 1);
    }

    #[test]
    fn s4_hibernate_restore_and_rollback() {
        let pm = PmState::new();
        assert_eq!(
            pm.begin_suspend(PmAction::Hibernate, false),
            Ok(SuspendDecision::Perform)
        );
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: true,
                restart_runtime: false,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert_eq!(pm.transitions(), 1);

        // Rollback clears suspended state cleanly.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        pm.rollback_suspend();
        assert!(!pm.is_suspended());
        assert_eq!(pm.begin_resume(), ResumeDecision::AlreadyRunning);
    }

    #[test]
    fn rtd3_runtime_suspend_busy_eagain_and_resume() {
        let pm = PmState::new();
        // Active lease (refs > 1) returns -EAGAIN (-11), matching rm_transition_dynamic_power bTryAgain.
        assert_eq!(pm.runtime_suspend(2, true), Err(-11));
        assert!(!pm.is_runtime_suspended());

        // Idle (refs == 1) enters runtime suspend.
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Perform)
        );
        assert!(pm.is_runtime_suspended());
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Noop)
        );

        // Runtime resume returns saved runtime_engines state.
        assert_eq!(
            pm.runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true
            }
        );
        assert!(!pm.is_runtime_suspended());
        assert_eq!(pm.runtime_resume(), RuntimeResumeDecision::Noop);
        assert_eq!(pm.transitions(), 1);
    }

    #[test]
    fn system_suspend_overrides_rtd3_runtime_suspend() {
        let pm = PmState::new();
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Perform)
        );
        // Entering S3 while runtime-suspended preserves saved runtime_engines flag.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Perform)
        );
        // While system-suspended, runtime PM is a no-op (matches rm_transition_dynamic_power flag check).
        assert_eq!(
            pm.runtime_suspend(1, false),
            Ok(RuntimeSuspendDecision::Noop)
        );
        assert_eq!(pm.runtime_resume(), RuntimeResumeDecision::Noop);
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert!(!pm.is_runtime_suspended());
    }

    #[test]
    fn idle_gpu_suspend_resume_does_not_spuriously_boot_runtime() {
        let pm = PmState::new();
        // Laptop dGPU never opened before S3/s2idle (`runtime_was_active = false`).
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Perform)
        );
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: false,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());

        // Same for RTD3 when dGPU runtime was never started.
        assert_eq!(
            pm.runtime_suspend(1, false),
            Ok(RuntimeSuspendDecision::Perform)
        );
        assert_eq!(
            pm.runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: false,
            }
        );
        assert!(!pm.is_runtime_suspended());
    }

    #[test]
    fn repeated_active_s3_cycles_preserve_restart_runtime() {
        let pm = PmState::new();
        for cycle in 1u32..=4 {
            assert_eq!(
                pm.begin_suspend(PmAction::Standby, true),
                Ok(SuspendDecision::Perform)
            );
            assert!(pm.is_suspended());
            assert_eq!(
                pm.begin_resume(),
                ResumeDecision::Perform {
                    from_hibernate: false,
                    restart_runtime: true,
                }
            );
            pm.finish_resume();
            assert!(!pm.is_suspended());
            assert_eq!(pm.transitions(), cycle);
        }
    }

    #[test]
    fn rtd3_runtime_resume_preserves_state_and_restart_intent_across_failed_recovery() {
        let pm = PmState::new();
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Perform)
        );
        assert!(pm.is_runtime_suspended());
        assert_eq!(pm.transitions(), 0);

        // First runtime resume attempt begins, then fails retained-DMA recovery before commit.
        assert_eq!(
            pm.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true,
            }
        );
        assert!(pm.is_runtime_suspended());
        assert_eq!(pm.transitions(), 0);

        // Retry runtime resume must still observe runtime-suspended state AND restart_runtime.
        assert_eq!(
            pm.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true,
            }
        );
        assert!(pm.is_runtime_suspended());
        assert_eq!(pm.transitions(), 0);

        // Once recovery succeeds, finish_runtime_resume commits the transition once.
        pm.finish_runtime_resume();
        assert!(!pm.is_runtime_suspended());
        assert_eq!(pm.transitions(), 1);
        assert_eq!(pm.begin_runtime_resume(), RuntimeResumeDecision::Noop);
        assert_eq!(pm.runtime_resume(), RuntimeResumeDecision::Noop);

        // Extra finish call is a no-op and does not double-count transitions.
        pm.finish_runtime_resume();
        assert_eq!(pm.transitions(), 1);
    }

    #[test]
    fn rtd3_failed_runtime_resume_preserves_restart_intent_for_system_suspend_and_idle_retry() {
        // Case 1: System suspend after a failed runtime resume keeps saved restart_runtime intent.
        let pm = PmState::new();
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Perform)
        );
        assert_eq!(
            pm.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true,
            }
        );
        // Recovery failed (no finish_runtime_resume). Entering S3 with runtime_was_active=false
        // still preserves PM_FLAG_RUNTIME_ENGINES_SAVED.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Perform)
        );
        // While system-suspended, finish_runtime_resume must NOT clear PM_FLAG_SUSPENDED.
        pm.finish_runtime_resume();
        assert!(pm.is_suspended());
        assert_eq!(pm.transitions(), 0);
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert!(!pm.is_runtime_suspended());
        assert_eq!(pm.transitions(), 1);

        // Case 2: Idle GPU (runtime_was_active=false) failed runtime resume preserves restart=false.
        let idle_pm = PmState::new();
        assert_eq!(
            idle_pm.runtime_suspend(1, false),
            Ok(RuntimeSuspendDecision::Perform)
        );
        assert_eq!(
            idle_pm.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: false,
            }
        );
        assert!(idle_pm.is_runtime_suspended());
        assert_eq!(
            idle_pm.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: false,
            }
        );
        idle_pm.finish_runtime_resume();
        assert!(!idle_pm.is_runtime_suspended());
        assert_eq!(idle_pm.transitions(), 1);
    }

    #[test]
    fn failed_system_resume_retries_on_system_resume_next_s3_cycle_or_runtime_resume() {
        // 1. Direct system-resume retry after PCI enable failure (quarantine == NONE).
        let pm = PmState::new();
        assert_eq!(
            pm.begin_suspend(PmAction::Hibernate, true),
            Ok(SuspendDecision::Perform)
        );
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: true,
                restart_runtime: true,
            }
        );
        // PCI power-on failed -> fail_resume() instead of finish_resume().
        pm.fail_resume();
        assert!(pm.is_suspended());
        assert_eq!(pm.transitions(), 0);
        // Immediate system-resume retry still performs power-on with saved flags.
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: true,
                restart_runtime: true,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert_eq!(pm.transitions(), 1);

        // 2. Failed system resume followed by another S3 suspend + resume cycle does NOT
        //    leak suspend_count into NestedRemaining; the next resume retries power-on.
        let pm2 = PmState::new();
        assert_eq!(
            pm2.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        assert_eq!(
            pm2.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm2.fail_resume();
        assert_eq!(pm2.suspend_count(), 0);
        // Next system suspend treats already-D3hot GPU as Nested without incrementing depth.
        assert_eq!(
            pm2.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Nested)
        );
        assert_eq!(pm2.suspend_count(), 0);
        assert!(pm2.is_suspended());
        // Next system resume performs power-on and preserves restart_runtime.
        assert_eq!(
            pm2.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm2.finish_resume();
        assert!(!pm2.is_suspended());
        assert_eq!(pm2.transitions(), 1);

        // 3. Failed system resume followed by runtime PM wakeup retries power-on cleanly
        //    via begin_runtime_resume() + finish_runtime_resume().
        let pm3 = PmState::new();
        assert_eq!(
            pm3.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        // While cleanly system-suspended (before resume failure), runtime resume is a Noop.
        assert_eq!(pm3.begin_runtime_resume(), RuntimeResumeDecision::Noop);
        assert_eq!(
            pm3.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm3.fail_resume();
        // Runtime suspend stays Noop (device is already powered down in D3hot).
        assert_eq!(pm3.runtime_suspend(1, false), Ok(RuntimeSuspendDecision::Noop));
        // Runtime resume now retries power-on and preserves restart_runtime.
        assert_eq!(
            pm3.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true,
            }
        );
        // If runtime resume also fails before commit, state remains retryable.
        assert!(pm3.is_suspended());
        assert_eq!(pm3.transitions(), 0);
        assert_eq!(
            pm3.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true,
            }
        );
        pm3.finish_runtime_resume();
        assert!(!pm3.is_suspended());
        assert!(!pm3.is_runtime_suspended());
        assert_eq!(pm3.transitions(), 1);
        assert_eq!(pm3.begin_resume(), ResumeDecision::AlreadyRunning);
        assert_eq!(pm3.begin_runtime_resume(), RuntimeResumeDecision::Noop);
    }

    #[test]
    fn has_resume_failed_tracks_failed_resume_until_recovery() {
        let pm = PmState::new();
        assert!(!pm.has_resume_failed());

        assert_eq!(
            pm.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        assert!(!pm.has_resume_failed());

        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.fail_resume();
        assert!(pm.has_resume_failed());

        // Subsequent system resume recovery clears PM_FLAG_RESUME_FAILED.
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        assert!(pm.has_resume_failed());
        pm.finish_resume();
        assert!(!pm.has_resume_failed());

        // Runtime PM wakeup recovery after a failed system resume also clears it.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.fail_resume();
        assert!(pm.has_resume_failed());
        assert_eq!(
            pm.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true,
            }
        );
        assert!(pm.has_resume_failed());
        pm.finish_runtime_resume();
        assert!(!pm.has_resume_failed());
    }

    #[test]
    fn pm_failed_resume_preserves_retryable_restart_intent_across_worker_restart_rollback() {
        let pm = PmState::new();
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        // Simulate resume from a revoked suspend where power-on succeeded, worker restart failed,
        // revocation was re-asserted, PCI rolled back to D3hot, and fail_resume() ran.
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.fail_resume();
        assert!(pm.is_suspended());
        assert!(pm.has_resume_failed());
        assert_eq!(pm.transitions(), 0);

        // Subsequent runtime-PM retry still sees restart_runtime=true and commits only on finish.
        assert_eq!(
            pm.begin_runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true,
            }
        );
        assert!(pm.is_suspended());
        pm.finish_runtime_resume();
        assert!(!pm.is_suspended());
        assert!(!pm.has_resume_failed());
        assert_eq!(pm.transitions(), 1);
    }

    #[test]
    fn gv100_durable_recovery_enforces_identity_owner_gen_and_capacity() {
        static TEST_MODULE_PINS: AtomicU32 = AtomicU32::new(0);
        static TEST_MODULE_UNLOADING: AtomicBool = AtomicBool::new(false);
        fn test_module_get() -> bool {
            if TEST_MODULE_UNLOADING.load(Ordering::Acquire) {
                return false;
            }
            TEST_MODULE_PINS.fetch_add(1, Ordering::AcqRel);
            true
        }
        fn test_module_put() {
            let prev = TEST_MODULE_PINS.fetch_sub(1, Ordering::AcqRel);
            assert!(prev > 0, "unbalanced GV100 recovery module_put");
        }
        fn waiting_for_uuid(uuid: [u8; 16]) -> bool {
            let _guard = Gv100RetentionGuard::lock();
            let slots = unsafe { &*RETAINED_GV100_RECOVERY.0.get() };
            slots
                .iter()
                .any(|slot| slot.occupied && !slot.reserved && slot.silicon_uuid == uuid)
        }
        TEST_MODULE_PINS.store(0, Ordering::Release);
        TEST_MODULE_UNLOADING.store(false, Ordering::Release);

        let uuid_a = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
            0xff, 0x01,
        ];
        let uuid_b = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
            0xff, 0x02,
        ];
        let boot0 = nv_rs_core::gpu::gv100_p0_boost::BOOT0_GV100;
        let saved_p0_a = nv_rs_core::gpu::gv100_p0_boost::SavedP0State {
            vid_pwm0: nv_rs_core::gpu::gv100_p0_boost::P0_VID_PERIOD,
            vid_pwm1: 0x50,
            ldiv0: 0x8710_0001,
            ldiv1: 0x8710_0001,
            orig_ndiv: [74; 4],
            max_gpc_ndiv: 190,
            cur_gpc_ndiv: 190,
            cur_vid_duty: 0x50,
            tier: nv_rs_core::gpu::gv100_p0_boost::ThermalTier::Full,
        };
        let saved_p0_b = nv_rs_core::gpu::gv100_p0_boost::SavedP0State {
            vid_pwm1: 0x48,
            orig_ndiv: [81; 4],
            cur_vid_duty: 0x48,
            ..saved_p0_a
        };
        let pending_volt_a = PendingPmuVoltRestore {
            cur_uv: 950_000,
            target_uv: 830_000,
        };
        let pending_volt_b = PendingPmuVoltRestore {
            cur_uv: 975_000,
            target_uv: 845_000,
        };

        // 0) Refuse reservation when the module is already unloading or init is uncommitted.
        TEST_MODULE_UNLOADING.store(true, Ordering::Release);
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_a,
                boot0,
                9,
                test_module_get,
                test_module_put,
            ),
            (false, None, None)
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);
        TEST_MODULE_UNLOADING.store(false, Ordering::Release);

        // 1) Zero/unverifiable UUID, zero owner_gen, and non-GV100/PRI-error boot0 are rejected.
        for (bad_uuid, bad_boot0, bad_gen) in [
            ([0u8; 16], boot0, 10u64),
            (uuid_a, boot0, 0),
            (uuid_a, 0x1320_00a1, 10),
            (uuid_a, 0xbadf_0000, 10),
            (uuid_a, u32::MAX, 10),
        ] {
            assert_eq!(
                reserve_gv100_recovery_slot_with_hooks(
                    bad_uuid,
                    bad_boot0,
                    bad_gen,
                    test_module_get,
                    test_module_put,
                ),
                (false, None, None)
            );
        }
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);

        // 2) Owner 10 reserves slot (pinning module), records P0 + PMU VOLT, and hands off
        //    at removal; module remains pinned while recovery is pending so rmmod fails -EBUSY.
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_a,
                boot0,
                10,
                test_module_get,
                test_module_put,
            ),
            (true, None, None)
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert!(update_gv100_recovery_for_owner(
            10,
            Some(saved_p0_a),
            Some(pending_volt_a),
        ));
        handoff_gv100_recovery_at_removal_with_hooks(
            10,
            Some(saved_p0_a),
            Some(pending_volt_a),
            test_module_put,
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert!(waiting_for_uuid(uuid_a));
        assert!(has_any_waiting_gv100_recovery());
        // Post-handoff mutations and duplicate handoffs from Owner 10 are no-ops.
        assert!(!update_gv100_recovery_for_owner(10, None, None));
        handoff_gv100_recovery_at_removal_with_hooks(10, None, None, test_module_put);
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert!(waiting_for_uuid(uuid_a));

        // 3) Unverifiable re-probe (None / zero UUID) and non-GV100/PRI-error boot0 block
        //    replay AND preserve the waiting record and its module pin.
        for (probe_uuid, probe_boot0) in [
            (None, boot0),
            (Some([0u8; 16]), boot0),
            (Some(uuid_a), 0x1320_00a1),
            (Some(uuid_a), 0xbadf_0000),
            (Some(uuid_a), u32::MAX),
        ] {
            assert_eq!(
                claim_retained_gv100_recovery_on_probe(probe_uuid, probe_boot0, 11),
                (None, None, false)
            );
        }
        handoff_gv100_recovery_at_removal_with_hooks(11, None, None, test_module_put);
        assert!(waiting_for_uuid(uuid_a));
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);

        // 4) Matching re-probe (Owner 12) claims ownership without double-pinning and imports
        //    both P0 and PMU VOLT; concurrent duplicate-UUID reserve is refused without hijacking.
        let (got_p0, got_volt, claimed) =
            claim_retained_gv100_recovery_on_probe(Some(uuid_a), boot0, 12);
        assert!(claimed);
        assert!(!waiting_for_uuid(uuid_a));
        assert!(is_gv100_slot_owned_by(12));
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert_eq!(got_p0, Some(saved_p0_a));
        assert_eq!(got_volt, Some(pending_volt_a));
        // Duplicate live owner cannot steal Owner 12's reserved slot; idempotent call keeps pin=1.
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_a,
                boot0,
                120,
                test_module_get,
                test_module_put,
            ),
            (false, None, None)
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert!(is_gv100_slot_owned_by(12));
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_a,
                boot0,
                12,
                test_module_get,
                test_module_put,
            ),
            (true, Some(saved_p0_a), Some(pending_volt_a))
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert!(update_gv100_recovery_for_owner(
            12,
            None,
            Some(pending_volt_a)
        ));

        // 5) Superseded old owner (Owner 10) can NEVER republish stale P0, clear Owner 12's
        //    slot, or drop its module pin.
        assert!(!update_gv100_recovery_for_owner(10, Some(saved_p0_a), None));
        handoff_gv100_recovery_at_removal_with_hooks(
            10,
            Some(saved_p0_a),
            Some(pending_volt_a),
            test_module_put,
        );
        assert!(is_gv100_slot_owned_by(12));
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);

        // Owner 12 finishes rollback cleanly and frees the slot + module pin at removal.
        handoff_gv100_recovery_at_removal_with_hooks(12, None, None, test_module_put);
        assert!(!has_any_waiting_gv100_recovery());
        assert!(!is_gv100_slot_owned_by(12));
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);
        // Even AFTER Owner 12 freed the slot, a delayed close from Owner 10 cannot republish.
        handoff_gv100_recovery_at_removal_with_hooks(
            10,
            Some(saved_p0_a),
            Some(pending_volt_a),
            test_module_put,
        );
        assert!(!has_any_waiting_gv100_recovery());
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);

        // 6) Replacement card (uuid_b) probing or reserving while displaced uuid_a waits NEVER
        //    inherits uuid_a's baseline and NEVER deletes uuid_a's waiting record or pin.
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_a,
                boot0,
                13,
                test_module_get,
                test_module_put,
            ),
            (true, None, None)
        );
        handoff_gv100_recovery_at_removal_with_hooks(
            13,
            Some(saved_p0_a),
            None,
            test_module_put,
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert_eq!(
            claim_retained_gv100_recovery_on_probe(Some(uuid_b), boot0, 14),
            (None, None, false)
        );
        assert!(waiting_for_uuid(uuid_a));
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_b,
                boot0,
                14,
                test_module_get,
                test_module_put,
            ),
            (true, None, None)
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 2);
        assert!(waiting_for_uuid(uuid_a));
        handoff_gv100_recovery_at_removal_with_hooks(14, None, None, test_module_put);
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        assert!(waiting_for_uuid(uuid_a));
        // Displaced uuid_a reconciles later (at any PCI BDF) and frees its slot cleanly.
        let (reclaimed_p0, reclaimed_volt, reclaimed) =
            claim_retained_gv100_recovery_on_probe(Some(uuid_a), boot0, 15);
        assert!(reclaimed);
        assert_eq!(reclaimed_p0, Some(saved_p0_a));
        assert_eq!(reclaimed_volt, None);
        handoff_gv100_recovery_at_removal_with_hooks(15, None, None, test_module_put);
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);

        // 6b) Two waiting GV100 dies swapping PCI BDFs reconcile cleanly in BOTH probe orders
        //     without deleting or clobbering each other's waiting record.
        for claim_b_first in [false, true] {
            let base = if claim_b_first { 40 } else { 20 };
            assert_eq!(
                reserve_gv100_recovery_slot_with_hooks(
                    uuid_a,
                    boot0,
                    base,
                    test_module_get,
                    test_module_put,
                ),
                (true, None, None)
            );
            assert_eq!(
                reserve_gv100_recovery_slot_with_hooks(
                    uuid_b,
                    boot0,
                    base + 1,
                    test_module_get,
                    test_module_put,
                ),
                (true, None, None)
            );
            handoff_gv100_recovery_at_removal_with_hooks(
                base,
                Some(saved_p0_a),
                Some(pending_volt_a),
                test_module_put,
            );
            handoff_gv100_recovery_at_removal_with_hooks(
                base + 1,
                Some(saved_p0_b),
                Some(pending_volt_b),
                test_module_put,
            );
            assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 2);
            assert!(waiting_for_uuid(uuid_a));
            assert!(waiting_for_uuid(uuid_b));

            let order = if claim_b_first {
                [
                    (uuid_b, saved_p0_b, pending_volt_b, base + 2),
                    (uuid_a, saved_p0_a, pending_volt_a, base + 3),
                ]
            } else {
                [
                    (uuid_a, saved_p0_a, pending_volt_a, base + 2),
                    (uuid_b, saved_p0_b, pending_volt_b, base + 3),
                ]
            };
            for (u, expected_p0, expected_volt, owner_gen) in order {
                let (p0, volt, ok) =
                    claim_retained_gv100_recovery_on_probe(Some(u), boot0, owner_gen);
                assert!(ok);
                assert_eq!(p0, Some(expected_p0));
                assert_eq!(volt, Some(expected_volt));
            }
            assert!(!has_any_waiting_gv100_recovery());
            assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 2);
            handoff_gv100_recovery_at_removal_with_hooks(base + 2, None, None, test_module_put);
            assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
            handoff_gv100_recovery_at_removal_with_hooks(base + 3, None, None, test_module_put);
            assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);
        }

        // 6c) Verified hardware cold reset (`REG_DEVINIT_COMPLETED` bit 1 clear) retires ONLY
        //     the matching waiting die's superseded pre-reset recovery record and releases its
        //     pin, while rejecting bus/PRI errors, unverifiable UUIDs, active slots, and
        //     leaving any other die's waiting record untouched.
        assert!(is_verified_cold_reset_word(0));
        assert!(!is_verified_cold_reset_word(
            nv_rs_core::gpu::vbios_devinit::DEVINIT_COMPLETED_BIT
        ));
        assert!(!is_verified_cold_reset_word(0xbadf_5040));
        assert!(!is_verified_cold_reset_word(0xbad0_0000));
        assert!(!is_verified_cold_reset_word(u32::MAX));

        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_a,
                boot0,
                60,
                test_module_get,
                test_module_put,
            ),
            (true, None, None)
        );
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                uuid_b,
                boot0,
                61,
                test_module_get,
                test_module_put,
            ),
            (true, None, None)
        );
        // Active (`reserved`) slot for uuid_a cannot be retired as waiting.
        assert!(!retire_waiting_gv100_recovery_after_verified_reset_with_hooks(
            Some(uuid_a),
            boot0,
            62,
            test_module_put,
        ));
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 2);
        handoff_gv100_recovery_at_removal_with_hooks(
            60,
            Some(saved_p0_a),
            Some(pending_volt_a),
            test_module_put,
        );
        handoff_gv100_recovery_at_removal_with_hooks(
            61,
            Some(saved_p0_b),
            Some(pending_volt_b),
            test_module_put,
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 2);
        // Unverifiable UUID, zero gen, non-GV100 boot0, and superseded gen are rejected.
        for (u, b, g) in [
            (None, boot0, 62u64),
            (Some([0u8; 16]), boot0, 62),
            (Some(uuid_a), boot0, 0),
            (Some(uuid_a), 0x1320_00a1, 62),
            (Some(uuid_a), 0xbadf_5040, 62),
            (Some(uuid_a), boot0, 59),
        ] {
            assert!(!retire_waiting_gv100_recovery_after_verified_reset_with_hooks(
                u,
                b,
                g,
                test_module_put,
            ));
        }
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 2);
        assert!(waiting_for_uuid(uuid_a));
        assert!(waiting_for_uuid(uuid_b));
        // Verified cold reset of uuid_a retires ONLY uuid_a and leaves uuid_b intact.
        assert!(retire_waiting_gv100_recovery_after_verified_reset_with_hooks(
            Some(uuid_a),
            boot0,
            62,
            test_module_put,
        ));
        assert!(!waiting_for_uuid(uuid_a));
        assert!(waiting_for_uuid(uuid_b));
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 1);
        // Clean up uuid_b via normal claim + handoff.
        let (b_p0, b_volt, b_ok) = claim_retained_gv100_recovery_on_probe(Some(uuid_b), boot0, 63);
        assert!(b_ok);
        assert_eq!(b_p0, Some(saved_p0_b));
        assert_eq!(b_volt, Some(pending_volt_b));
        handoff_gv100_recovery_at_removal_with_hooks(63, None, None, test_module_put);
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);

        // 7) Full 32-slot recovery table holds 32 pins, rejects a 33rd unique UUID without
        //    leaking a pin, and releases all 32 pins on clean handoff.
        for i in 0u8..32 {
            let mut slot_uuid = uuid_a;
            slot_uuid[15] = i + 1;
            assert_eq!(
                reserve_gv100_recovery_slot_with_hooks(
                    slot_uuid,
                    boot0,
                    100 + u64::from(i),
                    test_module_get,
                    test_module_put,
                ),
                (true, None, None)
            );
        }
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 32);
        let mut overflow_uuid = uuid_a;
        overflow_uuid[15] = 33;
        assert_eq!(
            reserve_gv100_recovery_slot_with_hooks(
                overflow_uuid,
                boot0,
                200,
                test_module_get,
                test_module_put,
            ),
            (false, None, None)
        );
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 32);
        for i in 0u8..32 {
            handoff_gv100_recovery_at_removal_with_hooks(
                100 + u64::from(i),
                None,
                None,
                test_module_put,
            );
        }
        assert_eq!(TEST_MODULE_PINS.load(Ordering::Acquire), 0);
        assert!(!has_any_waiting_gv100_recovery());
    }
}
