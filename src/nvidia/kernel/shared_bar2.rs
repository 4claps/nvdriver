//! One canonical owned BAR2 root, shared by real consumer mapping tokens.
//! Creation requires actual exclusive root admission; absent authority is a
//! dependency failure. No fallback root, DMA-as-VA or reset-success provider.
use crate::{
    bar2_tables::{self, LinuxArena},
    dma::LinuxDma,
    fault_owner::{self, FaultOwner},
    fifo_methods::{Bar2Mapper, MapAttempt},
    gpu::{GpuLease, LockedGpuRegisters},
    instance::LinuxInstance,
};
use core::{
    cell::UnsafeCell,
    ffi::c_void,
    mem::{self, ManuallyDrop},
    ptr::{self, NonNull},
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{self, Constraints, DeviceMapping, Manager},
    gpu::{
        registers::RegisterIo,
        timeout::{self, GpuId, Session},
    },
    mmu::{
        arena_tables,
        bar2::{self, BindMode, BoardPlan, InstanceLocation},
        instance::{self, InstancePin, Update, VaLimit},
        ramin::{self, Aperture as RootAperture, BaseFeatures, RootDescriptor, Target},
        rm_tlb, Aperture, Architecture, Protection, Pte,
    },
};
/// A single wait provider tied to the actual held operation guard and runtime
/// identity. Register/timer/thread services execute through this one context;
/// GPU clock recovery must reuse its guard, never acquire another GPU mutex.
/// Runtime fields/defaults must come from this owner's actual initialized state,
/// and timeout/check/reset services from the same current ordinary-thread Entry.
/// A selected parent timer needs its own retained, correctly ordered route; it
/// cannot be relabeled as this GPU or acquired recursively during a wait.
/// Missing timer/recovery/journal services remain unavailable, never success.
/// This capability grants no initialization, reset or timer-readiness proof.
pub trait WaitContext: RegisterIo + timeout::Io {
    /// Immutable access validates identity only; no second mutable guard escapes.
    fn operation(&self) -> &LockedGpuRegisters;
    fn gpu_id(&self) -> GpuId;
    /// Execute the selected status read. Split compatibility retains the
    /// original Linux errno; combined providers retain their service NVstatus.
    fn bind_status(&mut self) -> Result<u32, Error> {
        self.read32(0x1710).map_err(Error::Service)
    }
}
struct SplitWait<'a, T> {
    operation: &'a mut LockedGpuRegisters,
    timing: &'a mut T,
    gpu: GpuId,
}
impl<T> RegisterIo for SplitWait<'_, T> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.operation.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.operation.write32(offset, value)
    }
}
nv_rs_core::forward_timeout_io!(impl<T: timeout::Io> SplitWait<'_, T>, timing);
impl<T: timeout::Io> WaitContext for SplitWait<'_, T> {
    fn bind_status(&mut self) -> Result<u32, Error> {
        self.operation.read(0x1710).map_err(Error::Gpu)
    }
    fn operation(&self) -> &LockedGpuRegisters {
        self.operation
    }
    fn gpu_id(&self) -> GpuId {
        self.gpu
    }
}
// Adds only the actual independent flush provider. Bind waits never fabricate
// an unused FlushServices implementation to satisfy a combined trait bound.
struct SplitFlush<'a, T, S> {
    wait: SplitWait<'a, T>,
    services: &'a mut S,
}
impl<T, S> RegisterIo for SplitFlush<'_, T, S> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.wait.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.wait.write32(offset, value)
    }
}
impl<T: timeout::Io, S> timeout::Io for SplitFlush<'_, T, S> {
    fn monotonic_ns(&mut self) -> Result<u64, NvStatus> {
        self.wait.monotonic_ns()
    }
    fn tick_resolution_ns(&mut self) -> Result<u64, NvStatus> {
        self.wait.tick_resolution_ns()
    }
    fn gpu_state(&mut self, gpu: timeout::GpuId) -> Result<timeout::GpuState, NvStatus> {
        self.wait.gpu_state(gpu)
    }
    fn timer_candidates(
        &mut self,
        gpu: timeout::GpuId,
    ) -> Result<timeout::TimerCandidates, NvStatus> {
        self.wait.timer_candidates(gpu)
    }
    fn gpu_time_ns(&mut self, gpu: timeout::GpuId) -> Result<u64, NvStatus> {
        self.wait.gpu_time_ns(gpu)
    }
    fn gpu_delay_ns(&mut self, gpu: timeout::GpuId, duration: u64) -> Result<(), NvStatus> {
        self.wait.gpu_delay_ns(gpu, duration)
    }
    fn os_delay_us(&mut self, duration: u32) -> Result<(), NvStatus> {
        self.wait.os_delay_us(duration)
    }
    fn yield_cpu(
        &mut self,
        gpu: Option<timeout::GpuId>,
        bypass_journal: bool,
    ) -> Result<(), NvStatus> {
        self.wait.yield_cpu(gpu, bypass_journal)
    }
    fn thread_timeout(&mut self, gpu: Option<timeout::GpuId>) -> Result<NvStatus, NvStatus> {
        self.wait.thread_timeout(gpu)
    }
    fn journal_timeout(
        &mut self,
        gpu: Option<timeout::GpuId>,
        source_line: u32,
    ) -> Result<(), NvStatus> {
        self.wait.journal_timeout(gpu, source_line)
    }
    fn log_gpu_deadline(&mut self, current: u64, deadline: u64) -> Result<(), NvStatus> {
        self.wait.log_gpu_deadline(current, deadline)
    }
}
impl<T: timeout::Io, S> WaitContext for SplitFlush<'_, T, S> {
    fn operation(&self) -> &LockedGpuRegisters {
        self.wait.operation
    }
    fn gpu_id(&self) -> GpuId {
        self.wait.gpu
    }
}
impl<T, S: rm_tlb::FlushServices> rm_tlb::FlushServices for SplitFlush<'_, T, S> {
    fn reset_current_thread_timeout(&mut self) -> Result<NvStatus, NvStatus> {
        self.services.reset_current_thread_timeout()
    }
    fn blocked_91e(&mut self, gpu: GpuId) -> Result<bool, NvStatus> {
        self.services.blocked_91e(gpu)
    }
}
const MAPPINGS: usize = 8;
static NEXT_ROOT: AtomicU64 = AtomicU64::new(1);
unsafe extern "C" {
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(p: *mut c_void) -> i32;
    fn nv_rs_clock_store_process_context() -> bool;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dependency {
    MissingCanonicalRoot,
    ActualDefaultFaultSize,
    LiveMappingTransaction,
    ActualRootAdmission,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Dependency(Dependency),
    State,
    Busy,
    Foreign,
    Memory(i32),
    Gpu(i32),
    Board(bar2::Error),
    Fault(fault_owner::Error),
    Tables(bar2_tables::Error),
    Dma(dma::Error),
    Backend(dma::BackendError),
    Instance(instance::Error),
    Ramin(ramin::Error),
    Service(NvStatus),
    Tlb(rm_tlb::Error),
    Timeout,
    SafetyCap,
    ForeignSession,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    Constructing,
    Staged,
    Frozen,
    Binding,
    Bound,
    Invalidating,
    Active,
    Retired,
    Closing,
    Failed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Complete,
    ResetSkipped,
}
#[derive(Clone, Copy)]
struct Bind {
    mode: BindMode,
    waiting: bool,
    complete: bool,
    remaining: u32,
    last: NvStatus,
}
struct Record {
    id: u64,
    start: u64,
    bytes: u64,
    inserted: u64,
    complete: bool,
}
struct State<R> {
    fault: Option<ManuallyDrop<FaultOwner<R>>>,
    arena: Option<LinuxArena>,
    instance: Option<LinuxInstance>,
    instance_pin: Option<InstancePin>,
    pending_dma: Option<LinuxDma>,
    plan: BoardPlan,
    gpu_id: GpuId,
    fault_start: u64,
    fault_bytes: u64,
    mappings: [Option<Record>; MAPPINGS],
    next_mapping: u64,
    hardware_attempted: bool,
    retired: bool,
    bind: Option<Bind>,
    tlb: Option<rm_tlb::Invalidate>,
    failure: Option<Error>,
}
struct Stored<R> {
    references: AtomicU32,
    closing: AtomicBool,
    busy: AtomicBool,
    phase: AtomicU8,
    id: u64,
    gpu: ManuallyDrop<GpuLease>,
    state: UnsafeCell<State<R>>,
}
pub struct SharedBar2<R> {
    pointer: Option<NonNull<Stored<R>>>,
}
pub struct Reference<R> {
    pointer: Option<NonNull<Stored<R>>>,
}
pub struct Mapping<R> {
    reference: Reference<R>,
    slot: usize,
    id: u64,
    start: u64,
    bytes: u64,
    live: bool,
    complete: bool,
}
pub struct Failure<R> {
    pub error: Error,
    pub owner: Option<SharedBar2<R>>,
    pub fault: Option<FaultOwner<R>>,
}
struct StateGuard<'a, R> {
    stored: &'a Stored<R>,
    state: &'a mut State<R>,
}
impl<R> Drop for StateGuard<'_, R> {
    fn drop(&mut self) {
        self.stored.busy.store(false, Ordering::Release);
    }
}
fn status(error: Error) -> NvStatus {
    match error {
        Error::Dependency(_) => NvStatus::NOT_SUPPORTED,
        Error::Foreign => NvStatus::INVALID_ARGUMENT,
        _ => NvStatus(0x40),
    }
}
fn phase<R>(stored: &Stored<R>) -> Phase {
    match stored.phase.load(Ordering::Acquire) {
        0 => Phase::Constructing,
        1 => Phase::Staged,
        2 => Phase::Frozen,
        3 => Phase::Binding,
        4 => Phase::Bound,
        5 => Phase::Invalidating,
        6 => Phase::Active,
        7 => Phase::Retired,
        8 => Phase::Closing,
        _ => Phase::Failed,
    }
}
fn set_phase<R>(stored: &Stored<R>, value: Phase) {
    stored.phase.store(value as u8, Ordering::Release);
}
fn lock_state<'a, R>(
    stored: &'a Stored<R>,
    operation: Option<&LockedGpuRegisters>,
    alive: bool,
) -> Result<StateGuard<'a, R>, Error> {
    if let Some(operation) = operation {
        if !operation.matches_gpu(&stored.gpu) {
            return Err(Error::Foreign);
        }
    }
    if alive {
        stored.gpu.identity().map_err(Error::Gpu)?;
    }
    stored
        .busy
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .map_err(|_| Error::Busy)?;
    // All state mutations are serialized, including post-retirement cleanup
    // without a GPU mutex. Header identity/reference fields remain immutable.
    Ok(StateGuard {
        stored,
        state: unsafe { &mut *stored.state.get() },
    })
}
fn capacity(plan: BoardPlan) -> Result<usize, Error> {
    let mut nodes = 1u64;
    for window in [plan.visible(), Some(plan.hidden())].into_iter().flatten() {
        for shift in [47, 38, 29, 21] {
            nodes = nodes
                .checked_add(
                    ((window.end_exclusive() - 1) >> shift) - (window.start() >> shift) + 1,
                )
                .ok_or(Error::State)?;
        }
    }
    let count = usize::try_from(nodes).map_err(|_| Error::State)?;
    if !(5..=4096).contains(&count) {
        return Err(Error::State);
    }
    Ok(count)
}
impl<R> SharedBar2<R> {
    /// # Safety
    /// Caller has admitted this as the SINGLE canonical root for the actual
    /// owned physical GV100 PF. Existing BAR2 users/root/CPU mappings have been
    /// quiesced and retired/preserved through actual hardware initialization;
    /// cold state is never inferred. plan is from actual initialized formats,
    /// complete board visible/hidden demand and runtime policy; gpu_id is the
    /// actual retained runtime identity. Fault producer/IRQs remain disabled.
    /// No operation mutex is already held. Parent retains this owner outside its
    /// GPU driver-base cycle and closes all references before final teardown.
    #[allow(clippy::result_large_err)] // Returns actual fault/GPU ownership on every admission failure.
    pub unsafe fn prepare_after_admission(
        fault: FaultOwner<R>,
        pci: *mut c_void,
        bits: u32,
        plan: BoardPlan,
        gpu_id: GpuId,
    ) -> Result<Self, Failure<R>> {
        unsafe {
            if !nv_rs_clock_store_process_context() {
                return Err(Failure {
                    error: Error::Memory(-11),
                    owner: None,
                    fault: Some(fault),
                });
            }
            if fault
                .default_size_progress()
                .is_none_or(|s| s.phase() != nv_rs_core::mmu::fault_setup::Phase::Complete)
            {
                return Err(Failure {
                    error: Error::Dependency(Dependency::ActualDefaultFaultSize),
                    owner: None,
                    fault: Some(fault),
                });
            }
            let gpu = match fault.gpu_reference() {
                Ok(g) => g,
                Err(e) => {
                    return Err(Failure {
                        error: Error::Fault(e),
                        owner: None,
                        fault: Some(fault),
                    })
                }
            };
            if !gpu.matches_pci(pci) || bits != 32 {
                return Err(Failure {
                    error: Error::Foreign,
                    owner: None,
                    fault: Some(fault),
                });
            }
            let id = match NEXT_ROOT
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            {
                Ok(v) => v,
                Err(_) => {
                    return Err(Failure {
                        error: Error::State,
                        owner: None,
                        fault: Some(fault),
                    })
                }
            };
            let Some(pointer) = NonNull::new(
                nv_rs_clock_store_alloc(mem::size_of::<Stored<R>>()).cast::<Stored<R>>(),
            ) else {
                return Err(Failure {
                    error: Error::Memory(-12),
                    owner: None,
                    fault: Some(fault),
                });
            };
            let raw = pointer.as_ptr();
            ptr::addr_of_mut!((*raw).references).write(AtomicU32::new(1));
            ptr::addr_of_mut!((*raw).closing).write(AtomicBool::new(false));
            ptr::addr_of_mut!((*raw).busy).write(AtomicBool::new(false));
            ptr::addr_of_mut!((*raw).phase).write(AtomicU8::new(Phase::Constructing as u8));
            ptr::addr_of_mut!((*raw).id).write(id);
            ptr::addr_of_mut!((*raw).gpu).write(ManuallyDrop::new(gpu));
            let state = ptr::addr_of_mut!((*raw).state).cast::<State<R>>();
            ptr::addr_of_mut!((*state).fault).write(Some(ManuallyDrop::new(fault)));
            ptr::addr_of_mut!((*state).arena).write(None);
            ptr::addr_of_mut!((*state).instance).write(None);
            ptr::addr_of_mut!((*state).instance_pin).write(None);
            ptr::addr_of_mut!((*state).pending_dma).write(None);
            ptr::addr_of_mut!((*state).plan).write(plan);
            ptr::addr_of_mut!((*state).gpu_id).write(gpu_id);
            ptr::addr_of_mut!((*state).fault_start).write(plan.hidden().start());
            ptr::addr_of_mut!((*state).fault_bytes).write(0);
            for i in 0..MAPPINGS {
                ptr::addr_of_mut!((*state).mappings)
                    .cast::<Option<Record>>()
                    .add(i)
                    .write(core::hint::black_box(None));
            }
            ptr::addr_of_mut!((*state).next_mapping).write(1);
            ptr::addr_of_mut!((*state).hardware_attempted).write(false);
            ptr::addr_of_mut!((*state).retired).write(false);
            ptr::addr_of_mut!((*state).bind).write(None);
            ptr::addr_of_mut!((*state).tlb).write(None);
            ptr::addr_of_mut!((*state).failure).write(None);
            let mut owner = Self {
                pointer: Some(pointer),
            };
            if let Err(error) = owner.build(pci, bits) {
                let s = pointer.as_ref();
                set_phase(s, Phase::Failed);
                (*s.state.get()).failure = Some(error);
                return Err(Failure {
                    error,
                    owner: Some(owner),
                    fault: None,
                });
            }
            Ok(owner)
        }
    }
    fn stored(&self) -> Result<&Stored<R>, Error> {
        Ok(unsafe { self.pointer.ok_or(Error::State)?.as_ref() })
    }
    unsafe fn build(&mut self, pci: *mut c_void, bits: u32) -> Result<(), Error> {
        unsafe {
            let stored = self.stored()?;
            let operation = stored.gpu.lock_register_io().map_err(Error::Gpu)?;
            let guard = lock_state(stored, Some(&operation), true)?;
            let state = &mut *guard.state;
            let fault = state.fault.as_ref().ok_or(Error::State)?;
            let extent = fault.unpublished_extent().map_err(Error::Fault)?;
            let logical = fault.unpublished_logical_bytes().map_err(Error::Fault)?;
            if logical != u64::from(state.plan.demand().nonreplayable_bytes())
                || state.plan.format().version() != 2
                || extent.1 > state.plan.hidden().bytes()
            {
                return Err(Error::Board(bar2::Error::Demand));
            }
            state.fault_bytes = extent.1;
            state.arena = Some(
                match LinuxArena::prepare(
                    pci,
                    bits,
                    capacity(state.plan)?,
                    Architecture::Volta,
                    false,
                ) {
                    Ok(a) => a,
                    Err(f) => {
                        state.arena = f.owner;
                        return Err(Error::Tables(f.error));
                    }
                },
            );
            let arena = state.arena.as_mut().ok_or(Error::State)?;
            for window in [state.plan.visible(), Some(state.plan.hidden())]
                .into_iter()
                .flatten()
            {
                for va in (window.start()..window.end_exclusive()).step_by(4096) {
                    arena.sparsify_4k(va).map_err(Error::Tables)?;
                }
            }
            for offset in (0..extent.1).step_by(4096) {
                arena
                    .map_4k(
                        state.fault_start + offset,
                        Pte {
                            address: extent.0 + offset,
                            aperture: Aperture::SystemCoherent,
                            protection: Protection::ReadWriteAtomic,
                            cached: false,
                            access_counters_disabled: false,
                        },
                    )
                    .map_err(Error::Tables)?;
            }
            let dma = LinuxDma::from_owned_pci(pci, bits).map_err(Error::Backend)?;
            let manager = match Manager::new_retaining(
                dma,
                Constraints {
                    dma_bits: bits as u8,
                    max_segment_bytes: 4096,
                    segment_boundary_mask: u64::MAX,
                },
            ) {
                Ok(m) => m,
                Err((e, b)) => {
                    state.pending_dma = Some(b);
                    return Err(Error::Dma(e));
                }
            };
            state.instance = Some(LinuxInstance::new(manager));
            let instance = state.instance.as_mut().ok_or(Error::State)?;
            instance.initialize().map_err(Error::Instance)?;
            let pdb = ramin::encode_pdb(
                Some(RootDescriptor {
                    dma_address: arena.root_address().map_err(Error::Tables)?,
                    aperture: RootAperture::SystemCoherent,
                    volatile: true,
                }),
                Target::Base,
                false,
                BaseFeatures {
                    version2: true,
                    big_page_64k: state.plan.format().big_page_size() == 65536,
                },
            )
            .map_err(Error::Ramin)?;
            instance
                .commit(Update {
                    pdb,
                    va_limit: Some(VaLimit {
                        offset: 0x208,
                        value: state.plan.va_limit() | 4095,
                    }),
                    ats: None,
                    magic: None,
                })
                .map_err(Error::Instance)?;
            instance.flush_system_memory().map_err(Error::Instance)?;
            set_phase(stored, Phase::Staged);
            Ok(())
        }
    }
    pub fn phase(&self) -> Result<Phase, Error> {
        Ok(phase(self.stored()?))
    }
    pub fn reference(&self) -> Result<Reference<R>, Error> {
        let stored = self.stored()?;
        stored.gpu.identity().map_err(Error::Gpu)?;
        if stored.closing.load(Ordering::Acquire)
            || !matches!(
                phase(stored),
                Phase::Staged
                    | Phase::Frozen
                    | Phase::Binding
                    | Phase::Bound
                    | Phase::Invalidating
                    | Phase::Active
            )
        {
            return Err(Error::State);
        }
        stored
            .references
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                if v == 0 || v == u32::MAX {
                    None
                } else {
                    Some(v + 1)
                }
            })
            .map_err(|_| Error::State)?;
        Ok(Reference {
            pointer: self.pointer,
        })
    }
    /// CPU inspection only while the entire root is unpublished and editable.
    pub fn inspect_unpublished(
        &self,
        operation: &mut LockedGpuRegisters,
        address: u64,
    ) -> Result<[u64; 5], Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, Some(operation), true)?;
        if phase(stored) != Phase::Staged {
            return Err(Error::State);
        }
        guard
            .state
            .arena
            .as_mut()
            .ok_or(Error::State)?
            .inspect_4k(address)
            .map_err(Error::Tables)
    }
    pub fn root_address(&self) -> Result<u64, Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, None, true)?;
        guard
            .state
            .arena
            .as_ref()
            .ok_or(Error::State)?
            .root_address()
            .map_err(Error::Tables)
    }
    pub fn freeze(&mut self, operation: &mut LockedGpuRegisters) -> Result<(), Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, Some(operation), true)?;
        let s = &mut *guard.state;
        if phase(stored) != Phase::Staged {
            return Err(Error::State);
        }
        s.arena
            .as_mut()
            .ok_or(Error::State)?
            .freeze()
            .map_err(Error::Tables)?;
        s.instance_pin = Some(
            s.instance
                .as_mut()
                .ok_or(Error::State)?
                .freeze()
                .map_err(Error::Instance)?,
        );
        set_phase(stored, Phase::Frozen);
        Ok(())
    }
    /// # Safety
    /// Actual BAR2 consumers remain quiescent until bind+TLB completion, CPU
    /// scratch/IRQ prerequisites, and the enclosing native path are admitted.
    /// Physical mode additionally requires every global BAR2 consumer, CPU
    /// aperture user, channel, IRQ and deferred worker quiescent, with no future
    /// publication. Its completed bind and TLB sequence permanently retires this root.
    pub unsafe fn issue_bind(
        &mut self,
        operation: &mut LockedGpuRegisters,
        mode: BindMode,
    ) -> Result<(), Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, Some(operation), true)?;
        let s = &mut *guard.state;
        if mode == BindMode::Virtual && phase(stored) != Phase::Frozen
            || mode == BindMode::Physical && phase(stored) != Phase::Active
        {
            return Err(Error::State);
        }
        let word = bar2::encode_bind(
            mode,
            Some(InstanceLocation {
                address: s
                    .instance
                    .as_ref()
                    .ok_or(Error::State)?
                    .dma_address()
                    .map_err(Error::Instance)?,
                aperture: RootAperture::SystemCoherent,
            }),
        )
        .map_err(Error::Board)?;
        s.hardware_attempted = true;
        s.bind = Some(Bind {
            mode,
            waiting: false,
            complete: false,
            remaining: 0,
            last: NvStatus::OK,
        });
        s.tlb = None;
        set_phase(stored, Phase::Binding);
        let result = (|| {
            operation.write(0x1714, word).map_err(Error::Gpu)?;
            s.fault
                .as_mut()
                .ok_or(Error::State)?
                .flush_bar2_cpu_writes()
                .map_err(Error::Fault)?;
            Ok(())
        })();
        if let Err(e) = result {
            s.failure = Some(e);
            set_phase(stored, Phase::Failed);
        }
        result
    }
    pub fn begin_wait<T: timeout::Io>(
        &mut self,
        operation: &mut LockedGpuRegisters,
        timing: &mut T,
        session: &mut Session,
    ) -> Result<Progress, Error> {
        let gpu = {
            let stored = self.stored()?;
            let guard = lock_state(stored, Some(operation), true)?;
            guard.state.gpu_id
        };
        self.begin_wait_on(
            &mut SplitWait {
                operation,
                timing,
                gpu,
            },
            session,
        )
    }
    pub fn begin_wait_on<C: WaitContext>(
        &mut self,
        context: &mut C,
        session: &mut Session,
    ) -> Result<Progress, Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, Some(context.operation()), true)?;
        let s = &mut *guard.state;
        if context.gpu_id() != s.gpu_id {
            return Err(Error::ForeignSession);
        }
        if phase(stored) != Phase::Binding {
            return Err(Error::State);
        }
        let bind = s.bind.as_mut().ok_or(Error::State)?;
        if bind.waiting || session.gpu_id() != Some(s.gpu_id) {
            return Err(Error::ForeignSession);
        }
        let gpu = context.gpu_state(s.gpu_id).map_err(Error::Service)?;
        if gpu.reset_917 || gpu.reset_918 != 0 || gpu.reset_926 {
            set_phase(stored, Phase::Failed);
            return Ok(Progress::ResetSkipped);
        }
        bind.remaining = session.begin(context).map_err(Error::Service)?.get();
        bind.waiting = true;
        Ok(Progress::Pending)
    }
    pub fn poll_bind<T: timeout::Io>(
        &mut self,
        operation: &mut LockedGpuRegisters,
        timing: &mut T,
        session: &mut Session,
    ) -> Result<Progress, Error> {
        let gpu = {
            let stored = self.stored()?;
            let guard = lock_state(stored, Some(operation), true)?;
            guard.state.gpu_id
        };
        self.poll_bind_on(
            &mut SplitWait {
                operation,
                timing,
                gpu,
            },
            session,
        )
    }
    pub fn poll_bind_on<C: WaitContext>(
        &mut self,
        context: &mut C,
        session: &mut Session,
    ) -> Result<Progress, Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, Some(context.operation()), true)?;
        let s = &mut *guard.state;
        if context.gpu_id() != s.gpu_id {
            return Err(Error::ForeignSession);
        }
        if phase(stored) != Phase::Binding || session.gpu_id() != Some(s.gpu_id) {
            return Err(Error::ForeignSession);
        }
        let bind = s.bind.as_mut().ok_or(Error::State)?;
        if !bind.waiting {
            return Err(Error::State);
        }
        let result = (|| {
            if context.bind_status()? & 0xc == 0 {
                bind.complete = true;
                return Ok(Progress::Complete);
            }
            if bind.last == timeout::EXPIRED {
                return Err(Error::Timeout);
            }
            if bind.remaining == 0 {
                return Err(Error::SafetyCap);
            }
            bind.remaining -= 1;
            bind.last = session.check(context, 0x15d8).map_err(Error::Service)?;
            Ok(Progress::Pending)
        })();
        match result {
            Ok(Progress::Complete) => set_phase(stored, Phase::Bound),
            Err(e) => {
                s.failure = Some(e);
                set_phase(stored, Phase::Failed);
            }
            _ => {}
        }
        result
    }
    /// # Safety
    /// Actual selected PF single-GPU invalidate route and real timeout/current-
    /// thread services, with no concurrent invalidation, are owned by caller.
    pub unsafe fn begin_tlb<T: timeout::Io>(
        &mut self,
        operation: &mut LockedGpuRegisters,
        timing: &mut T,
        session: &mut Session,
    ) -> Result<(), Error> {
        unsafe {
            let gpu = {
                let stored = self.stored()?;
                let guard = lock_state(stored, Some(operation), true)?;
                guard.state.gpu_id
            };
            self.begin_tlb_on(
                &mut SplitWait {
                    operation,
                    timing,
                    gpu,
                },
                session,
            )
        }
    }
    /// # Safety
    /// Same admission as begin_tlb: actual selected single-GPU invalidate route,
    /// real timeout/current-thread services and no concurrent invalidate.
    pub unsafe fn begin_tlb_on<C: WaitContext>(
        &mut self,
        context: &mut C,
        session: &mut Session,
    ) -> Result<(), Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, Some(context.operation()), true)?;
        let s = &mut *guard.state;
        if context.gpu_id() != s.gpu_id {
            return Err(Error::ForeignSession);
        }
        if phase(stored) != Phase::Bound || s.bind.is_none_or(|b| !b.complete) || s.tlb.is_some() {
            return Err(Error::State);
        }
        s.tlb = Some(
            rm_tlb::Invalidate::coherent_root(
                s.gpu_id,
                s.arena
                    .as_ref()
                    .ok_or(Error::State)?
                    .root_address()
                    .map_err(Error::Tables)?,
            )
            .map_err(Error::Tlb)?,
        );
        set_phase(stored, Phase::Invalidating);
        s.tlb
            .as_mut()
            .ok_or(Error::State)?
            .begin(context, session)
            .map_err(Error::Tlb)
    }
    pub fn poll_tlb<T: timeout::Io, S: rm_tlb::FlushServices>(
        &mut self,
        operation: &mut LockedGpuRegisters,
        timing: &mut T,
        session: &mut Session,
        services: &mut S,
    ) -> Result<Progress, Error> {
        let gpu = {
            let stored = self.stored()?;
            let guard = lock_state(stored, Some(operation), true)?;
            guard.state.gpu_id
        };
        self.poll_tlb_on(
            &mut SplitFlush {
                wait: SplitWait {
                    operation,
                    timing,
                    gpu,
                },
                services,
            },
            session,
        )
    }
    pub fn poll_tlb_on<C: WaitContext + rm_tlb::FlushServices>(
        &mut self,
        context: &mut C,
        session: &mut Session,
    ) -> Result<Progress, Error> {
        let stored = self.stored()?;
        let guard = lock_state(stored, Some(context.operation()), true)?;
        let s = &mut *guard.state;
        if context.gpu_id() != s.gpu_id {
            return Err(Error::ForeignSession);
        }
        if phase(stored) != Phase::Invalidating {
            return Err(Error::State);
        }
        let result = s
            .tlb
            .as_mut()
            .ok_or(Error::State)?
            .poll_on(context, session)
            .map_err(Error::Tlb);
        match result {
            Ok(rm_tlb::Poll::Complete) => {
                if s.bind.ok_or(Error::State)?.mode == BindMode::Virtual {
                    set_phase(stored, Phase::Active);
                } else {
                    unsafe {
                        let arena = s.arena.as_mut().ok_or(Error::State)?;
                        if arena.state() == Ok(arena_tables::State::Frozen) {
                            arena.thaw_after_gpu_quiescence().map_err(Error::Tables)?;
                        }
                        if let Some(pin) = s.instance_pin.take() {
                            if let Err((e, pin)) = s
                                .instance
                                .as_mut()
                                .ok_or(Error::State)?
                                .thaw_after_gpu_quiescence(pin)
                            {
                                s.instance_pin = Some(pin);
                                return Err(Error::Instance(e));
                            }
                        }
                    }
                    s.retired = true;
                    set_phase(stored, Phase::Retired);
                }
                Ok(Progress::Complete)
            }
            Ok(rm_tlb::Poll::Pending) => Ok(Progress::Pending),
            Ok(rm_tlb::Poll::Skipped) => {
                set_phase(stored, Phase::Failed);
                Ok(Progress::ResetSkipped)
            }
            Err(e) => {
                s.failure = Some(e);
                set_phase(stored, Phase::Failed);
                Err(e)
            }
        }
    }
    /// # Safety
    /// Actual complete GPU/root/IRQ/producer/worker quiescence and externally
    /// completed unbind/reset are proven. Software removal alone is insufficient.
    /// No further CPU register/root operations race this retirement.
    pub unsafe fn retire_after_gpu_quiescence(
        &mut self,
        operation: Option<&mut LockedGpuRegisters>,
    ) -> Result<(), Error> {
        unsafe {
            let stored = self.stored()?;
            let guard = lock_state(stored, operation.as_deref(), false)?;
            let s = &mut *guard.state;
            if s.arena
                .as_ref()
                .is_some_and(|a| a.state() == Ok(arena_tables::State::Frozen))
            {
                s.arena
                    .as_mut()
                    .ok_or(Error::State)?
                    .thaw_after_gpu_quiescence()
                    .map_err(Error::Tables)?;
            }
            if let Some(pin) = s.instance_pin.take() {
                if let Err((e, pin)) = s
                    .instance
                    .as_mut()
                    .ok_or(Error::State)?
                    .thaw_after_gpu_quiescence(pin)
                {
                    s.instance_pin = Some(pin);
                    return Err(Error::Instance(e));
                }
            }
            s.retired = true;
            set_phase(stored, Phase::Retired);
            Ok(())
        }
    }
    pub fn close(&mut self) -> Result<(), Error> {
        let Some(pointer) = self.pointer else {
            return Ok(());
        };
        let stored = unsafe { pointer.as_ref() };
        if stored.references.load(Ordering::Acquire) != 1 {
            return Err(Error::Busy);
        }
        stored.closing.store(true, Ordering::Release);
        let guard = lock_state(stored, None, false)?;
        let s = &mut *guard.state;
        if s.mappings.iter().any(Option::is_some) || s.hardware_attempted && !s.retired {
            return Err(Error::State);
        }
        set_phase(stored, Phase::Closing);
        if let Some(arena) = s.arena.as_mut() {
            if arena.state() == Ok(arena_tables::State::Frozen) {
                unsafe {
                    arena.thaw_after_gpu_quiescence().map_err(Error::Tables)?;
                }
            }
        }
        if let Some(pin) = s.instance_pin.take() {
            if let Err((e, pin)) = unsafe {
                s.instance
                    .as_mut()
                    .ok_or(Error::State)?
                    .thaw_after_gpu_quiescence(pin)
            } {
                s.instance_pin = Some(pin);
                return Err(Error::Instance(e));
            }
        }
        if let Some(instance) = s.instance.as_mut() {
            instance.close().map_err(Error::Instance)?;
        }
        s.instance = None;
        if let Some(arena) = s.arena.as_mut() {
            arena.close().map_err(Error::Tables)?;
        }
        s.arena = None;
        if let Some(dma) = s.pending_dma.as_mut() {
            dma.close_in_place().map_err(Error::Backend)?;
        }
        s.pending_dma = None;
        if let Some(fault) = s.fault.as_mut() {
            fault.close_unpublished().map_err(Error::Fault)?;
            unsafe {
                ManuallyDrop::drop(fault);
            }
        }
        s.fault = None;
        drop(guard);
        let gpu = unsafe { ptr::read(ptr::addr_of!((*pointer.as_ptr()).gpu)) };
        let code = unsafe { nv_rs_clock_store_free(pointer.as_ptr().cast()) };
        if code != 0 {
            // The unchanged header still retains its ManuallyDrop GPU lease.
            return Err(Error::Memory(code));
        }
        self.pointer = None;
        let mut gpu = gpu;
        unsafe { ManuallyDrop::drop(&mut gpu) };
        Ok(())
    }
}
impl<R> Drop for SharedBar2<R> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
impl<R> Reference<R> {
    fn stored(&self) -> Result<&Stored<R>, Error> {
        Ok(unsafe { self.pointer.ok_or(Error::State)?.as_ref() })
    }
    pub fn try_clone(&self) -> Result<Self, Error> {
        let s = self.stored()?;
        if s.closing.load(Ordering::Acquire) {
            return Err(Error::State);
        }
        s.references
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                if v == 0 || v == u32::MAX {
                    None
                } else {
                    Some(v + 1)
                }
            })
            .map_err(|_| Error::State)?;
        Ok(Self {
            pointer: self.pointer,
        })
    }
    pub fn active(&self) -> Result<bool, Error> {
        let s = self.stored()?;
        s.gpu.identity().map_err(Error::Gpu)?;
        Ok(phase(s) == Phase::Active)
    }
    fn insert(
        &mut self,
        backing: DeviceMapping,
        operation: &mut LockedGpuRegisters,
    ) -> MapAttempt<Mapping<R>> {
        let pointer = match self.pointer {
            Some(p) => p,
            None => {
                return MapAttempt {
                    status: Err(status(Error::Dependency(Dependency::MissingCanonicalRoot))),
                    mapping: None,
                }
            }
        };
        let token_reference = match self.try_clone() {
            Ok(r) => r,
            Err(e) => {
                return MapAttempt {
                    status: Err(status(e)),
                    mapping: None,
                }
            }
        };
        let stored = unsafe { pointer.as_ref() };
        let guard = match lock_state(stored, Some(operation), true) {
            Ok(g) => g,
            Err(e) => {
                return MapAttempt {
                    status: Err(status(e)),
                    mapping: None,
                }
            }
        };
        let s = &mut *guard.state;
        if phase(stored) != Phase::Staged {
            return MapAttempt {
                status: Err(status(Error::Dependency(
                    Dependency::LiveMappingTransaction,
                ))),
                mapping: None,
            };
        }
        if backing.bytes == 0
            || backing.address & 4095 != 0
            || backing.bytes & 4095 != 0
            || backing
                .address
                .checked_add(backing.bytes)
                .is_none_or(|e| e > 1u64 << 58)
        {
            return MapAttempt {
                status: Err(NvStatus::INVALID_ARGUMENT),
                mapping: None,
            };
        }
        let Some(slot) = s.mappings.iter().position(Option::is_none) else {
            return MapAttempt {
                status: Err(status(Error::State)),
                mapping: None,
            };
        };
        let mut start = s.plan.hidden().start();
        loop {
            let Some(end) = start.checked_add(backing.bytes) else {
                return MapAttempt {
                    status: Err(NvStatus::INVALID_ARGUMENT),
                    mapping: None,
                };
            };
            if end > s.plan.hidden().end_exclusive() {
                return MapAttempt {
                    status: Err(status(Error::State)),
                    mapping: None,
                };
            }
            let mut next = start;
            if start < s.fault_start + s.fault_bytes && s.fault_start < end {
                next = s.fault_start + s.fault_bytes;
            }
            for r in s.mappings.iter().flatten() {
                if start < r.start + r.bytes && r.start < end {
                    next = next.max(r.start + r.bytes);
                }
            }
            if next == start {
                break;
            }
            start = next;
        }
        let id = s.next_mapping;
        let Some(next) = id.checked_add(1) else {
            return MapAttempt {
                status: Err(status(Error::State)),
                mapping: None,
            };
        };
        s.next_mapping = next;
        s.mappings[slot] = Some(Record {
            id,
            start,
            bytes: backing.bytes,
            inserted: 0,
            complete: false,
        });
        let mut token = Mapping {
            reference: token_reference,
            slot,
            id,
            start,
            bytes: backing.bytes,
            live: true,
            complete: false,
        };
        let result = (|| {
            for offset in (0..backing.bytes).step_by(4096) {
                s.arena
                    .as_mut()
                    .ok_or(Error::State)?
                    .map_4k(
                        start + offset,
                        Pte {
                            address: backing.address + offset,
                            aperture: Aperture::SystemCoherent,
                            protection: Protection::ReadWriteAtomic,
                            cached: true,
                            access_counters_disabled: false,
                        },
                    )
                    .map_err(Error::Tables)?;
                s.mappings[slot].as_mut().ok_or(Error::State)?.inserted += 1;
            }
            s.mappings[slot].as_mut().ok_or(Error::State)?.complete = true;
            token.complete = true;
            Ok(())
        })();
        if let Err(e) = result {
            s.failure = Some(e);
        }
        MapAttempt {
            status: result.map_err(status),
            mapping: Some(token),
        }
    }
}
impl<R> Drop for Reference<R> {
    fn drop(&mut self) {
        if let Some(p) = self.pointer.take() {
            unsafe { p.as_ref() }
                .references
                .fetch_sub(1, Ordering::Release);
        }
    }
}
/// Missing canonical admission is reported before method buffers can be mapped.
pub fn required_reference<R>(
    root: Option<&SharedBar2<R>>,
    gpu: &GpuLease,
) -> Result<Reference<R>, Error> {
    let root = root.ok_or(Error::Dependency(Dependency::MissingCanonicalRoot))?;
    let reference = root.reference()?;
    if !reference.stored()?.gpu.same_owner(gpu) {
        return Err(Error::Foreign);
    }
    Ok(reference)
}
unsafe impl<R> Bar2Mapper for Reference<R> {
    type Mapping = Mapping<R>;
    fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        self.stored()
            .is_ok_and(|s| !s.closing.load(Ordering::Acquire) && s.gpu.same_owner(gpu))
    }
    unsafe fn insert_system_coherent(
        &mut self,
        backing: DeviceMapping,
        operation: &mut LockedGpuRegisters,
    ) -> MapAttempt<Self::Mapping> {
        self.insert(backing, operation)
    }
    fn address(&self, mapping: &Mapping<R>) -> Result<u64, NvStatus> {
        if self.pointer != mapping.reference.pointer || !mapping.live || !mapping.complete {
            return Err(NvStatus(0x40));
        }
        let stored = self.stored().map_err(status)?;
        stored.gpu.identity().map_err(|_| NvStatus(0x40))?;
        if !matches!(
            phase(stored),
            Phase::Staged
                | Phase::Frozen
                | Phase::Binding
                | Phase::Bound
                | Phase::Invalidating
                | Phase::Active
        ) {
            return Err(NvStatus(0x40));
        }
        Ok(mapping.start)
    }
    unsafe fn remove(
        &mut self,
        mapping: &mut Mapping<R>,
        operation: Option<&mut LockedGpuRegisters>,
    ) -> Result<(), NvStatus> {
        if self.pointer != mapping.reference.pointer || !mapping.live {
            return Err(NvStatus(0x40));
        }
        let stored = self.stored().map_err(status)?;
        let guard = lock_state(stored, operation.as_deref(), false).map_err(status)?;
        let s = &mut *guard.state;
        if !matches!(phase(stored), Phase::Staged | Phase::Retired) {
            return Err(status(Error::Dependency(
                Dependency::LiveMappingTransaction,
            )));
        }
        let record = s
            .mappings
            .get_mut(mapping.slot)
            .and_then(Option::as_mut)
            .filter(|r| r.id == mapping.id && r.start == mapping.start && r.bytes == mapping.bytes)
            .ok_or(NvStatus(0x40))?;
        if phase(stored) == Phase::Staged {
            s.arena
                .as_mut()
                .ok_or(NvStatus(0x40))?
                .recover()
                .map_err(|e| status(Error::Tables(e)))?;
            while record.inserted != 0 {
                let offset = (record.inserted - 1) * 4096;
                s.arena
                    .as_mut()
                    .ok_or(NvStatus(0x40))?
                    .restore_sparse_4k(record.start + offset)
                    .map_err(|e| status(Error::Tables(e)))?;
                record.inserted -= 1;
            }
        }
        s.mappings[mapping.slot] = None;
        mapping.live = false;
        mapping.complete = false;
        Ok(())
    }
    fn close(&mut self) -> Result<(), NvStatus> {
        if let Some(p) = self.pointer.take() {
            unsafe { p.as_ref() }
                .references
                .fetch_sub(1, Ordering::Release);
        }
        Ok(())
    }
}
