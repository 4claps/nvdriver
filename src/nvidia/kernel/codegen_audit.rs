//! Compile-only roots retaining exact production constructors and payload
//! writers. This feature is never part of a loaded module; no wrapper executes
//! or changes ownership semantics to force code generation.
use crate::{
    gpu::GpuLease,
    small_vm::{Error, Layout, PrepareFailure, Program, SmallVm},
};
use core::{ffi::c_void, num::NonZeroU32};
use nv_rs_core::compute::gv100::{self, Validated, CONSTANT_WORDS, PUSH_WORDS, QMD_WORDS};
use nv_rs_core::fifo::{context, deadline, lpwr, preempt, switch, timeslice};
use nv_rs_core::{
    gpu::{
        gv100::{
            nonstall,
            stall_routes::{Engine, Route, StallRoutes},
        },
        timer::interrupt,
    },
    mmu::engine_cache::Published,
};

// Retain the real DMA/table constructors with an actual register-owner type.
// No timeout/flush service is invented to instantiate the still-generic waits.
type Registers = crate::fault_ring::Gv100Registers<crate::gpu::LockedGpuRegisters>;
type Bar2 = crate::shared_bar2::SharedBar2<Registers>;
type Bar2Reference = crate::shared_bar2::Reference<Registers>;
type Bar2Mapping = crate::shared_bar2::Mapping<Registers>;
type Fault = crate::fault_owner::FaultOwner<Registers>;
type IrqRegisters<'a> = crate::pci::IrqRegisters<'a>;
type IrqDispatch = fn(&mut IrqRegisters<'_>, Engine) -> nv_rs_abi::NvStatus;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_NONSTALL_SERVICE: unsafe fn(
    &crate::pci::LinuxPci,
    &nonstall::DeviceState,
    Option<&StallRoutes<'_>>,
    IrqDispatch,
) -> Result<
    nonstall::ServiceResult,
    nv_rs_abi::NvStatus,
> = gv100_nonstall_service;
unsafe fn gv100_nonstall_service(
    pci: &crate::pci::LinuxPci,
    state: &nonstall::DeviceState,
    routes: Option<&StallRoutes<'_>>,
    dispatch: IrqDispatch,
) -> Result<nonstall::ServiceResult, nv_rs_abi::NvStatus> {
    unsafe { nonstall::service(&mut pci.irq_registers(), state, routes, dispatch) }
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_TIMER_ACK: unsafe fn(
    &crate::pci::LinuxPci,
    interrupt::Kind,
    Option<fn()>,
) -> Result<bool, nv_rs_abi::NvStatus> = crate::timer::service_interrupt::<fn()>;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_DEADLINE: fn(
    &mut crate::fifo_ids::ChannelIds,
    u64,
    u32,
) -> Result<(), crate::fifo_ids::Error> = crate::fifo_ids::ChannelIds::schedule_deadline;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_NAMESPACE: unsafe fn(
    GpuLease,
    u16,
) -> Result<
    crate::fifo_ids::FifoNamespace,
    crate::fifo_ids::CreationFailure,
> = crate::fifo_ids::FifoNamespace::attach_gv100;
type DeadlineExpiry = fn(u16) -> Result<(), nv_rs_abi::NvStatus>;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_ROTATION: fn(&mut u32, &mut [timeslice::Member]) =
    timeslice::select_round_robin;
type TimesliceDiagnostic = fn(timeslice::Diagnostic);
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_RUNLIST_PREEMPT: unsafe fn(
    &GpuLease,
    &crate::pci::LinuxPci,
    &mut preempt::Request,
    &preempt::Policy,
    &mut dyn preempt::Services,
    Option<NonZeroU32>,
) -> Result<
    preempt::Wait,
    nv_rs_abi::NvStatus,
> = crate::fifo_init::preempt_runlist;
type ContextRestriction = fn(u8) -> Result<bool, nv_rs_abi::NvStatus>;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_CONTEXT: unsafe fn(
    &crate::pci::LinuxPci,
    &mut context::Command,
    &preempt::Policy,
    ContextRestriction,
) -> Result<
    nv_rs_core::gpu::bringup::ExecutedStatus,
    nv_rs_abi::NvStatus,
> = fifo_context;
unsafe fn fifo_context(
    pci: &crate::pci::LinuxPci,
    command: &mut context::Command,
    policy: &preempt::Policy,
    restricted: ContextRestriction,
) -> Result<nv_rs_core::gpu::bringup::ExecutedStatus, nv_rs_abi::NvStatus> {
    unsafe { pci.submit_fifo_context(command, policy, restricted) }
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_CONTEXT_WRAPPER: unsafe fn(
    &crate::pci::LinuxPci,
    &mut context::Dispatch,
    context::DispatchInput<'_>,
    &mut dyn context::DispatchServices,
) -> Result<
    nv_rs_core::gpu::bringup::ExecutedStatus,
    nv_rs_abi::NvStatus,
> = crate::pci::LinuxPci::dispatch_fifo_context;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_LPWR: fn(
    &mut lpwr::Reference,
    &mut dyn lpwr::Services,
) -> Result<bool, nv_rs_abi::NvStatus> = fifo_lpwr;
fn fifo_lpwr(
    reference: &mut lpwr::Reference,
    owner: &mut dyn lpwr::Services,
) -> Result<bool, nv_rs_abi::NvStatus> {
    reference.acquire(owner)
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_MUTEX_ACQUIRE: unsafe fn(
    &crate::pci::LinuxPci,
    &mut lpwr::mutex::Mutex,
    u32,
) -> Result<
    lpwr::Attempt,
    nv_rs_abi::NvStatus,
> = crate::pci::LinuxPci::try_pmu_lpwr_mutex;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_MUTEX_RELEASE: unsafe fn(
    &crate::pci::LinuxPci,
    &mut lpwr::mutex::Mutex,
    u32,
) -> Result<(), nv_rs_abi::NvStatus> = crate::pci::LinuxPci::release_pmu_lpwr_mutex;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_LPWR_ENGINE: fn(
    &mut lpwr::engine::Engine,
    u8,
    &mut dyn lpwr::engine::Operations,
) -> Result<(), nv_rs_abi::NvStatus> = lpwr_engine;
fn lpwr_engine(
    state: &mut lpwr::engine::Engine,
    engine: u8,
    owner: &mut dyn lpwr::engine::Operations,
) -> Result<(), nv_rs_abi::NvStatus> {
    lpwr::engine::disable(state, engine, owner)
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_COMMAND_MEMORY: fn(
    u32,
    u32,
    u16,
    u32,
) -> Result<
    nv_rs_core::gpu::pmu_command_memory::Allocation,
    nv_rs_abi::NvStatus,
> = pmu_command_memory;
fn pmu_command_memory(
    base: u32,
    span: u32,
    bytes: u16,
    offset: u32,
) -> Result<nv_rs_core::gpu::pmu_command_memory::Allocation, nv_rs_abi::NvStatus> {
    let mut memory = nv_rs_core::gpu::pmu_command_memory::CommandMemory::new(base, span)?;
    let allocation = memory.allocate(bytes);
    memory.release(offset)?;
    Ok(allocation)
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_INIT: unsafe fn(
    &crate::pci::LinuxPci,
    &mut crate::pci::PmuPoll<'_, '_>,
) -> Result<u32, nv_rs_core::gpu::pmu_irq::Error> = crate::pci::LinuxPci::service_pmu_irq;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_WAIT: unsafe fn(
    &crate::gpu::GpuLease,
    &mut crate::gpu::LockedGpuRegisters,
    &mut dyn nv_rs_core::gpu::pmu_wait::Services,
    &mut dyn nv_rs_core::gpu::timeout::Io,
    nv_rs_core::gpu::pmu_wait::Mode,
) -> Result<
    nv_rs_core::gpu::bringup::ExecutedStatus,
    crate::adapter_start::PmuWaitError,
> = crate::adapter_start::wait_pmu_ready;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_STARTUP: unsafe fn(
    &crate::gpu::GpuLease,
    &mut crate::gpu::LockedGpuRegisters,
    &mut crate::pci::PmuStartup<'_, '_, '_, dyn crate::pci::PmuStartupOwner<Context = usize>>,
    &mut dyn nv_rs_core::gpu::timeout::Io,
    nv_rs_core::gpu::pmu_wait::Mode,
) -> Result<
    nv_rs_core::gpu::bringup::ExecutedStatus,
    crate::adapter_start::PmuWaitError,
> = pmu_startup;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_STAGE_COMMAND: unsafe fn(
    &crate::pci::LinuxPci,
    &mut crate::pci::PmuMailbox,
    u32,
    &[u8],
) -> Result<(), nv_rs_abi::NvStatus> = crate::pci::LinuxPci::stage_pmu_command;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_PUBLISH_COMMAND: unsafe fn(
    &crate::pci::LinuxPci,
    &mut crate::pci::PmuMailbox,
    u8,
    &[u8],
) -> Result<
    (),
    nv_rs_core::gpu::pmu_queue::Error,
> = crate::pci::LinuxPci::publish_pmu_command;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_SUBMIT_COMMAND: unsafe fn(
    &crate::pci::LinuxPci,
    &mut crate::pci::PmuMailbox,
    nv_rs_core::gpu::pmu_sequence::Request<'_>,
) -> Result<
    nv_rs_core::gpu::pmu_sequence::Submitted,
    nv_rs_core::gpu::pmu_sequence::Error,
> = crate::pci::LinuxPci::submit_pmu_command;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_SUBMIT_SYNC: unsafe fn(
    &crate::gpu::GpuLease,
    &mut crate::gpu::LockedGpuRegisters,
    &mut crate::pci::PmuStartup<'_, '_, '_, dyn crate::pci::PmuStartupOwner<Context = usize>>,
    &mut dyn nv_rs_core::gpu::timeout::Io,
    nv_rs_core::gpu::pmu_sequence::Request<'_>,
    u32,
    u32,
) -> Result<
    Result<nv_rs_core::gpu::pmu_sequence::Submitted, nv_rs_core::gpu::pmu_sequence::Error>,
    crate::adapter_start::PmuWaitError,
> = crate::adapter_start::submit_pmu_sync;

unsafe fn pmu_startup(
    lease: &crate::gpu::GpuLease,
    guard: &mut crate::gpu::LockedGpuRegisters,
    startup: &mut crate::pci::PmuStartup<
        '_,
        '_,
        '_,
        dyn crate::pci::PmuStartupOwner<Context = usize>,
    >,
    io: &mut dyn nv_rs_core::gpu::timeout::Io,
    mode: nv_rs_core::gpu::pmu_wait::Mode,
) -> Result<nv_rs_core::gpu::bringup::ExecutedStatus, crate::adapter_start::PmuWaitError> {
    unsafe { crate::adapter_start::wait_pmu_startup(lease, guard, startup, io, mode) }
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_STALL_SCOPE: unsafe fn(
    &crate::pci::LinuxPci,
    &nv_rs_core::gpu::gv100::stall_routes::StallRoutes<'_>,
    &[nv_rs_core::gpu::gv100::stall_routes::Engine],
    &mut dyn crate::pci::PmuPollOwner<Context = usize>,
    &mut crate::pci::PmuPoll<'_, '_>,
) -> Result<(), nv_rs_abi::NvStatus> = pmu_stall_scope;
unsafe fn pmu_stall_scope(
    pci: &crate::pci::LinuxPci,
    routes: &nv_rs_core::gpu::gv100::stall_routes::StallRoutes<'_>,
    registered: &[nv_rs_core::gpu::gv100::stall_routes::Engine],
    owner: &mut dyn crate::pci::PmuPollOwner<Context = usize>,
    poll: &mut crate::pci::PmuPoll<'_, '_>,
) -> Result<(), nv_rs_abi::NvStatus> {
    unsafe { pci.poll_pmu_irqs(routes, registered, owner, poll) }
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_DEFERRED: unsafe fn(
    &mut nv_rs_core::gpu::pmu_deferred::Deferred,
    nv_rs_core::gpu::pmu_deferred::Policy,
    Option<&nv_rs_core::gpu::pmu_deferred::Cursors>,
    u32,
    &crate::pci::LinuxPci,
    &mut dyn nv_rs_core::gpu::pmu_deferred::Services,
) -> Result<
    nv_rs_core::gpu::bringup::ExecutedStatus,
    nv_rs_abi::NvStatus,
> = pmu_deferred;
unsafe fn pmu_deferred(
    state: &mut nv_rs_core::gpu::pmu_deferred::Deferred,
    policy: nv_rs_core::gpu::pmu_deferred::Policy,
    cursors: Option<&nv_rs_core::gpu::pmu_deferred::Cursors>,
    reason: u32,
    pci: &crate::pci::LinuxPci,
    services: &mut dyn nv_rs_core::gpu::pmu_deferred::Services,
) -> Result<nv_rs_core::gpu::bringup::ExecutedStatus, nv_rs_abi::NvStatus> {
    unsafe { state.deliver(policy, cursors, reason, &mut pci.irq_registers(), services) }
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_PMU_DEFERRED_WORKER: fn(
    &mut nv_rs_core::gpu::pmu_deferred::Deferred,
    &mut dyn nv_rs_core::gpu::pmu_deferred::Services,
) -> Result<
    nv_rs_core::gpu::bringup::ExecutedStatus,
    nv_rs_abi::NvStatus,
> = pmu_worker;
fn pmu_worker(
    state: &mut nv_rs_core::gpu::pmu_deferred::Deferred,
    services: &mut dyn nv_rs_core::gpu::pmu_deferred::Services,
) -> Result<nv_rs_core::gpu::bringup::ExecutedStatus, nv_rs_abi::NvStatus> {
    state.dispatch_worker(services)
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_SWITCH: unsafe fn(
    &GpuLease,
    &crate::pci::LinuxPci,
    &mut dyn switch::Operations,
    &mut switch::Group,
    &mut [timeslice::Member],
    &mut timeslice::Member,
) -> Result<
    switch::Outcome,
    nv_rs_abi::NvStatus,
> = crate::fifo_init::expire_group;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_WEIGHTED: fn(
    u32,
    &mut timeslice::Selection,
    &mut [timeslice::Member],
    &mut timeslice::Member,
    TimesliceDiagnostic,
) -> Result<(), nv_rs_abi::NvStatus> = timeslice::select_member;
type DeadlineInterruptResult = Result<Option<Result<(), nv_rs_abi::NvStatus>>, nv_rs_abi::NvStatus>;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_FIFO_PTIMER: unsafe fn(
    &crate::fifo_ids::FifoNamespace,
    &crate::pci::LinuxPci,
    interrupt::Kind,
    &mut crate::timer::DeadlineTimer<'_>,
    deadline::Mode,
    DeadlineExpiry,
) -> DeadlineInterruptResult = fifo_ptimer;
unsafe fn fifo_ptimer(
    fifo: &crate::fifo_ids::FifoNamespace,
    pci: &crate::pci::LinuxPci,
    kind: interrupt::Kind,
    timer: &mut crate::timer::DeadlineTimer<'_>,
    mode: deadline::Mode,
    expire: DeadlineExpiry,
) -> DeadlineInterruptResult {
    unsafe { fifo.service_deadline_irq(pci, kind, timer, mode, expire) }
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_COLD_PCI_IRQ_POLICY: unsafe fn(
    &mut crate::gpu::LockedGpuRegisters,
) -> Result<crate::irq::ColdPciPolicy, i32> = crate::irq::ColdPciPolicy::resolve;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_STALL_PROGRAM: fn(
    &mut crate::gpu::LockedGpuRegisters,
    nv_rs_core::gpu::gv100::stall::StallPolicy,
) -> Result<(), nv_rs_abi::NvStatus> = nv_rs_core::gpu::gv100::stall::program;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_STALL_PENDING: fn(
    &nv_rs_core::gpu::gv100::stall_routes::StallRoutes<'_>,
    &mut crate::gpu::LockedGpuRegisters,
) -> Result<
    nv_rs_core::gpu::gv100::stall_routes::Engines,
    nv_rs_abi::NvStatus,
> = gv100_stall_pending;

fn gv100_stall_pending(
    routes: &nv_rs_core::gpu::gv100::stall_routes::StallRoutes<'_>,
    io: &mut crate::gpu::LockedGpuRegisters,
) -> Result<nv_rs_core::gpu::gv100::stall_routes::Engines, nv_rs_abi::NvStatus> {
    routes.pending(io)
}
type Gv100EngineCache = nv_rs_core::mmu::engine_cache::EngineCache<22>;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_ENGINE_DISCOVER: fn(
    &mut Gv100EngineCache,
    nv_rs_core::mmu::engine_cache::Owner,
    &mut crate::gpu::LockedGpuRegisters,
    nv_rs_core::gpu::RuntimeVariant,
    &mut nv_rs_core::mmu::engine_discovery::Topology,
) -> Result<
    (),
    nv_rs_core::mmu::engine_cache::BuildFailure,
> = Gv100EngineCache::discover;

type BoundEngineLookup = fn(u32) -> Result<Option<u32>, nv_rs_abi::NvStatus>;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GV100_STALL_FROM_FIFO: for<'a, 'b> fn(
    &'a Published<'b>,
    &'a mut [Route],
    BoundEngineLookup,
) -> Result<
    StallRoutes<'a>,
    nv_rs_abi::NvStatus,
> = gv100_stall_from_fifo;

fn gv100_stall_from_fifo<'a>(
    cache: &'a Published<'_>,
    storage: &'a mut [Route],
    lookup: BoundEngineLookup,
) -> Result<StallRoutes<'a>, nv_rs_abi::NvStatus> {
    StallRoutes::from_fifo(cache, storage, lookup)
}

#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_DEVICE_SOFTWARE_PREPARE: unsafe fn(
    &GpuLease,
    &mut crate::gpu::LockedGpuRegisters,
) -> Result<
    (),
    crate::device_software::Error,
> = crate::device_software::prepare;
// Retain the new actual canonical CPU accessors and named registry composition.
// No identity, diagnostics or thread service is invented to instantiate the
// runtime factory, whose real parent association remains a separate dependency.
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_TIMEOUT_FIELDS: fn(
    &crate::pf_software::PfSoftware,
) -> Result<crate::pf_software::TimeoutFields, i32> =
    crate::pf_software::PfSoftware::timeout_fields;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_TIMEOUT_COMMIT: unsafe fn(
    &mut crate::pf_software::PfSoftware,
    &nv_rs_core::gpu::timeout::config::Defaults,
) -> Result<(), i32> = crate::pf_software::PfSoftware::commit_timeout_defaults;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_TIMEOUT_INTERNAL_COMMIT: unsafe fn(
    &mut crate::pf_software::PfSoftware,
    u32,
) -> Result<(), i32> = crate::pf_software::PfSoftware::commit_timeout_override_internal;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_REGISTRY_DWORD_BASE: fn(
    &mut crate::registry::LinuxRegistry,
    &crate::pf_software::PfSoftware,
    &core::ffi::CStr,
) -> Result<
    nv_rs_core::mmu::init::RegistryRead,
    crate::registry::Error,
> = crate::registry::LinuxRegistry::read_dword_base;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_REGISTRY_DWORD_COMPLETE: fn(
    &mut crate::registry::CompleteDwordRegistry<'_, '_, '_>,
    &core::ffi::CStr,
) -> Result<
    nv_rs_core::mmu::init::RegistryRead,
    nv_rs_abi::NvStatus,
> = registry_dword_complete;
fn registry_dword_complete(
    registry: &mut crate::registry::CompleteDwordRegistry<'_, '_, '_>,
    key: &core::ffi::CStr,
) -> Result<nv_rs_core::mmu::init::RegistryRead, nv_rs_abi::NvStatus> {
    registry.read(key)
}
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_FAULT_PREPARE_DEFAULT: unsafe fn(
    GpuLease,
    *mut c_void,
    u32,
    nv_rs_core::mmu::fault_setup::SizePolicy,
) -> Result<
    Fault,
    (crate::fault_owner::Error, Fault),
> = Fault::prepare_default;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_FAULT_CLOSE: fn(&mut Fault) -> Result<(), crate::fault_owner::Error> =
    Fault::close_unpublished;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_FAULT_RETIRE: unsafe fn(
    &mut Fault,
) -> Result<
    Option<Registers>,
    crate::fault_owner::Error,
> = Fault::close_after_quiescence;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_PREPARE: unsafe fn(
    crate::fault_owner::FaultOwner<Registers>,
    *mut c_void,
    u32,
    nv_rs_core::mmu::bar2::BoardPlan,
    nv_rs_core::gpu::timeout::GpuId,
) -> Result<
    Bar2,
    crate::shared_bar2::Failure<Registers>,
> = Bar2::prepare_after_admission;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_CLOSE: fn(&mut Bar2) -> Result<(), crate::shared_bar2::Error> =
    Bar2::close;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_FREEZE: fn(
    &mut Bar2,
    &mut crate::gpu::LockedGpuRegisters,
) -> Result<(), crate::shared_bar2::Error> = Bar2::freeze;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_BIND: unsafe fn(
    &mut Bar2,
    &mut crate::gpu::LockedGpuRegisters,
    nv_rs_core::mmu::bar2::BindMode,
) -> Result<(), crate::shared_bar2::Error> = Bar2::issue_bind;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_RETIRE: unsafe fn(
    &mut Bar2,
    Option<&mut crate::gpu::LockedGpuRegisters>,
) -> Result<(), crate::shared_bar2::Error> = Bar2::retire_after_gpu_quiescence;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_REFERENCE: fn(
    &Bar2,
) -> Result<
    Bar2Reference,
    crate::shared_bar2::Error,
> = Bar2::reference;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_INSERT: unsafe fn(
    &mut Bar2Reference,
    nv_rs_core::dma::DeviceMapping,
    &mut crate::gpu::LockedGpuRegisters,
) -> crate::fifo_methods::MapAttempt<
    Bar2Mapping,
> = <Bar2Reference as crate::fifo_methods::Bar2Mapper>::insert_system_coherent;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SHARED_BAR2_REMOVE: unsafe fn(
    &mut Bar2Reference,
    &mut Bar2Mapping,
    Option<&mut crate::gpu::LockedGpuRegisters>,
) -> Result<(), nv_rs_abi::NvStatus> = <Bar2Reference as crate::fifo_methods::Bar2Mapper>::remove;

#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_FIRMWARE_UNPACK: fn(
    nv_rs_core::gpu::firmware_unpack::Header,
    nv_rs_core::gpu::firmware_unpack::Role,
    &[u8],
    nv_rs_core::gpu::firmware_unpack::Limits,
    core::num::NonZeroUsize,
) -> Result<
    crate::firmware::Firmware,
    crate::firmware::CreationFailure,
> = crate::firmware::Firmware::unpack;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_FIRMWARE_CLOSE: fn(
    &mut crate::firmware::Firmware,
) -> Result<(), crate::firmware::Error> = crate::firmware::Firmware::close;

#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_NATIVE_POPULATE: fn(
    &mut SmallVm,
    u32,
    NonZeroU32,
    u8,
) -> Result<
    crate::native_program::ProgramInfo,
    crate::native_program::Error,
> = crate::native_program::populate;

#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SMALL_VM_PREPARE: for<'a> unsafe fn(
    GpuLease,
    *mut c_void,
    Layout,
    Program<'a>,
) -> Result<SmallVm, PrepareFailure> = SmallVm::prepare;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SMALL_VM_FREEZE: fn(&mut SmallVm) -> Result<(), Error> = SmallVm::freeze;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_SMALL_VM_CLOSE: fn(&mut SmallVm) -> Result<(), Error> = SmallVm::close;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_QMD: fn(&mut [u32; QMD_WORDS], Validated, NonZeroU32) = gv100::write_qmd;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_CONSTANTS: fn(&mut [u32; CONSTANT_WORDS], Validated, u32) =
    gv100::write_constants;
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_PUSHBUFFER: fn(
    &mut [u32; PUSH_WORDS],
    Validated,
    u8,
) -> Result<(), nv_rs_core::channels::EncodeError> = gv100::write_pushbuffer;

#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GA10X_KCHAN_BUILD: fn(
    &mut crate::ga10x::Ga10xGpu,
    &crate::ga10x_kchan::KchanConfig,
) -> Result<(), crate::ga10x_kchan::Fail> = crate::ga10x_kchan::build;
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GA10X_KCHAN_RELEASE: fn(
    &mut crate::ga10x::Ga10xGpu,
    &crate::ga10x_kchan::KchanConfig,
) -> bool = crate::ga10x_kchan::release;
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GA10X_KCHAN_RELEASE_IDLE: fn(
    &mut crate::ga10x::Ga10xGpu,
    &crate::ga10x_kchan::KchanConfig,
    fn(),
) -> bool = crate::ga10x_kchan::release_idle;
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub static NV_RS_AUDIT_GA10X_KCHAN_PICK_CE: fn(
    &mut crate::ga10x::Ga10xGpu,
) -> Result<u32, crate::ga10x_kchan::Fail> = crate::ga10x_kchan::pick_first_async_ce;
