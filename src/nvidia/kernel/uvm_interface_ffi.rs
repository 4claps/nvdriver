//! Kernel C-ABI FFI bridge for RM-side `nvUvmInterface*` entry points (580.178.04).
//!
//! Backs the `nv_rs_uvm_iface_*` symbols with the no-std
//! `nv_rs_core::uvm::interface_dispatch::UvmInterfaceRegistry` (76/76 handlers,
//! 18/18 C-ABI structs verified against `/usr/src/nvidia-srv-580.178.04/common/inc/nv_uvm_types.h`).
//!
//! Symbol names are prefixed `nv_rs_uvm_iface_*` so `nvidia_rs.ko` can load
//! side-by-side with stock `nvidia.ko` during Dual-GPU Parity runs without
//! colliding on Linux's global `EXPORT_SYMBOL(nvUvmInterface*)` namespace.
//! A standalone build without stock `nvidia.ko` can alias `nvUvmInterface*`
//! directly to these entry points.

use crate::kernel_vec::AutoKernelVec;
#[cfg(not(nv_rs_edu_guest))]
use crate::kernel_vec::KernelVec;
#[cfg(not(nv_rs_edu_guest))]
use core::ffi::c_void;
use core::{mem::MaybeUninit, ptr, slice};
#[cfg(not(nv_rs_edu_guest))]
use core::sync::atomic::{AtomicBool, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::multi_gpu::{PeerLink, INVALID_PEER_ID};
#[cfg(not(nv_rs_edu_guest))]
use nv_rs_core::rmapi::channel::PageDir;
use nv_rs_core::rmapi::status;
use nv_rs_core::uvm::interface_abi::{
    UvmGpuAccessCntrConfig, UvmGpuAccessCntrInfo, UvmGpuAddressSpaceInfo, UvmGpuAllocInfo,
    UvmGpuCaps, UvmGpuChannelAllocParams, UvmGpuClientInfo, UvmGpuCopyEnginesCaps, UvmGpuEccInfo,
    UvmGpuFbInfo, UvmGpuInfo, UvmGpuNvlinkInfo, UvmGpuP2PCapsParams,
    UvmGpuPagingChannelAllocParams, UvmGpuTsgAllocParams, UvmLinkType, UvmPlatformInfo,
};
#[cfg(not(nv_rs_edu_guest))]
use nv_rs_core::uvm::interface_dispatch::UvmSysmemReclaim;
use nv_rs_core::uvm::interface_dispatch::{
    run_teardown, BridgeOwner, FaultDeviceHandles, PmaRange, PmaStorage, TeardownLocks,
    UvmChannelScope, UvmDestroyParent, UvmGpuDescriptor, UvmGpuPlatformInfo,
    UvmPageDirectoryRoot, UvmSysmemBacking, MAX_UVM_ACCESS_BITS_BUFS,
    NV_ERR_INSUFFICIENT_RESOURCES, NV_ERR_INVALID_OBJECT_HANDLE, NV_ERR_NOT_SUPPORTED,
};
#[cfg(not(nv_rs_edu_guest))]
use nv_rs_core::uvm::interface_dispatch::{
    defer_or_release, PendingUnpins, MAX_UVM_RETAINED_CHANNELS,
};

unsafe extern "C" {
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_lock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_trylock() -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_unlock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_os_sleep_us(us: u32);
    fn nv_rs_uvm_fault_poll_stop();
    fn nv_rs_rmapi_gpu_dma_bits(gpu_id: u32) -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
}

pub(crate) const UVM_INST_SCRATCH_LEN: usize =
    nv_rs_core::uvm::interface_dispatch::MAX_UVM_CHANNELS;
pub(crate) type UvmInterfaceRegistry =
    nv_rs_core::uvm::interface_dispatch::UvmInterfaceRegistry<KernelPmaStorage>;
static mut UVM_IFACE: UvmInterfaceRegistry = new_iface_registry();
static FAULT_DEVICE_HANDLES: FaultDeviceHandles = FaultDeviceHandles::new();

pub(crate) struct KernelPmaStorage {
    entries: AutoKernelVec<PmaRange>,
    free_batch: AutoKernelVec<u64>,
}

pub(crate) const fn new_iface_registry() -> UvmInterfaceRegistry {
    UvmInterfaceRegistry::with_storage(
        false,
        false,
        KernelPmaStorage {
            entries: AutoKernelVec::new(),
            free_batch: AutoKernelVec::new(),
        },
    )
}

impl PmaStorage for KernelPmaStorage {
    fn entries(&self) -> &[PmaRange] {
        self.entries.0.as_slice()
    }

    fn entries_mut(&mut self) -> &mut [PmaRange] {
        self.entries.0.as_mut_slice()
    }

    fn free_batch(&self) -> &[u64] {
        self.free_batch.0.as_slice()
    }

    fn free_batch_mut(&mut self) -> &mut [u64] {
        self.free_batch.0.as_mut_slice()
    }

    fn grow_to(&mut self, len: usize) -> bool {
        if !self.entries.0.reserve_total(len) || !self.free_batch.0.reserve_total(len) {
            return false;
        }
        for _ in self.entries.0.len()..len {
            self.entries.0.push(PmaRange::default()).unwrap();
            self.free_batch.0.push(0).unwrap();
        }
        true
    }

    fn clear(&mut self) {
        self.entries.0.clear_and_free();
        self.free_batch.0.clear_and_free();
    }
}

pub(crate) unsafe fn clear_iface_storage() {
    unsafe { iface_mut().clear_storage() };
}
#[cfg(not(nv_rs_edu_guest))]
static mut RETAINED_BRIDGE_CHAN_PAGES: [Option<RetainedBridgeChanPages>; UVM_INST_SCRATCH_LEN] =
    [const { None }; UVM_INST_SCRATCH_LEN];

#[cfg(not(nv_rs_edu_guest))]
struct RetainedBridgeChanPages {
    channel: u64,
    userd_cpu: usize,
    userd_size: usize,
    gpfifo_cpu: usize,
    gpfifo_size: usize,
}

#[cfg(not(nv_rs_edu_guest))]
impl RetainedBridgeChanPages {
    fn free(self) {
        free_bridge_pages(self.userd_cpu, self.userd_size);
        free_bridge_pages(self.gpfifo_cpu, self.gpfifo_size);
    }
}

#[cfg(all(not(test), not(nv_rs_edu_guest)))]
fn free_bridge_pages(ptr: usize, size: usize) {
    unsafe extern "C" {
        fn nv_rs_uvm_free_pages_exact(ptr: usize, size: usize);
    }
    unsafe { nv_rs_uvm_free_pages_exact(ptr, size) };
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
std::thread_local! {
    pub(crate) static TEST_FREED_BRIDGE_PAGES: std::cell::RefCell<std::vec::Vec<(usize, usize)>> =
        const { std::cell::RefCell::new(std::vec::Vec::new()) };
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
fn free_bridge_pages(ptr: usize, size: usize) {
    TEST_FREED_BRIDGE_PAGES.with_borrow_mut(|pages| pages.push((ptr, size)));
}

#[cfg(not(nv_rs_edu_guest))]
static HAS_PENDING_BACKINGS: AtomicBool = AtomicBool::new(false);
#[cfg(not(nv_rs_edu_guest))]
static mut ROOT_BACKINGS: KernelVec<PageDirectoryBacking> = KernelVec::new();
#[cfg(not(nv_rs_edu_guest))]
static mut GSP_ROOT_RECOVERY_CURSOR: u64 = 0;
#[cfg(not(nv_rs_edu_guest))]
struct PageDirectoryBacking {
    va_space: u64,
    rm_space_id: u64,
    gsp_pending: bool,
    gsp_recovery: Option<GspRootRecovery>,
    gpu_id: u32,
    phys: u64,
    root: UvmPageDirectoryRoot,
    dev: *mut c_void,
}

#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy)]
enum GspRootRecovery {
    Revoke(Option<PageDir>),
    Restore(PageDir),
    Invalidate,
}

#[cfg(not(nv_rs_edu_guest))]
impl GspRootRecovery {
    fn after_set(
        update: crate::rmapi_node::PageDirectoryUpdate,
        previous: Option<PageDir>,
        invalidate: impl FnOnce() -> Result<(), NvStatus>,
    ) -> (NvStatus, Option<Self>) {
        use crate::rmapi_node::PageDirectoryUpdate;
        match update {
            PageDirectoryUpdate::Unconfirmed => (update.status(), Some(Self::Revoke(previous))),
            PageDirectoryUpdate::Confirmed(NvStatus::OK) => match invalidate() {
                Ok(()) => (NvStatus::OK, None),
                Err(status) => (status, Some(Self::Revoke(previous))),
            },
            PageDirectoryUpdate::Confirmed(status) => (status, None),
        }
    }

    fn retry(
        &mut self,
        mut update: impl FnMut(Option<PageDir>) -> Result<(), NvStatus>,
        flush: impl FnOnce() -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if let Self::Revoke(previous) = *self {
            update(None)?;
            *self = previous.map_or(Self::Invalidate, Self::Restore);
        }
        if let Self::Restore(previous) = *self {
            *self = Self::Revoke(Some(previous));
            update(Some(previous))?;
            *self = Self::Invalidate;
        }
        flush()
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn retry_backing_recovery(
    attempt: impl FnOnce() -> Result<(), NvStatus>,
    schedule_retry: impl FnOnce(),
) -> Result<(), NvStatus> {
    attempt().inspect_err(|_| schedule_retry())
}

#[cfg(not(nv_rs_edu_guest))]
impl PageDirectoryBacking {
    #[inline(never)]
    fn pin(va_space: u64, rm_space_id: u64, gpu_id: u32, requested: UvmPageDirectoryRoot) -> Result<UvmPageDirectoryRoot, NvStatus> {
        let backings = unsafe { &mut *ptr::addr_of_mut!(ROOT_BACKINGS) };
        let phys = requested.phys;
        if let Some(backing) = backings.iter().find(|b| {
            b.va_space == va_space && b.rm_space_id == rm_space_id && b.gpu_id == gpu_id
                && b.phys == phys && b.root.vidmem == requested.vidmem
        }) {
            return Ok(backing.root);
        }
        if !backings.reserve_one() {
            return Err(nv_rs_core::rmapi::status::NO_MEMORY);
        }
        let (dev, dma) = if requested.vidmem {
            (ptr::null_mut(), phys)
        } else {
            Self::pin_system(phys, gpu_id)?
        };
        let root = UvmPageDirectoryRoot { phys: dma, vidmem: requested.vidmem };
        let _ = backings.push(Self {
            va_space, rm_space_id, gsp_pending: false, gsp_recovery: None, gpu_id, phys, root, dev,
        });
        HAS_PENDING_BACKINGS.store(true, Ordering::Relaxed);
        Ok(root)
    }

    fn pin_system(phys: u64, _gpu_id: u32) -> Result<(*mut c_void, u64), NvStatus> {
        #[cfg(not(feature = "host"))]
        unsafe {
            let mut dev = ptr::null_mut();
            let mut dma = 0;
            unsafe extern "C" {
                fn nv_rs_uvm_pin_system_root(
                    gpu_id: u32, phys: u64, dev: *mut *mut c_void, dma: *mut u64,
                ) -> u32;
            }
            let status = NvStatus(nv_rs_uvm_pin_system_root(_gpu_id, phys, &mut dev, &mut dma));
            if status != NvStatus::OK {
                return Err(status);
            }
            Ok((dev, dma))
        }
        #[cfg(feature = "host")]
        Ok((ptr::without_provenance_mut(1), test_system_root_dma(phys)))
    }

    fn finish_gsp_recovery(space_id: u64) {
        let backings = unsafe { &mut *ptr::addr_of_mut!(ROOT_BACKINGS) };
        for backing in backings.iter_mut().filter(|b| b.rm_space_id == space_id) {
            backing.gsp_pending = false;
            backing.gsp_recovery = None;
        }
    }

    fn defer_gsp_recovery(space_id: u64, root: UvmPageDirectoryRoot, recovery: GspRootRecovery) {
        let backings = unsafe { &mut *ptr::addr_of_mut!(ROOT_BACKINGS) };
        for backing in backings.iter_mut().filter(|b| b.rm_space_id == space_id) {
            backing.gsp_pending = true;
        }
        if let Some(candidate) = backings.iter_mut().find(|b| b.rm_space_id == space_id && b.root == root) {
            candidate.gsp_recovery = Some(recovery);
        }
    }

    #[inline(never)]
    fn retry_gsp_recovery(space_id: u64) -> Result<(), NvStatus> {
        retry_backing_recovery(
            || Self::try_gsp_recovery(space_id),
            || {
                #[cfg(not(feature = "host"))]
                schedule_backing_reclaim(true);
            },
        )
    }

    #[inline(never)]
    fn try_gsp_recovery(space_id: u64) -> Result<(), NvStatus> {
        use crate::rmapi_node as rm;

        let backings = unsafe { &mut *ptr::addr_of_mut!(ROOT_BACKINGS) };
        let Some((gpu, root, recovery)) = backings.iter_mut().find_map(|b| {
            if b.rm_space_id == space_id {
                b.gsp_recovery.as_mut().map(|recovery| (b.gpu_id, b.root, recovery))
            } else {
                None
            }
        }) else {
            return Ok(());
        };
        if crate::ga10x::dma_quarantined(gpu) {
            return Err(status::INVALID_STATE);
        }
        let running = crate::ga10x::get(gpu).is_some();
        let handle = unsafe { rm::uvm_rm_space_handle(space_id, |client, handle| {
            !running || crate::gsp_route::ga10x_page_directory_target(client, handle)
                .is_some_and(|(target, _)| gpu == target)
        }) };
        if let Some((client, handle)) = handle {
            recovery.retry(
                |directory| update_rm_directory(client, handle, directory),
                || if running {
                    unsafe { rm::flush_gpu_tlb_checked(gpu, root.phys) }
                } else {
                    Ok(())
                },
            )?;
        } else if running {
            if unsafe { rm::uvm_rm_space_handle(space_id, |_, _| true) }.is_some() {
                return Err(status::INVALID_STATE);
            }
            unsafe { rm::flush_gpu_tlb_checked(gpu, root.phys) }?;
        }
        Self::finish_gsp_recovery(space_id);
        Ok(())
    }

    fn fb_in_use(gpu_id: u32, range: &core::ops::Range<u64>) -> bool {
        let backings = unsafe { &*ptr::addr_of!(ROOT_BACKINGS) };
        backings.iter().any(|b| b.gpu_id == gpu_id && b.root.vidmem && range.contains(&b.root.phys))
    }
}

#[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
pub(crate) fn test_system_root_dma(phys: u64) -> u64 {
    phys + 0x1_0000
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
pub(crate) fn test_system_root_backings() -> usize {
    unsafe { (&*ptr::addr_of!(ROOT_BACKINGS)).iter().filter(|b| !b.root.vidmem).count() }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for PageDirectoryBacking {
    fn drop(&mut self) {
        if self.root.vidmem {
            return;
        }
        #[cfg(not(feature = "host"))]
        unsafe {
            unsafe extern "C" {
                fn nv_rs_uvm_unpin_system_root(dev: *mut c_void, phys: u64, dma: u64);
            }
            nv_rs_uvm_unpin_system_root(self.dev, self.phys, self.root.phys);
        }
        #[cfg(feature = "host")]
        {
            assert!(!self.dev.is_null());
        }
    }
}

static mut UVM_RUNLIST_SCRATCH: [(u16, u16, u64, u64); UVM_INST_SCRATCH_LEN] =
    [(0, 0, 0, 0); UVM_INST_SCRATCH_LEN];
static mut UVM_INST_SCRATCH: [u64; UVM_INST_SCRATCH_LEN] = [0; UVM_INST_SCRATCH_LEN];

/// Collects all hardware channel instance-block physical addresses belonging to `va_space` into
/// `scratch`, returning a slice tied to the lifetime of that mutable borrow.
pub(crate) fn collect_vas_channel_insts_into_scratch<'a>(
    iface: &UvmInterfaceRegistry,
    va_space: u64,
    scratch: &'a mut [u64; UVM_INST_SCRATCH_LEN],
) -> &'a [u64] {
    let n = iface.collect_vas_channel_insts(va_space, scratch);
    &scratch[..n]
}

/// The one lock order of the UVM bridge, the RM ioctl path and the IRQ thread:
///
/// `nv_rs_rm_api_lock` (this guard) -> `nv_rs_rmapi_lock` (the node mutex) -> the C locks of
/// `rmapi_node.c` (`nv_rs_rmapi_alloc_lock`, the BAR1 locks). `mmap_lock` is never taken under
/// the node mutex: the ioctl pins user pages before it takes the node mutex and makes no user
/// copy under it. Stock UVM's own locks are taken only by stock UVM, outside both.
///
/// Under this guard the node mutex is taken in three ways. The setup entry points
/// (`dup_address_space`, `set_page_directory`, `bind_channel_resources`, `dup_memory`,
/// `retain_channel`) take it by [`NodeTryGuard`] only and answer `BUSY_RETRY` when it is held,
/// so a user with the node mutex can never park the bridge. The engine helpers of `rmapi_node`
/// (`uvm_hw_*`, `with_uvm_backing`, the P2P mailbox pair) take it blocking inside, for the
/// span of one PRAMIN or runlist update, and are never called under a [`NodeTryGuard`]
/// (`uvm_bind_channel_resources` is the one helper that expects the caller's guard). The
/// teardown entry points (`unset_page_directory`, `stop_channel`) drop this guard first and
/// take the node mutex blocking in `run_teardown`, so an RM object is checked and changed in
/// one hold without `rm_api`. The IRQ thread and the stock UVM top half never block on this
/// guard: the modeset dispatch trylocks it, and `has_pending_non_replayable_faults` reads the
/// atomic [`FaultDeviceHandles`] snapshot. The access-bits paths of `gsp_bringup` run after
/// this guard is released and take the node mutex themselves.
/// `tests/kernel-module-gate/test_uvm_node_lock_order.py` checks each of these rules.
struct LockGuard;

impl LockGuard {
    #[inline(always)]
    unsafe fn acquire() -> Self {
        unsafe {
            nv_rs_rm_api_lock();
            Self
        }
    }
}

impl Drop for LockGuard {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { nv_rs_rm_api_unlock() };
    }
}

/// We rely on stock UVM to serialize teardown and re-registration of the same handle.
/// Between the snapshot and the bridge update, the slot can only stay or disappear.
/// If it disappears, the bridge returns INVALID_OBJECT_HANDLE without a second free.
/// A failed identity check under the node mutex skips only the RM step.
struct TeardownLockSet;

impl TeardownLocks for TeardownLockSet {
    fn api_lock(&mut self) {
        unsafe { nv_rs_rm_api_lock() };
    }

    fn api_unlock(&mut self) {
        unsafe { nv_rs_rm_api_unlock() };
    }

    fn node_lock(&mut self) {
        #[cfg(not(nv_rs_edu_guest))]
        unsafe {
            nv_rs_rmapi_node_lock();
        }
    }

    fn node_unlock(&mut self) {
        #[cfg(not(nv_rs_edu_guest))]
        unsafe {
            nv_rs_rmapi_node_unlock();
        }
    }
}

// Setup retries under rm_api. The retry count has not been measured on hardware yet.
#[cfg(not(nv_rs_edu_guest))]
const NODE_TRY_COUNT: u32 = 100;
#[cfg(not(nv_rs_edu_guest))]
const NODE_TRY_SLEEP_US: u32 = 1000;

// Protected by nv_rs_rm_api_lock. Each new dup or retain first drains both tables
// under the node mutex. Until the next drain, each live slot can be released once:
// at most MAX_UVM_DUPED_HANDLES memory pins and MAX_UVM_RETAINED_CHANNELS channel pins.
#[cfg(not(nv_rs_edu_guest))]
static mut PENDING_UNPINS: PendingUnpins = PendingUnpins::new();
#[cfg(not(nv_rs_edu_guest))]
static mut PENDING_CHANNEL_UNPINS: PendingUnpins<u64, MAX_UVM_RETAINED_CHANNELS> =
    PendingUnpins::empty(0);

/// Takes the node mutex by trylock only, inside the bridge lock.
/// No callback into stock UVM and no user copy is made while the node guard is held.
#[cfg(not(nv_rs_edu_guest))]
struct NodeTryGuard;

#[cfg(not(nv_rs_edu_guest))]
impl NodeTryGuard {
    /// The caller holds the bridge lock.
    unsafe fn try_once() -> Option<Self> {
        unsafe {
            if nv_rs_rmapi_node_trylock() == 0 {
                return None;
            }
            let guard = Self;
            drain_pending_unpins();
            Some(guard)
        }
    }

    unsafe fn acquire() -> Option<Self> {
        unsafe {
            for attempt in 1..=NODE_TRY_COUNT {
                if let Some(guard) = Self::try_once() {
                    return Some(guard);
                }
                if attempt < NODE_TRY_COUNT {
                    nv_rs_os_sleep_us(NODE_TRY_SLEEP_US);
                }
            }
            None
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for NodeTryGuard {
    fn drop(&mut self) {
        unsafe { nv_rs_rmapi_node_unlock() };
    }
}

/// The caller holds the bridge lock and the node mutex.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn drain_pending_unpins() {
    unsafe {
        (&mut *ptr::addr_of_mut!(PENDING_UNPINS))
            .drain(|pin| crate::rmapi_node::uvm_unpin_memory(pin));
        (&mut *ptr::addr_of_mut!(PENDING_CHANNEL_UNPINS))
            .drain(|retained| crate::rmapi_node::uvm_unpin_channel(retained));
    }
}

/// Pins a full pending table refused and the bounded node wait could not release either.
/// The capacity invariant above makes this stay 0. Node exit reports it (`pr_err`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) static UVM_UNPIN_LEAKS: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

/// The caller holds only the bridge lock and has released the slot that owned this pin.
#[cfg(not(nv_rs_edu_guest))]
unsafe fn unpin_or_defer(pin: u32) {
    unsafe {
        if let Some(_node) = NodeTryGuard::try_once() {
            crate::rmapi_node::uvm_unpin_memory(pin);
            return;
        }
        defer_or_release(
            pin,
            |pin| {
                let queued = (&mut *ptr::addr_of_mut!(PENDING_UNPINS)).push(pin);
                debug_assert!(queued, "each duped-handle slot is released once per drain");
                if queued {
                    schedule_retirement_retry(true);
                }
                queued
            },
            |pin| {
                NodeTryGuard::acquire()
                    .map(|_node| crate::rmapi_node::uvm_unpin_memory(pin))
                    .is_some()
            },
            |_| {
                UVM_UNPIN_LEAKS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            },
        );
    }
}

/// The caller holds only the bridge lock and has released the retained channel slot.
#[cfg(not(nv_rs_edu_guest))]
unsafe fn unpin_channel_or_defer(retained: u64) {
    unsafe {
        if let Some(_node) = NodeTryGuard::try_once() {
            crate::rmapi_node::uvm_unpin_channel(retained);
            return;
        }
        defer_or_release(
            retained,
            |retained| {
                let queued = (&mut *ptr::addr_of_mut!(PENDING_CHANNEL_UNPINS)).push(retained);
                debug_assert!(queued, "each retained-channel slot is released once per drain");
                if queued {
                    schedule_retirement_retry(true);
                }
                queued
            },
            |retained| {
                NodeTryGuard::acquire()
                    .map(|_node| crate::rmapi_node::uvm_unpin_channel(retained))
                    .is_some()
            },
            |_| {
                UVM_UNPIN_LEAKS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            },
        );
    }
}

#[inline(always)]
unsafe fn iface_mut() -> &'static mut UvmInterfaceRegistry {
    unsafe { &mut *ptr::addr_of_mut!(UVM_IFACE) }
}

#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_retain_channel_pages(
    channel: u64,
    userd_cpu: usize,
    userd_size: usize,
    gpfifo_cpu: usize,
    gpfifo_size: usize,
) -> u32 {
    let _guard = unsafe { LockGuard::acquire() };
    let pages = RetainedBridgeChanPages { channel, userd_cpu, userd_size, gpfifo_cpu, gpfifo_size };
    unsafe {
        let iface = iface_mut();
        if let Some(index) = iface.channel_slot_index(channel) {
            let retained = &mut (*ptr::addr_of_mut!(RETAINED_BRIDGE_CHAN_PAGES))[index];
            if retained.is_none() {
                *retained = Some(pages);
                iface.mark_channel_retiring(channel);
                queue_backing_reclaim();
            }
        } else {
            pages.free();
        }
    }
    NvStatus::OK.0
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn reclaim_retained_bridge_chan_pages(iface: &UvmInterfaceRegistry) {
    let retained = unsafe { &mut *ptr::addr_of_mut!(RETAINED_BRIDGE_CHAN_PAGES) };
    for slot in retained {
        if slot.as_ref().is_some_and(|pages| !iface.has_channel(pages.channel))
            && let Some(pages) = slot.take()
        {
            pages.free();
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn reclaim_engine_backings(iface: &mut UvmInterfaceRegistry, retry_unmap: bool) {
    let retry = crate::rmapi_node::with_uvm_backing(|engines, _| {
        iface.retire_engine_channels(|lifetime| engines.uvm_lifetime_retired(lifetime));
        iface.reclaim_sysmem(|backing, va, bytes, active_pde3, can_retry| {
            let outcome = if engines.uvm_lifetime_retired(backing.lifetime) {
                UvmSysmemReclaim::Released
            } else if retry_unmap
                && let Some(engine) = engines.uvm_engine_with_lifetime(backing.gpu_id, backing.lifetime)
            {
                if can_retry {
                    UvmSysmemReclaim::Retried(engine.uvm_unmap_sysmem(backing, va, bytes, active_pde3))
                } else {
                    UvmSysmemReclaim::Deferred
                }
            } else {
                UvmSysmemReclaim::Retained
            };
            if outcome.released() {
                free_owned_sysmem(backing.cpu_ptr);
            }
            outcome
        })
    });
    schedule_retirement_retry(retry);
    reclaim_retained_bridge_chan_pages(iface);
}

const CHANNEL_RETIRE_ATTEMPTS_PER_PASS: usize = 2;

#[inline(never)]
fn retire_channel_batch(iface: &mut UvmInterfaceRegistry, scope: Option<UvmChannelScope>) -> NvStatus {
    let mut cursor = iface.retiring_channel_pass(scope);
    let mut attempts = 0;
    let mut first_error = NvStatus::OK;
    while let Some((index, channel, hardware)) = iface.next_retiring_channel_from(&mut cursor, scope) {
        if hardware.is_some() {
            #[cfg(not(nv_rs_edu_guest))]
            if scope.is_none() && hardware.is_some_and(|(gpu, lifetime)| {
                !crate::rmapi_node::with_uvm_backing(|engines, _| {
                    engines.uvm_engine_with_lifetime(gpu, lifetime).is_some()
                })
            }) {
                continue;
            }
            if attempts == CHANNEL_RETIRE_ATTEMPTS_PER_PASS {
                if scope.is_none() {
                    iface.resume_retiring_channels_at(index);
                }
                schedule_retirement_retry(true);
                return first_error;
            }
            attempts += 1;
        }
        let st = NvStatus(unsafe { retire_channel_hw(iface, channel) });
        if first_error == NvStatus::OK {
            first_error = st;
        }
    }
    schedule_retirement_retry(first_error != NvStatus::OK);
    first_error
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn reclaim_retired_engine_backings() {
    let iface = unsafe { iface_mut() };
    reclaim_engine_backings(iface, false);
    reclaim_finished_address_spaces(iface);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn reclaim_backings(iface: &mut UvmInterfaceRegistry, worker: bool) {
    reclaim_engine_backings(iface, true);
    if worker {
        retire_channel_batch(iface, None);
    }
    finish_retiring_tsgs_and_address_spaces(iface);
    reclaim_page_directory_backings(iface, worker);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn retry_gsp_root_recovery_batch() {
    const ATTEMPTS_PER_PASS: usize = 2;

    let mut retry_needed = false;
    {
        let _node_guard = unsafe { crate::rmapi_node::RmapiNodeLockGuard::acquire() };
        let cursor = unsafe { &mut *ptr::addr_of_mut!(GSP_ROOT_RECOVERY_CURSOR) };
        let start = *cursor;
        let order = |space_id| (space_id <= start, space_id);
        let mut last = None;
        for _ in 0..ATTEMPTS_PER_PASS {
            let backings = unsafe { &*ptr::addr_of!(ROOT_BACKINGS) };
            let next = backings.iter()
                .filter(|backing| backing.gsp_recovery.is_some())
                .map(|backing| backing.rm_space_id)
                .filter(|&id| last.is_none_or(|previous| order(id) > order(previous)))
                .min_by_key(|&id| order(id));
            let Some(space_id) = next else { break };
            *cursor = space_id;
            last = Some(space_id);
            retry_needed |= PageDirectoryBacking::try_gsp_recovery(space_id).is_err();
        }
        let backings = unsafe { &*ptr::addr_of!(ROOT_BACKINGS) };
        retry_needed |= backings.iter().any(|backing| backing.gsp_recovery.is_some());
    }
    schedule_retirement_retry(retry_needed);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn reclaim_page_directory_backings(iface: &mut UvmInterfaceRegistry, worker: bool) {
    if worker {
        let needs_retry = crate::rmapi_node::with_uvm_backing(|engines, _| {
            engines.retry_abandoned_uvm_page_directories()
        });
        schedule_retirement_retry(needs_retry);
    }
    if HAS_PENDING_BACKINGS.load(Ordering::Relaxed) {
        if worker {
            retry_gsp_root_recovery_batch();
        }
        crate::rmapi_node::with_uvm_backing(|engines, node| {
            let backings = unsafe { &mut *ptr::addr_of_mut!(ROOT_BACKINGS) };
            backings.retain_unordered(|b| {
                let registered = iface.vas_hw_roots(b.va_space)
                    .is_some_and(|(gpu, _, root)| gpu == b.gpu_id && root == b.root);
                let rm_in_use = b.rm_space_id != 0
                    && (engines.pt_quiescence_unconfirmed(b.gpu_id)
                        || crate::ga10x::dma_quarantined(b.gpu_id)
                        || b.gsp_recovery.is_some()
                        || (b.gsp_pending && crate::ga10x::get(b.gpu_id).is_some())
                        || node.is_some_and(|node| {
                            node.classes.root_in_use(b.rm_space_id, b.gpu_id, b.root.phys, !b.root.vidmem)
                        }));
                registered || rm_in_use || engines.uvm_system_root_in_use(b.gpu_id, b.root)
            });
            let roots_pending = !backings.is_empty();
            if !roots_pending {
                backings.clear_and_free();
            }
            let pending = iface.reclaim_pending_fb_frees(|gpu, range| {
                PageDirectoryBacking::fb_in_use(gpu, &range) || engines.uvm_fb_backing_in_use(gpu, range)
            });
            HAS_PENDING_BACKINGS.store(pending || roots_pending, Ordering::Relaxed);
        });
    }
}

#[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
pub(crate) fn notify_backing_retirement() {
    if HAS_PENDING_BACKINGS.load(Ordering::Relaxed) {
        queue_backing_reclaim();
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn queue_backing_reclaim() {
    #[cfg(not(feature = "host"))]
    schedule_backing_reclaim(false);
    #[cfg(test)]
    TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|count| count.set(count.get() + 1));
}

#[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
fn schedule_backing_reclaim(retry: bool) {
    unsafe extern "C" {
        fn nv_rs_uvm_queue_backing_reclaim(retry: bool);
    }
    unsafe { nv_rs_uvm_queue_backing_reclaim(retry) };
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
std::thread_local! {
    pub(crate) static TEST_BACKING_RECLAIM_QUEUE_COUNT: core::cell::Cell<usize> =
        const { core::cell::Cell::new(0) };
    pub(crate) static TEST_RETIREMENT_RETRY_COUNT: core::cell::Cell<usize> =
        const { core::cell::Cell::new(0) };
}

fn schedule_retirement_retry(pending: bool) {
    #[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
    if pending {
        schedule_backing_reclaim(true);
    }
    #[cfg(all(test, not(nv_rs_edu_guest)))]
    if pending {
        TEST_RETIREMENT_RETRY_COUNT.with(|count| count.set(count.get() + 1));
    }
    #[cfg(all(any(nv_rs_edu_guest, feature = "host"), not(all(test, not(nv_rs_edu_guest)))))]
    let _ = pending;
}

#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_reclaim_backings() {
    let mut retry_unpins = false;
    unsafe {
        let _guard = LockGuard::acquire();
        let has_pending_unpins = !(&*ptr::addr_of!(PENDING_UNPINS)).is_empty()
            || !(&*ptr::addr_of!(PENDING_CHANNEL_UNPINS)).is_empty();
        if has_pending_unpins && NodeTryGuard::try_once().is_none() {
            retry_unpins = true;
        }
        reclaim_backings(iface_mut(), true);
    }
    schedule_retirement_retry(retry_unpins || crate::gsp_bringup::retry_access_bits_buf_frees());
    finish_retiring_parents();
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) unsafe fn test_iface_registry() -> &'static mut UvmInterfaceRegistry {
    unsafe { iface_mut() }
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
mod test_locks {
    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rm_api_lock() {}

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rm_api_unlock() {}
}

/// Registers a live GPU in the RM↔UVM interface table with its live PCI/BAR0/DMA/PMA metadata.
/// When `legacy_arch` is `Some((family, gpu_arch, gpu_implementation, ecc_enabled))`, overrides
/// the descriptor's Volta defaults so Maxwell/Pascal GPUs use legacy BAR0 timer offsets
/// (`0x9400`/`0x9410`), `max_subctx_count = 1`, and per-chip UVM classes.
///
/// # Safety
/// Must be called while `nv_rs_rm_api_lock` is already held.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn register_live_gpu_inner(
    gpu_id: u32,
    uuid: [u8; 16],
    pci_device_id: u32,
    fb_size_bytes: u64,
    legacy_arch: Option<(nv_rs_core::gpu::chip_arch::ArchFamily, u32, u32, bool)>,
    pci_dev_cookie: usize,
    bar0_vaddr: usize,
    fault_ring_cpu: usize,
    fault_ring_size: u32,
    pma_window: (u64, u64),
) {
    unsafe {
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, pci_device_id, fb_size_bytes);
        if let Some((family, gpu_arch, gpu_implementation, ecc_enabled)) = legacy_arch {
            desc.family = family;
            desc.gpu_arch = gpu_arch;
            desc.gpu_implementation = gpu_implementation;
            desc.ecc_enabled = ecc_enabled;
        }
        desc.gpu_id = gpu_id;
        desc.pci_dev_cookie = pci_dev_cookie;
        desc.bar0_vaddr = bar0_vaddr;
        desc.fault_ring_cpu = fault_ring_cpu;
        desc.fault_ring_size = fault_ring_size;
        if let Some(limit) = dma_addressable_limit_for_bits(nv_rs_rmapi_gpu_dma_bits(gpu_id)) {
            desc.dma_addressable_limit = limit;
        }
        let iface = iface_mut();
        let _ = iface.add_probed_gpu(desc);
        // `pma_window` comes from `mmu::vram::uvm_pma_split`: disjoint from the RM user heap
        // and below the internal VRAM pool.
        iface.set_gpu_pma_window(&uuid, pma_window.0, pma_window.1);
    }
}

/// Registers a live GV100 Tesla V100 GPU UUID (16 GiB or 32 GiB) in the RM↔UVM interface table.
///
/// The platform info's `dma_addressable_limit` follows the GPU's recorded DMA width
/// (`nv_rs_rmapi_gpu_dma_bits`), not a fixed 47 bits.
///
/// # Safety
/// Must be called while `nv_rs_rm_api_lock` is already held (e.g., from `activate_runtime`
/// on `nvidia_rs_rt` while the opener thread holds `nv_rs_rm_api_lock`). Re-acquiring the
/// lock here would self-deadlock.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn register_live_gv100(
    gpu_id: u32,
    uuid: [u8; 16],
    pci_device_id: u32,
    fb_size_bytes: u64,
    pci_dev_cookie: usize,
    bar0_vaddr: usize,
    fault_ring_cpu: usize,
    fault_ring_size: u32,
    pma_window: (u64, u64),
) {
    unsafe {
        register_live_gpu_inner(
            gpu_id,
            uuid,
            pci_device_id,
            fb_size_bytes,
            None,
            pci_dev_cookie,
            bar0_vaddr,
            fault_ring_cpu,
            fault_ring_size,
            pma_window,
        );
    }
}

/// Registers a live legacy pre-Volta GPU (Maxwell or Pascal) in the RM↔UVM interface table
/// with its actual [`nv_rs_core::gpu::chip_arch::ArchFamily`], architecture, implementation,
/// and ECC state so UVM selects legacy BAR0 timer offsets (`0x9400`/`0x9410`),
/// `max_subctx_count = 1`, and per-chip UVM classes rather than Volta defaults.
///
/// # Safety
/// Must be called while `nv_rs_rm_api_lock` is already held.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn register_live_legacy_gpu(
    gpu_id: u32,
    uuid: [u8; 16],
    pci_device_id: u32,
    fb_size_bytes: u64,
    family: nv_rs_core::gpu::chip_arch::ArchFamily,
    gpu_arch: u32,
    gpu_implementation: u32,
    ecc_enabled: bool,
    pci_dev_cookie: usize,
    bar0_vaddr: usize,
    pma_window: (u64, u64),
) {
    unsafe {
        register_live_gpu_inner(
            gpu_id,
            uuid,
            pci_device_id,
            fb_size_bytes,
            Some((family, gpu_arch, gpu_implementation, ecc_enabled)),
            pci_dev_cookie,
            bar0_vaddr,
            0,
            0,
            pma_window,
        );
    }
}

/// Highest bus address a GPU with a `bits`-wide DMA mask reaches, or `None` for a
/// width outside the DMA API's 32..=64 range (the descriptor keeps its default).
///
/// `bits` is the width `rmapi_node.c` recorded for the GPU: the probe's own value, or
/// `nv_rs_uvm_dma_bits_for_boot0` (47 on GV100, 40 on the GV11B platform GPU).
fn dma_addressable_limit_for_bits(bits: u32) -> Option<u64> {
    if !(32..=64).contains(&bits) {
        return None;
    }
    Some(u64::MAX >> (64 - bits))
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_register_uvm_callbacks(ops_cookie: usize) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().register_uvm_callbacks(ops_cookie).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_deregister_uvm_ops() {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().deregister_uvm_ops();
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_register_gpu(
    uuid: *const [u8; 16],
    out_info: *mut UvmGpuPlatformInfo,
) -> u32 {
    unsafe {
        if uuid.is_null() || out_info.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().register_gpu(&*uuid) {
            Ok(info) => {
                *out_info = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_unregister_gpu(uuid: *const [u8; 16]) {
    unsafe {
        if uuid.is_null() {
            return;
        }
        let _guard = LockGuard::acquire();
        iface_mut().unregister_gpu(&*uuid);
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_session_create(
    session_out: *mut u64,
    platform_out: *mut UvmPlatformInfo,
) -> u32 {
    unsafe {
        if session_out.is_null() || platform_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().session_create() {
            Ok((handle, plat)) => {
                *session_out = handle;
                *platform_out = plat;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

// The caller holds the bridge lock and the RM node mutex.
#[inline(never)]
unsafe fn teardown_p2p_devices(iface: &UvmInterfaceRegistry, dev1: u64, dev2: u64) {
    if let (Some((g1, _)), Some((g2, _))) = (iface.device_hw_ids(dev1), iface.device_hw_ids(dev2)) {
        if g1 != 0 && g2 != 0 && g1 != g2 {
            unsafe {
                crate::rmapi_node::teardown_p2p_mailbox_pair(g1, g2);
            }
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_session_destroy(session: u64) -> u32 {
    let parent = UvmDestroyParent::Session(session);
    let scope = UvmChannelScope::Parent(parent);
    let mut ab_bufs = [MaybeUninit::uninit(); MAX_UVM_ACCESS_BITS_BUFS];
    let (st, count) = {
        let _guard = unsafe { LockGuard::acquire() };
        let iface = unsafe { iface_mut() };
        if iface.take_completed_retiring_session(session) {
            return NvStatus::OK.0;
        }
        let was_retiring = iface.session_is_retiring(session);
        if let Err(st) = iface.begin_channel_scope_destroy(scope) {
            return st.0;
        }
        let st = retire_channel_scope(iface, scope);
        if iface.parent_ready_to_destroy(parent) {
            let (finish_st, count) =
                finish_retiring_parent(iface, parent, &mut ab_bufs, st != NvStatus::OK);
            if st == NvStatus::OK && finish_st == NvStatus::OK && was_retiring {
                iface.take_completed_retiring_session(session);
            }
            (if st == NvStatus::OK { finish_st } else { st }, count)
        } else {
            (if st == NvStatus::OK { status::BUSY_RETRY } else { st }, 0)
        }
    };
    free_retired_access_bits_bufs(&ab_bufs[..count]);
    finish_retiring_parents();
    {
        // Stock UVM's top half reads this snapshot without the bridge lock.
        let _guard = unsafe { LockGuard::acquire() };
        FAULT_DEVICE_HANDLES.refresh(unsafe { iface_mut() });
    }
    st.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_iface_release_session_completions() {
    let _guard = unsafe { LockGuard::acquire() };
    unsafe { iface_mut() }.release_session_completions();
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_device_create(
    session: u64,
    uuid: *const [u8; 16],
    device_out: *mut u64,
) -> u32 {
    unsafe {
        if uuid.is_null() || device_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        match iface.device_create(session, &*uuid) {
            Ok(handle) => {
                FAULT_DEVICE_HANDLES.refresh(iface);
                *device_out = handle;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_device_destroy(device: u64) {
    unsafe { destroy_channel_scope(UvmChannelScope::Parent(UvmDestroyParent::Device(device))) };
    // Stock UVM's top half reads this snapshot without the bridge lock.
    let _guard = unsafe { LockGuard::acquire() };
    FAULT_DEVICE_HANDLES.refresh(unsafe { iface_mut() });
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_gpu_info(
    uuid: *const [u8; 16],
    client_info: *const UvmGpuClientInfo,
    out_info: *mut UvmGpuInfo,
) -> u32 {
    unsafe {
        if uuid.is_null() || client_info.is_null() || out_info.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().get_gpu_info(&*uuid, *client_info) {
            Ok(info) => {
                *out_info = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_fb_info(
    device: u64,
    out_info: *mut UvmGpuFbInfo,
) -> u32 {
    unsafe {
        if out_info.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().get_fb_info(device) {
            Ok(info) => {
                *out_info = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_ecc_info(
    device: u64,
    out_info: *mut UvmGpuEccInfo,
) -> u32 {
    unsafe {
        if out_info.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().get_ecc_info(device) {
            Ok(info) => {
                #[cfg(not(test))]
                let info = {
                    let mut info = info;
                    unsafe extern "C" {
                        fn nv_rs_disable_ecc() -> bool;
                    }
                    if nv_rs_disable_ecc() {
                        info.b_ecc_enabled = 0;
                    }
                    info
                };
                *out_info = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_nvlink_info(
    device: u64,
    out_info: *mut UvmGpuNvlinkInfo,
) -> u32 {
    unsafe {
        if out_info.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().get_nvlink_info(device) {
            Ok(info) => {
                *out_info = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_query_caps(device: u64, out_caps: *mut UvmGpuCaps) -> u32 {
    unsafe {
        if out_caps.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().query_caps(device) {
            Ok(caps) => {
                *out_caps = caps;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_query_copy_engines_caps(
    device: u64,
    out_caps: *mut UvmGpuCopyEnginesCaps,
) -> u32 {
    unsafe {
        if out_caps.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        // Stock builds this reply from the RM's CE controls; a GV100 answers from the CE map
        // the RM read, so UVM is offered only the engines that map backs (#500).
        let iface = iface_mut();
        let gpu_id = iface.device_hw_ids(device).map(|(gpu_id, _)| gpu_id);
        crate::rmapi_node::with_gpu_facts(gpu_id, |facts| {
            iface.query_copy_engines_caps_with_rm_into(device, facts, &mut *out_caps)
        })
        .0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_memory_alloc_fb(
    va_space: u64,
    length: u64,
    gpu_va_out: *mut u64,
    alloc_info: *mut UvmGpuAllocInfo,
) -> u32 {
    unsafe {
        if gpu_va_out.is_null() || alloc_info.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        #[cfg(not(nv_rs_edu_guest))]
        reclaim_backings(iface, false);
        match iface.memory_alloc_fb(va_space, length, &mut *alloc_info) {
            Ok(va) => {
                *gpu_va_out = va;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

fn vas_has_live_system_root(iface: &UvmInterfaceRegistry, va_space: u64) -> bool {
    iface.vas_hw_roots(va_space).is_some_and(|(gpu_id, _, root)| gpu_id != 0 && !root.vidmem)
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
std::thread_local! {
    pub(crate) static TEST_FREED_OWNED_SYSMEM: std::cell::RefCell<std::vec::Vec<usize>> =
        const { std::cell::RefCell::new(std::vec::Vec::new()) };
}

fn free_owned_sysmem(cpu_ptr: usize) {
    if cpu_ptr != 0 {
        #[cfg(all(test, not(nv_rs_edu_guest)))]
        TEST_FREED_OWNED_SYSMEM.with_borrow_mut(|freed| freed.push(cpu_ptr));
        unsafe extern "C" {
            fn nv_rs_uvm_kvfree(ptr: *mut core::ffi::c_void);
        }
        unsafe { nv_rs_uvm_kvfree(cpu_ptr as *mut core::ffi::c_void) };
    }
}

#[inline(never)]
fn retire_owned_sysmem(iface: &mut UvmInterfaceRegistry, va_space: u64, va: u64, mapped: bool) -> bool {
    iface.retire_owned_sysmem(va_space, va, |backing, bytes, active_pde3| {
        if mapped && backing.lifetime != 0 && !crate::rmapi_node::uvm_retire_sysmem(backing, va, bytes, active_pde3) {
            #[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
            queue_backing_reclaim();
            return false;
        }
        free_owned_sysmem(backing.cpu_ptr);
        true
    })
}

#[inline(never)]
fn allocate_sysmem(
    iface: &mut UvmInterfaceRegistry,
    va_space: u64,
    length: u64,
    pages: &[u64],
    alloc_info: &mut UvmGpuAllocInfo,
    cpu_ptr: &mut usize,
) -> Result<u64, NvStatus> {
    if !pages.is_empty() && vas_has_live_system_root(iface, va_space) {
        return Err(NV_ERR_NOT_SUPPORTED);
    }
    let mut backing = UvmSysmemBacking { cpu_ptr: *cpu_ptr, gpu_id: 0, pde3: 0, pde0: 0, lifetime: 0 };
    if let Some((gpu_id, _, pde3, pde0)) = iface.vas_hw_info(va_space).filter(|&(gpu, _, root, pd)| {
        !pages.is_empty() && gpu != 0 && root != 0 && pd != 0
    }) {
        let lifetime = iface.vas_hw_lifetime(va_space);
        backing = UvmSysmemBacking { cpu_ptr: *cpu_ptr, gpu_id, pde3, pde0, lifetime };
    }
    let va = iface.allocate_owned_sysmem(va_space, length, backing, alloc_info)?;
    *cpu_ptr = 0;
    if backing.lifetime == 0 {
        return Ok(va);
    }
    let mapping = crate::rmapi_node::uvm_hw_map_pages(backing, va, pages);
    match mapping {
        Some(Ok(())) => Ok(va),
        Some(Err(st)) => {
            retire_owned_sysmem(iface, va_space, va, true);
            Err(st)
        }
        None => {
            retire_owned_sysmem(iface, va_space, va, false);
            Err(status::INVALID_STATE)
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_memory_alloc_sys(
    va_space: u64,
    length: u64,
    page_phys_list: *const u64,
    page_count: u64,
    gpu_va_out: *mut u64,
    alloc_info: *mut UvmGpuAllocInfo,
    mut cpu_ptr: usize,
) -> u32 {
    unsafe {
        let result = (|| {
            if gpu_va_out.is_null() || alloc_info.is_null() || length == 0 {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            *gpu_va_out = 0;
            let page_count = usize::try_from(page_count).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
            let pages = if page_count == 0 {
                &[]
            } else {
                if page_phys_list.is_null() || page_count > (isize::MAX as usize) / size_of::<u64>()
                    || page_count as u64 != length.div_ceil(0x1000)
                {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                slice::from_raw_parts(page_phys_list, page_count)
            };
            let _guard = LockGuard::acquire();
            let mut info = *alloc_info;
            let va = allocate_sysmem(iface_mut(), va_space, length, pages, &mut info, &mut cpu_ptr)?;
            *alloc_info = info;
            *gpu_va_out = va;
            Ok(())
        })();
        free_owned_sysmem(cpu_ptr);
        result.map_or_else(|st| st.0, |()| NvStatus::OK.0)
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_memory_free(va_space: u64, gpu_va: u64) {
    unsafe {
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        if retire_owned_sysmem(iface, va_space, gpu_va, true) {
            return;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            reclaim_backings(iface, false);
            iface.memory_free_with(va_space, gpu_va, |gpu, range| {
                if gpu == 0 {
                    return false;
                }
                crate::rmapi_node::with_uvm_backing(|engines, _| {
                    let pinned = PageDirectoryBacking::fb_in_use(gpu, &range) || engines.uvm_fb_backing_in_use(gpu, range);
                    if pinned {
                        HAS_PENDING_BACKINGS.store(true, Ordering::Relaxed);
                    }
                    pinned
                })
            });
        }
        #[cfg(nv_rs_edu_guest)]
        iface.memory_free(va_space, gpu_va);
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_service_device_interrupts_rm(device: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().service_device_interrupts_rm(device).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_own_page_fault_intr(device: u64, own: bool) -> u32 {
    unsafe {
        if own {
            // Yield hardware replayable fault buffer polling to stock nvidia-uvm.ko.
            nv_rs_uvm_fault_poll_stop();
        }
        let _guard = LockGuard::acquire();
        iface_mut().own_page_fault_intr(device, own).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_address_space_create(
    device: u64,
    va_base: u64,
    va_size: u64,
    enable_ats: bool,
    va_space_out: *mut u64,
    info_out: *mut UvmGpuAddressSpaceInfo,
) -> u32 {
    unsafe {
        if va_space_out.is_null() || info_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        match iface.address_space_create(device, va_base, va_size, enable_ats) {
            Ok((handle, info)) => {
                if let Some((gpu_id, _bar0)) = iface.device_hw_ids(device) {
                    if gpu_id != 0 {
                        if let Some((pde3, pde0, lifetime)) = crate::rmapi_node::uvm_hw_create_vas(gpu_id) {
                            iface.set_vas_hw_pdb(handle, pde3, pde0, lifetime);
                        }
                    }
                }
                *va_space_out = handle;
                *info_out = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[inline(never)]
unsafe fn destroy_channel_scope(scope: UvmChannelScope) -> NvStatus {
    let result = unsafe {
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        if let Err(st) = iface.begin_channel_scope_destroy(scope) {
            return st;
        }
        retire_channel_scope(iface, scope)
    };
    finish_retiring_parents();
    result
}

#[inline(never)]
fn retire_channel_scope(iface: &mut UvmInterfaceRegistry, scope: UvmChannelScope) -> NvStatus {
    let mut first_error = retire_channel_batch(iface, Some(scope));
    if let UvmChannelScope::AddressSpace(va_space) = scope
        && iface.next_channel_in_va_space(va_space).is_none()
    {
        first_error = finish_address_space_destroy(iface, va_space);
        finish_retiring_tsgs_and_address_spaces(iface);
        #[cfg(not(nv_rs_edu_guest))]
        reclaim_page_directory_backings(iface, false);
    } else {
        reclaim_finished_address_spaces(iface);
    }
    first_error
}

#[inline(never)]
fn finish_retiring_parents() {
    loop {
        let mut ab_bufs = [MaybeUninit::uninit(); MAX_UVM_ACCESS_BITS_BUFS];
        let count = unsafe {
            let _guard = LockGuard::acquire();
            let iface = iface_mut();
            let Some(parent) = iface.next_parent_ready_to_destroy() else {
                return;
            };
            let (_, count) = finish_retiring_parent(iface, parent, &mut ab_bufs, true);
            count
        };
        free_retired_access_bits_bufs(&ab_bufs[..count]);
    }
}

#[inline(never)]
fn finish_retiring_parent(
    iface: &mut UvmInterfaceRegistry,
    parent: UvmDestroyParent,
    ab_bufs: &mut [MaybeUninit<(u32, u64, u32)>; MAX_UVM_ACCESS_BITS_BUFS],
    acknowledge_session: bool,
) -> (NvStatus, usize) {
    match parent {
        UvmDestroyParent::Device(device) => {
            while let Some((dev1, dev2)) = iface.take_p2p_object_for_device(device) {
                unsafe { teardown_p2p_devices(iface, dev1, dev2) };
            }
            let count = iface.collect_access_bits_bufs_for_device(device, ab_bufs);
            iface.device_destroy(device, |_pin| {
                #[cfg(not(nv_rs_edu_guest))]
                unsafe { unpin_or_defer(_pin) };
            });
            FAULT_DEVICE_HANDLES.refresh(iface);
            (NvStatus::OK, count)
        }
        UvmDestroyParent::Session(session) => {
            while let Some((dev1, dev2)) = iface.take_p2p_object_for_session(session) {
                unsafe { teardown_p2p_devices(iface, dev1, dev2) };
            }
            let count = iface.collect_access_bits_bufs_for_session(session, ab_bufs);
            let unpin = |_pin: u32| {
                #[cfg(not(nv_rs_edu_guest))]
                unsafe { unpin_or_defer(_pin) };
            };
            let st = if acknowledge_session {
                iface.complete_retiring_session(session, unpin)
            } else {
                iface.session_destroy(session, unpin)
            };
            FAULT_DEVICE_HANDLES.refresh(iface);
            (st, count)
        }
    }
}

fn free_retired_access_bits_bufs(ab_bufs: &[MaybeUninit<(u32, u64, u32)>]) {
    let mut retry = false;
    for buffer in ab_bufs {
        let (gpu, generation, handle) = unsafe { buffer.assume_init() };
        retry |= crate::gsp_bringup::access_bits_buf_free_for_session(gpu, generation, handle, true)
            != NvStatus::OK;
    }
    schedule_retirement_retry(retry);
}
#[inline(never)]
fn finish_address_space_destroy(iface: &mut UvmInterfaceRegistry, va_space: u64) -> NvStatus {
    let st = match iface.vas_hw_recovery(va_space) {
        Some((gpu_id, old_pde3)) if gpu_id != 0 => unsafe {
            crate::rmapi_node::uvm_hw_retire_abandoned_pd_migrations(gpu_id, va_space, old_pde3)
        },
        _ => NvStatus::OK,
    };
    schedule_retirement_retry(st != NvStatus::OK);
    let destroy_st = iface.address_space_destroy(va_space);
    if st != NvStatus::OK { st } else { destroy_st }
}

fn finish_retiring_tsgs_and_address_spaces(iface: &mut UvmInterfaceRegistry) -> bool {
    iface.finish_retiring_tsgs();
    let mut finished = false;
    while let Some(va_space) = iface.next_address_space_ready_to_destroy() {
        let _ = finish_address_space_destroy(iface, va_space);
        finished = true;
    }
    #[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
    if finished && iface.next_parent_ready_to_destroy().is_some() {
        queue_backing_reclaim();
    }
    finished
}

#[inline(never)]
fn reclaim_finished_address_spaces(iface: &mut UvmInterfaceRegistry) {
    if finish_retiring_tsgs_and_address_spaces(iface) {
        #[cfg(not(nv_rs_edu_guest))]
        reclaim_page_directory_backings(iface, false);
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_address_space_destroy(va_space: u64) -> u32 {
    unsafe { destroy_channel_scope(UvmChannelScope::AddressSpace(va_space)).0 }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn update_rm_directory(client: u32, handle: u32, directory: Option<PageDir>) -> Result<(), NvStatus> {
    let st = unsafe { crate::rmapi_node::set_vaspace_page_directory_full(
        client, handle, directory.map(|dir| dir.address),
        directory.map_or(0, |dir| dir.entries), directory.is_some_and(|dir| dir.sysmem),
    ) };
    if st == NvStatus::OK { Ok(()) } else { Err(st) }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn set_duplicated_page_directory(
    va_space: u64,
    client: u32,
    handle: u32,
    gpu_id: u32,
    mut root: UvmPageDirectoryRoot,
    num_entries: u32,
) -> Result<u64, NvStatus> {
    use crate::rmapi_node;

    unsafe {
        // The caller holds the node mutex (`NodeTryGuard`): the owner check, the RM update and
        // the TLB flush are one hold.
        let rm_space_id = rmapi_node::uvm_rm_space_id(client, handle);
        let gsp = gpu_id != 0 && crate::ga10x::get(gpu_id).is_some();
        if gpu_id != 0 {
            if rm_space_id == 0 {
                return Err(status::OBJECT_NOT_FOUND);
            }
            if rmapi_node::query_object_gpu_id(client, handle) != Some(gpu_id)
                || (!root.vidmem && num_entries > 512)
            {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            PageDirectoryBacking::retry_gsp_recovery(rm_space_id)?;
            if !root.vidmem || gsp {
                root = PageDirectoryBacking::pin(va_space, rm_space_id, gpu_id, root)?;
            }
        }
        let previous = rmapi_node::vaspace_page_directory(client, handle);
        let update = rmapi_node::set_vaspace_page_directory_staged(
            client, handle, Some(root.phys), num_entries, !root.vidmem, false,
        );
        let st = if gsp {
            let (st, recovery) = GspRootRecovery::after_set(update, previous, || {
                rmapi_node::flush_gpu_tlb_checked(gpu_id, root.phys)
            });
            if let Some(recovery) = recovery {
                PageDirectoryBacking::defer_gsp_recovery(rm_space_id, root, recovery);
                let _ = PageDirectoryBacking::retry_gsp_recovery(rm_space_id);
            }
            st
        } else {
            let st = update.status();
            if st == NvStatus::OK && gpu_id != 0 {
                if let Err(st) = rmapi_node::flush_gpu_tlb_checked(gpu_id, root.phys) {
                    let _ = update_rm_directory(client, handle, previous);
                    return Err(st);
                }
            }
            st
        };
        if st != NvStatus::OK {
            return Err(st);
        }
        if rm_space_id != 0 {
            PageDirectoryBacking::finish_gsp_recovery(rm_space_id);
        }
        Ok(root.phys)
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_set_page_directory(
    va_space: u64,
    phys_address: u64,
    num_entries: u32,
    vidmem_aperture: bool,
    pasid: u32,
    dma_addr_out: *mut u64,
) -> u32 {
    unsafe {
        if dma_addr_out.is_null() || num_entries == 0 || (phys_address & 0xfff) != 0 {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        if let Err(st) = iface.check_address_space_active(va_space) {
            return st.0;
        }
        let roots = iface.vas_hw_roots(va_space);
        let mut root_address = phys_address;
        #[cfg(not(nv_rs_edu_guest))]
        let mut failed = None;
        // The user handles come from the registry; the RM object is checked under the node mutex.
        let mut user_vas = None;
        let _ = iface.vas_user_handles_checked(va_space, |owner, client, handle| {
            user_vas = Some((owner, client, handle));
            NvStatus::OK
        });
        if let Some((owner, user_client, user_va_space)) = user_vas {
            // Setup can return BUSY_RETRY while rm_api is held. The node mutex covers the owner
            // check, the RM update and its TLB flush. No engine helper runs under this guard.
            #[cfg(not(nv_rs_edu_guest))]
            let Some(_node) = NodeTryGuard::acquire() else {
                return nv_rs_core::uvm::status::BUSY_RETRY.0;
            };
            let vas_gpu = roots.map_or(0, |(gpu, ..)| gpu);
            // The stored VA space handle is checked again before anything changes.
            #[cfg(not(nv_rs_edu_guest))]
            {
                let st =
                    crate::rmapi_node::uvm_bridge_recheck(owner, user_client, user_va_space, vas_gpu);
                if st != NvStatus::OK {
                    return st.0;
                }
            }
            #[cfg(nv_rs_edu_guest)]
            let _ = (owner, vas_gpu);
            #[cfg(not(nv_rs_edu_guest))]
            match set_duplicated_page_directory(
                va_space,
                user_client,
                user_va_space,
                vas_gpu,
                UvmPageDirectoryRoot { phys: phys_address, vidmem: vidmem_aperture },
                num_entries,
            ) {
                Ok(address) => root_address = address,
                Err(st) => {
                    failed = Some(st);
                }
            }
            #[cfg(nv_rs_edu_guest)]
            {
                let st = crate::rmapi_node::set_vaspace_page_directory_full(
                    user_client,
                    user_va_space,
                    Some(root_address),
                    num_entries,
                    !vidmem_aperture,
                );
                if st != NvStatus::OK {
                    return st.0;
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(st) = failed {
            // Outside the node try guard: the reclaim takes the node mutex itself.
            reclaim_backings(iface, false);
            return st.0;
        }
        if user_vas.is_none()
            && let Some((gpu_id, default, old)) = roots
        {
            if gpu_id != 0 && default.phys != 0 {
                let st = {
                    #[cfg(not(nv_rs_edu_guest))]
                    let Some(_node) = NodeTryGuard::acquire() else {
                        return nv_rs_core::uvm::status::BUSY_RETRY.0;
                    };
                    let mut new =
                        UvmPageDirectoryRoot { phys: phys_address, vidmem: vidmem_aperture };
                    #[cfg(not(nv_rs_edu_guest))]
                    if !vidmem_aperture {
                        if num_entries > 512 {
                            return NvStatus::INVALID_ARGUMENT.0;
                        }
                        new = match PageDirectoryBacking::pin(va_space, 0, gpu_id, new) {
                            Ok(root) => root,
                            Err(st) => return st.0,
                        };
                        root_address = new.phys;
                    }
                    let recovery_pde3 = iface.vas_hw_recovery_pde3(va_space);
                    let scratch = &mut *ptr::addr_of_mut!(UVM_INST_SCRATCH);
                    let insts = collect_vas_channel_insts_into_scratch(iface, va_space, scratch);
                    crate::rmapi_node::uvm_hw_set_page_directory(
                        gpu_id,
                        iface.vas_hw_lifetime(va_space),
                        va_space,
                        old,
                        new,
                        default,
                        recovery_pde3,
                        insts,
                    )
                };
                if st != NvStatus::OK {
                    #[cfg(not(nv_rs_edu_guest))]
                    reclaim_backings(iface, false);
                    return st.0;
                }
            }
        }
        let committed = iface.set_page_directory(va_space, root_address, num_entries, vidmem_aperture, pasid);
        #[cfg(not(nv_rs_edu_guest))]
        reclaim_backings(iface, false);
        match committed {
            Ok(addr) => {
                *dma_addr_out = addr;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_unset_page_directory(va_space: u64) -> u32 {
    unsafe {
        let rm_err = core::cell::Cell::new(None);
        run_teardown(
            &mut TeardownLockSet,
            || {
                let iface = iface_mut();
                let gpu = iface.vas_hw_roots(va_space).map_or(0, |(id, ..)| id);
                let mut handles = None;
                let _ = iface.vas_user_handles_checked(va_space, |owner, client, handle| {
                    handles = Some((owner, client, handle, gpu));
                    NvStatus::OK
                });
                handles
            },
            |(owner, client, handle, gpu)| {
                if crate::rmapi_node::uvm_bridge_same_object(owner, client, handle, gpu)
                    == NvStatus::OK
                {
                    #[cfg(not(nv_rs_edu_guest))]
                    let rm_space_id = crate::rmapi_node::uvm_rm_space_id(client, handle);
                    #[cfg(not(nv_rs_edu_guest))]
                    if let Err(st) = PageDirectoryBacking::retry_gsp_recovery(rm_space_id) {
                        rm_err.set(Some(st));
                        return;
                    }
                    let st = crate::rmapi_node::set_vaspace_page_directory_full(
                        client, handle, None, 0, false,
                    );
                    if st != NvStatus::OK {
                        rm_err.set(Some(st));
                        return;
                    }
                    #[cfg(not(nv_rs_edu_guest))]
                    if rm_space_id != 0 {
                        PageDirectoryBacking::finish_gsp_recovery(rm_space_id);
                    }
                }
            },
            || {
                if let Some(st) = rm_err.get() {
                    return st.0;
                }
                let iface = iface_mut();
                let mut user = false;
                let _ = iface.vas_user_handles_checked(va_space, |_, _, _| {
                    user = true;
                    NvStatus::OK
                });
                // A native VA space: the engine helper takes the node mutex itself.
                if !user {
                    if let Some((gpu_id, default, old)) = iface.vas_hw_roots(va_space) {
                        if gpu_id != 0 && default.phys != 0 {
                            let recovery_pde3 = iface.vas_hw_recovery_pde3(va_space);
                            let scratch = &mut *ptr::addr_of_mut!(UVM_INST_SCRATCH);
                            let insts =
                                collect_vas_channel_insts_into_scratch(iface, va_space, scratch);
                            let st = crate::rmapi_node::uvm_hw_unset_page_directory(
                                gpu_id,
                                iface.vas_hw_lifetime(va_space),
                                va_space,
                                old,
                                default,
                                recovery_pde3,
                                insts,
                            );
                            if st != NvStatus::OK {
                                return st.0;
                            }
                        }
                    }
                }
                let st = iface.unset_page_directory(va_space).0;
                #[cfg(not(nv_rs_edu_guest))]
                reclaim_backings(iface, false);
                st
            },
        )
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_p2p_object_create(
    dev1: u64,
    dev2: u64,
    p2p_handle_out: *mut u32,
) -> u32 {
    unsafe {
        if p2p_handle_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        let hw_pair = match (iface.device_hw_ids(dev1), iface.device_hw_ids(dev2)) {
            (Some((g1, _)), Some((g2, _))) if g1 != 0 && g2 != 0 && g1 != g2 => Some((g1, g2)),
            _ => None,
        };
        if let Some((g1, g2)) = hw_pair {
            if crate::rmapi_node::setup_p2p_mailbox_pair(g1, g2).is_none() {
                return NV_ERR_NOT_SUPPORTED.0;
            }
        }
        match iface.p2p_object_create(dev1, dev2) {
            Ok(h) => {
                *p2p_handle_out = h;
                NvStatus::OK.0
            }
            Err(st) => {
                if let Some((g1, g2)) = hw_pair {
                    crate::rmapi_node::teardown_p2p_mailbox_pair(g1, g2);
                }
                st.0
            }
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_p2p_object_destroy(session: u64, p2p_handle: u32) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        if let Some((dev1, dev2)) = iface.p2p_object_devices(session, p2p_handle) {
            teardown_p2p_devices(iface, dev1, dev2);
        }
        iface.p2p_object_destroy(session, p2p_handle).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_tsg_allocate(
    va_space: u64,
    params: *const UvmGpuTsgAllocParams,
    tsg_out: *mut u64,
) -> u32 {
    unsafe {
        if params.is_null() || tsg_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().tsg_allocate(va_space, *params) {
            Ok(h) => {
                *tsg_out = h;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_tsg_destroy(tsg: u64) -> u32 {
    unsafe { destroy_channel_scope(UvmChannelScope::Tsg(tsg)).0 }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_channel_allocate(
    tsg: u64,
    params: *const UvmGpuChannelAllocParams,
    userd_phys: u64,
    gpfifo_phys: u64,
    gpfifo_bytes: u64,
    channel_out: *mut u64,
    hw_runlist_out: *mut u32,
    hw_chid_out: *mut u32,
    bar0_vaddr_out: *mut u64,
) -> u32 {
    unsafe {
        if params.is_null()
            || channel_out.is_null()
            || hw_runlist_out.is_null()
            || hw_chid_out.is_null()
            || bar0_vaddr_out.is_null()
        {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        *channel_out = 0;
        let p = *params;
        if let Err(st) = p.validate_gpfifo_entries() {
            return st.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        let bind = userd_phys != 0 && gpfifo_phys != 0 && gpfifo_bytes != 0;
        let tsg_hw = iface.tsg_hw_info(tsg);
        if bind && tsg_hw.is_some_and(|(vas, ..)| vas_has_live_system_root(iface, vas)) {
            return NV_ERR_NOT_SUPPORTED.0;
        }
        let h = match iface.channel_allocate(tsg, p) {
            Ok(h) => h,
            Err(st) => return st.0,
        };
        let Some((va_space, gpu_id, bar0, pde3, pde0, runlist, hw_tsg_id)) =
            tsg_hw.filter(|&(_, gpu_id, ..)| bind && gpu_id != 0)
        else {
            *channel_out = h;
            *hw_runlist_out = 1;
            *hw_chid_out = (h & 0xfff) as u32;
            *bar0_vaddr_out = 0;
            return NvStatus::OK.0;
        };

        if bar0 == 0 || pde3 == 0 || pde0 == 0 {
            let _ = iface.channel_destroy(h);
            return status::INVALID_STATE.0;
        }
        let (Some(hw_chid), Some(gpfifo_va)) =
            (iface.channel_hw_chid(h), iface.alloc_internal_gpu_va(gpu_id, gpfifo_bytes, 0x1000))
        else {
            let _ = iface.channel_destroy(h);
            return NV_ERR_INSUFFICIENT_RESOURCES.0;
        };
        let lifetime = iface.vas_hw_lifetime(va_space);
        let Some(mapped) = crate::rmapi_node::uvm_hw_map_range(
            gpu_id, lifetime, pde3, pde0, gpfifo_va, gpfifo_phys, gpfifo_bytes, false,
        ) else {
            let _ = iface.channel_destroy(h);
            return status::INVALID_STATE.0;
        };
        iface.channel_set_gpfifo_mapping(h, gpu_id, lifetime, pde3, pde0, gpfifo_va, gpfifo_bytes);
        if let Err(st) = mapped {
            if destroy_channel_hw(iface, h) != NvStatus::OK.0 {
                *channel_out = h;
            }
            return st.0;
        }
        let binding = crate::rmapi_node::uvm_hw_bind_ce_channel(
            gpu_id, lifetime, u32::from(hw_chid), pde3, gpfifo_va, p.num_gp_fifo_entries, userd_phys,
        );
        let inst_phys = match binding {
            Ok(inst_phys) => inst_phys,
            Err((status, pending)) => {
                if let Some(inst_phys) = pending {
                    iface.channel_set_hw(h, gpu_id, runlist, hw_tsg_id, inst_phys, userd_phys);
                }
                if destroy_channel_hw(iface, h) != NvStatus::OK.0 {
                    *channel_out = h;
                }
                return status.0;
            }
        };

        iface.channel_set_hw(h, gpu_id, runlist, hw_tsg_id, inst_phys, userd_phys);
        let scratch = &mut *ptr::addr_of_mut!(UVM_RUNLIST_SCRATCH);
        let n = iface.collect_runlist_channels(gpu_id, lifetime, runlist, scratch);
        let st = crate::rmapi_node::uvm_hw_submit_ce_runlist(gpu_id, lifetime, runlist, &scratch[..n]);
        if st != NvStatus::OK {
            if destroy_channel_hw(iface, h) != NvStatus::OK.0 {
                *channel_out = h;
            }
            return st.0;
        }
        *channel_out = h;
        *hw_runlist_out = runlist;
        *hw_chid_out = u32::from(hw_chid);
        *bar0_vaddr_out = bar0 as u64;
        NvStatus::OK.0
    }
}

// Keep both locks through the hardware runlist update and the registry removal.
#[inline(never)]
unsafe fn retire_channel_gpfifo_mapping(iface: &mut UvmInterfaceRegistry, channel: u64) -> NvStatus {
    if let Some((gpu_id, pde3, current_pde3, pde0, va, bytes)) = iface.channel_gpfifo_mapping(channel) {
        let lifetime = iface.channel_hw_lifetime(channel);
        let st = unsafe { crate::rmapi_node::uvm_hw_unmap_range(gpu_id, lifetime, pde3, pde0, va, bytes, current_pde3) };
        if st != NvStatus::OK {
            return st;
        }
        iface.channel_clear_gpfifo_mapping(channel);
    }
    NvStatus::OK
}

#[inline(never)]
unsafe fn destroy_channel_hw(iface: &mut UvmInterfaceRegistry, channel: u64) -> u32 {
    iface.mark_channel_retiring(channel);
    let st = unsafe { retire_channel_hw(iface, channel) };
    schedule_retirement_retry(st != NvStatus::OK.0);
    st
}

#[inline(never)]
unsafe fn retire_channel_hw(iface: &mut UvmInterfaceRegistry, channel: u64) -> u32 {
    unsafe {
        if let Some((gpu_id, runlist, hw_tsg_id, hw_chid)) = iface.channel_hw_info(channel) {
            let lifetime = iface.channel_hw_lifetime(channel);
            let st = crate::rmapi_node::uvm_hw_disable_preempt_ce_channel(
                gpu_id,
                lifetime,
                u32::from(hw_tsg_id),
                u32::from(hw_chid),
            );
            if st != NvStatus::OK {
                return st.0;
            }
            let scratch = &mut *ptr::addr_of_mut!(UVM_RUNLIST_SCRATCH);
            let n = iface.collect_runlist_channels(gpu_id, lifetime, runlist, scratch);
            let st = crate::rmapi_node::uvm_hw_submit_ce_runlist(gpu_id, lifetime, runlist, &scratch[..n]);
            if st != NvStatus::OK {
                return st.0;
            }
            let st = crate::rmapi_node::uvm_hw_finish_unbind_ce_channel(gpu_id, lifetime, u32::from(hw_chid));
            if st != NvStatus::OK {
                return st.0;
            }
            iface.channel_clear_hw_bind(channel);
        }
        let st = retire_channel_gpfifo_mapping(iface, channel);
        if st != NvStatus::OK {
            return st.0;
        }
        let st = iface.channel_destroy(channel);
        #[cfg(not(nv_rs_edu_guest))]
        if st == NvStatus::OK {
            reclaim_retained_bridge_chan_pages(iface);
        }
        st.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_channel_destroy(channel: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        let st = destroy_channel_hw(iface, channel);
        if st == NvStatus::OK.0 {
            reclaim_finished_address_spaces(iface);
        }
        st
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_filter_live_channels(
    handles: *const u64,
    count: usize,
    live_out: *mut u8,
) -> u32 {
    if count > 0 && (handles.is_null() || live_out.is_null()) {
        return NvStatus::INVALID_ARGUMENT.0;
    }
    unsafe {
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        for i in 0..count {
            live_out.add(i).write(iface.channel_state(handles.add(i).read()) as u8);
        }
    }
    NvStatus::OK.0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_paging_channel_allocate(
    device: u64,
    params: *const UvmGpuPagingChannelAllocParams,
    channel_out: *mut u64,
) -> u32 {
    unsafe {
        if params.is_null() || channel_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().paging_channel_allocate(device, *params) {
            Ok(h) => {
                *channel_out = h;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_paging_channel_destroy(channel: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().paging_channel_destroy(channel).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_toggle_prefetch_faults(device: u64, enable: bool) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().toggle_prefetch_faults(device, enable).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_report_fatal_error(error: u32) {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().report_fatal_error(NvStatus(error));
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_init_access_cntr_info(
    device: u64,
    out_info: *mut UvmGpuAccessCntrInfo,
) -> u32 {
    unsafe {
        if out_info.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().init_access_cntr_info(device) {
            Ok(info) => {
                *out_info = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_destroy_access_cntr_info(device: u64, handle: u32) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().destroy_access_cntr_info(device, handle).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_enable_access_cntr(
    device: u64,
    handle: u32,
    config: *const UvmGpuAccessCntrConfig,
) -> u32 {
    unsafe {
        if config.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        iface_mut().enable_access_cntr(device, handle, *config).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_disable_access_cntr(device: u64, handle: u32) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().disable_access_cntr(device, handle).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_flush_replayable_fault_buffer(device: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().flush_replayable_fault_buffer(device).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_has_pending_non_replayable_faults(
    device: u64,
    out_pending: *mut bool,
) -> u32 {
    unsafe {
        if out_pending.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        // Stock UVM calls with interrupts disabled. The snapshot holds handles
        // only, so the top half never borrows the mutable registry.
        if !FAULT_DEVICE_HANDLES.contains(device) {
            return NV_ERR_INVALID_OBJECT_HANDLE.0;
        }
        *out_pending = false;
        NvStatus::OK.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_dup_address_space(
    device: u64,
    user_client: u32,
    user_va_space: u32,
    va_space_out: *mut u64,
    info_out: *mut UvmGpuAddressSpaceInfo,
) -> u32 {
    unsafe {
        if va_space_out.is_null() || info_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        // Setup can return BUSY_RETRY while rm_api is held.
        #[cfg(not(nv_rs_edu_guest))]
        let Some(_node) = NodeTryGuard::acquire() else {
            return nv_rs_core::uvm::status::BUSY_RETRY.0;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let owner = {
            let gpu_id = iface_mut().device_hw_ids(device).map_or(0, |(id, _)| id);
            match crate::rmapi_node::uvm_bridge_owner(user_client, user_va_space, gpu_id) {
                Ok(owner) => owner,
                Err(st) => return st.0,
            }
        };
        #[cfg(nv_rs_edu_guest)]
        let owner = BridgeOwner::default();
        match iface_mut().dup_address_space(device, user_client, user_va_space, owner) {
            Ok((h, info)) => {
                *va_space_out = h;
                *info_out = info;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_dup_allocation(
    src_va_space: u64,
    src_address: u64,
    dst_va_space: u64,
    dst_va_alignment: u64,
    dst_address_out: *mut u64,
) -> u32 {
    unsafe {
        if dst_address_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().dup_allocation(src_va_space, src_address, dst_va_space, dst_va_alignment)
        {
            Ok(addr) => {
                *dst_address_out = addr;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_dup_memory(
    device: u64,
    user_client: u32,
    user_memory: u32,
    duped_handle_out: *mut u32,
    kind_out: *mut u32,
    sysmem_out: *mut u8,
    dev_desc_out: *mut u8,
    contig_out: *mut u8,
    page_size_out: *mut u64,
    phys_addr_out: *mut u64,
    size_out: *mut u64,
    uuid_out: *mut u8,
) -> u32 {
    unsafe {
        if duped_handle_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        #[cfg(not(nv_rs_edu_guest))]
        if user_client == 0 {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        // Trylock under rm_api, then check the owner, look up the memory and pin it in one hold.
        // GPU 0 permits peer memory.
        #[cfg(not(nv_rs_edu_guest))]
        let Some(_node) = NodeTryGuard::acquire() else {
            return nv_rs_core::uvm::status::BUSY_RETRY.0;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let owner = match crate::rmapi_node::uvm_bridge_owner(user_client, user_memory, 0) {
            Ok(owner) => owner,
            Err(st) => return st.0,
        };
        #[cfg(nv_rs_edu_guest)]
        let owner = BridgeOwner::default();
        #[cfg(not(nv_rs_edu_guest))]
        let mem_lookup = crate::rmapi_node::lookup_memory(user_client, user_memory);
        #[cfg(not(nv_rs_edu_guest))]
        let contig_video = mem_lookup.as_ref().is_some_and(|m| m.is_video)
            && crate::rmapi_node::is_video_memory_contiguous(user_client, user_memory);
        // Keep the kernel pin (client 0) separately from the user's handles. Later reads
        // re-check the user handles and use the pin to look up the backing memory.
        #[cfg(not(nv_rs_edu_guest))]
        let pin = match crate::rmapi_node::uvm_pin_memory(user_client, user_memory) {
            Ok(pin) => pin,
            Err(st) => return st.0,
        };
        #[cfg(nv_rs_edu_guest)]
        let mem_lookup: Option<crate::rmapi_node::ExternalMemory> = None;
        #[cfg(nv_rs_edu_guest)]
        let pin = 0;

        match iface.dup_memory(device, user_client, user_memory, owner, pin) {
            Ok(h) => {
                *duped_handle_out = h;
                let (kind, sysmem, dev_desc, contig, page_size, phys_addr, size, uuid) =
                    if let Some(backing) = mem_lookup {
                        let is_video = backing.is_video;
                        let mem_gpu_id = backing.gpu;
                        let uuid = iface
                            .gpu_uuid_by_id(mem_gpu_id)
                            .or_else(|| iface.device_uuid(device))
                            .unwrap_or([0u8; 16]);
                        #[cfg(not(nv_rs_edu_guest))]
                        let contig = u8::from(contig_video);
                        #[cfg(nv_rs_edu_guest)]
                        let contig = u8::from(is_video);
                        (
                            u32::from(backing.pte_kind),
                            u8::from(!is_video),
                            1u8,
                            contig,
                            4096u64,
                            if is_video { backing.address } else { 0 },
                            backing.size,
                            uuid,
                        )
                    } else {
                        let uuid = iface.device_uuid(device).unwrap_or([0u8; 16]);
                        (0, 1, 1, 0, 4096, 0, 4096, uuid)
                    };
                if !kind_out.is_null() {
                    *kind_out = kind;
                }
                if !sysmem_out.is_null() {
                    *sysmem_out = sysmem;
                }
                if !dev_desc_out.is_null() {
                    *dev_desc_out = dev_desc;
                }
                if !contig_out.is_null() {
                    *contig_out = contig;
                }
                if !page_size_out.is_null() {
                    *page_size_out = page_size;
                }
                if !phys_addr_out.is_null() {
                    *phys_addr_out = phys_addr;
                }
                if !size_out.is_null() {
                    *size_out = size;
                }
                if !uuid_out.is_null() {
                    for (i, &b) in uuid.iter().enumerate() {
                        *uuid_out.add(i) = b;
                    }
                }
                NvStatus::OK.0
            }
            Err(st) => {
                #[cfg(not(nv_rs_edu_guest))]
                crate::rmapi_node::uvm_unpin_memory(pin);
                st.0
            }
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_free_duped_handle(device: u64, duped_handle: u32) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        let (status, _pin) = iface_mut().free_duped_handle(device, duped_handle);
        #[cfg(not(nv_rs_edu_guest))]
        if status == NvStatus::OK && _pin != 0 {
            unpin_or_defer(_pin);
        }
        status.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_memory_cpu_map(
    va_space: u64,
    gpu_va: u64,
    length: u64,
    cpu_ptr_out: *mut u64,
) -> u32 {
    unsafe {
        if cpu_ptr_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().memory_cpu_map(va_space, gpu_va, length) {
            Ok(p) => {
                *cpu_ptr_out = p;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_memory_cpu_unmap(va_space: u64, cpu_ptr: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().memory_cpu_unmap(va_space, cpu_ptr).0
    }
}

/// Check the dup-time owner on the GPU of the channel's VA space before binding resources.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn retained_channel_checked(
    iface: &UvmInterfaceRegistry,
    retained_channel: u64,
    check: unsafe fn(BridgeOwner, u32, u32, u32) -> NvStatus,
) -> Result<Option<(u64, u32, u32)>, NvStatus> {
    let vas_gpu = iface
        .retained_channel_va_space(retained_channel)
        .and_then(|vas| iface.vas_hw_info(vas))
        .map_or(0, |(id, _, _, _)| id);
    iface.retained_channel_info(retained_channel, |o, c, h| unsafe { check(o, c, h, vas_gpu) })
}

/// Recheck the dup-time owner with GPU 0 (peer memory is valid), then check that the
/// user's handle still names the backing held by the kernel pin.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn duped_handle_checked(
    iface: &UvmInterfaceRegistry,
    duped_handle: u32,
) -> Result<Option<(u64, u32, u32, u32)>, NvStatus> {
    let info = iface.duped_handle_info(duped_handle, |o, c, h| unsafe {
        crate::rmapi_node::uvm_bridge_recheck(o, c, h, 0)
    })?;
    if let Some((_, client, handle, pin)) = info {
        unsafe { crate::rmapi_node::uvm_check_pin_backing(client, handle, pin) }?;
    }
    Ok(info)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_retain_channel(
    va_space: u64,
    user_client: u32,
    user_channel: u32,
    retained_out: *mut u64,
    inst_base_out: *mut u64,
    runlist_out: *mut u32,
    chid_out: *mut u32,
    tsg_id_out: *mut u32,
    engine_type_out: *mut u32,
    ctx_vram_out: *mut u64,
    ctx_size_out: *mut u64,
    uuid_out: *mut u8,
) -> u32 {
    unsafe {
        if retained_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        // Stock UVM holds its VA space lock here. Under the bridge lock, take the node
        // mutex by trylock only and keep it through the owner check, lookup and pin.
        #[cfg(not(nv_rs_edu_guest))]
        let Some(_node) = NodeTryGuard::acquire() else {
            return nv_rs_core::uvm::status::BUSY_RETRY.0;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let owner = {
            let gpu_id = iface.vas_hw_info(va_space).map_or(0, |(id, _, _, _)| id);
            match crate::rmapi_node::uvm_bridge_owner(user_client, user_channel, gpu_id) {
                Ok(owner) => owner,
                Err(st) => return st.0,
            }
        };
        #[cfg(nv_rs_edu_guest)]
        let owner = BridgeOwner::default();
        match iface.retain_channel(va_space, user_client, user_channel, owner) {
            Ok(h) => {
                *retained_out = h;
                #[cfg(not(nv_rs_edu_guest))]
                let ch_lookup = match crate::rmapi_node::lookup_channel(user_client, user_channel) {
                    Ok(v) => Some(v),
                    Err(st)
                        if st == NvStatus(0x65) || st == nv_rs_core::rmapi::status::NO_MEMORY =>
                    {
                        let _ = iface.release_channel(h);
                        *retained_out = 0;
                        return st.0;
                    }
                    Err(_) => None,
                };
                #[cfg(not(nv_rs_edu_guest))]
                {
                    let st = crate::rmapi_node::uvm_pin_channel(h, user_client, user_channel);
                    if st != NvStatus::OK {
                        let _ = iface.release_channel(h);
                        *retained_out = 0;
                        return st.0;
                    }
                }
                #[cfg(nv_rs_edu_guest)]
                let ch_lookup: Option<(u32, u32, u32, u64, u64, u64)> = None;
                let (runlist_id, group_id, chid, inst_addr, ctx_vram, ctx_size) =
                    ch_lookup.unwrap_or((0, 0, 0, 0, 0, 0));
                let engine_type = if runlist_id == 0 { 1u32 } else { 2u32 };
                if !inst_base_out.is_null() {
                    *inst_base_out = inst_addr;
                }
                if !runlist_out.is_null() {
                    *runlist_out = runlist_id;
                }
                if !chid_out.is_null() {
                    *chid_out = chid;
                }
                if !tsg_id_out.is_null() {
                    *tsg_id_out = group_id;
                }
                if !engine_type_out.is_null() {
                    *engine_type_out = engine_type;
                }
                if !ctx_vram_out.is_null() {
                    *ctx_vram_out = if runlist_id == 0 { ctx_vram } else { 0 };
                }
                if !ctx_size_out.is_null() {
                    *ctx_size_out = if runlist_id == 0 { ctx_size } else { 0 };
                }
                if !uuid_out.is_null() {
                    let uuid = iface
                        .vas_hw_info(va_space)
                        .and_then(|(gid, _, _, _)| iface.gpu_uuid_by_id(gid))
                        .unwrap_or([0u8; 16]);
                    for (i, &b) in uuid.iter().enumerate() {
                        *uuid_out.add(i) = b;
                    }
                }
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn channel_resource_mapping_root(
    iface: &UvmInterfaceRegistry,
    va_space: u64,
    count: u32,
) -> Result<Option<u64>, NvStatus> {
    if count == 0 {
        return Ok(None);
    }
    match iface.vas_hw_roots(va_space) {
        Some((_, _, root)) if root.vidmem => Ok((root.phys != 0).then_some(root.phys)),
        Some((gpu_id, _, _))
            if gpu_id != 0
                && iface
                    .vas_user_handles_checked(va_space, |_, _, _| NvStatus::OK)
                    .is_ok_and(|user| user.is_none()) =>
        {
            Err(NV_ERR_NOT_SUPPORTED)
        }
        _ => Ok(None),
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_bind_channel_resources(
    retained_channel: u64,
    resource_ids: *const u32,
    resource_vas: *const u64,
    count: u32,
) -> u32 {
    unsafe {
        if count > 0 && (resource_ids.is_null() || resource_vas.is_null()) {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        #[cfg(not(nv_rs_edu_guest))]
        let Some(_node) = NodeTryGuard::acquire() else {
            return nv_rs_core::uvm::status::BUSY_RETRY.0;
        };
        let iface = iface_mut();
        // The stored channel handle is checked again before anything changes.
        #[cfg(not(nv_rs_edu_guest))]
        let channel = match retained_channel_checked(
            iface,
            retained_channel,
            crate::rmapi_node::uvm_bridge_recheck,
        ) {
            Ok(v) => v,
            Err(st) => return st.0,
        };
        #[cfg(not(nv_rs_edu_guest))]
        let pde3 = match channel {
            Some((vas, ..)) => match channel_resource_mapping_root(iface, vas, count) {
                Ok(pde3) => pde3,
                Err(status) => return status.0,
            },
            None => None,
        };
        #[cfg(not(nv_rs_edu_guest))]
        if let Some((va_space, user_client, user_channel)) = channel {
            let mut res_pairs = [(0u32, 0u64); 4];
            let n = (count as usize).min(res_pairs.len());
            for (i, slot) in res_pairs.iter_mut().take(n).enumerate() {
                *slot = (*resource_ids.add(i), *resource_vas.add(i));
            }
            let st = crate::rmapi_node::uvm_bind_channel_resources(
                user_client, user_channel, &res_pairs[..n], iface.vas_hw_lifetime(va_space), pde3,
            );
            if st != NvStatus::OK {
                return st.0;
            }
        }
        iface.bind_channel_resources(retained_channel, count).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_stop_channel(
    retained_channel: u64,
    immediate: bool,
) -> u32 {
    unsafe {
        run_teardown(
            &mut TeardownLockSet,
            || {
                let iface = iface_mut();
                let gpu = iface
                    .retained_channel_va_space(retained_channel)
                    .and_then(|va_space| iface.vas_hw_info(va_space))
                    .map_or(0, |(id, _, _, _)| id);
                let mut handles = None;
                let _ = iface.retained_channel_info(retained_channel, |owner, client, handle| {
                    handles = Some((owner, client, handle, gpu));
                    NvStatus::OK
                });
                handles
            },
            |(owner, client, handle, gpu)| {
                if crate::rmapi_node::uvm_bridge_same_object(owner, client, handle, gpu)
                    == NvStatus::OK
                {
                    // Forward stock UVM's bImmediate as nvGpuOpsStopChannel does
                    // (nv_gpu_ops.c:10960). nvUvmInterfaceStopChannel returns void.
                    #[cfg(not(nv_rs_edu_guest))]
                    let _ = crate::rmapi_node::stop_channel_context(client, handle, immediate);
                    #[cfg(nv_rs_edu_guest)]
                    let _ = (client, handle);
                }
            },
            || iface_mut().stop_channel(retained_channel, immediate).0,
        )
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_release_channel(retained_channel: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        let st = iface_mut().release_channel(retained_channel);
        #[cfg(not(nv_rs_edu_guest))]
        if st == NvStatus::OK {
            unpin_channel_or_defer(retained_channel);
        }
        st.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_paging_channels_map(
    src_va_space: u64,
    src_address: u64,
    device: u64,
    dst_address_out: *mut u64,
) -> u32 {
    unsafe {
        if dst_address_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().paging_channels_map(src_va_space, src_address, device) {
            Ok(addr) => {
                *dst_address_out = addr;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_paging_channels_unmap(
    src_va_space: u64,
    device: u64,
) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().paging_channels_unmap(src_va_space, device).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_paging_channel_push_stream(
    channel: u64,
    method_stream: *const u8,
    method_stream_size: usize,
) -> u32 {
    unsafe {
        if method_stream.is_null() && method_stream_size != 0 {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let bytes = if method_stream_size == 0 {
            &[]
        } else {
            slice::from_raw_parts(method_stream, method_stream_size)
        };
        let _guard = LockGuard::acquire();
        iface_mut().paging_channel_push_stream(channel, bytes).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_report_non_replayable_fault(device: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().report_non_replayable_fault(device).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_non_replayable_faults(
    device: u64,
    count_out: *mut u32,
) -> u32 {
    unsafe {
        if count_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().get_non_replayable_faults(device) {
            Ok(n) => {
                *count_out = n;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_pma_object(device: u64, pma_out: *mut u64) -> u32 {
    unsafe {
        if pma_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        match iface_mut().get_pma_object(device) {
            Ok(p) => {
                *pma_out = p;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_pma_register_eviction_callbacks(cookie: usize) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().pma_register_eviction_callbacks(cookie).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_pma_unregister_eviction_callbacks() {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().pma_unregister_eviction_callbacks();
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_init_fault_info(
    device: u64,
    replayable_sz_out: *mut u32,
    non_replayable_sz_out: *mut u32,
    bar0_vaddr_out: *mut u64,
    ring_cpu_out: *mut u64,
    handle_out: *mut u32,
) -> u32 {
    unsafe {
        if replayable_sz_out.is_null()
            || non_replayable_sz_out.is_null()
            || bar0_vaddr_out.is_null()
            || ring_cpu_out.is_null()
            || handle_out.is_null()
        {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        match iface.init_fault_info(device) {
            Ok((r, nr)) => {
                let (bar0, ring_cpu, handle) = iface.device_live_fault_backing(device).unwrap_or((
                    0,
                    0,
                    (device as u32) | 0x4600_0000,
                ));
                *replayable_sz_out = r;
                *non_replayable_sz_out = nr;
                *bar0_vaddr_out = bar0 as u64;
                *ring_cpu_out = ring_cpu as u64;
                *handle_out = handle;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_destroy_fault_info(device: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().destroy_fault_info(device).0
    }
}

/// The page size of a PTE/address query (`mapping_page_size`, or 4 KiB when it is 0 or not a power of two), the
/// number of entries `size` spans, and how many of them fit the caller's buffer (none without a buffer).
fn page_counts(mapping_page_size: u64, size: u64, buf_null: bool, buf_bytes: u64) -> (u64, u64, u64) {
    let page_size = if mapping_page_size != 0 && mapping_page_size.is_power_of_two() {
        mapping_page_size
    } else {
        4096
    };
    let total = size / page_size;
    let to_write = if buf_null { 0 } else { total.min(buf_bytes / 8) };
    (page_size, total, to_write)
}

/// `[offset, offset + size)` lies inside a memory object of `total_sz` bytes (any range when the size is unknown, 0).
#[cfg(not(nv_rs_edu_guest))]
fn external_range_fits(offset: u64, size: u64, total_sz: u64) -> bool {
    total_sz == 0 || offset.checked_add(size).is_some_and(|end| end <= total_sz)
}

/// Fills `out[..to_write]` for [`nv_rs_uvm_iface_get_external_alloc_ptes`] and
/// [`nv_rs_uvm_iface_get_external_alloc_phys_addrs`] with `entry(phys)` of each `page_size` page of the memory
/// `(user_client, user_obj)` from `offset` on. Video memory goes segment by segment: its allocation page size must
/// not be smaller than `page_size`, and every segment is checked before any entry is written, so a rejected one
/// leaves no partial output. System memory goes page by page through `os_token`'s DMA addresses for `gpu_id`.
#[cfg(not(nv_rs_edu_guest))]
#[allow(clippy::too_many_arguments)]
unsafe fn write_external_pages(
    pin: u32,
    is_video: bool,
    os_token: u64,
    gpu_id: u32,
    offset: u64,
    page_size: u64,
    to_write: u64,
    out: *mut u64,
    entry: impl Fn(u64) -> u64,
) -> Result<(), NvStatus> {
    unsafe {
        if is_video {
            if let Some(alloc_page_size) = crate::rmapi_node::lookup_video_page_size(0, pin) {
                if alloc_page_size != 0 && page_size > alloc_page_size {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
            }
            let map_bytes = to_write
                .checked_mul(page_size)
                .ok_or(NvStatus::INVALID_ARGUMENT)?;
            // Validate every video segment before writing any output.
            crate::rmapi_node::visit_video_range(
                0,
                pin,
                offset,
                map_bytes,
                |seg_delta, seg_phys, seg_len| {
                    if !seg_delta.is_multiple_of(page_size)
                        || !seg_len.is_multiple_of(page_size)
                        || !seg_phys.is_multiple_of(page_size)
                        || seg_phys.checked_add(seg_len).is_none()
                    {
                        return Err(NvStatus::INVALID_ARGUMENT);
                    }
                    Ok(())
                },
            )?;
            crate::rmapi_node::visit_video_range(
                0,
                pin,
                offset,
                map_bytes,
                |seg_delta, seg_phys, seg_len| {
                    let start_idx = seg_delta / page_size;
                    let count = seg_len / page_size;
                    for j in 0..count {
                        let Some(phys) = j
                            .checked_mul(page_size)
                            .and_then(|d| seg_phys.checked_add(d))
                        else {
                            return Err(NvStatus::INVALID_ARGUMENT);
                        };
                        *out.add((start_idx + j) as usize) = entry(phys);
                    }
                    Ok(())
                },
            )
        } else {
            for i in 0..to_write {
                let Some(byte_off) = i.checked_mul(page_size).and_then(|d| offset.checked_add(d))
                else {
                    return Err(NvStatus::INVALID_ARGUMENT);
                };
                let mut p = 0u64;
                if nv_rs_rmapi_os_page_dma(gpu_id, os_token, byte_off / 4096, &mut p) != 0 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                *out.add(i as usize) = entry(p);
            }
            Ok(())
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_external_alloc_ptes(
    va_space: u64,
    duped_handle: u32,
    offset: u64,
    size: u64,
    caching_type: u32,
    mapping_type: u32,
    format_type: u32,
    mapping_page_size: u64,
    pte_buf: *mut u64,
    pte_buf_bytes: u64,
    num_written_out: *mut u64,
    num_remaining_out: *mut u64,
) -> u32 {
    unsafe {
        if num_written_out.is_null() || num_remaining_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        if let Err(st) = iface.get_external_alloc_ptes(va_space, duped_handle, offset, size) {
            return st.0;
        }
        let (page_size, total_ptes, to_write) =
            page_counts(mapping_page_size, size, pte_buf.is_null(), pte_buf_bytes);
        #[cfg(not(nv_rs_edu_guest))]
        if to_write > 0 {
            use nv_rs_core::uvm::mmu_v2;
            let Some(_node) = NodeTryGuard::acquire() else {
                return nv_rs_core::uvm::status::BUSY_RETRY.0;
            };
            let vas_gpu_id = iface.vas_hw_info(va_space).map_or(0, |(gid, _, _, _)| gid);
            let duped = match duped_handle_checked(iface, duped_handle) {
                Ok(v) => v,
                Err(st) => return st.0,
            };
            if let Some((_, _, _, pin)) = duped {
                if let Some(backing) = crate::rmapi_node::lookup_memory(0, pin) {
                    if !external_range_fits(offset, size, backing.size) {
                        return NvStatus::INVALID_ARGUMENT.0;
                    }
                    let is_video = backing.is_video;
                    let mem_gpu_id = backing.gpu;
                    let token_or_vram = backing.address;
                    let obj_kind = backing.pte_kind;
                    let is_peer_vram =
                        is_video && vas_gpu_id != 0 && mem_gpu_id != 0 && vas_gpu_id != mem_gpu_id;
                    let (mut prot, mut cached) = match mmu_v2::external_mapping_attributes(
                        mapping_type,
                        caching_type,
                        backing.device_read_only,
                        backing.gpu_cacheable && !is_peer_vram,
                    ) {
                        Ok(attrs) => attrs,
                        Err(st) => return st.0,
                    };
                    let peer_id = if is_peer_vram {
                        let Some(pid) =
                            crate::rmapi_node::ensure_p2p_peer_id(vas_gpu_id, mem_gpu_id)
                        else {
                            return NV_ERR_NOT_SUPPORTED.0;
                        };
                        pid
                    } else {
                        0
                    };
                    if is_peer_vram {
                        // Peer VRAM (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY`): always uncached in local L2 (`VOL=1`),
                        // even if the caller passes `caching_type=2` (`ForceCached`).
                        // Preserve `ReadWriteAtomic` (`ATOMIC_DISABLE=0`) over NVLink 2.0 peers (`uvm_volta_mmu.c:178-251`),
                        // and downgrade to `ReadWrite` (`ATOMIC_DISABLE=1`) only for PCIe P2P peers.
                        cached = false;
                        let has_nvlink =
                            crate::rmapi_node::nvlink_link_count(vas_gpu_id, mem_gpu_id) > 0
                                && crate::rmapi_node::nvlink_link_count(mem_gpu_id, vas_gpu_id) > 0;
                        prot = mmu_v2::peer_protection(prot, has_nvlink);
                    }
                    let kind = if is_peer_vram {
                        mmu_v2::PTE_KIND_PITCH
                    } else if format_type == 1 {
                        mmu_v2::PTE_KIND_GENERIC_16BX2
                    } else {
                        u64::from(obj_kind)
                    };
                    if let Err(st) = write_external_pages(
                        pin,
                        is_video,
                        token_or_vram,
                        vas_gpu_id,
                        offset,
                        page_size,
                        to_write,
                        pte_buf,
                        |phys| {
                            if !is_video {
                                mmu_v2::make_pte_4k_kind(phys, false, prot, cached, kind)
                            } else if is_peer_vram {
                                mmu_v2::make_pte_peer_4k_kind(phys, peer_id, prot, cached, kind)
                            } else {
                                mmu_v2::make_pte_4k_kind(phys, true, prot, cached, kind)
                            }
                        },
                    ) {
                        return st.0;
                    }
                }
            }
        }
        *num_written_out = to_write;
        *num_remaining_out = total_ptes.saturating_sub(to_write);
        NvStatus::OK.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_external_alloc_phys_addrs(
    va_space: u64,
    duped_handle: u32,
    offset: u64,
    size: u64,
    mapping_type: u32,
    mapping_page_size: u64,
    phys_buf: *mut u64,
    phys_buf_bytes: u64,
    num_written_out: *mut u64,
    num_remaining_out: *mut u64,
) -> u32 {
    unsafe {
        if num_written_out.is_null() || num_remaining_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        if let Err(st) = iface.get_external_alloc_phys_addrs(va_space, duped_handle, offset, size) {
            return st.0;
        }
        let (page_size, total, to_write) =
            page_counts(mapping_page_size, size, phys_buf.is_null(), phys_buf_bytes);
        #[cfg(nv_rs_edu_guest)]
        let _ = mapping_type;
        #[cfg(not(nv_rs_edu_guest))]
        if to_write > 0 {
            let Some(_node) = NodeTryGuard::acquire() else {
                return nv_rs_core::uvm::status::BUSY_RETRY.0;
            };
            let vas_gpu_id = iface.vas_hw_info(va_space).map_or(0, |(gid, _, _, _)| gid);
            let duped = match duped_handle_checked(iface, duped_handle) {
                Ok(v) => v,
                Err(st) => return st.0,
            };
            if let Some((_, _, _, pin)) = duped {
                if let Some(backing) = crate::rmapi_node::lookup_memory(0, pin) {
                    if !external_range_fits(offset, size, backing.size) {
                        return NvStatus::INVALID_ARGUMENT.0;
                    }
                    if let Err(st) = nv_rs_core::uvm::mmu_v2::external_mapping_attributes(
                        mapping_type,
                        0,
                        backing.device_read_only,
                        backing.gpu_cacheable,
                    ) {
                        return st.0;
                    }
                    if let Err(st) = write_external_pages(
                        pin,
                        backing.is_video,
                        backing.address,
                        vas_gpu_id,
                        offset,
                        page_size,
                        to_write,
                        phys_buf,
                        |phys| phys,
                    ) {
                        return st.0;
                    }
                }
            }
        }
        *num_written_out = to_write;
        *num_remaining_out = total.saturating_sub(to_write);
        NvStatus::OK.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_channel_resource_ptes(
    va_space: u64,
    resource_descriptor: u64,
    offset: u64,
    size: u64,
    mapping_page_size: u64,
    pte_buf: *mut u64,
    pte_buf_bytes: u64,
    num_written_out: *mut u64,
    num_remaining_out: *mut u64,
) -> u32 {
    unsafe {
        if num_written_out.is_null() || num_remaining_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        if let Err(st) =
            iface_mut().get_channel_resource_ptes(va_space, resource_descriptor, offset, size)
        {
            return st.0;
        }
        let (page_size, total_ptes, to_write) =
            page_counts(mapping_page_size, size, pte_buf.is_null(), pte_buf_bytes);
        if to_write > 0 {
            use nv_rs_core::uvm::mmu_v2;
            use nv_rs_core::uvm::va_space::Protection;
            let Some(base) = resource_descriptor.checked_add(offset) else {
                return NvStatus::INVALID_ARGUMENT.0;
            };
            for i in 0..to_write {
                let Some(phys) = i.checked_mul(page_size).and_then(|d| base.checked_add(d)) else {
                    return NvStatus::INVALID_ARGUMENT.0;
                };
                let pte = mmu_v2::make_pte_4k(phys, true, Protection::ReadWriteAtomic, true);
                *pte_buf.add(i as usize) = pte;
            }
        }
        *num_written_out = to_write;
        *num_remaining_out = total_ptes.saturating_sub(to_write);
        NvStatus::OK.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_pma_alloc_pages(
    pma: u64,
    page_size: u64,
    out_pages: *mut u64,
    page_count: usize,
) -> u32 {
    unsafe {
        if out_pages.is_null() && page_count != 0 {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let pages = if page_count == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(out_pages, page_count)
        };
        let _guard = LockGuard::acquire();
        iface_mut().pma_alloc_pages(pma, page_size, pages).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_pma_pin_pages(
    pma: u64,
    pages_ptr: *const u64,
    page_count: usize,
    page_size: u64,
) -> u32 {
    unsafe {
        if pages_ptr.is_null() && page_count != 0 {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let pages = if page_count == 0 {
            &[]
        } else {
            slice::from_raw_parts(pages_ptr, page_count)
        };
        let _guard = LockGuard::acquire();
        iface_mut().pma_pin_pages(pma, pages, page_size).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_pma_free_pages(
    pma: u64,
    pages_ptr: *const u64,
    page_count: usize,
    page_size: u64,
) -> u32 {
    unsafe {
        if pages_ptr.is_null() && page_count != 0 {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let pages = if page_count == 0 {
            &[]
        } else {
            slice::from_raw_parts(pages_ptr, page_count)
        };
        let _guard = LockGuard::acquire();
        iface_mut().pma_free_pages(pma, pages, page_size).0
    }
}

// ============================================================================
// Confidential Computing CSL Engine (Hopper/Blackwell, 580.178.04 REA-derived)
// Pure `#![no_std]`, zero SIMD, zero heap, bounded stack <= 1024 B.
// Matches `_nv046779rm`, `_nv046784rm`, `_nv046783rm`, `_nv046781rm`, `_nv046780rm`,
// `_nv046785rm`, `_nv046852rm`, `_nv046826rm`, `_nv046829rm`, `_nv018785rm`,
// `_nv018782rm`, `_nv018786rm`, `_nv018787rm`, `_nv018788rm`, `_nv018789rm`,
// `_nv018790rm`, `_nv018792rm`, `_nv029333rm`, `_nv042420rm`, `_nv042419rm`.
// ============================================================================

const CSL_NV_OK: u32 = 0x00;
const CSL_NV_ERR_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const CSL_NV_ERR_INVALID_ARGUMENT: u32 = 0x1f;
const CSL_NV_ERR_INVALID_DATA: u32 = 0x25;
const CSL_MAX_CONTEXTS: usize = 16;
const CSL_KEY_RING_SLOTS: usize = 16;

/// SPDM 1.2 session lifecycle state for Hopper/Blackwell Confidential Computing.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum SpdmSessionState {
    Idle = 0,
    VersionNegotiated = 1,
    CapabilitiesExchanged = 2,
    AlgorithmsNegotiated = 3,
    KeyExchanged = 4,
    Active = 5,
    KeyRotationPending = 6,
    Terminated = 7,
}

#[derive(Clone, Copy)]
struct CslKeyRingEntry {
    key: [u8; 32],
    iv_mask: [u8; 12],
}

impl CslKeyRingEntry {
    const fn empty() -> Self {
        Self {
            key: [0u8; 32],
            iv_mask: [0u8; 12],
        }
    }
}

#[derive(Clone, Copy)]
struct CslContext {
    handle: u64,
    channel: u64,
    active: bool,
    /// `0` = 32-bit IV counter (AES-256-GCM / HMAC-SHA256), `1` = 64-bit IV counter (`_nv029333rm`).
    mode: u32,
    spdm_state: SpdmSessionState,
    key_epoch: u32,
    iv_epoch: u32,
    enc_key: [u8; 32],
    enc_iv: [u8; 12],
    enc_iv_mask: [u8; 12],
    dec_key: [u8; 32],
    dec_iv: [u8; 12],
    dec_iv_mask: [u8; 12],
    /// 32-byte signing nonce/counter (`ctx + 0x30..0x50` in `_nv018792rm`, first 24 bytes LE counter).
    sign_iv: [u8; 32],
    /// Stats (`ctx + 0xc0` in `_nv018788rm`).
    enc_msg_count: u64,
    dec_msg_count: u64,
    enc_bytes: u64,
    dec_bytes: u64,
    /// Most recent 16-byte AES-256-GCM authentication tag.
    last_tag: [u8; 16],
    /// 16-slot key-rotation ring buffer (`(param_5 & 0xf) * 0x2c` in `_nv018782rm`).
    key_ring_idx: u8,
    key_ring: [CslKeyRingEntry; CSL_KEY_RING_SLOTS],
}

impl CslContext {
    const fn empty() -> Self {
        Self {
            handle: 0,
            channel: 0,
            active: false,
            mode: 0,
            spdm_state: SpdmSessionState::Idle,
            key_epoch: 0,
            iv_epoch: 0,
            enc_key: [0u8; 32],
            enc_iv: [0u8; 12],
            enc_iv_mask: [0u8; 12],
            dec_key: [0u8; 32],
            dec_iv: [0u8; 12],
            dec_iv_mask: [0u8; 12],
            sign_iv: [0u8; 32],
            enc_msg_count: 0,
            dec_msg_count: 0,
            enc_bytes: 0,
            dec_bytes: 0,
            last_tag: [0u8; 16],
            key_ring_idx: 0,
            key_ring: [CslKeyRingEntry::empty(); CSL_KEY_RING_SLOTS],
        }
    }
}

/// Scratch buffer in `.bss` (guarded by `nv_rs_rm_api_lock()`) to keep every kernel
/// stack frame well below 1,024 bytes with zero SIMD and zero `memcpy`/`memset`.
struct CslCryptoScratch {
    aes_rk: [u32; 60],
    sha_w: [u32; 64],
    sha_block: [u8; 64],
    hmac_ipad: [u8; 64],
    hmac_opad: [u8; 64],
}

impl CslCryptoScratch {
    const fn new() -> Self {
        Self {
            aes_rk: [0u32; 60],
            sha_w: [0u32; 64],
            sha_block: [0u8; 64],
            hmac_ipad: [0u8; 64],
            hmac_opad: [0u8; 64],
        }
    }
}

static mut CSL_CONTEXTS: [CslContext; CSL_MAX_CONTEXTS] = [CslContext::empty(); CSL_MAX_CONTEXTS];
static mut CSL_NEXT_HANDLE: u64 = 0x4353_4c00_0000_0001; // "CSL\0..."
static mut CSL_SCRATCH: CslCryptoScratch = CslCryptoScratch::new();

// --- Pure `#![no_std]`, non-SIMD AES-256 (FIPS 197) + GHASH (NIST SP 800-38D) ---

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_RCON: [u32; 7] = [
    0x0100_0000,
    0x0200_0000,
    0x0400_0000,
    0x0800_0000,
    0x1000_0000,
    0x2000_0000,
    0x4000_0000,
];

#[inline(always)]
fn aes_sub_word(w: u32) -> u32 {
    ((AES_SBOX[((w >> 24) & 0xff) as usize] as u32) << 24)
        | ((AES_SBOX[((w >> 16) & 0xff) as usize] as u32) << 16)
        | ((AES_SBOX[((w >> 8) & 0xff) as usize] as u32) << 8)
        | (AES_SBOX[(w & 0xff) as usize] as u32)
}

#[inline(never)]
fn aes256_expand_key(key: &[u8; 32], rk: &mut [u32; 60]) {
    let mut i = 0usize;
    while i < 8 {
        rk[i] = u32::from_be_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
        i += 1;
    }
    while i < 60 {
        let mut temp = rk[i - 1];
        if (i % 8) == 0 {
            temp = aes_sub_word(temp.rotate_left(8)) ^ AES_RCON[(i / 8) - 1];
        } else if (i % 8) == 4 {
            temp = aes_sub_word(temp);
        }
        rk[i] = rk[i - 8] ^ temp;
        i += 1;
    }
}

#[inline(always)]
fn gf_xtime(a: u8) -> u8 {
    let hi = a & 0x80;
    let s = a << 1;
    if hi != 0 {
        s ^ 0x1b
    } else {
        s
    }
}

#[inline(never)]
fn aes256_encrypt_block(rk: &[u32; 60], input: &[u8; 16], output: &mut [u8; 16]) {
    let mut s = [0u8; 16];
    let mut i = 0usize;
    while i < 16 {
        s[i] = input[i];
        i += 1;
    }
    // Initial AddRoundKey
    let mut c = 0usize;
    while c < 4 {
        let w = rk[c].to_be_bytes();
        s[4 * c] ^= w[0];
        s[4 * c + 1] ^= w[1];
        s[4 * c + 2] ^= w[2];
        s[4 * c + 3] ^= w[3];
        c += 1;
    }

    let mut round = 1usize;
    while round <= 14 {
        // SubBytes
        let mut b = 0usize;
        while b < 16 {
            s[b] = AES_SBOX[s[b] as usize];
            b += 1;
        }
        // ShiftRows (column-major state)
        let t1 = s[1];
        s[1] = s[5];
        s[5] = s[9];
        s[9] = s[13];
        s[13] = t1;
        let t2 = s[2];
        let t6 = s[6];
        s[2] = s[10];
        s[6] = s[14];
        s[10] = t2;
        s[14] = t6;
        let t15 = s[15];
        s[15] = s[11];
        s[11] = s[7];
        s[7] = s[3];
        s[3] = t15;

        // MixColumns (rounds 1..=13)
        if round < 14 {
            let mut col = 0usize;
            while col < 4 {
                let idx = col * 4;
                let a0 = s[idx];
                let a1 = s[idx + 1];
                let a2 = s[idx + 2];
                let a3 = s[idx + 3];
                let t = a0 ^ a1 ^ a2 ^ a3;
                s[idx] ^= t ^ gf_xtime(a0 ^ a1);
                s[idx + 1] ^= t ^ gf_xtime(a1 ^ a2);
                s[idx + 2] ^= t ^ gf_xtime(a2 ^ a3);
                s[idx + 3] ^= t ^ gf_xtime(a3 ^ a0);
                col += 1;
            }
        }

        // AddRoundKey
        let mut col = 0usize;
        while col < 4 {
            let w = rk[round * 4 + col].to_be_bytes();
            s[4 * col] ^= w[0];
            s[4 * col + 1] ^= w[1];
            s[4 * col + 2] ^= w[2];
            s[4 * col + 3] ^= w[3];
            col += 1;
        }
        round += 1;
    }

    let mut k = 0usize;
    while k < 16 {
        output[k] = s[k];
        k += 1;
    }
}

/// GF(2^128) multiplication for NIST SP 800-38D GHASH (`R = 0xe1 || 0^120`).
#[inline(never)]
fn ghash_mul(x: &mut [u8; 16], h: &[u8; 16]) {
    let mut z_hi = 0u64;
    let mut z_lo = 0u64;
    let mut v_hi = u64::from_be_bytes([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]]);
    let mut v_lo = u64::from_be_bytes([h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]]);
    let mut byte_idx = 0usize;
    while byte_idx < 16 {
        let mut b = x[byte_idx];
        let mut bit = 0u8;
        while bit < 8 {
            if (b & 0x80) != 0 {
                z_hi ^= v_hi;
                z_lo ^= v_lo;
            }
            let lsb = v_lo & 1;
            v_lo = (v_lo >> 1) | ((v_hi & 1) << 63);
            v_hi >>= 1;
            if lsb != 0 {
                v_hi ^= 0xe100_0000_0000_0000;
            }
            b <<= 1;
            bit += 1;
        }
        byte_idx += 1;
    }
    let hi_b = z_hi.to_be_bytes();
    let lo_b = z_lo.to_be_bytes();
    let mut i = 0usize;
    while i < 8 {
        x[i] = hi_b[i];
        x[8 + i] = lo_b[i];
        i += 1;
    }
}

#[inline(never)]
fn ghash_update(acc: &mut [u8; 16], h: &[u8; 16], data: &[u8]) {
    let mut off = 0usize;
    while off < data.len() {
        let take = (data.len() - off).min(16);
        let mut i = 0usize;
        while i < take {
            acc[i] ^= data[off + i];
            i += 1;
        }
        ghash_mul(acc, h);
        off += 16;
    }
}

#[inline(never)]
unsafe fn ghash_update_ptr(acc: &mut [u8; 16], h: &[u8; 16], data: *const u8, len: usize) {
    unsafe {
        let mut off = 0usize;
        while off < len {
            let take = (len - off).min(16);
            let mut i = 0usize;
            while i < take {
                acc[i] ^= *data.add(off + i);
                i += 1;
            }
            ghash_mul(acc, h);
            off += 16;
        }
    }
}

/// Full NIST SP 800-38D AES-256-GCM encryption/decryption (12-byte IV, 16-byte tag),
/// matching `_nv042420rm` / `_nv042419rm` bit-for-bit.
///
/// Uses raw pointers so in-place (`input == output`) calls do not create aliasing
/// `&[u8]` / `&mut [u8]` references.
#[inline(never)]
unsafe fn aes256_gcm_crypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    input: *const u8,
    output: *mut u8,
    len: usize,
    encrypt: bool,
    tag_out: &mut [u8; 16],
) {
    unsafe {
        let scratch = &mut *ptr::addr_of_mut!(CSL_SCRATCH);
        aes256_expand_key(key, &mut scratch.aes_rk);

        let zero = [0u8; 16];
        let mut h = [0u8; 16];
        aes256_encrypt_block(&scratch.aes_rk, &zero, &mut h);

        let mut j0 = [0u8; 16];
        let mut i = 0usize;
        while i < 12 {
            j0[i] = nonce[i];
            i += 1;
        }
        j0[15] = 1;

        let mut ghash = [0u8; 16];
        ghash_update(&mut ghash, &h, aad);

        if !encrypt {
            ghash_update_ptr(&mut ghash, &h, input, len);
        }

        // GCTR starting at inc32(J0) = counter 2
        let mut ctr = j0;
        let mut ctr_val = 2u32;
        let mut off = 0usize;
        let mut ks = [0u8; 16];
        while off < len {
            let cb = ctr_val.to_be_bytes();
            ctr[12] = cb[0];
            ctr[13] = cb[1];
            ctr[14] = cb[2];
            ctr[15] = cb[3];
            aes256_encrypt_block(&scratch.aes_rk, &ctr, &mut ks);
            let take = (len - off).min(16);
            let mut j = 0usize;
            while j < take {
                *output.add(off + j) = *input.add(off + j) ^ ks[j];
                j += 1;
            }
            off += 16;
            ctr_val = ctr_val.wrapping_add(1);
        }

        if encrypt {
            ghash_update_ptr(&mut ghash, &h, output as *const u8, len);
        }

        // Final length block: len(AAD)*8 || len(C)*8 (64-bit big-endian each)
        let mut len_blk = [0u8; 16];
        let aad_bits = ((aad.len() as u64) * 8).to_be_bytes();
        let msg_bits = ((len as u64) * 8).to_be_bytes();
        let mut k = 0usize;
        while k < 8 {
            len_blk[k] = aad_bits[k];
            len_blk[8 + k] = msg_bits[k];
            k += 1;
        }
        ghash_update(&mut ghash, &h, &len_blk);

        let mut s_mask = [0u8; 16];
        aes256_encrypt_block(&scratch.aes_rk, &j0, &mut s_mask);
        let mut m = 0usize;
        while m < 16 {
            tag_out[m] = ghash[m] ^ s_mask[m];
            m += 1;
        }
    }
}

// --- Pure `#![no_std]`, non-SIMD SHA-256 & HMAC-SHA256 (FIPS 180-4 / 198-1) ---

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256State {
    h: [u32; 8],
    buf_len: usize,
    total_len: u64,
}

impl Sha256State {
    const fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf_len: 0,
            total_len: 0,
        }
    }

    #[inline(never)]
    fn compress(&mut self, block: &[u8; 64], w: &mut [u32; 64]) {
        let mut i = 0usize;
        while i < 16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
            i += 1;
        }
        while i < 64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
            i += 1;
        }
        let mut a = self.h[0];
        let mut b = self.h[1];
        let mut c = self.h[2];
        let mut d = self.h[3];
        let mut e = self.h[4];
        let mut f = self.h[5];
        let mut g = self.h[6];
        let mut h = self.h[7];
        let mut r = 0usize;
        while r < 64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[r])
                .wrapping_add(w[r]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
            r += 1;
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    #[inline(never)]
    fn update(&mut self, data: &[u8], blk: &mut [u8; 64], w: &mut [u32; 64]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut i = 0usize;
        while i < data.len() {
            blk[self.buf_len] = data[i];
            self.buf_len += 1;
            if self.buf_len == 64 {
                self.compress(blk, w);
                self.buf_len = 0;
            }
            i += 1;
        }
    }

    #[inline(never)]
    fn finalize(mut self, blk: &mut [u8; 64], w: &mut [u32; 64], out: &mut [u8; 32]) {
        let bit_len = self.total_len.wrapping_mul(8);
        blk[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            while self.buf_len < 64 {
                unsafe { ptr::write_volatile(&mut blk[self.buf_len], 0) };
                self.buf_len += 1;
            }
            self.compress(blk, w);
            self.buf_len = 0;
        }
        while self.buf_len < 56 {
            unsafe { ptr::write_volatile(&mut blk[self.buf_len], 0) };
            self.buf_len += 1;
        }
        let lb = bit_len.to_be_bytes();
        let mut j = 0usize;
        while j < 8 {
            blk[56 + j] = lb[j];
            j += 1;
        }
        self.compress(blk, w);
        let mut i = 0usize;
        while i < 8 {
            let hb = self.h[i].to_be_bytes();
            out[4 * i] = hb[0];
            out[4 * i + 1] = hb[1];
            out[4 * i + 2] = hb[2];
            out[4 * i + 3] = hb[3];
            i += 1;
        }
    }
}

/// Computes HMAC-SHA256(key[32], msg1 || msg2) matching `_nv018792rm` (`_nv042553rm`..`_nv042551rm`).
#[inline(never)]
unsafe fn hmac_sha256_two(key: &[u8; 32], msg1: &[u8], msg2: &[u8], out: &mut [u8; 32]) {
    unsafe {
        let scratch = &mut *ptr::addr_of_mut!(CSL_SCRATCH);
        let mut i = 0usize;
        while i < 64 {
            let kb = if i < 32 { key[i] } else { 0 };
            scratch.hmac_ipad[i] = kb ^ 0x36;
            scratch.hmac_opad[i] = kb ^ 0x5c;
            i += 1;
        }
        let mut inner = Sha256State::new();
        inner.update(
            &scratch.hmac_ipad,
            &mut scratch.sha_block,
            &mut scratch.sha_w,
        );
        inner.update(msg1, &mut scratch.sha_block, &mut scratch.sha_w);
        inner.update(msg2, &mut scratch.sha_block, &mut scratch.sha_w);
        let mut inner_hash = [0u8; 32];
        inner.finalize(&mut scratch.sha_block, &mut scratch.sha_w, &mut inner_hash);

        let mut outer = Sha256State::new();
        outer.update(
            &scratch.hmac_opad,
            &mut scratch.sha_block,
            &mut scratch.sha_w,
        );
        outer.update(&inner_hash, &mut scratch.sha_block, &mut scratch.sha_w);
        outer.finalize(&mut scratch.sha_block, &mut scratch.sha_w, out);
    }
}

#[inline(never)]
unsafe fn csl_derive_material(channel: u64, epoch: u32, label: u8, out: &mut [u8; 32]) {
    unsafe {
        let scratch = &mut *ptr::addr_of_mut!(CSL_SCRATCH);
        let mut seed = [0u8; 16];
        let ch_b = channel.to_le_bytes();
        let ep_b = epoch.to_le_bytes();
        let mut i = 0usize;
        while i < 8 {
            seed[i] = ch_b[i];
            i += 1;
        }
        seed[8] = ep_b[0];
        seed[9] = ep_b[1];
        seed[10] = ep_b[2];
        seed[11] = ep_b[3];
        seed[12] = label;
        seed[13] = 0x53; // 'S'
        seed[14] = 0x50; // 'P'
        seed[15] = 0x44; // 'D'
        let mut st = Sha256State::new();
        st.update(&seed, &mut scratch.sha_block, &mut scratch.sha_w);
        st.finalize(&mut scratch.sha_block, &mut scratch.sha_w, out);
    }
}

#[inline(always)]
fn csl_iv_counter_and_max(mode: u32, iv: &[u8; 12]) -> (u64, u64) {
    if mode == 0 {
        let cur = u32::from_le_bytes([iv[0], iv[1], iv[2], iv[3]]) as u64;
        (cur, 0xffff_ffffu64)
    } else if mode == 1 {
        let cur = u64::from_le_bytes([iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7]]);
        (cur, u64::MAX)
    } else {
        (0, 0)
    }
}

/// Exact `_nv018786rm` IV increment with overflow protection.
#[inline(always)]
fn csl_increment_iv_raw(mode: u32, iv: &mut [u8; 12], increment: u64) -> Result<u64, u32> {
    if mode == 0 {
        if increment > 0xffff_ffff {
            return Err(CSL_NV_ERR_INVALID_ARGUMENT);
        }
        let cur = u32::from_le_bytes([iv[0], iv[1], iv[2], iv[3]]) as u64;
        if cur > 0xffff_ffffu64 - increment {
            return Err(CSL_NV_ERR_INSUFFICIENT_RESOURCES);
        }
        let next = (cur + increment) as u32;
        let b = next.to_le_bytes();
        iv[0] = b[0];
        iv[1] = b[1];
        iv[2] = b[2];
        iv[3] = b[3];
        Ok(next as u64)
    } else if mode == 1 {
        let cur = u64::from_le_bytes([iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7]]);
        if cur > u64::MAX - increment {
            return Err(CSL_NV_ERR_INSUFFICIENT_RESOURCES);
        }
        let next = cur + increment;
        let b = next.to_le_bytes();
        let mut i = 0usize;
        while i < 8 {
            iv[i] = b[i];
            i += 1;
        }
        Ok(next)
    } else {
        Ok(0)
    }
}

#[inline(never)]
unsafe fn csl_find_mut(handle: u64) -> Option<&'static mut CslContext> {
    unsafe {
        if handle == 0 {
            return None;
        }
        let table = &mut *ptr::addr_of_mut!(CSL_CONTEXTS);
        let mut i = 0usize;
        while i < CSL_MAX_CONTEXTS {
            if table[i].active && table[i].handle == handle {
                return Some(&mut table[i]);
            }
            i += 1;
        }
        None
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_init_context(
    channel: u64,
    csl_ctx_out: *mut u64,
) -> u32 {
    unsafe {
        if channel == 0 || csl_ctx_out.is_null() {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        let _guard = LockGuard::acquire();
        let table = &mut *ptr::addr_of_mut!(CSL_CONTEXTS);
        let mut slot = None;
        let mut i = 0usize;
        while i < CSL_MAX_CONTEXTS {
            if !table[i].active {
                slot = Some(i);
                break;
            }
            i += 1;
        }
        let Some(idx) = slot else {
            return CSL_NV_ERR_INSUFFICIENT_RESOURCES;
        };
        let handle = *ptr::addr_of!(CSL_NEXT_HANDLE);
        *ptr::addr_of_mut!(CSL_NEXT_HANDLE) = handle.wrapping_add(1).max(1);

        let ctx = &mut table[idx];
        ctx.handle = handle;
        ctx.channel = channel;
        ctx.active = true;
        ctx.mode = 0;
        ctx.spdm_state = SpdmSessionState::Active;
        ctx.key_epoch = 1;
        ctx.iv_epoch = 1;
        ctx.enc_msg_count = 0;
        ctx.dec_msg_count = 0;
        ctx.enc_bytes = 0;
        ctx.dec_bytes = 0;
        ctx.key_ring_idx = 0;

        let mut enc_k = [0u8; 32];
        let mut dec_k = [0u8; 32];
        let mut iv_mat = [0u8; 32];
        csl_derive_material(channel, 1, 0x01, &mut enc_k);
        csl_derive_material(channel, 1, 0x02, &mut dec_k);
        csl_derive_material(channel, 1, 0x03, &mut iv_mat);

        let mut j = 0usize;
        while j < 32 {
            ctx.enc_key[j] = enc_k[j];
            ctx.dec_key[j] = dec_k[j];
            ctx.sign_iv[j] = 0;
            j += 1;
        }
        let mut m = 0usize;
        while m < 12 {
            ctx.enc_iv[m] = 0;
            ctx.dec_iv[m] = 0;
            ctx.enc_iv_mask[m] = iv_mat[m];
            ctx.dec_iv_mask[m] = iv_mat[12 + m];
            m += 1;
        }
        *csl_ctx_out = handle;
        CSL_NV_OK
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_deinit_csl_context(csl_ctx: u64) -> u32 {
    unsafe {
        if csl_ctx == 0 {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        let _guard = LockGuard::acquire();
        let Some(ctx) = csl_find_mut(csl_ctx) else {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        };
        let mut i = 0usize;
        while i < 32 {
            ctx.enc_key[i] = 0;
            ctx.dec_key[i] = 0;
            ctx.sign_iv[i] = 0;
            i += 1;
        }
        let mut j = 0usize;
        while j < 12 {
            ctx.enc_iv[j] = 0;
            ctx.dec_iv[j] = 0;
            ctx.enc_iv_mask[j] = 0;
            ctx.dec_iv_mask[j] = 0;
            j += 1;
        }
        ctx.spdm_state = SpdmSessionState::Terminated;
        ctx.active = false;
        ctx.handle = 0;
        CSL_NV_OK
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_rotate_key(
    ctx_handles: *const u64,
    count: usize,
) -> u32 {
    unsafe {
        if ctx_handles.is_null() || count == 0 {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        let handles = slice::from_raw_parts(ctx_handles, count);
        let _guard = LockGuard::acquire();
        // Validate all handles first (matching `_nv046784rm` pre-loop null/validity check).
        let mut i = 0usize;
        while i < handles.len() {
            if csl_find_mut(handles[i]).is_none() {
                return CSL_NV_ERR_INVALID_ARGUMENT;
            }
            i += 1;
        }
        // Rotate in batches of up to 0x40 (64) matching `_nv046784rm`.
        let mut idx = 0usize;
        while idx < handles.len() {
            if let Some(ctx) = csl_find_mut(handles[idx]) {
                ctx.spdm_state = SpdmSessionState::KeyRotationPending;
                // Archive prior decrypt key + IV mask into 16-slot ring (`param_5 & 0xf` in `_nv018782rm`).
                let slot = (ctx.key_ring_idx as usize) & (CSL_KEY_RING_SLOTS - 1);
                let mut k = 0usize;
                while k < 32 {
                    ctx.key_ring[slot].key[k] = ctx.dec_key[k];
                    k += 1;
                }
                let mut m = 0usize;
                while m < 12 {
                    ctx.key_ring[slot].iv_mask[m] = ctx.dec_iv_mask[m];
                    m += 1;
                }
                ctx.key_ring_idx = ctx.key_ring_idx.wrapping_add(1);
                ctx.key_epoch = ctx.key_epoch.wrapping_add(1);
                let mut enc_k = [0u8; 32];
                let mut dec_k = [0u8; 32];
                let mut iv_mat = [0u8; 32];
                csl_derive_material(ctx.channel, ctx.key_epoch, 0x01, &mut enc_k);
                csl_derive_material(ctx.channel, ctx.key_epoch, 0x02, &mut dec_k);
                csl_derive_material(ctx.channel, ctx.key_epoch, 0x03, &mut iv_mat);
                let mut j = 0usize;
                while j < 32 {
                    ctx.enc_key[j] = enc_k[j];
                    ctx.dec_key[j] = dec_k[j];
                    ctx.sign_iv[j] = 0;
                    j += 1;
                }
                let mut n = 0usize;
                while n < 12 {
                    ctx.enc_iv[n] = 0;
                    ctx.dec_iv[n] = 0;
                    ctx.enc_iv_mask[n] = iv_mat[n];
                    ctx.dec_iv_mask[n] = iv_mat[12 + n];
                    n += 1;
                }
                ctx.spdm_state = SpdmSessionState::Active;
            }
            idx += 1;
        }
        CSL_NV_OK
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_rotate_iv(csl_ctx: u64) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        let Some(ctx) = csl_find_mut(csl_ctx) else {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        };
        if ctx.mode != 0 {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        ctx.iv_epoch = ctx.iv_epoch.wrapping_add(1);
        let mut iv_mat = [0u8; 32];
        csl_derive_material(ctx.channel, ctx.key_epoch ^ ctx.iv_epoch, 0x04, &mut iv_mat);
        let mut i = 0usize;
        while i < 12 {
            ctx.enc_iv[i] = 0;
            ctx.dec_iv[i] = 0;
            ctx.enc_iv_mask[i] = iv_mat[i];
            ctx.dec_iv_mask[i] = iv_mat[12 + i];
            i += 1;
        }
        CSL_NV_OK
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_increment_iv(
    csl_ctx: u64,
    increment: u64,
    new_iv_out: *mut u64,
) -> u32 {
    unsafe {
        if new_iv_out.is_null() {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        let _guard = LockGuard::acquire();
        let Some(ctx) = csl_find_mut(csl_ctx) else {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        };
        match csl_increment_iv_raw(ctx.mode, &mut ctx.enc_iv, increment) {
            Ok(v) => {
                *new_iv_out = v;
                CSL_NV_OK
            }
            Err(st) => st,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_query_message_pool(
    csl_ctx: u64,
    remaining_out: *mut u64,
) -> u32 {
    unsafe {
        if remaining_out.is_null() {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        let _guard = LockGuard::acquire();
        let Some(ctx) = csl_find_mut(csl_ctx) else {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        };
        let (cur, max) = csl_iv_counter_and_max(ctx.mode, &ctx.enc_iv);
        *remaining_out = max.saturating_sub(cur);
        CSL_NV_OK
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_log_encryption(csl_ctx: u64, buffer_size: u32) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        let Some(ctx) = csl_find_mut(csl_ctx) else {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        };
        let (cur, max) = csl_iv_counter_and_max(ctx.mode, &ctx.enc_iv);
        if cur == max {
            return CSL_NV_ERR_INSUFFICIENT_RESOURCES;
        }
        ctx.enc_msg_count = ctx.enc_msg_count.wrapping_add(1);
        ctx.enc_bytes = ctx.enc_bytes.wrapping_add(buffer_size as u64);
        CSL_NV_OK
    }
}

#[inline]
fn csl_derive_nonce(iv: &[u8; 12], mask: &[u8; 12]) -> [u8; 12] {
    [
        iv[0] ^ mask[0],
        iv[1] ^ mask[1],
        iv[2] ^ mask[2],
        iv[3] ^ mask[3],
        iv[4] ^ mask[4],
        iv[5] ^ mask[5],
        iv[6] ^ mask[6],
        iv[7] ^ mask[7],
        iv[8] ^ mask[8],
        iv[9] ^ mask[9],
        iv[10] ^ mask[10],
        iv[11] ^ mask[11],
    ]
}

unsafe fn csl_crypt(
    csl_ctx: u64,
    input: *const u8,
    output: *mut u8,
    len: usize,
    encrypt: bool,
) -> u32 {
    unsafe {
        if input.is_null() || output.is_null() || len == 0 {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        let _guard = LockGuard::acquire();
        let Some(ctx) = csl_find_mut(csl_ctx) else {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        };
        let (key, iv, iv_mask, msg_count, byte_count) = if encrypt {
            (
                &ctx.enc_key,
                &mut ctx.enc_iv,
                &ctx.enc_iv_mask,
                &mut ctx.enc_msg_count,
                &mut ctx.enc_bytes,
            )
        } else {
            (
                &ctx.dec_key,
                &mut ctx.dec_iv,
                &ctx.dec_iv_mask,
                &mut ctx.dec_msg_count,
                &mut ctx.dec_bytes,
            )
        };
        if csl_increment_iv_raw(ctx.mode, iv, 1).is_err() {
            return CSL_NV_ERR_INSUFFICIENT_RESOURCES;
        }
        let nonce = csl_derive_nonce(iv, iv_mask);
        let mut tag = [0u8; 16];
        aes256_gcm_crypt(key, &nonce, &[], input, output, len, encrypt, &mut tag);
        nv_rs_core::le::idx::copy(&mut ctx.last_tag, &tag);
        *msg_count = msg_count.wrapping_add(1);
        *byte_count = byte_count.wrapping_add(len as u64);
        CSL_NV_OK
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_encrypt(
    csl_ctx: u64,
    input: *const u8,
    output: *mut u8,
    len: usize,
) -> u32 {
    unsafe { csl_crypt(csl_ctx, input, output, len, true) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_decrypt(
    csl_ctx: u64,
    input: *const u8,
    output: *mut u8,
    len: usize,
) -> u32 {
    unsafe { csl_crypt(csl_ctx, input, output, len, false) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_get_p2p_caps(
    dev_a: u64,
    dev_b: u64,
    out_caps: *mut UvmGpuP2PCapsParams,
) -> u32 {
    unsafe {
        if out_caps.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let _guard = LockGuard::acquire();
        let iface = iface_mut();
        let (peer_a, peer_b, nvlink_links, pcie_ok) =
            match (iface.device_hw_ids(dev_a), iface.device_hw_ids(dev_b)) {
                (Some((g_a, _)), Some((g_b, _))) if g_a != 0 && g_b != 0 && g_a != g_b => {
                    let nvl_ab = crate::rmapi_node::nvlink_link_count(g_a, g_b);
                    let nvl_ba = crate::rmapi_node::nvlink_link_count(g_b, g_a);
                    let nvl = if nvl_ab > 0 && nvl_ba > 0 {
                        nvl_ab.min(nvl_ba)
                    } else {
                        0
                    };
                    let ok = crate::rmapi_node::pcie_p2p_allowed(g_a, g_b);
                    match crate::rmapi_node::p2p_peer_ids(g_a, g_b) {
                        Some((pa, pb)) => (u32::from(pa), u32::from(pb), nvl, ok),
                        None => (INVALID_PEER_ID, INVALID_PEER_ID, nvl, ok),
                    }
                }
                _ => (INVALID_PEER_ID, INVALID_PEER_ID, 0, false),
            };
        let link = PeerLink {
            link_type: if nvlink_links > 0 {
                UvmLinkType::NvLink2
            } else if pcie_ok {
                UvmLinkType::Pcie
            } else {
                UvmLinkType::None
            },
            peer_id_a_to_b: peer_a,
            peer_id_b_to_a: peer_b,
            egm_peer_id_a_to_b: INVALID_PEER_ID,
            egm_peer_id_b_to_a: INVALID_PEER_ID,
            optimal_write_ce_a: 0,
            optimal_write_ce_b: 0,
            total_line_rate_mbps: if nvlink_links > 0 {
                nvlink_links * 25_781
            } else {
                16_000
            },
            bar1_dma_addr: [0; 2],
            bar1_dma_size: [0; 2],
        };
        match iface.get_p2p_caps(dev_a, dev_b, link) {
            Ok(caps) => {
                *out_caps = caps;
                NvStatus::OK.0
            }
            Err(st) => st.0,
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_csl_sign(
    csl_ctx: u64,
    input: *const u8,
    len: usize,
    auth_tag_out: *mut [u8; 16],
) -> u32 {
    unsafe {
        if auth_tag_out.is_null() || input.is_null() || len == 0 {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        let inp = slice::from_raw_parts(input, len);
        let _guard = LockGuard::acquire();
        let Some(ctx) = csl_find_mut(csl_ctx) else {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        };
        if ctx.mode != 0 {
            return CSL_NV_ERR_INVALID_ARGUMENT;
        }
        // Exact `_nv018792rm` 24-byte LE counter check & increment (`ctx + 0x30..0x48`).
        let mut all_ff = true;
        let mut i = 0usize;
        while i < 24 {
            if ctx.sign_iv[i] != 0xff {
                all_ff = false;
                break;
            }
            i += 1;
        }
        if all_ff {
            return CSL_NV_ERR_INSUFFICIENT_RESOURCES;
        }
        let mut carry = 1u8;
        let mut j = 0usize;
        while j < 24 {
            let (v, ovf) = ctx.sign_iv[j].overflowing_add(carry);
            ctx.sign_iv[j] = v;
            carry = if ovf { 1 } else { 0 };
            j += 1;
        }
        let mut mac = [0u8; 32];
        hmac_sha256_two(&ctx.dec_key, inp, &ctx.sign_iv, &mut mac);
        let out = &mut *auth_tag_out;
        let mut k = 0usize;
        while k < 16 {
            out[k] = mac[k];
            k += 1;
        }
        let _ = CSL_NV_ERR_INVALID_DATA;
        CSL_NV_OK
    }
}

// ---- R620 nvUvmInterface* extensions (5 new symbols) ----

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_access_bits_buf_alloc(
    device: u64,
    handle_out: *mut u64,
    dirty_out: *mut u8,
    granularity_out: *mut u32,
    enabled_mask_out: *mut u64,
) -> u32 {
    unsafe {
        if handle_out.is_null() {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let (h, gpu_id_opt) = {
            let _guard = LockGuard::acquire();
            let iface = iface_mut();
            let h = match iface.access_bits_buf_alloc(device) {
                Ok(h) => h,
                Err(st) => return st.0,
            };
            let gpu_id_opt = iface.device_hw_ids(device).map(|(id, _)| id);
            *handle_out = h;
            if !dirty_out.is_null() || !granularity_out.is_null() || !enabled_mask_out.is_null() {
                let mut dirty = false;
                let mut gran = 0u32;
                if !enabled_mask_out.is_null() {
                    let mask_ref = &mut *(enabled_mask_out
                        as *mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]);
                    let _ = iface.access_bits_buf_get_info(
                        device,
                        h,
                        &mut dirty,
                        &mut gran,
                        mask_ref,
                    );
                }
                if !dirty_out.is_null() {
                    *dirty_out = u8::from(dirty);
                }
                if !granularity_out.is_null() {
                    *granularity_out = gran;
                }
            }
            (h, gpu_id_opt)
        };
        // LockGuard dropped before acquiring nv_rs_rmapi_node_lock inside gsp_bringup.
        if let Some(gpu_id) = gpu_id_opt {
            if crate::gsp_bringup::has_session_for(gpu_id) {
                let mut dirty = false;
                let mut gran = 0u32;
                let mask_opt = if enabled_mask_out.is_null() {
                    None
                } else {
                    Some(
                        &mut *(enabled_mask_out
                            as *mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]),
                    )
                };
                match crate::gsp_bringup::access_bits_buf_alloc(
                    gpu_id,
                    h as u32,
                    Some(&mut dirty),
                    Some(&mut gran),
                    mask_opt,
                ) {
                    Ok(session_gen) => {
                        let published = {
                            let _guard = LockGuard::acquire();
                            iface_mut().access_bits_buf_set_gsp_backed(device, h, session_gen)
                        };
                        if !published {
                            let st = crate::gsp_bringup::access_bits_buf_free_for_session(
                                gpu_id, session_gen, h as u32, true,
                            );
                            schedule_retirement_retry(st != NvStatus::OK);
                            *handle_out = 0;
                            return status::INVALID_STATE.0;
                        }
                        if !dirty_out.is_null() {
                            *dirty_out = u8::from(dirty);
                        }
                        if !granularity_out.is_null() {
                            *granularity_out = gran;
                        }
                    }
                    Err(st) => {
                        let _guard = LockGuard::acquire();
                        let _ = iface_mut().access_bits_buf_free(device, h);
                        *handle_out = 0;
                        return st.0;
                    }
                }
            }
        }
        NvStatus::OK.0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_access_bits_buf_free(device: u64, handle: u64) -> u32 {
    unsafe {
        let gsp_owner = {
            let _guard = LockGuard::acquire();
            let iface = iface_mut();
            let chk = iface.access_bits_buf_has_slot(device, handle);
            if chk != NvStatus::OK {
                return chk.0;
            }
            iface.access_bits_buf_gsp_owner(device, handle)
        };
        if let Some((gpu_id, generation)) = gsp_owner {
            let st = crate::gsp_bringup::access_bits_buf_free_for_session(
                gpu_id, generation, handle as u32, false,
            );
            if st != NvStatus::OK {
                return st.0;
            }
        }
        let _guard = LockGuard::acquire();
        iface_mut().access_bits_buf_free(device, handle).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_access_bits_buf_dump(
    device: u64,
    handle: u64,
    mode: u32,
    current_bits_out: *mut u64,
    count_out: *mut u32,
) -> u32 {
    unsafe {
        let out_opt = if current_bits_out.is_null() {
            None
        } else {
            Some(
                &mut *(current_bits_out
                    as *mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]),
            )
        };
        let gpu_id_opt = {
            let _guard = LockGuard::acquire();
            let iface = iface_mut();
            if handle == 0
                || mode > nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_DUMP_MODE_CURRENT
            {
                return NvStatus::INVALID_ARGUMENT.0;
            }
            let chk = iface.access_bits_buf_has_slot(device, handle);
            if chk != NvStatus::OK {
                return chk.0;
            }
            let gsp_backed = iface.access_bits_buf_is_gsp_backed(device, handle);
            let gpu_id_opt = iface.device_hw_ids(device).map(|(id, _)| id);
            if gsp_backed {
                if let Some(gpu_id) = gpu_id_opt {
                    if crate::gsp_bringup::has_session_for(gpu_id) {
                        Some(gpu_id)
                    } else {
                        return NvStatus::NOT_SUPPORTED.0;
                    }
                } else {
                    return NvStatus::NOT_SUPPORTED.0;
                }
            } else {
                match iface.access_bits_buf_dump(device, handle, mode, out_opt) {
                    Ok(n) => {
                        if !count_out.is_null() {
                            *count_out = n;
                        }
                        return NvStatus::OK.0;
                    }
                    Err(st) => return st.0,
                }
            }
        };
        if let Some(gpu_id) = gpu_id_opt {
            match crate::gsp_bringup::access_bits_buf_dump(gpu_id, handle as u32, mode, out_opt) {
                Ok(n) => {
                    if !count_out.is_null() {
                        *count_out = n;
                    }
                    NvStatus::OK.0
                }
                Err(st) => st.0,
            }
        } else {
            NvStatus::NOT_SUPPORTED.0
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_access_bits_buf_push_hw_word(
    device: u64,
    handle: u64,
    word_idx: u32,
    bits: u64,
) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut()
            .access_bits_buf_set_live_word(device, handle, word_idx as usize, bits)
            .0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_register_uvm_events(cookie: usize) -> u32 {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().register_uvm_events(cookie).0
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_iface_deregister_uvm_events() {
    unsafe {
        let _guard = LockGuard::acquire();
        iface_mut().deregister_uvm_events();
    }
}

#[cfg(test)]
#[test]
fn pma_bulk_free_preserves_split_capacity_under_memory_pressure() {
    use crate::kernel_vec::test_oom::FailAfterGuard;

    const GIB: u64 = 1 << 30;
    const PAGE: u64 = 64 << 10;
    let mut registry = new_iface_registry();
    let uuid = [1; 16];
    registry.add_probed_gpu(UvmGpuDescriptor::tesla_v100(uuid, 0x1db1 << 16, 16 * GIB)).unwrap();
    registry.set_gpu_pma_base(&uuid, 8 * GIB);
    let (session, _) = registry.session_create().unwrap();
    let device = registry.device_create(session, &uuid).unwrap();
    let mut pages = std::vec![u64::MAX; (8 * GIB / PAGE) as usize];
    for succeed_count in 0..2 {
        let _oom = FailAfterGuard::fail_after(succeed_count);
        assert_eq!(registry.pma_alloc_pages(device, PAGE, &mut pages), NV_ERR_INSUFFICIENT_RESOURCES);
        assert!(pages.iter().all(|&page| page == u64::MAX));
    }
    assert_eq!(registry.pma_alloc_pages(device, PAGE, &mut pages), NvStatus::OK);
    assert_eq!(pages[0], 8 * GIB);

    let odd_pages: std::vec::Vec<_> = pages.iter().copied().skip(1).step_by(2).collect();
    {
        let _oom = FailAfterGuard::fail_after(0);
        assert_eq!(registry.pma_free_pages(device, &odd_pages, PAGE), NvStatus::OK);
        let mut page = [0];
        assert_eq!(registry.pma_alloc_pages(device, 2 * PAGE, &mut page), NV_ERR_INSUFFICIENT_RESOURCES);
        assert_eq!(registry.pma_alloc_pages(device, PAGE, &mut page), NvStatus::OK);
        assert_eq!(page[0], odd_pages[0]);
        pages.reverse();
        assert_eq!(registry.pma_free_pages(device, &pages, PAGE), NvStatus::OK);
    }
    let mut whole = [0];
    assert_eq!(registry.pma_alloc_pages(device, 8 * GIB, &mut whole), NvStatus::OK);
    assert_eq!(whole[0], 8 * GIB);
    assert_eq!(registry.pma_free_pages(device, &whole, 8 * GIB), NvStatus::OK);
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
mod gsp_root_recovery_tests {
    use super::*;
    use core::cell::Cell;

    #[test]
    fn published_set_with_no_reply_requires_recovery() {
        use crate::rmapi_node::PageDirectoryUpdate;

        let previous = PageDir { address: 0x1234_5000, entries: 4, sysmem: true };
        let firmware_rejection = status::INVALID_STATE;
        for (reply, expected, needs_recovery) in [
            (Err((-110, true)), status::INVALID_STATE, true),
            (Err((-110, false)), status::INVALID_STATE, false),
            (Ok(firmware_rejection.0), firmware_rejection, false),
        ] {
            let (status, recovery) = GspRootRecovery::after_set(
                PageDirectoryUpdate::from_gsp(reply),
                Some(previous),
                || panic!("failed SET cannot invalidate a committed root"),
            );
            assert_eq!(status, expected);
            assert_eq!(recovery.is_some(), needs_recovery);
            if needs_recovery {
                assert!(matches!(recovery, Some(GspRootRecovery::Revoke(Some(dir))) if dir == previous));
            }
        }
    }

    #[test]
    fn backing_recovery_requeues_failed_passes_until_invalidation_confirms() {
        let mut recovery = GspRootRecovery::Revoke(None);
        let retries = Cell::new(0);
        let schedule = || retries.set(retries.get() + 1);
        for expected in 1..=2 {
            assert_eq!(
                retry_backing_recovery(
                    || recovery.retry(|_| Err(status::TIMEOUT), || panic!("revoke unconfirmed")),
                    schedule,
                ),
                Err(status::TIMEOUT),
            );
            assert_eq!(retries.get(), expected);
        }
        assert_eq!(retry_backing_recovery(|| recovery.retry(|_| Ok(()), || Ok(())), schedule), Ok(()));
        assert_eq!(retries.get(), 2);
    }

    #[test]
    fn worker_gsp_root_recovery_resumes_and_wraps_after_two_attempts() {
        let _pool = crate::rmapi_node::lock_test_engine_pool();
        let _guard = unsafe { LockGuard::acquire() };
        let base = u64::MAX - 5;
        let root = UvmPageDirectoryRoot { phys: 0x1000, vidmem: true };
        let was_pending = HAS_PENDING_BACKINGS.load(Ordering::Relaxed);
        for offset in [4, 1, 5, 2, 3] {
            let id = base + offset;
            PageDirectoryBacking::pin(id, id, u32::MAX, root).unwrap();
            PageDirectoryBacking::defer_gsp_recovery(id, root, GspRootRecovery::Invalidate);
        }
        let previous = unsafe { ptr::replace(ptr::addr_of_mut!(GSP_ROOT_RECOVERY_CURSOR), base + 3) };
        for (cursor, remaining) in [(5, &[1, 2, 3][..]), (2, &[3][..]), (3, &[][..])] {
            retry_gsp_root_recovery_batch();
            assert_eq!(unsafe { *ptr::addr_of!(GSP_ROOT_RECOVERY_CURSOR) }, base + cursor);
            let backings = unsafe { &*ptr::addr_of!(ROOT_BACKINGS) };
            for b in backings.iter().filter(|b| b.rm_space_id > base) {
                assert_eq!(b.gsp_recovery.is_some(), remaining.contains(&(b.rm_space_id - base)));
            }
        }
        unsafe {
            *ptr::addr_of_mut!(GSP_ROOT_RECOVERY_CURSOR) = previous;
            let backings = &mut *ptr::addr_of_mut!(ROOT_BACKINGS);
            backings.retain_unordered(|b| b.rm_space_id <= base);
            if backings.is_empty() {
                backings.clear_and_free();
            }
        }
        HAS_PENDING_BACKINGS.store(was_pending, Ordering::Relaxed);
    }

    #[test]
    fn gsp_set_timeout_revokes_candidate_and_restores_previous_before_invalidation() {
        let previous = PageDir { address: 0x1234_5000, entries: 4, sysmem: true };
        let registered = Cell::new(Some(PageDir { address: 0x6789_0000, entries: 4, sysmem: false }));
        let mut recovery = GspRootRecovery::Revoke(Some(previous));
        assert_eq!(
            recovery.retry(
                |next| {
                    assert!(next.is_none() || registered.get().is_none());
                    registered.set(next);
                    Ok(())
                },
                || {
                    assert_eq!(registered.get(), Some(previous));
                    Ok(())
                },
            ),
            Ok(()),
        );
    }

    #[test]
    fn gsp_set_timeout_revokes_candidate_when_no_previous_root() {
        let registered = Cell::new(Some(PageDir { address: 0x6789_0000, entries: 4, sysmem: false }));
        let mut recovery = GspRootRecovery::Revoke(None);
        assert_eq!(
            recovery.retry(
                |next| {
                    assert_eq!(next, None);
                    registered.set(next);
                    Ok(())
                },
                || {
                    assert_eq!(registered.get(), None);
                    Ok(())
                },
            ),
            Ok(()),
        );
    }

    #[test]
    fn gsp_root_reclaim_retries_unconfirmed_revoke_restore_and_invalidation() {
        let previous = PageDir { address: 0x1234_5000, entries: 4, sysmem: true };
        let mut recovery = GspRootRecovery::Revoke(Some(previous));
        assert_eq!(
            recovery.retry(|_| Err(status::TIMEOUT), || panic!("revoke unconfirmed")),
            Err(status::TIMEOUT),
        );
        let mut writes = std::vec::Vec::new();
        assert_eq!(
            recovery.retry(
                |next| {
                    writes.push(next);
                    if next.is_some() { Err(status::TIMEOUT) } else { Ok(()) }
                },
                || panic!("restore unconfirmed"),
            ),
            Err(status::TIMEOUT),
        );
        assert_eq!(
            recovery.retry(
                |next| {
                    writes.push(next);
                    Ok(())
                },
                || Err(status::TIMEOUT),
            ),
            Err(status::TIMEOUT),
        );
        assert_eq!(writes, [None, Some(previous), None, Some(previous)]);
        assert_eq!(recovery.retry(|_| panic!("only invalidation remains"), || Ok(())), Ok(()));
    }

    #[test]
    fn csl_derive_nonce_xors_all_twelve_bytes() {
        let iv = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x32, 0x54, 0x76];
        let mask = [0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0x0f, 0x2d, 0x4b, 0x69];
        assert_eq!(
            csl_derive_nonce(&iv, &mask),
            [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x1f, 0x1f, 0x1f, 0x1f]
        );
    }
}
