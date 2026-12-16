//! FFI of the RM API control node and the per-GPU device nodes
//! (`kernel-open/nvidia/rmapi_node.c`).
//!
//! The C side owns the character devices, copies user memory and serializes node access
//! with one mutex, which stands in for the original's RM API lock. No user pointer is
//! dereferenced here. The state is a single `ControlNode` in storage the C side allocates.
//! Memory objects reach the kernel's page allocator through `memory_os::KernelOs`; nothing
//! on these paths touches a device.
/// The operating-system side of memory objects (`rmapi::memory::OsMemory`).
#[path = "rmapi_memory.rs"]
pub(crate) mod memory_os;

#[cfg(not(nv_rs_edu_guest))]
use crate::rmapi_engine::LiveEnginePool;
use core::{mem, ptr, slice};
use memory_os::KernelOs;
#[cfg(not(nv_rs_edu_guest))]
use nv_rs_abi::NvStatus;
use nv_rs_abi::{CardInfo, PciInfo};
use nv_rs_core::inventory::CardInventory;
use nv_rs_core::rmapi::client::UserWrites;
use nv_rs_core::rmapi::gpu::{self, GpuFacts, PciBars};
use nv_rs_core::rmapi::memory::{os_desc_prepin, OsDescPin};
use nv_rs_core::rmapi::node::{self, Call, ControlNode, FileRole, Step, ATTACH_REGISTERS};
use nv_rs_core::rmapi::server::Caller;
use nv_rs_core::rmapi::system::{Gpu, ESC_CHECK_VERSION_STR};
use nv_rs_core::uvm::interface_dispatch::{UvmPageDirectoryRoot, UvmSysmemBacking};

/// `0` means unbounded dynamic growth via the kernel `kvzalloc`/`kvfree` slab backend.
pub const MAX_CLIENTS: usize = 0;
pub const MAX_RESOURCES: usize = 0;
pub type Node = ControlNode<MAX_CLIENTS, MAX_RESOURCES, kernel_alloc::KernelAlloc>;
/// Largest escape block (the 32-entry `NV_ESC_CARD_INFO` reply is 2,304 bytes).
pub const TOP_MAX: usize = 16_384;
const EINVAL: i32 = -22;
#[cfg(not(nv_rs_edu_guest))]
const EBUSY: i32 = -16;
/// Sentinel `owner` passed to `nv_rs_rmapi_close` during `nv_rs_rmapi_node_exit` to drop
/// all dynamic RM slabs and release kernel-heap storage before `kvfree(nv_rs_rmapi_state)`.
const CLOSE_SHUTDOWN_OWNER: u64 = u64::MAX;

/// Leaf mutex guard for kernel-side reads and writes of `GLOBAL_VERSION_STORE`.
pub(crate) struct VersionLockGuard;

impl VersionLockGuard {
    #[inline(always)]
    pub(crate) fn acquire() -> Self {
        #[cfg(not(test))]
        unsafe {
            unsafe extern "C" {
                fn nv_rs_version_lock();
            }
            nv_rs_version_lock();
        }
        Self
    }
}

impl Drop for VersionLockGuard {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(not(test))]
        unsafe {
            unsafe extern "C" {
                fn nv_rs_version_unlock();
            }
            nv_rs_version_unlock();
        }
    }
}

#[inline(always)]
fn is_build_version_escape(escape: u32, top: &[u8]) -> bool {
    if escape != 0x2a || top.len() < 12 {
        return false;
    }
    let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
    matches!(
        cmd,
        nv_rs_core::rmapi::client::CMD_BUILD_VERSION
            | nv_rs_core::rmapi::client::CMD_BUILD_VERSION_V2
    )
}

pub(crate) mod kernel_alloc {
    use crate::kernel_vec::{AutoKernelVec, Heap};
    use core::ffi::c_void;
    use nv_rs_core::rmapi::slab::{RmAlloc, SlotStorage, VecStorage};

    unsafe extern "C" {
        fn nv_rs_rmapi_kvzalloc(size: usize) -> *mut c_void;
        fn nv_rs_rmapi_kvfree(ptr: *mut c_void);
    }

    /// `nv_rs_rmapi_kvzalloc`/`nv_rs_rmapi_kvfree`, which count the RM API
    /// node's live allocations.
    pub struct RmapiHeap;
    // SAFETY: `kvzalloc(GFP_KERNEL)` behind a live-allocation counter: exclusive
    // zeroed memory or NULL, aligned to at least 8 bytes; `kvfree` from any thread.
    unsafe impl Heap for RmapiHeap {
        const INITIAL_CAP: usize = 16;
        #[inline]
        fn alloc(bytes: usize) -> *mut c_void {
            unsafe { nv_rs_rmapi_kvzalloc(bytes) }
        }
        #[inline]
        unsafe fn free(pointer: *mut c_void) {
            unsafe { nv_rs_rmapi_kvfree(pointer) }
        }
    }

    /// Growable kernel-heap array that frees itself when dropped. `ControlNode`
    /// is serialized by `nv_rs_rmapi_lock`, and `EMPTY` is an immutable
    /// constant template with null pointers.
    pub type RmapiVec<T> = AutoKernelVec<T, RmapiHeap>;

    impl<T> SlotStorage<T> for RmapiVec<Option<T>> {
        const EMPTY: Self = Self::empty();
        #[inline]
        fn as_slice(&self) -> &[Option<T>] {
            self.0.as_slice()
        }
        #[inline]
        fn as_mut_slice(&mut self) -> &mut [Option<T>] {
            self.0.as_mut_slice()
        }
        #[inline]
        fn push_none(&mut self) -> Option<usize> {
            self.0.push(None)
        }
    }

    impl<T> VecStorage<T> for RmapiVec<T> {
        const EMPTY: Self = Self::empty();
        #[inline]
        fn as_slice(&self) -> &[T] {
            self.0.as_slice()
        }
        #[inline]
        fn as_mut_slice(&mut self) -> &mut [T] {
            self.0.as_mut_slice()
        }
        #[inline]
        fn clear(&mut self) {
            AutoKernelVec::clear(self);
        }
        #[inline]
        fn clear_and_free(&mut self) {
            AutoKernelVec::clear(self);
            self.0.clear_and_free();
        }
        #[inline]
        fn try_push(&mut self, value: T) -> bool {
            self.0.push(value).is_some()
        }
        #[inline]
        fn pop(&mut self) -> Option<T> {
            self.0.pop_owned()
        }
        #[inline]
        fn reserve_total(&mut self, min_cap: usize) -> bool {
            self.0.reserve_total(min_cap)
        }
    }

    pub struct KernelAlloc;

    impl RmAlloc for KernelAlloc {
        type Slots<T> = RmapiVec<Option<T>>;
        type Vec<T> = RmapiVec<T>;
    }
}

static EMPTY: Node = Node::new();
#[cfg(not(nv_rs_edu_guest))]
static mut LIVE_ENGINES: LiveEnginePool = LiveEnginePool::new();
/// Set under the RMAPI mutex whenever a post-switch CE register snapshot fails and marks a GPU
/// `CeState::Invalidated`, enabling zero-overhead on-demand recovery on subsequent RMAPI calls.
#[cfg(not(nv_rs_edu_guest))]
static mut ANY_CE_INVALIDATED: bool = false;

/// Attempts to refresh any GPU currently in `CeState::Invalidated` from live BAR0 CE registers
/// (called under the RMAPI mutex). Copy-class admission and CE topology controls stay blocked
/// until a verified `CeMapping` is read back; keeps `ANY_CE_INVALIDATED` true while any active
/// or parked GPU remains `Invalidated`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn refresh_invalidated_ce_states(node: &mut Node) {
    let engines = unsafe { &mut *ptr::addr_of_mut!(LIVE_ENGINES) };
    engines.retry_pending_ce_topology(&node.classes.channels, |gid| {
        node.gpus.invalidate_ce_for_gpu(gid);
    });
    let still_invalidated = node
        .gpus
        .refresh_invalidated_ce(|gid| engines.ce_snapshot_for_gpu(gid));
    unsafe { ANY_CE_INVALIDATED = still_invalidated || engines.any_ce_topology_pending() };
}
#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn test_engine_pool() -> *mut LiveEnginePool {
    ptr::addr_of_mut!(LIVE_ENGINES)
}

/// Caller holds the RM API node lock and has no outstanding borrow of the live engines.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn with_live_engines_locked<T>(run: impl FnOnce(&mut LiveEnginePool) -> T) -> T {
    run(unsafe { &mut *ptr::addr_of_mut!(LIVE_ENGINES) })
}
#[cfg(not(nv_rs_edu_guest))]
static mut RMAPI_NODE_PTR: *mut Node = ptr::null_mut();

/// The facts of a GA10x GPU run by GSP-RM (`ga10x.rs`): the user video-memory range of its heap split and the UUID
/// GSP-RM reports (the UVM node finds GPUs by UUID), and its GC6 / GC-OFF support for `/proc/.../power`. The caller
/// holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_facts(
    gpu_id: u32,
    base: u64,
    last: u64,
    uuid: Option<[u8; 16]>,
    mobile: bool,
    gcx: nv_rs_core::gpu::ga10x_gsp::GcxSupport,
) {
    unsafe {
        nv_rs_rmapi_set_gcx_support(gpu_id, gcx.gc6(), gcx.gcoff());
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        if let Some(facts) = (*node_ptr).gpus.facts_mut(gpu_id) {
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion { base, last });
            facts.mobile = mobile;
            if let Some(uuid) = uuid {
                facts.uuid = uuid;
            }
        }
        (*node_ptr).gpus.set_mobile(gpu_id, mobile);
    }
}

/// True when the RM API node exists. The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_memory_ready() -> bool {
    unsafe { !RMAPI_NODE_PTR.is_null() }
}

/// The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_scrub_armed(gpu_id: u32) -> bool {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return false;
        }
        (*node_ptr).classes.memory.scrub_armed(gpu_id)
    }
}

/// The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_arm_scrub(gpu_id: u32) -> bool {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return false;
        }
        (*node_ptr).classes.memory.arm_scrub(gpu_id)
    }
}

/// The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_scrub_closed(gpu_id: u32) -> bool {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return false;
        }
        (*node_ptr).classes.memory.scrub_closed(gpu_id)
    }
}

/// The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_disarm_scrub(gpu_id: u32) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        (*node_ptr).classes.memory.disarm_scrub(gpu_id);
    }
}

/// The caller holds the RM API node's lock. The next arm queues the heap zero again.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_forget_heap_zeroed(gpu_id: u32) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        (*node_ptr).classes.memory.forget_heap_zeroed(gpu_id);
    }
}

/// The caller holds the RM API node's lock. Applies the destruct decision to the
/// span table. A null node has nothing to release.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_apply_scrub_release(
    gpu_id: u32,
    waited: bool,
    client_stopped: bool,
    reached: Option<u32>,
    zero: &mut dyn FnMut(u64, u64) -> bool,
) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        nv_rs_core::rmapi::channel::apply_scrub_release_table(
            &mut (*node_ptr).classes.memory,
            gpu_id,
            waited,
            client_stopped,
            reached,
            zero,
        );
    }
}

/// The caller holds the RM API node's lock. Zeros spans parked after a drop.
/// A null node has nothing parked. False: the zero failed and the gpu is closed.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_prepare_dropped_boot(
    gpu_id: u32,
    zero: &mut dyn FnMut(u64, u64) -> bool,
) -> bool {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return true;
        }
        nv_rs_core::rmapi::channel::prepare_dropped_boot(
            &mut (*node_ptr).classes.memory,
            gpu_id,
            zero,
        )
    }
}

/// The caller holds the RM API node's lock. Queues this load's zero of the free
/// client heap `[base, last]` (`channel::zero_client_heap`). False: no node, or
/// the zero was not queued and the gpu is closed.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_zero_client_heap(
    gpu_id: u32,
    base: u64,
    last: u64,
    submit: &mut dyn FnMut(u64, u64, &mut dyn FnMut(u64, u64, u32) -> bool) -> bool,
) -> bool {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return false;
        }
        nv_rs_core::rmapi::channel::zero_client_heap(
            &mut (*node_ptr).classes.memory,
            gpu_id,
            nv_rs_core::rmapi::memory::VideoRegion { base, last },
            submit,
        )
    }
}

/// The caller holds the RM API node's lock. False when the node is missing or the hold list is full.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_hold_video(gpu_id: u32) -> bool {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return false;
        }
        (*node_ptr).classes.memory.hold_video(gpu_id)
    }
}

/// The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_clear_video_hold(gpu_id: u32) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        (*node_ptr).classes.memory.clear_video_hold(gpu_id);
    }
}

/// The GPU's RUSD buffer, linked to the GSP-RM just booted (`gsp_route::rusd_link`). The caller holds the RM API
/// node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_rusd_link(g: &mut crate::ga10x::Ga10xGpu) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        crate::gsp_route::rusd_link(&mut *node_ptr, &mut KernelOs, g);
    }
}

// hwmon and RM API power-cap publication (`kernel-open/nvidia`): one declaration for every caller in this module.
unsafe extern "C" {
    fn nv_rs_hwmon_update_sample(
        gpu_id: u32,
        sample: *const nv_rs_core::gpu::hwmon_telemetry::HwmonSample,
    );
    fn nv_rs_hwmon_set_limits(gpu_id: u32, power_cap_mw: u32, temp_max_c: u32, temp_crit_c: u32);
    fn nv_rs_hwmon_mark_polled(gpu_id: u32);
    fn nv_rs_rmapi_set_power_cap_mw(gpu_id: u32, power_cap_mw: u32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_set_gcx_support(gpu_id: u32, gc6: bool, gcoff: bool);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_lock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_unlock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_dyn_bar1_ready(gpu_id: u32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_dyn_bar1_is_live(gpu_id: u32) -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_acquire_kms_pages(
        token: u64,
        expected_bytes: u64,
        out_pages: *mut *mut core::ffi::c_void,
        out_page_count: *mut u32,
        out_pin_token: *mut u64,
    ) -> i32;
}

/// Updates `GpuFacts` and Linux `/sys/class/hwmon` from an active GSP-RM telemetry poll.
/// The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ga10x_publish_telemetry(
    gpu_id: u32,
    temp_c: Option<u32>,
    power_mw: Option<u32>,
    gpc_khz: Option<u32>,
    mclk_khz: Option<u32>,
    gpu_util_pct: Option<u32>,
    mem_util_pct: Option<u32>,
    power_cap_mw: u32,
    temp_max_c: u32,
    temp_crit_c: u32,
) {
    unsafe {
        if power_cap_mw != 0 || temp_max_c != 0 || temp_crit_c != 0 {
            #[cfg(not(test))]
            nv_rs_hwmon_set_limits(gpu_id, power_cap_mw, temp_max_c, temp_crit_c);
        }
        let sample = nv_rs_core::gpu::hwmon_telemetry::HwmonSample::from_optional_readings(
            temp_c,
            power_mw,
            gpc_khz,
            mclk_khz,
            gpu_util_pct,
            mem_util_pct,
        );
        if sample.valid_mask != 0 {
            #[cfg(not(test))]
            nv_rs_hwmon_update_sample(gpu_id, &sample);
        }
        #[cfg(not(test))]
        nv_rs_hwmon_mark_polled(gpu_id);
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let Some(f) = (*node_ptr).gpus.facts_mut(gpu_id) else {
            return;
        };
        if let Some(c) = temp_c {
            f.temp_celsius = c as i32;
        }
        if let Some(mw) = power_mw {
            f.live_power_mw = mw;
        }
        if let Some(khz) = gpc_khz {
            f.live_gpc_khz = khz;
        }
        if let Some(khz) = mclk_khz {
            f.live_mclk_khz = khz;
            f.live_mclk_observed = true;
        }
        if let Some(pct) = gpu_util_pct {
            f.live_gpu_util_pct = pct;
        }
        if let Some(pct) = mem_util_pct {
            f.live_mem_util_pct = pct;
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct LivePstateLowPowerSlot {
    gpu_id: core::sync::atomic::AtomicU32,
    low_power: core::sync::atomic::AtomicBool,
}

#[cfg(not(nv_rs_edu_guest))]
impl LivePstateLowPowerSlot {
    const fn empty() -> Self {
        Self {
            gpu_id: core::sync::atomic::AtomicU32::new(u32::MAX),
            low_power: core::sync::atomic::AtomicBool::new(false),
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
static LIVE_PSTATE_LOW_POWER_SLOTS: [LivePstateLowPowerSlot; 32] =
    [const { LivePstateLowPowerSlot::empty() }; 32];

#[cfg(not(nv_rs_edu_guest))]
static LIVE_PSTATE_LOW_POWER_DIRTY: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Publishes whether the GPU's idle P-state governor is currently holding a P8 low-power state
/// without blocking on `nv_rs_rmapi_node_lock` (which `RM_FREE` may hold while waiting on the
/// runtime worker to service a GR reset).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn set_live_pstate_low_power(gpu_id: u32, low_power: bool) {
    use core::sync::atomic::Ordering;
    if gpu_id == u32::MAX {
        return;
    }
    for slot in &LIVE_PSTATE_LOW_POWER_SLOTS {
        if slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            slot.low_power.store(low_power, Ordering::Release);
            LIVE_PSTATE_LOW_POWER_DIRTY.store(true, Ordering::Release);
            return;
        }
    }
    for slot in &LIVE_PSTATE_LOW_POWER_SLOTS {
        match slot.gpu_id.compare_exchange(
            u32::MAX,
            gpu_id,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                slot.low_power.store(low_power, Ordering::Release);
                LIVE_PSTATE_LOW_POWER_DIRTY.store(true, Ordering::Release);
                return;
            }
            Err(existing) if existing == gpu_id => {
                slot.low_power.store(low_power, Ordering::Release);
                LIVE_PSTATE_LOW_POWER_DIRTY.store(true, Ordering::Release);
                return;
            }
            Err(_) => {}
        }
    }
}

/// Applies any nonblocking runtime-worker P8 low-power state updates into `node.gpus` while the
/// caller already holds `nv_rs_rmapi_node_lock`.
#[cfg(not(nv_rs_edu_guest))]
fn sync_live_pstate_low_power(node: &mut Node) {
    use core::sync::atomic::Ordering;
    if !LIVE_PSTATE_LOW_POWER_DIRTY.swap(false, Ordering::AcqRel) {
        return;
    }
    for slot in &LIVE_PSTATE_LOW_POWER_SLOTS {
        let gpu_id = slot.gpu_id.load(Ordering::Acquire);
        if gpu_id == u32::MAX {
            continue;
        }
        if let Some(f) = node.gpus.facts_mut(gpu_id) {
            f.live_pstate_low_power = slot.low_power.load(Ordering::Acquire);
        }
    }
}

/// Lock-free lookup of the latest runtime-worker P8 low-power flag for `gpu_id`, if published.
#[cfg(not(nv_rs_edu_guest))]
fn live_pstate_low_power_for(gpu_id: u32) -> Option<bool> {
    use core::sync::atomic::Ordering;
    if gpu_id == u32::MAX {
        return None;
    }
    for slot in &LIVE_PSTATE_LOW_POWER_SLOTS {
        if slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            return Some(slot.low_power.load(Ordering::Acquire));
        }
    }
    None
}

/// Bytes of a GV100's video memory its BAR1 identity window maps from VRAM 0 (`bar1_bringup`'s
/// initial window — 252 MiB on 256 MiB BAR1 SKUs, 2 GiB - 2 MiB on >= 2 GiB BAR1 SKUs —
/// or what `extend_bar1_identity_map` extended it to); 0 without a window.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_identity_bytes(gpu_id: u32) -> u64 {
    if let Some(e) = unsafe { (*ptr::addr_of!(LIVE_ENGINES)).by_gpu(gpu_id) } {
        return if e.bar1_identity_base == 0 {
            0
        } else if e.bar1_ext_bytes != 0 {
            e.bar1_ext_bytes
        } else {
            e.bar1_identity_bytes
        };
    }
    crate::gsp_bringup::bar1_identity_window_locked(gpu_id).1
}

/// True when `gpu_id` has an active Volta/GSP runtime engine whose BAR1 identity map
/// failed to establish (`bar1_identity_base == 0` or mapped length `0`) and dynamic BAR1
/// is not active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_identity_unmapped(gpu_id: u32) -> bool {
    unsafe {
        (*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .is_some_and(|e| {
                matches!(
                    e.arch_mode,
                    crate::rmapi_engine::EngineArchMode::VoltaGv100
                        | crate::rmapi_engine::EngineArchMode::GspRm(_)
                ) && !e.has_dynamic_bar1()
                    && (e.bar1_identity_base == 0
                        || (e.bar1_ext_bytes == 0 && e.bar1_identity_bytes == 0))
            })
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_dynamic_active(gpu_id: u32) -> bool {
    unsafe {
        (*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .is_some_and(|e| e.has_dynamic_bar1())
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_dynamic_stats(gpu_id: u32) -> Option<(u64, u64)> {
    unsafe {
        (*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)?
            .bar1_dynamic_stats()
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn bar1_dynamic_map(
    gpu_id: u32,
    extents: &[(u64, u64)],
    read_only: bool,
    allow_discontig: bool,
    out_extents: &mut crate::kernel_vec::KernelVec<nv_rs_core::rmapi::memory::Extent>,
) -> Result<u64, nv_rs_abi::NvStatus> {
    unsafe {
        if !nv_rs_rmapi_dyn_bar1_is_live(gpu_id) {
            return Err(nv_rs_core::rmapi::status::NOT_SUPPORTED);
        }
        let Some(engine) = (*ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) else {
            return Err(nv_rs_core::rmapi::status::NOT_SUPPORTED);
        };
        engine.bar1_map_dynamic(extents, read_only, allow_discontig, out_extents)
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn bar1_dynamic_map_contiguous(
    gpu_id: u32,
    vram_phys: u64,
    len: u64,
    read_only: bool,
) -> Result<(u64, u64), nv_rs_abi::NvStatus> {
    let mut chunks = crate::kernel_vec::KernelVec::new();
    let res = bar1_dynamic_map(gpu_id, &[(vram_phys, len)], read_only, false, &mut chunks);
    let out = match res {
        Ok(cookie) => {
            if chunks.len() == 1 {
                Ok((chunks.as_slice()[0].base, cookie))
            } else {
                bar1_dynamic_unmap(gpu_id, cookie);
                Err(nv_rs_core::rmapi::status::INVALID_STATE)
            }
        }
        Err(err) => Err(err),
    };
    chunks.clear_and_free();
    out
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn bar1_dynamic_unmap(gpu_id: u32, cookie: u64) {
    if cookie == 0 {
        return;
    }
    unsafe {
        (*ptr::addr_of_mut!(LIVE_ENGINES)).bar1_unmap_dynamic(gpu_id, cookie);
    }
}

/// Classifies `gpu_id`'s runtime BAR1 identity state for [`modeset_bar1_window`], keeping
/// a failed or unestablished Volta/GSP identity map distinct from a legacy pre-Volta aperture.
#[cfg(not(nv_rs_edu_guest))]
fn runtime_bar1_window(gpu_id: u32, boot0: u32) -> nv_rs_core::mmu::bar1_setup::RuntimeBar1Window {
    use nv_rs_core::mmu::bar1_setup::RuntimeBar1Window;
    if let Some(e) = unsafe { (*ptr::addr_of!(LIVE_ENGINES)).by_gpu(gpu_id) } {
        return match e.arch_mode {
            crate::rmapi_engine::EngineArchMode::VoltaGv100
            | crate::rmapi_engine::EngineArchMode::GspRm(_) => {
                let bytes = if e.bar1_identity_base == 0 {
                    0
                } else if e.bar1_ext_bytes != 0 {
                    e.bar1_ext_bytes
                } else {
                    e.bar1_identity_bytes
                };
                if e.bar1_identity_base != 0 && bytes != 0 {
                    RuntimeBar1Window::Mapped {
                        base: e.bar1_identity_base,
                        bytes,
                    }
                } else {
                    RuntimeBar1Window::Unmapped
                }
            }
            crate::rmapi_engine::EngineArchMode::Maxwell(_)
            | crate::rmapi_engine::EngineArchMode::Pascal(_) => RuntimeBar1Window::LegacyAperture,
        };
    }
    let (gsp_base, gsp_bytes) = crate::gsp_bringup::bar1_identity_window_locked(gpu_id);
    if gsp_base != 0 && gsp_bytes != 0 {
        return RuntimeBar1Window::Mapped {
            base: gsp_base,
            bytes: gsp_bytes,
        };
    }
    // Volta (0x140) and Turing+ (>= 0x160) require a runtime-established BAR1 identity
    // window (`bar1_bringup` or `ga10x`); do not fall back to the raw PCI BAR1 aperture
    // before a window is verified.
    let arch = (boot0 >> 20) & 0x1ff;
    if arch == 0x140 || arch >= 0x160 {
        RuntimeBar1Window::Unmapped
    } else {
        RuntimeBar1Window::LegacyAperture
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn pascal_userd_bar1_active(gpu_id: u32) -> bool {
    unsafe {
        (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .is_some_and(|engine| engine.has_pascal_userd_bar1())
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn pascal_userd_offset(
    gpu_id: u32,
    address: u64,
    length: u64,
    block: u32,
) -> Option<u64> {
    unsafe {
        (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)?
            .pascal_userd_offset(address, length, block)
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_identity_base(gpu_id: u32) -> u64 {
    if let Some(e) = unsafe { (*ptr::addr_of!(LIVE_ENGINES)).by_gpu(gpu_id) } {
        return e.bar1_identity_base;
    }
    crate::gsp_bringup::bar1_identity_window_locked(gpu_id).0
}

/// Returns the PCIe bus physical base of `gpu_id`'s BAR1 identity window
/// (`bar1_phys + bar1_identity_base`) for direct hardware PCIe BAR1 P2P mappings.
#[cfg(not(nv_rs_edu_guest))]
#[allow(dead_code)]
pub(crate) unsafe fn bar1_p2p_bus_base(gpu_id: u32) -> Option<u64> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let id_base = bar1_identity_base(gpu_id);
        if id_base == 0 {
            return None;
        }
        (&*ptr).gpus.bar1_phys(gpu_id)?.checked_add(id_base)
    }
}

/// Returns `true` when raw physical BAR0/BAR1 PCIe P2P is allowed between `gpu_a` and `gpu_b`
/// (`force_p2p` enabled and neither GPU sits behind a translating IOMMU).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn pcie_p2p_allowed(gpu_a: u32, gpu_b: u32) -> bool {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return false;
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return false;
        }
        (&*ptr).gpus.pcie_p2p_allowed_pair(gpu_a, gpu_b)
    }
}

#[cfg(nv_rs_edu_guest)]
#[allow(dead_code)]
pub(crate) unsafe fn pcie_p2p_allowed(_gpu_a: u32, _gpu_b: u32) -> bool {
    false
}

/// Returns `true` when P2P transport is permitted between `gpu_a` and `gpu_b` — either via
/// reciprocal active NVLink 2.0 links or via allowed raw-BAR PCIe P2P.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn p2p_transport_allowed(gpu_a: u32, gpu_b: u32) -> bool {
    unsafe {
        (nvlink_link_count(gpu_a, gpu_b) > 0 && nvlink_link_count(gpu_b, gpu_a) > 0)
            || pcie_p2p_allowed(gpu_a, gpu_b)
    }
}

#[cfg(nv_rs_edu_guest)]
#[allow(dead_code)]
pub(crate) unsafe fn p2p_transport_allowed(_gpu_a: u32, _gpu_b: u32) -> bool {
    false
}

/// Ensures the GV100 hardware PCIe P2P Mailbox is programmed between `local_gpu` and
/// `remote_gpu`, returning `local_gpu`'s 3-bit `peer_id` (0..7) for
/// `NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY` PTEs.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ensure_p2p_peer_id(local_gpu: u32, remote_gpu: u32) -> Option<u8> {
    unsafe {
        if local_gpu == 0 || remote_gpu == 0 || local_gpu == remote_gpu {
            return None;
        }
        if !p2p_transport_allowed(local_gpu, remote_gpu) {
            return None;
        }
        let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
        if let Some(peer_id) = engines.peer_id_for(local_gpu, remote_gpu) {
            return Some(peer_id);
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let gpus = &(&*ptr).gpus;
        let bar0_a = gpus.bar0_phys(local_gpu)?;
        let bar1_a = gpus.bar1_phys(local_gpu)?;
        let bar0_b = gpus.bar0_phys(remote_gpu)?;
        let bar1_b = gpus.bar1_phys(remote_gpu)?;
        engines
            .setup_p2p_mailbox(local_gpu, bar0_a, bar1_a, remote_gpu, bar0_b, bar1_b)
            .map(|(peer_a, _)| peer_a)
    }
}

/// Returns `(peer_a_to_b, peer_b_to_a)` if the hardware PCIe P2P Mailbox is already
/// programmed between `gpu_a` and `gpu_b` (without allocating a new link).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn p2p_peer_ids(gpu_a: u32, gpu_b: u32) -> Option<(u8, u8)> {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let engines = &*ptr::addr_of!(LIVE_ENGINES);
        let pa = engines.peer_id_for(gpu_a, gpu_b)?;
        let pb = engines.peer_id_for(gpu_b, gpu_a)?;
        Some((pa, pb))
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn p2p_peer_ids(_gpu_a: u32, _gpu_b: u32) -> Option<(u8, u8)> {
    None
}

/// Returns the number of ACTIVE NVLink 2.0 links from `gpu_a` to `gpu_b` (0 if PCIe-only).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn nvlink_link_count(gpu_a: u32, gpu_b: u32) -> u32 {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return 0;
        }
        (*ptr::addr_of!(LIVE_ENGINES))
            .nvlink_mask_between(gpu_a, gpu_b)
            .count_ones()
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn nvlink_link_count(_gpu_a: u32, _gpu_b: u32) -> u32 {
    0
}

/// Programs (or increments refcount on) the bidirectional GV100 hardware PCIe P2P Mailbox
/// between `gpu_a` and `gpu_b`, returning `(peer_a_to_b, peer_b_to_a)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn setup_p2p_mailbox_pair(gpu_a: u32, gpu_b: u32) -> Option<(u8, u8)> {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let _node_guard = RmapiNodeLockGuard::acquire();
        if !p2p_transport_allowed(gpu_a, gpu_b) {
            return None;
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let gpus = &(&*ptr).gpus;
        let bar0_a = gpus.bar0_phys(gpu_a)?;
        let bar1_a = gpus.bar1_phys(gpu_a)?;
        let bar0_b = gpus.bar0_phys(gpu_b)?;
        let bar1_b = gpus.bar1_phys(gpu_b)?;
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn setup_p2p_mailbox_pair(_gpu_a: u32, _gpu_b: u32) -> Option<(u8, u8)> {
    None
}

/// Decrements refcount and tears down the GV100 hardware PCIe P2P Mailbox between
/// `gpu_a` and `gpu_b` when the last P2P object referencing the pair is destroyed.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn teardown_p2p_mailbox_pair(gpu_a: u32, gpu_b: u32) {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return;
        }
        let _node_guard = RmapiNodeLockGuard::acquire();
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).teardown_p2p_mailbox(gpu_a, gpu_b);
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn teardown_p2p_mailbox_pair(_gpu_a: u32, _gpu_b: u32) {}

/// Cross-node lookup of a GPU by its 16-byte UUID, returning `(minor, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_gpu_by_uuid(uuid: &[u8; 16]) -> Option<(u8, u32)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr)
            .gpus
            .find_by_uuid(uuid)
            .map(|(minor, gpu_id)| (minor as u8, gpu_id))
    }
}

/// Cross-node lookup of `gpu_id` by device-node `minor` number.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gpu_id_of_minor(minor: u8) -> Option<u32> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr).gpus.gpu_id_of_minor(u32::from(minor))
    }
}

/// Returns the `NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_*` code for `minor` (0 if unknown).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gpu_arch_of_minor(minor: u8) -> u32 {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return 0;
        }
        let Some(gpu_id) = (&*ptr).gpus.gpu_id_of_minor(u32::from(minor)) else {
            return 0;
        };
        (&*ptr).gpus.facts(gpu_id).map_or(0, |f| f.arch()[0])
    }
}

/// Returns the `PMC_BOOT_0` implementation nibble for `minor` (0 if unknown).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gpu_impl_of_minor(minor: u8) -> u32 {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return 0;
        }
        let Some(gpu_id) = (&*ptr).gpus.gpu_id_of_minor(u32::from(minor)) else {
            return 0;
        };
        (&*ptr).gpus.facts(gpu_id).map_or(0, |f| f.arch()[1])
    }
}

/// Returns the allocation page size (in bytes) of a `0x40` video memory object.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_video_page_size(client: u32, handle: u32) -> Option<u64> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let obj = (&*ptr).classes.memory.find(client, handle)?;
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::Video { page, .. } => Some(page),
            _ => None,
        }
    }
}

/// Whether the process calling into `/dev/nvidia-rs-uvm` may use the RM object
/// `(client, handle)` it names in a `uvm_rm_user_object_t` (`rmCtrlFd`, `hClient`, `hObject`).
/// The original dups that object through RM, so the RM dup share policy applies
/// (`Server::may_share`): the `/dev/nvidiactl` file behind `control_fd` owns the client, the
/// client was created by the calling process, the caller is admin, or the object was shared
/// with it. The caller holds the RM API node's lock (the UVM ioctl path takes it).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_may_use_rm_object(
    control_fd: i32,
    client: u32,
    handle: u32,
) -> nv_rs_abi::NvStatus {
    unsafe extern "C" {
        fn nv_rs_rmapi_os_ctl_fd_owner(descriptor: i32) -> u64;
        fn nv_rs_os_tgid() -> u32;
        fn nv_rs_os_capable_admin() -> bool;
    }
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        // 0: not a control-node descriptor of this process. Kernel-internal clients are
        // created with owner 0, so that must not compare equal to anything.
        let owner = match nv_rs_rmapi_os_ctl_fd_owner(control_fd) {
            0 => u64::MAX,
            owner => owner,
        };
        let caller = Caller {
            owner,
            pid: nv_rs_os_tgid(),
            admin: nv_rs_os_capable_admin(),
            gpu_access: 0,
            pinned: false,
        };
        match (&*ptr).server.may_share(&caller, client, handle) {
            Ok(()) => nv_rs_core::rmapi::status::OK,
            Err(st) => st,
        }
    }
}

/// [`nv_rs_core::rmapi::gpu::GpuClasses::uvm_space_on_gpu`]: the `0x90f1` space `(client, handle)`
/// is on GPU `gpu_id`, else `OTHER_DEVICE_FOUND`. The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_space_on_gpu(client: u32, handle: u32, gpu_id: u32) -> nv_rs_abi::NvStatus {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        (&*ptr).classes.uvm_space_on_gpu(client, handle, gpu_id)
    }
}

/// [`Table::pin_object`]: a kernel reference to the memory object `(client, handle)` for a UVM
/// external mapping or a bridge `DupMemory`; `(0, pin)` takes one more. The caller holds the
/// RM API node's lock.
///
/// [`Table::pin_object`]: nv_rs_core::rmapi::memory::Table::pin_object
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_pin_memory(client: u32, handle: u32) -> Result<u32, nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        (&mut *ptr).classes.memory.pin_object(client, handle)
    }
}

/// Check the user object against its UVM pin while the caller holds the node mutex.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_check_pin_backing(
    client: u32,
    handle: u32,
    pin: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    let node =
        unsafe { RMAPI_NODE_PTR.as_ref() }.ok_or(nv_rs_core::rmapi::status::INVALID_STATE)?;
    node.classes.memory.check_pin_backing(client, handle, pin)
}

/// [`Table::unpin_object`]: drops a reference [`uvm_pin_memory`] gave and frees the memory when
/// nothing holds it any more. The caller holds the RM API node's lock.
///
/// [`Table::unpin_object`]: nv_rs_core::rmapi::memory::Table::unpin_object
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_unpin_memory(pin: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).classes.memory.unpin_object(pin, &mut KernelOs);
        }
    }
}

/// The UVM GPU VA space token (`client << 32 | space`) of the channel whose instance block
/// is at `inst_ptr` on GPU `gpu_id` (a replayable fault packet), if a channel on its own space
/// has it. The caller holds the RM API node's lock (the fault worker does).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn fault_space(gpu_id: u32, inst_ptr: u64) -> Option<u64> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let (client, space) = (&*ptr).classes.channels.space_by_instance(gpu_id, inst_ptr)?;
        (space != 0).then_some((u64::from(client) << 32) | u64::from(space))
    }
}

/// `Node::uvm_bridge_owner` for the calling process. The UVM bridge has no control file.
/// UVM setup checks ownership with a node trylock under rm_api. The RM ioctl pins user pages
/// before acquiring the node mutex.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn uvm_bridge_owner(
    client: u32,
    handle: u32,
    gpu_id: u32,
) -> Result<nv_rs_core::uvm::interface_dispatch::BridgeOwner, nv_rs_abi::NvStatus> {
    unsafe extern "C" {
        fn nv_rs_os_tgid() -> u32;
        fn nv_rs_os_capable_admin() -> bool;
    }
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let caller = Caller {
            owner: u64::MAX,
            pid: nv_rs_os_tgid(),
            admin: nv_rs_os_capable_admin(),
            gpu_access: 0,
            pinned: false,
        };
        (&*ptr).uvm_bridge_owner(&caller, client, handle, gpu_id)
    }
}

/// `Node::uvm_bridge_recheck` at a later use of a stored bridge handle. It uses the dup-time owner,
/// not the current process: stock UVM can stop channels and unset page directories from the fd release of
/// another process or a worker (`uvm.c` `uvm_release`, `uvm_release_deferred`). Same lock as `uvm_bridge_owner`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn uvm_bridge_recheck(
    owner: nv_rs_core::uvm::interface_dispatch::BridgeOwner,
    client: u32,
    handle: u32,
    gpu_id: u32,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        (&*ptr).uvm_bridge_recheck(owner, client, handle, gpu_id)
    }
}

/// Unset page directory and stop channel recheck identity under the node mutex alone and
/// keep it through the RM operation.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn uvm_bridge_same_object(
    owner: nv_rs_core::uvm::interface_dispatch::BridgeOwner,
    client: u32,
    handle: u32,
    gpu_id: u32,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        (&*ptr).uvm_bridge_same_object(owner, client, handle, gpu_id)
    }
}

/// edu_guest: the bridge reads no RM tables (`lookup_memory`, `lookup_channel` are not built there), and the
/// RM-side sinks are stubs, so no stored handle reaches an RM object.
#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_bridge_recheck(
    _owner: nv_rs_core::uvm::interface_dispatch::BridgeOwner,
    _client: u32,
    _handle: u32,
    _gpu_id: u32,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

/// edu_guest: as `uvm_bridge_recheck` there.
#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_bridge_same_object(
    _owner: nv_rs_core::uvm::interface_dispatch::BridgeOwner,
    _client: u32,
    _handle: u32,
    _gpu_id: u32,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

/// Resolved backing metadata for an external RM memory object (`0x3e`, `0x40`, `0x71`).
pub(crate) struct ExternalMemory {
    pub is_video: bool,
    pub gpu: u32,
    pub address: u64,
    pub size: u64,
    pub pte_kind: u8,
    pub device_read_only: bool,
    pub gpu_cacheable: bool,
}

/// Cross-node lookup of a `0x3e` sysmem, `0x40` video, or `0x71` OS-descriptor memory object
/// for `/dev/nvidia-rs-uvm` and the UVM bridge.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_memory(client: u32, handle: u32) -> Option<ExternalMemory> {
    use nv_rs_core::rmapi::memory::Backing;
    unsafe {
        let obj = RMAPI_NODE_PTR.as_ref()?.classes.memory.find(client, handle)?;
        let (is_video, address, pte_kind, read_only, gpu_cacheable) = match obj.backing {
            Backing::System {
                pages,
                gpu_cacheable,
                ..
            } => (false, pages, 0, false, gpu_cacheable),
            Backing::UserPages {
                pages, writable, ..
            } => (false, pages, 0, !writable, false),
            Backing::Video {
                offset, pte_kind, ..
            } => (true, offset, pte_kind, false, true),
            _ => return None,
        };
        Some(ExternalMemory {
            is_video,
            gpu: obj.gpu,
            address,
            size: obj.size,
            pte_kind,
            device_read_only: obj.device_read_only || read_only,
            gpu_cacheable,
        })
    }
}

/// Returns `Entry::instance` for `(client, handle)` from `RMAPI_NODE_PTR` (e.g. display
/// channel instance for `nvidia_rs_modeset.ko` `modeset_gsp_bind_ctxdma`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_class_instance(client: u32, handle: u32) -> u32 {
    unsafe {
        let Some(node) = live_rmapi_node_ref() else {
            return 0;
        };
        node.classes.find(client, handle).map_or(0, |e| e.instance)
    }
}

/// Registers a `nvidia_rs_modeset.ko` VRAM scanout buffer in `RMAPI_NODE_PTR` so
/// `0x3d05`/`0x3d06` (`EXPORT_OBJECT_TO_FD`/`IMPORT_OBJECT_FROM_FD`) can share it with
/// Wayland/GBM clients. Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn register_modeset_video_mem(
    client: u32,
    device: u32,
    handle: u32,
    gpu_id: u32,
    offset: u64,
    bytes: u64,
    pte_kind: u8,
) -> u32 {
    unsafe {
        let Some(node) = live_rmapi_node_mut() else {
            return 0x56;
        };
        node.register_external_video_memory(client, device, handle, gpu_id, offset, bytes, pte_kind)
            .0
    }
}

/// Registers an externally backed `0x71` (`NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`) `UserPages`
/// object (e.g. an imported PRIME DMA-BUF scatterlist) in `RMAPI_NODE_PTR` so `0x3d05` /
/// `0x3d06` (`EXPORT_OBJECT_TO_FD` / `IMPORT_OBJECT_FROM_FD`) share its backing and pin its
/// lifetime until the export FD and all imported RM handles are released.
///
/// Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_reg_ext_user_pages(
    client: u32,
    device: u32,
    handle: u32,
    gpu_id: u32,
    token: u64,
    bytes: u64,
) -> u32 {
    unsafe {
        let Some(node) = live_rmapi_node_mut() else {
            return 0x56;
        };
        node.register_external_user_pages(client, device, handle, gpu_id, token, bytes)
            .0
    }
}

/// Returns `true` when `(client, handle)` is a physically contiguous `0x40` video allocation.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn is_video_memory_contiguous(client: u32, handle: u32) -> bool {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return false;
        }
        matches!(
            (&*ptr)
                .classes
                .memory
                .find(client, handle)
                .map(|o| o.backing),
            Some(nv_rs_core::rmapi::memory::Backing::Video { scatter_id: 0, .. })
        )
    }
}

/// Visits every physical sub-range of a `0x40` video memory object overlapping
/// `[start_off, start_off + length)` in a single O(S) pass over the scatter chain,
/// passing `(delta_from_start, phys_addr, chunk_len)` to `visit`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn visit_video_range(
    client: u32,
    handle: u32,
    start_off: u64,
    length: u64,
    visit: impl FnMut(u64, u64, u64) -> Result<(), nv_rs_abi::NvStatus>,
) -> Result<(), nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let table = &(&*ptr).classes.memory;
        let Some(obj) = table.find(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
        };
        table.visit_video_range(&obj, start_off, length, visit)
    }
}

/// Initializes a forward-only cursor over a `0x40` video memory object's physical backing for
/// monotonic sub-range visits via [`visit_video_range_cursor`].
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn video_range_cursor(
    client: u32,
    handle: u32,
) -> Result<nv_rs_core::rmapi::memory::VideoRangeCursor, nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let table = &(&*ptr).classes.memory;
        let Some(obj) = table.find(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
        };
        table.video_range_cursor(&obj)
    }
}

/// Advances a [`VideoRangeCursor`] across `[start_off, start_off + length)` in logical order,
/// visiting each overlapping physical sub-range without restarting at the scatter-chain head.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn visit_video_range_cursor(
    cursor: &mut nv_rs_core::rmapi::memory::VideoRangeCursor,
    start_off: u64,
    length: u64,
    visit: impl FnMut(u64, u64, u64) -> Result<(), nv_rs_abi::NvStatus>,
) -> Result<(), nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        (&*ptr)
            .classes
            .memory
            .visit_video_range_cursor(cursor, start_off, length, visit)
    }
}

#[cfg(not(nv_rs_edu_guest))]
unsafe extern "C" {
    fn nv_rs_current_tgid() -> u32;
    fn nv_rs_current_start_time() -> u64;
    fn nv_rs_current_nice() -> i32;
    fn nv_rs_current_uid() -> u32;
    fn nv_rs_current_comm(out: *mut u8, len: usize);
    fn nv_rs_current_has_desktop_cap() -> bool;
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_os_capable_nice() -> bool;
    fn nv_rs_uvm_pma_window_enabled() -> bool;
}

/// Records a newly allocated `0xa06c` TSG in `gpu_nice` using the caller's active `Node` borrow
/// and returns its initial policy.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_tsg_alloc(
    node: &mut Node,
    gpu_id: u32,
    client: u32,
    handle: u32,
    engine_type: u32,
) -> Option<nv_rs_core::gpu_nice::TsgSchedulePolicy> {
    on_tsg_alloc_with_legacy_subdev(node, gpu_id, client, handle, engine_type, None)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn on_tsg_alloc_with_legacy_subdev(
    node: &mut Node,
    gpu_id: u32,
    client: u32,
    handle: u32,
    engine_type: u32,
    legacy_subdevices: Option<&[(u32, u32)]>,
) -> Option<nv_rs_core::gpu_nice::TsgSchedulePolicy> {
    let (pid, start_time, nice, uid, has_desktop_cap, mut comm) = unsafe {
        (
            nv_rs_current_tgid(),
            nv_rs_current_start_time(),
            nv_rs_current_nice(),
            nv_rs_current_uid(),
            nv_rs_current_has_desktop_cap(),
            [0u8; 16],
        )
    };
    unsafe { nv_rs_current_comm(comm.as_mut_ptr(), comm.len()) };
    let subdev = node
        .classes
        .first_subdevice_for_gpu(client, Some(gpu_id))
        .or_else(|| crate::gsp_route::subdevice_of_for_gpu(client, gpu_id))
        .or_else(|| match legacy_subdevices {
            Some(subs) => subs
                .iter()
                .find(|&&(c, h)| c == client && h != 0)
                .map(|&(_, h)| h),
            None => crate::gsp_bringup::subdevice_of_for_gpu(client, gpu_id),
        })
        .unwrap_or(0);
    node.gpu_nice.register_tsg(
        pid,
        start_time,
        uid,
        &comm,
        has_desktop_cap,
        nice,
        gpu_id,
        client,
        handle,
        subdev,
        engine_type,
    )
}

/// Records a newly allocated `0xa06c` TSG in `gpu_nice` and returns its initial policy.
///
/// When called from a context already borrowing an active legacy `GspRpcSession`, pass
/// `Some(&session.subdevices)` in `legacy_subdevices` so subdevice resolution never re-borrows
/// `GSP_SESSIONS`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_tsg_alloc(
    gpu_id: u32,
    client: u32,
    handle: u32,
    engine_type: u32,
    legacy_subdevices: Option<&[(u32, u32)]>,
) -> Option<nv_rs_core::gpu_nice::TsgSchedulePolicy> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        on_tsg_alloc_with_legacy_subdev(
            &mut *ptr,
            gpu_id,
            client,
            handle,
            engine_type,
            legacy_subdevices,
        )
    }
}

/// Confirms an allocation-time scheduling apply on `(client, tsg_handle)`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_tsg_confirmed(
    client: u32,
    tsg_handle: u32,
    policy: nv_rs_core::gpu_nice::TsgSchedulePolicy,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .confirm_tsg_applied(client, tsg_handle, policy);
        }
    }
}

/// Attaches a channel handle to its parent TSG using an active `&mut GpuNiceTable` borrow.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_channel_alloc(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    tsg_handle: u32,
    channel_handle: u32,
    is_compute_heavy: bool,
) -> Option<(u32, u32, nv_rs_core::gpu_nice::TsgSchedulePolicy)> {
    gpu_nice.attach_channel(client, tsg_handle, channel_handle, is_compute_heavy)
}

/// Attaches a channel handle to its parent TSG in `gpu_nice`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_channel_alloc(
    client: u32,
    tsg_handle: u32,
    channel_handle: u32,
    is_compute_heavy: bool,
) -> Option<(u32, u32, nv_rs_core::gpu_nice::TsgSchedulePolicy)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        on_channel_alloc(
            &mut (&mut *ptr).gpu_nice,
            client,
            tsg_handle,
            channel_handle,
            is_compute_heavy,
        )
    }
}

/// Marks a channel (resolved via its handle) as owning a GR object (and compute-heavy when
/// `is_compute_heavy` is `true`) on GR/compute object allocation.
///
/// When called from a context already borrowing an active legacy `GspRpcSession`, pass
/// `Some(&session.subdevices)` in `legacy_subdevices` so subdevice validation/resolution never
/// re-borrows `GSP_SESSIONS`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_gr_object_alloc(
    client: u32,
    channel_handle: u32,
    is_compute_heavy: bool,
    legacy_subdevices: Option<&[(u32, u32)]>,
) -> Option<(u32, u32, nv_rs_core::gpu_nice::TsgSchedulePolicy)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let (mut subdev, chan, pol) = (&mut *ptr).gpu_nice.attach_channel_by_handle(
            client,
            channel_handle,
            is_compute_heavy,
        )?;
        if let Some((gpu_id, tsg_handle)) = (&*ptr).gpu_nice.tsg_for_channel(client, channel_handle)
        {
            let subdev_live = subdev != 0
                && ((&*ptr).classes.find(client, subdev).is_some_and(|e| {
                    e.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice && e.gpu_id == gpu_id
                }) || crate::gsp_route::is_live_subdevice(client, gpu_id, subdev)
                    || match legacy_subdevices {
                        Some(subs) => subs.iter().any(|&(c, h)| c == client && h == subdev),
                        None => crate::gsp_bringup::is_live_subdevice(client, gpu_id, subdev),
                    });
            if !subdev_live {
                let resolved = (&*ptr)
                    .classes
                    .first_subdevice_for_gpu(client, Some(gpu_id))
                    .or_else(|| crate::gsp_route::subdevice_of_for_gpu(client, gpu_id))
                    .or_else(|| match legacy_subdevices {
                        Some(subs) => subs
                            .iter()
                            .find(|&&(c, h)| c == client && h != 0)
                            .map(|&(_, h)| h),
                        None => crate::gsp_bringup::subdevice_of_for_gpu(client, gpu_id),
                    })
                    .filter(|&s| s != 0)
                    .unwrap_or(0);
                (&mut *ptr)
                    .gpu_nice
                    .set_tsg_subdevice(client, tsg_handle, resolved);
                subdev = resolved;
            }
        }
        Some((subdev, chan, pol))
    }
}

/// Queries tracked preemption state for `(client, channel_handle)`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_channel_preempt_state(
    client: u32,
    channel_handle: u32,
) -> Option<nv_rs_core::gpu_nice::ChannelPreemptState> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr)
            .gpu_nice
            .channel_preempt_state(client, channel_handle)
    }
}

/// Records the outcome of allocation-time `0x2080_1210` on `(client, channel_handle)`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_channel_preempt_result(
    client: u32,
    channel_handle: u32,
    gfx_result: Option<
        nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::GfxPreemptMode>,
    >,
    compute_result: Option<
        nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::ComputePreemptMode>,
    >,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.record_channel_preempt_result(
                client,
                channel_handle,
                gfx_result,
                compute_result,
            );
        }
    }
}

/// Records observed preemption modes from a successful userspace `0x2080_1210` ioctl.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_observe_channel_preempt_ioctl(
    client: u32,
    channel_handle: u32,
    gfx: Option<nv_rs_core::gpu_nice::GfxPreemptMode>,
    compute: Option<nv_rs_core::gpu_nice::ComputePreemptMode>,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.observe_channel_preempt_ioctl(
                client,
                channel_handle,
                gfx,
                compute,
            );
        }
    }
}

/// Returns `true` if the current unprivileged caller is an admin-trusted desktop compositor
/// eligible for `HIGH` interleave under `gpu_desktop_boost`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_can_unpriv_high_interleave(gpu_nice: &nv_rs_core::gpu_nice::GpuNiceTable) -> bool {
    let pid = unsafe { nv_rs_current_tgid() };
    let start_time = unsafe { nv_rs_current_start_time() };
    gpu_nice.can_unpriv_high_interleave(pid, start_time)
}

/// Returns `true` if the current unprivileged caller is an admin-trusted desktop compositor
/// eligible for `HIGH` interleave under `gpu_desktop_boost`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_can_unpriv_high_interleave() -> bool {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return false;
        }
        on_can_unpriv_high_interleave(&(&*ptr).gpu_nice)
    }
}

/// Evaluates a userspace `SET_INTERLEAVE_LEVEL` (`0xa06c0107`/`0xa06f0109`) request.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_interleave_request(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    handle: u32,
    requested_level: u32,
    privileged: bool,
) -> Option<u32> {
    let lvl = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(requested_level)?;
    let pid = unsafe { nv_rs_current_tgid() };
    let start_time = unsafe { nv_rs_current_start_time() };
    let uid = unsafe { nv_rs_current_uid() };
    let nice = unsafe { nv_rs_current_nice() };
    let has_desktop_cap = unsafe { nv_rs_current_has_desktop_cap() };
    let mut comm = [0u8; 16];
    unsafe { nv_rs_current_comm(comm.as_mut_ptr(), comm.len()) };
    let _ = gpu_nice.update_linux_nice_with_sample(
        pid,
        start_time,
        Some(uid),
        nice,
        Some(&comm),
        Some(has_desktop_cap),
    );
    let effective =
        gpu_nice.evaluate_interleave_request(pid, start_time, client, handle, lvl, privileged);
    Some(effective as u32)
}

/// Reconciles tracked TSG policy after a successful direct `SET_INTERLEAVE_LEVEL` GSP RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_interleave_write(client: u32, handle: u32, written_level: u32) {
    let Some(lvl) = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(written_level) else {
        return;
    };
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .reconcile_direct_interleave_write(client, handle, lvl);
        }
    }
}

/// Invalidates tracked TSG policy after an ambiguous/timed-out direct `SET_INTERLEAVE_LEVEL` RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_interleave_unknown(
    client: u32,
    handle: u32,
    attempted_level: u32,
) {
    let attempted = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(attempted_level);
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .invalidate_tsg_by_obj(client, handle, attempted);
        }
    }
}

/// Reconciles tracked TSG policy after a successful direct `SET_TIMESLICE` GSP RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_timeslice_write(client: u32, handle: u32, written_us: u64) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .reconcile_direct_timeslice_write(client, handle, written_us);
        }
    }
}

/// Invalidates tracked TSG policy after an ambiguous/timed-out direct `SET_TIMESLICE` RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_timeslice_unknown(client: u32, handle: u32, attempted_us: u64) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.invalidate_tsg_timeslice_by_obj(
                client,
                handle,
                Some(attempted_us),
            );
        }
    }
}

/// Evaluates a userspace `SET_INTERLEAVE_LEVEL` (`0xa06c0107`/`0xa06f0109`) request on GSP-RM.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_interleave_request(
    client: u32,
    handle: u32,
    requested_level: u32,
    privileged: bool,
) -> Option<u32> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        on_interleave_request(
            &mut (&mut *ptr).gpu_nice,
            client,
            handle,
            requested_level,
            privileged,
        )
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_legacy_object_alloc(
    gpu_id: u32,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    h_client_share: u32,
) -> Result<bool, nv_rs_abi::NvStatus> {
    use nv_rs_core::rmapi::status;
    if client == 0 || object == 0 || object == client {
        return Err(status::INVALID_OBJECT_HANDLE);
    }
    unsafe {
        let node = RMAPI_NODE_PTR.as_mut().ok_or(status::INVALID_STATE)?;
        let classes = &mut node.classes;
        let kind = match class {
            0x0080 => nv_rs_core::rmapi::gpu::Kind::Device,
            0x2080 => nv_rs_core::rmapi::gpu::Kind::Subdevice,
            _ => nv_rs_core::rmapi::gpu::Kind::BinaryApi,
        };
        if let Some(entry) = classes.find(client, object) {
            if class == 0x0080 && (entry.kind != kind || entry.gpu_id != gpu_id) {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            return Ok(false);
        }
        let instance = if class == 0x0080 || class == 0x2080 {
            0
        } else {
            class
        };
        let (default_space_id, default_pdb) = if class == 0x0080 {
            if h_client_share != 0 && h_client_share != client {
                classes
                    .shared_device_default_space(h_client_share, gpu_id)
                    .unwrap_or_else(|| (classes.alloc_space_id(), None))
            } else {
                (classes.alloc_space_id(), None)
            }
        } else {
            (0, None)
        };
        classes.insert_entry(nv_rs_core::rmapi::gpu::Entry {
            client,
            handle: object,
            parent,
            kind,
            gpu_id,
            instance,
            cache_instance: None,
            watchdog: nv_rs_core::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb,
            default_space_id,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })?;
        Ok(true)
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn rollback_gsp_device_mirror(client: u32, object: u32) {
    unsafe {
        if let Some(node) = RMAPI_NODE_PTR.as_mut() {
            node.classes.remove_entry(client, object);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_ga10x_dma_quiesced(gpu_id: u32) {
    unsafe {
        if let Some(node) = RMAPI_NODE_PTR.as_mut() {
            node.recover_mem_mapper_map_pins(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                gpu_id,
                true,
            );
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_object_free(client: u32, object: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).free_native_subtree(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                client,
                object,
            );
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_sync_failed(client: u32, tsg_handle: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.mark_tsg_needs_sync(client, tsg_handle);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_sync_partial_unknown(
    client: u32,
    tsg_handle: u32,
    policy: nv_rs_core::gpu_nice::TsgSchedulePolicy,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .mark_tsg_partial_unknown(client, tsg_handle, policy);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_object_free_pending(client: u32, object: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .mark_object_free_pending(client, object);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_client_free_pending(client: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.mark_client_free_pending(client);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_client_free(client: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            let _ = (&mut *ptr).close_client_full(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                client,
            );
            (&mut *ptr).classes.remove_client(&mut KernelOs, client);
            #[cfg(not(feature = "host"))]
            crate::uvm_interface_ffi::notify_backing_retirement();
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_gpu_teardown(gpu_id: u32) {
    unsafe {
        if ga10x_scrub_armed(gpu_id) {
            ga10x_disarm_scrub(gpu_id);
        }
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.clear_gpu_scheduling(gpu_id);
            (&mut *ptr).classes.remove_gpu(gpu_id);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn drain_pending_gpu_nice_sync() {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            drain_gpu_nice_sync(ptr);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn sync_gpu_nice_interleave_fallbacks(node: &mut Node) {
    let channels = &node.classes.channels;
    node.gpu_nice
        .sync_interleave_fallbacks(|client, handle, gpu| {
            !crate::ga10x::is_ga10x(gpu)
                && !crate::gsp_bringup::has_session_for(gpu)
                && channels.group(client, handle).is_some_and(|g| {
                    g.in_use && channels.runlist_interleave_fallback(gpu, g.runlist)
                })
        });
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn drain_gpu_nice_sync_node(node: &mut Node) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let mut cursor = node.gpu_nice.drain_cursor();
    let mut remaining = nv_rs_core::gpu_nice::MAX_TRACKED_TSGS;
    let mut timed_out_gpus = [0u32; nv_rs_core::rmapi::client::MAX_GPUS];
    let mut timed_out_count = 0usize;
    let mut next_cursor: Option<usize> = None;
    while let Some((slot, mut action)) =
        node.gpu_nice
            .pop_next_sync_circular(&mut cursor, &mut remaining, |gid| {
                !timed_out_gpus[..timed_out_count].contains(&gid)
            })
    {
        let subdev_live = action.subdevice_handle != 0
            && (node
                .classes
                .find(action.client, action.subdevice_handle)
                .is_some_and(|e| {
                    e.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice && e.gpu_id == action.gpu_id
                })
                || crate::gsp_route::is_live_subdevice(
                    action.client,
                    action.gpu_id,
                    action.subdevice_handle,
                )
                || crate::gsp_bringup::is_live_subdevice(
                    action.client,
                    action.gpu_id,
                    action.subdevice_handle,
                ));
        if !subdev_live {
            let resolved = node
                .classes
                .first_subdevice_for_gpu(action.client, Some(action.gpu_id))
                .or_else(|| crate::gsp_route::subdevice_of_for_gpu(action.client, action.gpu_id))
                .or_else(|| crate::gsp_bringup::subdevice_of_for_gpu(action.client, action.gpu_id))
                .filter(|&s| s != 0)
                .unwrap_or(0);
            action.subdevice_handle = resolved;
            node.gpu_nice
                .set_tsg_subdevice(action.client, action.handle, resolved);
        }
        let (sched_outcome, preempt_outcome, channels_ok, timed_out) =
            if crate::ga10x::is_ga10x(action.gpu_id) {
                crate::gsp_route::apply_gpu_nice_sync(&action)
            } else if crate::gsp_bringup::has_session_for(action.gpu_id) {
                crate::gsp_bringup::apply_gpu_nice_sync(&mut node.gpu_nice, &action)
            } else {
                let mut local_timed_out = false;
                let sched_outcome = if action.sched_now {
                    let classes = &mut node.classes;
                    let mut os = KernelOs;
                    let (st_sched, il_mode) = unsafe {
                        classes.channels.set_scheduling_report_with_memory(
                            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                            &mut classes.memory,
                            &mut os,
                            action.client,
                            action.handle,
                            action.policy.timeslice_us,
                            action.policy.interleave as u8,
                        )
                    };
                    if st_sched == nv_rs_core::rmapi::status::OK {
                        if il_mode
                            == nv_rs_core::rmapi::channel::RunlistInterleaveMode::UniformFallback
                        {
                            SchedSyncOutcome::AppliedUnweightedFallback
                        } else {
                            SchedSyncOutcome::Applied
                        }
                    } else if st_sched == nv_rs_abi::NvStatus(0x65) {
                        local_timed_out = true;
                        SchedSyncOutcome::PartialUnknown
                    } else {
                        SchedSyncOutcome::UnchangedFailed
                    }
                } else {
                    SchedSyncOutcome::Applied
                };
                let preempt_outcome = if action.preempt_now {
                    if !matches!(
                        sched_outcome,
                        SchedSyncOutcome::Applied | SchedSyncOutcome::AppliedUnweightedFallback
                    ) {
                        PreemptSyncOutcome::Rejected
                    } else {
                        let mut pr = [0u8; 8];
                        if action.preempt_wait {
                            pr[0] = 1; // bWait = NV_TRUE
                            pr[1] = 1; // bManualTimeout = NV_TRUE
                            let t = 5_000u32.to_le_bytes();
                            pr[4] = t[0];
                            pr[5] = t[1];
                            pr[6] = t[2];
                            pr[7] = t[3];
                        }
                        let st_pre = unsafe {
                            node.classes.channels.preempt(
                                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                                action.client,
                                action.handle,
                                &pr,
                            )
                        };
                        if st_pre == nv_rs_core::rmapi::status::OK {
                            PreemptSyncOutcome::Applied
                        } else if st_pre == nv_rs_abi::NvStatus(0x65) {
                            local_timed_out = true;
                            PreemptSyncOutcome::AmbiguousTimeout
                        } else {
                            PreemptSyncOutcome::Rejected
                        }
                    }
                } else {
                    PreemptSyncOutcome::Applied
                };
                (sched_outcome, preempt_outcome, true, local_timed_out)
            };
        node.gpu_nice
            .finish_tsg_sync_result(&action, sched_outcome, preempt_outcome, channels_ok);
        if timed_out {
            if next_cursor.is_none() {
                next_cursor = Some((slot + 1) % nv_rs_core::gpu_nice::MAX_TRACKED_TSGS);
            }
            if timed_out_count < timed_out_gpus.len()
                && !timed_out_gpus[..timed_out_count].contains(&action.gpu_id)
            {
                timed_out_gpus[timed_out_count] = action.gpu_id;
                timed_out_count += 1;
            }
        }
    }
    node.gpu_nice.set_drain_cursor(next_cursor.unwrap_or(0));
    sync_gpu_nice_interleave_fallbacks(node);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn drain_gpu_nice_sync(node: *mut Node) {
    unsafe {
        if !valid(node) {
            return;
        }
        drain_gpu_nice_sync_node(&mut *node);
    }
}
/// Commits or revokes the UVM page directory on an externally owned `0x90f1` VA space.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_vaspace_page_directory(
    client: u32,
    handle: u32,
    root_phys: Option<u64>,
    require_gsp_unset: bool,
) -> nv_rs_abi::NvStatus {
    unsafe {
        set_vaspace_page_directory_staged(client, handle, root_phys, 512, true, require_gsp_unset)
    }
    .status()
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn vaspace_page_directory(
    client: u32,
    handle: u32,
) -> Option<nv_rs_core::rmapi::channel::PageDir> {
    unsafe { RMAPI_NODE_PTR.as_ref() }?
        .classes
        .page_directory(client, handle)
}

#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PageDirectoryUpdate {
    Confirmed(NvStatus),
    Unconfirmed,
}

#[cfg(not(nv_rs_edu_guest))]
impl PageDirectoryUpdate {
    pub(crate) fn from_gsp(reply: Result<u32, (i32, bool)>) -> Self {
        match reply {
            Ok(status) => Self::Confirmed(NvStatus(status)),
            Err((_, false)) => Self::Confirmed(nv_rs_core::rmapi::status::INVALID_STATE),
            Err((_, true)) => Self::Unconfirmed,
        }
    }

    pub(crate) fn status(self) -> NvStatus {
        match self {
            Self::Confirmed(status) => status,
            Self::Unconfirmed => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_vaspace_page_directory_full(
    client: u32,
    handle: u32,
    root_phys: Option<u64>,
    entries: u32,
    sysmem: bool,
) -> NvStatus {
    unsafe { set_vaspace_page_directory_staged(client, handle, root_phys, entries, sysmem, false) }
        .status()
}

/// Commits or revokes an externally owned `0x90f1` VA space page directory with explicit
/// entry count and aperture (`sysmem = true` for coherent system memory, `false` for vidmem).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_vaspace_page_directory_staged(
    client: u32,
    handle: u32,
    root_phys: Option<u64>,
    entries: u32,
    sysmem: bool,
    require_gsp_unset: bool,
) -> PageDirectoryUpdate {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return PageDirectoryUpdate::Confirmed(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let dir = root_phys.map(|address| nv_rs_core::rmapi::channel::PageDir {
            address,
            entries,
            sysmem,
        });
        if dir.is_none() {
            match crate::gsp_route::ga10x_page_directory(client, handle, None, sysmem) {
                Some(reply) => {
                    let update = PageDirectoryUpdate::from_gsp(reply);
                    if update.status() != NvStatus::OK {
                        return update;
                    }
                }
                None if require_gsp_unset => {
                    return PageDirectoryUpdate::Confirmed(nv_rs_core::rmapi::status::BUSY_RETRY);
                }
                None => {}
            }
        }
        let previous = (&*ptr).classes.page_directory(client, handle);
        let st = (&mut *ptr).classes.set_page_directory(client, handle, dir);
        if st == NvStatus::OK && dir.is_some() {
            if let Some(reply) =
                crate::gsp_route::ga10x_page_directory(client, handle, root_phys, sysmem)
            {
                let update = PageDirectoryUpdate::from_gsp(reply);
                if update.status() != NvStatus::OK {
                    let _ = (&mut *ptr)
                        .classes
                        .set_page_directory(client, handle, previous);
                }
                return update;
            }
        }
        PageDirectoryUpdate::Confirmed(st)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn set_vaspace_page_directory_full(
    _client: u32,
    _handle: u32,
    _root_phys: Option<u64>,
    _entries: u32,
    _sysmem: bool,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

/// Cross-node lookup of a `0xc36f` channel object for `/dev/nvidia-rs-uvm`.
/// Returns `Ok((runlist_id, group_id, chid, inst_addr, gr_ctx_vram, gr_ctx_size))` or an
/// RM error status (e.g. `INVALID_CHANNEL`, `NV_ERR_TIMEOUT` on pending CE retirement).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_channel(
    client: u32,
    handle: u32,
) -> Result<(u32, u32, u32, u64, u64, u64), nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let node = &*ptr;
        let Some(info) = node.classes.channels.channel_info(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_CHANNEL);
        };
        let (ctx_vram, ctx_size) = if info.runlist == 0 {
            match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
                Some(eng) => {
                    eng.gr_context_buffer_for_group(info.group_id, &node.classes.channels)?
                }
                None => (0, 0),
            }
        } else {
            (0, 0)
        };
        Ok((
            info.runlist,
            info.group_id,
            info.id,
            info.instance.address,
            ctx_vram,
            ctx_size,
        ))
    }
}

/// Pins the channel's instance block while nvidia-uvm retains the channel, so RM
/// free does not hand it to another channel (decision in `channel::Table::uvm_pin`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_pin_channel(
    retained: u64,
    client: u32,
    handle: u32,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::OK;
        }
        (&mut *ptr).classes.channels.uvm_pin(retained, client, handle)
    }
}

/// Drops the pin of UVM retain `retained` and returns any deferred channel instance
/// block to the engine pool once its final retain ends.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_unpin_channel(retained: u64) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
            (&mut *ptr)
                .classes
                .channels
                .uvm_unpin_with_engine(engines, retained);
        }
    }
}

/// Returns `(va, phys, size)` triples for the 3 global GR circular buffers
/// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) referenced by the saved golden context.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn global_ctx_buffers_phys(gpu_id: u32) -> [(u64, u64, u64); 3] {
    unsafe {
        (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .map_or([(0, 0, 0); 3], |eng| eng.global_ctx_buffers_phys())
    }
}

/// Resolves the GPU id of a channel object without mutating its context-bound state.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn channel_gpu_id(client: u32, handle: u32) -> Result<u32, nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let Some(info) = (&*ptr).classes.channels.channel_info(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_CHANNEL);
        };
        Ok(info.gpu)
    }
}

/// Marks a channel context-bound (`bIsContextBound`) and promotes its virtual context
/// buffers (`0x210`/`0x214` in the instance block) when the GPU's `LiveEngine` is active.
/// Returns `(status, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn bind_channel_context(
    client: u32,
    handle: u32,
    resources: &[(u32, u64)],
) -> (nv_rs_abi::NvStatus, u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return (nv_rs_core::rmapi::status::INVALID_STATE, 0);
        }
        let node = &mut *ptr;
        let Some(info) = node.classes.channels.channel_info(client, handle) else {
            return (nv_rs_core::rmapi::status::INVALID_CHANNEL, 0);
        };
        node.classes
            .channels
            .set_context_bound(client, handle, true);
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
            if eng.active && !resources.is_empty() {
                use nv_rs_core::rmapi::channel::{Engine, PromoteEntry};
                let mut entries = [PromoteEntry {
                    gpu_phys_addr: 0,
                    gpu_virt_addr: 0,
                    size: 0,
                    phys_attr: 0,
                    buffer_id: 0,
                    initialize: false,
                    nonmapped: false,
                }; 4];
                let count = resources.len().min(entries.len());
                for i in 0..count {
                    entries[i].buffer_id = resources[i].0 as u16;
                    entries[i].gpu_virt_addr = resources[i].1;
                    entries[i].initialize = true;
                }
                let st = eng.promote_ctx(
                    info.gpu,
                    info.group_id,
                    info.id,
                    info.instance,
                    &entries[..count],
                );
                return (st, info.gpu);
            }
        }
        (nv_rs_core::rmapi::status::OK, info.gpu)
    }
}

/// Clears `bIsContextBound` and evicts the channel context on `UVM_UNREGISTER_CHANNEL`. `immediate` is UVM's
/// `bImmediate` for STOP_CHANNEL (`nvUvmInterfaceStopChannel`), sent only for a channel in GSP-RM. `Unconfirmed`
/// only for a GSP-RM channel whose STOP_CHANNEL and EVICT_CTX both went unanswered (`ga10x_objects::stop_channel`);
/// the GV100 path below evicts synchronously and is `Stopped`, as before.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn stop_channel_context(
    client: u32,
    handle: u32,
    immediate: bool,
) -> nv_rs_core::uvm::channel_stop::ChannelStop {
    use nv_rs_core::uvm::channel_stop::ChannelStop;
    unsafe {
        // a GA10x channel lives in GSP-RM; it is stopped and its context evicted there
        if let Some(stop) = crate::gsp_route::ga10x_stop_channel(client, handle, immediate) {
            return stop;
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return ChannelStop::Stopped;
        }
        let node = &mut *ptr;
        if let Some(info) = node.classes.channels.channel_info(client, handle) {
            let _ = node.classes.channels.mark_stopped(client, handle);
            if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
                if eng.active {
                    use nv_rs_core::rmapi::channel::Engine;
                    let _ = eng.evict_ctx(info.gpu, info.group_id, info.id, info.instance);
                }
            }
        }
        ChannelStop::Stopped
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_defer_pci_dma_unmap(pci: *mut core::ffi::c_void) -> bool {
    unsafe extern "C" {
        fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
        fn nv_rs_pci_retain_removed_dma(pci: *mut core::ffi::c_void);
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(generation) = crate::gpu_registry::generation_for_pci(pci) else {
        return false;
    };
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let engines = unsafe { &mut *ptr::addr_of_mut!(LIVE_ENGINES) };
    if !engines.defer_pci_removal(gpu_id, generation, pci) {
        return false;
    }
    unsafe { nv_rs_pci_retain_removed_dma(pci) };
    true
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn retire_removed_pci_engine(gpu_id: u32) -> bool {
    unsafe extern "C" {
        fn nv_rs_pci_drain_removed_dma(pci: *mut core::ffi::c_void) -> i32;
        fn nv_rs_rmapi_retire_pci_dma(pci: *mut core::ffi::c_void);
        fn nv_rs_pci_put(pci: *mut core::ffi::c_void);
    }
    let engines = unsafe { &mut *ptr::addr_of_mut!(LIVE_ENGINES) };
    engines.retire_removed_pci(gpu_id, |pci| {
        if unsafe { nv_rs_pci_drain_removed_dma(pci) } != 0 {
            return false;
        }
        unsafe { nv_rs_rmapi_retire_pci_dma(pci) };
        if let Some(node) = unsafe { RMAPI_NODE_PTR.as_mut() } {
            node.recover_mem_mapper_map_pins(
                &mut KernelOs,
                &mut nv_rs_core::rmapi::channel::NoEngine,
                gpu_id,
                true,
            );
        }
        #[cfg(not(feature = "host"))]
        crate::uvm_interface_ffi::queue_backing_reclaim();
        unsafe { nv_rs_pci_put(pci) };
        true
    })
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn pci_dma_retained_on_exit(gpu_id: u32) -> bool {
    unsafe { (&*ptr::addr_of!(LIVE_ENGINES)).has_removed_pci(gpu_id) }
}

/// Activates the live GV100 engine and exposes the usable VRAM heap (`usable - 512 MiB`) when
/// `runtime_engines=1` reaches Level 9 + BAR1 ready.
/// Shared scratch buffer for BAR0 PROM InfoROM scans during GPU activation (protected by
/// the RM API lock, keeping the scan buffers and `LiveInfoRom` completely off the kernel stack).
#[cfg(not(nv_rs_edu_guest))]
static mut INFOROM_SCAN_SCRATCH: nv_rs_core::gpu::inforom_spi::InfoRomScanScratch =
    nv_rs_core::gpu::inforom_spi::InfoRomScanScratch::new();

/// GP100 InfoROM per GPU (`gp100_inforom`), referenced from `GpuFacts`. A slot belongs to
/// the GPU id in `GP100_INFOROM_OWNER` (0 = free). Keyed by GPU id because the GPU instance
/// is not assigned yet when the runtime is activated. Kept out of `GpuFacts` itself, which
/// only holds a reference, so the 300-byte object is not copied with the facts.
/// One slot per GPU the node can hold (`MAX_GPUS`), not per runtime engine: a slot is never
/// freed (a `GpuFacts` may still refer to it), and the GPU id is the PCI domain, bus and
/// slot, so a GPU that comes back gets its own slot again.
#[cfg(not(nv_rs_edu_guest))]
const GP100_INFOROM_SLOTS: usize = nv_rs_core::rmapi::client::MAX_GPUS;
#[cfg(not(nv_rs_edu_guest))]
static mut GP100_INFOROM: [nv_rs_core::gpu::gp100_inforom::Gp100InfoRom; GP100_INFOROM_SLOTS] =
    [nv_rs_core::gpu::gp100_inforom::Gp100InfoRom::EMPTY; GP100_INFOROM_SLOTS];
#[cfg(not(nv_rs_edu_guest))]
static mut GP100_INFOROM_OWNER: [u32; GP100_INFOROM_SLOTS] = [0; GP100_INFOROM_SLOTS];

/// The InfoROM slot of `gpu_id`: its own, else a free one (claimed). Runs under the RM API lock.
#[cfg(not(nv_rs_edu_guest))]
unsafe fn gp100_inforom_slot(gpu_id: u32) -> Option<usize> {
    if gpu_id == 0 {
        return None;
    }
    let owners = unsafe { &mut *ptr::addr_of_mut!(GP100_INFOROM_OWNER) };
    let slot = owners
        .iter()
        .position(|&o| o == gpu_id)
        .or_else(|| owners.iter().position(|&o| o == 0))?;
    owners[slot] = gpu_id;
    Some(slot)
}

#[cfg(not(nv_rs_edu_guest))]
struct PciPromRegs {
    pci: *mut core::ffi::c_void,
}

#[cfg(not(nv_rs_edu_guest))]
impl nv_rs_core::gpu::registers::RegisterIo for PciPromRegs {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        unsafe extern "C" {
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        let mut v = 0u32;
        if unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut v) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x25));
        }
        Ok(v)
    }

    fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        Err(nv_rs_abi::NvStatus(0x56))
    }
}

#[cfg(not(nv_rs_edu_guest))]
unsafe fn pci_dev_and_bar0_vaddr(pci: *mut core::ffi::c_void) -> (usize, usize) {
    unsafe extern "C" {
        fn nv_rs_pci_pdev(pci: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
        fn nv_rs_pci_bar0_info(
            pci: *mut core::ffi::c_void,
            mapped: *mut u64,
            physical: *mut u64,
            bytes: *mut u64,
        ) -> i32;
    }
    let mut bar0_mapped = 0u64;
    let mut bar0_phys = 0u64;
    let mut bar0_bytes = 0u64;
    let _ = unsafe { nv_rs_pci_bar0_info(pci, &mut bar0_mapped, &mut bar0_phys, &mut bar0_bytes) };
    (unsafe { nv_rs_pci_pdev(pci) } as usize, bar0_mapped as usize)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn populate_live_inforom(
    pci: *mut core::ffi::c_void,
    props: &mut nv_rs_core::rmapi::gpu::GpuProps,
) {
    let mut regs = PciPromRegs { pci };
    let scratch = unsafe { &mut *ptr::addr_of_mut!(INFOROM_SCAN_SCRATCH) };
    props.populate_inforom_from_prom(&mut regs, scratch);
}

/// Applies any InfoROM `PBL` retired physical VRAM pages captured by the most recent
/// `populate_live_inforom` scan (or GP100 block-FS fallback when `rd` is supplied) to
/// `node.classes.memory` for `gpu_id` (#1683). Returns `-ENOMEM` (`-12`) if the
/// retired-page ledger cannot be updated so activation fails closed rather than
/// admitting allocations over known-bad VRAM pages.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn apply_live_inforom_retired_pages(
    node: &mut Node,
    gpu_id: u32,
    ecc_enabled: bool,
    pci: *mut core::ffi::c_void,
    try_gp100_block_fs: bool,
) -> Result<(), i32> {
    let scratch = unsafe { &mut *ptr::addr_of_mut!(INFOROM_SCAN_SCRATCH) };
    if scratch.pbl_entry_count == 0 && try_gp100_block_fs {
        let mut regs = PciPromRegs { pci };
        let rd32 = |addr: u64| {
            use nv_rs_core::gpu::registers::RegisterIo;
            regs.read32(addr as u32).unwrap_or(u32::MAX)
        };
        if let Some(len) =
            nv_rs_core::gpu::gp100_inforom::read_pbl_into(rd32, &mut scratch.obj_buf)
        {
            if let Ok((_, n)) =
                nv_rs_core::gpu::vbios_devinit::parse_inforom_pbl_entries_with_checksum(
                    &scratch.obj_buf[..len],
                    false,
                    &mut scratch.pbl_ecc_on_pages,
                    &mut scratch.pbl_ecc_off_pages,
                    &mut scratch.pbl_sources,
                )
            {
                scratch.pbl_entry_count = n;
            }
        }
    }
    let count = scratch
        .pbl_entry_count
        .min(nv_rs_core::gpu::vbios_devinit::INFOROM_PBL_MAX_ENTRIES);
    if count == 0 {
        return Ok(());
    }
    let pfns = if ecc_enabled {
        &scratch.pbl_ecc_on_pages[..count]
    } else {
        &scratch.pbl_ecc_off_pages[..count]
    };
    node.classes
        .memory
        .set_retired_pfns(gpu_id, pfns)
        .map_err(|_| nv_rs_core::rmapi::system::ENOMEM)
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn check_pci_runtime_recovery(pci: *mut core::ffi::c_void) -> Result<(), i32> {
    unsafe extern "C" {
        fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
    }
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let generation = crate::gpu_registry::generation_for_pci(pci).unwrap_or(0);
    let recovered =
        with_uvm_backing(|engines, _| check_runtime_recovery(engines, gpu_id, pci, generation))?;
    if recovered {
        unsafe { crate::uvm_interface_ffi::reclaim_retired_engine_backings() };
        #[cfg(not(feature = "host"))]
        crate::uvm_interface_ffi::notify_backing_retirement();
    }
    Ok(())
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn check_runtime_recovery(
    engines: &mut LiveEnginePool,
    gpu_id: u32,
    pci: *mut core::ffi::c_void,
    generation: u64,
) -> Result<bool, i32> {
    if !engines.has_retained_recovery(gpu_id) {
        return Ok(false);
    }
    if !engines.retry_retained_recovery(gpu_id, pci, generation) {
        return Err(-16);
    }
    Ok(true)
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
mod recovery_tests {
    use super::{check_runtime_recovery, deactivate_runtime_gpu, LiveEnginePool};

    #[test]
    fn runtime_recovery_blocks_only_the_gpu_with_retained_state() {
        let mut engines = LiveEnginePool::new();
        let gpu = 7;

        let pci = core::ptr::null_mut();
        assert_eq!(check_runtime_recovery(&mut engines, gpu, pci, 0), Ok(false));
        engines.with_test_unmap_recovery(gpu, |engines| {
            assert_eq!(check_runtime_recovery(engines, gpu, pci, 0), Err(-16));
            assert_eq!(check_runtime_recovery(engines, gpu + 1, pci, 0), Ok(false));
        });
        assert_eq!(check_runtime_recovery(&mut engines, gpu, pci, 0), Ok(false));
    }

    #[test]
    fn deactivate_runtime_combines_gsp_teardown_and_engine_retirement() {
        const GPU_GSP: u32 = 91;
        const GPU_ENG: u32 = 92;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        crate::gsp_bringup::reset_native_quarantine_for_test();
        let mut engines = LiveEnginePool::new();

        // Both native GSP and LIVE_ENGINES clean -> Ok/true.
        assert!(deactivate_runtime_gpu(GPU_GSP, &mut engines));

        // Persistent native GSP quarantine (even with no active session and no LIVE_ENGINES work)
        // must fail runtime deactivation.
        crate::gsp_bringup::mark_native_quarantine_for_test(GPU_GSP);
        assert!(!deactivate_runtime_gpu(GPU_GSP, &mut engines));
        assert!(deactivate_runtime_gpu(GPU_ENG, &mut engines));

        // Active engine recovery debt on GPU_ENG fails even when native GSP is clean,
        // and both paths are attempted without skipping either.
        engines.with_test_unmap_recovery(GPU_ENG, |engines| {
            assert!(!deactivate_runtime_gpu(GPU_ENG, engines));
        });
        crate::gsp_bringup::reset_native_quarantine_for_test();
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn activate_runtime(
    pci: *mut core::ffi::c_void,
    main_ctx_size: u64,
    bar1_base: u64,
    bar1_bytes: u64,
    use_dynamic_bar1: bool,
    vram_usable: u64,
    nvlink_ready: bool,
    golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
    bar2_plan: &nv_rs_core::mmu::bar2_setup::Plan,
) -> Result<(), i32> {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return Err(-19);
        }
        let node = &mut *node_ptr;
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return Err(-19);
        }
        let clamped_vram = nv_rs_core::mmu::vram::clamp_vram_bytes(
            vram_usable,
            crate::adapter_start::effective_vram_limit_mb(pci),
        );
        let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
        engines.activate(
            gpu_id,
            pci,
            main_ctx_size,
            bar1_base,
            bar1_bytes,
            use_dynamic_bar1,
            clamped_vram,
            golden,
            bar2_plan,
            &node.classes.channels,
        )?;
        let (_, vram_floor, video_last) = crate::rmapi_engine::gv100_vram_window(clamped_vram);
        // The RM user heap stops below the UVM bridge's PMA window, if the window is on.
        let (video_last, pma_base, pma_limit) = nv_rs_core::mmu::vram::uvm_pma_layout(
            nv_rs_uvm_pma_window_enabled(),
            vram_floor,
            video_last,
        );
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            facts.vram_total_bytes = clamped_vram;
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion {
                base: 0,
                last: video_last,
            });
        }
        if bar1_dynamic_active(gpu_id) {
            nv_rs_rmapi_dyn_bar1_ready(gpu_id);
        }
        if nvlink_ready {
            engines.set_nvlink_ready_and_train(gpu_id, &node.classes.channels);
            engines.for_each_nvlink_state(|gid, mask, links, ce_words| {
                if let Some(f) = node.gpus.facts_mut(gid) {
                    f.active_nvlink_mask = mask;
                    for (i, link) in links.iter().enumerate() {
                        f.nvlink_links[i] = *link;
                    }
                    // Restrict dynamic PCE2LCE register refreshes to Volta (GV100, arch 0x140)
                    // so legacy GPUs (such as P100 PCIe) retain their board-specific CE maps.
                    if f.arch()[0] == 0x140 {
                        if let Some(mapping) = ce_words.and_then(|words| {
                            nv_rs_core::rmapi::providers::kernel_ce::CeMapping::from_registers_for_arch(
                                f.arch(),
                                &words,
                            )
                        }) {
                            f.ce = nv_rs_core::rmapi::gpu::CeState::Loaded(mapping);
                        } else {
                            // Post-switch snapshot failed: invalidate any stale pre-switch mapping
                            // and block topology-dependent CE queries / copy-class admission until
                            // a subsequent on-demand refresh publishes a verified mapping.
                            f.ce = nv_rs_core::rmapi::gpu::CeState::Invalidated;
                        }
                    }
                }
            });
            ANY_CE_INVALIDATED =
                node.gpus.any_ce_invalidated() || engines.any_ce_topology_pending();
        } else if node.gpus.invalidate_gv100_ce_from_earlier_runtime(gpu_id) {
            // Reactivated without `nvlink_ready`: a GV100 map published by an earlier runtime,
            // or one parked while `Invalidated`, is re-read from the live CE registers now that
            // the engine is active again; a failed read keeps it `Invalidated` (#500).
            refresh_invalidated_ce_states(node);
        }
        let mut gv100_reg: Option<([u8; 16], u32, bool)> = None;
        if let Some(f) = node.gpus.facts_mut(gpu_id) {
            f.gv100_gr_static_info_loaded =
                (&*ptr::addr_of!(LIVE_ENGINES)).by_gpu(gpu_id).is_some();
            let rd = |off: u64| -> u32 {
                let mut v = 0u32;
                let _ = nv_rs_pci_read32(pci, off, &mut v);
                v
            };
            let try_rd = |off: u64| -> Option<u32> {
                let mut v = 0u32;
                if nv_rs_pci_read32(pci, off, &mut v) != 0 {
                    return None;
                }
                Some(v)
            };
            let uuid =
                nv_rs_core::rmapi::gpu::try_compute_gpu_uuid_from_fuses(try_rd).unwrap_or(f.uuid);
            f.uuid = uuid;
            refresh_live_fb_geometry(f, &rd);
            if let Some((bver, oem)) = nv_rs_core::rmapi::nvml_ctrl::read_prom_bios_version(&rd) {
                f.bios_version = bver;
                f.bios_oem_version = oem;
            }
            f.vbios_clocks = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_clocks(&rd);
            f.perf_test_spec = nv_rs_core::rmapi::nvml_ctrl::read_prom_perf_test_spec(&rd);
            refresh_live_pcie_link_caps(f, pci);
            populate_live_inforom(pci, &mut f.props);
            // Read NV_PFB_FBPA_ECC_CONTROL (0x9a_050c, same register as attach slot 22)
            // before selecting ECC-on vs ECC-off InfoROM PBL retired PFNs (#1683).
            let ecc_ctl = rd(0x9a_050c);
            if (ecc_ctl >> 20) != 0xbad && ecc_ctl != u32::MAX {
                f.ecc_enabled = (ecc_ctl & 1) != 0;
            }
            gv100_reg = Some((uuid, f.pci_device_id, f.ecc_enabled));
        }
        if let Some((uuid, pci_device_id, gv100_ecc_enabled)) = gv100_reg {
            if let Err(err) =
                apply_live_inforom_retired_pages(node, gpu_id, gv100_ecc_enabled, pci, true)
            {
                let _ = deactivate_runtime(pci);
                return Err(err);
            }
            let (pdev_cookie, bar0_vaddr) = pci_dev_and_bar0_vaddr(pci);
            let (fault_ring_cpu, fault_ring_size) = (*ptr::addr_of!(LIVE_ENGINES))
                .by_gpu(gpu_id)
                .map_or((0usize, 0u32), |e| {
                    (e.fault_ring_cpu as usize, e.fault_ring_entries * 32)
                });
            crate::uvm_interface_ffi::register_live_gv100(
                gpu_id,
                uuid,
                pci_device_id,
                clamped_vram,
                pdev_cookie,
                bar0_vaddr,
                fault_ring_cpu,
                fault_ring_size,
                (pma_base, pma_limit),
            );
            crate::modeset_ffi::register_live_gpu(gpu_id);
        }
        if let Some(instance) = node.gpus.instance_of(gpu_id) {
            node.cache.flush(instance as u8);
        }
    }
    Ok(())
}

/// Refreshes live PCIe Link Capabilities and Link Control/Status from PCIe config space
/// (reusing `Ga10xGpu::link_caps_for_pci`) for pre-GSP GPUs.
#[cfg(not(nv_rs_edu_guest))]
fn refresh_live_pcie_link_caps(
    facts: &mut nv_rs_core::rmapi::gpu::GpuFacts,
    pci: *mut core::ffi::c_void,
) {
    let caps = crate::ga10x::Ga10xGpu::link_caps_for_pci(pci);
    facts.pcie_link_caps = (caps.gpu != 0 && caps.gpu_ctrl_status != 0).then_some(caps);
}

/// Refreshes live per-GPU temperature, clocks, hardware GPU/memory
/// utilization, rail voltage, and hardware board power draw into `GpuFacts`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn update_live_telemetry(
    pci: *mut core::ffi::c_void,
    mclk_khz: u32,
    hw_util: Option<(u32, u32)>,
    hw_power_mw: Option<u32>,
    hw_volt_uv: Option<u32>,
) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        if pci.is_null() {
            return;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        let node = &mut *node_ptr;
        let Some(f) = node.gpus.facts_mut(gpu_id) else {
            return;
        };
        refresh_live_pcie_link_caps(f, pci);
        let rd = |off: u64| -> u32 {
            let mut v = 0u32;
            let _ = nv_rs_pci_read32(pci, off, &mut v);
            v
        };
        // Fail-safe (#141): no usable reading clears a stale temperature.
        let sensor = nv_rs_core::gpu::thermal_power::DieSensor::for_pmc_boot0(f.boot0);
        let temp_reading =
            nv_rs_core::gpu::thermal_power::die_temperature_celsius(sensor, |reg| {
                rd(u64::from(reg))
            });
        let bar0_ok = temp_reading.is_some();
        f.temp_celsius = temp_reading.unwrap_or(0);
        let mut pwm0 = 0u32;
        let mut pwm1 = 0u32;
        f.live_fan_pwm_fxp16 = if nv_rs_pci_read32(
            pci,
            u64::from(nv_rs_core::gpu::fan_cooler::NV_THERM_PWM0_SHARED),
            &mut pwm0,
        ) == 0
            && nv_rs_pci_read32(
                pci,
                u64::from(nv_rs_core::gpu::fan_cooler::NV_THERM_PWM1_SHARED),
                &mut pwm1,
            ) == 0
        {
            nv_rs_core::gpu::fan_cooler::read_live_pwm_fxp16(pwm0, pwm1)
        } else {
            None
        };
        let mut cur_gpc_khz = None;
        if matches!(f.arch()[0], 0x110 | 0x120) {
            let clocks = nv_rs_core::gpu::maxwell_clock::live_core_clocks_khz(|off| {
                let mut v = 0;
                (nv_rs_pci_read32(pci, u64::from(off), &mut v) == 0).then_some(v)
            });
            cur_gpc_khz = clocks.gpc_khz;
            if let Some(khz) = clocks.gpc_khz {
                f.live_gpc_khz = khz;
            }
            if let Some(khz) = clocks.xbar_khz {
                f.live_xbar_khz = khz;
            }
            if let Some(khz) = clocks.sys_khz {
                f.live_sys_khz = khz;
            }
            if let Some(khz) = clocks.nvd_khz {
                f.live_nvd_khz = khz;
            }
        } else {
            let read_nafll_khz = |reg: u64| -> Option<u32> {
                let v = rd(reg);
                if (v >> 20) == 0xbad || v == u32::MAX {
                    return None;
                }
                let ndiv = (v >> 4) & 0x1ff;
                if (40..=300).contains(&ndiv) {
                    Some(ndiv * 7_500)
                } else {
                    None
                }
            };
            cur_gpc_khz = read_nafll_khz(0x13_2a58);
            if let Some(khz) = cur_gpc_khz {
                f.live_gpc_khz = khz;
            }
            if let Some(khz) = read_nafll_khz(0x13_6458) {
                f.live_xbar_khz = khz;
            }
            if let Some(khz) = read_nafll_khz(0x13_6e58) {
                f.live_sys_khz = khz;
            }
            if let Some(khz) = read_nafll_khz(0x13_6658) {
                f.live_nvd_khz = khz;
            }
        }
        let mut invalidate_hwmon_mem_clk = false;
        if mclk_khz >= 400_000 {
            f.live_mclk_khz = mclk_khz;
            f.live_mclk_observed = true;
        } else if mclk_khz == 0 {
            use nv_rs_core::gpu::legacy_hal::chip::{profile_for_arch_impl, ChipId};

            let boot_id = nv_rs_core::gpu::chip_arch::BootId::decode(f.boot0, 0);
            let profile =
                profile_for_arch_impl((boot_id.boot0_arch >> 4) as u8, boot_id.boot0_impl as u8);
            let live_mclk_khz = match profile.map(|p| p.id) {
                Some(
                    ChipId::Gm107
                    | ChipId::Gm108
                    | ChipId::Gm200
                    | ChipId::Gm204
                    | ChipId::Gm206,
                ) => nv_rs_core::gpu::gm107_clock::live_mclk_khz(|off| {
                    let mut v = 0;
                    (nv_rs_pci_read32(pci, u64::from(off), &mut v) == 0).then_some(v)
                }),
                Some(ChipId::Gp100) => {
                    // GP100 HBM2 PLL coefficient at FBPA site 2.
                    nv_rs_core::gpu::hbm_clock::gp100_live_mclk_khz(rd(0x90_9250))
                }
                _ => None,
            };
            if let Some(khz) = live_mclk_khz {
                f.live_mclk_khz = khz;
                f.live_mclk_observed = true;
            } else if boot_id.boot0_arch == 0x140 && boot_id.boot0_impl == 0 {
                // GV100 passes `mclk_khz == 0` when `HbmSession` is in `ClockUnknown` /
                // `SurveyFailed` (e.g. awaiting deferred rollback): invalidate the stored
                // frequency and hwmon memory-clock sample so neither `GpuFacts` nor
                // `mem_clock_mhz` re-publishes a stale unverified memory clock.
                f.live_mclk_khz = 0;
                f.live_mclk_observed = false;
                invalidate_hwmon_mem_clk = true;
            }
        }
        if let Some(uv) = hw_volt_uv {
            if (500_000..=1_500_000).contains(&uv) {
                f.live_volt_uv = uv;
            }
        } else if let Some(vp) = f.vbios_volt_pwm {
            if let Some(uv) = vp.live_volt_uv(&rd) {
                f.live_volt_uv = uv;
            }
        }
        let _util = if let Some((gpu_pct, mem_pct)) = hw_util {
            f.live_gpu_util_pct = gpu_pct.min(100);
            f.live_mem_util_pct = mem_pct.min(100);
            f.live_gpu_util_pct
        } else {
            let busy = nv_rs_core::gpu::thermal_power::gr_fallback_busy(
                rd(0x00_0200),
                rd(0x40_9b00),
                rd(0x40_0700),
                rd(0x00_2640),
            );
            let sample = if busy { 100u32 } else { 0u32 };
            let u = (f.live_gpu_util_pct + sample) / 2;
            f.live_gpu_util_pct = u;
            u
        };
        if let Some(mw) = hw_power_mw.filter(|mw| (100..=450_000).contains(mw)) {
            f.live_power_mw = mw;
        } else {
            f.live_power_mw = 0;
        }
        #[cfg(test)]
        let _ = invalidate_hwmon_mem_clk;
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn nv_rs_hwmon_invalidate_mem_clk(gpu_id: u32);
            }
            if invalidate_hwmon_mem_clk {
                nv_rs_hwmon_invalidate_mem_clk(gpu_id);
            }
            let mut sample = nv_rs_core::gpu::hwmon_telemetry::HwmonSample::from_optional_readings(
                Some(f.temp_celsius.max(0) as u32),
                Some(f.live_power_mw),
                Some(f.live_gpc_khz),
                Some(f.live_mclk_khz),
                Some(f.live_gpu_util_pct),
                Some(f.live_mem_util_pct),
            )
            .with_volt_uv(f.live_volt_uv);
            if bar0_ok {
                let low_power = live_pstate_low_power_for(gpu_id).unwrap_or(f.live_pstate_low_power);
                let pstate = if low_power {
                    Some(nv_rs_core::rmapi::gpu::GpuFacts::pstate_index_for(true, 0))
                } else {
                    cur_gpc_khz
                        .map(|khz| nv_rs_core::rmapi::gpu::GpuFacts::pstate_index_for(false, khz))
                };
                if let Some(pstate) = pstate {
                    sample = sample.with_pstate(pstate);
                }
            }
            nv_rs_hwmon_update_sample(gpu_id, &sample);
        }
    }
}

/// Returns the VBIOS-discovered INA3221 configuration for `pci`, acquiring
/// `nv_rs_rmapi_node_lock` (after the caller's `nv_rs_rm_api_lock`) so concurrent
/// GPU removal cannot race with reading `node.gpus`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn legacy_ina3221_config(
    pci: *mut core::ffi::c_void,
) -> Option<nv_rs_core::rmapi::nvml_ctrl::VbiosIna3221> {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
        }
        if pci.is_null() {
            return None;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return None;
        }
        nv_rs_rmapi_node_lock();
        let cfg = if RMAPI_NODE_PTR.is_null() {
            None
        } else {
            (*RMAPI_NODE_PTR).gpus.facts(gpu_id).and_then(|f| f.vbios_ina3221)
        };
        nv_rs_rmapi_node_unlock();
        cfg
    }
}

#[cfg(not(nv_rs_edu_guest))]
unsafe fn read_p4_ce_topology(
    pci: *mut core::ffi::c_void,
) -> Option<nv_rs_core::rmapi::providers::kernel_ce::Gp104Topology> {
    use nv_rs_core::{mmu::engine_discovery::Topology, rmapi::providers::kernel_ce::Gp104Topology};
    let scratch = crate::nvdec_bringup::Storage::zeroed(core::mem::size_of::<Topology>())
        .filter(|storage| storage.aligned_for::<Topology>())?;
    // All-zero is a valid empty Topology. The allocation is exclusive and outlives the read.
    let table = unsafe { scratch.pointer.cast::<Topology>().as_mut() };
    unsafe { crate::gpu::with_pci_registers(pci, |io| Gp104Topology::read(io, table).ok()) }
}

/// Activates a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`) pre-GSP live engine
/// using real hardware-probed `vram_bytes` (`_nv041678rm`: `0x1183a4 << 20`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn activate_legacy_runtime(
    pci: *mut core::ffi::c_void,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    main_ctx_size: u64,
    vram_bytes: u64,
    vram_probed: bool,
) -> Result<(), i32> {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return Err(-19);
        }
        let node = &mut *node_ptr;
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return Err(-19);
        }
        // GP100 sizes arrive from the caller already admitted (physical probe
        // present, at least 256 MiB) and clamped; they are passed through
        // unchanged - the synthetic 16 GiB fallback must never re-promote an
        // admitted GP100 size. Other legacy chips keep the historical
        // fallback for sizes below 256 MiB.
        let raw_vram = nv_rs_core::mmu::vram::legacy_raw_vram(profile.id, vram_bytes);
        let total_vram = nv_rs_core::mmu::vram::clamp_vram_bytes(
            raw_vram,
            crate::adapter_start::effective_vram_limit_mb(pci),
        );
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).activate_legacy(
            gpu_id,
            pci,
            profile,
            main_ctx_size,
            total_vram,
            vram_probed,
        )?;
        let (_legacy_cursor, legacy_floor, legacy_video_last) =
            nv_rs_core::mmu::vram::legacy_vram_window(total_vram);
        // The RM user heap stops below the UVM bridge's PMA window, if the window is on.
        let (legacy_video_last, legacy_pma_base, legacy_pma_limit) =
            nv_rs_core::mmu::vram::uvm_pma_layout(
                nv_rs_uvm_pma_window_enabled(),
                legacy_floor,
                legacy_video_last,
            );
        let mut legacy_uuid = [0u8; 16];
        let mut legacy_pci_dev_id = 0u32;
        let mut legacy_arch = if profile.id.is_pascal() { 0x130u32 } else { 0x120u32 };
        let mut legacy_impl = 0u32;
        let mut legacy_ecc = false;
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            if facts.pci_device_id == 0x1bb3_10de && matches!(facts.arch(), [0x130, 4, _]) {
                facts.gp104_topology = read_p4_ce_topology(pci);
            }
            let rd = |off: u64| -> u32 {
                let mut v = 0u32;
                let _ = nv_rs_pci_read32(pci, off, &mut v);
                v
            };
            let try_rd = |off: u64| -> Option<u32> {
                let mut v = 0u32;
                if nv_rs_pci_read32(pci, off, &mut v) != 0 {
                    return None;
                }
                Some(v)
            };
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion {
                base: 0,
                last: legacy_video_last,
            });
            facts.vram_total_bytes = total_vram;
            facts.uuid = nv_rs_core::rmapi::gpu::try_compute_gpu_uuid_from_fuses(try_rd)
                .unwrap_or([core::hint::black_box(0u8); 16]);
            // A record from an earlier activation must not survive a failed read below.
            facts.perf_test_spec = None;
            let mut vbios_pwr_limits = None;
            if let Some((bver, oem)) = nv_rs_core::rmapi::nvml_ctrl::read_prom_bios_version(&rd) {
                facts.bios_version = bver;
                facts.bios_oem_version = oem;
                facts.vbios_clocks = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_clocks(&rd);
                facts.perf_test_spec =
                    nv_rs_core::rmapi::nvml_ctrl::read_prom_perf_test_spec(&rd);
                facts.vbios_ecc_capable =
                    nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ecc_capable(&rd);
                facts.vbios_volt_pwm =
                    nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_volt_pwm_v50(&rd);
                vbios_pwr_limits = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_pwr_limits(&rd);
                facts.vbios_ina3221 = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ina3221(&rd);
            } else {
                // Keep BAR0 P0 clock and ECC facts when `read_prom_bios_version(&rd)` fails
                // (their BIT tokens do not require the `0x42` version token) unless the ACPI
                // `_ROM` fallback succeeds and provides them.
                let mut acpi_ok = false;
                if let Some(mut page) = crate::devinit_bringup::HeapBuf::alloc(4096) {
                    unsafe extern "C" {
                        fn nv_rs_rom_acpi_read(
                            pci: *mut core::ffi::c_void,
                            offset: u32,
                            bytes: u32,
                            destination: *mut core::ffi::c_void,
                            status: *mut u32,
                        ) -> i32;
                    }
                    let mut acpi_cache =
                        nv_rs_core::rmapi::nvml_ctrl::CachedPromPage::new(page.as_mut_slice());
                    let acpi_fetch = |pg: u32, dst: &mut [u8]| {
                        let mut st = 0xffffu32;
                        let rc =
                            nv_rs_rom_acpi_read(pci, pg, 4096, dst.as_mut_ptr().cast(), &mut st);
                        rc == 0 && st == 0
                    };
                    let acpi_bver = nv_rs_core::rmapi::nvml_ctrl::read_prom_bios_version(|addr| {
                        acpi_cache.read32(addr, acpi_fetch)
                    });
                    if !acpi_cache.take_read_failure()
                        && let Some((bver, oem)) = acpi_bver
                    {
                        facts.bios_version = bver;
                        facts.bios_oem_version = oem;
                        let acpi_clocks =
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_p0_clocks(|addr| {
                                acpi_cache.read32(addr, acpi_fetch)
                            });
                        let acpi_clocks = if acpi_cache.take_read_failure() {
                            None
                        } else {
                            acpi_clocks
                        };
                        facts.vbios_clocks = acpi_clocks.or_else(|| {
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_p0_clocks(&rd)
                        });
                        let acpi_ecc =
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ecc_capable(|addr| {
                                acpi_cache.read32(addr, acpi_fetch)
                            });
                        let acpi_ecc = if acpi_cache.take_read_failure() {
                            None
                        } else {
                            acpi_ecc
                        };
                        facts.vbios_ecc_capable = acpi_ecc.or_else(|| {
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ecc_capable(&rd)
                        });
                        // Last, and on its own: it may replace the cached page, and a failed fetch
                        // here must not cost the clocks or the ECC gate read above.
                        let acpi_boost =
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_vpstate_v10_boost_khz(
                                |addr| acpi_cache.read32(addr, acpi_fetch),
                            );
                        let acpi_boost = if acpi_cache.take_read_failure() {
                            None
                        } else {
                            acpi_boost
                        };
                        let boost = acpi_boost.or_else(|| {
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_vpstate_v10_boost_khz(&rd)
                        });
                        facts.vbios_clocks = nv_rs_core::rmapi::nvml_ctrl::with_vpstate_v10_boost(
                            facts.vbios_clocks,
                            boost,
                        );
                        let acpi_volt =
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_volt_pwm_v50(|addr| {
                                acpi_cache.read32(addr, acpi_fetch)
                            });
                        let acpi_volt = if acpi_cache.take_read_failure() {
                            None
                        } else {
                            acpi_volt
                        };
                        facts.vbios_volt_pwm = acpi_volt.or_else(|| {
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_volt_pwm_v50(&rd)
                        });
                        let acpi_pwr = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_pwr_limits(
                            |addr| acpi_cache.read32(addr, acpi_fetch),
                        );
                        let acpi_pwr = if acpi_cache.take_read_failure() {
                            None
                        } else {
                            acpi_pwr
                        };
                        vbios_pwr_limits = acpi_pwr.or_else(|| {
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_pwr_limits(&rd)
                        });
                        let acpi_ina =
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ina3221(|addr| {
                                acpi_cache.read32(addr, acpi_fetch)
                            });
                        let acpi_ina = if acpi_cache.take_read_failure() {
                            None
                        } else {
                            acpi_ina
                        };
                        facts.vbios_ina3221 = acpi_ina.or_else(|| {
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ina3221(&rd)
                        });
                        let acpi_oc = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_factory_oc(
                            |addr| acpi_cache.read32(addr, acpi_fetch),
                        );
                        let acpi_oc = if acpi_cache.take_read_failure() {
                            None
                        } else {
                            acpi_oc
                        };
                        let factory_oc = acpi_oc.or_else(|| {
                            nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_factory_oc(&rd)
                        });
                        facts.vbios_clocks = nv_rs_core::rmapi::nvml_ctrl::with_factory_oc(
                            facts.vbios_clocks,
                            factory_oc,
                        );
                        acpi_ok = true;
                    }
                }
                if !acpi_ok {
                    facts.vbios_clocks =
                        nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_clocks(&rd);
                    facts.vbios_ecc_capable =
                        nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ecc_capable(&rd);
                    facts.vbios_volt_pwm =
                        nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_volt_pwm_v50(&rd);
                    vbios_pwr_limits =
                        nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_pwr_limits(&rd);
                    facts.vbios_ina3221 =
                        nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ina3221(&rd);
                }
            }
            let has_user_override = gpu_power_limit_mw(gpu_id) != 0;
            if let Some(limits) = vbios_pwr_limits {
                facts.set_vbios_pwr_limits(limits, has_user_override);
                set_gpu_vbios_power_limits(gpu_id, limits.min_mw, limits.default_mw, limits.max_mw);
            } else {
                facts.clear_vbios_pwr_limits(has_user_override);
                clear_gpu_vbios_power_limits(gpu_id, facts.arch(), facts.pci_device_id);
            }
            if facts.is_gp100() && facts.pci_device_id >> 16 == 0x15f8 {
                // Set on every activation: an unreadable SKU must not keep the one an earlier
                // activation of this record read, so it falls back to "896".
                facts.vbios_chip_sku =
                    nv_rs_core::rmapi::nvml_ctrl::read_prom_chip_sku(&rd).unwrap_or([0; 4]);
                facts.gp100_inforom = None;
                // SAFETY: activation runs under the RM API lock; a slot belongs to one GPU id
                // and is only written here.
                if let Some(slot) = gp100_inforom_slot(gpu_id) {
                    let ir = &mut (*ptr::addr_of_mut!(GP100_INFOROM))[slot];
                    // A failed PCI read gives a priv error word, which stops the reader,
                    // instead of the zero `rd` would give.
                    let inforom_rd = |off: u64| try_rd(off).unwrap_or(0xbad0_0000);
                    if nv_rs_core::gpu::gp100_inforom::read_into(inforom_rd, ir) {
                        facts.gp100_inforom = Some(&*ir);
                    }
                }
            }
            // Read NV_PFB_FBPA_ECC_CONTROL (0x9a_050c, same register as attach slot 22)
            // for both Maxwell and Pascal so UVM receives the live ECC state at registration.
            let ecc_ctl = rd(0x9a_050c);
            if (ecc_ctl >> 20) != 0xbad && ecc_ctl != u32::MAX {
                facts.ecc_enabled = (ecc_ctl & 1) != 0;
            }
            if facts.is_gp100() && facts.pci_device_id >> 16 == 0x15f8 {
                use nv_rs_core::rmapi::gpu::gp100_pdi_from_fuses;
                facts.gp100_pdi = try_rd(0x2_1344)
                    .zip(try_rd(0x2_1358))
                    .and_then(|(low, high)| gp100_pdi_from_fuses(low, high));
            }
            refresh_live_fb_geometry(facts, &rd);
            refresh_live_pcie_link_caps(facts, pci);
            populate_live_inforom(pci, &mut facts.props);
            legacy_uuid = facts.uuid;
            legacy_pci_dev_id = facts.pci_device_id;
            let [arch, imp, _] = facts.arch();
            if arch != 0 {
                legacy_arch = arch;
                legacy_impl = imp;
            }
            legacy_ecc = facts.ecc_enabled;
        }
        let (legacy_ecc_enabled, is_gp100) = node
            .gpus
            .facts(gpu_id)
            .map_or((false, false), |f| (f.ecc_enabled, f.is_gp100()));
        if let Err(err) =
            apply_live_inforom_retired_pages(node, gpu_id, legacy_ecc_enabled, pci, is_gp100)
        {
            let _ = deactivate_runtime(pci);
            return Err(err);
        }
        if let Some(instance) = node.gpus.instance_of(gpu_id) {
            node.cache.flush(instance as u8);
        }
        let legacy_family = nv_rs_core::gpu::chip_arch::ArchFamily::from_boot0_arch(legacy_arch)
            .unwrap_or(if profile.id.is_pascal() {
                nv_rs_core::gpu::chip_arch::ArchFamily::Pascal
            } else {
                nv_rs_core::gpu::chip_arch::ArchFamily::Maxwell2
            });
        let (legacy_pdev_cookie, legacy_bar0_vaddr) = pci_dev_and_bar0_vaddr(pci);
        crate::uvm_interface_ffi::register_live_legacy_gpu(
            gpu_id,
            legacy_uuid,
            legacy_pci_dev_id,
            total_vram,
            legacy_family,
            legacy_arch,
            legacy_impl,
            legacy_ecc,
            legacy_pdev_cookie,
            legacy_bar0_vaddr,
            (legacy_pma_base, legacy_pma_limit),
        );
        crate::modeset_ffi::register_live_gpu(gpu_id);
        if (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .is_some_and(|engine| engine.has_pascal_userd_bar1())
        {
            unsafe extern "C" {
                fn nv_rs_rmapi_runtime_userd_ready(gpu_id: u32, verified_pm_resume: bool);
            }
            nv_rs_rmapi_runtime_userd_ready(gpu_id, false);
        }
    }
    Ok(())
}

#[cfg(not(nv_rs_edu_guest))]
unsafe fn with_runtime_bar1_engines<T>(run: impl FnOnce(&mut LiveEnginePool) -> T) -> T {
    unsafe extern "C" {
        fn nv_rs_rm_api_lock();
        fn nv_rs_rm_api_unlock();
    }
    unsafe { nv_rs_rm_api_unlock() };
    let result = with_uvm_backing(|engines, _| run(engines));
    unsafe { nv_rs_rm_api_lock() };
    result
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn reserve_runtime_bar1(pci: *mut core::ffi::c_void) -> Result<usize, i32> {
    unsafe extern "C" {
        fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
    }
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    if gpu_id == u32::MAX {
        return Err(-19);
    }
    let generation = crate::gpu_registry::generation_for_pci(pci).ok_or(-19)?;
    unsafe { with_runtime_bar1_engines(|engines| engines.reserve_runtime_bar1(gpu_id, generation)) }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn complete_runtime_bar1(
    slot: usize,
    deferred: Option<crate::bar1_bringup::DeferredRuntimeHold>,
) {
    unsafe { with_runtime_bar1_engines(|engines| engines.complete_runtime_bar1(slot, deferred)) };
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn confirm_runtime_bar2_disabled(slot: usize) {
    unsafe { with_runtime_bar1_engines(|engines| engines.confirm_runtime_bar2_disabled(slot)) };
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn deactivate_runtime_gpu(gpu_id: u32, engines: &mut LiveEnginePool) -> bool {
    let gsp_retired = crate::gsp_bringup::teardown_gsp_rm(gpu_id);
    let engines_retired = engines.deactivate_gpu(gpu_id);
    gsp_retired && engines_retired
}

/// Deactivates the live GV100/legacy/GSP-RM engine before teardown.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock` (e.g. `ApiGuard`). Releases `nv_rs_rm_api_lock` before
/// acquiring `nv_rs_rmapi_lock` to preserve lock ordering with `ga10x::open`, then re-acquires
/// `nv_rs_rm_api_lock` before returning so the caller's guard remains balanced.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn deactivate_runtime(pci: *mut core::ffi::c_void) -> Result<(), i32> {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_rm_api_lock();
            fn nv_rs_rm_api_unlock();
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id != u32::MAX {
            nv_rs_rm_api_unlock();
            unsafe extern "C" {
                fn nv_rs_rmapi_revoke_runtime_userd(gpu_id: u32, pm_lost: bool);
            }
            nv_rs_rmapi_revoke_runtime_userd(gpu_id, false);
            nv_rs_rmapi_node_lock();
            let node_ptr = RMAPI_NODE_PTR;
            if !node_ptr.is_null() {
                let node = &mut *node_ptr;
                node.classes.channels.clear_deferred_instances(gpu_id);
                node.recover_mem_mapper_map_pins(
                    &mut KernelOs,
                    &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                    gpu_id,
                    false,
                );
                // Release kernel `ioremap_wc` dynamic BAR1 mappings and remove stale dynamic
                // BAR1 mapping records before hardware teardown reclaims the BAR1 aperture,
                // so a later re-activation can neither alias a stale kernel `ioremap` nor
                // collide with recycled cookies/addresses.
                node.classes
                    .memory
                    .release_bar1_mappings_for_gpu(&mut KernelOs, gpu_id);
            }
            let retired = deactivate_runtime_gpu(gpu_id, &mut *ptr::addr_of_mut!(LIVE_ENGINES));
        #[cfg(all(not(nv_rs_edu_guest), not(feature = "host"), not(test)))]
        {
            unsafe extern "C" {
                fn nv_rs_rmapi_purge_pgraph_rc_gpu(gpu_id: u32);
            }
            nv_rs_rmapi_purge_pgraph_rc_gpu(gpu_id);
        }
            if !node_ptr.is_null() {
                let node = &mut *node_ptr;
                if let Some(facts) = node.gpus.facts_mut(gpu_id) {
                    facts.gv100_gr_static_info_loaded = false;
                    facts.video = None;
                    facts.gp104_topology = None;
                }
            }
            nv_rs_rmapi_node_unlock();
            nv_rs_rm_api_lock();
            if !retired {
                return Err(-5);
            }
            crate::uvm_interface_ffi::reclaim_retired_engine_backings();
        }
        Ok(())
    }
}

/// Issues an exact GV100 GPU MMU TLB invalidate (`0x100cb8/0x100cec/0x100cbc`) + FB flush
/// on `gpu_id` (or all active GPUs if `gpu_id == 0`). Caller must hold `nv_rs_rmapi_lock`.
/// False: a GA10x flush timed out, or this GPU is not on that path and the pre-GSP flush did
/// not succeed, so it may still walk entries just cleared.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn flush_gpu_tlb(gpu_id: u32, pdb_phys: u64) -> bool {
    unsafe {
        if gpu_id == 0 {
            // Broadcast flush: invalidate both GSP-RM and Pre-GSP GPUs so mixed
            // Pre-GSP (GV100) + GSP-RM (Turing–Blackwell) hosts never skip either side (#127).
            crate::gsp_route::ga10x_flush_all();
            (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).flush_gpu_tlb_all(pdb_phys);
            return true;
        }
        match crate::gsp_route::ga10x_flush(gpu_id) {
            Some(ok) => ok,
            None => flush_gpu_tlb_checked(gpu_id, pdb_phys).is_ok(),
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn flush_gpu_tlb_checked(
    gpu_id: u32,
    pdb_phys: u64,
) -> Result<(), nv_rs_abi::NvStatus> {
    use nv_rs_core::rmapi::status;

    match crate::gsp_route::ga10x_flush(gpu_id) {
        Some(true) => Ok(()),
        Some(false) => Err(status::TIMEOUT),
        None => unsafe { &mut *ptr::addr_of_mut!(LIVE_ENGINES) }
            .by_gpu_mut(gpu_id)
            .ok_or(status::INVALID_STATE)?
            .flush_tlb_checked(pdb_phys),
    }
}

/// [`flush_gpu_tlb`] for a caller that must know the invalidate completed: `true` when it issued at least one
/// invalidate and every one completed; `false` when one timed out or a register access failed
/// (`gsp_route::ga10x_flush` gives `Some(false)`, `LiveEnginePool::flush_gpu_tlb_completed` `(true, false)`), or when
/// no GPU it drives matched `gpu_id`. Caller must hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn flush_gpu_tlb_completed(gpu_id: u32, pdb_phys: u64) -> bool {
    unsafe {
        let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
        if gpu_id == 0 {
            let (gsp_issued, gsp_completed) = crate::gsp_route::ga10x_flush_all();
            let (issued, completed) = engines.flush_gpu_tlb_completed(0, pdb_phys);
            return (gsp_issued || issued) && gsp_completed && completed;
        }
        if let Some(completed) = crate::gsp_route::ga10x_flush(gpu_id) {
            return completed;
        }
        let (issued, completed) = engines.flush_gpu_tlb_completed(gpu_id, pdb_phys);
        issued && completed
    }
}

/// Non-blocking variant of [`flush_gpu_tlb`] for `.mmap` / `vm_ops->close` paths that hold
/// `mmap_lock` and cannot acquire `nv_rs_rmapi_lock` blocking without AB-BA inversion.
/// Returns `true` if the flush ran, or `false` if `nv_rs_rmapi_lock` was busy or the flush
/// timed out ([`flush_gpu_tlb`]) (caller defers).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn flush_gpu_tlb_trylock(gpu_id: u32, pdb_phys: u64) -> bool {
    unsafe extern "C" {
        fn nv_rs_rmapi_node_trylock() -> i32;
        fn nv_rs_rmapi_node_unlock();
    }
    unsafe {
        if nv_rs_rmapi_node_trylock() == 0 {
            return false;
        }
        let flushed = flush_gpu_tlb(gpu_id, pdb_phys);
        nv_rs_rmapi_node_unlock();
        flushed
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_create_vas(gpu_id: u32) -> Option<(u64, u64, u64)> {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        let (lifetime, engine) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).uvm_engine(gpu_id)?;
        let (pde3, pde0) = engine.uvm_create_vas()?;
        Some((pde3, pde0, lifetime))
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_create_vas(_gpu_id: u32) -> Option<(u64, u64, u64)> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_map_range(
    gpu_id: u32,
    lifetime: u64,
    pde3: u64,
    pde0: u64,
    va_base: u64,
    phys_base: u64,
    bytes: u64,
    is_video: bool,
) -> Option<Result<(), nv_rs_abi::NvStatus>> {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .uvm_engine_with_lifetime(gpu_id, lifetime)?
            .uvm_map_range(pde3, pde0, va_base, phys_base, bytes, is_video)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_map_range(
    _gpu_id: u32,
    _lifetime: u64,
    _pde3: u64,
    _pde0: u64,
    _va_base: u64,
    _phys_base: u64,
    _bytes: u64,
    _is_video: bool,
) -> Option<Result<(), nv_rs_abi::NvStatus>> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_unmap_range(
    gpu_id: u32,
    lifetime: u64,
    pde3: u64,
    pde0: u64,
    va_base: u64,
    bytes: u64,
    extra_tlb_pde3: u64,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).uvm_engine_with_lifetime(gpu_id, lifetime) {
            Some(eng) => eng.uvm_unmap_range(pde3, pde0, va_base, bytes, extra_tlb_pde3),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_unmap_range(
    _gpu_id: u32,
    _lifetime: u64,
    _pde3: u64,
    _pde0: u64,
    _va_base: u64,
    _bytes: u64,
    _extra_tlb_pde3: u64,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn uvm_hw_map_pages(
    backing: UvmSysmemBacking,
    va_base: u64,
    page_phys: &[u64],
) -> Option<Result<(), nv_rs_abi::NvStatus>> {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .uvm_engine_with_lifetime(backing.gpu_id, backing.lifetime)?
            .uvm_map_pages(backing.pde3, backing.pde0, va_base, page_phys)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn uvm_hw_map_pages(
    _backing: UvmSysmemBacking,
    _va_base: u64,
    _page_phys: &[u64],
) -> Option<Result<(), nv_rs_abi::NvStatus>> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn uvm_retire_sysmem(
    backing: UvmSysmemBacking,
    va: u64,
    bytes: u64,
    active_pde3: u64,
) -> bool {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).uvm_retire_sysmem(backing, va, bytes, active_pde3)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn uvm_retire_sysmem(
    _backing: UvmSysmemBacking,
    _va: u64,
    _bytes: u64,
    _active_pde3: u64,
) -> bool {
    true
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_bind_ce_channel(
    gpu_id: u32,
    lifetime: u64,
    hw_chid: u32,
    pde3: u64,
    gpfifo_va: u64,
    gpfifo_entries: u32,
    userd_phys: u64,
) -> Result<u64, (nv_rs_abi::NvStatus, Option<u64>)> {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .uvm_engine_with_lifetime(gpu_id, lifetime)
            .ok_or((nv_rs_core::rmapi::status::INVALID_STATE, None))?
            .uvm_bind_ce_channel(hw_chid, pde3, gpfifo_va, gpfifo_entries, userd_phys)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_bind_ce_channel(
    _gpu_id: u32,
    _lifetime: u64,
    _hw_chid: u32,
    _pde3: u64,
    _gpfifo_va: u64,
    _gpfifo_entries: u32,
    _userd_phys: u64,
) -> Result<u64, (nv_rs_abi::NvStatus, Option<u64>)> {
    Err((nv_rs_core::rmapi::status::INVALID_STATE, None))
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_submit_ce_runlist(
    gpu_id: u32,
    lifetime: u64,
    runlist: u32,
    entries: &[(u16, u16, u64, u64)],
) -> nv_rs_abi::NvStatus {
    with_uvm_backing(|engines, node| {
        #[cfg(test)]
        static EMPTY_RUNLISTS: nv_rs_core::rmapi::channel::Table =
            nv_rs_core::rmapi::channel::Table::new();

        let runlists: &dyn nv_rs_core::rmapi::channel::RunlistOwner = match node {
            Some(node) => &node.classes.channels,
            #[cfg(test)]
            None => &EMPTY_RUNLISTS,
            #[cfg(not(test))]
            None => return nv_rs_core::rmapi::status::INVALID_STATE,
        };
        match engines.uvm_engine_with_lifetime(gpu_id, lifetime) {
            Some(eng) => eng.uvm_submit_ce_runlist(runlist, entries, runlists),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    })
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_submit_ce_runlist(
    _gpu_id: u32,
    _lifetime: u64,
    _runlist: u32,
    _entries: &[(u16, u16, u64, u64)],
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_disable_preempt_ce_channel(
    gpu_id: u32,
    lifetime: u64,
    hw_tsg_id: u32,
    hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).uvm_engine_with_lifetime(gpu_id, lifetime) {
            Some(eng) => eng.uvm_disable_preempt_ce_channel(hw_tsg_id, hw_chid),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_disable_preempt_ce_channel(
    _gpu_id: u32,
    _lifetime: u64,
    _hw_tsg_id: u32,
    _hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_finish_unbind_ce_channel(
    gpu_id: u32,
    lifetime: u64,
    hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).uvm_engine_with_lifetime(gpu_id, lifetime) {
            Some(eng) => eng.uvm_finish_unbind_ce_channel(hw_chid),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_finish_unbind_ce_channel(
    _gpu_id: u32,
    _lifetime: u64,
    _hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

/// The RM API lock precedes the node lock when both are needed.
pub(crate) struct RmapiNodeLockGuard;

impl RmapiNodeLockGuard {
    #[inline(always)]
    pub(crate) unsafe fn acquire() -> Self {
        unsafe extern "C" {
            fn nv_rs_rmapi_node_lock();
        }
        unsafe { nv_rs_rmapi_node_lock() };
        Self
    }
}

impl Drop for RmapiNodeLockGuard {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe extern "C" {
            fn nv_rs_rmapi_node_unlock();
        }
        unsafe { nv_rs_rmapi_node_unlock() };
    }
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
mod test_locks {
    std::thread_local! {
        pub(super) static AFTER_UNLOCK: core::cell::Cell<Option<fn()>> = const { core::cell::Cell::new(None) };
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_node_lock() {}

    /// The host has no contention: a try always takes the node mutex.
    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_node_trylock() -> i32 {
        1
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_rmapi_node_unlock() {
        if let Some(hook) = AFTER_UNLOCK.take() {
            hook();
        }
    }
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn test_after_next_node_unlock(hook: fn()) {
    test_locks::AFTER_UNLOCK.set(Some(hook));
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn with_uvm_backing<T>(
    inspect: impl FnOnce(&mut LiveEnginePool, Option<&Node>) -> T,
) -> T {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        inspect(
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            RMAPI_NODE_PTR.as_ref(),
        )
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_rm_space_id(client: u32, handle: u32) -> u64 {
    unsafe { RMAPI_NODE_PTR.as_ref() }.map_or(0, |node| node.classes.space_id_of(client, handle))
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_root_in_use(space_id: u64, gpu_id: u32, root: u64, sysmem: bool) -> bool {
    unsafe { RMAPI_NODE_PTR.as_ref() }
        .is_none_or(|node| node.classes.root_in_use(space_id, gpu_id, root, sysmem))
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_rm_space_handle(
    space_id: u64,
    matches: impl FnMut(u32, u32) -> bool,
) -> Option<(u32, u32)> {
    unsafe { RMAPI_NODE_PTR.as_ref() }?
        .classes
        .space_handle_with(space_id, matches)
}

/// Serializes the hardware root update against runtime deactivation.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_set_page_directory(
    gpu_id: u32,
    lifetime: u64,
    va_space: u64,
    old: UvmPageDirectoryRoot,
    new: UvmPageDirectoryRoot,
    default: UvmPageDirectoryRoot,
    recovery_pde3: u64,
    channel_insts: &[u64],
) -> nv_rs_abi::NvStatus {
    unsafe {
        // The caller (`nv_rs_uvm_iface_set_page_directory`) holds `nv_rs_rmapi_lock`.
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).uvm_engine_with_lifetime(gpu_id, lifetime) {
            Some(eng) => eng.uvm_set_registered_page_directory(
                va_space,
                old,
                new,
                default,
                recovery_pde3,
                channel_insts,
            ),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_set_page_directory(
    _gpu_id: u32,
    _lifetime: u64,
    _va_space: u64,
    _old: UvmPageDirectoryRoot,
    _new: UvmPageDirectoryRoot,
    _default: UvmPageDirectoryRoot,
    _recovery_pde3: u64,
    _channel_insts: &[u64],
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_unset_page_directory(
    gpu_id: u32,
    lifetime: u64,
    va_space: u64,
    old: UvmPageDirectoryRoot,
    default: UvmPageDirectoryRoot,
    recovery_pde3: u64,
    channel_insts: &[u64],
) -> nv_rs_abi::NvStatus {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
        match engines.uvm_engine_with_lifetime(gpu_id, lifetime) {
            Some(eng) => {
                eng.uvm_unset_page_directory(va_space, old, default, recovery_pde3, channel_insts)
            }
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_unset_page_directory(
    _gpu_id: u32,
    _lifetime: u64,
    _va_space: u64,
    _old: UvmPageDirectoryRoot,
    _default: UvmPageDirectoryRoot,
    _recovery_pde3: u64,
    _channel_insts: &[u64],
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

/// Retires abandoned unresolved PD migration records for `va_space` on `gpu_id`.
///
/// Acquires `nv_rs_rmapi_node_lock` (respecting `nv_rs_rm_api_lock` -> `nv_rs_rmapi_node_lock`)
/// so retirement cannot race with `deactivate_runtime`. On an active engine, marks matching
/// records `abandoned` and attempts checked flushes (leaving `abandoned` records retryable on
/// subsequent confirmed invalidations or `deactivate()` if flushes fail transiently). When no
/// active engine exists for `gpu_id`, scopes refusal to retained recovery matching `va_space` or
/// `old_pde3`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_retire_abandoned_pd_migrations(
    gpu_id: u32,
    va_space: u64,
    old_pde3: u64,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let _node_guard = RmapiNodeLockGuard::acquire();
        let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
        if let Some(eng) = engines.by_gpu_mut(gpu_id) {
            return eng.uvm_retire_abandoned_pd_migrations(va_space);
        }
        if engines.mark_inactive_abandoned_and_check_recovery_for_vas(gpu_id, va_space, old_pde3) {
            nv_rs_core::rmapi::status::INVALID_STATE
        } else {
            nv_rs_core::rmapi::status::OK
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_retire_abandoned_pd_migrations(
    _gpu_id: u32,
    _va_space: u64,
    _old_pde3: u64,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_bind_channel_resources(
    client: u32,
    channel: u32,
    resources: &[(u32, u64)],
    lifetime: u64,
    pde3: Option<u64>,
) -> nv_rs_abi::NvStatus {
    use nv_rs_core::rmapi::status;

    unsafe {
        // The caller (`nv_rs_uvm_iface_bind_channel_resources`) holds `nv_rs_rmapi_lock`.
        let gpu_id = match channel_gpu_id(client, channel) {
            Ok(gpu_id) => gpu_id,
            Err(st) => return st,
        };
        if lifetime != 0
            && (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
                .uvm_engine_with_lifetime(gpu_id, lifetime)
                .is_none()
        {
            return status::INVALID_STATE;
        }
        if gpu_id != 0
            && let Some(pde3) = pde3
            && let Some(engine) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id)
        {
            if let Err(st) = engine.uvm_map_global_ctx_in_pde3(pde3) {
                return st;
            }
        }
        let (st, _) = bind_channel_context(client, channel, resources);
        st
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn is_replayable_fault_buffer_enabled() -> bool {
    unsafe { (&*ptr::addr_of!(LIVE_ENGINES)).any_fault_buffer_enabled() }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn is_replayable_fault_buffer_enabled() -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn service_replayable_faults(
    mapper: &mut impl nv_rs_core::uvm::replayable_faults::FaultPageMapper,
) -> Option<(nv_rs_core::uvm::replayable_faults::ServiceSummary, u32)> {
    unsafe { (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).service_all_replayable_faults(mapper) }
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_modeset_register_gpu(
    _gpu_id: u32,
    _domain: u32,
    _bus: u8,
    _slot: u8,
    _function: u8,
    _os_device_ptr: *mut core::ffi::c_void,
) -> bool {
    true
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_modeset_unregister_gpu(_gpu_id: u32) -> bool {
    true
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn service_replayable_faults(
    _mapper: &mut impl nv_rs_core::uvm::replayable_faults::FaultPageMapper,
) -> Option<(nv_rs_core::uvm::replayable_faults::ServiceSummary, u32)> {
    None
}

/// Performs Robust Channel (RC) fault recovery for a cancelled/fatal MMU fault under
/// `nv_rs_rmapi_lock`: disables/preempts the faulting TSG, rebuilds the runlist, clears
/// engine faults, and writes Xid `xid_code` into record 0 of every TSG channel's
use core::sync::atomic::{AtomicU32, Ordering};

/// Updates live BAR0 GV100 FBPA DRAM ECC counts for the GPU owned by `pci`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn update_live_ecc(
    pci: *mut core::ffi::c_void,
    snap: &nv_rs_core::gpu::hbm_clock::FbpaEccSnapshot,
) {
    unsafe extern "C" {
        fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
    }
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        if let Some(f) = (&mut *node_ptr).gpus.facts_mut(gpu_id) {
            f.update_live_ecc_snapshot(&snap.per_fbpa_sbe, &snap.per_fbpa_dbe);
        }
    }
}

/// Per-GPU monotonic instability counters incremented on genuine memory-subsystem instability
/// events (FBPA DRAM ECC SBE/DBE, ECC poison Xids, or CE scrub timeout) so GV100's adaptive
/// HBM2 auto-backoff steps down only the affected GPU and logs the exact trigger reason (#160, #260).
struct HbmInstabilitySlot {
    gpu_id: AtomicU32,
    epoch: AtomicU32,
    reason_mask: AtomicU32,
    /// Bits HBM reclocking itself added to `NV_PFIFO_SCHED_DISABLE` (`0x2630`) and is
    /// responsible for clearing once the HBM clock is verified.
    sched_pause_mask: AtomicU32,
    /// Full mask of runlists that must remain disabled while HBM holds an active pause
    /// or `clock_unknown` is true (including bits originally disabled by RC/CE so RC
    /// cannot re-enable a runlist before the HBM clock is verified).
    sched_guard_mask: AtomicU32,
    clock_unknown: core::sync::atomic::AtomicBool,
}

impl HbmInstabilitySlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            reason_mask: AtomicU32::new(0),
            sched_pause_mask: AtomicU32::new(0),
            sched_guard_mask: AtomicU32::new(0),
            clock_unknown: core::sync::atomic::AtomicBool::new(false),
        }
    }
}

const HBM_INSTABILITY_SLOTS: usize = 16;
static HBM_INSTABILITY_EPOCHS: [HbmInstabilitySlot; HBM_INSTABILITY_SLOTS] =
    [const { HbmInstabilitySlot::empty() }; HBM_INSTABILITY_SLOTS];
static HBM_SLOT_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

struct HbmSlotGuard;

impl Drop for HbmSlotGuard {
    fn drop(&mut self) {
        HBM_SLOT_LOCK.store(false, Ordering::Release);
    }
}

#[inline]
fn lock_hbm_slots() -> HbmSlotGuard {
    while HBM_SLOT_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    HbmSlotGuard
}

fn hbm_instability_slot(gpu_id: u32, allocate: bool) -> Option<&'static HbmInstabilitySlot> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = lock_hbm_slots();
    for slot in &HBM_INSTABILITY_EPOCHS {
        if slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            return Some(slot);
        }
    }
    if !allocate {
        return None;
    }
    for slot in &HBM_INSTABILITY_EPOCHS {
        if slot.gpu_id.load(Ordering::Acquire) == 0 {
            slot.gpu_id.store(gpu_id, Ordering::Release);
            return Some(slot);
        }
    }
    None
}

fn reset_hbm_instability_slot(gpu_id: u32) {
    if gpu_id == 0 {
        return;
    }
    let _guard = lock_hbm_slots();
    for slot in &HBM_INSTABILITY_EPOCHS {
        if slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            // Preserve the slot whenever teardown left the HBM clock unverified or
            // PFIFO scheduler bits unrestored: without a verified restore or hardware
            // reset between removal and re-probe, the next probe must inherit these
            // guards and resurvey/restore before permitting workloads or reclocking.
            if slot.clock_unknown.load(Ordering::Acquire)
                || slot.sched_pause_mask.load(Ordering::Acquire) != 0
                || slot.sched_guard_mask.load(Ordering::Acquire) != 0
            {
                slot.epoch.store(0, Ordering::Relaxed);
                slot.reason_mask.store(0, Ordering::Relaxed);
                return;
            }
            slot.epoch.store(0, Ordering::Relaxed);
            slot.reason_mask.store(0, Ordering::Relaxed);
            slot.sched_pause_mask.store(0, Ordering::Relaxed);
            slot.sched_guard_mask.store(0, Ordering::Relaxed);
            slot.clock_unknown.store(false, Ordering::Relaxed);
            slot.gpu_id.store(0, Ordering::Release);
            return;
        }
    }
}

/// Reserves a retained per-GPU HBM state slot before pausing PFIFO so a GPU beyond
/// `HBM_INSTABILITY_SLOTS` never writes `NV_PFIFO_SCHED_DISABLE` without restore storage.
#[inline]
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn reserve_hbm_instability_slot(gpu_id: u32) -> bool {
    hbm_instability_slot(gpu_id, true).is_some()
}

#[inline]
pub(crate) fn signal_hbm_instability(
    gpu_id: u32,
    reason: nv_rs_core::gpu::hbm_clock::HbmBackoffReason,
) {
    if let Some(slot) = hbm_instability_slot(gpu_id, true) {
        slot.reason_mask.fetch_or(reason.bit(), Ordering::AcqRel);
        slot.epoch.fetch_add(1, Ordering::Release);
    }
}

#[inline]
pub(crate) fn hbm_instability_epoch(gpu_id: u32) -> u32 {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| slot.epoch.load(Ordering::Acquire))
        .unwrap_or(0)
}

#[inline]
pub(crate) fn take_hbm_instability_reasons(gpu_id: u32) -> u32 {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| slot.reason_mask.swap(0, Ordering::AcqRel))
        .unwrap_or(0)
}

#[inline]
pub(crate) fn hbm_sched_pause_mask(gpu_id: u32) -> u32 {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| slot.sched_pause_mask.load(Ordering::Acquire))
        .unwrap_or(0)
}

#[inline]
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn set_hbm_sched_pause_mask(gpu_id: u32, mask: u32) {
    if let Some(slot) = hbm_instability_slot(gpu_id, mask != 0) {
        slot.sched_pause_mask.store(mask, Ordering::Release);
    }
}

/// Transfers scheduler-restoration ownership of `bits` into HBM's `sched_pause_mask`
/// (e.g., when an engine retires during an active HBM unknown-clock guard and cannot clear
/// guard-protected bits itself). Returns `true` when `bits == 0` or the bits were recorded.
#[inline]
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn or_hbm_sched_pause_mask(gpu_id: u32, bits: u32) -> bool {
    if bits == 0 {
        return true;
    }
    if let Some(slot) = hbm_instability_slot(gpu_id, true) {
        slot.sched_pause_mask.fetch_or(bits, Ordering::AcqRel);
        true
    } else {
        false
    }
}

#[inline]
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn set_hbm_sched_guard_mask(gpu_id: u32, mask: u32) {
    if let Some(slot) = hbm_instability_slot(gpu_id, mask != 0) {
        slot.sched_guard_mask.store(mask, Ordering::Release);
    }
}

/// Union of bits HBM itself added (`sched_pause_mask`) and the full runlist guard held
/// while an HBM pause or unknown-clock condition is active (`sched_guard_mask`).
#[inline]
pub(crate) fn hbm_sched_held_mask(gpu_id: u32) -> u32 {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| {
            slot.sched_pause_mask.load(Ordering::Acquire)
                | slot.sched_guard_mask.load(Ordering::Acquire)
        })
        .unwrap_or(0)
}

#[inline]
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn hbm_clock_unknown(gpu_id: u32) -> bool {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| slot.clock_unknown.load(Ordering::Acquire))
        .unwrap_or(false)
}

#[inline]
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn set_hbm_clock_unknown(gpu_id: u32, unknown: bool) {
    if let Some(slot) = hbm_instability_slot(gpu_id, unknown) {
        slot.clock_unknown.store(unknown, Ordering::Release);
    }
}

/// Returns the `NV_PFIFO_SCHED_DISABLE` (`0x2630`) bits currently held by RMAPI/CE
/// recovery on `gpu_id`. Caller must hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn hbm_other_sched_held_mask(gpu_id: u32) -> u32 {
    unsafe { (&*ptr::addr_of!(LIVE_ENGINES)).other_sched_held_mask(gpu_id) }
}

/// Per-GPU enforced power limit in mW (`#136`: updated when `nvidia-smi -pl` executes `0x2080e61e`,
/// polled by the 1 Hz `pmu_bringup.rs` governor loop).
struct PowerLimitSlot {
    gpu_id: AtomicU32,
    limit_mw: AtomicU32,
    activity_epoch: AtomicU32,
    vbios_min_mw: AtomicU32,
    vbios_default_mw: AtomicU32,
    vbios_max_mw: AtomicU32,
    locked_gpc_packed: AtomicU32,
    locked_gpc_epoch: AtomicU32,
}

impl PowerLimitSlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(0),
            limit_mw: AtomicU32::new(0),
            activity_epoch: AtomicU32::new(0),
            vbios_min_mw: AtomicU32::new(0),
            vbios_default_mw: AtomicU32::new(0),
            vbios_max_mw: AtomicU32::new(0),
            locked_gpc_packed: AtomicU32::new(0),
            locked_gpc_epoch: AtomicU32::new(0),
        }
    }
}

static GPU_POWER_LIMITS: [PowerLimitSlot; crate::gpu_registry::MAX_GPUS] =
    [const { PowerLimitSlot::empty() }; crate::gpu_registry::MAX_GPUS];

fn power_limit_slot(gpu_id: u32, allocate: bool) -> Option<&'static PowerLimitSlot> {
    if gpu_id == 0 {
        return None;
    }
    // Pass 1: always search the entire table for an existing entry before claiming an
    // empty slot, so a released slot earlier in the table cannot shadow a live GPU.
    for slot in &GPU_POWER_LIMITS {
        if slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            return Some(slot);
        }
    }
    if !allocate {
        return None;
    }
    // Pass 2: claim the first free slot.
    for slot in &GPU_POWER_LIMITS {
        if slot
            .gpu_id
            .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
            || slot.gpu_id.load(Ordering::Acquire) == gpu_id
        {
            return Some(slot);
        }
    }
    None
}

#[inline]
pub(crate) fn set_gpu_power_limit_mw(gpu_id: u32, limit_mw: u32) {
    if let Some(slot) = power_limit_slot(gpu_id, true) {
        slot.limit_mw.store(limit_mw, Ordering::Release);
    }
}

#[inline]
pub(crate) fn gpu_power_limit_mw(gpu_id: u32) -> u32 {
    power_limit_slot(gpu_id, false)
        .map(|slot| slot.limit_mw.load(Ordering::Acquire))
        .unwrap_or(0)
}

/// Records VBIOS `PWR_POLICY` TGP limits `(min_mw, default_mw, max_mw)` for `gpu_id`
/// and publishes `default_mw` to hwmon/rmapi when no user power limit has been set yet.
#[cfg_attr(nv_rs_edu_guest, allow(dead_code))]
#[inline]
pub(crate) fn set_gpu_vbios_power_limits(gpu_id: u32, min_mw: u32, default_mw: u32, max_mw: u32) {
    if let Some(slot) = power_limit_slot(gpu_id, true) {
        // Publish `min`/`default` before `max` (Release) so readers loading `max` first
        // with Acquire observe a consistent triplet.
        slot.vbios_min_mw.store(min_mw, Ordering::Relaxed);
        slot.vbios_default_mw.store(default_mw, Ordering::Relaxed);
        slot.vbios_max_mw.store(max_mw, Ordering::Release);
        if let Some(cap_mw) = retarget_user_limit(slot, min_mw, max_mw, Some(default_mw)) {
            publish_power_cap_mw(gpu_id, cap_mw);
        }
    }
}

/// The cap to publish once `slot`'s envelope became `[min_mw, max_mw]`: `default_mw` when no
/// user limit is set (`limit_mw == 0`), else the user limit clamped into the envelope, stored
/// and returned only when clamping changed it.
fn retarget_user_limit(
    slot: &PowerLimitSlot,
    min_mw: u32,
    max_mw: u32,
    default_mw: Option<u32>,
) -> Option<u32> {
    let cur_user = slot.limit_mw.load(Ordering::Acquire);
    if cur_user == 0 {
        return default_mw;
    }
    let clamped = cur_user.clamp(min_mw, max_mw);
    if clamped == cur_user {
        return None;
    }
    slot.limit_mw.store(clamped, Ordering::Release);
    Some(clamped)
}

/// Clears `slot`'s VBIOS `PWR_POLICY` limits; whether it had any.
fn take_vbios_power_limits(slot: &PowerLimitSlot) -> bool {
    let had = slot.vbios_max_mw.swap(0, Ordering::AcqRel) != 0;
    slot.vbios_min_mw.store(0, Ordering::Relaxed);
    slot.vbios_default_mw.store(0, Ordering::Relaxed);
    had
}

/// Publishes `cap_mw` as `gpu_id`'s power cap to the RM API side and to hwmon (`power1_cap`).
fn publish_power_cap_mw(gpu_id: u32, cap_mw: u32) {
    // SAFETY: plain values; the C side looks the GPU up under its own lock.
    unsafe {
        nv_rs_rmapi_set_power_cap_mw(gpu_id, cap_mw);
        nv_rs_hwmon_set_limits(gpu_id, cap_mw, 0, 0);
    }
}

#[inline]
fn gpu_vbios_power_limits(gpu_id: u32) -> Option<nv_rs_core::rmapi::nvml_ctrl::PwrLimits> {
    let slot = power_limit_slot(gpu_id, false)?;
    let max_mw = slot.vbios_max_mw.load(Ordering::Acquire);
    if max_mw == 0 {
        return None;
    }
    let limits = nv_rs_core::rmapi::nvml_ctrl::PwrLimits {
        min_mw: slot.vbios_min_mw.load(Ordering::Relaxed),
        default_mw: slot.vbios_default_mw.load(Ordering::Relaxed),
        max_mw,
    };
    limits.is_ordered().then_some(limits)
}

/// Clears cached VBIOS `PWR_POLICY` limits for `gpu_id` without allocating a new slot,
/// and reconciles the published cap with the board fallback envelope (publishing
/// `fallback.default_mw` when no user override is set, or clamping an active override)
/// so RMAPI, `PowerCapGovernor`, and hwmon stay in sync.
#[cfg_attr(nv_rs_edu_guest, allow(dead_code))]
#[inline]
pub(crate) fn clear_gpu_vbios_power_limits(gpu_id: u32, arch: [u32; 3], pci_device_id: u32) {
    let fallback = nv_rs_core::rmapi::nvml_ctrl::pwr_limits_for_board(arch, pci_device_id);
    let Some(slot) = power_limit_slot(gpu_id, false) else {
        return;
    };
    let had_vbios = take_vbios_power_limits(slot);
    let default_mw = had_vbios.then_some(fallback.default_mw);
    if let Some(cap_mw) = retarget_user_limit(slot, fallback.min_mw, fallback.max_mw, default_mw) {
        publish_power_cap_mw(gpu_id, cap_mw);
    }
}

/// Resets and releases an existing `PowerLimitSlot` on GPU removal without allocating a
/// slot for a GPU that never had one.
#[inline]
fn reset_gpu_power_limit_slot(gpu_id: u32) {
    if let Some(slot) = power_limit_slot(gpu_id, false) {
        take_vbios_power_limits(slot);
        slot.limit_mw.store(0, Ordering::Relaxed);
        slot.activity_epoch.store(0, Ordering::Relaxed);
        slot.locked_gpc_packed.store(0, Ordering::Relaxed);
        slot.locked_gpc_epoch.store(0, Ordering::Relaxed);
        slot.gpu_id.store(0, Ordering::Release);
    }
}

/// Effective power cap in mW to publish in telemetry updates: nonzero user `-pl` override
/// when set, otherwise the captured VBIOS `PWR_POLICY` default or board fallback default.
/// Preserves `limit_mw == 0` as the no-override sentinel.
#[inline]
pub(crate) fn gpu_reported_power_cap_mw(gpu_id: u32, arch: [u32; 3], pci_device_id: u32) -> u32 {
    let user_lim = gpu_power_limit_mw(gpu_id);
    if user_lim != 0 {
        user_lim
    } else {
        gpu_default_power_limit_mw(gpu_id, arch, pci_device_id)
    }
}

/// Effective default power cap in mW for `PowerCapGovernor`: VBIOS `PWR_POLICY` rated
/// limit when available, otherwise the board-derived fallback (`pwr_limits_for_board`).
#[inline]
pub(crate) fn gpu_default_power_limit_mw(gpu_id: u32, arch: [u32; 3], pci_device_id: u32) -> u32 {
    gpu_vbios_power_limits(gpu_id)
        .map(|l| l.default_mw)
        .unwrap_or_else(|| {
            nv_rs_core::rmapi::nvml_ctrl::pwr_limits_for_board(arch, pci_device_id).default_mw
        })
}

#[inline]
pub(crate) fn signal_gpu_activity(gpu_id: u32) {
    if let Some(slot) = power_limit_slot(gpu_id, true) {
        slot.activity_epoch.fetch_add(1, Ordering::Release);
    }
}

#[inline]
pub(crate) fn gpu_activity_epoch(gpu_id: u32) -> u32 {
    power_limit_slot(gpu_id, false)
        .map(|slot| slot.activity_epoch.load(Ordering::Acquire))
        .unwrap_or(0)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn snapshot_e0af_locked_range(
    node: &Node,
    escape: u32,
    top: &[u8],
    params: &[u8],
) -> Option<nv_rs_core::gpu::gv100_p0_boost::LockedGpcRange> {
    if escape == 0x2a && top.len() >= 32 && nv_rs_core::le::idx::u32(top, 8) == 0x2080_e0af {
        node.escape_target_gpu_id(escape, top, params)
            .and_then(|gid| node.gpus.facts(gid))
            .map(|f| f.locked_gpc_range)
    } else {
        None
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn publish_e0af_locked_range(
    node: &mut Node,
    escape: u32,
    top: &mut [u8],
    params: &[u8],
    value: i32,
    prev_locked_gpc_range: Option<nv_rs_core::gpu::gv100_p0_boost::LockedGpcRange>,
) {
    if value != 0 || escape != 0x2a || top.len() < 32 {
        return;
    }
    let cmd = nv_rs_core::le::idx::u32(top, 8);
    let st = nv_rs_core::le::idx::u32(top, 28);
    if cmd != 0x2080_e0af || st != 0 {
        return;
    }
    let Some(gid) = node.escape_target_gpu_id(escape, top, params) else {
        return;
    };
    let Some(f) = node.gpus.facts_mut(gid) else {
        return;
    };
    let lock = f.locked_gpc_range.to_ndiv_lock();
    if set_gpu_locked_gpc_clocks(gid, lock) {
        if lock.prevent_low_power_idle() {
            signal_gpu_activity(gid);
        }
    } else {
        if let Some(prev) = prev_locked_gpc_range {
            f.locked_gpc_range = prev;
        }
        nv_rs_core::le::idx::put_u32(
            top,
            28,
            nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0,
        );
    }
}

#[inline]
pub(crate) fn set_gpu_locked_gpc_clocks(
    gpu_id: u32,
    lock: nv_rs_core::gpu::gv100_p0_boost::GpcClockLock,
) -> bool {
    let Some(slot) = power_limit_slot(gpu_id, true) else {
        return false;
    };
    slot.locked_gpc_packed.store(lock.pack(), Ordering::Relaxed);
    slot.locked_gpc_epoch.fetch_add(1, Ordering::Release);
    true
}

#[inline]
pub(crate) fn gpu_locked_gpc_clocks(
    gpu_id: u32,
) -> (nv_rs_core::gpu::gv100_p0_boost::GpcClockLock, u32) {
    power_limit_slot(gpu_id, false)
        .map(|slot| {
            let epoch = slot.locked_gpc_epoch.load(Ordering::Acquire);
            let packed = slot.locked_gpc_packed.load(Ordering::Relaxed);
            (
                nv_rs_core::gpu::gv100_p0_boost::GpcClockLock::unpack(packed),
                epoch,
            )
        })
        .unwrap_or((nv_rs_core::gpu::gv100_p0_boost::GpcClockLock::UNLOCKED, 0))
}

/// `error_notifier`. Returns the number of channels notified.
///
#[cfg(not(nv_rs_edu_guest))]
#[allow(clippy::too_many_arguments)]
unsafe fn rc_recover_fault_inner(
    gpu_id: u32,
    deferred: bool,
    expected_runtime_gen: u64,
    inst_ptr: u64,
    xid_code: u32,
    ch_out: *mut u32,
    tsg_out: *mut u32,
    diag_out: *mut u32,
    stale_out: *mut bool,
    retry_out: *mut bool,
) -> u32 {
    unsafe {
        if !stale_out.is_null() {
            ptr::write(stale_out, false);
        }
        if !retry_out.is_null() {
            ptr::write(retry_out, false);
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() || inst_ptr == 0 {
            return 0;
        }
        // Quiesce any bound Linux IRQ handle (`ops.mask` + `disable_irq` + `synchronize_irq`)
        // BEFORE borrowing `&mut LiveEngine` so neither an active IRQ callback nor the
        // adapter's `mask` callback can alias `&mut LiveEngine`.
        let irq_handle = crate::rmapi_engine::lookup_live_irq_handle(gpu_id);
        let irq_quiesced = if !irq_handle.is_null() {
            if crate::rmapi_engine::quiesce_irq_handle(irq_handle) != 0 {
                if !retry_out.is_null() {
                    ptr::write(retry_out, true);
                }
                return 0;
            }
            true
        } else {
            false
        };
        let mut follow_up_faults = crate::rmapi_engine::FatalFaultBatch::new(gpu_id);
        let (
            stale,
            eng_runtime_gen,
            res,
            gr_st,
            fecs_ctx,
            eng_st,
            gr_reset_in_flight,
            pci_for_note,
        ) = {
            let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) else {
                if irq_quiesced {
                    let _ = crate::rmapi_engine::rearm_irq_handle(irq_handle);
                }
                if deferred && !stale_out.is_null() {
                    ptr::write(stale_out, true);
                }
                return 0;
            };
            let pre_reset_in_flight = crate::rmapi_engine::is_gr_reset_in_flight(eng.pci);
            if deferred && (expected_runtime_gen == 0 || eng.runtime_gen != expected_runtime_gen) {
                (
                    true,
                    eng.runtime_gen,
                    None,
                    0,
                    0,
                    0,
                    pre_reset_in_flight,
                    eng.pci,
                )
            } else {
                let cur_gen = eng.runtime_gen;
                let node = &mut *ptr;
                if xid_code == nv_rs_core::gpu::rc_recovery::xid::FIFO_MMU_FAULT
                    && let Some(gpu) = node.gpus.facts_mut(gpu_id)
                {
                    gpu.props.last_mmu_fault_valid = true;
                    // `_nv040797rm`: valid(bit 31) | client_type=GPC(bit 20) | access_type=WRITE(2<<16)
                    // | replayable(bit 7) | fault_type=PDE(0).
                    gpu.props.last_mmu_fault_info = 0x8012_0080;
                }
                let mut os = KernelOs;
                // Signal adaptive HBM2 stability backoff only on genuine FB/DRAM ECC Xids
                // (48/63/64/94/95) — never on deferred PGRAPH SM SRAM ECC faults or generic
                // RM/UVM/MMU page faults like Xid 31 (#260).
                if !deferred && nv_rs_core::gpu::hbm_clock::is_hbm_ecc_xid(xid_code) {
                    signal_hbm_instability(
                        gpu_id,
                        nv_rs_core::gpu::hbm_clock::HbmBackoffReason::EccPoisonXid,
                    );
                }
                // Classify ECC poison faults (Xid 94 contained vs Xid 95 uncontained) via EccPoisonController.
                if xid_code == 94 || xid_code == 95 {
                    static mut POISON_CTRL: nv_rs_core::gpu::ecc_poison::EccPoisonController =
                        nv_rs_core::gpu::ecc_poison::EccPoisonController::new(true);
                    let source = if xid_code == 95 {
                        nv_rs_core::gpu::ecc_poison::PoisonSource::NvlinkTlcRx
                    } else {
                        nv_rs_core::gpu::ecc_poison::PoisonSource::FbDram
                    };
                    let _ = (&mut *ptr::addr_of_mut!(POISON_CTRL)).handle_poison_event(
                        source,
                        Some((inst_ptr >> 12) as u32),
                        inst_ptr,
                    );
                }
                // For deferred PGRAPH faults, resolve whether the faulting channel is still
                // live BEFORE force-clearing PGRAPH ESRs or touching runlist scheduling, so
                // a late worker for an already-closed or retiring channel never swallows
                // another live channel's exception or disrupts shared runlist 0.
                let deferred_miss =
                    deferred && !node.classes.channels.has_live_instance(gpu_id, inst_ptr);
                let (res, (gr_st, fecs_ctx, eng_st, gr_in_flight)) = if deferred_miss {
                    let (gr, fecs, eng_s) = eng.rc_diag_snapshot(pre_reset_in_flight);
                    if !pre_reset_in_flight && irq_quiesced {
                        eng.refresh_pgraph_irq_servicer(true, &mut follow_up_faults);
                    }
                    (None, (gr, fecs, eng_s, pre_reset_in_flight))
                } else {
                    // Check shared-GR0 occupancy BEFORE recovering the faulting channel so
                    // destructive GR0 reset / FECS ctxsw recovery never disrupts another TSG
                    // bound to shared runlist 0.
                    let allow_gr0_reset = node
                        .classes
                        .channels
                        .can_reset_shared_gr0_for_instance(gpu_id, inst_ptr);
                    // First clear only currently asserted PGRAPH SM HWW exceptions (`force_all = false`)
                    // so FECS can preempt the faulting TSG cleanly without erasing unrelated concurrent
                    // contexts' ESRs via unconditional broadcast clears, forwarding any distinct
                    // context's pending fatal fault into `follow_up_faults` (skip PGRAPH access while
                    // the runtime kthread owns an in-flight GR0 reset).
                    if !pre_reset_in_flight {
                        let _ = eng.rc_clear_pgraph_exceptions_into(
                            false,
                            inst_ptr,
                            Some(&mut follow_up_faults),
                        );
                    }
                    let res = node.classes.channels.rc_recover_by_instance(
                        eng, &mut os, gpu_id, inst_ptr, xid_code,
                        1, // NV2080_ENGINE_TYPE_GRAPHICS (`_nv030672rm(1) == 1`)
                    );
                    let cancel_mmu =
                        !deferred && xid_code != nv_rs_core::gpu::rc_recovery::xid::GR_EXCEPTION;
                    let rl = res.map_or(0, |(_, _, r, _)| r);
                    let diag = {
                        let table = &node.classes.channels;
                        eng.rc_clear_engine_faults(
                            rl,
                            cancel_mmu,
                            allow_gr0_reset,
                            inst_ptr,
                            &|inst| table.same_group_instance(gpu_id, inst, inst_ptr),
                            Some(&mut follow_up_faults),
                        )
                    };
                    if !diag.3 {
                        if irq_quiesced {
                            eng.refresh_pgraph_irq_servicer(false, &mut follow_up_faults);
                        } else {
                            eng.arm_pgraph_irq_capturing(Some(&mut follow_up_faults));
                        }
                    }
                    (res, diag)
                };
                (
                    false,
                    cur_gen,
                    res,
                    gr_st,
                    fecs_ctx,
                    eng_st,
                    gr_in_flight,
                    eng.pci,
                )
            }
        };
        // Submit any distinct follow-up fatal faults captured during recovery/refresh BEFORE
        // rearming the quiesced Linux IRQ handle (both strictly AFTER `&mut LiveEngine` has
        // been dropped) so captured faults enter the ring ahead of any newly arriving IRQ.
        crate::rmapi_engine::schedule_pgraph_rc_batch(
            gpu_id,
            eng_runtime_gen,
            &mut follow_up_faults,
        );
        if irq_quiesced {
            if gr_reset_in_flight || crate::rmapi_engine::is_gr_reset_in_flight(pci_for_note) {
                // Do not rearm PGRAPH IRQs while the runtime kthread still owns GR0; defer
                // servicer refresh + IRQ rearm until `nv_rs_runtime_gr_reset_complete` wakes
                // the deferred PGRAPH worker. Re-check after setting the flag so a reset that
                // completed right before the store still schedules the wakeup.
                crate::rmapi_engine::mark_irq_rearm_after_gr_reset(gpu_id, pci_for_note);
                if !crate::rmapi_engine::is_gr_reset_in_flight(pci_for_note) {
                    crate::rmapi_engine::notify_gr_reset_complete(pci_for_note);
                }
            } else {
                let rearm_err = crate::rmapi_engine::rearm_irq_handle(irq_handle);
                if rearm_err != 0 {
                    crate::rmapi_engine::note_irq_rearm_failure(pci_for_note, rearm_err);
                }
            }
        }
        if stale {
            if !stale_out.is_null() {
                ptr::write(stale_out, true);
            }
            return 0;
        }
        if !diag_out.is_null() {
            ptr::write(diag_out, gr_st);
            ptr::write(diag_out.add(1), fecs_ctx);
            ptr::write(diag_out.add(2), eng_st);
        }
        if let Some((chid, tsg_id, _rl, notified)) = res {
            static mut RC_WD: nv_rs_core::gpu::rc_watchdog::RcWatchdog =
                nv_rs_core::gpu::rc_watchdog::RcWatchdog::new();
            let _ = (&mut *ptr::addr_of_mut!(RC_WD)).poll_channel(0, chid, xid_code, false);
            if !ch_out.is_null() {
                ptr::write(ch_out, chid);
            }
            if !tsg_out.is_null() {
                ptr::write(tsg_out, tsg_id);
            }
            notified
        } else {
            0
        }
    }
}

/// # Safety
/// Caller holds `nv_rs_rmapi_lock`. `ch_out`, `tsg_out`, and `diag_out` are optional writable pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_rmapi_rc_recover_fault(
    gpu_id: u32,
    inst_ptr: u64,
    xid_code: u32,
    ch_out: *mut u32,
    tsg_out: *mut u32,
    diag_out: *mut u32,
) -> u32 {
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, inst_ptr, xid_code, ch_out, tsg_out, diag_out);
        0
    }
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        rc_recover_fault_inner(
            gpu_id,
            false,
            0,
            inst_ptr,
            xid_code,
            ch_out,
            tsg_out,
            diag_out,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// # Safety
/// Caller holds `nv_rs_rmapi_lock`. `ch_out`, `tsg_out`, `diag_out`, `stale_out`, and `retry_out`
/// are optional writable pointers.
#[unsafe(no_mangle)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nv_rs_rmapi_rc_recover_pgraph_fault(
    gpu_id: u32,
    runtime_gen: u64,
    inst_ptr: u64,
    xid_code: u32,
    ch_out: *mut u32,
    tsg_out: *mut u32,
    diag_out: *mut u32,
    stale_out: *mut bool,
    retry_out: *mut bool,
) -> u32 {
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (
            gpu_id,
            runtime_gen,
            inst_ptr,
            xid_code,
            ch_out,
            tsg_out,
            diag_out,
            stale_out,
            retry_out,
        );
        0
    }
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        rc_recover_fault_inner(
            gpu_id,
            true,
            runtime_gen,
            inst_ptr,
            xid_code,
            ch_out,
            tsg_out,
            diag_out,
            stale_out,
            retry_out,
        )
    }
}

/// Services pending PFIFO/PGRAPH interrupts on `gpu_id` (used by the deferred PGRAPH RC
/// worker to drain a polling-mode exception once ring capacity becomes available).
/// Quiesces any bound live PCI IRQ handle before borrowing `LIVE_ENGINES` and rearms it
/// only after dropping the mutable borrow so polling and IRQ threads never alias.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_rmapi_service_interrupts_for_gpu(gpu_id: u32) {
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gpu_id;
    }
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        if gpu_id == 0 {
            return;
        }
        let pci_precheck = {
            let engines = &*ptr::addr_of!(LIVE_ENGINES);
            engines
                .by_gpu(gpu_id)
                .map_or(core::ptr::null_mut(), |e| e.pci)
        };
        if !pci_precheck.is_null() && crate::rmapi_engine::is_gr_reset_in_flight(pci_precheck) {
            // Do not silently drop `0x2080_1702` / deferred poll requests while the runtime
            // kthread owns GR0: record a deferred poll and replay as soon as GR0 reset ends.
            crate::rmapi_engine::mark_poll_after_gr_reset(gpu_id, pci_precheck);
            if !crate::rmapi_engine::is_gr_reset_in_flight(pci_precheck) {
                crate::rmapi_engine::notify_gr_reset_complete(pci_precheck);
            }
            return;
        }
        let irq_handle = crate::rmapi_engine::lookup_live_irq_handle(gpu_id);
        let irq_quiesced = if !irq_handle.is_null() {
            if crate::rmapi_engine::quiesce_irq_handle(irq_handle) != 0 {
                return;
            }
            true
        } else {
            false
        };
        let mut follow_up_faults = crate::rmapi_engine::FatalFaultBatch::new(gpu_id);
        let (eng_runtime_gen, pci_for_note) = {
            let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
            let deferred_rearm = crate::rmapi_engine::take_irq_rearm_after_gr_reset(gpu_id);
            if deferred_rearm
                && let Some(eng) = engines.by_gpu_mut(gpu_id)
            {
                eng.refresh_pgraph_irq_servicer(false, &mut follow_up_faults);
            }
            engines.service_interrupts_for_gpu(gpu_id);
            engines
                .by_gpu_mut(gpu_id)
                .map_or((0, core::ptr::null_mut()), |e| (e.runtime_gen, e.pci))
        };
        crate::rmapi_engine::schedule_pgraph_rc_batch(
            gpu_id,
            eng_runtime_gen,
            &mut follow_up_faults,
        );
        if irq_quiesced {
            let rearm_err = crate::rmapi_engine::rearm_irq_handle(irq_handle);
            if rearm_err != 0 {
                crate::rmapi_engine::note_irq_rearm_failure(pci_for_note, rearm_err);
            }
        }
    }
}

/// PCI facts of a GPU this driver has bound, as the PCI probe saw them.
#[repr(C)]
pub struct RmapiGpu {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    /// Bit 0: the primary device (boot VGA or firmware console on the GPU; `nv_rs_rmapi_gpu_desc.primary`).
    /// Bit 1: the device sits behind a translating IOMMU (non-identity domain).
    pub reserved: u8,
    pub vendor: u16,
    pub device: u16,
    pub irq: u32,
    pub bar0: u64,
    pub bar0_size: u64,
    pub bar1: u64,
    pub bar1_size: u64,
    pub bar2: u64,
    pub bar2_size: u64,
    pub subsystem_vendor: u16,
    pub subsystem: u16,
    pub revision: u8,
    /// PMC_BOOT_0 as the PCI probe read it.
    pub boot0: u32,
    /// PCI class code (`pdev->class`: base, sub, programming interface).
    pub pci_class: u32,
}

/// One buffer the C side writes to user memory after `nv_rs_rmapi_execute`.
#[repr(C)]
pub struct RmapiWrite {
    pub address: u64,
    pub data: *const u8,
    pub length: usize,
    pub inline_data: [u8; 64],
    pub use_inline: bool,
}

#[inline]
fn is_aligned(node: *mut Node) -> bool {
    (node as usize).is_multiple_of(mem::align_of::<Node>())
}

fn valid(node: *mut Node) -> bool {
    !node.is_null() && is_aligned(node)
}

/// Returns a shared reference to the initialized, aligned global RM API node.
/// Separate from [`live_rmapi_node_mut`] so shared readers never form `&mut Node`.
///
/// # Safety
/// Caller holds the RM API node lock (or otherwise prevents concurrent `&mut Node`).
#[inline]
unsafe fn live_rmapi_node_ref<'a>() -> Option<&'a Node> {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let node = RMAPI_NODE_PTR;
        if node.is_null() {
            return None;
        }
        if !is_aligned(node) {
            return None;
        }
        Some(&*node)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        None
    }
}

/// Returns an exclusive reference to the initialized, aligned global RM API node.
///
/// # Safety
/// Caller holds exclusive access to the RM API node (e.g. `nv_rs_rmapi_lock`).
#[inline]
unsafe fn live_rmapi_node_mut<'a>() -> Option<&'a mut Node> {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let node = RMAPI_NODE_PTR;
        if node.is_null() {
            return None;
        }
        if !is_aligned(node) {
            return None;
        }
        Some(&mut *node)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        None
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_state_size() -> usize {
    mem::size_of::<Node>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_state_align() -> usize {
    mem::align_of::<Node>()
}

/// # Safety
/// `node` is exclusive writable storage of `nv_rs_rmapi_state_size()` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_init(node: *mut Node) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        // Byte copy of the constant initial value: no large temporary, no memcpy call.
        let source = ptr::addr_of!(EMPTY).cast::<mem::MaybeUninit<u8>>();
        let target = node.cast::<mem::MaybeUninit<u8>>();
        for index in 0..mem::size_of::<Node>() {
            ptr::write_volatile(target.add(index), ptr::read_volatile(source.add(index)));
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            RMAPI_NODE_PTR = node;
        }
        0
    }
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
pub(crate) fn test_rmapi_node() -> TestRmapiNode {
    let node = std::boxed::Box::into_raw(std::boxed::Box::<Node>::new_uninit()).cast::<Node>();
    let previous = unsafe { RMAPI_NODE_PTR };
    assert_eq!(unsafe { nv_rs_rmapi_init(node) }, 0);
    TestRmapiNode { node, previous }
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
pub(crate) struct TestRmapiNode {
    pub(crate) node: *mut Node,
    previous: *mut Node,
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
impl Drop for TestRmapiNode {
    fn drop(&mut self) {
        unsafe {
            RMAPI_NODE_PTR = self.previous;
            drop(std::boxed::Box::from_raw(self.node));
        }
    }
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
pub(crate) fn lock_test_engine_pool() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap()
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
#[test]
fn rmapi_shutdown_refuses_to_drop_the_node_with_unresolved_engine_retirement() {
    const GPU_ID: u32 = 0xec00_0111;
    let _lock = lock_test_engine_pool();
    let node = test_rmapi_node();
    let engines = test_engine_pool();
    unsafe { (&mut *engines).set_test_unmap_recovery(GPU_ID) };
    let result = unsafe { nv_rs_rmapi_close(node.node, CLOSE_SHUTDOWN_OWNER) };
    assert_eq!(result, EBUSY);
    assert_eq!(unsafe { RMAPI_NODE_PTR }, node.node);
    assert!(unsafe { (&*engines).has_retained_recovery(GPU_ID) });
    unsafe { (&mut *engines).clear_test_engine() };
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
unsafe extern "C" {
    fn nv_rs_rmapi_fast_post_nonstall(gpu_id: u32, mask: u32) -> u32;
    fn nv_rs_test_fast_nonstall_reset();
    fn nv_rs_test_fast_nonstall_clear_posts();
    fn nv_rs_test_fast_nonstall_is_ready() -> bool;
    fn nv_rs_test_fast_nonstall_posted_count(owner: u64) -> u32;
    fn nv_rs_test_fast_nonstall_total_posts() -> u32;
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
#[test]
fn rmapi_close_invalidates_fast_nonstall_snapshot_before_gsp_route_teardown() {
    use core::sync::atomic::{AtomicU32, Ordering};
    use nv_rs_core::gpu::chip_arch::{
        execute_ga10x_top, Ga10xTopBus, Ga10xTopConfig, GspSingleMsiPolicy, Leaf0Masks,
        GA10X_INTR_LEAF0, GA10X_IRQ_HANDLED, GA10X_IRQ_NONE, GA10X_IRQ_WAKE_THREAD,
    };
    use nv_rs_core::rmapi::{escape, event, status};

    struct MockTopBus {
        gpu_id: u32,
        leaf0: u32,
        queued_pending: u32,
    }

    impl Ga10xTopBus for MockTopBus {
        fn rd32(&mut self, addr: u32) -> u32 {
            if addr == GA10X_INTR_LEAF0 {
                self.leaf0
            } else {
                0
            }
        }
        fn wr32(&mut self, addr: u32, val: u32) {
            if addr == GA10X_INTR_LEAF0 {
                self.leaf0 &= !val;
            }
        }
        fn record_seen(&mut self, _slot: usize) {}
        fn fast_post_nonstall(&mut self, engine_slots: u32) -> u32 {
            unsafe { nv_rs_rmapi_fast_post_nonstall(self.gpu_id, engine_slots) }
        }
        fn queue_pending(&mut self, rm_slots: u32) {
            self.queued_pending |= rm_slots;
        }
        fn service_fault(&mut self) -> u32 {
            GA10X_IRQ_NONE
        }
        fn ack_gsp(&mut self) {}
        fn ack_disp(&mut self) -> (bool, bool) {
            (false, false)
        }
    }

    const GPU_ID: u32 = 0x0001_0000;
    const OWNER_CLOSING: u64 = 0x1001;
    const OWNER_EVENT_DEST: u64 = 0x2002;
    const OWNER_LIVE: u64 = 0x3003;
    const OWNER_LIVE_EVENT: u64 = 0x4004;
    const CLIENT_CLOSING: u32 = 0xc1d0_0001;
    const CLIENT_LIVE: u32 = 0xc1d0_0002;
    const DEV_CLOSING: u32 = 0x0080_0001;
    const SUB_CLOSING: u32 = 0x2080_0001;
    const EV_CLOSING: u32 = 0x0079_0001;
    const DEV_LIVE: u32 = 0x0080_0002;
    const SUB_LIVE: u32 = 0x2080_0002;
    const EV_LIVE: u32 = 0x0079_0002;
    // Slot 0 = GR0 (notifier 0x0c, vector 1), Slot 1 = CE0 (notifier 0x17, vector 2).
    const GR0_NOTIFIER: u32 = 0x0c;
    const CE0_NOTIFIER: u32 = 0x17;
    const GR0_SLOT_BIT: u32 = 1u32 << 0;
    const CE0_SLOT_BIT: u32 = 1u32 << 1;
    const VECS: [u32; 2] = [1, 2];
    const LEAVES: [u32; 1] = [0];

    static HOOK_BEFORE_MUTATION_COUNT: AtomicU32 = AtomicU32::new(0);
    static HOOK_AFTER_ACTION_CLEAR_COUNT: AtomicU32 = AtomicU32::new(0);

    fn fire_leaf0_irq(leaf0_bits: u32) -> (u32, u32) {
        let cfg = Ga10xTopConfig {
            vecs: &VECS,
            leaves: &LEAVES,
            top_mask: 1,
            leaf0: Leaf0Masks {
                nonstall_bits: (1u32 << 1) | (1u32 << 2),
                other_bits: 0,
            },
            msi_policy: GspSingleMsiPolicy::ZERO,
            fault_attached: false,
            fault_top_bit: 0,
            slot_gsp: crate::ga10x_events::SLOT_GSP,
            slot_disp: crate::ga10x_events::SLOT_DISP,
        };
        let mut bus = MockTopBus {
            gpu_id: GPU_ID,
            leaf0: leaf0_bits,
            queued_pending: 0,
        };
        let rc = execute_ga10x_top(&mut bus, &cfg);
        (rc, bus.queued_pending)
    }

    fn mid_teardown_irq_hook(client: u32, after_action_clear: bool) {
        assert_eq!(client, CLIENT_CLOSING);
        if after_action_clear {
            HOOK_AFTER_ACTION_CLEAR_COUNT.fetch_add(1, Ordering::Relaxed);
        } else {
            HOOK_BEFORE_MUTATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // Snapshot must already be invalidated before gsp_route::close mutates routing or actions,
        // and must stay invalidated throughout teardown.
        assert!(
            unsafe { !nv_rs_test_fast_nonstall_is_ready() },
            "fast snapshot was still ready during client teardown (after_action_clear={after_action_clear})"
        );
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        let (rc, queued) = fire_leaf0_irq((1u32 << 1) | (1u32 << 2));
        assert_eq!(rc, GA10X_IRQ_WAKE_THREAD);
        assert_eq!(queued, GR0_SLOT_BIT | CE0_SLOT_BIT);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(OWNER_EVENT_DEST) }, 0);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(OWNER_LIVE_EVENT) }, 0);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 0);
    }

    let _lock = lock_test_engine_pool();
    struct CleanupGuard;
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            crate::gsp_route::test_set_close_hook(None);
            crate::gsp_route::test_clear_fast_nonstall_state();
            unsafe { nv_rs_test_fast_nonstall_reset() };
        }
    }
    let _cleanup = CleanupGuard;
    unsafe { nv_rs_test_fast_nonstall_reset() };
    crate::gsp_route::test_clear_fast_nonstall_state();
    HOOK_BEFORE_MUTATION_COUNT.store(0, Ordering::Relaxed);
    HOOK_AFTER_ACTION_CLEAR_COUNT.store(0, Ordering::Relaxed);

    let test_node = test_rmapi_node();
    let gpu = RmapiGpu {
        domain: 1,
        bus: 0,
        slot: 0,
        function: 0,
        reserved: 0,
        vendor: 0x10de,
        device: 0x2204,
        irq: 0,
        bar0: 0x1000_0000,
        bar0_size: 0x0100_0000,
        bar1: 0x2000_0000,
        bar1_size: 0x1000_0000,
        bar2: 0x3000_0000,
        bar2_size: 0x0200_0000,
        subsystem_vendor: 0x10de,
        subsystem: 0x2204,
        revision: 0xa1,
        boot0: 0x1720_00a1,
        pci_class: 0x0300_00,
    };
    assert_eq!(unsafe { nv_rs_rmapi_gpu_add(test_node.node, &gpu) }, 0);
    let node = unsafe { &mut *test_node.node };
    node.gpu_open(0).unwrap();

    let exec = |node: &mut Node, owner: u64, escape: u32, top: &mut [u8], params: &mut [u8]| {
        let mut writes = UserWrites::default();
        let call = Call {
            caller: Caller {
                owner,
                pid: 4242,
                admin: false,
                gpu_access: u32::MAX,
                pinned: false,
            },
            escape,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(
                &mut nv_rs_core::rmapi::memory::NoOs,
                &mut nv_rs_core::rmapi::channel::NoEngine,
                &call,
                top,
                params,
                &mut [],
                &mut writes,
            ),
            0
        );
    };

    let setup_client_with_event = |node: &mut Node,
                                   owner: u64,
                                   event_owner: u64,
                                   client: u32,
                                   dev: u32,
                                   sub: u32,
                                   h_ev: u32,
                                   fd: u32,
                                   notifier: u32| {
        // Root client
        let mut top = [0u8; 48];
        top[0..4].copy_from_slice(&client.to_le_bytes());
        top[8..12].copy_from_slice(&client.to_le_bytes());
        top[12..16].copy_from_slice(&0x0041u32.to_le_bytes());
        exec(node, owner, escape::RM_ALLOC, &mut top, &mut []);
        assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), status::OK.0);

        // Device (0x0080)
        let mut top = [0u8; 48];
        top[0..4].copy_from_slice(&client.to_le_bytes());
        top[4..8].copy_from_slice(&client.to_le_bytes());
        top[8..12].copy_from_slice(&dev.to_le_bytes());
        top[12..16].copy_from_slice(&0x0080u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7000_0100u64.to_le_bytes());
        let mut dev_params = [0u8; 56];
        dev_params[4..8].copy_from_slice(&client.to_le_bytes());
        dev_params[48] = 2;
        exec(node, owner, escape::RM_ALLOC, &mut top, &mut dev_params);
        assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), status::OK.0);

        // Subdevice (0x2080)
        let mut top = [0u8; 48];
        top[0..4].copy_from_slice(&client.to_le_bytes());
        top[4..8].copy_from_slice(&dev.to_le_bytes());
        top[8..12].copy_from_slice(&sub.to_le_bytes());
        top[12..16].copy_from_slice(&0x2080u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7000_0200u64.to_le_bytes());
        let mut sub_params = [0u8; 4];
        exec(node, owner, escape::RM_ALLOC, &mut top, &mut sub_params);
        assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), status::OK.0);

        // Register OS event destination on the separate still-open file (`event_owner`).
        let mut os_ev_top = [0u8; event::ESCAPE_BYTES];
        os_ev_top[0..4].copy_from_slice(&client.to_le_bytes());
        os_ev_top[8..12].copy_from_slice(&fd.to_le_bytes());
        exec(node, event_owner, event::ESC_ALLOC_OS_EVENT, &mut os_ev_top, &mut []);
        assert_eq!(
            u32::from_le_bytes(os_ev_top[12..16].try_into().unwrap()),
            status::OK.0
        );

        // Non-stall NV01_EVENT_OS_EVENT on subdevice pointing to `fd` (`event_owner`).
        let mut ev_top = [0u8; 48];
        ev_top[0..4].copy_from_slice(&client.to_le_bytes());
        ev_top[4..8].copy_from_slice(&sub.to_le_bytes());
        ev_top[8..12].copy_from_slice(&h_ev.to_le_bytes());
        ev_top[12..16].copy_from_slice(&event::CLASS_OS_EVENT.to_le_bytes());
        ev_top[16..24].copy_from_slice(&0x7000_0300u64.to_le_bytes());
        let mut ev_params = [0u8; event::PARAMS];
        ev_params[0..4].copy_from_slice(&client.to_le_bytes());
        ev_params[4..8].copy_from_slice(&sub.to_le_bytes());
        ev_params[8..12].copy_from_slice(&event::CLASS_OS_EVENT.to_le_bytes());
        ev_params[12..16].copy_from_slice(&(event::FLAG_NONSTALL_INTR | notifier).to_le_bytes());
        ev_params[16..24].copy_from_slice(&u64::from(fd).to_le_bytes());
        exec(node, owner, escape::RM_ALLOC, &mut ev_top, &mut ev_params);
        assert_eq!(
            u32::from_le_bytes(ev_top[40..44].try_into().unwrap()),
            status::OK.0
        );
    };

    setup_client_with_event(
        node,
        OWNER_CLOSING,
        OWNER_EVENT_DEST,
        CLIENT_CLOSING,
        DEV_CLOSING,
        SUB_CLOSING,
        EV_CLOSING,
        77,
        GR0_NOTIFIER,
    );
    setup_client_with_event(
        node,
        OWNER_LIVE,
        OWNER_LIVE_EVENT,
        CLIENT_LIVE,
        DEV_LIVE,
        SUB_LIVE,
        EV_LIVE,
        88,
        CE0_NOTIFIER,
    );
    crate::gsp_route::test_seed_client_root_and_action(
        GPU_ID,
        CLIENT_CLOSING,
        OWNER_CLOSING,
        SUB_CLOSING,
        GR0_NOTIFIER,
        2,
    );

    // Publish initial live snapshot and verify direct fast-posting to the separate event file works.
    crate::gsp_route::sync_fast_nonstall_table(node);
    assert!(unsafe { nv_rs_test_fast_nonstall_is_ready() });
    let (rc, queued) = fire_leaf0_irq(1u32 << 1);
    assert_eq!(rc, GA10X_IRQ_HANDLED);
    assert_eq!(queued, 0);
    assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(OWNER_EVENT_DEST) }, 1);

    // Close OWNER_CLOSING while OWNER_EVENT_DEST stays open; interrupt arrives mid-teardown.
    crate::gsp_route::test_set_close_hook(Some(mid_teardown_irq_hook));
    let freed = unsafe { nv_rs_rmapi_close(test_node.node, OWNER_CLOSING) };
    crate::gsp_route::test_set_close_hook(None);

    assert_eq!(freed, 1);
    // A failed firmware free may be retried during close. The hook checks the
    // snapshot and interrupt behavior on every attempt, not just the first.
    let before = HOOK_BEFORE_MUTATION_COUNT.load(Ordering::Relaxed);
    let after = HOOK_AFTER_ACTION_CLEAR_COUNT.load(Ordering::Relaxed);
    assert!(before >= 1);
    assert_eq!(after, before);
    assert!(!crate::gsp_route::test_has_nonstall_action(
        CLIENT_CLOSING,
        SUB_CLOSING,
        GR0_NOTIFIER
    ));

    // After close completes, the rebuilt snapshot is ready again and excludes the closed client's
    // separate OS-event destination while preserving unaffected live clients.
    assert!(unsafe { nv_rs_test_fast_nonstall_is_ready() });
    unsafe { nv_rs_test_fast_nonstall_clear_posts() };
    let (rc, queued) = fire_leaf0_irq(1u32 << 1);
    assert_eq!(rc, GA10X_IRQ_HANDLED);
    assert_eq!(queued, 0);
    assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(OWNER_EVENT_DEST) }, 0);
    assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 0);

    let (rc, queued) = fire_leaf0_irq(1u32 << 2);
    assert_eq!(rc, GA10X_IRQ_HANDLED);
    assert_eq!(queued, 0);
    assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(OWNER_LIVE_EVENT) }, 1);
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
#[test]
fn rmapi_shutdown_invalidates_fast_nonstall_snapshot_without_republishing() {
    let _lock = lock_test_engine_pool();
    unsafe { nv_rs_test_fast_nonstall_reset() };
    crate::gsp_route::test_clear_fast_nonstall_state();

    let raw = std::boxed::Box::into_raw(std::boxed::Box::<Node>::new_uninit()).cast::<Node>();
    let previous = unsafe { RMAPI_NODE_PTR };
    assert_eq!(unsafe { nv_rs_rmapi_init(raw) }, 0);
    crate::gsp_route::sync_fast_nonstall_table(unsafe { &*raw });
    assert!(unsafe { nv_rs_test_fast_nonstall_is_ready() });

    let result = unsafe { nv_rs_rmapi_close(raw, CLOSE_SHUTDOWN_OWNER) };
    assert_eq!(result, 0);
    assert!(!unsafe { nv_rs_test_fast_nonstall_is_ready() });

    unsafe {
        RMAPI_NODE_PTR = previous;
        drop(std::boxed::Box::from_raw(raw.cast::<mem::MaybeUninit<Node>>()));
        nv_rs_test_fast_nonstall_reset();
    }
    crate::gsp_route::test_clear_fast_nonstall_state();
}

/// Gives the GPU the lowest minor number no listed GPU has and returns it.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex; `gpu` is readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_add(node: *mut Node, gpu: *const RmapiGpu) -> i32 {
    unsafe {
        if !valid(node) || gpu.is_null() {
            return EINVAL;
        }
        let (node, gpu) = (&mut *node, &*gpu);
        if gpu.slot > 31 || gpu.function > 7 || gpu.irq > u32::from(u16::MAX) {
            return EINVAL;
        }
        let mut minor = 0u32;
        while (0..node.gpus.len())
            .filter_map(|index| node.gpus.card(index))
            .any(|card| card.info.minor_number == minor)
        {
            minor += 1;
        }
        let card = CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: gpu.domain,
                bus: gpu.bus,
                slot: gpu.slot,
                function: gpu.function,
                vendor_id: gpu.vendor,
                device_id: gpu.device,
            },
            // gpuGenerate32BitId: the function number is not part of the id.
            gpu_id: (gpu.domain & 0xffff) << 16 | u32::from(gpu.bus) << 8 | u32::from(gpu.slot),
            interrupt_line: gpu.irq as u16,
            reg_address: gpu.bar0,
            reg_size: gpu.bar0_size,
            fb_address: gpu.bar1,
            fb_size: gpu.bar1_size,
            minor_number: minor,
            dev_name: [0; 10],
        };
        let gpu_id = card.gpu_id;
        match node.gpus.add(Gpu {
            card,
            extra: 0,
            excluded: false,
            // Attached while the GPU's device node is open (`GpuTable::open`).
            attached: None,
            facts: Some({
                let mut facts = GpuFacts::new(
                    gpu.boot0,
                    u32::from(gpu.device) << 16 | u32::from(gpu.vendor),
                    u32::from(gpu.subsystem) << 16 | u32::from(gpu.subsystem_vendor),
                    gpu.revision,
                );
                facts.primary_device = gpu.reserved & 1 != 0;
                facts.pci_class = gpu.pci_class;
                #[cfg(not(nv_rs_edu_guest))]
                {
                    facts.props.unlock_nvenc_sessions = crate::gsp_route::unlock_nvenc_sessions();
                }
                facts.bars = Some(PciBars {
                    bar0: gpu.bar0,
                    bar0_size: gpu.bar0_size,
                    bar1: gpu.bar1,
                    bar1_size: gpu.bar1_size,
                    bar2: gpu.bar2,
                    bar2_size: gpu.bar2_size,
                });
                facts
            }),
            opens: 0,
        }) {
            Ok(_) => {
                node.gpus
                    .set_translating_iommu(gpu_id, (gpu.reserved & 2) != 0);
                // #489: `driver_version=auto` follows `gsp_abi` (620 by default), but a
                // pre-GSP GPU only ever has R580 userspace (R590+ dropped it), whose cuInit
                // reads the build version (0x101) before any 0xd2 negotiation and fails
                // with 803 on 620.73.04.
                prefer_pre_gsp_auto_version(gpu.boot0);
                minor as i32
            }
            Err(error) => error,
        }
    }
}

/// Refreshes pre-GSP framebuffer, L2 cache, and DRAM bus geometry from BAR0 after Devinit/POST.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn refresh_live_fb_geometry(facts: &mut GpuFacts, rd: &impl Fn(u64) -> u32) {
    let mut words = [0u32; nv_rs_core::rmapi::gpu::FbGeometry::REGISTERS.len()];
    for (dst, &reg) in words
        .iter_mut()
        .zip(nv_rs_core::rmapi::gpu::FbGeometry::REGISTERS.iter())
    {
        *dst = rd(u64::from(reg));
    }
    if let Some(geo) = nv_rs_core::rmapi::gpu::FbGeometry::from_registers(facts.boot0, &words) {
        facts.fb_geo = Some(geo);
        facts.props.l2_cache.total_l2_bytes = geo.l2_cache_bytes;
    }
}

/// #489: with `driver_version=auto` and a pre-GSP GPU (Maxwell, Pascal, Volta; PMC_BOOT_0
/// architecture 0x110..0x140 as in `GpuFacts::arch`), report 580.178.04 instead of the
/// `gsp_abi` default. R590+ userspace dropped these GPUs, and R580's `cuInit` reads the
/// build version (0x101) before any 0xd2 negotiation, so 620.73.04 fails it with 803.
#[inline(never)]
fn prefer_pre_gsp_auto_version(boot0: u32) {
    // a driver profile is the userspace ABI of every GPU (`auto_default_version_for_abi`): its version stays
    if nv_rs_core::rmapi::abi::current() == nv_rs_core::rmapi::abi::Abi::Gmc {
        return;
    }
    let architecture = (boot0 >> 3 & 0x20 | boot0 >> 24 & 0x1f) << 4;
    if matches!(architecture, 0x110 | 0x120 | 0x130 | 0x140) {
        let _ver_guard = VersionLockGuard::acquire();
        nv_rs_core::rmapi::client::prefer_pre_gsp_auto_driver_version();
    }
}

/// # Safety
/// As for `nv_rs_rmapi_gpu_add`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_remove(
    node: *mut Node,
    domain: u32,
    bus: u8,
    slot: u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let gpu_id = (domain & 0xffff) << 16 | u32::from(bus) << 8 | u32::from(slot);
        #[cfg(not(nv_rs_edu_guest))]
        let _fast_sync_guard = FastNonstallSyncGuard::enter_invalidated(node as *const Node);
        // a GA10x GPU's GSP-RM ends while the PCI lease (BAR0, DMA) still exists
        #[cfg(not(nv_rs_edu_guest))]
        {
            set_live_pstate_low_power(gpu_id, false);
            let _ = crate::ga10x::end(gpu_id, true);
            // A waited teardown already dropped the channel without closing. Closing
            // again would leave scrub-on-free off for the rest of this load.
            if ga10x_scrub_armed(gpu_id) {
                ga10x_disarm_scrub(gpu_id);
            }
            (*node).classes.memory.forget_heap_zeroed(gpu_id);
            // A later GPU at this BDF must not inherit a hold. While DMA is
            // quarantined the CE may still write, so the hold stays.
            if !crate::ga10x::dma_quarantined(gpu_id) {
                ga10x_clear_video_hold(gpu_id);
            }
            crate::gsp_route::forget_gpu(gpu_id, Some(&mut (*node).gpu_nice));
        }
        // Devices bound to the GPU go first, whoever owns them.
        #[cfg(not(nv_rs_edu_guest))]
        (&mut *node).detach_full(&mut KernelOs, &mut *ptr::addr_of_mut!(LIVE_ENGINES), gpu_id);
        // Retire internal modeset VRAM objects bound to this GPU instance (already revoked
        // and drained by `nv_rs_modeset_unregister_gpu` above) so surviving GEM objects cannot
        // leak VRAM extents across removal + reprobe while deferred frees remain gated by
        // GPU instance generation (#1525).
        #[cfg(not(nv_rs_edu_guest))]
        (&mut *node)
            .classes
            .memory
            .remove_client_gpu(&mut KernelOs, MODESET_VRAM_CLIENT, gpu_id);
        // then the GPU's RUSD buffer, unless GSP-RM was not confirmed stopped and may still write it
        #[cfg(not(nv_rs_edu_guest))]
        (&mut *node).rusd_release(
            &mut KernelOs,
            gpu_id,
            !crate::ga10x::dma_quarantined(gpu_id),
        );
        #[cfg(nv_rs_edu_guest)]
        (&mut *node).detach_with(&mut KernelOs, gpu_id);
        // and the control files' attachments of it, which a GPU added later at this address would inherit
        (&mut *node).forget_attachments(gpu_id);
        reset_gpu_power_limit_slot(gpu_id);
        match (&mut *node).gpus.remove(gpu_id) {
            Ok(()) => 0,
            Err(error) => error,
        }
    }
}

/// Reclaims a removed GPU's retained HBM instability/PFIFO-pause slot ONLY AFTER
/// `nv_rs_gpu_owner_runtime_stop` has completed cleanly AND teardown verified both
/// the HBM clock and PFIFO scheduler restoration (`clock_unknown == false` and
/// `sched_pause_mask == 0 && sched_guard_mask == 0`). If either remains unverified,
/// the slot is preserved for the next probe of the same GPU.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and `node` is either null or the live RMAPI node.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_hbm_slot_reclaim(node: *mut Node, gpu_id: u32) {
    unsafe {
        if gpu_id == 0 {
            return;
        }
        if valid(node) && (&*node).gpus.facts(gpu_id).is_some() {
            return;
        }
        reset_hbm_instability_slot(gpu_id);
    }
}

/// Minor number of a listed GPU, or a negative errno.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_add`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_minor(
    node: *mut Node,
    domain: u32,
    bus: u8,
    slot: u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let gpu_id = (domain & 0xffff) << 16 | u32::from(bus) << 8 | u32::from(slot);
        (&*node)
            .gpus
            .minor_of(gpu_id)
            .map_or(-2, |minor| minor as i32)
    }
}

/// Copy the stored 16-byte GPU UUID into `out_uuid` when present and nonzero.
/// Returns 1 if a nonzero UUID was copied, 0 if absent or all-zero, or a negative errno.
///
/// # Safety
/// `node` was initialized, the caller holds the node mutex, and `out_uuid` points to 16 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_uuid(
    node: *mut Node,
    gpu_id: u32,
    out_uuid: *mut u8,
) -> i32 {
    unsafe {
        if !valid(node) || out_uuid.is_null() {
            return EINVAL;
        }
        let Some(facts) = (&*node).gpus.facts(gpu_id) else {
            return 0;
        };
        if facts.uuid.iter().all(|&b| b == 0) {
            return 0;
        }
        let mut i = 0usize;
        while i < 16 {
            ptr::write_volatile(out_uuid.add(i), facts.uuid[i]);
            i += 1;
        }
        1
    }
}

unsafe fn block<'a>(data: *mut u8, length: usize) -> &'a mut [u8] {
    unsafe {
        if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(data, length)
        }
    }
}

/// Decodes a copied ioctl request before the node mutex is acquired.
///
/// # Safety
/// `top` must be readable for `len` bytes and `out` must be writable for one `OsDescPin`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_desc_request(
    escape: u32,
    top: *const u8,
    len: usize,
    out: *mut OsDescPin,
) -> bool {
    if top.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        let Some(request) = os_desc_prepin(escape, slice::from_raw_parts(top, len)) else {
            return false;
        };
        out.write(OsDescPin {
            address: request.address,
            pages: request.pages,
            token: 0,
            status: 0,
            writable: request.writable,
            taken: false,
        });
    }
    true
}

/// Returns 1 when the request is complete (`*result` is the ioctl result, the escape block
/// is to be copied back), 0 when `*length` bytes at user address `*address` are to be
/// copied in before `nv_rs_rmapi_execute`, or a negative errno for invalid arguments.
///
/// Stateless `RM_ALLOC` (`0x2b`) parameter-copy planner; safe to call without `nv_rs_rmapi_lock`.
/// # Safety
/// `top` points to `top_length` readable bytes; `address` and `length` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_prepare_alloc(
    control_node: bool,
    top: *const u8,
    top_length: usize,
    address: *mut u64,
    length: *mut usize,
) -> i32 {
    unsafe {
        if (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || address.is_null()
            || length.is_null()
        {
            return EINVAL;
        }
        let slice = if top_length == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(top, top_length)
        };
        let (user, len) = Node::prepare_alloc_stateless(control_node, slice);
        ptr::write(address, user);
        ptr::write(length, len);
        0
    }
}

/// # Safety
/// `node` was initialized; the caller holds the node mutex; `top` holds `top_length`
/// copied bytes; the three out pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_prepare(
    node: *mut Node,
    owner: u64,
    file_owner: u64,
    admin: bool,
    control_node: bool,
    gpu_access: u32,
    escape: u32,
    top: *mut u8,
    top_length: usize,
    address: *mut u64,
    length: *mut usize,
    result: *mut i32,
) -> i32 {
    unsafe {
        if !valid(node)
            || (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || address.is_null()
            || length.is_null()
            || result.is_null()
        {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let caller_pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let caller_pid = 0u32;
        let call = Call {
            caller: Caller {
                owner,
                pid: caller_pid,
                admin,
                gpu_access,
                pinned: false,
            },
            escape,
            control_node,
        };
        let build_major = if escape == nv_rs_core::rmapi::escape::RM_ALLOC {
            current_build_major()
        } else {
            None
        };
        match (&*node).prepare_with_file_owner(
            &call,
            file_owner,
            build_major,
            block(top, top_length),
        ) {
            Step::Finish(value) => {
                ptr::write(result, value);
                1
            }
            Step::Copy { address: user, len } => {
                ptr::write(address, user);
                ptr::write(length, len);
                0
            }
        }
    }
}

/// Returns 1 and fills `(input, output, length)` when the control carries a nested buffer.
///
/// # Safety
/// `top` and `params` are readable for their lengths; output pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_nested_plan(
    top: *const u8,
    top_length: usize,
    params: *const u8,
    params_length: usize,
    input: *mut u64,
    output: *mut u64,
    length: *mut usize,
) -> i32 {
    unsafe {
        if (top.is_null() && top_length != 0)
            || (params.is_null() && params_length != 0)
            || input.is_null()
            || output.is_null()
            || length.is_null()
        {
            return EINVAL;
        }
        let top_slice = if top_length == 0 {
            &[]
        } else {
            slice::from_raw_parts(top, top_length)
        };
        let params_slice = if params_length == 0 {
            &[]
        } else {
            slice::from_raw_parts(params, params_length)
        };
        match Node::nested_plan(top_slice, params_slice) {
            Some(plan) => {
                ptr::write(input, plan.input);
                ptr::write(output, plan.output);
                ptr::write(length, plan.len);
                1
            }
            None => 0,
        }
    }
}

/// Queries probed hardware facts for `gpu_id` (used by `modeset_ffi::nv_rs_modeset_query_gpu_caps`).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[inline(never)]
pub(crate) unsafe fn query_gpu_hw_facts(
    gpu_id: u32,
) -> Option<(u32, u32, u64, u64, u64, u64, bool)> {
    unsafe {
        let node = live_rmapi_node_mut()?;
        let facts = node.gpus.facts_mut(gpu_id)?;
        let boot0 = facts.boot0;
        let mut opt_display_fuse = facts.display_fuse.map_or(0, |d| d.fuse);
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(g) = crate::ga10x::get(gpu_id) {
            if g.display_fused_off() {
                opt_display_fuse |= 1;
            }
        }
        let (bar0, bar0_size, bar1, bar1_size) = match facts.bars {
            Some(b) => (b.bar0, b.bar0_size, b.bar1, b.bar1_size),
            None => (0, 0, 0, 0),
        };
        let uses_gsp = facts.uses_gsp_rm();
        Some((
            boot0,
            opt_display_fuse,
            bar0,
            bar0_size,
            bar1,
            bar1_size,
            uses_gsp,
        ))
    }
}

/// Runs `f` with the RM facts of `gpu_id` (`None` when the node or the GPU is absent),
/// holding the node mutex for the whole call. The first open of a device node writes those
/// facts (`nv_rs_rmapi_gpu_open`, the attach register read) holding only that mutex, so a
/// reader under `nv_rs_rm_api_lock` alone could see a `CeState` half-stored.
///
/// # Safety
/// The caller does not hold the node mutex. It may hold `nv_rs_rm_api_lock`: the lock order
/// is `nv_rs_rm_api_lock`, then the node mutex, never the reverse.
#[inline(never)]
pub(crate) unsafe fn with_gpu_facts<T>(
    gpu_id: Option<u32>,
    f: impl FnOnce(Option<&nv_rs_core::rmapi::gpu::GpuFacts>) -> T,
) -> T {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        nv_rs_rmapi_node_lock();
        let facts = gpu_id.and_then(|id| live_rmapi_node_ref()?.gpus.facts(id));
        let out = f(facts);
        nv_rs_rmapi_node_unlock();
        out
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gpu_id;
        f(None)
    }
}

/// Dedicated internal RM client ID owning display scanout VRAM buffers allocated by
/// `nvidia_rs_modeset.ko` out of `ControlNode.classes.memory`.
#[cfg(not(nv_rs_edu_guest))]
const MODESET_VRAM_CLIENT: u32 = nv_rs_core::rmapi::server::INTERNAL_CLIENT_MODESET_VRAM;
#[cfg(not(nv_rs_edu_guest))]
static MODESET_VRAM_NEXT_HANDLE: AtomicU32 = AtomicU32::new(1);
/// 128-byte `NV_MEMORY_ALLOCATION_PARAMS` scratch in `.bss` (guarded by `nv_rs_rmapi_lock`)
/// to keep `modeset_vram_alloc` stack frames small and avoid `memset`.
#[cfg(not(nv_rs_edu_guest))]
static mut MODESET_VRAM_BLOCK: [u8; nv_rs_core::rmapi::memory::PARAMS] =
    [0; nv_rs_core::rmapi::memory::PARAMS];

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn modeset_bar1_window(node: &mut Node, gpu_id: u32) -> Option<(u64, u64)> {
    if let Some(g) = crate::ga10x::get(gpu_id) {
        return Some((g.mem.bar1_phys, g.mem.bar1_mapped));
    }
    let facts = node.gpus.facts_mut(gpu_id)?;
    let (bar1, bar1_size) = facts.bars.map_or((0, 0), |b| (b.bar1, b.bar1_size));
    let runtime = runtime_bar1_window(gpu_id, facts.boot0);
    Some(nv_rs_core::mmu::bar1_setup::resolve_modeset_bar1_window(
        bar1, bar1_size, runtime,
    ))
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn modeset_vram_window(node: &mut Node, gpu_id: u32) -> Option<(u64, u64, u64, u64, bool)> {
    let (bar1_phys_base, bar1_mapped) = unsafe { modeset_bar1_window(node, gpu_id)? };
    let is_turing_plus = node
        .gpus
        .facts_mut(gpu_id)
        .is_some_and(|f| ((f.boot0 >> 20) & 0x1ff) >= 0x160);
    if let Some(g) = crate::ga10x::get(gpu_id) {
        return Some((
            g.mem.client_base,
            g.mem.client_last,
            bar1_phys_base,
            bar1_mapped,
            is_turing_plus,
        ));
    }
    let video = node.gpus.facts_mut(gpu_id)?.video?;
    Some((
        video.base,
        video.last,
        bar1_phys_base,
        bar1_mapped,
        is_turing_plus,
    ))
}

/// Allocates a contiguous VRAM scanout buffer for `nvidia_rs_modeset.ko` out of the
/// authoritative `ControlNode.classes.memory` allocator so `FB_GET_INFO_V2` and CUDA/UVM
/// share the exact same VRAM heap accounting.
///
/// `flags & 1 != 0` (`BAR1_MAPPABLE`) constrains the allocation to
/// `[client_base, min(client_last, bar1_mapped - 1)]`.
/// `flags & 2 != 0` selects generic block-linear `pte_kind` (`0x06` Turing+, `0xfe` pre-Turing).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
fn static_bar1_mappable(
    bar1_phys_base: u64,
    bar1_mapped: u64,
    offset: u64,
    size: u64,
) -> (bool, u64) {
    let mappable = bar1_phys_base != 0
        && bar1_mapped != 0
        && offset
            .checked_add(size)
            .is_some_and(|end| end <= bar1_mapped);
    (
        mappable,
        if mappable {
            bar1_phys_base.saturating_add(offset)
        } else {
            0
        },
    )
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_vram_alloc(
    gpu_id: u32,
    size: u64,
    align: u64,
    flags: u32,
    out: &mut crate::modeset_ffi::NvRsModesetVramAlloc,
) -> i32 {
    unsafe {
        if size == 0 || (align != 0 && !align.is_power_of_two()) {
            return EINVAL;
        }
        let Some(node) = live_rmapi_node_mut() else {
            return -19; // -ENODEV
        };
        let Some((heap_base, client_last, bar1_phys_base, bar1_mapped, is_turing_plus)) =
            modeset_vram_window(node, gpu_id)
        else {
            return -19; // -ENODEV
        };
        let dyn_bar1 = bar1_dynamic_active(gpu_id);
        let bar1_req = (flags & 1) != 0;
        // On dynamic-BAR1 GPUs, fail closed on `BAR1_MAPPABLE` modeset allocations until
        // DRM GEM VMA revocation is wired (scanout-only `flags & 1 == 0` stays supported).
        let region_last = if bar1_req {
            if dyn_bar1 || bar1_phys_base == 0 || bar1_mapped == 0 {
                return -12; // -ENOMEM
            }
            client_last.min(bar1_mapped.saturating_sub(1))
        } else {
            client_last
        };
        if heap_base > region_last {
            return -12; // -ENOMEM
        }
        let region = nv_rs_core::rmapi::memory::VideoRegion {
            base: heap_base,
            last: region_last,
        };
        let block = &mut *ptr::addr_of_mut!(MODESET_VRAM_BLOCK);
        let mut i = 0usize;
        while i < block.len() {
            ptr::write_volatile(&mut block[i], 0);
            i += 1;
        }
        let wr32 = |buf: &mut [u8], off: usize, v: u32| {
            let b = v.to_le_bytes();
            buf[off] = b[0];
            buf[off + 1] = b[1];
            buf[off + 2] = b[2];
            buf[off + 3] = b[3];
        };
        let wr64 = |buf: &mut [u8], off: usize, v: u64| {
            wr32(buf, off, v as u32);
            wr32(buf, off + 4, (v >> 32) as u32);
        };
        let eff_align = align.max(nv_rs_core::rmapi::memory::FRAME);
        // NV_MEMORY_ALLOCATION_PARAMS: owner (+0), flags (+8), attr (+24), size (+64), alignment (+72).
        wr32(block, 0, MODESET_VRAM_CLIENT);
        wr32(block, 8, nv_rs_core::rmapi::memory::FLAG_ALIGNMENT_FORCE);
        // PHYSICALITY_CONTIGUOUS (2 << 27) | LOCATION_VIDMEM (0 << 25) | PAGE_SIZE_BIG/64K (2 << 23).
        wr32(block, 24, (2u32 << 27) | (2u32 << 23));
        wr64(block, 64, size);
        wr64(block, 72, eff_align);

        // Same fault latch and scrub wait as a client 0x40 alloc. `video_alloc` alone
        // neither skips a live SCRUBBING span nor sees an unclean CE retire.
        // `Fallback` is not a finished scrub: zero it before scanout can map it,
        // the way a client 0x40 alloc does.
        let pte_kind = if (flags & 2) != 0 {
            if is_turing_plus {
                0x06
            } else {
                0xfe
            }
        } else {
            0x00
        };
        let granted = {
            let engine = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
            match gpu::grant_client_video(
                &mut node.classes.memory,
                engine,
                gpu_id,
                block,
                &region,
                is_turing_plus,
            ) {
                Ok(nv_rs_core::rmapi::memory::ScrubGrant::Clean(video)) => video,
                Ok(nv_rs_core::rmapi::memory::ScrubGrant::Fallback(video)) => {
                    if nv_rs_core::rmapi::channel::zero_granted_video(
                        &node.classes.memory,
                        engine,
                        &node.classes.channels,
                        gpu_id,
                        &video,
                        pte_kind,
                    )
                    .is_err()
                    {
                        node.classes.memory.free_scatter_id(video.scatter_id);
                        return -12; // -ENOMEM
                    }
                    video
                }
                Err(st) if st == nv_rs_core::rmapi::status::INVALID_ARGUMENT => return EINVAL,
                Err(_) => return -12, // -ENOMEM
            }
        };

        let mut handle = 0u32;
        for _ in 0..64 {
            let cand = MODESET_VRAM_NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
            if cand != 0
                && node
                    .classes
                    .memory
                    .find(MODESET_VRAM_CLIENT, cand)
                    .is_none()
            {
                handle = cand;
                break;
            }
        }
        if handle == 0 {
            node.classes.memory.free_scatter_id(granted.scatter_id);
            return -12; // -ENOMEM
        }
        let Some(gpu_gen) = node.gpus.instance_gen(gpu_id) else {
            node.classes.memory.free_scatter_id(granted.scatter_id);
            return -19; // -ENODEV
        };
        if node
            .classes
            .memory
            .insert(nv_rs_core::rmapi::memory::Object {
                client: MODESET_VRAM_CLIENT,
                handle,
                gpu: gpu_id,
                size: granted.size,
                backing: nv_rs_core::rmapi::memory::Backing::Video {
                    offset: granted.offset,
                    bytes: granted.size,
                    page: granted.page,
                    pte_kind,
                    scatter_id: granted.scatter_id,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .is_err()
        {
            node.classes.memory.free_scatter_id(granted.scatter_id);
            return -12; // -ENOMEM
        }

        let (is_bar1, out_bar1_phys) = if dyn_bar1 {
            (false, 0)
        } else {
            static_bar1_mappable(bar1_phys_base, bar1_mapped, granted.offset, granted.size)
        };
        *out = crate::modeset_ffi::NvRsModesetVramAlloc {
            vram_offset: granted.offset,
            bar1_phys: out_bar1_phys,
            size: granted.size,
            token: nv_rs_core::rmapi::system::GpuTable::encode_modeset_vram_token(gpu_gen, handle),
            pte_kind,
            bar1_mappable: u8::from(is_bar1),
            pad: [0; 6],
        };
        0
    }
}

/// Frees a VRAM scanout buffer previously allocated by [`modeset_vram_alloc`].
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_vram_free(gpu_id: u32, token: u64) {
    unsafe {
        let (token_gen, handle) =
            nv_rs_core::rmapi::system::GpuTable::decode_modeset_vram_token(token);
        if token_gen == 0 || handle == 0 {
            return;
        }
        let Some(node) = live_rmapi_node_mut() else {
            return;
        };
        if let Some(obj) = node.classes.memory.find(MODESET_VRAM_CLIENT, handle) {
            let obj_gpu = obj.gpu;
            let backing = obj.backing;
            if node
                .gpus
                .modeset_vram_token_matches(gpu_id, obj_gpu, token)
                .is_some()
            {
                let gpu = obj_gpu;
                // BAR1 first: a kernel `ioremap` and a dynamic BAR1 cookie go before the
                // frames are scrubbed or handed back (#1272).
                node.classes
                    .memory
                    .drop_mappings(MODESET_VRAM_CLIENT, handle, |mapping| {
                        nv_rs_core::rmapi::memory::release_video_mapping(
                            &mut KernelOs,
                            gpu,
                            mapping,
                        );
                    });
                if node
                    .classes
                    .memory
                    .remove(MODESET_VRAM_CLIENT, handle)
                    .is_some()
                {
                    // A Wayland client may still hold the scanout through an
                    // imported duplicate or an export pin.
                    #[cfg(not(nv_rs_edu_guest))]
                    nv_rs_core::rmapi::channel::release_video_if_unreferenced(
                        &mut node.classes.memory,
                        &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                        gpu,
                        backing,
                    );
                    #[cfg(nv_rs_edu_guest)]
                    {
                        let _ = (gpu, backing);
                    }
                }
            }
        }
    }
}

/// Resolves a client-owned RM video memory object (`0x0040` / `0x00003d06` imported FD)
/// into its VRAM offset, BAR1 physical address, size, and `pte_kind` so `nvidia_rs_modeset.ko`
/// can bind host-side `NV01_CONTEXT_DMA` descriptors for Ada/Ampere scanout.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn query_modeset_rm_mem(
    h_client: u32,
    h_memory: u32,
    out: &mut crate::modeset_ffi::NvRsModesetVramAlloc,
) -> i32 {
    unsafe {
        *out = crate::modeset_ffi::NvRsModesetVramAlloc::default();
        if h_client == 0 || h_memory == 0 {
            return -22; // -EINVAL
        }
        let Some(node) = live_rmapi_node_mut() else {
            return -19; // -ENODEV
        };
        let Some(obj) = node.classes.memory.find(h_client, h_memory) else {
            return -2; // -ENOENT
        };
        let gpu_id = obj.gpu;
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::Video {
                offset,
                bytes,
                pte_kind,
                scatter_id,
                ..
            } => {
                if scatter_id != 0 || bytes == 0 {
                    return -22; // -EINVAL
                }
                // Never hand out an unrefcounted dynamic BAR1 physical address to modeset/DRM.
                let (is_bar1, out_bar1_phys) = if bar1_dynamic_active(gpu_id) {
                    (false, 0)
                } else {
                    let (bar1_phys_base, bar1_mapped) =
                        modeset_bar1_window(node, gpu_id).unwrap_or((0, 0));
                    static_bar1_mappable(bar1_phys_base, bar1_mapped, offset, bytes)
                };
                *out = crate::modeset_ffi::NvRsModesetVramAlloc {
                    vram_offset: offset,
                    bar1_phys: out_bar1_phys,
                    size: bytes,
                    token: 0,
                    pte_kind: pte_kind as u8,
                    bar1_mappable: u8::from(is_bar1),
                    pad: [0; 6],
                };
                0
            }
            _ => -19, // -ENODEV
        }
    }
}

/// Acquires retained CPU `struct page **` backing for a page-backed RM sysmem or user-pages
/// handle (`Backing::System` or `Backing::UserPages`) owned by `h_client` so `kms_import_memory_fd`
/// can expose coherent CPU `mmap` access on imported fallback buffers.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn acquire_modeset_rm_sysmem_pages(
    h_client: u32,
    h_memory: u32,
    out_pages: *mut *mut core::ffi::c_void,
    out_page_count: *mut u32,
    out_size: *mut u64,
    out_pin_token: *mut u64,
) -> i32 {
    unsafe {
        if out_pages.is_null()
            || out_page_count.is_null()
            || out_size.is_null()
            || out_pin_token.is_null()
        {
            return -22; // -EINVAL
        }
        *out_pages = ptr::null_mut();
        *out_page_count = 0;
        *out_size = 0;
        *out_pin_token = 0;
        if h_client == 0 || h_memory == 0 {
            return -22; // -EINVAL
        }
        let Some(node) = live_rmapi_node_mut() else {
            return -19; // -ENODEV
        };
        let Some(obj) = node.classes.memory.find(h_client, h_memory) else {
            return -2; // -ENOENT
        };
        let bytes = obj.size;
        if bytes == 0 || (bytes & 0xfff) != 0 {
            return -22; // -EINVAL
        }
        let token = match obj.backing {
            nv_rs_core::rmapi::memory::Backing::System { pages, .. } => pages,
            nv_rs_core::rmapi::memory::Backing::UserPages {
                pages, writable, ..
            } => {
                if !writable {
                    return -95; // -EOPNOTSUPP
                }
                pages
            }
            _ => return -19, // -ENODEV
        };
        let rc = nv_rs_rmapi_os_acquire_kms_pages(
            token,
            bytes,
            out_pages,
            out_page_count,
            out_pin_token,
        );
        if rc == 0 {
            *out_size = bytes;
        }
        rc
    }
}

/// Reads slot `index` of a `0x00da` `NV_SEMAPHORE_SURFACE` handle owned by modeset client
/// `h_client` directly from its retained RM sysmem backing via `read_semsurf_value`
/// (`_semsurfGetValue`, handling both 64-bit and 32-bit + `maxSubmitted` layouts).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn read_modeset_semsurf_value(
    h_client: u32,
    h_semsurf: u32,
    index: u64,
    out_value: &mut u64,
) -> i32 {
    unsafe {
        *out_value = 0;
        if h_client == 0 || h_semsurf == 0 {
            return -22; // -EINVAL
        }
        let Some(node) = live_rmapi_node_mut() else {
            return -19; // -ENODEV
        };
        if node.server.client_owner(h_client) != Some(nv_rs_core::rmapi::server::KERNEL_MODESET_OWNER)
        {
            return -1; // -EPERM
        }
        let Some(entry) = node.classes.find(h_client, h_semsurf) else {
            return -2; // -ENOENT
        };
        if entry.kind != nv_rs_core::rmapi::gpu::Kind::SemaphoreSurface {
            return -22; // -EINVAL
        }
        let Some(rec) = node.classes.find_semsurf(entry.instance) else {
            return -2; // -ENOENT
        };
        let Some(slot_count) = node.classes.semsurf_slot_count(&rec) else {
            return -2; // -ENOENT
        };
        if index >= slot_count {
            return -22; // -EINVAL
        }
        match node.classes.read_semsurf_value(&rec, index, &mut KernelOs) {
            Ok(v) => {
                *out_value = v;
                0
            }
            Err(st) if st == nv_rs_core::rmapi::status::BUSY_RETRY => -11, // -EAGAIN
            Err(_) => -5,                                                  // -EIO
        }
    }
}

/// Resolves the CPU-accessible BAR1 physical address for `[vram_offset, vram_offset + size)`
/// on `gpu_id`, returning `0` on success, `-19` (`-ENODEV`) if `gpu_id` is unknown,
/// `-22` (`-EINVAL`) on invalid range, or `-34` (`-ERANGE`) if outside the BAR1 window.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_vram_bar1_info(
    gpu_id: u32,
    vram_offset: u64,
    size: u64,
    out_bar1_phys: &mut u64,
) -> i32 {
    unsafe {
        *out_bar1_phys = 0;
        if size == 0 {
            return EINVAL;
        }
        let Some(end) = vram_offset.checked_add(size) else {
            return EINVAL;
        };
        let Some(node) = live_rmapi_node_mut() else {
            return -19; // -ENODEV
        };
        if bar1_dynamic_active(gpu_id) {
            return -34; // -ERANGE (unrefcounted dynamic BAR1 addresses are never exposed)
        }
        let Some((bar1_phys_base, bar1_mapped)) = modeset_bar1_window(node, gpu_id) else {
            return -19; // -ENODEV
        };
        if bar1_phys_base == 0 || bar1_mapped == 0 || end > bar1_mapped {
            return -34; // -ERANGE
        }
        *out_bar1_phys = bar1_phys_base.saturating_add(vram_offset);
        0
    }
}

/// Reserves a revocable contiguous dynamic BAR1 aperture window for `[vram_offset, vram_offset + size)`
/// on a dynamic-BAR1 GPU (e.g. 256 MiB BAR1 Quadro GV100) for `nvidia_rs_modeset.ko` / `nvidia_rs_drm.ko`.
/// Returns `0` with `(*out_bar1_phys, *out_cookie)` on success, `-95` (`-EOPNOTSUPP`) when dynamic
/// BAR1 is not active on `gpu_id`, `-19` (`-ENODEV`) if the runtime/PM window is not live, or
/// `-12`/`-22` on allocation/range failure.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_bar1_map(
    gpu_id: u32,
    vram_offset: u64,
    size: u64,
    out_bar1_phys: &mut u64,
    out_cookie: &mut u64,
) -> i32 {
    *out_bar1_phys = 0;
    *out_cookie = 0;
    if size == 0 || vram_offset.checked_add(size).is_none() {
        return EINVAL;
    }
    unsafe {
        let Some(node) = live_rmapi_node_ref() else {
            return -19; // -ENODEV
        };
        if !bar1_dynamic_active(gpu_id) {
            return -95; // -EOPNOTSUPP
        }
        if !nv_rs_rmapi_dyn_bar1_is_live(gpu_id) {
            return -19; // -ENODEV
        }
        let Some(bar1_base_phys) = node.gpus.bar1_phys(gpu_id) else {
            return -19; // -ENODEV
        };
        let mut extents = crate::kernel_vec::AutoKernelVec::new();
        let cookie = match bar1_dynamic_map(gpu_id, &[(vram_offset, size)], false, false, &mut extents.0) {
            Ok(c) => c,
            Err(st) if st == nv_rs_core::rmapi::status::INVALID_ARGUMENT => return EINVAL,
            Err(_) => return -12, // -ENOMEM
        };
        let slice = extents.0.as_slice();
        if slice.len() != 1 || cookie == 0 {
            bar1_dynamic_unmap(gpu_id, cookie);
            return -12; // -ENOMEM
        }
        let Some(phys) = bar1_base_phys.checked_add(slice[0].base) else {
            bar1_dynamic_unmap(gpu_id, cookie);
            return EINVAL;
        };
        *out_bar1_phys = phys;
        *out_cookie = cookie;
        0
    }
}

/// Releases a dynamic BAR1 cookie previously obtained from [`modeset_bar1_map`].
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_bar1_unmap(gpu_id: u32, cookie: u64) {
    if cookie == 0 {
        return;
    }
    bar1_dynamic_unmap(gpu_id, cookie);
}

/// Looks up the `gpu_id` associated with an RM object `(client, handle)` under `nv_rs_rmapi_lock`.
#[inline(never)]
pub(crate) unsafe fn query_object_gpu_id(client: u32, handle: u32) -> Option<u32> {
    let node = unsafe { live_rmapi_node_ref() }?;
    node.classes.find(client, handle).map(|e| e.gpu_id)
}

/// Invalidates the C fast non-stall snapshot before an RMAPI operation or teardown that may
/// mutate event registrations, action masks, or async waiters, and re-syncs it on every return
/// path while the caller still holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
struct FastNonstallSyncGuard(*const Node);

#[cfg(not(nv_rs_edu_guest))]
impl FastNonstallSyncGuard {
    #[inline]
    fn enter(node: *const Node, escape: u32, top: &[u8]) -> Self {
        if nv_rs_core::rmapi::event::fast_nonstall_may_mutate(escape, top) {
            crate::gsp_route::invalidate_fast_nonstall_table();
        }
        Self(node)
    }

    #[inline]
    fn enter_invalidated(node: *const Node) -> Self {
        crate::gsp_route::invalidate_fast_nonstall_table();
        Self(node)
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for FastNonstallSyncGuard {
    fn drop(&mut self) {
        unsafe { crate::gsp_route::sync_fast_nonstall_table(&*self.0) };
    }
}

/// Executes a kernel-mode `rm_kernel_rmapi_op` command from `nvidia_rs_modeset.ko`
/// against the live `ControlNode` and GSP-RM (caller holds `nv_rs_rmapi_lock`).
///
/// `ops_cmd` layout verified against 580.178.04 `nv-kernel.o_binary` `rm_kernel_rmapi_op` (`0x115430`):
/// - `+0x00`: `u32` NVOS opcode:
///   - `0x00` = NVOS00 (`RM_FREE`, `0x10` B inline at `+8`)
///   - `0x02` = NVOS02 (`RM_ALLOC_MEMORY`, `0x38` B inline at `+8`, device-node semantics)
///   - `0x15` = NVOS64 (`RM_ALLOC` / `Nv04AllocWithAccessKernel`, `0x30` B inline at `+8`, `status` at `+0x28`)
///   - `0x20` = NVOS32 (`RM_VID_HEAP_CONTROL`, **pointer** at `+8` to `0xb8` B `NVOS32_PARAMETERS`)
///   - `0x21` = NVOS33 (`RM_MAP_MEMORY`, `0x38` B inline at `+8`)
///   - `0x22` = NVOS34 (`RM_UNMAP_MEMORY`, `0x20` B inline at `+8`)
///   - `0x27` = NVOS39 (`RM_ALLOC_CONTEXT_DMA2`, `0x38` B inline at `+8`)
///   - `0x2e` = NVOS46 (`RM_MAP_MEMORY_DMA`, `0x40` B inline at `+8`)
///   - `0x2f` = NVOS47 (`RM_UNMAP_MEMORY_DMA`, `0x30` B inline at `+8`)
///   - `0x31` = NVOS49 (`RM_BIND_CONTEXT_DMA`, `0x10` B inline at `+8`)
///   - `0x36` = NVOS54 (`RM_CONTROL`, `0x20` B inline at `+8`)
///   - `0x37` = NVOS55 (`RM_DUP_OBJECT`, `0x1c` B inline at `+8`)
///   - `0x3d` = NVOS61 (`AddVblankCallback`, handled in `modeset_ffi::nv_rs_modeset_op`)
///   - `0x3e` = NVOS57 (`RM_SHARE`, `0x18` B inline at `+8`)
#[inline(never)]
pub(crate) unsafe fn execute_kernel_rmapi_op(ops_cmd: *mut core::ffi::c_void) {
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = ops_cmd;
    }
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        if ops_cmd.is_null() {
            return;
        }
        let node = RMAPI_NODE_PTR;
        if node.is_null() {
            return;
        }
        if !is_aligned(node) {
            return;
        }
        let op = *(ops_cmd as *const u32);
        let (escape, top_len, control_node, is_ptr) = match op {
            0x00 => (0x29u32, 0x10usize, true, false), // NVOS00 -> NV_ESC_RM_FREE
            0x02 => (0x27u32, 0x38usize, false, false), // NVOS02 -> NV_ESC_RM_ALLOC_MEMORY
            0x15 => (0x2bu32, 0x30usize, true, false), // NVOS64 -> NV_ESC_RM_ALLOC
            0x20 => (0x4au32, 0xb8usize, true, true),  // NVOS32* -> NV_ESC_RM_VID_HEAP_CONTROL
            0x21 => (0x4eu32, 0x38usize, true, false), // NVOS33 -> NV_ESC_RM_MAP_MEMORY
            0x22 => (0x4fu32, 0x20usize, true, false), // NVOS34 -> NV_ESC_RM_UNMAP_MEMORY
            0x27 => (0x54u32, 0x38usize, true, false), // NVOS39 -> NV_ESC_RM_ALLOC_CONTEXT_DMA2
            0x2e => (0x57u32, 0x40usize, true, false), // NVOS46 -> NV_ESC_RM_MAP_MEMORY_DMA
            0x2f => (0x58u32, 0x30usize, true, false), // NVOS47 -> NV_ESC_RM_UNMAP_MEMORY_DMA
            0x31 => (0x59u32, 0x10usize, true, false), // NVOS49 -> NV_ESC_RM_BIND_CONTEXT_DMA
            0x36 => (0x2au32, 0x20usize, true, false), // NVOS54 -> NV_ESC_RM_CONTROL
            0x37 => (0x34u32, 0x1cusize, true, false), // NVOS55 -> NV_ESC_RM_DUP_OBJECT
            0x3e => (0x35u32, 0x18usize, true, false), // NVOS57 -> NV_ESC_RM_SHARE
            _ => return,
        };
        let top_ptr = if is_ptr {
            let p = *((ops_cmd as *const u8).add(8) as *const u64) as *mut u8;
            if p.is_null() {
                return;
            }
            p
        } else {
            (ops_cmd as *mut u8).add(8)
        };
        let top = slice::from_raw_parts_mut(top_ptr, top_len);
        const MODESET_OWNER: u64 = nv_rs_core::rmapi::server::KERNEL_MODESET_OWNER;
        // When modeset duplicates an object on behalf of a userspace ioctl requester
        // (e.g. DRM SEMSURF_FENCE_CTX_CREATE), enforce the requesting process's RM
        // share policy before elevating to MODESET_OWNER. Also refuse unprivileged
        // duplication of any `0x00da` semaphore surface alias owned by MODESET_OWNER
        // itself so a caller cannot bypass requester checks by naming modeset's own
        // `dev->h_client` and duplicated alias handle. Because the DRM import ABI
        // carries only numeric `(rm_client, rm_object)` handles with no `/dev/nvidiactl`
        // file descriptor, authorization intentionally relies on `Server::may_dup_from`
        // (same TGID, CAP_SYS_ADMIN, or explicit `NV_ESC_RM_SHARE`).
        #[cfg(not(nv_rs_edu_guest))]
        if escape == 0x34 && top.len() >= 0x1c {
            let h_client_src = nv_rs_core::le::idx::u32(top, 0x0c);
            let h_object_src = nv_rs_core::le::idx::u32(top, 0x10);
            let src_is_modeset = (&*node).server.client_owner(h_client_src) == Some(MODESET_OWNER);
            let src_is_semsurf = (&*node)
                .server
                .object(h_client_src, h_object_src)
                .is_some_and(|obj| obj.class == nv_rs_core::rmapi::gpu::CLASS_SEMAPHORE_SURFACE);
            if !src_is_modeset || src_is_semsurf {
                let user_caller = Caller {
                    owner: u64::MAX,
                    pid: nv_rs_current_tgid(),
                    admin: nv_rs_os_capable_admin(),
                    gpu_access: 0,
                    pinned: false,
                };
                if src_is_modeset
                    || !(&*node)
                        .server
                        .may_dup_from(&user_caller, h_client_src, h_object_src)
                {
                    nv_rs_core::le::idx::put_u32(
                        top,
                        0x18,
                        nv_rs_core::rmapi::status::INSUFFICIENT_PERMISSIONS.0,
                    );
                    return;
                }
            }
        }
        let call = Call {
            caller: Caller {
                owner: MODESET_OWNER,
                pid: 0,
                admin: true,
                gpu_access: u32::MAX,
                pinned: false,
            },
            escape,
            control_node,
        };
        #[cfg(not(nv_rs_edu_guest))]
        let _fast_sync_guard = FastNonstallSyncGuard::enter(node as *const Node, escape, top);
        let (params_ptr, params_len) = match (&mut *node).prepare(&call, top) {
            Step::Finish(_) => return,
            Step::Copy { address, len } => (address as *mut u8, len),
        };
        let params = if !params_ptr.is_null() && params_len != 0 {
            slice::from_raw_parts_mut(params_ptr, params_len)
        } else {
            &mut []
        };
        let nested = match Node::nested_plan(top, params) {
            Some(plan) if plan.input != 0 && plan.len != 0 => {
                slice::from_raw_parts_mut(plan.input as *mut u8, plan.len)
            }
            _ => &mut [],
        };
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::ga10x::any_active() {
                if crate::gsp_route::pre(
                    &mut *node,
                    &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                    MODESET_OWNER,
                    control_node,
                    escape,
                    top,
                    params,
                    nested,
                )
                .is_some()
                {
                    return;
                }
            }
            if escape == 0x57 && top.len() >= 60 {
                let h_client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let h_mem = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
                if let Some(m) = (&*node).classes.memory.find(h_client, h_mem) {
                    if (&*node).server.client_owner(h_client) == Some(MODESET_OWNER)
                        && matches!(
                            m.backing,
                            nv_rs_core::rmapi::memory::Backing::UserPages { .. }
                        )
                        && crate::gsp_bringup::has_session_for(m.gpu)
                    {
                        top[0x38..0x3c].copy_from_slice(&0x56u32.to_le_bytes());
                        return;
                    }
                }
            }
            let local_mem_free = escape == 0x29
                && top.len() >= 12
                && (&*node)
                    .classes
                    .memory
                    .find(
                        u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                        u32::from_le_bytes([top[8], top[9], top[10], top[11]]),
                    )
                    .is_some_and(|m| {
                        matches!(
                            m.backing,
                            nv_rs_core::rmapi::memory::Backing::UserPages { .. }
                        )
                    });
            let host_watchdog_ctrl = escape == 0x2a
                && top.len() >= 12
                && crate::gsp_route::is_host_watchdog_control(nv_rs_core::le::idx::u32(top, 8));
            if !local_mem_free
                && !host_watchdog_ctrl
                && crate::gsp_bringup::any_active_session()
                && matches!(escape, 0x29 | 0x2a | 0x2b | 0x34 | 0x57)
            {
                if let Some(target_gpu) = (&*node).escape_target_gpu_id(escape, top, params) {
                    if crate::gsp_bringup::has_session_for(target_gpu)
                        && crate::gsp_bringup::forward_escape(target_gpu, escape, top, params)
                            .is_some()
                    {
                        if escape == 0x29 {
                            crate::gsp_route::post_forwarded_free(target_gpu, top);
                        }
                        return;
                    }
                }
            }
        }
        let mut pending = UserWrites::default();
        let _ver_guard = if is_build_version_escape(escape, top) {
            Some(VersionLockGuard::acquire())
        } else {
            None
        };
        #[cfg(not(nv_rs_edu_guest))]
        let prev_locked_gpc_range = snapshot_e0af_locked_range(&*node, escape, top, params);
        #[cfg(not(nv_rs_edu_guest))]
        let value = (&mut *node).execute_full_kernel(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            &call,
            top,
            params,
            nested,
            &mut pending,
        );
        #[cfg(nv_rs_edu_guest)]
        let value = (&mut *node).execute_full_kernel(
            &mut KernelOs,
            &mut nv_rs_core::rmapi::channel::NoEngine,
            &call,
            top,
            params,
            nested,
            &mut pending,
        );
        #[cfg(not(nv_rs_edu_guest))]
        if crate::ga10x::any_active() {
            crate::gsp_route::post(
                &mut *node,
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                escape,
                top,
                params,
                MODESET_OWNER,
                value,
            );
        }
        #[cfg(not(nv_rs_edu_guest))]
        publish_e0af_locked_range(&mut *node, escape, top, params, value, prev_locked_gpc_range);
        #[cfg(nv_rs_edu_guest)]
        let _ = value;
        for (index, write) in pending.writes[..pending.count].iter().enumerate() {
            let text = pending.text(index);
            let dst = write.address as *mut u8;
            let src = text.as_ptr();
            let len = text.len();
            if !dst.is_null() && len != 0 && (dst as usize) != (src as usize) {
                let mut i = 0;
                while i < len {
                    ptr::write_volatile(dst.add(i), *src.add(i));
                    i += 1;
                }
            }
        }
    }
}

/// Runs the escape and returns the ioctl result. `writes` receives up to three buffers to
/// copy to user memory and `write_count` their number.
///
/// # Safety
/// As for `nv_rs_rmapi_prepare`; `params` holds the `params_length` bytes that call asked
/// for; `nested` holds `nested_length` bytes when `nv_rs_rmapi_nested_plan` returned 1;
/// `writes` has room for three entries. A non-null `os_desc` points to the ioctl's
/// exclusively borrowed pin slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_execute(
    node: *mut Node,
    owner: u64,
    file_owner: u64,
    admin: bool,
    control_node: bool,
    gpu_access: u32,
    escape: u32,
    top: *mut u8,
    top_length: usize,
    params: *mut u8,
    params_length: usize,
    nested: *mut u8,
    nested_length: usize,
    writes: *mut RmapiWrite,
    write_count: *mut u32,
    os_desc: *mut OsDescPin,
    build_major: *mut u32,
) -> i32 {
    unsafe {
        if !valid(node)
            || (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || (params.is_null() && params_length != 0)
            || (nested.is_null() && nested_length != 0)
            || writes.is_null()
            || write_count.is_null()
            || build_major.is_null()
        {
            return EINVAL;
        }
        #[cfg(all(not(nv_rs_edu_guest), not(feature = "host")))]
        if escape == nv_rs_core::rmapi::escape::RM_FREE {
            crate::uvm_interface_ffi::notify_backing_retirement();
        }
        ptr::write(write_count, 0);
        #[cfg(not(nv_rs_edu_guest))]
        if ANY_CE_INVALIDATED {
            refresh_invalidated_ce_states(&mut *node);
        }
        #[cfg(not(nv_rs_edu_guest))]
        sync_live_pstate_low_power(&mut *node);
        ptr::write(build_major, 0);
        let top = block(top, top_length);
        #[cfg(not(nv_rs_edu_guest))]
        let caller_pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let caller_pid = 0u32;
        let caller = Caller {
            owner,
            pid: caller_pid,
            admin,
            gpu_access,
            pinned: false,
        };
        if escape == ESC_CHECK_VERSION_STR {
            // rm_perform_version_check; nv.c accepts it on the control node only.
            return if control_node {
                let _ver_guard = VersionLockGuard::acquire();
                (&mut *node).check_version_str_for_pid(file_owner, caller_pid, top)
            } else {
                EINVAL
            };
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            // Lazily sync current process Linux nice on RM ioctls so renice takes effect immediately
            // even before the periodic 250ms scanner runs.
            if matches!(escape, 0x2a | 0x2b) {
                let pid = nv_rs_current_tgid();
                let start_time = nv_rs_current_start_time();
                let uid = nv_rs_current_uid();
                let nice = nv_rs_current_nice();
                let has_desktop_cap = nv_rs_current_has_desktop_cap();
                let mut comm = [0u8; 16];
                nv_rs_current_comm(comm.as_mut_ptr(), comm.len());
                if (&mut *node).gpu_nice.update_linux_nice_with_sample(
                    pid,
                    start_time,
                    Some(uid),
                    nice,
                    Some(&comm),
                    Some(has_desktop_cap),
                ) > 0
                {
                    drain_gpu_nice_sync(node);
                }
            }
        }
        if escape == nv_rs_core::rmapi::escape::RM_CONTROL && control_node && top.len() == 0x20 {
            let call = Call {
                caller,
                escape,
                control_node,
            };
            match (&*node).prepare_with_file_owner(&call, file_owner, None, top) {
                Step::Finish(0) => return 1,
                Step::Finish(value) => return value,
                Step::Copy { len, .. } => {
                    if params_length != len {
                        let st = nv_rs_core::rmapi::status::INVALID_ARGUMENT.0.to_le_bytes();
                        top[28] = st[0];
                        top[29] = st[1];
                        top[30] = st[2];
                        top[31] = st[3];
                        return 1;
                    }
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        let _fast_sync_guard = FastNonstallSyncGuard::enter(node as *const Node, escape, top);
        #[cfg(not(nv_rs_edu_guest))]
        {
            let params_slice = block(params, params_length);
            // GA10x GPUs run by GSP-RM are routed per GPU (gsp_route.rs)
            if crate::ga10x::any_active() {
                if let Some(v) = crate::gsp_route::pre(
                    &mut *node,
                    &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                    owner,
                    control_node,
                    escape,
                    top,
                    params_slice,
                    block(nested, nested_length),
                ) {
                    return v;
                }
            }
            // Turing–Blackwell live GSP-RM RPC forwarding (`ALLOC`/`CONTROL`/`FREE`/`DUP_OBJECT`/`MAP_MEMORY_DMA`),
            // routed strictly per-GPU so mixed Pre-GSP (GV100) + GSP-RM (Turing–Blackwell) hosts
            // never misroute Pre-GSP escapes into a GSP-RM session (#127).
            if escape == 0x57 && top.len() >= 60 {
                let h_client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let h_mem = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
                if let Some(m) = (&*node).classes.memory.find(h_client, h_mem) {
                    if (&*node).server.client_owner(h_client) == Some(owner)
                        && matches!(
                            m.backing,
                            nv_rs_core::rmapi::memory::Backing::UserPages { .. }
                        )
                        && crate::gsp_bringup::has_session_for(m.gpu)
                    {
                        top[0x38..0x3c].copy_from_slice(&0x56u32.to_le_bytes());
                        return 0;
                    }
                }
            }
            let local_mem_free = escape == 0x29
                && top.len() >= 12
                && (&*node)
                    .classes
                    .memory
                    .find(
                        u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                        u32::from_le_bytes([top[8], top[9], top[10], top[11]]),
                    )
                    .is_some_and(|m| {
                        matches!(
                            m.backing,
                            nv_rs_core::rmapi::memory::Backing::UserPages { .. }
                        )
                    });
            let host_watchdog_ctrl = escape == 0x2a
                && top.len() >= 12
                && crate::gsp_route::is_host_watchdog_control(nv_rs_core::le::idx::u32(top, 8));
            if !local_mem_free
                && !host_watchdog_ctrl
                && crate::gsp_bringup::any_active_session()
                && matches!(escape, 0x29 | 0x2a | 0x2b | 0x34 | 0x57)
            {
                if let Some(target_gpu) = (&*node).escape_target_gpu_id(escape, top, params_slice) {
                    // Only the caller's own clients are forwarded; anything else falls through
                    // to `execute_full`, which applies the client and share checks.
                    if crate::gsp_bringup::has_session_for(target_gpu)
                        && (&*node).gsp_forward_allowed(&caller, escape, top)
                        && crate::gsp_bringup::forward_escape(target_gpu, escape, top, params_slice)
                            .is_some()
                    {
                        if escape == 0x29 {
                            crate::gsp_route::post_forwarded_free(target_gpu, top);
                        }
                        return 0;
                    }
                }
            }
            // Live PMU/MIG controls run before `execute_full`, so they get its client check
            // here: the caller must own `hClient`.
            if escape == 0x2a
                && top.len() >= 32
                && (&*node).server.client_owned_by(
                    u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                    &caller,
                )
            {
                let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                if cmd != 0x2080_1702 {
                    if let Some(target_gpu) =
                        (&*node).escape_target_gpu_id(escape, top, params_slice)
                    {
                        if matches!(
                            cmd,
                            0x2080_a618
                                | 0x2080_a619
                                | 0x2080_a61a
                                | 0x2080_a61d
                                | 0x2080_a61f
                                | 0x2080_e61d
                                | 0x2080_e61e
                        ) {
                            let has_user_override = gpu_power_limit_mw(target_gpu) != 0;
                            if let Some(f) = (&mut *node).gpus.facts_mut(target_gpu) {
                                if let Some(limits) = gpu_vbios_power_limits(target_gpu) {
                                    f.set_vbios_pwr_limits(limits, has_user_override);
                                } else {
                                    f.clear_vbios_pwr_limits(has_user_override);
                                }
                            }
                        }
                        if !crate::ga10x::is_ga10x(target_gpu)
                            && !crate::gsp_bringup::has_session_for(target_gpu)
                        {
                            if let Some(st) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
                                .handle_pmu_mig_control(target_gpu, cmd, params_slice)
                            {
                                let b = st.0.to_le_bytes();
                                top[28] = b[0];
                                top[29] = b[1];
                                top[30] = b[2];
                                top[31] = b[3];
                                return 0;
                            }
                        }
                    }
                }
            }
        }
        let call = Call {
            caller,
            escape,
            control_node,
        };
        let mut pending = UserWrites::default();
        let _ver_guard = if is_build_version_escape(escape, top) {
            Some(VersionLockGuard::acquire())
        } else {
            None
        };
        #[cfg(not(nv_rs_edu_guest))]
        let mut local_interleave_req: Option<(u32, [u8; 4])> = None;
        #[cfg(not(nv_rs_edu_guest))]
        let prev_locked_gpc_range =
            snapshot_e0af_locked_range(&*node, escape, top, block(params, params_length));
        #[cfg(not(nv_rs_edu_guest))]
        if escape == 0x2a
            && top.len() >= 32
            && params_length == 4
            && !params.is_null()
            && (&*node).server.client_owned_by(
                u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                &caller,
            )
        {
            let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
            let object = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
            let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
            if matches!(cmd, 0xa06c_0107 | 0xa06f_0109)
                && (&*node).classes.find(client, object).is_some_and(|e| {
                    (cmd == 0xa06c_0107 && e.kind == nv_rs_core::rmapi::gpu::Kind::ChannelGroup)
                        || (cmd == 0xa06f_0109 && e.kind == nv_rs_core::rmapi::gpu::Kind::Channel)
                })
            {
                let p = block(params, params_length);
                let orig = [p[0], p[1], p[2], p[3]];
                let req_level = u32::from_le_bytes(orig);
                if req_level > 2 {
                    let b = nv_rs_core::rmapi::status::INVALID_ARGUMENT.0.to_le_bytes();
                    top[28] = b[0];
                    top[29] = b[1];
                    top[30] = b[2];
                    top[31] = b[3];
                    return 0;
                }
                let has_nice_cap = nv_rs_os_capable_admin() || nv_rs_os_capable_nice();
                let can_unpriv_high = on_can_unpriv_high_interleave(&(&*node).gpu_nice);
                let eff_level = on_interleave_request(
                    &mut (&mut *node).gpu_nice,
                    client,
                    object,
                    req_level,
                    has_nice_cap,
                )
                .unwrap_or(req_level);
                if !nv_rs_core::gpu_nice::interleave_level_permitted(
                    nv_rs_core::gpu_nice::interleave_table_requires_nice(cmd),
                    req_level,
                    eff_level,
                    has_nice_cap,
                    can_unpriv_high,
                ) {
                    let b = nv_rs_core::rmapi::status::INSUFFICIENT_PERMISSIONS
                        .0
                        .to_le_bytes();
                    top[28] = b[0];
                    top[29] = b[1];
                    top[30] = b[2];
                    top[31] = b[3];
                    return 0;
                }
                let b = eff_level.to_le_bytes();
                p[0] = b[0];
                p[1] = b[1];
                p[2] = b[2];
                p[3] = b[3];
                local_interleave_req = Some((eff_level, orig));
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        let value = (&mut *node).execute_full_with_file_owner(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            &call,
            file_owner,
            top,
            block(params, params_length),
            block(nested, nested_length),
            &mut pending,
            os_desc.as_mut(),
        );
        #[cfg(not(nv_rs_edu_guest))]
        let local_interleave_eff = if let Some((eff_level, orig)) = local_interleave_req {
            let p = block(params, params_length);
            if p.len() >= 4 {
                p[0] = orig[0];
                p[1] = orig[1];
                p[2] = orig[2];
                p[3] = orig[3];
            }
            Some(eff_level)
        } else {
            None
        };
        #[cfg(not(nv_rs_edu_guest))]
        if crate::ga10x::any_active() {
            crate::gsp_route::post(
                &mut *node,
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                escape,
                top,
                block(params, params_length),
                owner,
                value,
            );
        }
        #[cfg(not(nv_rs_edu_guest))]
        if value == 0 {
            // Sync live PMGR power limit (`0x2080e61e` `nvidia-smi -pl`) into per-GPU governor
            // on ALL GPU paths (including Pre-GSP Volta/GV100 where `ga10x::any_active()` is false, #136).
            if escape == 0x2a && top.len() >= 32 {
                let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let object = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
                let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                let st = u32::from_le_bytes([top[28], top[29], top[30], top[31]]);
                if matches!(cmd, 0xa06c_0107 | 0xa06f_0109) {
                    let p = block(params, params_length);
                    let attempted_lvl = local_interleave_eff
                        .or_else(|| {
                            (p.len() >= 4).then(|| u32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                        })
                        .and_then(nv_rs_core::gpu_nice::InterleaveLevel::from_u32);
                    if st == 0 {
                        if let Some(lvl) = attempted_lvl {
                            (&mut *node)
                                .gpu_nice
                                .reconcile_direct_interleave_write(client, object, lvl);
                            drain_gpu_nice_sync_node(&mut *node);
                        } else {
                            (&mut *node)
                                .gpu_nice
                                .invalidate_tsg_by_obj(client, object, None);
                        }
                    } else if st == 0x65 {
                        (&mut *node)
                            .gpu_nice
                            .invalidate_tsg_by_obj(client, object, attempted_lvl);
                    }
                } else if cmd == 0xa06c_0103 && params_length >= 8 {
                    let p = block(params, params_length);
                    if p.len() >= 8 {
                        let written_us =
                            u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]);
                        if st == 0 {
                            (&mut *node)
                                .gpu_nice
                                .reconcile_direct_timeslice_write(client, object, written_us);
                            drain_gpu_nice_sync_node(&mut *node);
                        } else if st == 0x65 {
                            (&mut *node).gpu_nice.invalidate_tsg_timeslice_by_obj(
                                client,
                                object,
                                Some(written_us),
                            );
                        }
                    }
                }
                if st == 0 {
                    if let Some(gid) =
                        (&*node).escape_target_gpu_id(escape, top, block(params, params_length))
                    {
                        if cmd == 0x2080_1702 {
                            // Service pending PFIFO/PGRAPH interrupts only AFTER full RMAPI
                            // client/object/class/param validation succeeded in `execute_full`,
                            // quiescing any live IRQ handle so polling never aliases the IRQ thread.
                            nv_rs_rmapi_service_interrupts_for_gpu(gid);
                        } else if cmd == 0x2080_e61e {
                            if let Some(f) = (&mut *node).gpus.facts_mut(gid) {
                                set_gpu_power_limit_mw(gid, f.power_limit_mw);
                                // GPUs without a live telemetry poll never refresh `power1_cap`, so
                                // publish the accepted (or reset-to-default) limit to hwmon as well.
                                publish_power_cap_mw(gid, f.power_limit_mw);
                            }
                        } else if cmd == 0x2080_e0af {
                            publish_e0af_locked_range(
                                &mut *node,
                                escape,
                                top,
                                block(params, params_length),
                                value,
                                prev_locked_gpc_range,
                            );
                        } else if (cmd & 0xffff_0000) == 0xa06f_0000
                            || (cmd & 0xffff_0000) == 0xc36f_0000
                            || (cmd & 0xffff_0000) == 0xa06c_0000
                        {
                            // Channel/TSG schedule or kick control: wake idle P-state governor (#169).
                            signal_gpu_activity(gid);
                        }
                    }
                }
            } else if escape == 0x2b {
                // RM object/channel allocation targeting a GPU wakes idle P-state governor (#169).
                if let Some(gid) =
                    (&*node).escape_target_gpu_id(escape, top, block(params, params_length))
                {
                    signal_gpu_activity(gid);
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        if value == 0 && escape == 0x2b && top.len() >= 0x20 {
            let class = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
            let st = if top.len() >= 0x30 {
                u32::from_le_bytes([top[40], top[41], top[42], top[43]])
            } else {
                u32::from_le_bytes([top[28], top[29], top[30], top[31]])
            };
            if st == 0 {
                let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let parent = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
                let handle = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                if class == 0xa06c {
                    if let Some(gpu_id) = (&*node)
                        .classes
                        .channels
                        .group(client, handle)
                        .map(|g| g.gpu)
                    {
                        if !crate::ga10x::is_ga10x(gpu_id)
                            && !crate::gsp_bringup::has_session_for(gpu_id)
                        {
                            let eng_type = if params_length >= 16 {
                                let p = block(params, params_length);
                                u32::from_le_bytes([p[12], p[13], p[14], p[15]])
                            } else {
                                1
                            };
                            if let Some(pol) =
                                on_tsg_alloc(&mut *node, gpu_id, client, handle, eng_type)
                            {
                                (&mut *node)
                                    .gpu_nice
                                    .set_tsg_channel_preempt_supported(client, handle, false);
                                let (st_sched, il_mode) = {
                                    let classes = &mut (&mut *node).classes;
                                    let mut os = KernelOs;
                                    classes.channels.set_scheduling_report_with_memory(
                                        &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                                        &mut classes.memory,
                                        &mut os,
                                        client,
                                        handle,
                                        pol.timeslice_us,
                                        pol.interleave as u8,
                                    )
                                };
                                if st_sched == nv_rs_core::rmapi::status::OK {
                                    (&mut *node).gpu_nice.confirm_tsg_applied_with_fallback(
                                        client,
                                        handle,
                                        pol,
                                        il_mode == nv_rs_core::rmapi::channel::RunlistInterleaveMode::UniformFallback,
                                    );
                                } else if st_sched == nv_rs_abi::NvStatus(0x65) {
                                    (&mut *node)
                                        .gpu_nice
                                        .mark_tsg_partial_unknown(client, handle, pol);
                                } else {
                                    (&mut *node).gpu_nice.mark_tsg_needs_sync(client, handle);
                                }
                            }
                        }
                    }
                } else if matches!(
                    class,
                    0xb06f
                        | 0xc06f
                        | 0xc36f
                        | 0xc46f
                        | 0xc56f
                        | 0xc76f
                        | 0xc86f
                        | 0xc96f
                        | 0xca6f
                        | 0xcb6f
                ) {
                    if let Some(ch) = (&*node).classes.channels.channel(client, handle) {
                        let gpu_id = ch.gpu;
                        let tsg_handle = ch.group;
                        let rm_group = ch.rm_group;
                        if tsg_handle != 0
                            && !crate::ga10x::is_ga10x(gpu_id)
                            && !crate::gsp_bringup::has_session_for(gpu_id)
                        {
                            if rm_group != 0 {
                                let eng_type = (&*node)
                                    .classes
                                    .channels
                                    .group(client, rm_group)
                                    .map_or(1, |g| g.engine_param);
                                if let Some(pol) =
                                    on_tsg_alloc(&mut *node, gpu_id, client, rm_group, eng_type)
                                {
                                    (&mut *node)
                                        .gpu_nice
                                        .set_tsg_channel_preempt_supported(client, rm_group, false);
                                    let (st_sched, il_mode) = {
                                        let classes = &mut (&mut *node).classes;
                                        let mut os = KernelOs;
                                        classes.channels.set_scheduling_report_with_memory(
                                            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                                            &mut classes.memory,
                                            &mut os,
                                            client,
                                            rm_group,
                                            pol.timeslice_us,
                                            pol.interleave as u8,
                                        )
                                    };
                                    if st_sched == nv_rs_core::rmapi::status::OK {
                                        (&mut *node).gpu_nice.confirm_tsg_applied_with_fallback(
                                            client,
                                            rm_group,
                                            pol,
                                            il_mode == nv_rs_core::rmapi::channel::RunlistInterleaveMode::UniformFallback,
                                        );
                                    } else if st_sched == nv_rs_abi::NvStatus(0x65) {
                                        (&mut *node)
                                            .gpu_nice
                                            .mark_tsg_partial_unknown(client, rm_group, pol);
                                    } else {
                                        (&mut *node).gpu_nice.mark_tsg_needs_sync(client, rm_group);
                                    }
                                }
                            }
                            let _ = on_channel_alloc(
                                &mut (&mut *node).gpu_nice,
                                client,
                                tsg_handle,
                                handle,
                                false,
                            );
                        }
                    }
                } else if (class & 0xff) == 0xc0 {
                    if let Some(ch) = (&*node).classes.channels.channel(client, parent) {
                        if ch.group != 0
                            && !crate::ga10x::is_ga10x(ch.gpu)
                            && !crate::gsp_bringup::has_session_for(ch.gpu)
                        {
                            let _ = on_channel_alloc(
                                &mut (&mut *node).gpu_nice,
                                client,
                                ch.group,
                                parent,
                                true,
                            );
                        }
                    }
                }
            }
        }
        #[cfg(nv_rs_edu_guest)]
        let value = (&mut *node).execute_full_with_file_owner(
            &mut KernelOs,
            &mut nv_rs_core::rmapi::channel::NoEngine,
            &call,
            file_owner,
            top,
            block(params, params_length),
            block(nested, nested_length),
            &mut pending,
            os_desc.as_mut(),
        );
        if caller_pid != 0
            && value == 0
            && is_build_version_escape(escape, top)
            && top.get(28..32) == Some(&[0; 4])
        {
            let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
            let major = nv_rs_core::rmapi::node::build_version_reply_major(
                cmd,
                block(params, params_length),
                &pending,
            );
            ptr::write(build_major, major.unwrap_or(0));
        }
        for (index, write) in pending.writes[..pending.count].iter().enumerate() {
            let mut out_write = RmapiWrite {
                address: write.address,
                data: write.text.as_ptr(),
                length: write.text.len(),
                inline_data: [0; 64],
                use_inline: false,
            };
            if write.is_driver_version && pending.driver_version_len != 0 {
                let len = pending.driver_version_len.min(63);
                let mut i = 0usize;
                while i <= len {
                    out_write.inline_data[i] = core::hint::black_box(pending.driver_version[i]);
                    i += 1;
                }
                out_write.data = ptr::null();
                out_write.length = len + 1;
                out_write.use_inline = true;
            }
            ptr::write(writes.add(index), out_write);
        }
        ptr::write(write_count, pending.count as u32);
        value
    }
}

/// A parameter or string copy faulted; see `ControlNode::copy_fault`.
///
/// # Safety
/// `top` holds `top_length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_copy_fault(
    escape: u32,
    top: *mut u8,
    top_length: usize,
    output: bool,
) -> i32 {
    unsafe {
        if top.is_null() || top_length > TOP_MAX {
            return EINVAL;
        }
        Node::copy_fault(escape, block(top, top_length), output)
    }
}

/// Node exit: releases the UVM pins that waited for the node mutex. C calls it before the
/// rmapi memory leak check, and the CLOSE_SHUTDOWN_OWNER close calls it again (a no-op then).
/// Returns the count of UVM pins that could not be released at all, for C to report.
///
/// # Safety
/// Node exit holds neither lock. Takes bridge, then node: the order the shutdown close uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_drain_uvm_unpins() -> u32 {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let _bridge = crate::modeset_ffi::LockGuard::acquire();
        let _node = RmapiNodeLockGuard::acquire();
        crate::uvm_interface_ffi::drain_pending_unpins();
        crate::uvm_interface_ffi::UVM_UNPIN_LEAKS.load(core::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        0
    }
}

/// The file identified by `owner` was released: its clients are freed.
///
/// # Safety
/// For a file close, the caller holds the node mutex. For CLOSE_SHUTDOWN_OWNER,
/// node exit has exclusive access to the initialized node and holds neither lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_close(node: *mut Node, owner: u64) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        if owner == CLOSE_SHUTDOWN_OWNER {
            nv_rs_rmapi_drain_uvm_unpins();
            #[cfg(not(nv_rs_edu_guest))]
            {
                if !(&mut *ptr::addr_of_mut!(LIVE_ENGINES)).shutdown_quiesced() {
                    return EBUSY;
                }
                crate::gsp_route::invalidate_fast_nonstall_table();
                crate::ga10x::end_all();
                crate::gsp_bringup::teardown_all_gsp_sessions();
                crate::uvm_interface_ffi::nv_rs_uvm_reclaim_backings();
                build_versions::clear();
                RMAPI_NODE_PTR = ptr::null_mut();
            }
            ptr::drop_in_place(node);
            return 0;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            // Invalidate the hardirq fast-post snapshot before `gsp_route::close` begins mutating
            // client routing or non-stall action masks, keeping IRQ-thread fallback active until
            // Rust teardown and snapshot rebuild complete under the caller's node mutex.
            let fast_sync_guard = FastNonstallSyncGuard::enter_invalidated(node as *const Node);
            (&*node).server.for_each_client_of_owner(owner, |client| {
                crate::gsp_route::unpublish_fast_semsurf_client(client);
            });
            crate::gsp_route::close(&mut (*node).gpu_nice, owner);
            (&*node).server.for_each_client_of_owner(owner, |client| {
                crate::gsp_bringup::remove_client_tracking(client);
            });
            let freed = (&mut *node).close_full(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                owner,
            ) as i32;
            // the RUSD objects of the closed clients drop out of what GSP-RM polls
            crate::gsp_route::rusd_reconcile(&mut *node);
            drop(fast_sync_guard);
            #[cfg(not(feature = "host"))]
            crate::uvm_interface_ffi::notify_backing_retirement();
            freed
        }
        #[cfg(nv_rs_edu_guest)]
        {
            (&mut *node).close_with(&mut KernelOs, owner) as i32
        }
    }
}

/// A file of the device node `minor` was opened; the first one attaches the GPU.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_open(node: *mut Node, minor: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        match (&mut *node).gpu_open(minor) {
            Ok(()) => 0,
            Err(error) => error,
        }
    }
}

/// Number of BAR0 registers the first open of a GV100's device node reads
/// (`node::ATTACH_REGISTERS`: the Jtag word 0x1373a0 and the display fuse word 0x21c04 of
/// the original's attach-time presence check of the display engines, then the eleven
/// PCE-LCE words 0x104040..0x104060, 0x104034 and 0x104038 the copy-engine class update of
/// the original's KernelCE StateLoad reads). All are read, none is written.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_attach_register_count() -> u32 {
    ATTACH_REGISTERS.len() as u32
}
/// BAR0 offset of attach register `index` of the GPU behind `minor`
/// (`Node::gpu_attach_register`: the temperature entry is the chip's sensor), or `u32::MAX`.
/// `*optional` (when not null) is whether a failed read of it may be passed on as all ones
/// (`node::attach_register_optional`) instead of leaving the snapshot unpublished.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`; `optional` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_attach_register(
    node: *mut Node,
    minor: u32,
    index: u32,
    optional: *mut bool,
) -> u32 {
    unsafe {
        if !optional.is_null() {
            optional.write(node::attach_register_optional(index as usize));
        }
        if !valid(node) {
            return u32::MAX;
        }
        (&*node)
            .gpu_attach_register(minor, index as usize)
            .unwrap_or(u32::MAX)
    }
}

/// Whether the attach registers of the GPU behind `minor` are still to be read.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_needs_registers(node: *mut Node, minor: u32) -> bool {
    unsafe { valid(node) && (&mut *node).gpu_needs_attach_registers(minor) }
}

/// Hands over the `nv_rs_rmapi_attach_register_count()` values read from the GPU.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`; `values` holds `count` readable words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_attach_registers(
    node: *mut Node,
    minor: u32,
    values: *const u32,
    count: u32,
) -> i32 {
    unsafe {
        if !valid(node) || values.is_null() || count as usize != ATTACH_REGISTERS.len() {
            return EINVAL;
        }
        let mut words = core::mem::MaybeUninit::<[u32; ATTACH_REGISTERS.len()]>::uninit();
        let dst = words.as_mut_ptr().cast::<u32>();
        for index in 0..ATTACH_REGISTERS.len() {
            dst.add(index).write_volatile(values.add(index).read());
        }
        let words = words.assume_init();
        #[cfg(not(test))]
        let words = {
            let mut words = words;
            unsafe extern "C" {
                fn nv_rs_disable_ecc() -> bool;
            }
            if nv_rs_disable_ecc() {
                // Dynamic zero-reboot ECC disable: clear the ECC-enabled status bit
                // without flashing InfoROM so RMAPI / NVML reports ECC off.
                words[22] &= !1;
            }
            words
        };
        match (&mut *node).gpu_attach_registers(minor, &words) {
            Ok(()) => {
                // The QEMU EDU fixture supplies the recorded GV100 static info alongside its
                // register transcript. It has no FECS or physical graphics engine to start.
                #[cfg(nv_rs_edu_guest)]
                {
                    let gpus = &mut (&mut *node).gpus;
                    if let Some(f) = gpus
                        .gpu_id_of_minor(minor)
                        .and_then(|id| gpus.facts_mut(id))
                    {
                        f.gv100_gr_static_info_loaded =
                            f.is_gv100() && f.pci_device_id == 0x11e8_1234;
                    }
                }
                // If display is not fused off (NV_FUSE_STATUS_OPT_DISPLAY bit 0 == 0),
                // configure live NVDisplay heads in modeset_ffi using the real `boot0`
                // (not `words[0]`, which is `0x1373a0` JTAG).
                if (words[1] & 1) == 0 {
                    #[cfg(all(not(test), not(nv_rs_edu_guest)))]
                    {
                        let boot0 = (&*node)
                            .gpus
                            .gpu_id_of_minor(minor)
                            .and_then(|id| (&mut *node).gpus.facts_mut(id))
                            .map_or(0, |f| f.boot0);
                        crate::modeset_ffi::configure_live_display(boot0, words[1]);
                    }
                }
                0
            }
            Err(error) => error,
        }
    }
}

/// Populates host CPU facts for `NV0000_CTRL_CMD_SYSTEM_GET_CPU_INFO` (0x102).
///
/// # Safety
/// `node` was initialized and `info` points to a valid `HostCpuInfo` struct; called during
/// `nv_rs_rmapi_node_init` or under the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_cpu_info(
    node: *mut Node,
    info: *const nv_rs_core::rmapi::client::HostCpuInfo,
) -> i32 {
    unsafe {
        if !valid(node) || info.is_null() {
            return EINVAL;
        }
        let src = &*info;
        let props = &mut (&mut *node).gpus.props;
        props.cpu_info.cpu_type = src.cpu_type;
        props.cpu_info.capabilities = src.capabilities;
        props.cpu_info.clock_mhz = src.clock_mhz;
        props.cpu_info.l1_data_cache_kb = src.l1_data_cache_kb;
        props.cpu_info.l2_data_cache_kb = src.l2_data_cache_kb;
        props.cpu_info.data_cache_line_bytes = src.data_cache_line_bytes;
        props.cpu_info.num_logical_cpus = src.num_logical_cpus;
        props.cpu_info.num_physical_cpus = src.num_physical_cpus;
        let mut i = 0usize;
        while i < 52 {
            props.cpu_info.name[i] = core::hint::black_box(src.name[i]);
            i += 1;
        }
        props.cpu_info.family = src.family;
        props.cpu_info.model = src.model;
        props.cpu_info.stepping = src.stepping;
        props.cpu_info.cores_on_die = src.cores_on_die;
        props.cpu_info_valid = true;
        0
    }
}

/// PCI vendor and device id of the machine's first host bridge: the chipset inputs of the
/// host capabilities (0x801402).
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_host_bridge(
    node: *mut Node,
    vendor: u16,
    device: u16,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let chipset = &mut (&mut *node).gpus.props.chipset;
        chipset.bridge_vendor = vendor;
        chipset.bridge_device = device;
        0
    }
}

/// Sets the PCIe P2P override bitmask (`force_p2p` module param; default `0x11`,
/// `0x211` enables PCIe P2P Atomics).
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex or is in `nv_rs_rmapi_node_init`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_force_p2p(node: *mut Node, force_p2p: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        (&mut *node).gpus.force_p2p = force_p2p;
        0
    }
}

fn auto_default_version_for_abi() -> &'static [u8] {
    // A driver profile (`ga10x_gsp_rm`) is that release's userspace ABI, whatever `gsp_abi` says.
    if nv_rs_core::rmapi::abi::current() == nv_rs_core::rmapi::abi::Abi::Gmc {
        return nv_rs_core::rmapi::abi::identity(nv_rs_core::rmapi::abi::Abi::Gmc).driver_version;
    }
    #[cfg(not(nv_rs_edu_guest))]
    {
        if crate::ga10x::gsp_enabled() {
            // When `driver_version=auto` runs on a host that only carries 580.196.07 GSP-RM
            // firmware (e.g. distro security updates replacing 580.178.04), select 580.196.07
            // up front so the very first CUDA client sees the matching release before GPU open
            // and `gsprm_load` does not emit a spurious -ENOENT trying 580.178.04 first.
            // Probe both the stock `nvidia/` and private `nvdriver/` firmware namespaces
            // (matching `nv_rs_request_gsp_firmware` in `firmware_store.h`).
            let has_178 = unsafe {
                nv_rs_firmware_installed(b"nvidia/580.178.04/gsp_ga10x.bin\0".as_ptr())
                    || nv_rs_firmware_installed(b"nvdriver/580.178.04/gsp_ga10x.bin\0".as_ptr())
                    || nv_rs_firmware_installed(b"nvidia/580.178.04/gsp_tu10x.bin\0".as_ptr())
                    || nv_rs_firmware_installed(b"nvdriver/580.178.04/gsp_tu10x.bin\0".as_ptr())
            };
            if !has_178 {
                let has_196 = unsafe {
                    nv_rs_firmware_installed(b"nvidia/580.196.07/gsp_ga10x.bin\0".as_ptr())
                        || nv_rs_firmware_installed(b"nvdriver/580.196.07/gsp_ga10x.bin\0".as_ptr())
                        || nv_rs_firmware_installed(b"nvidia/580.196.07/gsp_tu10x.bin\0".as_ptr())
                        || nv_rs_firmware_installed(b"nvdriver/580.196.07/gsp_tu10x.bin\0".as_ptr())
                };
                if has_196 {
                    return b"580.196.07";
                }
            }
        }
        nv_rs_core::rmapi::client::default_auto_driver_version(
            crate::ga10x::gsp_enabled(),
            crate::gsp_bringup::gsp_abi(),
        )
    }
    #[cfg(nv_rs_edu_guest)]
    {
        b"580.178.04"
    }
}

/// Configures strict stock `NV_ESC_CHECK_VERSION_STR` matching (`strict_version_check`
/// module param; default `false`).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_set_strict_version_check(strict: bool) {
    let _ver_guard = VersionLockGuard::acquire();
    nv_rs_core::rmapi::client::set_strict_version_check(strict);
}

/// Copies the active global/auto driver version string (NUL-terminated) into `out` and
/// returns its byte length excluding NUL (`0` if `out` is null or `out_len == 0`).
///
/// # Safety
/// `out` must be writable for `out_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_get_driver_version(out: *mut u8, out_len: usize) -> usize {
    unsafe {
        if out.is_null() || out_len == 0 {
            return 0;
        }
        let mut buf = [0u8; 64];
        let len = {
            let _ver_guard = VersionLockGuard::acquire();
            nv_rs_core::rmapi::client::copy_driver_version(&mut buf)
        };
        let copy_len = len.min(out_len - 1);
        let mut i = 0usize;
        while i < copy_len {
            ptr::write_volatile(out.add(i), buf[i]);
            i += 1;
        }
        ptr::write_volatile(out.add(copy_len), 0);
        copy_len
    }
}

#[cfg(not(nv_rs_edu_guest))]
mod build_versions {
    use core::{ffi::c_void, num::NonZeroU32, ptr};
    use nv_rs_core::rmapi::build_versions::BuildVersions;

    unsafe extern "C" {
        fn nv_rs_rmapi_current_tgid(retain: bool) -> *mut c_void;
        fn nv_rs_rmapi_tgid_alive(tgid: *mut c_void) -> bool;
        fn nv_rs_rmapi_put_tgid(tgid: *mut c_void);
    }

    #[derive(PartialEq, Eq)]
    struct TgidRef(*mut c_void);

    impl Drop for TgidRef {
        fn drop(&mut self) {
            unsafe { nv_rs_rmapi_put_tgid(self.0) };
        }
    }

    // Lookups, reservations, and completion hold nv_rs_rmapi_lock. Shutdown
    // runs after the device files have been drained.
    static mut VERSIONS: BuildVersions<TgidRef, super::kernel_alloc::KernelAlloc> =
        BuildVersions::new();

    pub(super) unsafe fn lookup() -> Option<u32> {
        let tgid = unsafe { nv_rs_rmapi_current_tgid(false) };
        unsafe { (&*ptr::addr_of!(VERSIONS)).lookup(|process| process.0 == tgid) }
    }

    pub(super) unsafe fn reserve() -> Option<usize> {
        let tgid = TgidRef(unsafe { nv_rs_rmapi_current_tgid(true) });
        unsafe {
            (&mut *ptr::addr_of_mut!(VERSIONS))
                .reserve(tgid, |process| nv_rs_rmapi_tgid_alive(process.0))
        }
    }

    pub(super) unsafe fn finish(reservation: usize, major: u32) {
        unsafe { (&mut *ptr::addr_of_mut!(VERSIONS)).finish(reservation, NonZeroU32::new(major)) };
    }

    pub(super) unsafe fn clear() {
        unsafe { (&mut *ptr::addr_of_mut!(VERSIONS)).clear() };
    }
}

/// Reserve a slot before delivering a build-version reply. The caller holds the RM node lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_reserve_build_version() -> usize {
    #[cfg(not(nv_rs_edu_guest))]
    return unsafe { build_versions::reserve() }.unwrap_or(usize::MAX);
    #[cfg(nv_rs_edu_guest)]
    usize::MAX
}

/// Commit or discard a reply under the RM node lock. Zero denotes a failed copyout.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_finish_build_version(reservation: usize, major: u32) {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        build_versions::finish(reservation, major)
    };
    #[cfg(nv_rs_edu_guest)]
    let _ = (reservation, major);
}

fn current_build_major() -> Option<u32> {
    #[cfg(not(nv_rs_edu_guest))]
    return unsafe { build_versions::lookup() };
    #[cfg(nv_rs_edu_guest)]
    None
}

/// Returns the current process's unambiguous RM major version for UVM open.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock()`.
pub(crate) unsafe fn negotiated_major_for_pid(pid: u32) -> Option<u32> {
    #[cfg(not(nv_rs_edu_guest))]
    {
        if pid == 0 {
            return None;
        }
        unsafe {
            let node = RMAPI_NODE_PTR;
            if node.is_null() {
                return None;
            }
            (&*node).negotiated_major_for_pid(pid, current_build_major())
        }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = pid;
        None
    }
}

#[cfg(not(nv_rs_edu_guest))]
unsafe extern "C" {
    fn nv_rs_firmware_installed(name: *const u8) -> bool;
}

/// Selects the driver profile from `ga10x_gsp_rm` (`nv_rs_core::profile::request`): `580` keeps the 580.178.04 path,
/// `<release>` / `<major>` a compiled-in profile, `auto` the newest profile whose GSP firmware is installed. Writes
/// the selected release (NUL-terminated) to `version` and its open report items to `open_items`. Returns 1 with a
/// profile, 2 with an explicitly requested profile whose firmware is not installed (selected all the same: the
/// firmware is loaded at the first open, so the operator may still install it; the caller warns), 0 for the 580 path,
/// -1 for a release no profile covers, -2 for `auto` without installed firmware (both keep the 580 path). Called once during module init, before `nv_rs_rmapi_set_driver_version` (whose `auto` default
/// follows the interface) and before the device nodes are registered.
///
/// # Safety
/// `value` is `len` readable bytes (or null with `len` 0); `version` is `version_len` writable bytes or null;
/// `open_items` is null or writable.
/// Not in the EDU guest build (no GA10x adapter there; the guest keeps the 580 interface).
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_profile_select(
    value: *const u8,
    len: usize,
    version: *mut u8,
    version_len: usize,
    open_items: *mut u32,
) -> i32 {
    use nv_rs_core::profile::{self, Request, PROFILES};
    let value = if value.is_null() || len == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(value, len) }
    };
    // the whole firmware set the AD10x/GA10x boot loads (GSP-RM image and the boot ucodes): a partial install
    // would commit the release's userspace interface and then fail at the first open
    let installed = |i: usize| {
        let fw = &PROFILES[i].firmware;
        unsafe {
            nv_rs_firmware_installed(fw.gsp_ga10x.as_ptr())
                && nv_rs_firmware_installed(fw.ucodes_ga10x.as_ptr())
        }
    };
    let (index, result) = match profile::request(value) {
        Request::R580 => (None, 0),
        Request::Unknown => (None, -1),
        Request::Profile(i) => (Some(i), if installed(i) { 1 } else { 2 }),
        Request::Auto => match profile::newest_first().find(|&i| installed(i)) {
            Some(i) => (Some(i), 1),
            None => (None, -2),
        },
    };
    profile::select(index);
    if let Some(i) = index {
        let p = PROFILES[i];
        if !version.is_null() && version_len > 0 {
            let n = p.version.len().min(version_len - 1);
            for (k, &b) in p.version.as_bytes()[..n].iter().enumerate() {
                unsafe { version.add(k).write_volatile(b) };
            }
            unsafe { version.add(n).write_volatile(0) };
        }
        if !open_items.is_null() {
            unsafe { open_items.write(p.open_items) };
        }
    }
    result
}

/// Whether the module-configured `driver_version` names a userspace major this build
/// supports (580/615/620). The C open paths call this before attaching a GPU or handing
/// out the control node, so an unsupported pair such as 595 userspace on 580 GSP-RM fails
/// with `-EPROTO` instead of being advertised and stalling the client.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_driver_version_supported() -> bool {
    let _ver_guard = VersionLockGuard::acquire();
    let mut buf = [0u8; 64];
    let len = nv_rs_core::rmapi::client::copy_configured_driver_version(&mut buf);
    nv_rs_core::rmapi::client::driver_version_major_supported(&buf[..len])
}

/// Records the calling process's own library build version (for example from a
/// mapped `libcuda.so.<ver>`) on `file_owner` in `driver_version=auto` permissive
/// mode when `file_owner` has not explicitly negotiated via `0xd2` (#1592).
/// Returns `0` when recorded or safely ignored, or `-ENOMEM` (`-12`) when an
/// eligible hint cannot be stored.
///
/// # Safety
/// `node` must be a valid initialized `Node` pointer held under `nv_rs_rmapi_lock`.
/// `version` must be valid for `len` bytes when `len != 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_hint_caller_version(
    node: *mut Node,
    file_owner: u64,
    pid: u32,
    version: *const u8,
    len: usize,
) -> i32 {
    unsafe {
        if !valid(node) || version.is_null() || len == 0 {
            return 0;
        }
        let s = slice::from_raw_parts(version, len.min(63));
        let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
        let _ver_guard = VersionLockGuard::acquire();
        (&mut *node).hint_caller_build_version(file_owner, pid, &s[..end])
    }
}

/// Sets an optional runtime override for the reported NVIDIA driver version string.
/// Empty or `"auto"` enables auto-selection: 615.71.09 under the 615 interface, else from `gsp_abi`
/// (`620.73.04` / `580.178.04`)
/// and adopts valid versions negotiated by userspace clients.
///
/// # Safety
/// `ptr` must be valid for `len` bytes when `len != 0`. Called once during module init.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_driver_version(ptr: *const u8, len: usize) {
    unsafe {
        let raw = if ptr.is_null() || len == 0 {
            &[][..]
        } else {
            let s = slice::from_raw_parts(ptr, len.min(63));
            let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
            &s[..end]
        };
        let is_auto = raw.is_empty()
            || (raw.len() == 4
                && raw[0] == b'a'
                && raw[1] == b'u'
                && raw[2] == b't'
                && raw[3] == b'o');
        let _ver_guard = VersionLockGuard::acquire();
        if is_auto {
            let default_ver = auto_default_version_for_abi();
            nv_rs_core::rmapi::client::set_auto_driver_version(true);
            nv_rs_core::rmapi::client::set_configured_driver_version(default_ver);
            nv_rs_core::rmapi::client::set_driver_version_override(default_ver);
        } else {
            nv_rs_core::rmapi::client::set_auto_driver_version(false);
            nv_rs_core::rmapi::client::set_configured_driver_version(raw);
            nv_rs_core::rmapi::client::set_driver_version_override(raw);
        }
    }
}

/// Sets the GSP-RM wire protocol ABI version (`620` = 620.70.06 MCTP+NVDM default,
/// `580` = 580.178.04 legacy).
///
/// Returns `false` when `gsp_abi_ver` is neither `580` nor `620`; the active ABI is
/// then left unchanged, so an out-of-range `gsp_abi` module parameter keeps the
/// default framing instead of silently selecting the 620 wire protocol.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_set_gsp_abi(gsp_abi_ver: u32) -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        match nv_rs_core::gpu::gsp_rpc::GspAbiVersion::from_module_param(gsp_abi_ver) {
            Some(abi) => {
                crate::gsp_bringup::set_gsp_abi(abi);
                let _ver_guard = VersionLockGuard::acquire();
                if nv_rs_core::rmapi::client::is_auto_driver_version() {
                    let default_ver = auto_default_version_for_abi();
                    nv_rs_core::rmapi::client::sync_auto_booted_driver_version(default_ver);
                }
                true
            }
            None => false,
        }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gsp_abi_ver;
        true
    }
}

/// A file of the device node `minor` was released; with the last one the GPU is detached
/// and the devices bound to it are freed. Returns the number of devices freed.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_release(node: *mut Node, minor: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        // the last file: gpu_release_full frees every device of the GPU
        #[cfg(not(nv_rs_edu_guest))]
        let last_open_gpu = (&*node).gpus.last_open_gpu(minor);
        #[cfg(not(nv_rs_edu_guest))]
        let fast_sync_guard =
            last_open_gpu.map(|_| FastNonstallSyncGuard::enter_invalidated(node as *const Node));
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(gpu_id) = last_open_gpu {
            crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);
            crate::gsp_route::free_channel_groups_of_gpu(
                &mut *node,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                gpu_id,
            );
        }
        #[cfg(not(nv_rs_edu_guest))]
        let freed = (&mut *node).gpu_release_full(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            minor,
        ) as i32;
        #[cfg(nv_rs_edu_guest)]
        let freed = (&mut *node).gpu_release_with(&mut KernelOs, minor) as i32;
        #[cfg(not(nv_rs_edu_guest))]
        let retired_gpu = if let Some(gpu_id) = (&*node).gpus.gpu_id_of_minor(minor) {
            if freed > 0 && crate::gsp_bringup::has_active_session(gpu_id) {
                let _ = crate::gsp_bringup::teardown_gsp_rm(gpu_id);
            }
            // nvdriver's device trees of a GA10x GPU went: their GSP-RM mirrors go too
            if freed > 0 {
                crate::gsp_route::sync_gpu(&mut *node, gpu_id);
                crate::gsp_route::rusd_reconcile(&mut *node);
            }
            freed > 0
        } else {
            false
        };
        #[cfg(not(nv_rs_edu_guest))]
        {
            drop(fast_sync_guard);
            #[cfg(not(feature = "host"))]
            if retired_gpu {
                crate::uvm_interface_ffi::notify_backing_retirement();
            }
            #[cfg(feature = "host")]
            let _ = retired_gpu;
        }
        freed
    }
}

/// The NV status of `NV_ESC_REGISTER_FD` for a calling file and the file its descriptor
/// names (`target_control`: it is a control file of this driver).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_register_fd(
    caller_registered: bool,
    target_control: bool,
    target_registered: bool,
    same_file: bool,
) -> u32 {
    let caller = FileRole {
        registered: caller_registered,
        referenced: false,
    };
    let target = FileRole {
        registered: target_registered,
        referenced: false,
    };
    node::register_fd(&caller, target_control.then_some(&target), same_file).0
}

/// C-compatible per-PID GPU priority summary row for `/proc/driver/nvidia/gpu-prio`.
#[repr(C)]
pub struct GpuNiceRow {
    pub pid: u32,
    pub uid: u32,
    pub linux_nice: i32,
    pub gpu_nice: i32,
    pub timeslice_us: u64,
    pub start_time: u64,
    pub gr_tsgs: u16,
    pub ce_tsgs: u16,
    pub other_tsgs: u16,
    pub has_override: u8,
    pub is_desktop: u8,
    pub class_id: u8,
    pub interleave: u8,
    pub gfx_preempt: u8,
    pub compute_preempt: u8,
    pub comm: [u8; 16],
    pub interleave_fallback: u8,
    pub ambiguous_pid: u8,
    pub pad: [u8; 2],
}

/// Updates global GPU nice policy knobs (`>= 0` sets `!= 0`, `< 0` preserves existing).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_set_policy(
    node: *mut Node,
    auto_nice: i32,
    desktop_boost: i32,
    preempt_policy: i32,
    drain: bool,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let mut cfg = (&*node).gpu_nice.config();
        if auto_nice >= 0 {
            cfg.auto_nice = auto_nice != 0;
        }
        if desktop_boost >= 0 {
            cfg.desktop_boost = desktop_boost != 0;
        }
        if preempt_policy >= 0 {
            cfg.preempt_policy = preempt_policy != 0;
        }
        (&mut *node).gpu_nice.set_config(cfg);
        #[cfg(not(nv_rs_edu_guest))]
        if drain {
            drain_gpu_nice_sync(node);
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = drain;
        0
    }
}

/// Reads global GPU nice policy knobs and active PID/TSG counts.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; non-null outputs are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_get_policy(
    node: *mut Node,
    auto_out: *mut u32,
    desktop_out: *mut u32,
    preempt_out: *mut u32,
    pids_out: *mut u32,
    tsgs_out: *mut u32,
) {
    unsafe {
        if !valid(node) {
            return;
        }
        let tbl = &(&*node).gpu_nice;
        let cfg = tbl.config();
        if !auto_out.is_null() {
            ptr::write(auto_out, u32::from(cfg.auto_nice));
        }
        if !desktop_out.is_null() {
            ptr::write(desktop_out, u32::from(cfg.desktop_boost));
        }
        if !preempt_out.is_null() {
            ptr::write(preempt_out, u32::from(cfg.preempt_policy));
        }
        if !pids_out.is_null() {
            ptr::write(pids_out, tbl.active_pid_count() as u32);
        }
        if !tsgs_out.is_null() {
            ptr::write(tsgs_out, tbl.active_tsg_count() as u32);
        }
    }
}

/// Refreshes `interleave_fallback` flags from live runlist state before enumerating rows.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_refresh_fallbacks(node: *mut Node) {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        if valid(node) {
            sync_gpu_nice_interleave_fallbacks(&mut *node);
        }
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = node;
}

/// Reads the `index`-th active GPU PID summary row. Returns `1` if populated, `0` at end.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_get_row(
    node: *mut Node,
    index: u32,
    out: *mut GpuNiceRow,
) -> i32 {
    unsafe {
        if !valid(node) || out.is_null() {
            return 0;
        }
        let Some(sum) = (&*node).gpu_nice.pid_summary(index as usize) else {
            return 0;
        };
        ptr::write(
            out,
            GpuNiceRow {
                pid: sum.pid,
                uid: sum.uid,
                linux_nice: i32::from(sum.linux_nice),
                gpu_nice: i32::from(sum.effective_nice),
                timeslice_us: sum.policy.timeslice_us,
                start_time: sum.start_time,
                gr_tsgs: sum.gr_tsgs,
                ce_tsgs: sum.ce_tsgs,
                other_tsgs: sum.other_tsgs,
                has_override: u8::from(sum.has_override),
                is_desktop: u8::from(sum.is_desktop),
                class_id: sum.policy.class as u8,
                interleave: sum.policy.interleave as u8,
                gfx_preempt: sum.applied_preempt.gfx as u8,
                compute_preempt: sum.applied_preempt.compute as u8,
                comm: sum.comm,
                interleave_fallback: u8::from(sum.interleave_fallback),
                ambiguous_pid: u8::from(sum.ambiguous_pid),
                pad: [0; 2],
            },
        );
        1
    }
}

/// Returns the number of currently tracked active TSGs.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_active_count(node: *mut Node) -> u32 {
    unsafe {
        if !valid(node) {
            return 0;
        }
        (&*node).gpu_nice.active_tsg_count() as u32
    }
}

/// Returns `true` while any active TSG or tracked PID (including overrides) exists.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_has_tracked(node: *mut Node) -> bool {
    unsafe {
        if !valid(node) {
            return false;
        }
        let tbl = &(&*node).gpu_nice;
        tbl.active_tsg_count() > 0 || tbl.active_pid_count() > 0
    }
}

/// Copies what GSP-RM 580 wrote into the mapped 620-layout RUSD shadows (`gsp_route::rusd_refresh`); returns the
/// delay in ms before the next call, 0 when no shadow is mapped.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rusd_refresh(node: *mut Node) -> u32 {
    unsafe {
        if !valid(node) {
            return 0;
        }
        crate::gsp_route::rusd_refresh(&mut *node)
    }
}

/// Collects up to `cap` tracked PIDs into `out_pids` and returns the count written.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `out_pids` holds `cap` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_list_pids(
    node: *mut Node,
    out_pids: *mut u32,
    cap: u32,
) -> u32 {
    unsafe {
        if !valid(node) || out_pids.is_null() || cap == 0 {
            return 0;
        }
        let slice = slice::from_raw_parts_mut(out_pids, cap as usize);
        (&*node).gpu_nice.list_tracked_pids(slice) as u32
    }
}

/// Queries tracked metadata for `pid` (verifying `live_start_time` if non-zero).
/// Returns `1` if tracked for this process instance, `0` otherwise.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; non-null out pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_query_pid(
    node: *mut Node,
    pid: u32,
    live_start_time: u64,
    uid_out: *mut u32,
    eff_nice_out: *mut i32,
    linux_nice_out: *mut i32,
    has_override_out: *mut u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return 0;
        }
        (&mut *node)
            .gpu_nice
            .retire_if_stale_pid(pid, live_start_time);
        let Some((uid, eff, lnice, has_ov)) =
            (&*node).gpu_nice.query_pid_access(pid, live_start_time)
        else {
            return 0;
        };
        if !uid_out.is_null() {
            ptr::write(uid_out, uid);
        }
        if !eff_nice_out.is_null() {
            ptr::write(eff_nice_out, i32::from(eff));
        }
        if !linux_nice_out.is_null() {
            ptr::write(linux_nice_out, i32::from(lnice));
        }
        if !has_override_out.is_null() {
            ptr::write(has_override_out, u8::from(has_ov));
        }
        1
    }
}

/// Computes the effective GPU nice a process would receive using `policy_for`,
/// optionally ignoring any current explicit override (`ignore_override = true` for `auto` checks).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `comm` is readable for `comm_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_preview_nice(
    node: *mut Node,
    pid: u32,
    live_start_time: u64,
    live_nice: i32,
    comm: *const u8,
    comm_len: usize,
    live_has_desktop_cap: bool,
    ignore_override: bool,
) -> i32 {
    unsafe {
        if !valid(node) {
            return 0;
        }
        let comm_slice = if comm.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(comm, comm_len.min(16)))
        };
        i32::from((&*node).gpu_nice.preview_effective_nice(
            pid,
            live_start_time,
            live_nice,
            comm_slice,
            live_has_desktop_cap,
            ignore_override,
        ))
    }
}

/// Sets or clears (`clear_override = true`) a GPU-only nice override or admin desktop-trust
/// grant (`admin_desktop`: `< 0` preserve, `0` clear, `> 0` grant) for `pid` and syncs hardware.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `comm` is readable for `comm_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_set_pid(
    node: *mut Node,
    pid: u32,
    start_time: u64,
    uid: u32,
    comm: *const u8,
    comm_len: usize,
    has_desktop_cap: i32,
    linux_nice: i32,
    override_nice: i32,
    clear_override: bool,
    admin_desktop: i32,
) -> i32 {
    unsafe {
        if !valid(node) || pid == 0 {
            return EINVAL;
        }
        let comm_slice = if comm.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(comm, comm_len.min(16)))
        };
        let cap_opt = (has_desktop_cap >= 0).then_some(has_desktop_cap > 0);
        let adm_opt = (admin_desktop >= 0).then_some(admin_desktop > 0);
        let ov = if clear_override {
            None
        } else {
            let Some(n) = nv_rs_core::gpu_nice::GpuNice::new(override_nice) else {
                return EINVAL;
            };
            Some(n)
        };
        match (&mut *node).gpu_nice.set_override_with_sample(
            pid, start_time, uid, comm_slice, cap_opt, linux_nice, ov, adm_opt,
        ) {
            Ok(_) => {
                #[cfg(not(nv_rs_edu_guest))]
                drain_gpu_nice_sync(node);
                0
            }
            Err(e) => e,
        }
    }
}

/// Syncs a tracked PID's observed Linux `task_nice` (or retires it if `!alive`) to GPU hardware.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `comm` is readable for `comm_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_sync_pid(
    node: *mut Node,
    pid: u32,
    start_time: u64,
    uid: u32,
    linux_nice: i32,
    comm: *const u8,
    comm_len: usize,
    has_desktop_cap: i32,
    alive: bool,
    drain: bool,
) -> i32 {
    unsafe {
        if !valid(node) || pid == 0 {
            return EINVAL;
        }
        if !alive {
            (&mut *node).gpu_nice.retire_dead_pid(pid);
            return 0;
        }
        let comm_slice = if comm.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(comm, comm_len.min(16)))
        };
        let cap_opt = (has_desktop_cap >= 0).then_some(has_desktop_cap > 0);
        let changed = (&mut *node).gpu_nice.update_linux_nice_with_sample(
            pid,
            start_time,
            Some(uid),
            linux_nice,
            comm_slice,
            cap_opt,
        );
        if drain && changed > 0 {
            #[cfg(not(nv_rs_edu_guest))]
            drain_gpu_nice_sync(node);
        }
        changed as i32
    }
}

/// Drains all pending `gpu_nice` TSG scheduling updates once with a shared per-GPU timeout filter,
/// advancing ambiguous-preempt backoff counters only when called from the periodic worker
/// (`tick_backoff == true`).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_drain(node: *mut Node, tick_backoff: bool) {
    unsafe {
        if !valid(node) {
            return;
        }
        if tick_backoff {
            (&mut *node).gpu_nice.tick_preempt_backoffs();
        }
        #[cfg(not(nv_rs_edu_guest))]
        drain_gpu_nice_sync(node);
    }
}

/// Adds (`add = true`) or removes (`add = false`) a custom desktop/compositor comm name.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `name` is readable for `name_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_desktop_comm(
    node: *mut Node,
    add: bool,
    name: *const u8,
    name_len: usize,
) -> i32 {
    unsafe {
        if !valid(node) || name.is_null() || name_len == 0 {
            return EINVAL;
        }
        let bytes = slice::from_raw_parts(name, name_len.min(32));
        let ok = if add {
            (&mut *node).gpu_nice.add_desktop_comm(bytes)
        } else {
            (&mut *node).gpu_nice.del_desktop_comm(bytes)
        };
        if !ok {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        drain_gpu_nice_sync(node);
        0
    }
}

/// Copies the comma-separated custom desktop comms list into `out` (NUL-terminated if `cap > 0`).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `out` is writable for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_copy_custom_comms(
    node: *mut Node,
    out: *mut u8,
    cap: usize,
) -> usize {
    unsafe {
        if !valid(node) || out.is_null() || cap == 0 {
            return 0;
        }
        let dst = slice::from_raw_parts_mut(out, cap - 1);
        let n = (&*node).gpu_nice.copy_custom_desktop_comms(dst);
        ptr::write(out.add(n), 0);
        n
    }
}

/// Sets (or clears when `pid == 0`) the active kernel-verified DRM Master for `gpu_id`
/// and immediately drains any affected TSG scheduling updates.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_drm_master(
    node: *mut Node,
    gpu_id: u32,
    pid: u32,
    start_time: u64,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let dirty = (&mut *node)
            .gpu_nice
            .set_drm_master(gpu_id, pid, start_time);
        #[cfg(not(nv_rs_edu_guest))]
        if dirty > 0 {
            drain_gpu_nice_sync(node);
        }
        dirty as i32
    }
}

/// Returns the DMA addressable bit width derived from `NV_PMC_BOOT_0` for `rmapi_node.c`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_dma_bits_for_boot0(boot0: u32) -> u8 {
    nv_rs_core::uvm::va_space::GpuProperties::dma_bits_for_arch((boot0 >> 20) & 0x1f0)
}

/// Where one `(h_client, h_memory, offset, size)` entry of `NV_ESC_EXPORT_TO_DMABUF_FD (0xd9)`
/// lives: its GPU, the owner of its client, and how many BAR1 ranges it took.
#[repr(C)]
pub struct DmabufResolved {
    pub gpu_minor: u32,
    pub gpu_id: u32,
    pub client_owner: u64,
    pub num_ranges: u32,
    pub reserved: u32,
}

/// One physically contiguous piece of an exported entry, as an offset into the GPU's BAR1.
#[repr(C)]
pub struct DmabufRange {
    pub bar1_offset: u64,
    pub size: u64,
}

/// The video backing a dma-buf holds through [`Table::pin_export`]: enough to find the pin again
/// and to release the frames once nothing else holds them.
///
/// [`Table::pin_export`]: nv_rs_core::rmapi::memory::Table::pin_export
#[repr(C)]
pub struct DmabufPin {
    pub gpu: u32,
    pub scatter_id: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// `[vram_start, vram_start + size)` as a BAR1 offset, if BAR1 maps all of it. Only GSP-RM GPUs
/// export: their BAR1 maps VRAM 1:1 for as long as the GPU is in the RM. A pre-GSP GPU's BAR1
/// window belongs to the runtime engines, which clear it when they stop (suspend, AER) while an
/// export would keep its offsets, so those GPUs do not export.
fn dmabuf_bar1_offset(gpu: u32, vram_start: u64, size: u64) -> Result<u64, u32> {
    use nv_rs_core::rmapi::status;
    let vram_end = vram_start
        .checked_add(size)
        .ok_or(status::INVALID_ARGUMENT.0)?;
    #[cfg(not(nv_rs_edu_guest))]
    {
        let Some(g) = crate::ga10x::get(gpu) else {
            return Err(status::NOT_SUPPORTED.0);
        };
        if vram_end > g.mem.bar1_mapped {
            return Err(status::NOT_SUPPORTED.0);
        }
        Ok(vram_start)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu, vram_end);
        Ok(vram_start)
    }
}

/// Validates client ownership and resolves `[offset, offset + size)` of one RM video memory
/// handle into BAR1 ranges, one per physically contiguous piece (a non-contiguous allocation
/// has several), for Linux `dma-buf` P2PDMA export. On success the backing is pinned
/// ([`Table::pin_export`]): freeing the handle by any route leaves the frames allocated until
/// [`nv_rs_rmapi_dmabuf_unpin`] drops the pin, as the original's export holds its own reference
/// to the memory. `ranges` has room for `max_ranges`; when more are needed, nothing is pinned,
/// `num_ranges` says how many and the status is `NV_ERR_BUFFER_TOO_SMALL`.
///
/// [`Table::pin_export`]: nv_rs_core::rmapi::memory::Table::pin_export
///
/// # Safety
/// `node` was initialized; the caller holds `nv_rs_rmapi_lock`; `out` and `pin` are writable;
/// `ranges` is writable for `max_ranges` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_resolve_dmabuf_object(
    node: *mut Node,
    owner: u64,
    control_owner: u64,
    admin: bool,
    h_client: u32,
    h_memory: u32,
    offset: u64,
    size: u64,
    out: *mut DmabufResolved,
    ranges: *mut DmabufRange,
    max_ranges: u32,
    pin: *mut DmabufPin,
) -> u32 {
    unsafe {
        use nv_rs_core::rmapi::memory::Backing;
        use nv_rs_core::rmapi::status;
        const BUFFER_TOO_SMALL: u32 = 0x02;

        if !valid(node) || out.is_null() || pin.is_null() || (ranges.is_null() && max_ranges != 0) {
            return status::INVALID_ARGUMENT.0;
        }
        if size == 0 || ((offset | size) & 0xfff) != 0 {
            return status::INVALID_ARGUMENT.0;
        }
        let Some(client_owner) = (&*node).server.client_owner(h_client) else {
            return status::INVALID_CLIENT.0;
        };
        let authorized =
            admin || client_owner == owner || (control_owner != 0 && client_owner == control_owner);
        if !authorized {
            return status::INVALID_CLIENT.0;
        }
        let Some(obj) = (&*node).classes.memory.find(h_client, h_memory) else {
            return status::OBJECT_NOT_FOUND.0;
        };
        let Backing::Video {
            offset: vram_offset,
            bytes,
            scatter_id,
            ..
        } = obj.backing
        else {
            return status::NOT_SUPPORTED.0;
        };
        let Some(end_in_obj) = offset.checked_add(size) else {
            return status::INVALID_ARGUMENT.0;
        };
        if end_in_obj > obj.size.min(bytes) {
            return status::INVALID_ARGUMENT.0;
        }
        let Some(gpu_minor) = (&*node).gpus.minor_of(obj.gpu) else {
            return status::INVALID_STATE.0;
        };
        // One range per physically contiguous piece; pieces that happen to be adjacent merge.
        let mut count: u32 = 0;
        let mut last_end: u64 = u64::MAX;
        let walk = (&*node)
            .classes
            .memory
            .visit_video_range(&obj, offset, size, |_, phys, len| {
                if count != 0 && phys == last_end {
                    let idx = (count - 1) as usize;
                    if idx < max_ranges as usize {
                        let r = &mut *ranges.add(idx);
                        let merged = r.size + len;
                        let start = phys - r.size;
                        r.bar1_offset = dmabuf_bar1_offset(obj.gpu, start, merged)
                            .map_err(nv_rs_abi::NvStatus)?;
                        r.size = merged;
                    }
                } else {
                    if (count as usize) < max_ranges as usize {
                        let bar1 =
                            dmabuf_bar1_offset(obj.gpu, phys, len).map_err(nv_rs_abi::NvStatus)?;
                        ptr::write(
                            ranges.add(count as usize),
                            DmabufRange {
                                bar1_offset: bar1,
                                size: len,
                            },
                        );
                    }
                    count = count.checked_add(1).ok_or(status::INVALID_ARGUMENT)?;
                }
                last_end = phys.saturating_add(len);
                Ok(())
            });
        if let Err(e) = walk {
            return e.0;
        }
        ptr::write(
            out,
            DmabufResolved {
                gpu_minor,
                gpu_id: obj.gpu,
                client_owner,
                num_ranges: count,
                reserved: 0,
            },
        );
        if count > max_ranges {
            return BUFFER_TOO_SMALL;
        }
        if !(&mut *node).classes.memory.pin_export(obj.gpu, obj.backing) {
            return status::INSUFFICIENT_RESOURCES.0;
        }
        ptr::write(
            pin,
            DmabufPin {
                gpu: obj.gpu,
                scatter_id,
                offset: vram_offset,
                bytes,
            },
        );
        status::OK.0
    }
}

/// Drops a pin [`nv_rs_rmapi_resolve_dmabuf_object`] took, releasing the frames when no memory
/// handle or other pin holds them any more (as a freed handle's release would have).
///
/// # Safety
/// `node` was initialized; the caller holds `nv_rs_rmapi_lock`; `pin` came from a successful
/// resolve and is dropped once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_dmabuf_unpin(node: *mut Node, pin: *const DmabufPin) {
    unsafe {
        use nv_rs_core::rmapi::memory::Backing;
        if !valid(node) || pin.is_null() {
            return;
        }
        let p = &*pin;
        let backing = Backing::Video {
            offset: p.offset,
            bytes: p.bytes,
            page: 0,
            pte_kind: 0,
            scatter_id: p.scatter_id,
        };
        let gpu = p.gpu;
        let node = &mut *node;
        node.classes.memory.unpin_export(gpu, backing);
        #[cfg(not(nv_rs_edu_guest))]
        nv_rs_core::rmapi::channel::release_video_if_unreferenced(
            &mut node.classes.memory,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            gpu,
            backing,
        );
        #[cfg(nv_rs_edu_guest)]
        if !node.classes.memory.has_backing_ref(gpu, backing) {
            node.classes.memory.release_video_scatter(backing);
        }
    }
}
