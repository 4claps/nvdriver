//! Per-GPU routing of RM escapes for GA10x GPUs run by GSP-RM (`ga10x.rs`), as NVIDIA's split RM does it.
//!
//! Every escape goes to nvdriver's own server (`Node`) first. Devices (0x80) and subdevices (0x2080) made on a GA10x
//! GPU are mirrored into its GSP-RM with the same client / object handles (the client itself is created there on
//! first use per GPU, as NVIDIA's kernel side does for its `RS_FLAGS_ALLOC_RPC_TO_PHYS_RM` classes), and so are the
//! objects that only GSP-RM can run (channel groups, context shares, channels, compute and copy objects, events, the
//! debugger, BinaryApi): those get their kernel-side parts from `ga10x_objects.rs`. Controls aimed at a mirrored
//! object go to GSP-RM after the checks NVIDIA's kernel side makes before it routes one (`rmControlValidateClient
//! PrivilegeAccess`, `serverControl_ValidateCookie`: INTERNAL controls refused, PRIVILEGED ones for root only,
//! controls marked neither NON_PRIVILEGED nor PRIVILEGED kernel-only; the parameter size; the caller owns the
//! client); the controls that are the kernel side's own are answered here; when GSP-RM refuses one, nvdriver's own
//! answer is used. Frees and file closes are mirrored. All entry points run under the RM API node's lock.
use crate::ga10x::{self, is_ga10x_ambiguous_staged, Ga10xGpu};
use crate::ga10x_objects as objs;
use crate::rmapi_node::Node;
use nv_rs_core::gpu::cpu_rm_info;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::rmapi::channel::Engine;
use nv_rs_core::rmapi::mem_mapper::{
    classify_mm_map_result, pump_mapper_slots, MemMapperNode, MemMapperQueue,
};
use nv_rs_core::rmapi::memory::{Backing, OsMemory};
use nv_rs_core::rmapi::pid_info as pi;
use nv_rs_core::rmapi::rusd;

unsafe extern "C" {
    fn nv_rs_ga10x_note(
        pci: *mut core::ffi::c_void,
        what: *const u8,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
    );
    fn nv_rs_ga10x_route_trace() -> bool;
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_os_capable_nice() -> bool;
    fn nv_rs_current_uid() -> u32;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma: *mut u64) -> u32;
    fn nv_rs_rmapi_os_kernel_address(token: u64) -> u64;
    fn nv_rs_rusd_schedule(ms: u32);
    fn nv_rs_rmapi_os_page_dma_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_file_post(owner: u64);
    fn nv_rs_rmapi_file_post_data(
        owner: u64,
        h_object: u32,
        notify_index: u32,
        info32: u32,
        info16: u16,
    ) -> bool;
    fn nv_rs_rmapi_engine_events_later();
    #[cfg(not(test))]
    fn nv_rs_hwmon_update_sample(
        gpu_id: u32,
        sample: *const nv_rs_core::gpu::hwmon_telemetry::HwmonSample,
    );
    #[cfg(not(test))]
    fn nv_rs_unlock_nvenc_sessions() -> bool;
    #[cfg(not(test))]
    fn nv_rs_disable_cuda_p2() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_nonstall_fast_invalidate();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_nonstall_fast_sync(
        entries: *const FastNonstallEntry,
        count: u32,
        gpus: *const FastNonstallGpu,
        gpu_count: u32,
        has_async: bool,
        overflow: bool,
    );
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_nonstall_fast_take_unposted(gpu_id: u32, mask: u32) -> u32;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_rmapi_engine_events_now();
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_fast_semsurf_lock_acquire();
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_fast_semsurf_lock_release();
}

#[inline]
pub(crate) fn unlock_nvenc_sessions() -> bool {
    #[cfg(not(test))]
    unsafe {
        nv_rs_unlock_nvenc_sessions()
    }
    #[cfg(test)]
    {
        true
    }
}

#[inline]
fn disable_cuda_p2() -> bool {
    #[cfg(not(test))]
    unsafe {
        nv_rs_disable_cuda_p2()
    }
    #[cfg(test)]
    {
        false
    }
}

#[inline]
fn post_os_file(owner: u64) {
    #[cfg(test)]
    tests::record_posted_file(owner);
    unsafe { nv_rs_rmapi_file_post(owner) };
}

#[inline]
fn post_os_file_data(
    owner: u64,
    h_object: u32,
    notify_index: u32,
    info32: u32,
    info16: u16,
) -> bool {
    #[cfg(test)]
    if tests::event_data_queue_fail() {
        return false;
    }
    #[cfg(test)]
    tests::record_posted_event_data(owner, h_object, notify_index, info32, info16);
    unsafe { nv_rs_rmapi_file_post_data(owner, h_object, notify_index, info32, info16) }
}

#[inline]
fn schedule_events_later() {
    #[cfg(test)]
    tests::record_events_later();
    unsafe { nv_rs_rmapi_engine_events_later() };
}

fn deliver_matched_event<A: nv_rs_core::rmapi::slab::RmAlloc>(
    g: &Ga10xGpu,
    gpu: u32,
    events: &nv_rs_core::rmapi::event::Table<A>,
    e: &nv_rs_core::rmapi::event::Event,
    data: u32,
    kcb_ring_full: &mut bool,
    queued_kcb: &mut bool,
) -> bool {
    if e.callback_fn != 0 {
        let cb = crate::ga10x_events::PendingKernelCb {
            gpu,
            client: e.client,
            class: e.class,
            h_event: e.handle,
            data,
            status: 0,
            callback_fn: e.callback_fn,
            callback_arg: e.callback_arg,
            ev_data: [0, 0],
            ev_data_words: 0,
        };
        if !queue_or_defer_kcb_inner(g, gpu, cb, kcb_ring_full, true) {
            return false;
        }
        *queued_kcb = true;
    } else if let Some(os) = events.os.iter().flatten().find(|o| o.serial == e.record) {
        if (e.notify_index & nv_rs_core::rmapi::event::FLAG_WITHOUT_EVENT_DATA) != 0 {
            post_os_file(os.file);
        } else if !post_os_file_data(
            os.file,
            e.handle,
            e.notify_index & nv_rs_core::rmapi::event::NOTIFY_INDEX_MASK,
            0,
            0,
        ) {
            return false;
        }
    }
    true
}

/// Posts index-0 listeners registered on a channel's error `NV01_CONTEXT_DMA` (`err_ctxdma`)
/// after `write_error_notifier_slot0` publishes the error record (`krcErrorSetNotifier_IMPL` ->
/// `notifyEvents(..., NV_OS_WRITE_THEN_AWAKEN)`).
#[inline(never)]
fn notify_error_notifier_listeners<const N: usize, A: nv_rs_core::rmapi::slab::RmAlloc>(
    g: &Ga10xGpu,
    gpu: u32,
    classes: &nv_rs_core::rmapi::gpu::GpuClasses<N, A>,
    client: u32,
    err_ctxdma: u32,
    err_ctxdma_id: u64,
) -> u32 {
    if err_ctxdma == 0 || err_ctxdma_id == 0 {
        return 0;
    }
    if classes.context_dma_object_id(client, err_ctxdma) != Some(err_ctxdma_id) {
        return 0;
    }
    let events = &classes.events;
    let mut kcb_ring_full = false;
    let mut queued_kcb = false;
    let mut all_delivered = true;
    for e in events.events.iter().flatten() {
        if e.client != client || e.source != err_ctxdma {
            continue;
        }
        if (e.notify_index & nv_rs_core::rmapi::event::NOTIFY_INDEX_MASK) != 0 {
            continue;
        }
        if !deliver_matched_event(
            g,
            gpu,
            events,
            e,
            err_ctxdma,
            &mut kcb_ring_full,
            &mut queued_kcb,
        ) {
            all_delivered = false;
        }
    }
    if queued_kcb || kcb_ring_full {
        // Kernel callers return immediately after `pre()` without draining `kcb_ring`; schedule
        // async work so callbacks execute outside RM locks even when the ring did not overflow.
        schedule_events_later();
    }
    if all_delivered { 0 } else { ST_NO_MEMORY }
}

const CLASS_ROOT: u32 = 0;
const ST_BUSY_RETRY: u32 = 0x03;
const ST_INSUFFICIENT_PERMISSIONS: u32 = 0x1b;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_CLIENT: u32 = nv_rs_core::rmapi::status::INVALID_CLIENT.0;
const ST_INVALID_OBJECT_HANDLE: u32 = nv_rs_core::rmapi::status::INVALID_OBJECT_HANDLE.0;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;
const ST_OBJECT_NOT_FOUND: u32 = nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0;
const ST_INVALID_PARAM_STRUCT: u32 = 0x3a;
const ST_NO_MEMORY: u32 = 0x51;
const ST_TIMEOUT: u32 = 0x65;

/// Confirmed GA10x PTE retirements performed during the current escape's `pre` hook (`0x58`
/// explicit unmap), consumed by `LiveEnginePool`'s unmap callbacks and cleared on every escape
/// entry/exit (`pre`, `post`, `post_forwarded_free`) so no confirmation can ever leak across
/// escapes.
const PRE_UNMAPPED_DMA_CAP: usize = 8;
static mut PRE_UNMAPPED_DMA: [(u32, u64, u64, u64, u64); PRE_UNMAPPED_DMA_CAP] =
    [(0, 0, 0, 0, 0); PRE_UNMAPPED_DMA_CAP];
static mut PRE_UNMAPPED_DMA_LEN: usize = 0;

pub(crate) fn clear_pre_unmapped_dma() {
    unsafe {
        PRE_UNMAPPED_DMA_LEN = 0;
    }
}

fn record_pre_unmapped_dma(gpu: u32, root: u64, space_id: u64, va: u64, size: u64) {
    if root == 0 {
        return;
    }
    unsafe {
        let len = PRE_UNMAPPED_DMA_LEN;
        if len < PRE_UNMAPPED_DMA_CAP {
            PRE_UNMAPPED_DMA[len] = (gpu, root, space_id, va, size);
            PRE_UNMAPPED_DMA_LEN = len + 1;
        }
    }
}

pub(crate) fn take_pre_unmapped_dma(
    gpu: u32,
    root: u64,
    space_id: u64,
    va: u64,
    size: u64,
) -> bool {
    if root == 0 {
        return false;
    }
    unsafe {
        let len = PRE_UNMAPPED_DMA_LEN;
        for i in 0..len {
            let (rgpu, rroot, rsid, rva, rsize) = PRE_UNMAPPED_DMA[i];
            if rgpu == gpu && rroot == root && rsid == space_id && rva == va && rsize == size {
                PRE_UNMAPPED_DMA[i] = PRE_UNMAPPED_DMA[len - 1];
                PRE_UNMAPPED_DMA_LEN = len - 1;
                return true;
            }
        }
        false
    }
}

const RMCTRL_PRIVILEGED: u32 = 0x4;
const RMCTRL_NON_PRIVILEGED: u32 = 0x8;
const RMCTRL_INTERNAL: u32 = 0x80;

/// Synthetic owner token used by kernel-mode RMAPI callers (`nvidia_rs_modeset.ko`).
pub(crate) use nv_rs_core::rmapi::server::KERNEL_MODESET_OWNER;

/// Multi-generation GSP-RM channel (GPFIFO) classes (Turing through Blackwell).
#[inline]
fn is_gsp_channel_class(class: u32) -> bool {
    matches!(class, 0xc46f | 0xc56f | 0xc86f | 0xc96f | 0xca6f)
}

/// Multi-generation GSP-RM GR compute / 3D / 2D / I2M classes (Turing through Blackwell).
#[inline]
fn is_gsp_gr_class(class: u32) -> bool {
    matches!(
        class,
        0x902d
            | 0xa140
            | 0xcd40
            | 0xc5c0
            | 0xc6c0
            | 0xc7c0
            | 0xc9c0
            | 0xcbc0
            | 0xcdc0
            | 0xcec0
            | 0xc597
            | 0xc697
            | 0xc797
            | 0xc997
            | 0xcb97
            | 0xcd97
            | 0xce97
    )
}

/// Multi-generation GSP-RM copy engine classes (Turing through Blackwell).
#[inline]
fn is_gsp_copy_class(class: u32) -> bool {
    matches!(class, 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5)
}

/// Desktop 2D / inline-to-memory / DispSw graphics channel subchannel classes.
#[inline]
fn is_gsp_2d_i2m_class(class: u32) -> bool {
    matches!(class, 0x902d | 0x9072 | 0xa040 | 0xa140)
}

/// Display RM classes (DispCommon `0x0073`, NvDisplay `*70`, DispSfUser `*71`,
/// DispCapabilities `*73`, Core/Window/WindowImm/CursorImm channels, DispSw, AnyChannel).
#[inline]
fn is_gsp_display_class(class: u32) -> bool {
    nv_rs_core::gpu::display::DisplayProfile::is_display_rm_class(class)
}

/// ZBC clear table (`0x9096`) lives in GSP-RM; `0x00da` (SemaphoreSurface), `0x00e0`
/// (MemoryExport), and `0x00fe` (MemoryMapper) are host-side in 580.178.04 open-RM.
#[inline]
fn is_gsp_sync_export_class(class: u32) -> bool {
    class == 0x9096
}

#[inline]
fn is_gsp_media_class(class: u32) -> bool {
    fw::is_gsp_media_class(class)
}

pub(crate) fn trace(what: &'static [u8], a: u32, b: u32, c: u32, d: u32) {
    unsafe {
        if nv_rs_ga10x_route_trace() {
            nv_rs_ga10x_note(
                core::ptr::null_mut(),
                what.as_ptr(),
                u64::from(a),
                u64::from(b),
                u64::from(c),
                u64::from(d),
            );
        }
    }
}

/// Same printer as [`trace`], without the route-trace switch, so a hardware run
/// that already has `runtime_engines` shows the media lines.
pub(crate) fn hw_note64(what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
    unsafe { nv_rs_ga10x_note(core::ptr::null_mut(), what.as_ptr(), a, b, c, d) }
}
fn err(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(e) => 0x8000_0000 | e as u32,
    }
}

/// An escape's status for a transport failure.
fn status(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(_) => ST_INVALID_STATE,
    }
}

#[derive(Clone, Copy)]
struct Mirror {
    used: bool,
    /// True when this `0x9096` ZBC object executed a mutating ZBC control (`0x9096_0101..0105`).
    zbc_mutated: bool,
    gpu: u32,
    owner: u64,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    /// Cached `NV2080_ENGINE_TYPE` for channel descendants (`0x906f_0101`), 0 = unknown/SW.
    engine_id: u32,
    /// Allocation parameters discriminant `(w0 << 32) | w1` for channel descendants whose
    /// `engine_id` depends on creation params (e.g. CE/NVDEC/NVENC instance).
    descendant_alloc_key: u64,
    /// Per-Device `NV0080_CTRL_CMD_PERF_CUDA_LIMIT_SET_CONTROL` (`0x0080_1909`) refcount.
    cuda_limit_refcnt: u32,
    /// True once an ambiguous/timed-out `0x0080_1909` RPC left GSP-RM's refcount unknown;
    /// disables local short-circuiting so subsequent calls forward directly to GSP-RM.
    cuda_limit_desynced: bool,
    /// Intrusive hash-chain next slot (`0` = end, else `slot_index + 1`) for `class != CLASS_ROOT`.
    next: u16,
}

impl Mirror {
    /// A device (`0x80`).
    fn is_device(&self) -> bool {
        self.class == 0x80
    }
    /// A device of `gpu`.
    fn is_device_of(&self, gpu: u32) -> bool {
        self.used && self.gpu == gpu && self.is_device()
    }
}

const EMPTY: Mirror = Mirror {
    used: false,
    zbc_mutated: false,
    gpu: 0,
    owner: 0,
    client: 0,
    parent: 0,
    object: 0,
    class: 0,
    engine_id: 0,
    descendant_alloc_key: 0,
    cuda_limit_refcnt: 0,
    cuda_limit_desynced: false,
    next: 0,
};

#[derive(Clone, Copy)]
struct DescendantEngineEntry {
    used: bool,
    gpu: u32,
    class: u32,
    parent_engine: u32,
    engine_id: u32,
    alloc_key: u64,
}

const EMPTY_DESCENDANT_ENGINE: DescendantEngineEntry = DescendantEngineEntry {
    used: false,
    gpu: 0,
    class: 0,
    parent_engine: 0,
    engine_id: 0,
    alloc_key: 0,
};
const DESCENDANT_ENGINE_CAP: usize = 64;
static mut DESCENDANT_ENGINE_CACHE: [DescendantEngineEntry; DESCENDANT_ENGINE_CAP] =
    [EMPTY_DESCENDANT_ENGINE; DESCENDANT_ENGINE_CAP];
static mut DESCENDANT_ENGINE_NEXT: usize = 0;

#[inline]
fn descendant_alloc_key(class: u32, params: &[u8]) -> u64 {
    if class == 0x9072 || is_gsp_gr_class(class) || class == 0xa040 {
        return 0;
    }
    let w0 = if params.len() >= 4 { rd(params, 0) } else { 0 };
    let w1 = if params.len() >= 8 { rd(params, 4) } else { 0 };
    (u64::from(w0) << 32) | u64::from(w1)
}

fn descendant_engine_cache_get(gpu: u32, class: u32, parent_engine: u32, alloc_key: u64) -> u32 {
    let entries = unsafe { &*core::ptr::addr_of!(DESCENDANT_ENGINE_CACHE) };
    for e in entries {
        if e.used
            && e.gpu == gpu
            && e.class == class
            && e.parent_engine == parent_engine
            && e.alloc_key == alloc_key
        {
            return e.engine_id;
        }
    }
    0
}

fn descendant_engine_cache_put(
    gpu: u32,
    class: u32,
    parent_engine: u32,
    alloc_key: u64,
    engine_id: u32,
) {
    if engine_id == 0 || class == 0x9072 {
        return;
    }
    let entries = unsafe { &mut *core::ptr::addr_of_mut!(DESCENDANT_ENGINE_CACHE) };
    let mut free_idx = None;
    for (i, e) in entries.iter_mut().enumerate() {
        if e.used
            && e.gpu == gpu
            && e.class == class
            && e.parent_engine == parent_engine
            && e.alloc_key == alloc_key
        {
            e.engine_id = engine_id;
            return;
        }
        if !e.used && free_idx.is_none() {
            free_idx = Some(i);
        }
    }
    let idx = free_idx.unwrap_or_else(|| unsafe {
        let i = DESCENDANT_ENGINE_NEXT % DESCENDANT_ENGINE_CAP;
        DESCENDANT_ENGINE_NEXT = (i + 1) % DESCENDANT_ENGINE_CAP;
        i
    });
    entries[idx] = DescendantEngineEntry {
        used: true,
        gpu,
        class,
        parent_engine,
        engine_id,
        alloc_key,
    };
}

fn resolve_descendant_engine_id(
    g: &mut Ga10xGpu,
    gpu: u32,
    client: u32,
    parent: u32,
    class: u32,
    params: &[u8],
) -> (u32, u64) {
    let alloc_key = descendant_alloc_key(class, params);
    if class == 0x9072 {
        return (0, alloc_key);
    }
    let parent_engine = objs::channel_engine(g, client, parent).unwrap_or(0);
    let static_id = if is_gsp_gr_class(class) || class == 0xa040 {
        if (1..=8).contains(&parent_engine) {
            parent_engine
        } else {
            1
        }
    } else if is_gsp_copy_class(class) {
        if params.len() >= 8 && rd(params, 0) == 1 && rd(params, 4) != 0 {
            rd(params, 4)
        } else if (9..=28).contains(&parent_engine) {
            parent_engine
        } else {
            0
        }
    } else {
        0
    };
    let engine_id = if static_id != 0 {
        static_id
    } else if parent_engine != 0 {
        descendant_engine_cache_get(gpu, class, parent_engine, alloc_key)
    } else {
        0
    };
    (engine_id, alloc_key)
}

#[inline]
fn write_class_engine_id(params: &mut [u8], object: u32, class: u32, engine: u32) {
    if params.len() >= 16 {
        wr(params, 0, object);
        wr(params, 4, class & 0xffff);
        wr(params, 8, class);
        wr(params, 12, engine);
    }
}

const SKYLINE_MAX_BYTES: usize = 704;
const SKYLINE_CACHE_CAP: usize = 8;

#[derive(Clone, Copy)]
struct SkylineCacheEntry {
    valid: bool,
    gpu: u32,
    len: u16,
    data: [u8; SKYLINE_MAX_BYTES],
}

const EMPTY_SKYLINE: SkylineCacheEntry = SkylineCacheEntry {
    valid: false,
    gpu: 0,
    len: 0,
    data: [0; SKYLINE_MAX_BYTES],
};
static mut SKYLINE_CACHE: [SkylineCacheEntry; SKYLINE_CACHE_CAP] =
    [EMPTY_SKYLINE; SKYLINE_CACHE_CAP];

#[inline(never)]
fn skyline_cache_get(gpu: u32, dst: &mut [u8]) -> bool {
    let entries = unsafe { &*core::ptr::addr_of!(SKYLINE_CACHE) };
    for e in entries {
        if e.valid && e.gpu == gpu && dst.len() == e.len as usize {
            fw::copy(dst, &e.data[..dst.len()]);
            return true;
        }
    }
    false
}

#[inline(never)]
fn skyline_cache_put(gpu: u32, src: &[u8]) {
    if src.len() > SKYLINE_MAX_BYTES {
        return;
    }
    let entries = unsafe { &mut *core::ptr::addr_of_mut!(SKYLINE_CACHE) };
    let mut free_idx = None;
    for (i, e) in entries.iter_mut().enumerate() {
        if e.valid && e.gpu == gpu {
            e.len = src.len() as u16;
            fw::copy(&mut e.data[..src.len()], src);
            return;
        }
        if !e.valid && free_idx.is_none() {
            free_idx = Some(i);
        }
    }
    if let Some(i) = free_idx {
        entries[i].valid = true;
        entries[i].gpu = gpu;
        entries[i].len = src.len() as u16;
        fw::copy(&mut entries[i].data[..src.len()], src);
    }
}

fn purge_route_caches_gpu(gpu: u32) {
    let desc = unsafe { &mut *core::ptr::addr_of_mut!(DESCENDANT_ENGINE_CACHE) };
    for e in desc.iter_mut() {
        if e.used && e.gpu == gpu {
            e.used = false;
        }
    }
    let sky = unsafe { &mut *core::ptr::addr_of_mut!(SKYLINE_CACHE) };
    for e in sky.iter_mut() {
        if e.valid && e.gpu == gpu {
            e.valid = false;
        }
    }
}
const MIRROR_BUCKETS_LEN: usize = 2048;
/// A CUDA context takes 54, and all GPUs share the table: enough for two GPUs with as many contexts as
/// `ga10x_objects` has channel groups for (85 each, 9,180 mirrors).
const MAX_MIRRORS: usize = 16384;
/// Per-owner quota for non-kernel files so one unprivileged client cannot exhaust the
/// entire global mirror table and starve other clients on GSP-RM.
const MAX_MIRRORS_PER_OWNER: usize = MAX_MIRRORS / 2;
const MAX_ROOTS: usize = MAX_MIRRORS;
// hash chains store `slot_index + 1` in a u16
const _: () = assert!(MAX_MIRRORS < u16::MAX as usize);

#[derive(Clone, Copy)]
struct RootSlot {
    used: bool,
    /// Sticky marker latched when a mutated `0x9096` mirror under this root was dropped
    /// without firmware confirming its individual free, so root teardown still evicts the
    /// `0x9096_0107` ZBC cache.
    zbc_unconfirmed: bool,
    /// Number of live `0x9096` objects under `(gpu, client)` that executed a ZBC table write.
    zbc_mutated_count: u16,
    /// Backing slot index inside `MIRRORS`.
    mirror_idx: u16,
    gpu: u32,
    client: u32,
    owner: u64,
}

const EMPTY_ROOT: RootSlot = RootSlot {
    used: false,
    zbc_unconfirmed: false,
    zbc_mutated_count: 0,
    mirror_idx: 0,
    gpu: 0,
    client: 0,
    owner: 0,
};

static mut MIRRORS: [Mirror; MAX_MIRRORS] = [EMPTY; MAX_MIRRORS];
/// Hash buckets for non-root mirrors (`0` = empty, else `slot_index + 1`).
static mut MIRROR_BUCKETS: [u16; MIRROR_BUCKETS_LEN] = [0; MIRROR_BUCKETS_LEN];
static mut MIRROR_HI: usize = 0;
/// Compact table of live `CLASS_ROOT` mirrors so root lookups and `free_memory_users` run in
/// O(live clients) rather than scanning `0..MIRROR_HI` (up to 16,384 slots).
static mut ROOTS: [RootSlot; MAX_ROOTS] = [EMPTY_ROOT; MAX_ROOTS];
static mut ROOTS_HI: usize = 0;

static GPU_NICE_FULL_NOTED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn table() -> &'static mut [Mirror; MAX_MIRRORS] {
    unsafe { &mut *core::ptr::addr_of_mut!(MIRRORS) }
}

fn roots_table() -> &'static mut [RootSlot; MAX_ROOTS] {
    unsafe { &mut *core::ptr::addr_of_mut!(ROOTS) }
}

#[inline]
fn roots_hi() -> usize {
    unsafe { core::ptr::read(core::ptr::addr_of!(ROOTS_HI)) }
}

#[inline]
fn set_roots_hi(hi: usize) {
    unsafe { core::ptr::write(core::ptr::addr_of_mut!(ROOTS_HI), hi) };
}

fn active_roots() -> &'static [RootSlot] {
    let roots = unsafe { &*core::ptr::addr_of!(ROOTS) };
    &roots[..roots_hi()]
}

fn find_root_slot(gpu: u32, client: u32) -> Option<usize> {
    active_roots()
        .iter()
        .position(|r| r.used && r.gpu == gpu && r.client == client)
}

fn root_inc_zbc_mutated(gpu: u32, client: u32) -> bool {
    let Some(i) = find_root_slot(gpu, client) else {
        return false;
    };
    let r = &mut roots_table()[i];
    let Some(next) = r.zbc_mutated_count.checked_add(1) else {
        return false;
    };
    r.zbc_mutated_count = next;
    true
}

fn root_dec_zbc_mutated(gpu: u32, client: u32) {
    if let Some(i) = find_root_slot(gpu, client) {
        let r = &mut roots_table()[i];
        r.zbc_mutated_count = r.zbc_mutated_count.saturating_sub(1);
    }
}

fn root_mark_zbc_unconfirmed(gpu: u32, client: u32) -> bool {
    let Some(i) = find_root_slot(gpu, client) else {
        return false;
    };
    let r = &mut roots_table()[i];
    r.zbc_mutated_count = r.zbc_mutated_count.saturating_sub(1);
    r.zbc_unconfirmed = true;
    true
}

fn root_has_zbc_mutated(gpu: u32, client: u32) -> bool {
    find_root_slot(gpu, client)
        .is_some_and(|i| roots_table()[i].zbc_mutated_count != 0 || roots_table()[i].zbc_unconfirmed)
}

fn remove_root_slot(mirror_idx: usize) {
    let roots = roots_table();
    let hi = roots_hi();
    for slot in &mut roots[..hi] {
        if slot.used && slot.mirror_idx as usize == mirror_idx {
            *slot = EMPTY_ROOT;
            break;
        }
    }
    let mut new_hi = hi;
    while new_hi > 0 && !roots[new_hi - 1].used {
        new_hi -= 1;
    }
    set_roots_hi(new_hi);
}

fn mirror_buckets() -> &'static mut [u16; MIRROR_BUCKETS_LEN] {
    unsafe { &mut *core::ptr::addr_of_mut!(MIRROR_BUCKETS) }
}

#[inline]
fn mirror_hi() -> usize {
    unsafe { core::ptr::read(core::ptr::addr_of!(MIRROR_HI)) }
}

#[inline]
fn set_mirror_hi(hi: usize) {
    unsafe { core::ptr::write(core::ptr::addr_of_mut!(MIRROR_HI), hi) };
}

#[inline]
fn mirror_bucket_idx(client: u32, object: u32) -> usize {
    let h = client.wrapping_mul(0x9e37_79b1) ^ object.wrapping_mul(0x85eb_ca77);
    ((h ^ (h >> 11)) as usize) & (MIRROR_BUCKETS_LEN - 1)
}

fn clear_mirror_slot(idx: usize) {
    let t = table();
    let e = t[idx];
    if !e.used {
        return;
    }
    if e.class != CLASS_ROOT {
        let b = mirror_bucket_idx(e.client, e.object);
        let target = (idx + 1) as u16;
        let buckets = mirror_buckets();
        if buckets[b] == target {
            buckets[b] = e.next;
        } else {
            let mut cur = buckets[b];
            while cur != 0 {
                let ci = (cur - 1) as usize;
                let nxt = t[ci].next;
                if nxt == target {
                    t[ci].next = e.next;
                    break;
                }
                cur = nxt;
            }
        }
    } else {
        remove_root_slot(idx);
    }
    t[idx].used = false;
    t[idx].zbc_mutated = false;
    t[idx].next = 0;
    let mut hi = mirror_hi();
    while hi > 0 && !t[hi - 1].used {
        hi -= 1;
    }
    set_mirror_hi(hi);
}

fn rd(b: &[u8], off: usize) -> u32 {
    fw::rd32(b, off).unwrap_or(0)
}

fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from(rd(b, off)) | (u64::from(rd(b, off + 4)) << 32)
}

fn wr(b: &mut [u8], off: usize, v: u32) {
    let _ = fw::wr32(b, off, v);
}

fn wr64(b: &mut [u8], off: usize, v: u64) {
    wr(b, off, v as u32);
    wr(b, off + 4, (v >> 32) as u32);
}

/// Host-side `NV_MEMORY_MAPPER` (`0x00fe`) instance state, matching 580.196.07
/// `memmapperConstruct_IMPL` (`0x250830`), `memmapperCtrlCmdSubmitOperations_IMPL` (`0x250f60`),
/// `memmapperCtrlCmdResizeQueue_IMPL` (`0x251360`), and `memoryMapperWorker` (`0x24fdf0`).
/// Operations blocked on an unsatisfied `SEMAPHORE_WAIT` (`type == 3`) are queued in a `.bss`
/// FIFO pool and pumped asynchronously from GPU interrupts, `0x00da_0004` signals, and event
/// retries — never sleeping while holding `nv_rs_rmapi_lock`.
#[derive(Clone, Copy)]
struct MemMapper {
    used: bool,
    gpu: u32,
    owner: u64,
    /// Uid of the task that allocated the mapper (quota key).
    uid: u32,
    client: u32,
    parent: u32,
    object: u32,
    h_device: u32,
    h_semsurf: u32,
    semsurf_instance: u64,
    notification: MemMapperNotification,
    notification_pending: bool,
    queue: MemMapperQueue,
}

#[derive(Clone, Copy)]
struct MemMapperNotification {
    handle: u32,
    instance: u64,
    offset: u64,
}

impl MemMapper {
    fn publish_failure(&mut self, write: impl FnOnce(MemMapperNotification, u32) -> u32) {
        if self.notification_pending {
            self.notification_pending =
                write(self.notification, self.queue.failed_status) == ST_BUSY_RETRY;
        }
    }
}

const EMPTY_MEM_MAPPER: MemMapper = MemMapper {
    used: false,
    gpu: 0,
    owner: 0,
    uid: 0,
    client: 0,
    parent: 0,
    object: 0,
    h_device: 0,
    h_semsurf: 0,
    semsurf_instance: 0,
    notification: MemMapperNotification {
        handle: 0,
        instance: 0,
        offset: 0,
    },
    notification_pending: false,
    queue: MemMapperQueue::EMPTY,
};
const MAX_MEM_MAPPERS: usize = 128;
const MAX_MM_PENDING: usize = 4096;
const MAX_MM_OPS_PER_DRAIN: usize = 64;
static mut MEM_MAPPERS: [MemMapper; MAX_MEM_MAPPERS] = [EMPTY_MEM_MAPPER; MAX_MEM_MAPPERS];
static mut MEM_MAPPERS_HI: usize = 0;
static mut MM_POOL: [MemMapperNode; MAX_MM_PENDING] = [MemMapperNode::EMPTY; MAX_MM_PENDING];

static mut MM_PENDING_COUNT: u32 = 0;
static mut MM_PUMP_CURSOR: usize = 0;

fn mem_mappers() -> &'static mut [MemMapper; MAX_MEM_MAPPERS] {
    unsafe { &mut *core::ptr::addr_of_mut!(MEM_MAPPERS) }
}

#[inline]
fn mem_mappers_hi() -> usize {
    unsafe { core::ptr::read(core::ptr::addr_of!(MEM_MAPPERS_HI)) }
}

#[inline]
fn mem_mapper_set(idx: usize, mm: MemMapper) {
    mem_mappers()[idx] = mm;
    if mm.used && idx + 1 > mem_mappers_hi() {
        unsafe { core::ptr::write(core::ptr::addr_of_mut!(MEM_MAPPERS_HI), idx + 1) };
    }
}

#[inline]
fn mem_mapper_clear(idx: usize) {
    let tbl = mem_mappers();
    tbl[idx] = EMPTY_MEM_MAPPER;
    let mut hi = mem_mappers_hi();
    while hi > 0 && !tbl[hi - 1].used {
        hi -= 1;
    }
    unsafe { core::ptr::write(core::ptr::addr_of_mut!(MEM_MAPPERS_HI), hi) };
}

fn mm_pool() -> &'static mut [MemMapperNode; MAX_MM_PENDING] {
    unsafe { &mut *core::ptr::addr_of_mut!(MM_POOL) }
}

fn mm_pending_count() -> &'static mut u32 {
    unsafe { &mut *core::ptr::addr_of_mut!(MM_PENDING_COUNT) }
}

/// Mapper slots (`nodes` false) or queued operation nodes (`nodes` true) that `uid` holds.
/// Kernel (modeset) mappers are not counted. The key is the uid, not the file: one user who
/// opens many files still gets one share.
fn mm_uid_used(uid: u32, nodes: bool) -> usize {
    mem_mappers()[..mem_mappers_hi()]
        .iter()
        .filter(|m| m.used && m.uid == uid && m.owner != KERNEL_MODESET_OWNER)
        .map(|m| if nodes { m.queue.q_len as usize } else { 1 })
        .sum()
}

fn mm_push(idx: usize, op: MemMapperNode) -> bool {
    // One user may not take the whole global pool from the other tenants. The stored uid
    // is used: the pump can run in another task's context.
    let (owner, uid) = (mem_mappers()[idx].owner, mem_mappers()[idx].uid);
    if !nv_rs_core::rmapi::memory::mem_mapper_owner_may_take(
        mm_uid_used(uid, true),
        MAX_MM_PENDING,
        owner == KERNEL_MODESET_OWNER,
    ) {
        return false;
    }
    mem_mappers()[idx]
        .queue
        .push(mm_pool(), mm_pending_count(), op)
}

fn mm_clear_queue(idx: usize) {
    mem_mappers()[idx]
        .queue
        .clear(mm_pool(), mm_pending_count());
}

fn drop_mem_mapper(client: u32, object: u32) {
    let hi = mem_mappers_hi();
    if hi == 0 {
        return;
    }
    for i in 0..hi {
        let mm = mem_mappers()[i];
        if mm.used
            && mm.client == client
            && (mm.object == object
                || mm.parent == object
                || mm.h_device == object
                || mm.notification.handle == object)
        {
            mm_clear_queue(i);
            mem_mapper_clear(i);
        }
    }
}

/// How many times `close()` re-issues the free for one client before it gives the root mirror up.
const CLOSE_FREE_TRIES: usize = 3;

fn drop_mem_mapper_client(client: u32, owner: u64) {
    let hi = mem_mappers_hi();
    if hi == 0 {
        return;
    }
    for i in 0..hi {
        let mm = mem_mappers()[i];
        // Same per-file naming as the root mirror: this tears down the DMA mappings the firmware may
        // still be writing through, so only the owner of the mapper may release it.
        if mm.used && mm.client == client && mm.owner == owner {
            mm_clear_queue(i);
            mem_mapper_clear(i);
        }
    }
}

/// Parameter scratch for the GSP-side copies (all callers hold the RM API node's lock).
static mut SCRATCH: [u8; 4096] = [0; 4096];

fn scratch(len: usize) -> &'static mut [u8] {
    let b = unsafe { &mut *core::ptr::addr_of_mut!(SCRATCH) };
    let b = &mut b[..len.min(4096)];
    fw::zero(b);
    b
}

fn direct_sched_status(reply: Result<u32, (i32, bool)>) -> Option<u32> {
    match reply {
        Ok(ST_NOT_SUPPORTED) | Err((_, false)) => None,
        Err((_, true)) => Some(ST_INVALID_STATE),
        Ok(status) => Some(status),
    }
}

fn interleave_staged_error_status(table_nice: bool, reply: Result<u32, (i32, bool)>) -> u32 {
    let raw = match reply {
        Ok(st) => st,
        Err((e, _)) if e == crate::ga10x_gsp::ETIMEDOUT => ST_TIMEOUT,
        Err(_) => ST_INVALID_STATE,
    };
    nv_rs_core::gpu_nice::interleave_rpc_error_status(table_nice, nv_rs_abi::NvStatus(raw)).0
}

#[inline]
fn classify_ga10x_interleave_result(
    r: Result<u32, (i32, bool)>,
) -> (nv_rs_core::gpu_nice::SchedSyncOutcome, bool) {
    use nv_rs_core::gpu_nice::SchedSyncOutcome;
    match r {
        Ok(0) => (SchedSyncOutcome::Applied, false),
        Ok(0x65) => (SchedSyncOutcome::PartialUnknown, true),
        Ok(_) => (SchedSyncOutcome::UnchangedFailed, false),
        Err((e, published)) => {
            if e == crate::ga10x_gsp::ETIMEDOUT {
                (
                    if published {
                        SchedSyncOutcome::PartialUnknown
                    } else {
                        SchedSyncOutcome::UnchangedFailed
                    },
                    true,
                )
            } else if published {
                (SchedSyncOutcome::PartialUnknown, false)
            } else {
                (SchedSyncOutcome::UnchangedFailed, false)
            }
        }
    }
}

#[inline]
fn classify_ga10x_preempt_result(
    r: Result<u32, (i32, bool)>,
) -> (nv_rs_core::gpu_nice::PreemptSyncOutcome, bool) {
    use nv_rs_core::gpu_nice::PreemptSyncOutcome;
    match r {
        Ok(0) => (PreemptSyncOutcome::Applied, false),
        Ok(0x65) | Err((_, true)) => (PreemptSyncOutcome::AmbiguousTimeout, true),
        Ok(_) | Err((_, false)) => (PreemptSyncOutcome::Rejected, false),
    }
}

/// Returns `true` when `handle` is still a live `0x2080` subdevice mirror for `(client, gpu)`.
pub(crate) fn is_live_subdevice(client: u32, gpu: u32, handle: u32) -> bool {
    handle != 0 && find(client, handle).is_some_and(|m| m.class == 0x2080 && m.gpu == gpu)
}

/// Slot index of a mirrored object (not a client root) via O(1) hash lookup.
fn find_slot(client: u32, object: u32) -> Option<usize> {
    let t = table();
    let mut cur = mirror_buckets()[mirror_bucket_idx(client, object)];
    while cur != 0 {
        let idx = (cur - 1) as usize;
        let m = t[idx];
        if m.used && m.client == client && m.object == object && m.class != CLASS_ROOT {
            return Some(idx);
        }
        cur = m.next;
    }
    None
}

/// A mirrored object (not a client root) via O(1) hash lookup.
fn find(client: u32, object: u32) -> Option<Mirror> {
    find_slot(client, object).map(|idx| table()[idx])
}

fn find_root(gpu: u32, client: u32) -> Option<Mirror> {
    let i = find_root_slot(gpu, client)?;
    let r = active_roots()[i];
    Some(table()[r.mirror_idx as usize])
}

fn has_mirror_capacity_for_owner(owner: u64) -> bool {
    let t = table();
    if owner != 0 && owner != nv_rs_core::rmapi::server::KERNEL_MODESET_OWNER {
        let mut owned = 0usize;
        let hi = mirror_hi();
        for e in &t[..hi] {
            if e.used && e.owner == owner {
                owned += 1;
                if owned >= MAX_MIRRORS_PER_OWNER {
                    return false;
                }
            }
        }
    }
    t.iter().any(|e| !e.used)
}

fn add(m: Mirror) -> bool {
    if !has_mirror_capacity_for_owner(m.owner) {
        return false;
    }
    let root_slot = if m.class == CLASS_ROOT {
        let Some(ri) = roots_table().iter().position(|r| !r.used) else {
            return false;
        };
        Some(ri)
    } else {
        None
    };
    let t = table();
    let Some(idx) = t.iter().position(|e| !e.used) else {
        return false;
    };
    let next = if m.class != CLASS_ROOT {
        let b = mirror_bucket_idx(m.client, m.object);
        let buckets = mirror_buckets();
        let prev = buckets[b];
        buckets[b] = (idx + 1) as u16;
        prev
    } else {
        if let Some(ri) = root_slot {
            roots_table()[ri] = RootSlot {
                used: true,
                zbc_unconfirmed: false,
                zbc_mutated_count: 0,
                mirror_idx: idx as u16,
                gpu: m.gpu,
                client: m.client,
                owner: m.owner,
            };
            if ri + 1 > roots_hi() {
                set_roots_hi(ri + 1);
            }
        }
        0
    };
    t[idx] = Mirror {
        used: true,
        next,
        ..m
    };
    if idx + 1 > mirror_hi() {
        set_mirror_hi(idx + 1);
    }
    true
}

#[inline]
fn rm_free_confirmed(r: Result<u32, i32>) -> bool {
    matches!(r, Ok(0 | objs::ST_OBJECT_NOT_FOUND))
}

/// Records a new GSP-RM object; with the table full it is freed in GSP-RM again and the escape fails.
fn record(g: &mut Ga10xGpu, m: Mirror) -> Result<(), u32> {
    if add(m) {
        return Ok(());
    }
    if rm_free_confirmed(g.rm_free(m.client, m.parent, m.object)) {
        objs::obj_free(g, m.client, m.object);
    }
    Err(ST_NO_MEMORY)
}

#[inline]
fn drop_mirror_slot(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    g: Option<&mut Ga10xGpu>,
    release_fw: bool,
    slot: usize,
    client: u32,
    e: Mirror,
) {
    clear_mirror_slot(slot);
    if e.class == 0xa06c || is_gsp_channel_class(e.class) || e.class == 0x2080 {
        gpu_nice.remove_object(client, e.object);
    }
    let mut unconfirmed_zbc_fallback = false;
    if e.class == 0x9096 && e.zbc_mutated {
        if release_fw {
            root_dec_zbc_mutated(e.gpu, client);
        } else {
            unconfirmed_zbc_fallback = !root_mark_zbc_unconfirmed(e.gpu, client);
        }
    }
    if let Some(g) = g {
        if e.class == 0x2080 {
            g.clear_nvenc_overflow_object(client, e.object);
            if g.compute_mode_res_client == client {
                g.compute_mode_res_client = 0;
            }
        } else if e.class == 0x9096 && (e.zbc_mutated || g.zbc_mutated) {
            g.rm_ctrl_cache.invalidate_keyed(0x9096_0107);
        }
        if unconfirmed_zbc_fallback {
            g.zbc_mutated = true;
        }
        // An event GSP-RM posted before its free must not wake a later event of the client with the same handle
        // (posts match by `(client, hEvent)`; a handle names one object of a client, so only an event's can match).
        g.purge_gsp_posted_events(client, Some(e.object));
        if release_fw {
            objs::obj_free(g, client, e.object);
        } else {
            objs::mark_vas_retained(g, client, e.object);
            if is_gsp_channel_class(e.class) {
                objs::retire_channels_host(g, client, Some(e.object));
            }
        }
    }
}

#[inline]
fn try_unlock_nvenc_acquire(
    g: &mut Ga10xGpu,
    class: u32,
    client: u32,
    object: u32,
    cmd: u32,
    params: &[u8],
) -> bool {
    cmd == 0x2080_8163
        && class == 0x2080
        && params.len() == 4
        && rd(params, 0) == 0
        && unlock_nvenc_sessions()
        && g.acquire_nvenc_overflow(client, object)
}

/// When NVML hardcodes semantic policy `0x01` on `0x2080_e61e`/`0x2080_a61d` and GSP-RM
/// rejects it with `ST_NOT_SUPPORTED` (laptop/Ada boards whose TGP lives at `0x08`/`0x03`),
/// retries through GSP-RM with the active TGP policy index and restores `params[0]`.
#[inline(never)]
fn try_remap_pmgr_legacy_policy(
    g: &mut Ga10xGpu,
    class: u32,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<(Result<(u32, bool), (i32, bool)>, u8)> {
    if class != 0x2080 || params.len() < 12 {
        return None;
    }
    let orig_idx = params[0];
    let tgp_idx = g.pwr_tgp_valid.then_some(g.pwr_tgp_policy_idx);
    let cands = nv_rs_core::rmapi::nvml_ctrl::gsp_pmgr_legacy_policy_remap_candidates(
        cmd,
        params.len(),
        orig_idx,
        tgp_idx,
    );
    let mut saved = [0u8; 12];
    let mut i = 0;
    while i < 12 {
        saved[i] = params[i];
        i += 1;
    }
    for cand in cands.into_iter().flatten() {
        let mut j = 1;
        while j < 12 {
            params[j] = saved[j];
            j += 1;
        }
        params[0] = cand;
        let retry = g.rm_control_with_copyback_staged(client, object, cmd, params);
        if !matches!(retry, Ok((ST_NOT_SUPPORTED, _))) {
            params[0] = orig_idx;
            return Some((retry, cand));
        }
    }
    let mut k = 0;
    while k < 12 {
        params[k] = saved[k];
        k += 1;
    }
    None
}

/// Refreshes hwmon `power1_cap` from GSP-RM's arbitrated output (`0x2080_a61f`) immediately
/// after a successful `0x2080_e61e` power limit change. When `from_remap` is true and no
/// boot TGP policy was discovered yet, publishes `eff_policy_idx` only after `0x2080_a61f`
/// returns a decodable power cap.
#[inline(never)]
fn sync_hwmon_after_power_limit_set(
    node: &mut Node,
    gpu_id: u32,
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    eff_policy_idx: u8,
    from_remap: bool,
) {
    if g.gmc() || eff_policy_idx >= 32 {
        return;
    }
    let mut cap = [0u8; 8];
    cap[0] = eff_policy_idx;
    if let Ok((0, true)) = g.rm_control_with_copyback_staged(client, object, 0x2080_a61f, &mut cap) {
        if from_remap
            && !g.pwr_tgp_valid
            && nv_rs_core::gpu::hwmon_telemetry::decode_pwr_policy_limit(&cap).is_some()
        {
            g.pwr_tgp_policy_idx = eff_policy_idx;
            g.pwr_tgp_valid = true;
        }
        sync_hwmon_from_gsp_reply(node, gpu_id, 0x2080_a61f, &cap);
    }
}

/// Drops `object` of `client` on `gpu` and every mirror below it (repeated passes: no temporaries).
/// Host-side NVENC overflow entries for dropped `0x2080` mirrors are always cleared when `g` is
/// present; firmware-owned kernel-side state goes via `objs::obj_free` only when `release_fw` is
/// `true` (GSP-RM confirmed the free).
#[inline(never)]
fn drop_subtree(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    g: Option<&mut Ga10xGpu>,
    release_fw: bool,
    gpu: u32,
    client: u32,
    object: u32,
) {
    let mut g = g;
    let hi = mirror_hi();
    for i in 0..hi {
        let e = table()[i];
        if e.used
            && e.gpu == gpu
            && e.client == client
            && e.object == object
            && e.class != CLASS_ROOT
        {
            drop_mirror_slot(gpu_nice, g.as_deref_mut(), release_fw, i, client, e);
        }
    }
    loop {
        let mut changed = false;
        let hi = mirror_hi();
        for i in 0..hi {
            let e = table()[i];
            if !e.used || e.gpu != gpu || e.client != client || e.class == CLASS_ROOT {
                continue;
            }
            let parent_present = (e.parent == client && find_root(gpu, client).is_some())
                || find(client, e.parent).is_some_and(|p| p.gpu == gpu);
            if !parent_present {
                drop_mirror_slot(gpu_nice, g.as_deref_mut(), release_fw, i, client, e);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn drop_client(gpu: u32, client: u32) {
    let hi = mirror_hi();
    for i in 0..hi {
        let e = table()[i];
        if e.used && e.gpu == gpu && e.client == client {
            clear_mirror_slot(i);
        }
    }
}

/// Forgets every mirror of `gpu` (its GSP-RM session ended).
///
/// When called while holding `&mut Node`, pass `Some(&mut node.gpu_nice)` so `RMAPI_NODE_PTR`
/// is not aliased; pass `None` only when no `Node` borrow is active.
pub(crate) fn forget_gpu(gpu: u32, gpu_nice: Option<&mut nv_rs_core::gpu_nice::GpuNiceTable>) {
    unpublish_fast_semsurf_gpu(gpu);
    purge_deferred_kcbs_gpu(gpu);
    kcb_track_remove_all_gpu(gpu);
    disp_bind_track_remove_gpu(gpu);
    purge_route_caches_gpu(gpu);
    let mm_hi = mem_mappers_hi();
    for i in 0..mm_hi {
        let mm = mem_mappers()[i];
        if mm.used && mm.gpu == gpu {
            mm_clear_queue(i);
            mem_mapper_clear(i);
        }
    }
    let hi = mirror_hi();
    for i in 0..hi {
        let e = table()[i];
        if e.used && e.gpu == gpu {
            clear_mirror_slot(i);
        }
    }
    match gpu_nice {
        Some(tbl) => tbl.clear_gpu_scheduling(gpu),
        None => unsafe { crate::rmapi_node::on_gsp_gpu_teardown(gpu) },
    }
}
#[inline(never)]
fn ensure_client(g: &mut Ga10xGpu, client: u32, owner: u64) -> bool {
    if let Some(root) = find_root(g.gpu_id, client) {
        // A root whose firmware free was refused keeps its mirror after the native object is gone,
        // and native RM is free to hand the same number to another file.  Approving the new file's
        // device allocation from that mirror alone would submit it under the old firmware identity.
        // Only the owner that the mirror records may continue it.
        return root.owner == owner;
    }
    // Check per-owner quota, global mirror capacity, and root-slot capacity before
    // allocating the firmware root so a rejected mirror can never orphan an untracked
    // root on GSP-RM.
    if !has_mirror_capacity_for_owner(owner) || !roots_table().iter().any(|r| !r.used) {
        return false;
    }
    // NV0000_ALLOC_PARAMETERS: hClient, processID, processName[100], pOsPidInfo (8-aligned): 120 bytes
    let p = scratch(120);
    wr(p, 0, client);
    wr(p, 4, u32::MAX);
    fw::copy(&mut p[8..17], b"nvidia_rs");
    let r = g.rm_alloc(client, 0, client, CLASS_ROOT, p);
    trace(
        b"alloc client (client, status)\0",
        client,
        client,
        CLASS_ROOT,
        err(r),
    );
    if r != Ok(0) {
        return false;
    }
    let root = Mirror {
        used: true,
        zbc_mutated: false,
        gpu: g.gpu_id,
        owner,
        client,
        parent: 0,
        object: client,
        class: CLASS_ROOT,
        engine_id: 0,
        descendant_alloc_key: 0,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        next: 0,
    };
    if add(root) {
        return true;
    }
    let _ = g.rm_free(client, 0, client);
    false
}

/// Applies post-control cache invalidations for mutating subdevice (`0x2080`) controls.
#[inline]
fn invalidate_cache_for_control(
    cache: &mut nv_rs_core::gpu::rm_ctrl_cache::RmCtrlCache,
    class: u32,
    cmd: u32,
) {
    if class != 0x2080 {
        return;
    }
    if matches!(cmd, 0x2080_0174 | 0x2080_0176 | 0x2080_0183) {
        // NV2080_CTRL_CMD_GPU_{SET_PARTITIONS, CONFIGURE_PARTITION, SET_PARTITIONING_MODE}.
        cache.note_mig_active();
    } else if cmd == 0x2080_e0af {
        cache.invalidate_large(0x2080_a026);
    }
}

/// Reconciles RM control cache invalidation and population for a GMC pass-through RPC reply.
/// Preserves cached entries on definite non-zero RM rejections; invalidates on success (`0`) or
/// ambiguous outcomes (`Ok((0, false))`, `Ok((ST_TIMEOUT, _))`, or transport error).
#[inline]
fn finish_gmc_pass_through(
    cache: &mut nv_rs_core::gpu::rm_ctrl_cache::RmCtrlCache,
    class: u32,
    cmd: u32,
    cache_key_before: Option<u64>,
    params: &[u8],
    r: Result<(u32, bool), i32>,
) -> u32 {
    match r {
        Ok((0, false)) if !params.is_empty() => {
            invalidate_cache_for_control(cache, class, cmd);
            ST_INVALID_STATE
        }
        Ok((0, copied)) => {
            invalidate_cache_for_control(cache, class, cmd);
            if copied {
                cache.store_info(class, cmd, params);
                cache.store(class, cmd, cache_key_before, params);
            }
            0
        }
        Ok((st, _)) if st == ST_TIMEOUT => {
            invalidate_cache_for_control(cache, class, cmd);
            st
        }
        Ok((st, _)) => st,
        Err(_) => {
            invalidate_cache_for_control(cache, class, cmd);
            ST_INVALID_STATE
        }
    }
}

/// The 615+ RM's two table-less forwards (`rmapi::abi`): a GSS-legacy command (bit 15; `RmGssLegacyRpcCmd`, ahead of
/// any table) and any command on a BinaryApi object (`binapiControl_IMPL`). `Some(status)`: the answer, GSP-RM's or a
/// check's; never nvdriver's own 580 bodies. A block larger than the multi-record scratch limit is NOT_SUPPORTED.
/// `None`: neither rule applies.
#[inline(never)]
fn pass_through_gmc(
    g: &mut Ga10xGpu,
    class: u32,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<u32> {
    use nv_rs_core::rmapi::abi;
    let admin = || unsafe { nv_rs_os_capable_admin() };
    let len = params.len() as u32;
    let checked = if abi::gss_legacy(abi::Abi::Gmc, cmd) {
        abi::gss_legacy_check(cmd, len, len != 0, admin())
    } else if let Some(privileged) = abi::binary_api(abi::Abi::Gmc, class) {
        if cmd & 0x3fff == 0 {
            return Some(0); // RMCTRL_IS_NULL_CMD: NV_OK before anything else
        }
        if privileged && !admin() {
            Err(ST_INSUFFICIENT_PERMISSIONS)
        } else {
            Ok(())
        }
    } else {
        return None;
    };
    // the largest block a GMC GSP_RM_CONTROL RPC carries across CONTINUATION_RECORDs inside SCRATCH_BYTES
    let max_payload = (nv_rs_core::gpu::gsp_gmc::gmc::max_rpc_size() as usize)
        .saturating_sub(nv_rs_core::gpu::gsp_rpc::RPC_HEADER_BYTES);
    let max_rpc = max_payload
        .saturating_mul(nv_rs_core::gpu::ga10x_gsp::RPC_LARGE_MAX_RECORDS)
        .min(crate::ga10x::SCRATCH_BYTES);
    let max_params = max_rpc.saturating_sub(nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES);
    let st = match checked {
        Err(st) => st,
        Ok(()) if params.len() > max_params => ST_NOT_SUPPORTED,
        Ok(()) => {
            if (class == 0x2080
                && cmd == 0x2080_8159
                && g.rm_ctrl_cache.try_get_info(class, cmd, params, |_| None))
                || g.rm_ctrl_cache.try_get(class, cmd, params)
            {
                return Some(0);
            }
            let cache_key_before = g.rm_ctrl_cache.pre_key(class, cmd, params);
            // Require the RM control header so a headerless transport reply (`res == 0`,
            // `len < RM_CONTROL_HEADER_BYTES`) surfaces as `Err(EIO)` instead of a synthetic
            // `Ok((0x40, false))`, ensuring `finish_gmc_pass_through` invalidates mutating
            // controls (e.g. `0x2080_e0af`) while still returning `ST_INVALID_STATE` (`0x40`).
            let r = g
                .rm_control_with_copyback_staged(client, object, cmd, params)
                .map_err(|(e, _)| e);
            finish_gmc_pass_through(
                &mut g.rm_ctrl_cache,
                class,
                cmd,
                cache_key_before,
                params,
                r,
            )
        }
    };
    trace(
        b"gmc pass-through to GSP-RM (object, command, size, status)\0",
        object,
        cmd,
        len,
        st,
    );
    Some(st)
}

/// `deviceCtrlCmdGpuGetClasslistV2_IMPL` of the 615 CPU-RM on an AD10x: `numClasses` (+0) and `classList[200]` (+4) from
/// the chip's class database, the engines being those GSP-RM reported (FIFO device info, static-info engine caps).
/// `None`: not an AD10x (the caller forwards as before).
#[inline(never)]
fn class_list_gmc(g: &Ga10xGpu, params: &mut [u8]) -> Option<u32> {
    use nv_rs_core::gpu::class_list_gmc::{class_list_into, local_class_db, CLASSLIST_MAX};
    let id = g.boot_id();
    if params.len() < 4 + 4 * CLASSLIST_MAX {
        return None;
    }
    let db = local_class_db(
        nv_rs_core::profile::current(),
        id.architecture,
        id.implementation,
    )?;
    let seen = g.engine_topology();
    let r = class_list_into(db, &seen, CLASSLIST_MAX, |i, class| {
        wr(params, 4 + 4 * i, class)
    });
    Some(class_list_status(params, r))
}

/// `deviceCtrlCmdGpuGetClasslistV2_IMPL` of the 580.178.04 CPU-RM on an AD10x, from its class database
/// ([`nv_rs_core::gpu::class_list_gmc::class_list_580_into`]); the PMU re-add uses the GSP-RM answer asked once at
/// boot (`Ga10xGpu::gsp_lists_pmu_class`, as stock's `_nv042134rm` at state init). Writes only `numClasses` and the
/// listed entries. `None`: not a board the 580 list is enabled for (`Ga10xGpu::class_list_580`).
#[inline(never)]
fn class_list_580(g: &Ga10xGpu, params: &mut [u8]) -> Option<u32> {
    use nv_rs_core::gpu::class_list_gmc::{ad10x_db_580, class_list_580_into, CLASSLIST_MAX};
    if !g.class_list_580 || params.len() < 4 + 4 * CLASSLIST_MAX {
        return None;
    }
    let db = ad10x_db_580(g.boot_id().implementation)?;
    let seen = g.engine_topology();
    let r = class_list_580_into(db, &seen, g.gsp_lists_pmu_class, CLASSLIST_MAX, |i, class| {
        wr(params, 4 + 4 * i, class)
    });
    Some(class_list_status(params, r))
}

/// `numClasses` and the status of a class list built into `params` (INVALID_PARAM_STRUCT when it did not fit).
fn class_list_status(params: &mut [u8], r: Result<usize, usize>) -> u32 {
    let (count, st) = match r {
        Ok(n) => (n, 0),
        Err(n) => (n, ST_INVALID_PARAM_STRUCT),
    };
    wr(params, 0, count as u32);
    st
}

/// The CPU-RM's own `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` answer: 615's ([`class_list_gmc`]) or 580.178.04's
/// ([`class_list_580`]); `None` where neither applies (under 580: every board `class_list_580_boot` did not admit).
fn class_list_cpu_rm(g: &Ga10xGpu, params: &mut [u8]) -> Option<u32> {
    if g.gmc() {
        class_list_gmc(g, params)
    } else {
        class_list_580(g, params)
    }
}

/// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` (804 B) for every path that builds it (the control itself and its v1 form):
/// the CPU-RM's own answer where there is one ([`class_list_cpu_rm`]), otherwise GSP-RM's.
fn class_list_v2(g: &mut Ga10xGpu, client: u32, object: u32, v2: &mut [u8]) -> Result<u32, i32> {
    if let Some(st) = class_list_cpu_rm(g, v2) {
        return Ok(st);
    }
    g.rm_control(client, object, 0x0080_0292, v2)
}

/// GSP-RM's reply to `NV2080_CTRL_CMD_BUS_GET_INFO_V2` / `NV2080_CTRL_CMD_GPU_GET_INFO_V2` completed with the entries
/// NVIDIA's kernel-side RM answers itself ([`cpu_rm_info`]: link capabilities, DMA flags, dma-buf capability), for
/// either GSP-RM release. Every path that sends these controls (the controls themselves, their v1 forms and the R620
/// translation) answers through here.
fn answer_cpu_rm_entries(g: &Ga10xGpu, cmd: u32, v2: &mut [u8]) {
    if v2.len() < 4 {
        return;
    }
    let n = (rd(v2, 0) as usize).min((v2.len() - 4) / 8);
    match cmd {
        0x2080_1823 => {
            cpu_rm_info::patch_bus_info_list(v2, 4, n, g.boot_id().arch_family(), || g.link_caps())
        }
        0x2080_0102 => cpu_rm_info::patch_gpu_info_list(v2, 4, n),
        _ => {}
    }
}

#[inline]
fn tail_route_is_default(params: &[u8], min_len: usize) -> bool {
    params.len() >= min_len && params[params.len() - 16..].iter().all(|&b| b == 0)
}

/// Resolves an inline `GET_INFO` parameter block from `g.rm_ctrl_cache` + host-side CPU-RM
/// handlers (`cpu_rm_info` / `patch_fb_info_v2_heap`) without hitting GSP-RM.
fn try_get_info_cached(g: &mut Ga10xGpu, class: u32, cmd: u32, params: &mut [u8]) -> bool {
    match cmd {
        0x2080_1823 => {
            let mut caps = None;
            let pci = g.pci;
            let family = g.boot_id().arch_family();
            g.rm_ctrl_cache.try_get_info(class, cmd, params, |idx| {
                let c = if cpu_rm_info::bus_info_needs_link_caps(idx) {
                    *caps.get_or_insert_with(|| crate::ga10x::Ga10xGpu::link_caps_for_pci(pci))
                } else {
                    cpu_rm_info::LinkCaps::default()
                };
                cpu_rm_info::bus_info(idx, c)
                    .or_else(|| cpu_rm_info::bus_gart_info(idx, family))
            })
        }
        0x2080_0102 => g
            .rm_ctrl_cache
            .try_get_info(class, cmd, params, cpu_rm_info::gpu_info),
        0x2080_1228 => {
            tail_route_is_default(params, 20)
                && g.rm_ctrl_cache.try_get_info(class, cmd, params, |_| None)
        }
        0x2080_1303 => g.rm_ctrl_cache.try_get_info(class, cmd, params, |idx| {
            matches!(idx, 0x09 | 0x12 | 0x16).then_some(0)
        }),
        0x2080_0810 | 0x2080_1109 => g.rm_ctrl_cache.try_get_info(class, cmd, params, |_| None),
        _ => false,
    }
}

/// Executes `0x2080_1228` (`NV2080_CTRL_CMD_GR_GET_INFO_V2`), using `g.rm_ctrl_cache`
/// when `default_route` (`grRouteInfo == 0`) holds and storing full replies back into cache.
#[inline(never)]
fn gr_info_v2_cached(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    default_route: bool,
    v2: &mut [u8],
) -> Result<u32, i32> {
    if default_route && try_get_info_cached(g, 0x2080, 0x2080_1228, v2) {
        return Ok(0);
    }
    let res = require_copyback(g.rm_control_with_copyback(client, object, 0x2080_1228, v2));
    if res == Ok(0) && default_route {
        g.rm_ctrl_cache.store_info(0x2080, 0x2080_1228, v2);
    }
    res
}

/// An inline info-list control to GSP-RM, its reply completed by [`answer_cpu_rm_entries`]. A success whose reply
/// does not carry the whole parameter block is answered with `NV_ERR_INVALID_STATE`: `v2` then still holds the
/// request, and its data fields would go back to the caller as GSP-RM's answer.
fn info_v2(
    g: &mut Ga10xGpu,
    class: u32,
    client: u32,
    object: u32,
    cmd: u32,
    v2: &mut [u8],
) -> Result<u32, i32> {
    if try_get_info_cached(g, class, cmd, v2) {
        return Ok(0);
    }
    let r = match g.rm_control_with_copyback(client, object, cmd, v2) {
        Ok((0, false)) => Ok(ST_INVALID_STATE),
        Ok((st, copied)) => {
            if st == 0 && copied {
                answer_cpu_rm_entries(g, cmd, v2);
                g.rm_ctrl_cache.store_info(class, cmd, v2);
            }
            Ok(st)
        }
        Err(e) => Err(e),
    };
    r
}

/// Executes `0x2080_0170` (`NV2080_CTRL_CMD_GPU_GET_ENGINES_V2`), serving from `g.rm_ctrl_cache`
/// when warm and filtering/caching only after a complete copyback (`Ok((0, true))`).
#[inline(never)]
fn gpu_engines_v2_cached(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    v2: &mut [u8],
) -> Result<u32, i32> {
    if g.rm_ctrl_cache.try_get(0x2080, 0x2080_0170, v2) {
        return Ok(0);
    }
    let st = require_copyback(g.rm_control_with_copyback(client, object, 0x2080_0170, v2))?;
    if st == 0 {
        objs::kernel_view(g, 0x2080_0170, v2);
        g.rm_ctrl_cache.store(0x2080, 0x2080_0170, None, v2);
    }
    Ok(st)
}

/// Host-side `KernelWatchdog` controls (`0x2080_2205`, `0x2080_2209..=0x2080_220c`, `0x2080_2210`):
/// handled 100% by CPU-RM `ControlNode`, never forwarded to GSP-RM or `gsp_bringup`.
pub(crate) fn is_host_watchdog_control(cmd: u32) -> bool {
    nv_rs_core::rmapi::providers::kernel_rc::is_host_watchdog_control(cmd)
}

#[inline]
fn sync_compute_mode_rules(g: &mut Ga10xGpu, params: &[u8]) {
    if params.len() >= 4 {
        let rules = rd(params, 0);
        if rules < 4 {
            g.compute_mode_rules = rules;
            g.rm_ctrl_cache.invalidate_whole(0x2080_0131);
        }
    }
}

#[inline]
fn reconcile_cuda_limit(
    rollback: Option<(usize, u32)>,
    r: Result<(u32, bool), (i32, bool)>,
) {
    let Some((slot, prev)) = rollback else {
        return;
    };
    if matches!(r, Err((_, true)) | Ok((0x65, _))) {
        table()[slot].cuda_limit_desynced = true;
    } else {
        table()[slot].cuda_limit_refcnt = prev;
    }
}

/// Synchronizes `Mirror::cuda_limit_refcnt` when `0x0080_1909` (`CUDA_LIMIT_SET_CONTROL`)
/// fell back to native CPU-RM (`GpuProps::cuda_limit_refs`) and succeeded.
#[inline]
fn reconcile_cuda_limit_native_fallback(client: u32, object: u32, enable: u8) {
    if let Some(slot) = find_slot(client, object)
        && table()[slot].is_device()
        && !table()[slot].cuda_limit_desynced
    {
        let cur = table()[slot].cuda_limit_refcnt;
        table()[slot].cuda_limit_refcnt = if enable != 0 {
            cur.saturating_add(1)
        } else {
            cur.saturating_sub(1)
        };
    }
}

/// The parameter size GSP-RM takes for `cmd`: the active interface's table entry, which is the booted GSP-RM's
/// (`rmapi::abi`: 580.178.04 or 615.71.09). The inline V2 controls built from v1 lists are sized from here (0: not in
/// the table, so no entry fits).
fn gsp_param_size(cmd: u32) -> usize {
    nv_rs_core::rmapi::server::control_info(cmd).map_or(0, |m| m.param_size as usize)
}

/// `NV2080_CTRL_GR_GET_INFO_V2_PARAMS` of the booted GSP-RM: `(entries, grRouteInfo offset, bytes)`, from
/// [`gsp_param_size`]: `grInfoListSize`, `grInfoList[]` and the 8-aligned 16-byte route info at the end (580: 58,
/// +472, 488; 615: 63, +512, 528).
fn gr_info_v2_layout() -> (usize, usize, usize) {
    let bytes = gsp_param_size(0x2080_1228);
    (
        bytes.saturating_sub(20) / 8,
        bytes.saturating_sub(16),
        bytes,
    )
}

/// NVIDIA's kernel-side checks for a control before it goes to GSP-RM. `Err(status)` to answer with.
#[inline(never)]
fn validate(
    cmd: u32,
    params_len: usize,
    kernel_caller: bool,
    allow_nice_boost: bool,
) -> Result<(), u32> {
    let Some(m) = nv_rs_core::rmapi::server::control_info(cmd) else {
        return Err(ST_NOT_SUPPORTED);
    };
    if m.param_size as usize != params_len
        && !nv_rs_core::rmapi::server::extra_control_size_matches(cmd, params_len as u32)
    {
        return Err(ST_INVALID_ARGUMENT);
    }
    if kernel_caller {
        return Ok(());
    }
    if m.flags & RMCTRL_INTERNAL != 0 {
        return Err(ST_NOT_SUPPORTED);
    }
    let admin = unsafe { nv_rs_os_capable_admin() };
    if nv_rs_core::rmapi::abi::gss_legacy_privileged(cmd) && !admin {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    if m.flags & RMCTRL_PRIVILEGED != 0
        && !admin
        && !nv_rs_core::rmapi::server::unprivileged_since_r615(cmd)
    {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    // Stock RM runs with the resource server's access rights on (`serverConstruct`: bRsAccessEnabled), so the
    // PRIVILEGED_IF_RS_ACCESS_DISABLED flag (0x20) never applies; the control's access right is checked instead
    // (`rsAccessCheckRights`). The only right in 580.178.04's table is RS_ACCESS_NICE (mask 0x2), on five controls:
    // SET_INTERLEAVE_LEVEL of groups and channels and RUNLIST_SET_SCHED_POLICY (these carry 0x20), MAKE_REALTIME
    // and RESTART_RUNLIST. RM grants it to admin callers only (`g_rsAccessMetadata`: ALLOW_PRIVILEGED, checked at
    // every use) — except when `gpu_desktop_boost` permits an allowlisted compositor to request `HIGH` interleave.
    if m.access_right != 0 && !admin && !allow_nice_boost {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    if m.flags & (RMCTRL_NON_PRIVILEGED | RMCTRL_PRIVILEGED | RMCTRL_INTERNAL) == 0 {
        return Err(ST_INSUFFICIENT_PERMISSIONS); // kernel-only
    }
    Ok(())
}

/// Before native execution: a control aimed at a mirrored object goes to GSP-RM, or is answered here when it is the
/// kernel side's own. `Some(ioctl result)` when handled.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pre(
    node: &mut Node,
    engine: &mut dyn Engine,
    owner: u64,
    control_node: bool,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    clear_pre_unmapped_dma();
    if escape == 0x29 && top.len() >= 16 {
        // NVOS00: hRoot, hObjectParent, hObjectOld, status
        let (client, parent, object) = (rd(top, 0), rd(top, 4), rd(top, 8));
        if client != 0 && node.server.client_owner(client) == Some(owner) {
            if object == client {
                unpublish_fast_semsurf_client(client);
            } else if object != 0 {
                unpublish_fast_semsurf(client, object);
            }
        }
        let in_mirror = object != client && find(client, object).is_some();
        if object != client {
            if let Some(st) = pre_free(node, owner, client, parent, object) {
                wr(top, 12, st);
                return Some(0);
            }
        }
        // only an RM_FREE the native path accepts (size, node)
        if (object == client || in_mirror)
            && matches!(
                nv_rs_core::rmapi::escape::route(escape, top.len(), control_node, 0),
                nv_rs_core::rmapi::escape::Route::Accept { .. }
            )
        {
            free_channel_groups_first(
                node,
                engine,
                Some(owner),
                client,
                object,
                &mut FailedGpus::default(),
            );
        }
        return None;
    }
    // NV_ESC_RM_VID_HEAP_CONTROL FREE / HW_FREE free like NV_ESC_RM_FREE: same hooks.
    if escape == 0x4a {
        if let Some(object) = nv_rs_core::rmapi::node::vid_heap_free_handle(top) {
            // NVOS32: hRoot, hObjectParent (the device), status at +0x14
            let client = rd(top, 0);
            if let Some(st) = pre_free(node, owner, client, rd(top, 4), object) {
                wr(top, 0x14, st);
                return Some(0);
            }
        }
        return None;
    }
    if escape == 0x58 && top.len() >= 0x30 {
        if let Some(st) = pre_unmap_memory_dma(node, owner, top) {
            wr(top, 0x28, st);
            return Some(0);
        }
        return None;
    }
    if escape == 0x59 && top.len() >= 0x10 {
        // NV_ESC_RM_BIND_CONTEXT_DMA (NVOS49): +0x00 hClient, +0x04 hChannel, +0x08 hCtxDma, +0x0c status.
        // Intercept here for host-side `0x0002` ContextDma on live GSP-RM GPUs because NvDisplay
        // channels are stored as `Kind::Memory` in `Node` (not `Kind::Channel`), so letting
        // `Node::execute_full` run first would fail with `NV_ERR_INVALID_OBJECT_HANDLE` (0x22)
        // before `post_bind_ctxdma` ever runs.
        let (h_client, h_channel, h_ctxdma) = (rd(top, 0), rd(top, 4), rd(top, 8));
        if h_channel != 0 {
            if let Some(en) = node.classes.find(h_client, h_ctxdma) {
                if en.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma
                    && find_root(en.gpu_id, h_client).is_some_and(|r| r.owner == owner)
                    && disp_channel_num(node, h_client, h_channel).is_some()
                {
                    if let Some(g) = ga10x::get(en.gpu_id) {
                        let st =
                            disp_instmem_bind(g, node, en.gpu_id, h_client, h_ctxdma, h_channel);
                        wr(top, 0x0c, st);
                        return Some(0);
                    }
                }
            }
        }
        return None;
    }
    if escape != 0x2a || top.len() < 32 {
        return None;
    }
    let (client, object, cmd) = (rd(top, 0), rd(top, 4), rd(top, 8));
    if cmd == 0x00da_0003 && owner == KERNEL_MODESET_OWNER {
        mark_fast_semsurf_overflowed(client, object);
    } else if cmd == 0x00da_0005 {
        if let Some(st) =
            pre_semsurf_unregister_with(node, owner, client, object, params, &mut AllocLockedSemMem)
        {
            wr(top, 28, st);
            return Some(0);
        }
    }
    // Host-side Display Context DMA instance memory controls (580.196.07
    // `ctxdmaCtrlCmd{Bind,Unbind,Update}Contextdma_IMPL` -> `instmem{Bind,Unbind,Update}ContextDma_IMPL`):
    // `0x0002` (`NV01_CONTEXT_DMA`) lives 100% host-side in open-RM and is not mirrored on GSP-RM.
    if matches!(cmd, 0x0002_0101..=0x0002_0103) {
        if let Some(en) = node.classes.find(client, object) {
            if en.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma
                && find_root(en.gpu_id, client).is_some_and(|r| r.owner == owner)
            {
                if let Some(g) = ga10x::get(en.gpu_id) {
                    let st = match cmd {
                        0x0002_0102 if params.len() >= 4 => {
                            disp_instmem_bind(g, node, en.gpu_id, client, object, rd(params, 0))
                        }
                        0x0002_0103 if params.len() >= 4 => {
                            disp_instmem_unbind(g, node, client, object, rd(params, 0))
                        }
                        0x0002_0101 if owner != KERNEL_MODESET_OWNER => ST_INSUFFICIENT_PERMISSIONS,
                        0x0002_0101 if params.len() >= 36 => {
                            disp_instmem_update(g, client, object, params)
                        }
                        _ => ST_INVALID_ARGUMENT,
                    };
                    wr(top, 28, st);
                    return Some(0);
                }
            }
        }
    }
    // Host-side `NV_MEMORY_MAPPER` (`0x00fe`, 580.196.07 `memmapperCtrlCmdSubmitOperations_IMPL`
    // `0x00fe_0101` and `memmapperCtrlCmdResizeQueue_IMPL` `0x00fe_0102`): executes batched
    // sparse MAP/UNMAP + `0x00da` semaphore wait/signal operations against GA10x page tables.
    if matches!(cmd, 0x00fe_0101 | 0x00fe_0102) {
        if let Some(st) = handle_mem_mapper_ctrl(node, engine, owner, client, object, cmd, params) {
            wr(top, 28, st);
            return Some(0);
        }
    }
    // RM User Shared Data: `0xde` objects are nvdriver's (they map the GPU's buffer), their controls the kernel-side
    // RM's (`rmapi::rusd`)
    if matches!(
        cmd,
        rusd::CMD_REQUEST_DATA_POLL | rusd::CMD_REQUEST_POLL_INTERVAL
    ) {
        if let Some(st) = rusd_control(node, owner, client, object, cmd, params) {
            wr(top, 28, st);
            return Some(0);
        }
    }
    let m_slot = find_slot(client, object)?;
    let m = table()[m_slot];
    // the caller must own the client (nvdriver's server answers otherwise)
    if find_root(m.gpu, client).is_none_or(|r| r.owner != owner) {
        trace(
            b"control on another file's client: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    // Opt-in: ignore CUDA Force-P2 memory downclock (`NV0080_CTRL_CMD_PERF_CUDA_LIMIT_SET_CONTROL`,
    // `0x0080_1909`) so GDDR6/GDDR6X cards stay at full P0 memory clocks during CUDA compute.
    let mut cuda_limit_rollback: Option<(usize, u32)> = None;
    if cmd == 0x0080_1909 && m.is_device() && params.len() == 1 {
        if disable_cuda_p2() {
            wr(top, 28, 0);
            return Some(0);
        }
        // `kperfCudaLimitCtrlCmdSetControl` (`kern_cuda_limit.c:116-136`): refcounts
        // `nCudaLimitRefCnt` on `Device` and skips the GSP-RM RPC unless `0 <-> 1`.
        if !table()[m_slot].cuda_limit_desynced {
            let prev = table()[m_slot].cuda_limit_refcnt;
            let next = if params[0] != 0 {
                prev.saturating_add(1)
            } else if prev > 0 {
                prev - 1
            } else {
                wr(top, 28, nv_rs_core::rmapi::status::INVALID_REQUEST.0);
                return Some(0);
            };
            table()[m_slot].cuda_limit_refcnt = next;
            if (prev != 0) == (next != 0) {
                wr(top, 28, 0);
                return Some(0);
            }
            cuda_limit_rollback = Some((m_slot, prev));
        }
    }
    // Consume any host-tracked NVENC overflow lock (`0x2080_8164`, kind 0) before forwarding
    // release to GSP-RM so GSP-RM's slot count stays balanced.
    if cmd == 0x2080_8164
        && m.class == 0x2080
        && params.len() == 4
        && rd(params, 0) == 0
        && g.release_nvenc_overflow(client, object)
    {
        wr(top, 28, 0);
        return Some(0);
    }
    // the host-only controls below (`gsp_host_side_control`) stay on nvdriver's host Node on the GMCAPI path too:
    // 0x2080_8165 has bit 15 set, so the GSS-legacy rule of `pass_through_gmc` would otherwise send it to GSP-RM
    if g.gmc() && !nv_rs_core::rmapi::server::gsp_host_side_control(cmd) {
        if let Some(mut st) = pass_through_gmc(g, m.class, client, object, cmd, params) {
            if st == 0x69 && try_unlock_nvenc_acquire(g, m.class, client, object, cmd, params) {
                st = 0;
            }
            wr(top, 28, st);
            return Some(0);
        }
    }
    // Deprecated v1 NV2080_CTRL_CMD_FB_GET_INFO (0x2080_1301): not in NVOC_EXPORTED_METHOD_DEF;
    // translate its nested { index, data } list through GSP-RM 0x2080_1303 (FB_GET_INFO_V2)
    // and patch client-VRAM heap accounting identically to V2.
    if cmd == 0x2080_1301 && m.class == 0x2080 && params.len() == 16 {
        return fb_get_info_v1_gsp(g, node, m.gpu, client, object, top, params, nested);
    }
    // Deprecated v1 NV0080_CTRL_CMD_GPU_GET_CLASSLIST (0x0080_0201): its classList pointer
    // lives in `nested`; translate through GET_CLASSLIST_V2 (`class_list_v2`: CPU-RM's or GSP-RM's) so
    // stock nvidia-modeset.ko and userspace see real Turing–Blackwell display & 3D classes.
    if cmd == 0x0080_0201 && m.is_device() && params.len() >= 16 {
        return class_list_v1_gsp(g, client, object, top, params, nested);
    }
    // Deprecated v1 GET_CAPS pointer controls on Device (0x80): NEVER forward raw user pointers
    // into GSP-RM (which would panic GSP RISC-V); translate through their inline V2 counterparts.
    if m.is_device()
        && params.len() == 16
        && matches!(cmd, 0x0080_1102 | 0x0080_1301 | 0x0080_1701 | 0x0080_1b01)
    {
        return dev_get_caps_v1_gsp(g, client, object, cmd, top, params, nested);
    }
    // Deprecated v1 NV0080_CTRL_CMD_GR_GET_INFO (0x0080_1104): translate through GSP-RM
    // 0x2080_1228 (GR_GET_INFO_V2) on the client's subdevice (or internal subdevice).
    if cmd == 0x0080_1104 && m.is_device() && params.len() == 16 {
        let (sc, so) = match subdevice_of(client, m.gpu) {
            Some(sub) => (client, sub),
            None => (g.mem.info.client, g.mem.info.subdevice),
        };
        return dev_gr_get_info_v1_gsp(g, sc, so, top, params, nested);
    }
    // Deprecated v1 NV2080_CTRL_CMD_GPU_GET_ENGINES (0x2080_0123): translate through GSP-RM
    // 0x2080_0170 (GPU_GET_ENGINES_V2) + kernel_view filtering.
    if cmd == 0x2080_0123 && m.class == 0x2080 && params.len() == 16 {
        return gpu_get_engines_v1_gsp(g, client, object, top, params, nested);
    }
    // Deprecated v1 NV2080_CTRL_CMD_BUS_GET_INFO (0x2080_1802): translate through GSP-RM
    // 0x2080_1823 (BUS_GET_INFO_V2, 420 B); required by stock nvidia-modeset.ko on GA102.
    if cmd == 0x2080_1802 && m.class == 0x2080 && params.len() == 16 {
        return bus_get_info_v1_gsp(g, client, object, top, params, nested);
    }
    // Belt-and-suspenders: never send remaining v1 pointer controls raw to GSP-RM even when
    // `nested` is empty (e.g. null-pointer / zero-count probe). Also keep host-only `_nv057857rm`
    // (`0x2080_8165`) on host `Node` so GSP-RM does not log spurious `0x57` refusals.
    // NV0080_CTRL_CMD_HOST_GET_CAPS_V2 (`0x0080_1402`, flags 0x518: not ROUTE_TO_PHYSICAL) is the CPU-RM's own
    // (`deviceCtrlCmdHostGetCapsV2_IMPL` -> `kbusGetDeviceCaps`, identical in 580 and 615): the host bridge and the
    // chipset's IO coherence, which GSP-RM does not see (it set EXPLICIT_CACHE_FLUSH_REQD, trial 615-9); nvdriver's
    // native `providers::kernel_bus::host_caps` answers, as for the v1 form.
    // NV0080_CTRL_CMD_DMA_GET_CAPS (`0x0080_180d`, `_nv022162rm`, flags 0x10109) is CPU-RM-only too: it reports the
    // kernel-side OBJDMA flags, 0x19 on every 580.178.04 Turing+ chip (`_nv005860rm`); GSP-RM's copy lacks 0x01 (0x18).
    // `0x2080_183c` (BUS_GET_PCI_INFO_V2) is newer than the 580.178.04 export table; it has a
    // synthetic descriptor for the pre-GSP path only, so keep it on host `Node` here as before.
    // CPU-RM's compute policy query (`0x2080_0195`) stays here too: GSP-RM refuses it with
    // `0x57`, and cuInit then returns 100.
    if nv_rs_core::rmapi::server::gsp_host_side_control(cmd) {
        return None;
    }
    let kernel_caller = owner == KERNEL_MODESET_OWNER;
    let has_nice_cap = unsafe { nv_rs_os_capable_admin() || nv_rs_os_capable_nice() };
    let allow_nice_boost = matches!(cmd, 0xa06c_0107 | 0xa06f_0109)
        && (has_nice_cap
            || (node.gpu_nice.config().desktop_boost
                && params.len() >= 4
                && rd(params, 0) == 2
                && crate::rmapi_node::on_can_unpriv_high_interleave(&node.gpu_nice)));
    if let Err(st) = validate(cmd, params.len(), kernel_caller, allow_nice_boost) {
        if st == ST_NOT_SUPPORTED && nv_rs_core::rmapi::server::control_info(cmd).is_none() {
            trace(
                b"control unknown to the tables: nvdriver's (object, command)\0",
                object,
                cmd,
                0,
                0,
            );
            return None; // a command the tables do not know: nvdriver's own answer
        }
        wr(top, 28, st);
        trace(
            b"control refused (object, command, status)\0",
            object,
            cmd,
            st,
            0,
        );
        return Some(0);
    }
    match cmd {
        // NV2080_CTRL_CMD_RUSD_GET_SUPPORTED_FEATURES (flags 0x10b, not ROUTE_TO_PHYSICAL): the kernel-side RM's
        // `subdeviceCtrlCmdRusdGetSupportedFeatures_IMPL`, NON_POLLING | POLLING for a bare-metal GSP client. Answered
        // where the GPU has a buffer; GSP-RM's own answer describes GSP-RM, not the client side. A buffer GSP-RM did
        // not take (INIT_USER_SHARED_DATA failed) is never written: no feature then, so readers use the controls.
        c if c == rusd::cmd_get_supported_features()
            && g.gmc()
            && m.class == 0x2080
            && node.classes.rusd.buffer(m.gpu).is_some() =>
        {
            let features = if g.rusd_linked {
                rusd::FEATURES_GSP_CLIENT
            } else {
                0
            };
            wr(params, 0, features);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV0080_CTRL_CMD_GPU_GET_NUM_SUBDEVICES (4 B): `deviceCtrlCmdGpuGetNumSubdevices_IMPL`
        // (`ogkm-620.73.04/.../device_ctrl.c:99-108`, flags 0x40b, no ROUTE_TO_PHYSICAL): always 1.
        0x0080_0280 if m.class == 0x80 && params.len() >= 4 => {
            wr(params, 0, 1);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2: CPU-RM's own answer from its class database (stock does not forward it
        // to GSP-RM, whose list differs: `nv_rs_core::gpu::class_list_gmc`). Boards without one here (under 580: all
        // but the AD106 GeForce boards `class_list_580_boot` admits) still get GSP-RM's list, unlike stock.
        0x0080_0292 if m.is_device() => {
            if let Some(st) = class_list_cpu_rm(g, params) {
                wr(top, 28, st);
                trace(
                    b"kernel-side: CPU-RM class list (count, status)\0",
                    rd(params, 0),
                    st,
                    0,
                    0,
                );
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_GPU_GET_PIDS, NV2080_CTRL_CMD_GPU_GET_PID_INFO (NVML's process list): the kernel side's own.
        // GSP-RM knows no processes and answers NOT_SUPPORTED.
        pi::CMD_GET_PIDS if m.class == 0x2080 => {
            let (id_type, id) = (rd(params, 0), rd(params, 4));
            let st = get_pids(node, m.gpu, params);
            wr(top, 28, st);
            trace(
                b"kernel-side: GET_PIDS (idType, id, processes, status)\0",
                id_type,
                id,
                rd(params, 8),
                st,
            );
            return Some(0);
        }
        pi::CMD_GET_PID_INFO if m.class == 0x2080 => {
            let st = get_pid_info(node, m.gpu, params);
            wr(top, 28, st);
            trace(
                b"kernel-side: GET_PID_INFO (entries, first pid, its result, status)\0",
                rd(params, 0),
                rd(params, 8),
                rd(params, 16),
                st,
            );
            return Some(0);
        }
        // NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
        0xc36f_0108 if is_gsp_channel_class(m.class) && params.len() >= 4 => {
            match objs::work_submit_token(g, client, object) {
                Ok(Some(token)) => {
                    wr(params, 0, token);
                    wr(top, 28, 0);
                    trace(
                        b"kernel-side: work submit token (channel, token)\0",
                        object,
                        token,
                        0,
                        0,
                    );
                    return Some(0);
                }
                Err(st) => {
                    wr(top, 28, st);
                    trace(
                        b"kernel-side: work submit token failed (channel, status)\0",
                        object,
                        st,
                        0,
                        0,
                    );
                    return Some(0);
                }
                Ok(None) => {
                    trace(
                        b"kernel-side: no work submit token (channel)\0",
                        object,
                        0,
                        0,
                        0,
                    );
                }
            }
        }
        // NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX (`0xc36f_010a`, 4 B):
        // host-side on GSP-RM (`kchannelCtrlCmdGpfifoSetWorkSubmitTokenNotifIndex_IMPL`).
        0xc36f_010a if is_gsp_channel_class(m.class) && params.len() >= 4 => {
            let idx = rd(params, 0);
            let st = objs::set_work_submit_token_notif_index(g, client, object, idx);
            wr(top, 28, st);
            trace(
                b"kernel-side: set work submit token notif index (channel, index, status)\0",
                object,
                idx,
                st,
                0,
            );
            return Some(0);
        }
        // NV906F_CTRL_CMD_GET_CLASS_ENGINEID (16 bytes): `kchannelCtrlCmdGetClassEngineid_IMPL`
        // (`kernel_channel.c:2946-2995`) + `kchannelGetClassEngineID_GM107`.
        0x906f_0101 if is_gsp_channel_class(m.class) && params.len() >= 16 => {
            let h_obj = rd(params, 0);
            if h_obj == 0 {
                wr(top, 28, nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0);
                return Some(0);
            }
            if h_obj == client {
                wr(top, 28, ST_INVALID_ARGUMENT);
                return Some(0);
            }
            let Some(child) = find(client, h_obj) else {
                wr(top, 28, nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0);
                return Some(0);
            };
            if child.parent != object {
                wr(top, 28, nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0);
                return Some(0);
            }
            if child.class != 0x9072 {
                let eff_engine_id = if child.engine_id != 0 {
                    child.engine_id
                } else {
                    let parent_engine = objs::channel_engine(g, client, object).unwrap_or(0);
                    let cached = if parent_engine != 0 {
                        descendant_engine_cache_get(
                            m.gpu,
                            child.class,
                            parent_engine,
                            child.descendant_alloc_key,
                        )
                    } else {
                        0
                    };
                    if cached != 0
                        && let Some(c_slot) = find_slot(client, h_obj)
                    {
                        table()[c_slot].engine_id = cached;
                    }
                    cached
                };
                if eff_engine_id != 0 {
                    write_class_engine_id(params, h_obj, child.class, eff_engine_id);
                    wr(top, 28, 0);
                    return Some(0);
                }
            }
        }
        // NV2080_CTRL_CMD_GPU_GET_SIMULATION_INFO (4 B): `subdeviceCtrlCmdGpuGetSimulationInfo_IMPL`
        // (`ogkm-620.73.04/.../subdevice_ctrl_gpu_kernel.c:1393-1413`, flags 0x40b): always NONE (0) on silicon.
        0x2080_0119 if m.class == 0x2080 && params.len() >= 4 => {
            wr(params, 0, 0);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_ID (4 bytes): `subdeviceCtrlCmdGpuGetId_IMPL` returns `gpuId`.
        0x2080_0142 if m.class == 0x2080 && params.len() >= 4 => {
            wr(params, 0, g.gpu_id);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE (4 bytes): 1 = idle, 2 = reserved.
        0x2080_0128 if m.class == 0x2080 && params.len() >= 4 => {
            wr(
                params,
                0,
                if g.compute_mode_res_client == 0 { 1 } else { 2 },
            );
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_ACQUIRE_COMPUTE_MODE_RESERVATION (0 bytes):
        // `subdeviceCtrlCmdGpuAcquireComputeModeReservation_IMPL` (`subdevice_ctrl_gpu_kernel.c:2190-2257`).
        0x2080_0145 if m.class == 0x2080 => {
            let st = match g.compute_mode_rules {
                0 => {
                    g.compute_mode_res_client = client;
                    0
                }
                1 | 3 if g.compute_mode_res_client == 0 => {
                    g.compute_mode_res_client = client;
                    0
                }
                _ => nv_rs_core::rmapi::status::STATE_IN_USE.0,
            };
            wr(top, 28, st);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_RELEASE_COMPUTE_MODE_RESERVATION (0 bytes):
        // `subdeviceReleaseComputeModeReservation_IMPL` (`subdevice.c:450-478`).
        0x2080_0146 if m.class == 0x2080 => {
            let st = if g.compute_mode_res_client == client {
                g.compute_mode_res_client = 0;
                0
            } else {
                nv_rs_core::rmapi::status::STATE_IN_USE.0
            };
            wr(top, 28, st);
            return Some(0);
        }
        // NVA06F_CTRL_CMD_GET_CONTEXT_ID (`0xa06f_0113`, 4 B, flags 0x109, no ROUTE_TO_PHYSICAL):
        // host-side on GSP-RM (`kchannelCtrlCmdGetContextId_IMPL`); GSP-RM has its own counter,
        // so return the CPU-RM channel cid that `channel_alloc` handed back to the caller.
        fw::CMD_CHANNEL_GET_CONTEXT_ID if is_gsp_channel_class(m.class) && params.len() >= 4 => {
            let (cid, st) = match objs::channel_chid(g, client, object) {
                Some(cid) => {
                    wr(params, 0, cid);
                    (cid, 0)
                }
                None => (0, ST_OBJECT_NOT_FOUND),
            };
            wr(top, 28, st);
            trace(
                b"kernel-side: get context id (channel, cid, status)\0",
                object,
                cid,
                st,
                0,
            );
            return Some(0);
        }
        // NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER (`0xa06f_0108`, 1 B, flags 0x8, no ROUTE_TO_PHYSICAL):
        // host-side on GSP-RM (`kchannelCtrlCmdSetErrorNotifier_IMPL` -> `krcErrorSetNotifier_IMPL`).
        fw::CMD_CHANNEL_SET_ERROR_NOTIFIER
            if is_gsp_channel_class(m.class) && !params.is_empty() =>
        {
            let each_in_tsg = params[0] != 0;
            let classes = &node.classes;
            let gpu = m.gpu;
            let st = objs::set_error_notifier(
                g,
                client,
                object,
                each_in_tsg,
                |g, err_ctxdma, err_ctxdma_id| {
                    notify_error_notifier_listeners(
                        g,
                        gpu,
                        classes,
                        client,
                        err_ctxdma,
                        err_ctxdma_id,
                    )
                },
            );
            wr(top, 28, st);
            trace(
                b"kernel-side: set error notifier (channel, each_in_tsg, status)\0",
                object,
                u32::from(each_in_tsg),
                st,
                0,
            );
            return Some(0);
        }
        // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST: the ChIDs of the listed channels (nvdriver's adapter gives the handle
        // list as nested words and takes the ChIDs back in place); GA10x channels are the kernel side's
        0x0080_170d if m.is_device() && params.len() >= 4 => {
            let count = rd(params, 0) as usize;
            if count == 0 || nested.len() < count * 4 {
                trace(
                    b"channel list: no nested handles (count, nested bytes)\0",
                    count as u32,
                    nested.len() as u32,
                    0,
                    0,
                );
                return None;
            }
            for i in 0..count {
                let h = rd(nested, 4 * i);
                wr(
                    nested,
                    4 * i,
                    objs::channel_chid(g, client, h).unwrap_or(u32::MAX),
                );
            }
            wr(top, 28, 0);
            trace(
                b"kernel-side: channel list (count, first ChID)\0",
                count as u32,
                rd(nested, 0),
                0,
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE: the sum of the channel's context buffers
        0x2080_1218 if params.len() >= 16 => {
            let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
            if let Some((_, _, n)) =
                objs::channel_info(g, client, rd(params, 0), &mut ids, &mut pa, &mut size)
            {
                let total: u64 = size[..n].iter().sum();
                wr(params, 8, total as u32);
                wr(params, 12, (total >> 32) as u32);
                wr(top, 28, 0);
                trace(
                    b"kernel-side: context buffer size (channel, bytes)\0",
                    rd(params, 0),
                    total as u32,
                    0,
                    0,
                );
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_CE_GET_CAPS_V2 (0x20802a03, 8 B: ceEngineType at +0, capsTbl[4] at +4):
        // GSP-RM serves CE_GET_ALL_CAPS (0x20802a0a, 136 B); translate through it + objs::kernel_view
        // so exposed CEs report exact 580.178.04 `subdeviceCtrlCmdCeGetCapsV2_IMPL` caps.
        0x2080_2a03 if m.class == 0x2080 && params.len() >= 6 => {
            return ce_get_caps_v2_gsp(g, client, object, top, params);
        }
        // Host-side Display Context DMA instance memory controls (580.178.04
        // `ctxdmaCtrlCmd{Bind,Unbind,Update}Contextdma_IMPL` -> `instmem{Bind,Unbind,Update}ContextDma_IMPL`):
        // GSP-RM does not own the 64 KiB display instance memory hash table (`0x2080_0a49`).
        0x0002_0102 if m.class == 0x0002 && params.len() >= 4 => {
            let h_channel = rd(params, 0);
            let st = disp_instmem_bind(g, node, m.gpu, client, object, h_channel);
            wr(top, 28, st);
            return Some(0);
        }
        0x0002_0103 if m.class == 0x0002 && params.len() >= 4 => {
            let h_channel = rd(params, 0);
            let st = disp_instmem_unbind(g, node, client, object, h_channel);
            wr(top, 28, st);
            return Some(0);
        }
        0x0002_0101 if m.class == 0x0002 && params.len() >= 36 => {
            let st = disp_instmem_update(g, client, object, params);
            wr(top, 28, st);
            return Some(0);
        }
        // Host-side OS_UNIX controls (580.178.04 `subdeviceCtrlCmdOsUnix*` / `deviceCtrlCmdOsUnix*`):
        // never handled by GSP-RM; answer directly on the host matching exact 580.178.04 status rules.
        0x2080_3d01 | 0x2080_3d02 if params.len() >= 4 => {
            let st = if matches!(rd(params, 0), 1 | 2) {
                0
            } else {
                ST_INVALID_ARGUMENT
            };
            wr(top, 28, st);
            return Some(0);
        }
        0x2080_3d03 | 0x2080_3d07 => {
            wr(top, 28, 0);
            return Some(0);
        }
        0x2080_3d08 if !params.is_empty() => {
            params[0] = 0;
            wr(top, 28, 0);
            return Some(0);
        }
        0x0080_1e01 if params.len() >= 4 => {
            let st = if matches!(rd(params, 0), 1..=3) {
                0
            } else {
                ST_INVALID_ARGUMENT
            };
            wr(top, 28, st);
            return Some(0);
        }
        0x0080_1e02 if params.len() >= 32 => {
            for b in params.iter_mut().take(32) {
                *b = 0;
            }
            wr(top, 28, 0);
            return Some(0);
        }
        // Host-side KernelWatchdog controls (`ogkm-620.73.04/src/nvidia/src/kernel/gpu/gr/kernel_watchdog.c:245-569`,
        // `kernel_watchdog_ctrl.c:89-160`, `g_subdevice_nvoc.c:11648-11746`): flags 0x8/0x18/0x118 (no ROUTE_TO_PHYSICAL);
        // handled 100% by CPU-RM `ControlNode`, never forwarded to GSP-RM.
        cmd if m.class == 0x2080 && is_host_watchdog_control(cmd) => {
            return None;
        }
        // NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION (20 B: event @ +0, action @ +4):
        // when `event` is a host-side non-stall engine notifier (`NV01_EVENT_NONSTALL_INTR`,
        // `eventConstruct_IMPL` `0x327d50`), handle locally without forwarding to GSP-RM
        // (which has no mirror of non-stall subdevice events and would return `0x40`).
        0x2080_0301 if m.class == 0x2080 && params.len() >= 8 => {
            let ev_idx = rd(params, 0);
            let action = rd(params, 4);
            if nv_rs_core::rmapi::event::nonstall_engine_exists(ev_idx)
                && node.classes.events.events.iter().flatten().any(|e| {
                    e.nonstall
                        && e.client == client
                        && e.source == object
                        && (e.notify_index & 0xffff) == ev_idx
                })
            {
                let st = if action <= 2 {
                    invalidate_fast_nonstall_table();
                    set_nonstall_action(client, g.gpu_id, object, ev_idx, action);
                    sync_fast_nonstall_table(node);
                    if action != 0 {
                        crate::ga10x_events::arm(g);
                    }
                    0
                } else {
                    ST_INVALID_ARGUMENT
                };
                wr(top, 28, st);
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_EVENT_SET_TRIGGER_FIFO (4 B: hEvent @ +0): 100% host-side in 580.196.07
        // (`subdeviceCtrlCmdEventSetTriggerFifo_IMPL` `0x2c2320` -> `engineNonStallIntrNotifyEvent`
        // for `MC_ENGINE_IDX_FIFO` / `NV2080_NOTIFIERS_FIFO_EVENT_MTHD = 35`), avoiding ~110 GSP-RM
        // RPCs/sec during Vulkan gameplay.
        0x2080_0308 if m.class == 0x2080 && params.len() >= 4 => {
            let h_event = rd(params, 0);
            let events = &node.classes.events;
            let mut kcb_ring_full = false;
            let mut queued_kcb = false;
            for e in events.events.iter().flatten() {
                if !e.nonstall || e.gpu_id != m.gpu {
                    continue;
                }
                if (e.notify_index & 0xffff) != 35 {
                    continue;
                }
                if h_event != 0 && (e.client != client || e.handle != h_event) {
                    continue;
                }
                let _ = deliver_matched_event(
                    g,
                    m.gpu,
                    events,
                    e,
                    0,
                    &mut kcb_ring_full,
                    &mut queued_kcb,
                );
            }
            if queued_kcb || kcb_ring_full {
                schedule_events_later();
            }
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_FB_GET_INFO_V2 (`0x2080_1303`): when every requested index is a host-
        // managed VRAM heap metric (`0x09` HEAP_SIZE, `0x12` LARGEST_FREE_REGION, `0x16` HEAP_FREE),
        // answer directly on the host without a GSP-RM RPC.
        0x2080_1303 if m.class == 0x2080 && params.len() >= 4 => {
            let count = rd(params, 0) as usize;
            if count > 0
                && count <= 128
                && params.len() >= 4 + count * 8
                && (0..count).all(|i| matches!(rd(params, 4 + i * 8), 0x09 | 0x12 | 0x16))
            {
                let st = patch_fb_info_v2_heap(g, node, m.gpu, params)
                    .err()
                    .unwrap_or(0);
                wr(top, 28, st);
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_TIMER_GET_TIME (16 B: u64 time_nsec @ +0): host-side BAR0 PTIMER read
        // (`subdeviceCtrlCmdTimerGetTime_IMPL` -> `tmrGetCurrentTime_IMPL`), avoiding GSP-RM RPCs.
        0x2080_0401 if params.len() >= 8 => {
            let t = objs::ptimer(g);
            let _ = fw::wr64(params, 0, t);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO: GSP-RM cannot read the CPU's clocks
        0x2080_0406 => {
            if let Some(st) = objs::time_correlation(g, params) {
                wr(top, 28, st);
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_PERF_BOOST (0x2080200a): CPU-RM control (no ROUTE_TO_PHYSICAL flag).
        // OpenRM's `kperfBoostSet_IMPL` translates it to `INTERNAL_PERF_BOOST_SET_2X` (0x20800a9a)
        // on the caller's own (client, subdevice) so GSP-RM tracks per-client boosts independently.
        // Return GSP-RM's status directly rather than falling back to the software no-op stub.
        fw::CMD_PERF_BOOST if m.class == 0x2080 => {
            let req = scratch(fw::LEN_INTERNAL_PERF_BOOST_SET_2X);
            let (flags, duration) = match fw::translate_perf_boost_2x(params, req) {
                Ok(v) => v,
                Err(st) => {
                    wr(top, 28, st);
                    return Some(0);
                }
            };
            let r = g.rm_control(client, object, fw::CMD_INTERNAL_PERF_BOOST_SET_2X, req);
            let st = status(r);
            trace(
                b"control PERF_BOOST -> 0x20800a9a (object, flags, duration, status)\0",
                object,
                flags,
                duration,
                st,
            );
            wr(top, 28, st);
            return Some(0);
        }
        // NV2080_CTRL_CMD_BIOS_GET_INFO: deprecated v1 (`{ count; NvP64 list; }`), converted per
        // stock `CONVERT_TO_V2` (`rmapi_deprecated_control.c:568@580, :553@620`) to a single
        // `BIOS_GET_INFO_V2` (`0x2080_0810`: count, 15 inline `{ index, data }`, 124 bytes).
        // `count > 15` returns `OUT_OF_RANGE`; `count == 0` passes on to V2 without a list.
        0x2080_0802 if m.class == 0x2080 && params.len() >= 16 => {
            let Some(n) = v1_info_list_or_reply(
                top,
                params,
                nested,
                nv_rs_core::rmapi::gpu::BIOS_INFO_MAX_SIZE,
                true,
            ) else {
                return Some(0);
            };
            let v2 = scratch(124);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            let r = if try_get_info_cached(g, m.class, 0x2080_0810, v2) {
                Ok(0)
            } else {
                match g.rm_control_with_copyback(client, object, 0x2080_0810, v2) {
                    Ok((0, true)) => {
                        g.rm_ctrl_cache.store_info(m.class, 0x2080_0810, v2);
                        Ok(0)
                    }
                    Ok((0, false)) => Ok(ST_INVALID_STATE),
                    Ok((st, _)) => Ok(st),
                    Err(e) => Err(e),
                }
            };
            match r {
                Ok(0) => {
                    for i in 0..n {
                        wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                    }
                    wr(top, 28, 0);
                }
                Ok(ST_NOT_SUPPORTED) | Err(_) => return None,
                other => {
                    wr(top, 28, status(other));
                }
            }
            trace(
                b"control BIOS_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                status(r),
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GR_GET_INFO: its list is behind a user pointer (nested); GSP-RM gets GR_GET_INFO_V2
        // (0x20801228: count, inline { index, data }, route info: [`gr_info_v2_layout`]). Under 615 the caller's list
        // is GSP-RM's (63 entries, indices 0x00..=0x3e): one RPC.
        0x2080_1201 if m.class == 0x2080 && params.len() >= 32 && g.gmc() => {
            let n = rd(params, 0) as usize;
            let (max, route, bytes) = gr_info_v2_layout();
            if n > max || nested.len() < n * 8 {
                wr(top, 28, ST_INVALID_ARGUMENT);
                return Some(0);
            }
            let v2 = scratch(bytes);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            fw::copy(&mut v2[route..route + 16], &params[16..32]);
            let default_route = params[16..32].iter().all(|&b| b == 0);
            let r = gr_info_v2_cached(g, client, object, default_route, v2);
            if r == Ok(0) {
                for i in 0..n {
                    wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                }
            }
            wr(top, 28, status(r));
            trace(
                b"control GR_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                status(r),
                0,
            );
            return Some(0);
        }
        // Under 580 GSP-RM, R620 620.73.04 accepts up to 63 entries (indices 0x00..=0x3e); indices <= 0x39 are batched
        // to R580 GSP-RM and R620-only indices 0x3a..=0x3e are answered locally as 0.
        0x2080_1201 if m.class == 0x2080 && params.len() >= 32 => {
            use nv_rs_core::rmapi::r620_translate as r620;
            let n = rd(params, 0) as usize;
            let plan = match r620::gr_info_plan(n, nested) {
                Ok(p) => p,
                Err(st) => {
                    wr(top, 28, st);
                    return Some(0);
                }
            };
            let total_fwd = plan.forwarded_len as usize;
            let mut start = 0usize;
            while start < total_fwd {
                let end = (start + r620::GR_INFO_MAX_580).min(total_fwd);
                let v2 = scratch(r620::SIZE_580_GR_INFO_V2);
                r620::gr_info_encode_batch(&plan, start, end, nested, &params[16..32], v2);
                // Decode only a complete 488-byte reply: `rm_control` returns `Ok(0)` without
                // replacing `v2` on a short copyback, which would decode the zeroed request.
                let r =
                    require_copyback(g.rm_control_with_copyback(client, object, 0x2080_1228, v2));
                if r != Ok(0) {
                    let st = status(r);
                    wr(top, 28, st);
                    trace(
                        b"control GR_GET_INFO (object, count, status)\0",
                        object,
                        n as u32,
                        st,
                        0,
                    );
                    return Some(0);
                }
                r620::gr_info_decode_batch(&plan, start, end, v2, nested);
                start = end;
            }
            r620::gr_info_fill_r620_only(&plan, nested);
            wr(top, 28, 0);
            trace(
                b"control GR_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                0,
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_INFO (0x20800101): embedded user pointer `gpuInfoList`.
        // Translate to inline V2 (`0x20800102`: 564 bytes on 580, 580 on 615, 588 on 620).
        0x2080_0101 if m.class == 0x2080 && params.len() >= 16 => {
            let bytes = gsp_param_size(0x2080_0102);
            let max = bytes.saturating_sub(4) / 8;
            let Some(n) = v1_info_list_or_reply(top, params, nested, max, false) else {
                return Some(0);
            };
            let v2 = scratch(bytes);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            let r = info_v2(g, m.class, client, object, 0x2080_0102, v2);
            if r == Ok(0) {
                for i in 0..n {
                    wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                }
            }
            wr(top, 28, status(r));
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST (0x20800124): embedded user pointer `classList`.
        // Never forward raw userspace pointers to GSP-RM; answer via kernel-side fallback.
        0x2080_0124 => return None,
        0xa06c_0103 if params.len() >= 8 => {
            let written_us = u64::from(rd(params, 0)) | (u64::from(rd(params, 4)) << 32);
            let p = scratch(8);
            fw::copy(p, &params[..8]);
            let reply = g.rm_control_staged(client, object, cmd, p);
            if is_ga10x_ambiguous_staged(reply) {
                node.gpu_nice
                    .invalidate_tsg_timeslice_by_obj(client, object, Some(written_us));
            }
            let st = direct_sched_status(reply)?;
            if st == 0 {
                node.gpu_nice
                    .reconcile_direct_timeslice_write(client, object, written_us);
                crate::rmapi_node::drain_gpu_nice_sync_node(node);
            }
            wr(top, 28, st);
            return Some(0);
        }
        // SET_INTERLEAVE_LEVEL of a group or channel:
        // - Under 580.178.04 / 615.71.09 (`interleave_table_requires_nice == true`), stock CPU-RM sends the control
        //   to GSP-RM first and returns `NV_ERR_NOT_SUPPORTED` for any non-OK RPC status
        //   (`NV_CHECK_OR_RETURN(LEVEL_INFO, status == NV_OK, NV_ERR_NOT_SUPPORTED)` in
        //   `kchangrpapiCtrlCmdSetInterleaveLevel_IMPL` / `kchannelCtrlCmdSetInterleaveLevel_IMPL`), so GSP-RM's
        //   `INVALID_ARGUMENT` for `level > 2` reaches the caller as `NOT_SUPPORTED`.
        // - Under 620.73.04+ (`interleave_table_requires_nice == false`), CPU-RM calls
        //   `kfifoValidateInterleaveLevelAccess_IMPL` (`kernel_fifo.c:4408-4449`) before the RPC — returning
        //   `NV_ERR_INVALID_ARGUMENT` for `level > 2` and `NV_ERR_INSUFFICIENT_PERMISSIONS` for `HIGH` without
        //   `RS_ACCESS_NICE` — and propagates the RPC status directly via `NV_CHECK_OK_OR_RETURN(LEVEL_INFO, status)`.
        0xa06c_0107 | 0xa06f_0109 if params.len() >= 4 => {
            let req_level = rd(params, 0);
            let table_nice = nv_rs_core::gpu_nice::interleave_table_requires_nice(cmd);
            if req_level > 2 {
                wr(
                    top,
                    28,
                    nv_rs_core::gpu_nice::interleave_invalid_level_status(table_nice).0,
                );
                return Some(0);
            }
            let can_unpriv_high = crate::rmapi_node::on_can_unpriv_high_interleave(&node.gpu_nice);
            let eff_level = crate::rmapi_node::on_interleave_request(
                &mut node.gpu_nice,
                client,
                object,
                req_level,
                has_nice_cap,
            )
            .unwrap_or(req_level);
            if !nv_rs_core::gpu_nice::interleave_level_permitted(
                table_nice,
                req_level,
                eff_level,
                has_nice_cap,
                can_unpriv_high,
            ) {
                wr(top, 28, ST_INSUFFICIENT_PERMISSIONS);
                return Some(0);
            }
            let p = scratch(4);
            wr(p, 0, eff_level);
            let eff_lvl = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(eff_level);
            let r = g.rm_control_staged(client, object, cmd, p);
            if r == Ok(0) {
                if let Some(lvl) = eff_lvl {
                    node.gpu_nice
                        .reconcile_direct_interleave_write(client, object, lvl);
                }
                crate::rmapi_node::drain_gpu_nice_sync_node(node);
                wr(top, 28, 0);
            } else {
                if is_ga10x_ambiguous_staged(r) {
                    node.gpu_nice.invalidate_tsg_by_obj(client, object, eff_lvl);
                }
                wr(top, 28, interleave_staged_error_status(table_nice, r));
            }
            return Some(0);
        }
        0x2080_1210 if params.len() >= 32 => {
            let flags = rd(params, 0);
            let h_channel = rd(params, 4);
            let gfxp_mode = rd(params, 8);
            let cilp_mode = rd(params, 12);
            let p = scratch(32);
            fw::copy(p, &params[..32]);
            let reply = g.rm_control_staged(client, object, cmd, p);
            if is_ga10x_ambiguous_staged(reply) {
                use nv_rs_core::gpu_nice::ChannelModeWriteResult;
                let gfx_res = ((flags & 2) != 0).then_some(ChannelModeWriteResult::Unknown);
                let compute_res = ((flags & 1) != 0).then_some(ChannelModeWriteResult::Unknown);
                node.gpu_nice.record_channel_preempt_result(
                    client,
                    h_channel,
                    gfx_res,
                    compute_res,
                );
            }
            let st = direct_sched_status(reply)?;
            if st == 0 {
                fw::copy(&mut params[..32], p);
                let (obs_gfx, obs_compute) = nv_rs_core::gpu_nice::direct_ctxsw_preempt_observation(
                    flags, gfxp_mode, cilp_mode,
                );
                node.gpu_nice.observe_channel_preempt_ioctl(
                    client,
                    h_channel,
                    obs_gfx,
                    obs_compute,
                );
            }
            wr(top, 28, st);
            return Some(0);
        }
        _ => {}
    }
    let abi = if g.gmc() {
        nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R620
    } else {
        nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R580
    };
    // A flat block would carry the caller's NvP64 into GSP-RM as a GSP-side pointer.
    if !nv_rs_core::gpu::gsp_pointer_controls::ga10x_route_forwards_flat(cmd, nested.is_empty())
        || nv_rs_core::gpu::gsp_pointer_controls::holds_user_pointer(abi, cmd)
    {
        trace(
            b"control with user pointers: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None; // other controls with user pointers: nvdriver's own
    }
    // the R620 translations target 580 GSP-RM; 615 GSP-RM takes the 615 interface's own sizes
    if !g.gmc() {
        if nv_rs_core::rmapi::r620_translate::is_unsupported_r620_control_on_580(cmd, params.len())
        {
            wr(top, 28, ST_NOT_SUPPORTED);
            return Some(0);
        }
        if let Some(target_len) =
            nv_rs_core::rmapi::r620_translate::target_580_size(cmd, params.len())
        {
            return forward_r620_resized_gsp(g, client, object, cmd, target_len, top, params);
        }
    }
    if cmd == 0x2080_121b
        && m.class == 0x2080
        && tail_route_is_default(params, 20)
        && g.gr_sm_order_cached
        && params.len() == g.gr_sm_order_len as usize
    {
        fw::copy(params, &g.gr_sm_order_buf[..params.len()]);
        wr(top, 28, 0);
        return Some(0);
    }
    if cmd == 0x2080_019f && m.class == 0x2080 && skyline_cache_get(m.gpu, params) {
        wr(top, 28, 0);
        return Some(0);
    }
    if g.rm_ctrl_cache.try_get(m.class, cmd, params) {
        wr(top, 28, 0);
        return Some(0);
    }
    if try_get_info_cached(g, m.class, cmd, params) {
        if cmd == 0x2080_1303 && params.len() >= 4 {
            if let Err(st) = patch_fb_info_v2_heap(g, node, m.gpu, params) {
                wr(top, 28, st);
                return Some(0);
            }
        }
        wr(top, 28, 0);
        return Some(0);
    }
    if m.class == 0x9096
        && matches!(
            cmd,
            0x9096_0101 | 0x9096_0102 | 0x9096_0104 | 0x9096_0105
        )
    {
        g.rm_ctrl_cache.invalidate_keyed(0x9096_0107);
        if !table()[m_slot].zbc_mutated {
            table()[m_slot].zbc_mutated = true;
            if !root_inc_zbc_mutated(m.gpu, client) {
                g.zbc_mutated = true;
            }
        }
    }
    let cache_key_before = g.rm_ctrl_cache.pre_key(m.class, cmd, params);
    let mut r = g.rm_control_with_copyback_staged(client, object, cmd, params);
    let mut remapped_policy_idx = None;
    if matches!(r, Ok((ST_NOT_SUPPORTED, _))) {
        if let Some((retry, eff_idx)) =
            try_remap_pmgr_legacy_policy(g, m.class, client, object, cmd, params)
        {
            // An unsent retry (`published == false`) must not replace GSP-RM's NOT_SUPPORTED.
            if !matches!(retry, Err((_, false))) {
                r = retry;
                remapped_policy_idx = Some(eff_idx);
            }
        }
    }
    // Remove artificial GeForce 8-session concurrent NVENC limit (`0x2080_8163`, kind 0) when
    // GSP-RM rejects session 9+ with `0x69`, preserving staged fallback for all other outcomes.
    // On `0x69`, GSP-RM does not copy the 4-byte input param back (`copied == false`), so return
    // `NV_OK` directly rather than passing `(0, false)` into `route_control_copyback`.
    if matches!(r, Ok((0x69, _)))
        && try_unlock_nvenc_acquire(g, m.class, client, object, cmd, params)
    {
        trace(
            b"control -> GSP-RM (object, command, size, status)\0",
            object,
            cmd,
            params.len() as u32,
            0,
        );
        wr(top, 28, 0);
        return Some(0);
    }
    trace(
        b"control -> GSP-RM (object, command, size, status)\0",
        object,
        cmd,
        params.len() as u32,
        err(r.map(|(st, _)| st).map_err(|(e, _)| e)),
    );
    if cmd == 0x2080_e61e && m.class == 0x2080 && matches!(r, Ok((0, _))) {
        let from_remap = remapped_policy_idx.is_some();
        let eff_idx =
            remapped_policy_idx.unwrap_or_else(|| params.first().copied().unwrap_or(0xff));
        sync_hwmon_after_power_limit_set(node, m.gpu, g, client, object, eff_idx, from_remap);
        if matches!(r, Ok((0, false))) {
            wr(top, 28, 0);
            return Some(0);
        }
    }
    // The info lists whose entries are completed below require a reply so the request's data fields
    // cannot be returned as GSP-RM's answer (as `info_v2`).
    if matches!(r, Ok((0, false))) && matches!(cmd, 0x2080_1823 | 0x2080_0102) {
        reconcile_cuda_limit(cuda_limit_rollback, r);
        wr(top, 28, ST_INVALID_STATE);
        return Some(0);
    }
    // Hardware PMGR power policy/monitor controls (0x2080_a610..=0x2080_a61f, excluding
    // 0x2080_a613 which can use CPU-RM's recorded live-power responder) must never fall back
    // from GSP-RM's NOT_SUPPORTED to CPU-RM's hardcoded GV100 300 W defaults.
    if matches!(r, Ok((ST_NOT_SUPPORTED, _)))
        && (0x2080_a610..=0x2080_a61f).contains(&cmd)
        && cmd != 0x2080_a613
    {
        reconcile_cuda_limit(cuda_limit_rollback, r);
        wr(top, 28, ST_NOT_SUPPORTED);
        return Some(0);
    }
    let copied_back = match fw::route_control_copyback(r, params.len()) {
        Some(Ok(copied)) => copied,
        Some(Err(st)) => {
            if matches!(r, Err(_)) || matches!(r, Ok((st, _)) if st == ST_TIMEOUT) {
                invalidate_cache_for_control(&mut g.rm_ctrl_cache, m.class, cmd);
            }
            reconcile_cuda_limit(cuda_limit_rollback, r);
            wr(top, 28, st);
            return Some(0);
        }
        None => {
            reconcile_cuda_limit(cuda_limit_rollback, r);
            return None;
        }
    };
    if cmd == 0x2080_0130 && m.class == 0x2080 {
        sync_compute_mode_rules(g, params);
    } else {
        invalidate_cache_for_control(&mut g.rm_ctrl_cache, m.class, cmd);
    }
    // the hwmon parsers read 580.178.04 reply layouts (0x2080a613 grew from 16916 to 79936 bytes in 615): in 615
    // mode the replies go to the caller untouched and nothing is mirrored into hwmon
    let mirror_hwmon = copied_back && !g.gmc();
    if cmd == 0x2080_0170 || cmd == 0x2080_2a0a {
        // answers NVIDIA's kernel side shapes from GSP-RM's (the engines it exposes, CE roles)
        objs::kernel_view(g, cmd, params);
    } else if cmd == 0x2080_1303 && params.len() >= 4 {
        // NV2080_CTRL_CMD_FB_GET_INFO_V2: client VRAM lives in the kernel-side heap
        // (`subdeviceCtrlCmdFbGetInfoV2_IMPL` 0x273ea0 / 0x274748), so HEAP_SIZE (0x09),
        // LARGEST_FREE_REGION_SIZE_KB (0x12), and HEAP_FREE (0x16) must come from
        // `Node`'s VRAM allocator.
        if let Err(st) = patch_fb_info_v2_heap(g, node, m.gpu, params) {
            wr(top, 28, st);
            return Some(0);
        }
    } else if cmd == 0x0080_1307 && params.len() >= 3 {
        patch_fb_caps_gsp(params);
    } else if mirror_hwmon
        && matches!(
            cmd,
            0x2080_0513 | 0x2080_8546 | 0x2080_9004 | 0x2080_a097 | 0x2080_a613 | 0x2080_a61f
        )
    {
        sync_hwmon_from_gsp_reply(node, m.gpu, cmd, params);
    }
    // Zero-extra-RPC hwmon mirroring: forward any telemetry reply already fetched by NVML
    // (only when GSP-RM actually copied reply bytes back into `params`).
    if mirror_hwmon {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        if cmd == ht::CMD_THERMAL_CHANNEL_GET_INFO {
            if let Some(ch) = ht::parse_thermal_channel_info(params) {
                g.record_hwmon_therm_ch(ch);
            }
        } else if cmd == ht::CMD_VOLT_RAILS_GET_INFO {
            if let Some((mask, idx)) = ht::parse_volt_rails_info(params) {
                g.record_hwmon_volt_rail(mask, idx);
            }
        }
        let mut sample = ht::HwmonSample::default();
        if ht::mirror_control_reply_with_volt(
            cmd,
            params,
            g.primary_hwmon_therm_ch(),
            g.primary_hwmon_volt_rail(),
            &mut sample,
        ) {
            #[cfg(not(test))]
            unsafe {
                nv_rs_hwmon_update_sample(m.gpu, &sample);
            }
            let _ = (m.gpu, sample);
        }
    }
    if copied_back {
        answer_cpu_rm_entries(g, cmd, params);
        if cmd != 0x2080_1228 || tail_route_is_default(params, 20) {
            g.rm_ctrl_cache.store_info(m.class, cmd, params);
        }
        g.rm_ctrl_cache
            .store(m.class, cmd, cache_key_before, params);
        if cmd == 0x2080_019f && m.class == 0x2080 {
            skyline_cache_put(m.gpu, params);
        }
        if cmd == 0x2080_121b
            && m.class == 0x2080
            && tail_route_is_default(params, 20)
            && params.len() <= g.gr_sm_order_buf.len()
        {
            g.gr_sm_order_len = params.len() as u16;
            fw::copy(&mut g.gr_sm_order_buf[..params.len()], params);
            g.gr_sm_order_cached = true;
        }
        if cmd == 0x906f_0101 && is_gsp_channel_class(m.class) && params.len() >= 16 {
            let h_obj = rd(params, 0);
            if let Some(c_slot) = find_slot(client, h_obj) {
                let child = table()[c_slot];
                let eid = rd(params, 12);
                if child.class != 0x9072 && rd(params, 4) == (child.class & 0xffff) && eid != 0 {
                    table()[c_slot].engine_id = eid;
                    let parent_engine = objs::channel_engine(g, client, object).unwrap_or(0);
                    if parent_engine != 0 {
                        descendant_engine_cache_put(
                            m.gpu,
                            child.class,
                            parent_engine,
                            child.descendant_alloc_key,
                            eid,
                        );
                    }
                }
            }
        }
    }
    wr(top, 28, 0);
    Some(0)
}

/// Translates R620-sized RM controls accepted by `validate()` into R580 parameter layouts
/// inside `g.scratch` before forwarding them to R580 GSP-RM (`ga10x_gsp=1`), then expands
/// the reply back into the caller's R620 buffer.
#[inline(never)]
fn forward_r620_resized_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    target_len: usize,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<i32> {
    use nv_rs_core::rmapi::r620_translate as r620;
    if cmd == r620::CMD_GPU_GET_INFO_V2 {
        let plan = match r620::gpu_info_v2_plan(params) {
            Ok(p) => p,
            Err(st) => {
                wr(top, 28, st);
                return Some(0);
            }
        };
        let total_fwd = plan.forwarded_len as usize;
        let mut start = 0usize;
        while start < total_fwd {
            let end = (start + r620::GPU_INFO_V2_MAX_580).min(total_fwd);
            let r = g.rm_control_in_scratch(client, object, cmd, target_len, |v580| {
                r620::gpu_info_v2_encode_batch(&plan, start, end, params, v580);
                Ok(())
            });
            trace(
                b"control -> GSP-RM R620->580 (object, command, size, status)\0",
                object,
                cmd,
                target_len as u32,
                err(r.map(|(st, _)| st).map_err(|(e, _)| e)),
            );
            let reply = r.map_err(|(e, published)| (e, published || start != 0));
            match fw::route_control_reply(reply)? {
                Ok(v580) => {
                    r620::gpu_info_v2_decode_batch(&plan, start, end, v580, params);
                }
                Err(st) => {
                    wr(top, 28, st);
                    return Some(0);
                }
            }
            start = end;
        }
        r620::gpu_info_v2_fill_r620_only(&plan, params);
        answer_cpu_rm_entries(g, cmd, params);
        wr(top, 28, 0);
        return Some(0);
    }

    let r = g.rm_control_in_scratch(client, object, cmd, target_len, |v580| {
        r620::encode_single_req(cmd, params, v580)
    });
    trace(
        b"control -> GSP-RM R620->580 (object, command, size, status)\0",
        object,
        cmd,
        target_len as u32,
        err(r.map(|(st, _)| st).map_err(|(e, _)| e)),
    );
    let st = match fw::route_control_reply(r) {
        Some(Ok(v580)) => match r620::decode_single_reply(cmd, v580, params) {
            Ok(()) => 0,
            Err(st) => st,
        },
        Some(Err(st)) => st,
        None => {
            // Only fall back to native handlers that explicitly understand R620 buffer layouts.
            if matches!(
                cmd,
                r620::CMD_GPU_GET_NAME_STRING | r620::CMD_GR_GET_GLOBAL_SM_ORDER
            ) {
                return None;
            }
            ST_NOT_SUPPORTED
        }
    };
    wr(top, 28, st);
    Some(0)
}

/// Translates `NV2080_CTRL_CMD_CE_GET_CAPS_V2` (`0x2080_2a03`, 8 B: `ceEngineType` at `+0`,
/// `capsTbl[4]` at `+4`) via GSP-RM `0x2080_2a0a` (`CE_GET_ALL_CAPS`, 136 B) + `objs::kernel_view`.
/// Verified against 580.178.04 `_nv057482rm`/`_nv057483rm`: COPY0..COPY9 (`9..19`) check the
/// `present` bitmask at `+0x80`; absent or out-of-range engines zero `capsTbl` and return `ST_NOT_SUPPORTED`.
#[inline(never)]
fn ce_get_caps_v2_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<i32> {
    let eng = rd(params, 0);
    let caps_end = params.len().min(8);
    if !(9..19).contains(&eng) {
        for b in &mut params[4..caps_end] {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        wr(top, 28, ST_NOT_SUPPORTED);
        return Some(0);
    }
    let idx = (eng - 9) as usize;
    let all = scratch(0x88);
    if !g.rm_ctrl_cache.try_get(0x2080, 0x2080_2a0a, all) {
        let r = require_copyback(g.rm_control_with_copyback(client, object, 0x2080_2a0a, all));
        if r != Ok(0) {
            wr(top, 28, status(r));
            return Some(0);
        }
        objs::kernel_view(g, 0x2080_2a0a, all);
        g.rm_ctrl_cache.store(0x2080, 0x2080_2a0a, None, all);
    }
    let present = u64::from(rd(all, 0x80)) | (u64::from(rd(all, 0x84)) << 32);
    if present & (1u64 << idx) == 0 {
        for b in &mut params[4..caps_end] {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        wr(top, 28, ST_NOT_SUPPORTED);
        return Some(0);
    }
    params[4] = all[2 * idx];
    params[5] = all[2 * idx + 1];
    for b in &mut params[6..caps_end] {
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    wr(top, 28, 0);
    trace(
        b"control CE_GET_CAPS_V2 via 2a0a (eng, cap0, cap1)\0",
        eng,
        u32::from(params[4]),
        u32::from(params[5]),
        0,
    );
    Some(0)
}

/// Translates deprecated v1 `NV2080_CTRL_CMD_FB_GET_INFO` (`0x2080_1301`, 16 B + nested
/// `{ index, data }[count]`) through GSP-RM `0x2080_1303` (`FB_GET_INFO_V2`, 1028 B) and
/// applies `patch_fb_info_v2_heap` for client-side VRAM accounting.
/// Validates a v1 `{ count, listPtr }` header via [`v1_info_list_count`] /
/// [`v1_info_list_nonzero_count`], writing the RM error status to `top` on failure.
#[inline(never)]
fn v1_info_list_or_reply(
    top: &mut [u8],
    params: &[u8],
    nested: &[u8],
    max: usize,
    allow_zero: bool,
) -> Option<usize> {
    let res = if allow_zero {
        nv_rs_core::rmapi::gpu::v1_info_list_count(params, nested, max)
    } else {
        nv_rs_core::rmapi::gpu::v1_info_list_nonzero_count(params, nested, max)
    };
    match res {
        Ok(n) => Some(n),
        Err(st) => {
            wr(top, 28, st.0);
            None
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fb_get_info_v1_gsp(
    g: &mut Ga10xGpu,
    node: &mut Node,
    gpu_id: u32,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let Some(n) = v1_info_list_or_reply(
        top,
        params,
        nested,
        nv_rs_core::rmapi::gpu::FB_INFO_MAX_LIST_SIZE,
        false,
    ) else {
        return Some(0);
    };
    let v2 = scratch(1028);
    wr(v2, 0, n as u32);
    for i in 0..n {
        let idx = rd(nested, i * 8);
        wr(v2, 4 + i * 8, idx);
    }
    if !try_get_info_cached(g, 0x2080, 0x2080_1303, v2) {
        match g.rm_control_with_copyback(client, object, 0x2080_1303, v2) {
            Ok((0, true)) => {
                g.rm_ctrl_cache.store_info(0x2080, 0x2080_1303, v2);
            }
            Ok((0, false)) => {
                wr(top, 28, ST_INVALID_STATE);
                return Some(0);
            }
            _ => return None,
        }
    }
    if let Err(st) = patch_fb_info_v2_heap(g, node, gpu_id, v2) {
        wr(top, 28, st);
        return Some(0);
    }
    for i in 0..n {
        wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
    }
    wr(top, 28, 0);
    trace(
        b"control FB_GET_INFO v1->v2 (object, count, status)\0",
        object,
        n as u32,
        0,
        0,
    );
    Some(0)
}

/// Translates v1 `NV0080_CTRL_CMD_GPU_GET_CLASSLIST` (`0x0080_0201`, 16 B + nested `u32[]`)
/// through `0x0080_0292` (`GET_CLASSLIST_V2`, 804 B inline; [`class_list_v2`]: the CPU-RM's answer or GSP-RM's).
#[inline(never)]
fn class_list_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    let v2 = scratch(804);
    let r = class_list_v2(g, client, object, v2);
    if r != Ok(0) {
        return None;
    }
    let total = (rd(v2, 0) as usize).min(200);
    let list_ptr = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
    if list_ptr == 0 {
        wr(params, 0, total as u32);
        wr(top, 28, 0);
    } else {
        let cap = rd(params, 0) as usize;
        let max_n = cap.min(nested.len() / 4);
        let copy_n = total.min(max_n);
        for i in 0..copy_n {
            wr(nested, i * 4, rd(v2, 4 + i * 4));
        }
        if total > max_n {
            wr(top, 28, ST_INVALID_PARAM_STRUCT);
        } else {
            wr(params, 0, total as u32);
            wr(top, 28, 0);
        }
    }
    trace(
        b"control GET_CLASSLIST v1->v2 (object, count, has_list)\0",
        object,
        total as u32,
        u32::from(list_ptr != 0),
        0,
    );
    Some(0)
}

/// Patches `NV0080_CTRL_FB_CAPS` (`0x0080_1301` / `0x0080_1307`, 3 B) to match stock 580.196.07
/// host `memmgrGetDeviceCaps` (`nv-kernel.o_binary` `0x2570d0` / `0x257197..0x2571a0`):
/// GSP-RM does not own the host PMA scrubber (`PDB_PROP_MEMMGR_SCRUB_ON_FREE_ENABLED` at
/// `MemoryManager + 0x470`, enabled by default on GP100+/TU102+/GA102+), so its `0x0080_1307`
/// reply omits `capsTbl[2] & 0x02` (`NV0080_CTRL_FB_CAPS_VIDMEM_ALLOCS_ARE_CLEARED`).
/// Without that bit, `libnvidia-eglcore.so` falls back to a legacy userspace `NV902D`
/// `A8R8G8B8` solid-fill scrub inside `vkAllocateMemory` on 32-bit block-linear allocations,
/// which triggers `Xid 13: 2D KIND Violation` on dedicated `VK_FORMAT_D24_UNORM_S8_UINT`
/// (`NV_MMU_PTE_KIND_S8Z24 = 0x03`).
fn patch_fb_caps_gsp(caps: &mut [u8]) {
    if caps.len() >= 3 {
        caps[2] |= 0x02;
    }
}

/// Translates v1 `NV0080_CTRL_CMD_{GR,FB,FIFO,HOST}_GET_CAPS` (`0x0080_1102`, `0x0080_1301`,
/// `0x0080_1701`, `0x0080_1b01`, 16 B + nested `u8[capsTblSize]`) through their inline GSP-RM
/// V2 counterparts (`0x0080_1109` 48 B, `0x0080_1307` 3 B, `0x0080_1713` 2 B, `0x0080_1b02` 12 B).
#[inline(never)]
fn dev_get_caps_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let (v2_cmd, v2_len, tbl_len) = match cmd {
        0x0080_1102 => (0x0080_1109u32, 48usize, 23usize),
        0x0080_1301 => (0x0080_1307u32, 3usize, 3usize),
        0x0080_1701 => (0x0080_1713u32, 2usize, 2usize),
        0x0080_1b01 => (0x0080_1b02u32, 12usize, 8usize),
        _ => return None,
    };
    let req_len = rd(params, 0) as usize;
    let ptr = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
    if ptr == 0 || req_len == 0 || nested.len() < req_len {
        wr(top, 28, ST_INVALID_ARGUMENT);
        return Some(0);
    }
    let v2 = scratch(v2_len);
    let hit = g.rm_ctrl_cache.try_get(0x0080, v2_cmd, v2)
        || (cmd == 0x0080_1102 && g.rm_ctrl_cache.try_get(0x2080, 0x2080_1227, v2));
    if !hit {
        let pre_dev = g.rm_ctrl_cache.pre_key(0x0080, v2_cmd, v2);
        let mut r = require_copyback(g.rm_control_with_copyback(client, object, v2_cmd, v2));
        let mut used_sub = false;
        let mut pre_sub = None;
        if cmd == 0x0080_1102 && r == Ok(ST_NOT_SUPPORTED) {
            fw::zero(v2);
            pre_sub = g.rm_ctrl_cache.pre_key(0x2080, 0x2080_1227, v2);
            let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
            r = require_copyback(g.rm_control_with_copyback(ic, is, 0x2080_1227, v2));
            used_sub = true;
        }
        trace(
            b"control GET_CAPS v1->v2 (v1, v2, req_len, status)\0",
            cmd,
            if used_sub { 0x2080_1227 } else { v2_cmd },
            req_len as u32,
            err(r),
        );
        if r != Ok(0) {
            wr(top, 28, status(r));
            return Some(0);
        }
        if cmd == 0x0080_1301 {
            patch_fb_caps_gsp(v2);
        }
        if used_sub {
            g.rm_ctrl_cache.store(0x2080, 0x2080_1227, pre_sub, v2);
        } else {
            g.rm_ctrl_cache.store(0x0080, v2_cmd, pre_dev, v2);
        }
    }
    fw::zero(&mut nested[..req_len]);
    let copy_n = req_len.min(tbl_len);
    fw::copy(&mut nested[..copy_n], &v2[..copy_n]);
    wr(top, 28, 0);
    Some(0)
}

/// Translates v1 `NV0080_CTRL_CMD_GR_GET_INFO` (`0x0080_1104`, 16 B + nested `{index, data}[n]`)
/// through GSP-RM `0x2080_1228` (`NV2080_CTRL_CMD_GR_GET_INFO_V2`, [`gr_info_v2_layout`]).
#[inline(never)]
fn dev_gr_get_info_v1_gsp(
    g: &mut Ga10xGpu,
    sub_client: u32,
    sub_object: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let n = rd(params, 0) as usize;
    let (max, _, bytes) = gr_info_v2_layout();
    if n == 0 || n > max || nested.len() < n * 8 {
        wr(top, 28, ST_INVALID_ARGUMENT);
        return Some(0);
    }
    let v2 = scratch(bytes);
    wr(v2, 0, n as u32);
    for i in 0..n {
        wr(v2, 4 + i * 8, rd(nested, i * 8));
    }
    let r = gr_info_v2_cached(g, sub_client, sub_object, true, v2);
    if r == Ok(0) {
        for i in 0..n {
            wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
        }
    }
    wr(top, 28, status(r));
    trace(
        b"control DEV_GR_GET_INFO v1->v2 (sub, count, status)\0",
        sub_object,
        n as u32,
        status(r),
        0,
    );
    Some(0)
}

/// Translates v1 `NV2080_CTRL_CMD_GPU_GET_ENGINES` (`0x2080_0123`, 16 B + optional `u32[n]`)
/// through GSP-RM `0x2080_0170` (`GPU_GET_ENGINES_V2`, 340 B) + `objs::kernel_view`.
#[inline(never)]
fn gpu_get_engines_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    let v2 = scratch(340);
    let r = gpu_engines_v2_cached(g, client, object, v2);
    if r != Ok(0) {
        wr(top, 28, status(r));
        return Some(0);
    }
    let total = (rd(v2, 0) as usize).min(84);
    let ptr = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
    if ptr == 0 {
        wr(params, 0, total as u32);
        wr(top, 28, 0);
    } else {
        let cap = rd(params, 0) as usize;
        let max_n = cap.min(nested.len() / 4);
        let copy_n = total.min(max_n);
        for i in 0..copy_n {
            wr(nested, i * 4, rd(v2, 4 + i * 4));
        }
        wr(params, 0, copy_n as u32);
        wr(top, 28, if total > max_n { 0x3a } else { 0 });
    }
    trace(
        b"control GPU_GET_ENGINES v1->v2 (object, count, has_list)\0",
        object,
        total as u32,
        u32::from(ptr != 0),
        0,
    );
    Some(0)
}

/// Translates v1 `NV2080_CTRL_CMD_BUS_GET_INFO` (`0x2080_1802`, 16 B + nested `{index, data}[n]`)
/// through GSP-RM `0x2080_1823` (`NV2080_CTRL_CMD_BUS_GET_INFO_V2`, 420 B).
#[inline(never)]
fn bus_get_info_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let Some(n) = v1_info_list_or_reply(
        top,
        params,
        nested,
        nv_rs_core::rmapi::gpu::BUS_INFO_MAX_LIST_SIZE,
        false,
    ) else {
        return Some(0);
    };
    let v2 = scratch(420);
    wr(v2, 0, n as u32);
    for i in 0..n {
        wr(v2, 4 + i * 8, rd(nested, i * 8));
    }
    let r = info_v2(g, 0x2080, client, object, 0x2080_1823, v2);
    if matches!(r, Err(_) | Ok(ST_NOT_SUPPORTED)) {
        return None;
    }
    if r == Ok(0) {
        for i in 0..n {
            wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
        }
    }
    wr(top, 28, status(r));
    trace(
        b"control BUS_GET_INFO v1->v2 (object, count, status)\0",
        object,
        n as u32,
        status(r),
        0,
    );
    Some(0)
}

/// A global TGID in the calling task's PID namespace; 0 when it cannot see it.
fn ns_pid(pid: u32) -> u32 {
    use nv_rs_core::rmapi::memory::OsMemory;
    crate::rmapi_node::memory_os::KernelOs.caller_ns_pid(pid)
}

/// `NV2080_CTRL_CMD_GPU_GET_PIDS`: the processes whose clients hold the asked object on this GPU
/// (`gpuGetProcWithObject_IMPL`). The mirrors are the objects user clients have on it: a subdevice for
/// `NV20_SUBDEVICE_0`, else an object of the asked class under one of the GPU's channels (a `ChannelDescendant`).
#[inline(never)]
fn get_pids(node: &Node, gpu: u32, params: &mut [u8]) -> u32 {
    let query = match pi::pid_query(params) {
        Ok(q) => q,
        Err(st) => return st.0,
    };
    let mut count = 0;
    let mirrors = table();
    for m in mirrors.iter() {
        if !m.used || m.gpu != gpu {
            continue;
        }
        let holds = match query {
            pi::PidQuery::Subdevice => m.class == 0x2080,
            pi::PidQuery::ChannelObject(class) => {
                m.class == class
                    && mirrors.iter().any(|p| {
                        p.used
                            && p.client == m.client
                            && p.object == m.parent
                            && is_gsp_channel_class(p.class)
                    })
            }
            pi::PidQuery::MpsCompute => {
                m.class == 0x2080
                    && node.classes.entries().any(|e| {
                        e.client == m.client
                            && e.kind == nv_rs_core::rmapi::gpu::Kind::MpsCompute
                    })
            }
            pi::PidQuery::Nothing => false,
        };
        if holds {
            // The caller's PID namespace view, as on the native path (node.rs).
            let pid = ns_pid(node.server.client_pid(m.client).unwrap_or(0));
            count = pi::pids_add(params, count, pid);
            if count == pi::GET_PIDS_MAX {
                break;
            }
        }
    }
    pi::pids_finish(params, count);
    0
}

/// `NV2080_CTRL_CMD_GPU_GET_PID_INFO`: the video memory the clients of the asked processes hold on this GPU
/// (`gpuFindClientInfoWithPidIterator_IMPL`, `_gpuCollectMemInfo`), from `Node`'s memory objects.
#[inline(never)]
fn get_pid_info(node: &mut Node, gpu: u32, params: &mut [u8]) -> u32 {
    let count = match pi::pid_info_begin(params) {
        Ok(n) => n,
        Err(st) => return st.0,
    };
    let server = &node.server;
    let r = node
        .classes
        .memory
        .video_usage(gpu, |client, bytes, share| {
            let pid = ns_pid(server.client_pid(client).unwrap_or(0));
            pi::pid_info_add(params, count, pid, bytes, share);
        });
    match r {
        Ok(()) => 0,
        Err(st) => st.0,
    }
}

/// Mirrors live GSP-RM thermal, power, clock, utilization, and limit replies into `GpuFacts`
/// and Linux `/sys/class/hwmon` without issuing extra RPCs. Publishes ONLY the fields decoded
/// from the current reply via a field-masked `HwmonSample` so partial replies (such as clocks)
/// never republish stale cached fields or touch unrelated hwmon sensors.
#[inline(never)]
fn sync_hwmon_from_gsp_reply(node: &mut Node, gpu_id: u32, cmd: u32, params: &[u8]) {
    use nv_rs_core::gpu::hwmon_telemetry as ht;
    use nv_rs_core::rmapi::nvml_ctrl;
    let mut sample = ht::HwmonSample::default();
    match cmd {
        0x2080_a61f => {
            if let Some(mw) = nvml_ctrl::parse_pmgr_pwr_limit_mw(params) {
                sample.power_cap_uw = u64::from(mw) * 1000;
                sample.valid_mask |= ht::VALID_POWER_CAP;
            }
        }
        0x2080_8546 => {
            if let Some((ev, temp_c)) = nvml_ctrl::parse_thermal_event_temp_c(params) {
                match ev {
                    0x0d => {
                        sample.temp_max_mc = (temp_c as i32).saturating_mul(1000);
                        sample.valid_mask |= ht::VALID_TEMP_MAX;
                    }
                    0x16 => {
                        sample.temp_crit_mc = (temp_c as i32).saturating_mul(1000);
                        sample.valid_mask |= ht::VALID_TEMP_CRIT;
                    }
                    _ => {}
                }
            }
        }
        0x2080_0513 => {
            if let Some(c) = nvml_ctrl::parse_thermal_system_execute_v2_temp_c(params) {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.temp_celsius = c as i32;
                }
                if (1..=150).contains(&c) {
                    sample.temp_mc = (c as i32) * 1000;
                    sample.valid_mask |= ht::VALID_TEMP;
                }
            }
        }
        0x2080_a613 => {
            if let Some(mw) = nvml_ctrl::parse_pmgr_pwr_monitor_mw(params) {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_power_mw = mw;
                }
                if mw > 0 {
                    sample.power_uw = u64::from(mw) * 1000;
                    sample.valid_mask |= ht::VALID_POWER;
                }
            }
        }
        0x2080_9004 => {
            let (gpc, mclk) = nvml_ctrl::parse_clk_info_v2_khz(params);
            if let Some(khz) = gpc {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_gpc_khz = khz;
                }
                if khz >= 1000 {
                    sample.gpc_mhz = khz / 1000;
                    sample.valid_mask |= ht::VALID_GPC_CLK;
                }
            }
            if let Some(khz) = mclk {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_mclk_khz = khz;
                    f.live_mclk_observed = true;
                }
                if khz >= 1000 {
                    sample.mem_mhz = khz / 1000;
                    sample.valid_mask |= ht::VALID_MEM_CLK;
                }
            }
        }
        0x2080_a097 => {
            let (gpu_pct, mem_pct) = nvml_ctrl::parse_perf_util_v2_pct(params);
            if let Some(pct) = gpu_pct {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_gpu_util_pct = pct;
                }
                sample.gpu_util_pct = pct.min(100);
                sample.valid_mask |= ht::VALID_GPU_UTIL;
            }
            if let Some(pct) = mem_pct {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_mem_util_pct = pct;
                }
                sample.mem_util_pct = pct.min(100);
                sample.valid_mask |= ht::VALID_MEM_UTIL;
            }
        }
        _ => {}
    }
    if sample.valid_mask != 0 {
        #[cfg(not(test))]
        unsafe {
            nv_rs_hwmon_update_sample(gpu_id, &sample);
        }
        let _ = (gpu_id, sample);
    }
}

/// Overrides client-VRAM indices (`RAM_SIZE` 0x07 and `TOTAL_RAM_SIZE` 0x08 when capped,
/// `HEAP_SIZE` 0x09, `LARGEST_FREE_REGION_SIZE_KB` 0x12, `HEAP_FREE` 0x16) in a `0x2080_1303`
/// (`NV2080_CTRL_CMD_FB_GET_INFO_V2`) reply using the kernel-side client heap
/// `[client_base, client_last]`, effective `vram_limit_bytes`, and `Node`'s live video-memory accounting.
#[inline(never)]
fn patch_fb_info_v2_heap(
    g: &Ga10xGpu,
    node: &mut Node,
    gpu_id: u32,
    params: &mut [u8],
) -> Result<(), u32> {
    let count = (rd(params, 0) as usize).min(128);
    if params.len() < 4 + count * 8 {
        return Ok(());
    }
    let mut needs_ram = false;
    let mut needs_total = false;
    let mut needs_free = false;
    let mut needs_largest_free = false;
    for i in 0..count {
        match rd(params, 4 + i * 8) {
            0x07 | 0x08 if g.mem.vram_limit_bytes != 0 => needs_ram = true,
            0x09 => needs_total = true,
            0x12 => needs_largest_free = true,
            0x16 => needs_free = true,
            _ => {}
        }
    }
    if !needs_ram && !needs_total && !needs_free && !needs_largest_free {
        return Ok(());
    }
    let region = nv_rs_core::rmapi::memory::Extent {
        base: g.mem.client_base,
        last: g.mem.client_last,
    };
    let total = if region.base <= region.last {
        region.last.saturating_sub(region.base).saturating_add(1)
    } else {
        0
    };
    let (free, largest_free) = if needs_free || needs_largest_free {
        let (used, largest_free) = node
            .classes
            .memory
            .video_heap_stats(gpu_id, region)
            .map_err(|st| st.0)?;
        (total.saturating_sub(used), largest_free)
    } else {
        (0, 0)
    };
    // HEAP_SIZE: the stock CPU-RM's PMA total for GSP-RM's region table (CUDA's total memory) where the boot decoded
    // one (615: `Ga10xMem::pma_total`; 0 otherwise). The kernel-side pool counts as in use, as the stock RM's own
    // PMA allocations do: HEAP_FREE stays what the client allocator can still hand out. A VRAM limit (`vram_limit_mb`)
    // caps it as it caps RAM_SIZE and the client region.
    let pma_total = match g.mem.vram_limit_bytes {
        0 => g.mem.pma_total(),
        limit => g.mem.pma_total().min(limit),
    };
    nv_rs_core::rmapi::gpu::patch_fb_info_v2_gsp_reply(
        params,
        g.mem.vram_limit_bytes,
        total.max(pma_total),
        free,
        largest_free,
    );
    Ok(())
}

/// Cleans up display instance-memory bindings and host modeset records when a `0x29`
/// (`RM_FREE`) escape is forwarded directly to GSP-RM via `gsp_bringup::forward_escape`
/// (which returns before `gsp_route::post`). Runs only when the forwarded free succeeded.
#[inline(never)]
pub(crate) fn post_forwarded_free(gpu_id: u32, top: &[u8]) {
    clear_pre_unmapped_dma();
    if top.len() < 16 || rd(top, 12) != 0 {
        return;
    }
    let (root, object) = (rd(top, 0), rd(top, 8));
    if object == root {
        if let Some(g) = ga10x::get(gpu_id) {
            disp_instmem_unbind_client(g, root);
        }
        purge_modeset_client(gpu_id, root);
    } else if let Some(g) = ga10x::get(gpu_id) {
        disp_instmem_unbind_all(g, root, object);
        purge_and_unbind_modeset(Some(g), root, object);
    } else {
        purge_and_unbind_modeset(None, root, object);
    }
}

/// After a successful native execution: device / subdevice allocations and frees mirrored into GSP-RM, and the
/// GSP-RM objects of a GA10x GPU given their kernel-side parts. A GSP-RM failure is returned in the escape's status.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn post(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    engine: &mut dyn nv_rs_core::rmapi::channel::Engine,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    owner: u64,
    value: i32,
) {
    // RUSD objects freed by this escape (or before it) drop out of what GSP-RM polls
    rusd_reconcile(node);
    // mapped 620 shadows of GSP-RM 580 buffers are kept current by the node's RUSD work
    let ms = rusd_shadow_interval(node);
    if ms != 0 {
        unsafe { nv_rs_rusd_schedule(ms) };
    }
    if value != 0 {
        node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
        clear_pre_unmapped_dma();
        return;
    }
    match escape {
        0x2a if top.len() >= 32 => {
            let cmd = rd(top, 8);
            let st = rd(top, 28);
            if cmd == 0x0080_1909 && st == 0 && params.len() == 1 && !disable_cuda_p2() {
                let (client, object) = (rd(top, 0), rd(top, 4));
                reconcile_cuda_limit_native_fallback(client, object, params[0]);
            }
            if cmd == 0x2080_0130 && st == 0 {
                let (client, object) = (rd(top, 0), rd(top, 4));
                if let Some(m) = find(client, object)
                    && m.class == 0x2080
                    && let Some(g) = ga10x::get(m.gpu)
                {
                    sync_compute_mode_rules(g, params);
                }
            }
            if cmd == 0x00da_0001 && st == 0 && owner == KERNEL_MODESET_OWNER {
                let (client, object) = (rd(top, 0), rd(top, 4));
                register_fast_semsurf(node, client, object);
            } else if matches!(cmd, 0x00da_0003 | 0x00da_0004) && matches!(st, 0 | 0x7b) {
                let (client, object) = (rd(top, 0), rd(top, 4));
                if let Some(en) = node.classes.find(client, object) {
                    if let Some(g) = ga10x::get(en.gpu_id) {
                        crate::ga10x_events::arm(g);
                    }
                }
                let mut remaining = MAX_MM_OPS_PER_DRAIN;
                let (fired_any, still_waiting) =
                    poll_semsurf_waiters_and_queue(node, engine, None, &mut remaining);
                // Userspace `nv_rs_rmapi_ioctl` drains `kcb_ring` synchronously right after
                // releasing `nv_rs_rmapi_lock` (<1 us). Kernel modeset callers (`nvidia-modeset.ko`)
                // may hold `nvkms_lock` across `nv_rs_modeset_op`, so dispatch `fired_any` via a
                // 0-delay workqueue item instead of re-entering `nvidia-modeset.ko` synchronously.
                if fired_any && owner == KERNEL_MODESET_OWNER {
                    schedule_engine_events_now();
                } else if still_waiting {
                    unsafe extern "C" {
                        fn nv_rs_rmapi_engine_events_later();
                    }
                    unsafe { nv_rs_rmapi_engine_events_later() };
                }
            } else if cmd == 0x00da_0002 && st == 0 && params.len() >= 8 && rd(params, 4) > 0 {
                // NV_SEMAPHORE_SURFACE_CTRL_CMD_BIND_CHANNEL (0x00da_0002): arm non-stall engine
                // interrupts on the channel's GA10x GPU when notifyIndices are bound.
                let client = rd(top, 0);
                let h_channel = rd(params, 0);
                if let Some(ch) = find(client, h_channel) {
                    if let Some(g) = ga10x::get(ch.gpu) {
                        crate::ga10x_events::arm(g);
                    }
                }
            } else if cmd == 0x00da_0005 && st == 0 && params.len() >= 8 {
                post_rm_semsurf_unregister(rd(top, 0), rd(top, 4), rd64(params, 0));
            }
        }
        0x2b if top.len() >= 0x20 => {
            let st_off = if top.len() >= 0x30 { 40 } else { 28 };
            if rd(top, st_off) != 0 {
                return;
            }
            let (client, parent, object, class) = (rd(top, 0), rd(top, 4), rd(top, 8), rd(top, 12));
            if class == 0x50a0 {
                if let Some((st, safe_to_drop)) =
                    post_alloc_virtual_sparse(node, client, parent, object)
                {
                    if st != 0 {
                        if safe_to_drop {
                            node.drop_failed_alloc(os, owner, client, object);
                        }
                        wr(top, st_off, st);
                    }
                }
            } else if let Some(st) = post_alloc(node, client, parent, object, class, params, owner) {
                if st != 0 {
                    node.drop_failed_alloc(os, owner, client, object);
                    wr(top, st_off, st);
                }
            }
        }
        0x29 if top.len() >= 16 => {
            let (root, parent, object) = (rd(top, 0), rd(top, 4), rd(top, 8));
            let st = rd(top, 12);
            if st != 0 {
                // A retained root is the only case where this escape still has work: `free_client`
                // keeps the `CLASS_ROOT` mirror when the firmware does not confirm the free, and a
                // retry gets either `INVALID_OBJECT_HANDLE` (native object gone) or `INVALID_CLIENT`
                // (another file reused the native client number, #1515). Returning here would leave
                // that mirror, the host-side records it scopes, and the firmware's own root behind
                // for good, so the free is retried scoped strictly to `owner`.
                if (st == ST_INVALID_OBJECT_HANDLE || st == ST_INVALID_CLIENT)
                    && object == root
                    && find_owned_root_any(root, owner).is_some()
                {
                    // A zero now means the firmware client really was released, while a
                    // non-zero keeps the failure reported. The retry may succeed over the
                    // earlier native failure, and a stale non-zero would make the caller
                    // park the DMA buffers of a client whose mirror this free just dropped,
                    // with nothing left that could free them later.
                    wr(top, 12, free_client(&mut node.gpu_nice, root, owner));
                }
                clear_pre_unmapped_dma();
                return;
            }
            if object == root {
                // Authorize by the file that asked for this free, not by a mirror found by number.
                // A retained mirror of another file can hold the same number, and taking its owner
                // would run the firmware and scheduler cleanup for that other client while leaving
                // the caller's own records behind.  The escape already authenticated the caller.
                let st = free_client(&mut node.gpu_nice, root, owner);
                // The status word is what the caller reads to decide whether the firmware released
                // the client: a discarded failure would let the display code free DMA buffers the
                // firmware may still own, and leaving a zero there would claim a success the free
                // did not report.
                if st != 0 {
                    wr(top, 12, st);
                }
            } else if let Some(r) = rm_free_object(&mut node.gpu_nice, root, parent, object, true) {
                let st = err(r);
                if st != 0 {
                    wr(top, 12, st);
                }
            }
            clear_pre_unmapped_dma();
        }
        0x34 if top.len() >= 28 => {
            if rd(top, 24) == 0 {
                if let Some(st) = post_dup_object(node, os, top, owner) {
                    if st != 0 {
                        wr(top, 24, st);
                    }
                }
                if rd(top, 24) == 0 && owner == KERNEL_MODESET_OWNER {
                    register_fast_semsurf(node, rd(top, 0), rd(top, 8));
                }
            }
        }
        // NV_ESC_RM_ALLOC_CONTEXT_DMA2 (`0x54`): 100% host-side in 580.196.07 (`ctxdmaConstruct_IMPL`);
        // display channels reference `0x0002` solely through host-managed `disp_instmem_pa` and
        // `0x2080_0a58` (`kdispSetPushBufferParamsToPhysical_IMPL`), avoiding per-frame GSP RPCs.
        0x54 => {}
        0x59 if top.len() >= 0x10 => {
            if rd(top, 0x0c) == 0 {
                if let Some(st) = post_bind_ctxdma(node, top) {
                    if st != 0 {
                        wr(top, 0x0c, st);
                    }
                }
            }
        }
        0x4a if top.len() >= 0xb8 => {
            if rd(top, 0x14) == 0 {
                if let Some(object) = nv_rs_core::rmapi::node::vid_heap_free_handle(top) {
                    // NVOS32 +0x04 is the device, not the object's parent: use the mirror's.
                    let root = rd(top, 0);
                    if let Some(m) = find(root, object) {
                        rm_free_object(&mut node.gpu_nice, root, m.parent, object, true);
                    }
                }
            }
            if rd(top, 8) == 2 && rd(top, 0x14) == 0 {
                let (client, parent, h_mem) = (rd(top, 0), rd(top, 4), rd(top, 0x2c));
                if let Some((st, safe_to_drop)) =
                    post_alloc_virtual_sparse(node, client, parent, h_mem)
                {
                    if st != 0 {
                        if safe_to_drop {
                            node.drop_failed_alloc(os, owner, client, h_mem);
                        }
                        wr(top, 0x14, st);
                    }
                }
            }
        }
        0x57 if top.len() >= 0x40 => {
            if rd(top, 0x38) == 0 {
                if let Some(st) = post_map_memory_dma(node, os, engine, top) {
                    if st != 0 {
                        wr(top, 0x38, st);
                    }
                }
            }
        }
        0x58 if top.len() >= 0x30 => {
            // GA10x `NV_ESC_RM_UNMAP_MEMORY_DMA` is handled in `pre` (`pre_unmap_memory_dma`)
            // so partial-unmap demotion failures preserve the mapping record and backing.
            clear_pre_unmapped_dma();
        }
        _ => {}
    }
    node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
    clear_pre_unmapped_dma();
}

/// Mirrors `NV_ESC_RM_DUP_OBJECT` (`0x34`) into GSP-RM when the source object is mirrored
/// on a GA10x GPU, and shares kernel-managed `0x90f1` page-table roots via `objs::vas_dup`.
#[inline(never)]
fn post_dup_object(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    top: &[u8],
    owner: u64,
) -> Option<u32> {
    let dst_client = rd(top, 0);
    let dst_parent = rd(top, 4);
    let dst_handle = rd(top, 8);
    let src_client = rd(top, 12);
    let src_handle = rd(top, 16);
    let flags = rd(top, 20);
    let src_m = find(src_client, src_handle)?;
    if let Some(par) = find(dst_client, dst_parent) {
        if src_m.gpu != par.gpu {
            node.drop_failed_alloc(os, owner, dst_client, dst_handle);
            return Some(ST_INVALID_ARGUMENT);
        }
    }
    let Some(g) = ga10x::get(src_m.gpu) else {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_INVALID_STATE);
    };
    let need = 1 + usize::from(find_root(src_m.gpu, dst_client).is_none());
    if !has_mirror_slots(need) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_NO_MEMORY);
    }
    if !ensure_client(g, dst_client, owner) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_INVALID_STATE);
    }
    let r = g.rm_dup_object(
        dst_client, dst_parent, dst_handle, src_client, src_handle, flags,
    );
    trace(
        b"dup -> GSP (dst_client, dst_handle, class, status)\0",
        dst_client,
        dst_handle,
        src_m.class,
        err(r),
    );
    if r != Ok(0) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(status(r));
    }
    if src_m.class == 0x9096 {
        // Duped `0x9096` handles share the underlying RM ZBC refcount (even if duped before
        // mutation, or if `record()` fails and rollback free is unconfirmed); conservatively
        // latch GPU-wide `zbc_mutated` as soon as the firmware dup succeeds.
        g.zbc_mutated = true;
    }
    let m = Mirror {
        used: true,
        zbc_mutated: src_m.zbc_mutated,
        gpu: src_m.gpu,
        owner,
        client: dst_client,
        parent: dst_parent,
        object: dst_handle,
        class: src_m.class,
        engine_id: src_m.engine_id,
        descendant_alloc_key: src_m.descendant_alloc_key,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        next: 0,
    };
    if let Err(st) = record(g, m) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(st);
    }
    if src_m.class == 0x90f1
        && objs::vas_dup(g, src_client, src_handle, dst_client, dst_parent, dst_handle).is_err()
    {
        let freed = rm_free_confirmed(g.rm_free(dst_client, dst_parent, dst_handle));
        drop_subtree(
            &mut node.gpu_nice,
            Some(g),
            freed,
            src_m.gpu,
            dst_client,
            dst_handle,
        );
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_NO_MEMORY);
    }
    Some(0)
}

/// Handles `NV_ESC_RM_BIND_CONTEXT_DMA` (`0x59`) into the host-side display instance memory
/// hash table (`disp_instmem_pa`) for any host-side `0x0002` `ContextDma` on a GA10x GPU.
#[inline(never)]
fn post_bind_ctxdma(node: &Node, top: &[u8]) -> Option<u32> {
    let h_client = rd(top, 0);
    let h_channel = rd(top, 4);
    let h_ctxdma = rd(top, 8);
    let gpu_id = node
        .classes
        .find(h_client, h_ctxdma)
        .filter(|e| e.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma)
        .map(|e| e.gpu_id)
        .or_else(|| find(h_client, h_ctxdma).map(|m| m.gpu))?;
    let g = ga10x::get(gpu_id)?;
    if disp_channel_num(node, h_client, h_channel).is_none() {
        return Some(0);
    }
    Some(disp_instmem_bind(
        g, node, gpu_id, h_client, h_ctxdma, h_channel,
    ))
}

type Ga10xMapSpaceBinding = (u64, u64, Option<u32>);

struct Ga10xDmaMap {
    binding: Ga10xMapSpaceBinding,
    mem: nv_rs_core::rmapi::memory::Object,
    va: u64,
    aligned_off: u64,
    map_len: u64,
    span: u64,
    dma_pte_kind: u8,
    dma_sparse: bool,
    space: u32,
    /// The backing refuses writable PTEs (read-only pinned user pages).
    access_ro: bool,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_ga10x_dma_map(
    node: &Node,
    g: &mut Ga10xGpu,
    map_gpu: u32,
    client: u32,
    raw_dev: u32,
    h_dma: u32,
    h_mem: u32,
    mem_offset: u64,
    req_len: u64,
    flags: u32,
    raw_va: u64,
    committed_size: Option<u64>,
) -> Result<Option<Ga10xDmaMap>, (u32, Option<Ga10xMapSpaceBinding>)> {
    let (resolved_mem, ctx_off) = node.classes.resolve_memory_with_offset(client, h_mem);
    let Some(mem_offset) = mem_offset.checked_add(ctx_off) else {
        return Err((ST_INVALID_ARGUMENT, None));
    };
    let Some(mem) = node
        .classes
        .memory
        .find(client, resolved_mem)
        .or_else(|| node.compute_mmio_object(client, h_mem, resolved_mem, Some(map_gpu)))
    else {
        return Err((ST_INVALID_ARGUMENT, None));
    };
    // Virtual ranges and video offsets belong to the GPU that owns them.
    let dma_gpu_ok = node
        .classes
        .memory
        .find(client, h_dma)
        .is_none_or(|v| nv_rs_core::rmapi::memory::usable_on_gpu(&v, g.gpu_id));
    if !dma_gpu_ok
        || (matches!(mem.backing, nv_rs_core::rmapi::memory::Backing::Video { .. })
            && !nv_rs_core::rmapi::memory::usable_on_gpu(&mem, g.gpu_id))
    {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    if mem_offset > mem.size {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    // Read-only pinned user pages never get writable PTEs (both 0x57 post and the 0x00fe MAP op).
    // The per-backing `resolve_mapping_pte_attrs` below gives the same ACCESS decision; this call
    // refuses a writable map of DEVICE_READ_ONLY pages before any PTE is written.
    let access_ro = nv_rs_core::rmapi::memory::dma_map_read_only(&mem.backing, flags)
        .map_err(|st| (st.0, None))?;
    let page_off = mem_offset & 0xfff;
    let aligned_off = mem_offset & !0xfff;
    if (raw_va & 0xfff) != 0 && (raw_va & 0xfff) != page_off {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    let va = raw_va & !0xfff;
    if (flags & 0x0008_0008) == 0x0008_0008 {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    let (explicit_vas, virt_range, dma_pte_kind, dma_sparse) =
        match node.classes.memory.find(client, h_dma).map(|m| m.backing) {
            Some(nv_rs_core::rmapi::memory::Backing::Virtual {
                space,
                range,
                pte_kind,
                sparse,
                ..
            }) => (
                if space != 0 && objs::vas_root(g, client, space).is_some() {
                    Some(space)
                } else {
                    None
                },
                range,
                pte_kind,
                sparse,
            ),
            _ => (None, None, 0, false),
        };
    let (space, dev_default_handle) = match explicit_vas {
        Some(s) => (s, None),
        None => {
            if let Some(dev) = find(client, raw_dev) {
                let device = if dev.class == 0x2080 {
                    dev.parent
                } else {
                    raw_dev
                };
                let dev_space_id = node.classes.device_default_space_id(client, device);
                match objs::ensure_device_vas_kernel_side(g, client, device, dev_space_id) {
                    Ok((0, _)) => (device, Some(device)),
                    Ok((st, _)) => return Err((st, None)),
                    Err(e) => return Err((status(Err(e)), None)),
                }
            } else {
                (0, None)
            }
        }
    };
    let Some((root, space_id)) = objs::vas_root_and_space_id(g, client, space) else {
        return Ok(None);
    };
    let binding = (root, space_id, dev_default_handle);
    let avail = mem.size - mem_offset;
    let raw_len = if let Some(range) = virt_range {
        let Some(va_adj) = va.checked_add(page_off) else {
            return Err((ST_INVALID_ARGUMENT, Some(binding)));
        };
        if va_adj > range.last {
            return Err((ST_INVALID_ARGUMENT, Some(binding)));
        }
        let range_avail = range.last.saturating_sub(va_adj).saturating_add(1);
        if req_len != 0 {
            req_len.min(avail).min(range_avail)
        } else {
            avail.min(range_avail)
        }
    } else if req_len != 0 {
        req_len.min(avail)
    } else {
        avail
    };
    // System and user-page backings hold whole pages, so a sub-page object (the 0xc70-byte RUSD buffer) still
    // maps its last page; video ranges stay inside the object's own bytes.
    let backing_end = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Video { .. } => mem.size,
        _ => mem.size.div_ceil(0x1000).saturating_mul(0x1000),
    };
    let mut map_len = page_off
        .saturating_add(raw_len)
        .div_ceil(0x1000)
        .saturating_mul(0x1000)
        .min(backing_end.saturating_sub(aligned_off));
    if let Some(committed) = committed_size {
        map_len = map_len.min(committed);
    }
    if map_len < 0x1000 {
        return Ok(None);
    }
    let pages = if matches!(mem.backing, Backing::Video { .. })
        && !nv_rs_core::rmapi::memory::backing_is_empty(mem.backing)
    {
        map_len.div_ceil(0x1000)
    } else {
        map_len >> 12
    };
    let span = pages
        .checked_mul(0x1000)
        .ok_or((ST_INVALID_ARGUMENT, Some(binding)))?;
    let Some(va_end_excl) = va.checked_add(span.max(map_len)) else {
        return Err((ST_INVALID_ARGUMENT, Some(binding)));
    };
    // Never allow user DMA mappings to overwrite kernel-reserved GR context-buffer PTEs.
    if map_len != 0 && va <= objs::KERNEL_CTX_VA_END && va_end_excl > objs::KERNEL_CTX_VA_START {
        return Err((ST_INVALID_ARGUMENT, Some(binding)));
    }
    Ok(Some(Ga10xDmaMap {
        binding,
        mem,
        va,
        aligned_off,
        map_len,
        span,
        dma_pte_kind,
        dma_sparse,
        space,
        access_ro,
    }))
}

/// The PTE kind `g`'s MMU accepts for `kind`: GB20x maps only PITCH and GENERIC_MEMORY kinds
/// (`memmgrGetUncompressedKind_GB202`), so Z/S kinds from a Turing-style surface become GMK there.
#[inline]
fn gpu_pte_kind(g: &Ga10xGpu, kind: u8) -> u8 {
    if g.gmk_only_kinds() {
        nv_rs_core::rmapi::memory::gmk_only_kind(kind)
    } else {
        kind
    }
}

/// Publishes the prepared mapping only after FB flush and TLB invalidation. On failure,
/// reports the touched prefix and whether its rollback was confirmed.
#[inline(never)]
fn map_dma_ga10x(
    node: &Node,
    g: &mut Ga10xGpu,
    map: &Ga10xDmaMap,
    h_mem: u32,
    flags: u32,
    kind_override: u32,
) -> Result<bool, (u32, u64, bool)> {
    let Ga10xDmaMap {
        binding: (root, _, _),
        mem,
        va,
        aligned_off,
        map_len,
        dma_pte_kind,
        dma_sparse,
        space,
        access_ro,
        ..
    } = *map;
    let pages_n = map_len >> 12;
    let mut mapped_pages = 0u64;
    let mut written_pages = 0u64;
    let res: Result<(), u32> = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Video { pte_kind, .. } => {
            let Ok((kind, read_only, volatile)) =
                nv_rs_core::rmapi::memory::resolve_mapping_pte_attrs(
                    true,
                    flags,
                    kind_override,
                    false,
                    true,
                    pte_kind,
                    dma_pte_kind,
                )
            else {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            };
            let kind = gpu_pte_kind(g, kind);
            let empty_backing = nv_rs_core::rmapi::memory::backing_is_empty(mem.backing);
            // An empty backing names no frames, so its only valid PTE is the SMSKED_MESSAGE kind
            // whose address the GPU ignores. An explicit or virtual kind override that resolves
            // to any other kind would map physical VRAM page 0, which the caller does not own.
            if empty_backing
                && !nv_rs_core::rmapi::memory::empty_backing_kind_ok(
                    true,
                    flags,
                    kind_override,
                    pte_kind,
                    dma_pte_kind,
                )
            {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            }
            // A compute object's MMIO page owns no frames: one SMSKED_MESSAGE PTE whose address
            // the GPU ignores (`kgrobjSetComputeMmio` describes it at `chid * 4 KiB`).
            let visit_res = if empty_backing {
                match g
                    .mem
                    .map4k_range_vram_flags_tracked(root, va, 0, pages_n, kind, read_only, volatile)
                {
                    Ok(()) => {
                        written_pages = pages_n;
                        Ok(())
                    }
                    Err((_, partial)) => {
                        written_pages = partial;
                        Err(nv_rs_abi::NvStatus(ST_NO_MEMORY))
                    }
                }
            } else {
                node.classes.memory.visit_video_range(
                    &mem,
                    aligned_off,
                    map_len,
                    |delta, phys, chunk| {
                        if (delta & 0xfff) != 0 || (phys & 0xfff) != 0 {
                            return Err(nv_rs_abi::NvStatus(ST_INVALID_ARGUMENT));
                        }
                        let chunk_pages = chunk.div_ceil(0x1000);
                        if let Err((_, partial)) = g.mem.map4k_range_vram_flags_tracked(
                            root,
                            va + delta,
                            phys,
                            chunk_pages,
                            kind,
                            read_only,
                            volatile,
                        ) {
                            written_pages = mapped_pages.saturating_add(partial);
                            return Err(nv_rs_abi::NvStatus(ST_NO_MEMORY));
                        }
                        mapped_pages = mapped_pages.saturating_add(chunk_pages);
                        written_pages = mapped_pages;
                        Ok(())
                    },
                )
            };
            visit_res.map_err(|st| st.0)
        }
        nv_rs_core::rmapi::memory::Backing::System {
            pages,
            gpu_cacheable,
            shared,
            pte_kind,
            ..
        } => {
            let Ok((kind, read_only, volatile)) =
                nv_rs_core::rmapi::memory::resolve_mapping_pte_attrs(
                    true,
                    flags,
                    kind_override,
                    true,
                    gpu_cacheable,
                    pte_kind,
                    dma_pte_kind,
                )
            else {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            };
            let kind = gpu_pte_kind(g, kind);
            // shared pages and a GPU's RUSD buffer (written by GSP-RM, read by every 0xde object) map read-only
            let eff_ro =
                read_only || shared || access_ro || node.classes.rusd.is_buffer(mem.gpu, pages);
            let start_pg = aligned_off >> 12;
            let mut batch = core::mem::MaybeUninit::<[u64; 64]>::uninit();
            let mut r = Ok(());
            while mapped_pages < pages_n {
                let n = (pages_n - mapped_pages).min(64);
                let ptr = batch.as_mut_ptr().cast::<u64>();
                let dma_rc = unsafe {
                    nv_rs_rmapi_os_page_dma_batch(g.gpu_id, pages, start_pg + mapped_pages, n, ptr)
                };
                if dma_rc != 0 {
                    r = Err(if dma_rc == ST_BUSY_RETRY {
                        ST_BUSY_RETRY
                    } else {
                        ST_INVALID_STATE
                    });
                    break;
                }
                let dmas = unsafe { core::slice::from_raw_parts(ptr, n as usize) };
                if let Err((_, partial)) = g.mem.map4k_range_sysmem_flags_tracked(
                    root,
                    va + (mapped_pages << 12),
                    dmas,
                    kind,
                    eff_ro,
                    volatile,
                ) {
                    written_pages = mapped_pages.saturating_add(partial);
                    r = Err(ST_NO_MEMORY);
                    break;
                }
                mapped_pages += n;
                written_pages = mapped_pages;
            }
            r
        }
        nv_rs_core::rmapi::memory::Backing::UserPages { pages, .. } => {
            let Ok((kind, read_only, volatile)) =
                nv_rs_core::rmapi::memory::resolve_mapping_pte_attrs(
                    true,
                    flags,
                    kind_override,
                    true,
                    false,
                    0,
                    dma_pte_kind,
                )
            else {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            };
            let kind = gpu_pte_kind(g, kind);
            let start_pg = aligned_off >> 12;
            let mut batch = core::mem::MaybeUninit::<[u64; 64]>::uninit();
            let mut r = Ok(());
            while mapped_pages < pages_n {
                let n = (pages_n - mapped_pages).min(64);
                let ptr = batch.as_mut_ptr().cast::<u64>();
                let dma_rc = unsafe {
                    nv_rs_rmapi_os_page_dma_batch(g.gpu_id, pages, start_pg + mapped_pages, n, ptr)
                };
                if dma_rc != 0 {
                    r = Err(if dma_rc == ST_BUSY_RETRY {
                        ST_BUSY_RETRY
                    } else {
                        ST_INVALID_STATE
                    });
                    break;
                }
                let dmas = unsafe { core::slice::from_raw_parts(ptr, n as usize) };
                if let Err((_, partial)) = g.mem.map4k_range_sysmem_flags_tracked(
                    root,
                    va + (mapped_pages << 12),
                    dmas,
                    kind,
                    read_only || access_ro,
                    volatile,
                ) {
                    written_pages = mapped_pages.saturating_add(partial);
                    r = Err(ST_NO_MEMORY);
                    break;
                }
                mapped_pages += n;
                written_pages = mapped_pages;
            }
            r
        }
        _ => return Ok(false),
    };
    if let Err(st) = res.and_then(|()| sync_dma_vas(g, root)) {
        let rollback_confirmed = written_pages == 0 || {
            let unmap = g.mem.unmap4k_range_opt(root, va, written_pages, dma_sparse);
            let sync = sync_dma_vas(g, root);
            unmap.is_ok() && sync.is_ok()
        };
        return Err((st, written_pages << 12, rollback_confirmed));
    }
    trace(
        b"map_dma -> GA10x PT (mem, va_page, pages, space)\0",
        h_mem,
        (va >> 12) as u32,
        pages_n as u32,
        space,
    );
    Ok(true)
}

fn sync_dev_dir(node: &mut Node, client: u32, binding: Ga10xMapSpaceBinding) {
    let (root, _, dev_default_handle) = binding;
    if let Some(dev_h) = dev_default_handle {
        let _ = node.classes.set_device_default_directory(
            client,
            dev_h,
            Some(nv_rs_core::rmapi::channel::PageDir {
                address: root,
                entries: 512,
                sysmem: false,
            }),
        );
    }
}

/// Before nvdriver frees `client`'s `object` (NV_ESC_RM_FREE, or VID_HEAP_CONTROL FREE / HW_FREE): free a host-only
/// modeset ContextDma here, free the GA10x channels that use the object, and unmap a sparse virtual range.
/// `Some(status)`: the free is answered here with it.
#[inline(never)]
fn pre_free(node: &mut Node, owner: u64, client: u32, parent: u32, object: u32) -> Option<u32> {
    if modeset_may_have_client(client) {
        let caller_owns_client = node.server.client_owner(client) == Some(owner)
            || find_root_by_client(client).is_some_and(|r| r.owner == owner);
        // Handle host-only modeset ContextDma objects here (objects with no GSP mirror
        // and no `node.classes` entry) and pre-free mirrored UserPages modeset memory
        // objects before host page teardown (#1525).
        if caller_owns_client
            && object != client
            && find(client, object).is_none()
            && node.classes.find(client, object).is_none()
            && remove_host_only_modeset_ctx(client, object)
        {
            if let Some(root) = find_root_by_client(client) {
                if let Some(g) = ga10x::get(root.gpu) {
                    disp_instmem_unbind_all(g, client, object);
                }
            }
            return Some(0);
        }
        if object != client && caller_owns_client {
            if let Some(m) = find(client, object) {
                if has_modeset_mem(m.gpu, client, object)
                    && node.classes.memory.find(client, object).is_some_and(|mem| {
                        matches!(
                            mem.backing,
                            nv_rs_core::rmapi::memory::Backing::UserPages { .. }
                        )
                    })
                {
                    if let Some(r) =
                        rm_free_object(&mut node.gpu_nice, client, parent, object, false)
                    {
                        let st = err(r);
                        if st != 0 {
                            return Some(st);
                        }
                    }
                }
            }
        }
    }
    if object == client || find(client, object).is_some() {
        return None;
    }
    if let Some(st) = free_memory_users(&mut node.gpu_nice, client, owner, object) {
        return Some(st);
    }
    pre_free_virtual_sparse(node, client, parent, object, owner)
}


#[inline(never)]
fn post_map_memory_dma(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    engine: &mut dyn nv_rs_core::rmapi::channel::Engine,
    top: &[u8],
) -> Option<u32> {
    let client = rd(top, 0);
    let raw_dev = rd(top, 4);
    let h_dma = rd(top, 8);
    let h_mem = rd(top, 12);
    let mem_offset = rd64(top, 0x10);
    let req_len = rd64(top, 0x18);
    let flags = rd(top, 0x20);
    let kind_override = rd(top, 0x28);
    let raw_va = rd64(top, 0x30);
    let pending = node.pending_post_dma_map_info();
    let has_pending = pending.is_some();
    let (resolved_mem, _) = node.classes.resolve_memory_with_offset(client, h_mem);
    let Some(mem) = node.classes.memory.find(client, resolved_mem).or_else(|| {
        node.compute_mmio_object(client, h_mem, resolved_mem, pending.map(|(gpu, _)| gpu))
    }) else {
        node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
        return if has_pending {
            Some(ST_INVALID_STATE)
        } else {
            None
        };
    };
    // Select the GA10x handle using the mapping GPU (the DMA object's GPU / staged record GPU),
    // never `mem.gpu`, so cross-GPU sysmem maps into a GA10x VAS write PTEs on the mapping GPU
    // and never commit a staged record without confirmed PTE installation.
    let map_gpu = pending
        .map(|(gpu, _)| gpu)
        .or_else(|| {
            node.classes
                .memory
                .find(client, h_dma)
                .and_then(|m| (m.gpu != 0).then_some(m.gpu))
        })
        .or_else(|| {
            node.classes
                .ancestor_device(client, h_dma)
                .and_then(|d| (d.gpu_id != 0).then_some(d.gpu_id))
        })
        .or_else(|| {
            node.classes
                .find(client, raw_dev)
                .and_then(|e| (e.gpu_id != 0).then_some(e.gpu_id))
        })
        .unwrap_or(mem.gpu);
    let Some(g) = ga10x::get(map_gpu) else {
        if has_pending {
            node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
            return Some(ST_INVALID_STATE);
        }
        return None;
    };
    let committed_size = pending.map(|(_, size)| size);
    let prepared = prepare_ga10x_dma_map(
        node,
        g,
        map_gpu,
        client,
        raw_dev,
        h_dma,
        h_mem,
        mem_offset,
        req_len,
        flags,
        raw_va,
        committed_size,
    );
    let map = match prepared {
        Ok(Some(map)) => map,
        Ok(None) => {
            node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
            return Some(if has_pending { ST_INVALID_STATE } else { 0 });
        }
        Err((st, binding)) => {
            let (root, space_id) = binding.map_or((0, 0), |b| {
                sync_dev_dir(node, client, b);
                (b.0, b.1)
            });
            node.abort_pending_post_dma_map(os, engine, root, space_id, false, true);
            return Some(st);
        }
    };
    let (root, space_id, _) = map.binding;
    match map_dma_ga10x(node, g, &map, h_mem, flags, kind_override) {
        Ok(true) => {
            if map.binding.2.is_some() {
                let last = map.va + map.map_len - 0x1000;
                let (lv, e, _) = g.mem.probe4k(root, map.va);
                let (lv_last, e_last, _) = g.mem.probe4k(root, last);
                hw_note64(
                    b"map-dma walk (root, va|levels, pte, mapped len)\0",
                    root,
                    map.va | u64::from(lv),
                    e,
                    map.map_len,
                );
                hw_note64(
                    b"map-dma walk last (object size, last va|levels, pte, asked len)\0",
                    map.mem.size,
                    last | u64::from(lv_last),
                    e_last,
                    req_len,
                );
            }
            sync_dev_dir(node, client, map.binding);
            if let Some(st) = node.commit_pending_post_dma_map(os, engine, root, space_id) {
                Some(st.0)
            } else {
                node.classes
                    .bind_dma_map_space(client, h_dma, h_mem, map.va, root, space_id);
                Some(0)
            }
        }
        Ok(false) => {
            hw_note64(
                b"map-dma backing has no frames, no PTEs (client:dev, hDma:hMem, va, len)\0",
                u64::from(client) << 32 | u64::from(raw_dev),
                u64::from(h_dma) << 32 | u64::from(h_mem),
                map.va,
                map.map_len,
            );
            node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
            Some(if has_pending { ST_INVALID_STATE } else { 0 })
        }
        Err((st, touched_bytes, rollback_confirmed)) => {
            sync_dev_dir(node, client, map.binding);
            node.abort_pending_post_dma_map(
                os,
                engine,
                root,
                space_id,
                touched_bytes != 0,
                rollback_confirmed,
            );
            Some(st)
        }
    }
}

struct Ga10xDmaUnmap {
    root: u64,
    space_id: u64,
    va: u64,
    end: u64,
    sparse: bool,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_ga10x_dma_unmap(
    node: &Node,
    g: &Ga10xGpu,
    client: u32,
    raw_dev: u32,
    h_dma: u32,
    h_mem: u32,
    raw_va: u64,
    req_sz: u64,
) -> Option<Ga10xDmaUnmap> {
    let page_off = raw_va & 0xfff;
    let va = raw_va & !0xfff;
    let dma_obj = node.classes.memory.find(client, h_dma);
    let mem_obj = if h_mem != 0 {
        let resolved = node.classes.resolve_memory_handle(client, h_mem);
        node.classes.memory.find(client, resolved)
    } else {
        None
    };
    let dev_mirror = find(client, raw_dev);
    let (explicit_space, range_sz, dma_sparse) = match dma_obj.map(|m| m.backing) {
        Some(nv_rs_core::rmapi::memory::Backing::Virtual {
            space,
            range,
            sparse,
            ..
        }) => (
            space,
            range.map_or(0, |r| r.last.saturating_sub(r.base).saturating_add(1)),
            sparse,
        ),
        _ => (0, 0, false),
    };
    let space = if explicit_space != 0 && objs::vas_root(g, client, explicit_space).is_some() {
        explicit_space
    } else if let Some(dev) = dev_mirror {
        if dev.class == 0x2080 {
            dev.parent
        } else {
            raw_dev
        }
    } else {
        explicit_space
    };
    let (root, space_id) = objs::vas_root_and_space_id(g, client, space)?;
    let sz = if req_sz != 0 {
        page_off.saturating_add(req_sz)
    } else if let Some(m) = mem_obj {
        m.size
    } else if node.classes.memory.last_unmap_dma_size != 0 {
        node.classes.memory.last_unmap_dma_size
    } else {
        range_sz
    };
    let va_end_excl = va.checked_add(sz)?;
    if sz == 0 || (va <= objs::KERNEL_CTX_VA_END && va_end_excl > objs::KERNEL_CTX_VA_START) {
        return None;
    }
    Some(Ga10xDmaUnmap {
        root,
        space_id,
        va,
        end: va_end_excl,
        sparse: dma_sparse,
    })
}

#[inline(never)]
fn unmap_dma_ga10x_no_flush(g: &mut Ga10xGpu, unmap: &Ga10xDmaUnmap) -> Result<(), i32> {
    const MAX_UNMAP_CHUNK: u64 = 0x10_0000;
    let total_pages = (unmap.end - unmap.va).div_ceil(0x1000);
    let mut done = 0u64;
    while done < total_pages {
        let chunk = (total_pages - done).min(MAX_UNMAP_CHUNK);
        let cur_va = unmap.va + (done << 12);
        g.mem
            .unmap4k_range_opt(unmap.root, cur_va, chunk, unmap.sparse)?;
        done += chunk;
    }
    Ok(())
}

/// Unmaps `hMemory` pages from the GA10x kernel-managed `0x90f1` VA space (or implicit device
/// default VAS) BEFORE `Node` removes the mapping record on `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`).
/// Returns `Some(status)` to fail the escape early (preserving the mapping record and backing)
/// if partial-unmap page-table demotion fails.
#[inline(never)]
fn pre_unmap_memory_dma(node: &Node, owner: u64, top: &[u8]) -> Option<u32> {
    let client = rd(top, 0);
    let raw_dev = rd(top, 4);
    let h_dma = rd(top, 8);
    let h_mem = rd(top, 12);
    let raw_va = rd64(top, 0x18);
    let req_sz = rd64(top, 0x20);
    let dma_obj = node.classes.memory.find(client, h_dma);
    let resolved_mem = if h_mem != 0 {
        node.classes.resolve_memory_handle(client, h_mem)
    } else {
        0
    };
    let mem_obj = if resolved_mem != 0 {
        node.classes.memory.find(client, resolved_mem)
    } else {
        None
    };
    let dev_mirror = find(client, raw_dev);
    let gpu = dma_obj
        .or(mem_obj)
        .map(|m| m.gpu)
        .or_else(|| dev_mirror.map(|d| d.gpu))?;
    if find_root(gpu, client).is_none_or(|r| r.owner != owner) {
        return None;
    }
    let g = ga10x::get(gpu)?;
    let page_off = raw_va & 0xfff;
    let va_aligned = raw_va & !0xfff;
    // Look up the live `DmaMapping` before `Node` removes it so `req_sz == 0` uses the exact
    // recorded `mapped_size` and interior partial unmaps (which `Node` rejects) do not touch PTEs.
    let Some(dm) = node.classes.memory.dma_mappings.iter().flatten().find(|m| {
        m.client == client && m.dma == h_dma && m.memory == h_mem && m.base == va_aligned
    }) else {
        return None;
    };
    // Match `Node::unmap_memory_dma` + `take_dma_va`: full `mapped_size` when `req_sz == 0`,
    // otherwise checked page-rounded `page_off + req_sz` capped at `mapped_size`. Passing
    // `va_aligned` ensures `prepare_ga10x_dma_unmap` sees `page_off == 0` and does not add
    // `page_off` twice.
    let effective_sz = if req_sz == 0 {
        dm.mapped_size
    } else {
        let Some(span) = page_off.checked_add(req_sz) else {
            return Some(ST_INVALID_ARGUMENT);
        };
        let Some(aligned) = span.div_ceil(0x1000).checked_mul(0x1000) else {
            return Some(ST_INVALID_ARGUMENT);
        };
        aligned.min(dm.mapped_size)
    };
    let space_id = node
        .classes
        .find_dma_map(client, h_dma, h_mem, va_aligned)
        .map_or(0, |r| r.space_id);
    let unmap = prepare_ga10x_dma_unmap(
        node,
        g,
        client,
        raw_dev,
        h_dma,
        h_mem,
        va_aligned,
        effective_sz,
    )?;
    if unmap_dma_ga10x_no_flush(g, &unmap).is_err() {
        let _ = g.fb_flush();
        let _ = g.mem.tlb_invalidate(unmap.root);
        return Some(ST_NO_MEMORY);
    }
    if g.fb_flush().is_err() || g.mem.tlb_invalidate(unmap.root).is_err() {
        return Some(ST_TIMEOUT);
    }
    record_pre_unmapped_dma(gpu, unmap.root, space_id, va_aligned, effective_sz);
    None
}

/// Records a host-side `NV_MEMORY_MAPPER` (`0x00fe`) instance allocated under a GA10x subdevice
/// (`memmapperConstruct_IMPL` `0x250830`: `+0x00` `hSemaphoreSurface`, `+0x04` `maxQueueSize`,
/// `+0x08` `hNotificationMemory`, `+0x10` `notificationOffset`).
#[inline(never)]
fn post_alloc_mem_mapper(
    node: &Node,
    client: u32,
    parent: u32,
    object: u32,
    params: &[u8],
    owner: u64,
) -> Option<u32> {
    let par = find(client, parent)?;
    if params.len() < 24 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let h_semsurf = rd(params, 0);
    let max_queue_size = rd(params, 4);
    let handle = rd(params, 8);
    let offset = rd64(params, 16);
    if max_queue_size == 0
        || mem_mapper_semsurf(node, client, h_semsurf).is_none()
        || offset & 3 != 0
    {
        return Some(ST_INVALID_ARGUMENT);
    }
    let Some(semsurf_instance) = node.server.resource_instance_id(client, h_semsurf) else {
        return Some(ST_INVALID_OBJECT_HANDLE);
    };
    let Some(instance) = node.server.resource_instance_id(client, handle) else {
        return Some(ST_INVALID_OBJECT_HANDLE);
    };
    let Some(memory) = node.classes.memory.find(client, handle) else {
        return Some(ST_INVALID_ARGUMENT);
    };
    if offset.checked_add(4).is_none_or(|end| end > memory.size)
        || !matches!(
            memory.backing,
            Backing::System { .. }
                | Backing::UserPages { writable: true, .. }
                | Backing::Video { .. }
        )
    {
        return Some(ST_INVALID_ARGUMENT);
    }
    let notification = MemMapperNotification {
        handle,
        instance,
        offset,
    };
    let h_device = if par.class == 0x2080 {
        par.parent
    } else {
        parent
    };
    // One user may not take every mapper slot from the other tenants. The alloc runs in
    // the caller's ioctl, so the current uid is the caller's.
    let uid = unsafe { nv_rs_current_uid() };
    if !nv_rs_core::rmapi::memory::mem_mapper_owner_may_take(
        mm_uid_used(uid, false),
        MAX_MEM_MAPPERS,
        owner == KERNEL_MODESET_OWNER,
    ) {
        return Some(ST_NO_MEMORY);
    }
    let Some(idx) = mem_mappers().iter().position(|m| !m.used) else {
        return Some(ST_NO_MEMORY);
    };
    mem_mapper_set(
        idx,
        MemMapper {
            used: true,
            gpu: par.gpu,
            owner,
            uid,
            client,
            parent,
            object,
            h_device,
            h_semsurf,
            semsurf_instance,
            notification,
            notification_pending: false,
            queue: MemMapperQueue::with_max_size(max_queue_size),
        },
    );
    trace(
        b"alloc mem_mapper 0x00fe (client, obj, semsurf, qsz)\0",
        client,
        object,
        h_semsurf,
        max_queue_size,
    );
    Some(0)
}

#[inline(never)]
fn sync_dma_vas(g: &mut Ga10xGpu, root: u64) -> Result<(), u32> {
    g
        .fb_flush()
        .and_then(|()| g.mem.tlb_invalidate(root))
        .map_err(|_| ST_TIMEOUT)
}

/// Resolves the `NV_SEMAPHORE_SURFACE` backing record and slot count for a `MemMapper`.
#[inline(never)]
fn mem_mapper_semsurf(
    node: &Node,
    client: u32,
    h_semsurf: u32,
) -> Option<(nv_rs_core::rmapi::gpu::SemSurfEntry, u64)> {
    let en = node.classes.find(client, h_semsurf)?;
    if en.kind != nv_rs_core::rmapi::gpu::Kind::SemaphoreSurface {
        return None;
    }
    let rec = node.classes.find_semsurf(en.instance)?;
    let slots = node.classes.semsurf_slot_count(&rec)?;
    Some((rec, slots))
}

#[inline]
fn decode_mm_op(params: &[u8], off: usize) -> MemMapperNode {
    let raw_type = rd(params, off);
    match raw_type {
        1 => MemMapperNode {
            used: true,
            op_type: 1,
            next: 0,
            h_virt: rd(params, off + 0x08),
            h_phys: rd(params, off + 0x18),
            dma_flags: rd(params, off + 0x30) | 0x8000,
            kind_override: rd(params, off + 0x34),
            virt_off: rd64(params, off + 0x10),
            phys_off: rd64(params, off + 0x20),
            size: rd64(params, off + 0x28),
            ..MemMapperNode::EMPTY
        },
        2 => MemMapperNode {
            used: true,
            op_type: 2,
            next: 0,
            h_virt: rd(params, off + 0x08),
            h_phys: 0,
            dma_flags: rd(params, off + 0x20),
            kind_override: 0,
            virt_off: rd64(params, off + 0x10),
            phys_off: 0,
            size: rd64(params, off + 0x18),
            ..MemMapperNode::EMPTY
        },
        3 | 4 => MemMapperNode {
            used: true,
            op_type: raw_type as u8,
            next: 0,
            h_virt: rd(params, off + 0x08),
            h_phys: 0,
            dma_flags: 0,
            kind_override: 0,
            virt_off: rd64(params, off + 0x10),
            phys_off: 0,
            size: 0,
            ..MemMapperNode::EMPTY
        },
        _ => MemMapperNode::EMPTY,
    }
}

fn verify_mem_mapper_op(node: &Node, mm: MemMapper, op: &MemMapperNode) -> Result<(), u32> {
    if matches!(op.op_type, 3 | 4)
        && node.server.resource_instance_id(mm.client, mm.h_semsurf) != Some(mm.semsurf_instance)
    {
        return Err(ST_INVALID_OBJECT_HANDLE);
    }
    node.classes
        .verify_mem_mapper_op(mm.client, mm.h_semsurf, op)
        .map_err(|st| st.0)
}

#[inline(never)]
fn exec_mm_map(
    node: &mut Node,
    engine: &mut dyn Engine,
    mm: MemMapper,
    op: &MemMapperNode,
) -> Result<bool, u32> {
    let Some(Backing::Virtual {
        range: Some(ext), ..
    }) = node
        .classes
        .memory
        .find(mm.client, op.h_virt)
        .map(|m| m.backing)
    else {
        return Err(ST_INVALID_ARGUMENT);
    };
    if op.size == 0 || (op.virt_off & 0xfff) != 0 || (op.size & 0xfff) != 0 {
        return Err(ST_INVALID_ARGUMENT);
    }
    let (resolved_phys, ctx_off) = node
        .classes
        .resolve_memory_with_offset(mm.client, op.h_phys);
    let eff_phys_off = op
        .phys_off
        .checked_add(ctx_off)
        .ok_or(ST_INVALID_ARGUMENT)?;
    let phys = node
        .classes
        .memory
        .find(mm.client, resolved_phys)
        .ok_or(ST_INVALID_ARGUMENT)?;
    if eff_phys_off > phys.size || op.size > phys.size - eff_phys_off {
        return Err(ST_INVALID_ARGUMENT);
    }
    let span = (eff_phys_off & 0xfff)
        .checked_add(op.size)
        .and_then(|s| s.div_ceil(0x1000).checked_mul(0x1000))
        .ok_or(ST_INVALID_ARGUMENT)?;
    let va = ext
        .base
        .checked_add(op.virt_off)
        .ok_or(ST_INVALID_ARGUMENT)?;
    if va.checked_add(span - 1).is_none_or(|end| end > ext.last) {
        return Err(ST_INVALID_ARGUMENT);
    }

    let g = ga10x::get(mm.gpu).ok_or(ST_INVALID_STATE)?;
    let map = match prepare_ga10x_dma_map(
        node,
        g,
        mm.gpu,
        mm.client,
        mm.h_device,
        op.h_virt,
        op.h_phys,
        op.phys_off,
        op.size,
        op.dma_flags,
        va,
        None,
    ) {
        Ok(Some(map)) => map,
        Ok(None) => return Ok(true),
        Err((st, binding)) => {
            if let Some(binding) = binding {
                sync_dev_dir(node, mm.client, binding);
            }
            return classify_mm_map_result(Err((nv_rs_abi::NvStatus(st), true)));
        }
    };
    let (root, space_id, _) = map.binding;
    sync_dev_dir(node, mm.client, map.binding);
    let os = &mut crate::rmapi_node::memory_os::KernelOs;
    let pin = match node.admit_mem_mapper_dma_map(
        os,
        engine,
        mm.client,
        op.h_virt,
        mm.gpu,
        root,
        space_id,
        map.va,
        map.span,
        map.mem.gpu,
        map.mem.size,
        map.mem.backing,
    ) {
        Ok(pin) => pin,
        Err(st) => return classify_mm_map_result(Err((st, true))),
    };
    let outcome = ga10x::get(mm.gpu)
        .ok_or((ST_INVALID_STATE, 0, true))
        .and_then(|g| map_dma_ga10x(node, g, &map, op.h_phys, op.dma_flags, op.kind_override))
        .and_then(|mapped| {
            if mapped {
                Ok(())
            } else {
                Err((ST_INVALID_ARGUMENT, 0, true))
            }
        })
        .map_err(|(st, touched, confirmed)| (nv_rs_abi::NvStatus(st), touched, confirmed));
    node.complete_mem_mapper_dma_map(os, engine, pin, map.dma_sparse, outcome)
}

/// Executes one decoded `MemMapperNode` without blocking the RM API node lock.
#[inline(never)]
fn exec_mm_op(
    node: &mut Node,
    engine: &mut dyn Engine,
    mm: MemMapper,
    op: &MemMapperNode,
    signaled: &mut bool,
) -> Result<bool, u32> {
    verify_mem_mapper_op(node, mm, op)?;
    if op.op_type == 1 {
        let result = exec_mm_map(node, engine, mm, op);
        if matches!(result, Ok(false)) {
            if let Some(g) = ga10x::get(mm.gpu) {
                crate::ga10x_events::arm(g);
            }
        }
        return result;
    }
    let g = ga10x::get(mm.gpu).ok_or(ST_INVALID_STATE)?;
    match op.op_type {
        // 2: UNMAP
        2 => {
            let ext = match node
                .classes
                .memory
                .find(mm.client, op.h_virt)
                .map(|m| m.backing)
            {
                Some(nv_rs_core::rmapi::memory::Backing::Virtual {
                    range: Some(ext), ..
                }) => ext,
                _ => return Err(ST_INVALID_ARGUMENT),
            };
            if op.size == 0 || (op.virt_off & 0xfff) != 0 || (op.size & 0xfff) != 0 {
                return Err(ST_INVALID_ARGUMENT);
            }
            let Some(va) = ext.base.checked_add(op.virt_off) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            let Some(end_incl) = va.checked_add(op.size - 1) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            if va < ext.base || end_incl > ext.last {
                return Err(ST_INVALID_ARGUMENT);
            }
            let Some(unmap) =
                prepare_ga10x_dma_unmap(node, g, mm.client, mm.h_device, op.h_virt, 0, va, op.size)
            else {
                return Ok(true);
            };
            // Live RMAPI DMA mappings must be unmapped via NV04_UNMAP_MEMORY_DMA.
            node.check_mem_mapper_dma_ownership(
                mm.client,
                op.h_virt,
                mm.gpu,
                unmap.root,
                unmap.space_id,
                unmap.va..unmap.end,
            )
            .map_err(|st| st.0)?;
            let result = unmap_dma_ga10x_no_flush(g, &unmap);
            sync_dma_vas(g, unmap.root)?;
            result.map_err(|_| ST_NO_MEMORY)?;
            Ok(true)
        }
        // 3: SEMAPHORE_WAIT (non-blocking check; lowers monitoredFenceThreshold on block)
        3 => {
            let sem_idx = u64::from(op.h_virt);
            let wait_val = op.virt_off;
            let Some((rec, slots)) = mem_mapper_semsurf(node, mm.client, mm.h_semsurf) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            if sem_idx >= slots {
                return Err(ST_INVALID_ARGUMENT);
            }
            let mut cur = match node.classes.read_semsurf_value(
                &rec,
                sem_idx,
                &mut crate::rmapi_node::memory_os::KernelOs,
            ) {
                Ok(v) => v,
                Err(st) if st == nv_rs_core::rmapi::status::BUSY_RETRY => {
                    crate::ga10x_events::arm(g);
                    return Ok(false);
                }
                Err(_) => 0,
            };
            if cur < wait_val {
                // Lower Ampere+ monitoredFenceThreshold (+0x10) so the GPU immediately raises
                // a non-stall IRQ when it writes >= wait_val, then re-read cur to close any race.
                let st = node.classes.lower_semsurf_threshold(
                    &rec,
                    sem_idx,
                    wait_val,
                    &mut crate::rmapi_node::memory_os::KernelOs,
                );
                if st != nv_rs_core::rmapi::status::OK {
                    return Err(st.0);
                }
                core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                cur = match node.classes.read_semsurf_value(
                    &rec,
                    sem_idx,
                    &mut crate::rmapi_node::memory_os::KernelOs,
                ) {
                    Ok(v) => v,
                    Err(st) if st == nv_rs_core::rmapi::status::BUSY_RETRY => {
                        crate::ga10x_events::arm(g);
                        return Ok(false);
                    }
                    Err(_) => 0,
                };
            }
            if cur >= wait_val {
                node.classes.update_semsurf_threshold(
                    &rec,
                    sem_idx,
                    &mut crate::rmapi_node::memory_os::KernelOs,
                );
                Ok(true)
            } else {
                crate::ga10x_events::arm(g);
                Ok(false)
            }
        }
        // 4: SEMAPHORE_SIGNAL
        4 => {
            let sem_idx = u64::from(op.h_virt);
            let sig_val = op.virt_off;
            let Some((rec, slots)) = mem_mapper_semsurf(node, mm.client, mm.h_semsurf) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            if sem_idx >= slots {
                return Err(ST_INVALID_ARGUMENT);
            }
            if let Err(st) = node.classes.write_semsurf_value(
                &rec,
                sem_idx,
                sig_val,
                &mut crate::rmapi_node::memory_os::KernelOs,
            ) {
                return Err(if st == nv_rs_core::rmapi::status::BUSY_RETRY {
                    ST_BUSY_RETRY
                } else {
                    ST_INVALID_STATE
                });
            }
            crate::ga10x_events::arm(g);
            *signaled = true;
            Ok(true)
        }
        _ => Err(ST_INVALID_ARGUMENT),
    }
}

/// Drains ready queued operations on `MEM_MAPPERS[idx]`. Returns `(signaled_any, still_pending)`.
#[inline(never)]
fn pump_mem_mapper(
    node: &mut Node,
    engine: &mut dyn Engine,
    idx: usize,
    remaining: &mut usize,
) -> (bool, bool) {
    let mm = mem_mappers()[idx];
    if !mm.used {
        return (false, false);
    }
    if mm.queue.q_head == 0 {
        return (false, publish_mem_mapper_failure(node, idx));
    }
    if ga10x::get(mm.gpu).is_none() {
        return (false, false);
    }
    let mut signaled = false;
    let pending = drain_mem_mapper(idx, remaining, |op| {
        exec_mm_op(node, engine, mm, op, &mut signaled)
    });
    (signaled, publish_mem_mapper_failure(node, idx) || pending)
}

fn drain_mem_mapper(
    idx: usize,
    remaining: &mut usize,
    mut exec: impl FnMut(&MemMapperNode) -> Result<bool, u32>,
) -> bool {
    while *remaining != 0 {
        let Some(&op) = mem_mappers()[idx].queue.peek(mm_pool()) else {
            break;
        };
        *remaining -= 1;
        let result = match exec(&op) {
            Err(ST_BUSY_RETRY) => Ok(false),
            other => other,
        };
        let mm = &mut mem_mappers()[idx];
        if !mm
            .queue
            .apply_op_outcome(mm_pool(), mm_pending_count(), result)
        {
            mm.notification_pending |= mm.queue.failed_status != 0;
            break;
        }
    }
    mem_mappers()[idx].queue.q_head != 0
}

fn fail_mem_mapper(idx: usize, status: u32) {
    let mm = &mut mem_mappers()[idx];
    mm.queue.failed_status = status;
    mm.notification_pending = true;
    mm_clear_queue(idx);
}

#[inline(never)]
fn publish_mem_mapper_failure(node: &Node, idx: usize) -> bool {
    let mm = &mut mem_mappers()[idx];
    let client = mm.client;
    let object = mm.object;
    mm.publish_failure(|notification, status| {
        let st = write_mem_mapper_status(node, client, notification, status);
        if st != 0 && st != ST_BUSY_RETRY {
            trace(
                b"mem_mapper failure notification (client, obj, failure, status)\0",
                client,
                object,
                status,
                st,
            );
        }
        st
    });
    mm.notification_pending
}

fn write_mem_mapper_status(
    node: &Node,
    client: u32,
    notification: MemMapperNotification,
    status: u32,
) -> u32 {
    let MemMapperNotification {
        handle,
        instance,
        offset,
    } = notification;
    if node.server.resource_instance_id(client, handle) != Some(instance) {
        return ST_INVALID_OBJECT_HANDLE;
    }
    let Some(memory) = node.classes.memory.find(client, handle) else {
        return ST_INVALID_OBJECT_HANDLE;
    };
    match memory.backing {
        Backing::System { pages, .. }
        | Backing::UserPages {
            pages,
            writable: true,
            ..
        } => {
            crate::rmapi_node::memory_os::KernelOs
                .kernel_write(memory.gpu, pages, offset, &status.to_le_bytes())
                .0
        }
        Backing::Video { .. } => {
            let Some((address, 4..)) = node.classes.memory.video_phys_at(&memory, offset) else {
                return ST_INVALID_STATE;
            };
            let Some(g) = ga10x::get(memory.gpu) else {
                return ST_INVALID_STATE;
            };
            g.mem.wr32(address, status);
            g.mem.rd32(address);
            0
        }
        _ => ST_INVALID_STATE,
    }
}

/// Pumps all `NV_MEMORY_MAPPER` instances with queued operations. Returns `(signaled_any, any_pending)`.
#[inline(never)]
fn pump_all_mem_mappers(
    node: &mut Node,
    engine: &mut dyn Engine,
    gpu_filter: Option<u32>,
    remaining: &mut usize,
) -> (bool, bool) {
    let mut next_slot = match gpu_filter {
        Some(id) => ga10x::get(id).map_or(0, |gpu| gpu.mem_mapper_next_slot),
        None => unsafe { MM_PUMP_CURSOR },
    };
    let result = pump_mapper_slots(
        &mut next_slot,
        MAX_MEM_MAPPERS,
        remaining,
        |slot, remaining| {
            let mm = mem_mappers()[slot];
            if !mm.used || (mm.queue.q_head == 0 && !mm.notification_pending) {
                return (false, false);
            }
            if gpu_filter.is_some_and(|id| id != mm.gpu) {
                return (false, true);
            }
            pump_mem_mapper(node, engine, slot, remaining)
        },
    );
    match gpu_filter {
        Some(id) => {
            if let Some(gpu) = ga10x::get(id) {
                gpu.mem_mapper_next_slot = next_slot;
            }
        }
        None => unsafe { MM_PUMP_CURSOR = next_slot },
    }
    result
}

/// Handles host-side `NV_MEMORY_MAPPER` (`0x00fe`) controls:
/// - `0x00fe_0102` (`NV00FE_CTRL_CMD_RESIZE_QUEUE`, 4 B)
/// - `0x00fe_0101` (`NV00FE_CTRL_CMD_SUBMIT_OPERATIONS`, 229,392 B = `0x3_8010`)
#[inline(never)]
fn handle_mem_mapper_ctrl(
    node: &mut Node,
    engine: &mut dyn Engine,
    owner: u64,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<u32> {
    let idx = mem_mappers()
        .iter()
        .position(|m| m.used && m.client == client && m.object == object)?;
    let mm = mem_mappers()[idx];
    if mm.owner != owner {
        return None;
    }
    if cmd == 0x00fe_0102 {
        if params.len() < 4 {
            return Some(ST_INVALID_ARGUMENT);
        }
        let new_sz = rd(params, 0);
        if new_sz == 0 {
            return Some(ST_INVALID_ARGUMENT);
        }
        mem_mappers()[idx].queue.max_queue_size = new_sz;
        return Some(0);
    }
    // 0x00fe_0101: NV00FE_CTRL_CMD_SUBMIT_OPERATIONS
    // +0x00000: operationsCount (u32, <= 0x1000)
    // +0x00008: operations[4096] (stride 0x38 = 56 bytes)
    // +0x38008: operationsProcessedCount (u32, output)
    if params.len() < 0x3_800c {
        return Some(ST_INVALID_ARGUMENT);
    }
    let ops_count = rd(params, 0);
    if ops_count > 0x1000 {
        return Some(ST_INVALID_ARGUMENT);
    }
    // Drain any previously queued ops that are now ready before processing this batch.
    let mut remaining = MAX_MM_OPS_PER_DRAIN;
    let (mut signaled_any, mut queueing) = pump_mem_mapper(node, engine, idx, &mut remaining);
    if mem_mappers()[idx].queue.failed_status != 0 {
        let st = mem_mappers()[idx].queue.failed_status;
        wr(params, 0x3_8008, 0);
        return Some(st);
    }
    ga10x::get(mm.gpu)?;
    let mut processed: u32 = 0;
    let mut ret_st: u32 = 0;
    for i in 0..(ops_count as usize) {
        let off = 8 + i * 56;
        let mut op = decode_mm_op(params, off);
        if op.op_type == 0 {
            ret_st = ST_INVALID_ARGUMENT;
            break;
        }
        node.classes
            .stamp_mem_mapper_op(mm.client, mm.h_semsurf, &mut op);
        queueing |= remaining == 0;
        if queueing {
            if let Err(st) = verify_mem_mapper_op(node, mm, &op) {
                ret_st = st;
                break;
            }
            if !mm_push(idx, op) {
                ret_st = ST_NO_MEMORY;
                break;
            }
            processed += 1;
            continue;
        }
        remaining -= 1;
        match exec_mm_op(node, engine, mm, &op, &mut signaled_any) {
            Ok(true) => {
                processed += 1;
            }
            Ok(false) => {
                if !mm_push(idx, op) {
                    ret_st = ST_NO_MEMORY;
                    break;
                }
                queueing = true;
                processed += 1;
            }
            Err(st) => {
                ret_st = st;
                break;
            }
        }
    }
    wr(params, 0x3_8008, processed);
    if signaled_any || queueing {
        let (fired_any, still_waiting) =
            poll_semsurf_waiters_and_queue(node, engine, None, &mut remaining);
        if fired_any && owner == KERNEL_MODESET_OWNER {
            schedule_engine_events_now();
        } else if still_waiting {
            unsafe extern "C" {
                fn nv_rs_rmapi_engine_events_later();
            }
            unsafe { nv_rs_rmapi_engine_events_later() };
        }
    }
    trace(
        b"mem_mapper submit 0x00fe0101 (obj, ops, processed, st)\0",
        object,
        ops_count,
        processed,
        ret_st,
    );
    Some(ret_st)
}

/// Sparsifies the GPU page tables covering a newly allocated `FLAG_SPARSE` virtual range
/// (`NVOS32_ALLOC_FLAGS_SPARSE`, `0x50a0` via `RM_ALLOC` or `VID_HEAP` `ALLOC_SIZE`).
#[inline(never)]
fn post_alloc_virtual_sparse(
    node: &mut Node,
    client: u32,
    raw_parent: u32,
    handle: u32,
) -> Option<(u32, bool)> {
    let mem = node.classes.memory.find(client, handle)?;
    let (explicit_space, range) = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Virtual {
            space,
            range: Some(ext),
            sparse: true,
            ..
        } => (space, ext),
        _ => return None,
    };
    let g = ga10x::get(mem.gpu)?;
    let (space, dev_default_handle) =
        if explicit_space != 0 && objs::vas_root(g, client, explicit_space).is_some() {
            (explicit_space, None)
        } else if let Some(dev) = find(client, raw_parent) {
            let device = if dev.class == 0x2080 {
                dev.parent
            } else {
                raw_parent
            };
            let dev_space_id = node.classes.device_default_space_id(client, device);
            match objs::ensure_device_vas_kernel_side(g, client, device, dev_space_id) {
                Ok((0, _)) => (device, Some(device)),
                Ok((st, _)) => return Some((st, true)),
                Err(e) => return Some((status(Err(e)), true)),
            }
        } else {
            (explicit_space, None)
        };
    let root = objs::vas_root(g, client, space)?;
    if let Some(dev_h) = dev_default_handle {
        let _ = node.classes.set_device_default_directory(
            client,
            dev_h,
            Some(nv_rs_core::rmapi::channel::PageDir {
                address: root,
                entries: 512,
                sysmem: false,
            }),
        );
    }
    let len = range.last.saturating_sub(range.base).saturating_add(1);
    let fail_st = if g.mem.sparsify_range(root, range.base, len).is_err() {
        Some(ST_NO_MEMORY)
    } else if g.fb_flush().is_err() || g.mem.tlb_invalidate(root).is_err() {
        Some(ST_INVALID_STATE)
    } else {
        None
    };
    if let Some(st) = fail_st {
        // Only allow the caller to drop the VA reservation when every partial sparse
        // entry has been cleared, flushed, and TLB-invalidated; otherwise keep the VA
        // range reserved so it cannot be reused while stale sparse PTEs remain live.
        let safe_to_drop = g.mem.unsparsify_range(root, range.base, len).is_ok()
            && g.fb_flush().is_ok()
            && g.mem.tlb_invalidate(root).is_ok();
        return Some((st, safe_to_drop));
    }
    trace(
        b"sparse virtual alloc -> GA10x PT (handle, va_hi, pages, space)\0",
        handle,
        (range.base >> 32) as u32,
        (len >> 12) as u32,
        space,
    );
    Some((0, true))
}

/// Clears sparse PDE/PTE entries back to `0` (`INVALID`) before freeing a `FLAG_SPARSE`
/// `0x50a0` virtual range on a GA10x GPU. Returns `Some(ST_NO_MEMORY)` if splitting a partial
/// sparse PDE/PTE fails so the caller preserves the reservation and can retry.
#[inline(never)]
fn pre_free_virtual_sparse(
    node: &Node,
    client: u32,
    raw_parent: u32,
    handle: u32,
    owner: u64,
) -> Option<u32> {
    let mem = node.classes.memory.find(client, handle)?;
    let (explicit_space, range) = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Virtual {
            space,
            range: Some(ext),
            sparse: true,
            ..
        } => (space, ext),
        _ => return None,
    };
    if find_root(mem.gpu, client).is_none_or(|r| r.owner != owner) {
        return None;
    }
    let g = ga10x::get(mem.gpu)?;
    let space = if explicit_space != 0 && objs::vas_root(g, client, explicit_space).is_some() {
        explicit_space
    } else if let Some(dev) = find(client, raw_parent) {
        if dev.class == 0x2080 {
            dev.parent
        } else {
            raw_parent
        }
    } else {
        explicit_space
    };
    let (root, vas_space_id) = objs::vas_root_and_space_id(g, client, space)?;
    let node_space_id = node
        .classes
        .resolve_space_id(client, explicit_space, raw_parent, handle);
    if node
        .classes
        .has_other_sparse_virtual_ref(
            client,
            handle,
            mem.gpu,
            explicit_space,
            root,
            node_space_id,
            range,
            mem.duped,
        )
        .is_some()
    {
        return None;
    }
    let receipt_space_id = if vas_space_id != 0 {
        vas_space_id
    } else {
        node_space_id
    };
    let len = range.last.saturating_sub(range.base).saturating_add(1);
    let res = g.mem.unsparsify_range(root, range.base, len);
    let flush_ok = g.fb_flush().is_ok();
    let tlb_ok = g.mem.tlb_invalidate(root).is_ok();
    if res.is_err() {
        Some(ST_NO_MEMORY)
    } else {
        if flush_ok && tlb_ok {
            record_pre_unmapped_dma(mem.gpu, root, receipt_space_id, range.base, len);
        }
        None
    }
}

/// The classes that live in GSP-RM on Turing–Blackwell GPUs (nvdriver keeps a placeholder for the handle).
fn gsp_only(class: u32) -> bool {
    matches!(class, 0xa06c | 0x9067 | 0x9072 | 0x2081 | 0x9096)
        || is_gsp_channel_class(class)
        || is_gsp_gr_class(class)
        || is_gsp_copy_class(class)
        || is_gsp_2d_i2m_class(class)
        || is_gsp_display_class(class)
        || is_gsp_sync_export_class(class)
        || is_gsp_media_class(class)
}

/// The mirror of an allocation; `Some(status)` when it concerned a GA10x GPU (non-zero: the escape fails).
#[inline(never)]
fn post_alloc(
    node: &mut Node,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
    owner: u64,
) -> Option<u32> {
    let mirror = |gpu: u32| Mirror {
        used: true,
        zbc_mutated: false,
        gpu,
        owner,
        client,
        parent,
        object,
        class,
        engine_id: 0,
        descendant_alloc_key: 0,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        next: 0,
    };
    match class {
        0x80 => {
            let gpu = node.classes.find(client, object)?.gpu_id;
            let g = ga10x::get(gpu)?;
            let need = 1 + usize::from(find_root(gpu, client).is_none());
            if !has_mirror_slots(need) {
                return Some(ST_NO_MEMORY);
            }
            if !ensure_client(g, client, owner) {
                return Some(ST_INVALID_STATE);
            }
            // NV0080_ALLOC_PARAMETERS (56 bytes): GSP-RM has one device (deviceId = 0).
            // Preserve hClientShare when it refers to this client or another client already
            // mirrored on this GPU (e.g. NVENC/NVDEC self-share `hClientShare == client` for
            // a per-device default VA space, matching `deviceConstruct_IMPL`).
            let p = scratch(56);
            fw::copy(p, params);
            wr(p, 0, 0);
            let h_share = rd(p, 4);
            if h_share != 0 && h_share != client && find_root(gpu, h_share).is_none() {
                wr(p, 4, 0);
            }
            let (h_tgt_cli, h_tgt_dev) = (rd(p, 8), rd(p, 12));
            if h_tgt_cli != 0 && !find(h_tgt_cli, h_tgt_dev).is_some_and(|m| m.gpu == gpu) {
                wr(p, 8, 0);
                wr(p, 12, 0);
            }
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc device (client, hClientShare, flags, vaMode)\0",
                client,
                rd(params, 4),
                rd(params, 16),
                rd(params, 48),
            );
            trace(
                b"alloc device (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(gpu)).err().unwrap_or(0))
        }
        0x2080 => {
            let dev = find(client, parent)?;
            let g = ga10x::get(dev.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let p = scratch(4); // NV2080_ALLOC_PARAMETERS: subDeviceId 0
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc subdevice (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(dev.gpu)).err().unwrap_or(0))
        }
        // FERMI_VASPACE_A: forwarded with the user's parameters (NV_VASPACE_ALLOCATION_PARAMETERS, 0x38 bytes). One
        // UVM will own (flags IS_EXTERNALLY_OWNED 0x8) gets its page directory from UVM later
        // (NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY); any other gets the kernel side's, with GSP-RM's reserved range.
        0x90f1 => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let p = scratch(0x38);
            let n = params.len().min(0x38);
            fw::copy(&mut p[..n], &params[..n]);
            let flags = rd(p, 4);
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc VA space (client, object, flags, status)\0",
                client,
                object,
                flags,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            if let Err(st) = record(g, mirror(par.gpu)) {
                return Some(st);
            }
            if flags & 0x8 == 0 {
                let space_id = node.classes.space_id_of(client, object);
                let k = objs::vas_kernel_side(g, client, parent, object, space_id);
                trace(
                    b"VA space directories (object, root, status)\0",
                    object,
                    k.map_or(0, |(_, root)| (root >> 12) as u32),
                    err(k.map(|(st, _)| st)),
                    0,
                );
                if k.map(|(st, _)| st) != Ok(0) {
                    // Only release kernel-side VA tables if GSP-RM confirmed freeing the VA space;
                    // otherwise keep any retained PD root until client free / GPU stop.
                    let freed = rm_free_confirmed(g.rm_free(client, parent, object));
                    drop_subtree(&mut node.gpu_nice, Some(g), freed, par.gpu, client, object);
                    return Some(status(k.map(|(st, _)| st)).max(ST_INVALID_STATE));
                }
                if let Ok((0, root)) = k {
                    if root != 0 {
                        let _ = node.classes.set_split_vas_directory(
                            client,
                            object,
                            Some(nv_rs_core::rmapi::channel::PageDir {
                                address: root,
                                entries: 512,
                                sysmem: false,
                            }),
                        );
                    }
                }
            }
            Some(0)
        }
        // Channel group, context share, channel, compute/3D/2D/I2M, copy, SW display, and video/media objects:
        // GSP-RM's, with the kernel-side parts.
        c if matches!(c, 0xa06c | 0x9067 | 0x9072)
            || is_gsp_channel_class(c)
            || is_gsp_gr_class(c)
            || is_gsp_copy_class(c)
            || is_gsp_2d_i2m_class(c)
            || is_gsp_media_class(c) =>
        {
            let Some(par) = find(client, parent) else {
                // a GSP-RM placeholder without a GSP-RM parent: refuse it rather than leave a handle with no object
                return node
                    .classes
                    .find(client, object)
                    .filter(|e| ga10x::is_ga10x(e.gpu_id))
                    .map(|_| ST_INVALID_STATE);
            };
            let g = ga10x::get(par.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let len = params.len().min(0x400);
            let p = scratch(len);
            // An R620+ userspace sends a 376-byte `NV_CHANNEL_ALLOC_PARAMS` (`hHandleVASpace` at +0x20);
            // toward 580 GSP-RM the kernel-side channel path reads the R580 layout, so translate it first.
            // 615's struct has the same size and is GSP-RM's own (`objs::channel_layout`).
            let r620_alloc = !g.gmc()
                && is_gsp_channel_class(class)
                && params.len() == nv_rs_core::rmapi::r620_translate::SIZE_620_CHANNEL_ALLOC;
            if is_gsp_channel_class(class) {
                trace(
                    b"channel alloc params (bytes, R620 struct, userspace major, +0x20)\0",
                    params.len() as u32,
                    u32::from(r620_alloc),
                    node.negotiated_major(owner).unwrap_or(0),
                    rd(params, 0x20),
                );
                trace(
                    b"channel alloc params (+0x24, +0x40, +0x44, +0x48)\0",
                    rd(params, 0x24),
                    rd(params, 0x40),
                    rd(params, 0x44),
                    rd(params, 0x48),
                );
            }
            if r620_alloc {
                if nv_rs_core::rmapi::r620_translate::channel_alloc_r620_to_580(params, p).is_err()
                {
                    return Some(ST_INVALID_ARGUMENT);
                }
            } else {
                fw::copy(p, &params[..len]);
            }
            let r = if class == 0xa06c {
                objs::tsg_alloc(g, client, parent, object, p)
            } else if class == 0x9067 {
                objs::ctxshare_alloc(g, client, parent, object, p)
            } else if is_gsp_channel_class(class) {
                channel(node, g, client, parent, object, class, p)
            } else if is_gsp_gr_class(class) || matches!(class, 0x902d | 0xa040 | 0xa140) {
                match subdevice_of(client, par.gpu) {
                    Some(sub) => objs::gr_object_alloc(g, client, sub, parent, object, class, p),
                    None => Ok(ST_INVALID_STATE),
                }
            } else if is_gsp_media_class(class) {
                match subdevice_of(client, par.gpu) {
                    Some(sub) => objs::media_object_alloc(g, client, sub, parent, object, class, p),
                    None => Ok(ST_INVALID_STATE),
                }
            } else {
                g.rm_alloc(client, parent, object, class, p)
            };
            trace(
                b"alloc (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            // back to the caller: the context share's subcontext id, a channel's ChID only (the kernel-side fields
            // of NV_CHANNEL_ALLOC_PARAMS stay ours, as with NVIDIA's kernel side)
            if is_gsp_channel_class(class) {
                let from = objs::channel_layout(g).cid;
                let at = if r620_alloc {
                    nv_rs_core::rmapi::r620_translate::CHANNEL_620_CID
                } else {
                    from
                };
                if params.len() >= at + 4 {
                    wr(params, at, rd(p, from));
                }
                if let Some(dev) = node.classes.ancestor_device(client, object) {
                    if let Some(root) = objs::vas_root(g, client, dev.handle) {
                        objs::bind_vas_space_id(g, client, dev.handle, dev.default_space_id);
                        let _ = node.classes.set_device_default_directory(
                            client,
                            dev.handle,
                            Some(nv_rs_core::rmapi::channel::PageDir {
                                address: root,
                                entries: 512,
                                sysmem: false,
                            }),
                        );
                    }
                }
            } else if class == 0x9067 {
                wr(params, 8, rd(p, 8));
            }
            let (engine_id, alloc_key) =
                resolve_descendant_engine_id(g, par.gpu, client, parent, class, params);
            let mut m = mirror(par.gpu);
            m.engine_id = engine_id;
            m.descendant_alloc_key = alloc_key;
            if let Err(st) = record(g, m) {
                return Some(st);
            }
            if class == 0xa06c {
                let eng_type = if params.len() >= 16 {
                    rd(params, 12)
                } else {
                    1
                };
                if let Some(policy) =
                    crate::rmapi_node::on_tsg_alloc(node, par.gpu, client, object, eng_type)
                {
                    // GFXP and CILP need preemption context buffers that gr_object_alloc never promotes (CUDA
                    // gets MAIN, PM, PATCH); with them set, GSP-RM refused the group's next compute object with
                    // NV_ERR_INSUFFICIENT_RESOURCES and every CUDA context failed on a TU104.
                    node.gpu_nice
                        .set_tsg_channel_preempt_supported(client, object, false);
                    let (sched_outcome, _, _) =
                        apply_tsg_policy_ga10x(g, client, object, &policy, true, false, false);
                    if sched_outcome == nv_rs_core::gpu_nice::SchedSyncOutcome::Applied {
                        node.gpu_nice.confirm_tsg_applied(client, object, policy);
                    } else if sched_outcome
                        == nv_rs_core::gpu_nice::SchedSyncOutcome::PartialUnknown
                    {
                        node.gpu_nice
                            .mark_tsg_partial_unknown(client, object, policy);
                    } else {
                        node.gpu_nice.mark_tsg_needs_sync(client, object);
                    }
                } else if !GPU_NICE_FULL_NOTED.swap(true, core::sync::atomic::Ordering::Relaxed) {
                    // gpu_nice is full (more processes than it tracks, or several busy GPUs): the group keeps
                    // GSP-RM's default schedule, as with the stock driver. ponytail: said once per load
                    crate::ga10x_gsp::note(
                        g.pci,
                        b"gpu_nice: no room to track a channel group, it keeps the default schedule (client, object)\0",
                        u64::from(client),
                        u64::from(object),
                        0,
                        0,
                    );
                }
            } else if is_gsp_channel_class(class) && par.class == 0xa06c {
                let _ = crate::rmapi_node::on_channel_alloc(
                    &mut node.gpu_nice,
                    client,
                    parent,
                    object,
                    false,
                );
            } else if is_gsp_gr_class(class) {
                if let Some(tsg) = g.objs.channel_tsg(client, parent) {
                    if tsg != 0 {
                        let is_compute = (class & 0xff) == 0xc0;
                        if let Some((subdev, _, _)) = node
                            .gpu_nice
                            .attach_gr_object(client, tsg, parent, is_compute)
                        {
                            if subdev == 0
                                || (!node.classes.find(client, subdev).is_some_and(|e| {
                                    e.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice
                                        && e.gpu_id == par.gpu
                                }) && !is_live_subdevice(client, par.gpu, subdev))
                            {
                                let resolved = node
                                    .classes
                                    .first_subdevice_for_gpu(client, Some(par.gpu))
                                    .or_else(|| subdevice_of(client, par.gpu))
                                    .filter(|&s| s != 0)
                                    .unwrap_or(0);
                                node.gpu_nice.set_tsg_subdevice(client, tsg, resolved);
                            }
                        }
                    }
                }
            }
            Some(0)
        }
        // Events (NV01_EVENT 0x05, NV01_EVENT_OS_EVENT 0x79, KERNEL_CALLBACK 0x78/0x7e) and the
        // debugger (GT200_DEBUGGER) below GSP-RM objects: forwarded as NVIDIA's kernel side does
        // (an event's OS-event / callback pointer stays kernel-side: data 0). `NV01_EVENT` (0x05)
        // names its concrete event class (typically 0x79) in `params[8..12]`. An event GSP-RM
        // refuses keeps nvdriver's own answer.
        0x05 | 0x78 | 0x79 | 0x7e | 0x83de => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            let is_event = class != 0x83de;
            let eff_class = if class == 0x05 && params.len() >= 12 {
                let inner = rd(params, 8);
                if inner != 0 {
                    inner
                } else {
                    0x79
                }
            } else {
                class
            };
            // 580.196.07 `eventConstruct_IMPL` (`0x327d50..0x327d7c`): on GSP-client GPUs,
            // non-stall Subdevice events (`NV01_EVENT_NONSTALL_INTR`, `0x0800_0000`, e.g. GR0,
            // CE, video, and `FIFO_EVENT_MTHD` `0x23`) are 100% host-side and NEVER send an
            // RPC to GSP-RM. Skipping GSP-RM eliminates ~400 sync alloc/free RPCs/sec in Vulkan.
            let is_subdev_nonstall = is_event
                && par.class == 0x2080
                && params.len() >= 16
                && (rd(params, 12) & 0x0800_0000) != 0;
            // Every event arms the GPU's event IRQ, not only non-stall and display ones: GSP-RM
            // posts forwarded events back as `EVENT_POST_EVENT`, read from the MSGQ by the IRQ's
            // GSP slot or the deferred retry, which skips GPUs whose events are off.
            if is_event {
                crate::ga10x_events::arm(g);
            }
            if is_subdev_nonstall {
                return Some(0);
            }
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let len = params.len().min(0x400);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            if is_event && len >= 0x18 {
                if rd(p, 4) == 0 {
                    wr(p, 4, parent);
                }
                wr(p, 0x10, 0);
                wr(p, 0x14, 0);
                // As NVIDIA's GSP client does (`NV_RM_RPC_ALLOC_EVENT` on FW clients, 580.196.07
                // through 621.73.04): with `NV01_EVENT_CLIENT_RM` GSP-RM posts the event back to the
                // client RM as `EVENT_POST_EVENT` (hClient, hEvent; `_kgspRpcPostEvent`), which the
                // posted-event path delivers. Without it the compute object's SM-exception notifiers
                // never reach libcuda, and a CUDA trap, breakpoint or misaligned-address fault leaves
                // it waiting forever.
                wr(p, 0x0c, rd(p, 0x0c) | nv_rs_core::rmapi::event::FLAG_CLIENT_RM);
            }
            let r = g.rm_alloc(client, parent, object, eff_class, p);
            trace(
                b"alloc event / debugger (client, object, class, status)\0",
                client,
                object,
                eff_class,
                err(r),
            );
            if r != Ok(0) {
                return Some(if is_event { 0 } else { status(r) });
            }
            Some(
                record(
                    g,
                    Mirror {
                        class: eff_class,
                        ..mirror(par.gpu)
                    },
                )
                .err()
                .unwrap_or(0),
            )
        }
        // NV50_MEMORY_VIRTUAL (`0x50a0`): host-side in Node; sparsify GA10x page tables
        // immediately when `NVOS32_ALLOC_FLAGS_SPARSE` (`0x0400_0000`) is set.
        0x50a0 => post_alloc_virtual_sparse(node, client, parent, object).map(|(st, _)| st),
        // NV_MEMORY_MAPPER (`0x00fe`): 100% host-side in 580.196.07 (`memmapperConstruct_IMPL`).
        0x00fe => post_alloc_mem_mapper(node, client, parent, object, params, owner),
        // NV01_CONTEXT_DMA (`0x0002`): 100% host-side in 580.196.07 (`ctxdmaConstruct_IMPL`);
        // managed directly in `Node` + `disp_instmem_pa` with zero GSP-RM round-trips.
        0x0002 => None,
        // pure GSP-side objects below a mirrored device / subdevice / display:
        // NV2081_BINAPI, KEPLER_DEVICE_VGPU (0xa080, Open-IOV / VGX vGPU config),
        // Display RM classes (0x0073 DispCommon, NvDisplay *70, DispSfUser *71,
        // DispCapabilities *73, Core/Window/WindowImm/CursorImm channels, DispSw, AnyChannel),
        // and ZBC (0x9096).
        c if c == 0x2081 || c == 0xa080 || is_gsp_display_class(c) || is_gsp_sync_export_class(c) => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            if is_disp_channel_class(class) {
                let pb_st = set_disp_channel_pushbuf(g, node, par.gpu, client, class, params);
                trace(
                    b"disp channel pushbuf 0x20800a58 (class, inst, status)\0",
                    class,
                    if params.len() >= 4 { rd(params, 0) } else { 0 },
                    pb_st,
                    0,
                );
                if pb_st != 0 {
                    return Some(if pb_st == 0xffff {
                        ST_INVALID_STATE
                    } else {
                        pb_st
                    });
                }
            }
            let len = params.len().min(1024);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc display/sync/binapi (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            fw::copy(&mut params[..len], p);
            Some(record(g, mirror(par.gpu)).err().unwrap_or(0))
        }
        // `0xde` on a GPU with an RUSD buffer: the allocation's `polledDataMask` (`NV00DE_ALLOC_PARAMETERS`)
        rusd::CLASS => {
            let gpu = node.classes.rusd.object_gpu(client, object)?;
            let mask = if params.len() >= 8 {
                rd64(params, 0)
            } else {
                0
            };
            let st = node
                .classes
                .rusd
                .alloc_poll(client, object, mask, rusd_send);
            trace(
                b"RUSD object (client, object, mask lo, status)\0",
                client,
                object,
                mask as u32,
                st.0,
            );
            rusd_refresh_gpu(node, gpu);
            Some(st.0)
        }
        c if gsp_only(c) => None,
        _ => None,
    }
}

/// Before nvdriver frees `client`'s object `object` (not a GSP-RM one): a GA10x channel that uses it as USERD or
/// error notifier is freed first, in GSP-RM and here, as stock RM frees a channel with its error notifier
/// (`refAddDependant`): GSP-RM must never keep the address of frames that go back to the allocator. `Some(status)`:
/// GSP-RM refused a channel's free; the free of the memory fails with it, and its frames stay. Only on the GPUs where
/// the caller (`owner`, the file) owns `client`: this runs before nvdriver's own checks, so another file's client is
/// left to them.
#[inline(never)]
fn free_memory_users(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    owner: u64,
    object: u32,
) -> Option<u32> {
    let mut gpus = [u32::MAX; 8];
    let mut n = 0;
    for r in active_roots() {
        if r.used && r.client == client && r.owner == owner && n < gpus.len() {
            gpus[n] = r.gpu;
            n += 1;
        }
    }
    for &gpu in &gpus[..n] {
        let Some(g) = ga10x::get(gpu) else { continue };
        while let Some((chan, tsg)) = objs::channel_using_memory(g, client, object) {
            let r = g.rm_free(client, tsg, chan);
            trace(
                b"free channel before its memory (channel, memory, status)\0",
                chan,
                object,
                err(r),
                0,
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            drop_subtree(gpu_nice, Some(&mut *g), true, gpu, client, chan);
            objs::obj_free(g, client, chan);
        }
    }
    None
}

/// The kernel side of an `RM_FREE` of `object` (not a client) below `parent`: its callbacks and memory mappers go, and
/// GSP-RM frees it if it is mirrored. Then its mirrors go, and its kernel-side state once GSP-RM confirmed; after a
/// refusal or an RPC error the mirrors stay unless `drop_on_failure`. A mirror whose GPU is gone just goes. Returns
/// GSP-RM's answer; `None` when no free went to GSP-RM.
#[inline(never)]
fn rm_free_object(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    root: u32,
    parent: u32,
    object: u32,
    drop_on_failure: bool,
) -> Option<Result<u32, i32>> {
    // Cancel any queued or in-flight `0x78`/`0x7e` callbacks for this object before
    // returning to the caller.
    crate::ga10x_events::SEMSURF_KCB.cancel(root, object);
    if kcb_may_exist(root, object) {
        purge_deferred_kcbs(root, object);
        ga10x::each_active(|g| {
            g.ev.cancel_kernel_cb(root, object);
        });
        kcb_track_remove(root, object);
    }
    // host-side state keyed by `object`: `NV01_CONTEXT_DMA` (`0x0002`) and `NV_MEMORY_MAPPER` (`0x00fe`) live
    // host-side in 580.196.07
    drop_mem_mapper(root, object);
    let Some(m) = find(root, object) else {
        if disp_bind_may_have_client(root) {
            ga10x::each_active(|g| {
                if g.disp_instmem_pa != 0 && g.disp_binds_hi != 0 {
                    disp_instmem_unbind_all(g, root, object);
                }
            });
        }
        if modeset_may_have_client(root) {
            if let Some(root_m) = find_root_by_client(root) {
                purge_and_unbind_modeset(ga10x::get(root_m.gpu), root, object);
            } else {
                purge_and_unbind_modeset(None, root, object);
            }
        }
        return None;
    };
    let Some(g) = ga10x::get(m.gpu) else {
        drop_subtree(gpu_nice, None, false, m.gpu, root, object);
        return None;
    };
    let r = g.rm_free(root, parent, object);
    trace(
        b"free (client, object, class, status)\0",
        root,
        object,
        m.class,
        err(r),
    );
    if r == Ok(0) {
        if g.disp_instmem_pa != 0 && g.disp_binds_hi != 0 {
            disp_instmem_unbind_all(g, root, object);
        }
        if modeset_may_have_client(root) {
            purge_and_unbind_modeset(Some(g), root, object);
        }
    }
    // kernel-side state (and memory) goes only once GSP-RM freed the object; after a failure GSP-RM may still use it,
    // so that stays (a leak, not a reuse)
    if r == Ok(0) || drop_on_failure {
        drop_subtree(gpu_nice, Some(g), r == Ok(0), m.gpu, root, object);
    }
    Some(r)
}

/// The GPUs that answered an early free ([`free_channel_groups_first`]) with an RPC error: they get no more. Only a
/// published GPU can answer, and at most [`ga10x::MAX_GPUS`] are published, so the set cannot fill.
#[derive(Default)]
struct FailedGpus([Option<u32>; ga10x::MAX_GPUS]);

impl FailedGpus {
    fn contains(&self, gpu: u32) -> bool {
        self.0.contains(&Some(gpu))
    }

    fn insert(&mut self, gpu: u32) {
        if let Some(slot) = self.0.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(gpu);
        }
    }
}

/// Before an `RM_FREE` of a device (`object`, a GSP-RM `0x80`) or of a whole client (`object == client`): each
/// device's topmost channel groups and channels are freed in GSP-RM first, in pending-free-list order, where stock RM
/// sends each object's free as it destroys it (`serverFreeResourceRpcUnderLock`). Otherwise nvdriver's walk unmaps
/// their memory before GSP-RM hears of the free. One free per topmost group or channel (GSP-RM frees what is below);
/// invalidated dependants outside the subtree are left to the walk. A refused free keeps its mirror for the device
/// free and the walk goes on, as stock asserts the status and continues (`clientFreeResource`); after an RPC error
/// the GPU goes into `failed` (the caller keeps it across devices) and gets no more. `owner`: the file of the
/// `RM_FREE` (another file's client: none); `None` for the last release of the GPU.
#[inline(never)]
fn free_channel_groups_first(
    node: &mut Node,
    engine: &mut dyn Engine,
    owner: Option<u64>,
    client: u32,
    object: u32,
    failed: &mut FailedGpus,
) {
    if object != client && find(client, object).is_none_or(|m| !m.is_device()) {
        return;
    }
    if object == client && find_root_by_client(client).is_none() {
        return;
    }
    let bound = nv_rs_core::rmapi::gpu::Bound {
        classes: &mut node.classes,
        gpus: &mut node.gpus,
        os: &mut crate::rmapi_node::memory_os::KernelOs,
        engine,
        nested: &mut [],
    };
    let roots = node
        .server
        .high_priority_free_roots(owner, client, object, &bound);
    for &handle in roots.as_slice() {
        // host-side objects are the native walk's alone
        let Some(m) = find(client, handle) else {
            continue;
        };
        if !failed.contains(m.gpu)
            && matches!(
                rm_free_object(&mut node.gpu_nice, client, m.parent, handle, false),
                Some(Err(_))
            )
        {
            failed.insert(m.gpu);
        }
    }
}

/// Before the last release of `gpu`'s device node, which frees every device of the GPU: [`free_channel_groups_first`]
/// for each of them, until an RPC error.
#[inline(never)]
pub(crate) fn free_channel_groups_of_gpu(node: &mut Node, engine: &mut dyn Engine, gpu: u32) {
    if ga10x::get(gpu).is_none() {
        return;
    }
    let mut failed = FailedGpus::default();
    for i in 0..mirror_hi() {
        let m = table()[i];
        if failed.contains(gpu) {
            break;
        }
        if m.is_device_of(gpu) {
            free_channel_groups_first(node, &mut *engine, None, m.client, m.object, &mut failed);
        }
    }
}

/// `AMPERE_CHANNEL_GPFIFO_A`: USERD = hUserdMemory[0] + userdOffset[0] (+0x20 / +0x40 on 580, +0x24 / +0x48 on 615:
/// [`objs::channel_layout`]), which must be video memory with the 512-byte USERD inside it; the error notifier =
/// hObjectError (+0), its first system-memory page. 615's `kchannelConstruct_IMPL` first refuses a nonzero
/// `subDeviceId` that is not one-hot within `NVA06F_DMA_SUBDEVICE_MASK` (INVALID_ARGUMENT).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn channel(
    node: &mut Node,
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    p: &mut [u8],
) -> Result<u32, i32> {
    let l = objs::channel_layout(g);
    if p.len() < l.user_end {
        trace(
            b"channel refused: params short (bytes, user_end)\0",
            p.len() as u32,
            l.user_end as u32,
            0,
            0,
        );
        return Ok(ST_INVALID_ARGUMENT);
    }
    if g.gmc() && !nv_rs_core::gpu::gsp_gmc::rm_layout::sub_device_id_valid(rd(p, l.sub_device_id))
    {
        trace(
            b"channel refused: subDeviceId\0",
            rd(p, l.sub_device_id),
            0,
            0,
            0,
        );
        return Ok(ST_INVALID_ARGUMENT);
    }
    let userd_off = rd64(p, l.userd_offset);
    let userd_raw = rd(p, l.h_userd_memory);
    let userd_h = node.classes.resolve_memory_handle(client, userd_raw);
    wr(p, l.h_userd_memory, userd_h);
    let userd = node.classes.memory.find(client, userd_h).map(|m| m.backing);
    let userd_pa = match userd {
        Some(nv_rs_core::rmapi::memory::Backing::Video {
            offset,
            bytes,
            scatter_id: 0,
            ..
        }) if userd_off.checked_add(0x200).is_some_and(|end| end <= bytes) => offset + userd_off,
        other => {
            // kind: 0 no memory object, 1 video, 2 register, 3 system, 4 virtual, 5 other
            let (kind, bytes, scatter) = match other {
                None => (0, 0, 0),
                Some(nv_rs_core::rmapi::memory::Backing::Video {
                    bytes, scatter_id, ..
                }) => (1, bytes, scatter_id),
                Some(nv_rs_core::rmapi::memory::Backing::Register { .. }) => (2, 0, 0),
                Some(nv_rs_core::rmapi::memory::Backing::System { .. }) => (3, 0, 0),
                Some(nv_rs_core::rmapi::memory::Backing::Virtual { .. }) => (4, 0, 0),
                Some(_) => (5, 0, 0),
            };
            trace(
                b"channel refused: USERD (hUserdMemory, resolved, kind, scatter)\0",
                userd_raw,
                userd_h,
                kind,
                scatter,
            );
            trace(
                b"channel refused: USERD (bytes lo, bytes hi, offset lo, offset hi)\0",
                bytes as u32,
                (bytes >> 32) as u32,
                userd_off as u32,
                (userd_off >> 32) as u32,
            );
            return Ok(ST_INVALID_ARGUMENT);
        }
    };
    let (
        mut err_pa,
        mut err_token,
        mut err_off,
        mut err_size,
        mut err_vram,
        mut err_mem,
        mut err_ctxdma,
        mut err_ctxdma_id,
    ) = (0u64, 0u64, 0u64, 0u64, false, 0u32, 0u32, 0u64);
    let raw_err = rd(p, 0);
    if raw_err != 0 {
        // hObjectError may be a Memory handle directly OR a ContextDma (0x2) wrapping a Memory handle + offset.
        let (resolved_err, ctx_off) = node.classes.resolve_memory_with_offset(client, raw_err);
        let ctx_entry = node
            .classes
            .find(client, raw_err)
            .filter(|e| e.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma);
        let ctx_limit_bytes = ctx_entry
            .filter(|e| e.ctxdma_limit != 0)
            .map_or(0, |e| e.ctxdma_limit.saturating_add(1));
        if resolved_err != 0 {
            if ctx_entry.is_some() {
                err_ctxdma = raw_err;
                err_ctxdma_id = node
                    .classes
                    .context_dma_object_id(client, raw_err)
                    .unwrap_or(0);
            } else {
                err_ctxdma = 0;
                err_ctxdma_id = 0;
            }
            wr(p, 0, resolved_err);
            if let Some(m) = node.classes.memory.find(client, resolved_err) {
                match m.backing {
                    nv_rs_core::rmapi::memory::Backing::System { pages, .. }
                        if ctx_off < m.size =>
                    {
                        let page_idx = ctx_off >> 12;
                        let page_off = ctx_off & 0xfff;
                        let avail = m.size - ctx_off;
                        if unsafe {
                            nv_rs_rmapi_os_page_dma(g.gpu_id, pages, page_idx, &mut err_pa)
                        } == 0
                        {
                            err_pa = err_pa.saturating_add(page_off);
                            err_token = pages;
                            err_size = if ctx_limit_bytes != 0 {
                                ctx_limit_bytes.min(avail)
                            } else {
                                avail
                            };
                            err_mem = resolved_err;
                            err_off = ctx_off;
                        } else {
                            err_pa = 0;
                            err_off = 0;
                            err_size = 0;
                        }
                    }
                    nv_rs_core::rmapi::memory::Backing::Video {
                        offset,
                        bytes,
                        scatter_id,
                        ..
                    } if ctx_off < bytes => {
                        if scatter_id != 0 || m.gpu != g.gpu_id {
                            return Ok(ST_INVALID_ARGUMENT);
                        }
                        if let Some(pa) = offset.checked_add(ctx_off) {
                            let avail = bytes - ctx_off;
                            err_pa = pa;
                            err_size = if ctx_limit_bytes != 0 {
                                ctx_limit_bytes.min(avail)
                            } else {
                                avail
                            };
                            err_vram = true;
                            err_mem = resolved_err;
                            err_off = ctx_off;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    trace(
        b"channel memory (USERD, error notifier)\0",
        userd_pa as u32,
        (userd_pa >> 32) as u32,
        err_pa as u32,
        (err_pa >> 32) as u32,
    );
    let dev_space_id = node.classes.device_default_space_id(client, parent);
    objs::channel_alloc(
        g,
        client,
        parent,
        object,
        class,
        p,
        userd_pa,
        err_pa,
        err_token,
        err_off,
        err_size,
        err_vram,
        err_mem,
        err_ctxdma,
        err_ctxdma_id,
        dev_space_id,
    )
}

/// Display DMA/PIO channel classes requiring `0x2080_0a58` (`INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER`)
/// before `GSP_RM_ALLOC` (`kdispSetPushBufferParamsToPhysical_IMPL`, `0x1a5d10`).
#[inline]
fn is_disp_channel_class(class: u32) -> bool {
    matches!(
        class,
        0xc37d
            | 0xc57d
            | 0xc67d
            | 0xc77d
            | 0xc97d
            | 0xca7d
            | 0xcb7d
            | 0xc37e
            | 0xc57e
            | 0xc67e
            | 0xc97e
            | 0xca7e
            | 0xcb7e
            | 0xc37b
            | 0xc57b
            | 0xc67b
            | 0xc97b
            | 0xca7b
            | 0xcb7b
            | 0xc37a
            | 0xc57a
            | 0xc67a
            | 0xc97a
            | 0xca7a
            | 0xcb7a
    )
}

#[inline]
fn is_disp_dma_channel_class(class: u32) -> bool {
    matches!(
        class,
        0xc37d
            | 0xc57d
            | 0xc67d
            | 0xc77d
            | 0xc97d
            | 0xca7d
            | 0xcb7d
            | 0xc37e
            | 0xc57e
            | 0xc67e
            | 0xc97e
            | 0xca7e
            | 0xcb7e
            | 0xc37b
            | 0xc57b
            | 0xc67b
            | 0xc97b
            | 0xca7b
            | 0xcb7b
    )
}

/// Sends `NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER` (`0x2080_0a58`, 56 B) matching
/// 580.178.04 `kdispSetPushBufferParamsToPhysical_IMPL` (`0x1a5d10`) and
/// `kdispGetPBTargetAperture_v03_00` (`0x1a2d10`).
const MAX_NONSTALL_ACTIONS: usize = 128;

#[derive(Clone, Copy)]
struct NonstallAction {
    used: bool,
    /// GPU the client was authorized on. A client handle is a per-file name, so the same number can
    /// belong to another session on another GPU; the record must carry the instance it was made for.
    gpu: u32,
    client: u32,
    source: u32,
    ev_idx: u32,
    action: u32,
}

const EMPTY_NONSTALL_ACTION: NonstallAction = NonstallAction {
    used: false,
    gpu: 0,
    client: 0,
    source: 0,
    ev_idx: 0,
    action: 0,
};

static mut NONSTALL_ACTIONS: [NonstallAction; MAX_NONSTALL_ACTIONS] =
    [EMPTY_NONSTALL_ACTION; MAX_NONSTALL_ACTIONS];

static NONSTALL_ACTION_GEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static LAST_FAST_EV_GEN: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(u64::MAX);
static LAST_FAST_ACT_GEN: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(u64::MAX);
static LAST_FAST_ASYNC: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(u32::MAX);

const FAST_NONSTALL_MAX: usize = 64;
const FAST_NONSTALL_MAX_GPUS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct FastNonstallEntry {
    gpu_id: u32,
    slot_mask: u32,
    owner: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastNonstallGpu {
    gpu_id: u32,
    fallback_mask: u32,
}

static mut FAST_NONSTALL_ENTRIES: [FastNonstallEntry; FAST_NONSTALL_MAX] = [FastNonstallEntry {
    gpu_id: 0,
    slot_mask: 0,
    owner: 0,
}; FAST_NONSTALL_MAX];
static mut FAST_NONSTALL_GPUS: [FastNonstallGpu; FAST_NONSTALL_MAX_GPUS] = [FastNonstallGpu {
    gpu_id: 0,
    fallback_mask: 0,
}; FAST_NONSTALL_MAX_GPUS];

fn set_nonstall_action(client: u32, gpu: u32, source: u32, ev_idx: u32, action: u32) {
    let table = unsafe { &mut *core::ptr::addr_of_mut!(NONSTALL_ACTIONS) };
    if let Some(slot) = table
        .iter_mut()
        .find(|e| {
            e.used
                && e.gpu == gpu
                && e.client == client
                && e.source == source
                && e.ev_idx == ev_idx
        })
    {
        if slot.action != action {
            slot.action = action;
            NONSTALL_ACTION_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
    if let Some(slot) = table.iter_mut().find(|e| !e.used) {
        *slot = NonstallAction {
            used: true,
            gpu,
            client,
            source,
            ev_idx,
            action,
        };
        NONSTALL_ACTION_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
fn nonstall_action(gpu: u32, client: u32, source: u32, ev_idx: u32) -> u32 {
    let table = unsafe { &*core::ptr::addr_of!(NONSTALL_ACTIONS) };
    table
        .iter()
        .find(|e| {
            e.used
                && e.gpu == gpu
                && e.client == client
                && e.source == source
                && e.ev_idx == ev_idx
        })
        .map_or(2, |e| e.action)
}

/// Drops the nonstall action records of `client`, but only on the GPUs this session was authorized
/// on. The handle alone is not an identity: after it is reused by a session on another GPU, clearing
/// by number would wipe that session's records while leaving its firmware state untouched.
fn clear_nonstall_actions_client(client: u32, authorized: &[u32]) {
    let table = unsafe { &mut *core::ptr::addr_of_mut!(NONSTALL_ACTIONS) };
    let mut changed = false;
    for e in table.iter_mut() {
        if e.used && e.client == client && authorized.contains(&e.gpu) {
            *e = EMPTY_NONSTALL_ACTION;
            changed = true;
        }
    }
    if changed {
        NONSTALL_ACTION_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
}

/// Marks the C hardirq nonstall fast-post snapshot temporarily not-ready while Rust
/// event/action/async-waiter state is about to be mutated under `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline]
pub(crate) fn invalidate_fast_nonstall_table() {
    // Mark RM async waiters active BEFORE RM lowers any monitored-fence threshold and
    // wait out any in-flight fast threshold raise so `update_fast_semsurf_threshold()`
    // can never clobber an RM waiter's threshold with `u64::MAX` during registration.
    // `sync_fast_nonstall_table()` restores the exact live RM waiter state on guard drop.
    HAS_RM_SEMSURF_OR_MM_WAITERS.store(true, core::sync::atomic::Ordering::SeqCst);
    while FAST_THRESHOLD_RAISE_INFLIGHT.load(core::sync::atomic::Ordering::SeqCst) != 0 {
        core::hint::spin_loop();
    }
    LAST_FAST_EV_GEN.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    unsafe { nv_rs_rmapi_nonstall_fast_invalidate() };
}

/// Engine non-stall listeners are independent of subdevice notification actions.
fn active_nonstall_slot_mask(e: &nv_rs_core::rmapi::event::Event) -> Option<u32> {
    if !e.nonstall {
        return None;
    }
    let nidx = e.notify_index & nv_rs_core::rmapi::event::NOTIFY_INDEX_MASK;
    // 580.196.07 `intrServiceNotificationRecords_IMPL` (`0x22d339..0x22d36d`): on Turing+
    // (`bDefaultNonstallNotify == true`), every engine non-stall interrupt also notifies
    // `NV2080_ENGINE_TYPE_HOST` (`NV2080_NOTIFIERS_FIFO_EVENT_MTHD`, `0x23`).
    if nidx == 0x23 {
        Some(!((1u32 << crate::ga10x_events::SLOT_GSP) | (1u32 << crate::ga10x_events::SLOT_DISP)))
    } else {
        crate::ga10x_events::slot_of_notifier(nidx).map(|slot| 1u32 << slot)
    }
}

/// A live mapper or published lock-decoupled `0x00da` surface requires IRQ-thread
/// evaluation even when no RM-owned waiter is currently queued.
#[cfg(not(nv_rs_edu_guest))]
fn has_async_waiters(node: &Node) -> bool {
    let rm_semsurf = node.classes.has_semsurf_waiters();
    if !rm_semsurf {
        FAST_SEMSURF_WAITERS_OVERFLOWED.store(false, core::sync::atomic::Ordering::Release);
    }
    let rm_async = rm_semsurf || mem_mappers()[..mem_mappers_hi()].iter().any(|m| m.used);
    HAS_RM_SEMSURF_OR_MM_WAITERS.store(rm_async, core::sync::atomic::Ordering::Release);
    rm_async || FAST_SEMSURF_COUNT.load(core::sync::atomic::Ordering::Acquire) != 0
}

/// Builds the hardirq non-stall fast-post table (`entries[..entry_count]` for OS-events and
/// `gpus[..gpu_count]` for KCB `fallback_mask`s) without disabling hardirq OS-event posting
/// when async SEMSURF/MemMapper waiters are active.
#[cfg(not(nv_rs_edu_guest))]
fn build_fast_nonstall_table(
    node: &Node,
    entries: &mut [FastNonstallEntry; FAST_NONSTALL_MAX],
    gpus: &mut [FastNonstallGpu; FAST_NONSTALL_MAX_GPUS],
) -> (usize, usize, bool, bool) {
    let has_async = has_async_waiters(node);
    let mut entry_count = 0usize;
    let mut gpu_count = 0usize;
    let mut overflow = false;

    for e in node.classes.events.events.iter().flatten() {
        let Some(slot_mask) = active_nonstall_slot_mask(e) else {
            continue;
        };
        if e.callback_fn != 0 {
            let gpu_idx = if let Some(pos) = gpus[..gpu_count]
                .iter()
                .position(|g| g.gpu_id == e.gpu_id)
            {
                pos
            } else if gpu_count < FAST_NONSTALL_MAX_GPUS {
                gpus[gpu_count] = FastNonstallGpu {
                    gpu_id: e.gpu_id,
                    fallback_mask: 0,
                };
                let pos = gpu_count;
                gpu_count += 1;
                pos
            } else {
                overflow = true;
                break;
            };
            gpus[gpu_idx].fallback_mask |= slot_mask;
        } else if let Some(os) = node
            .classes
            .events
            .os
            .iter()
            .flatten()
            .find(|o| o.serial == e.record)
        {
            if let Some(existing) = entries[..entry_count]
                .iter_mut()
                .find(|ent| ent.gpu_id == e.gpu_id && ent.owner == os.file)
            {
                existing.slot_mask |= slot_mask;
            } else if entry_count < FAST_NONSTALL_MAX {
                entries[entry_count] = FastNonstallEntry {
                    gpu_id: e.gpu_id,
                    slot_mask,
                    owner: os.file,
                };
                entry_count += 1;
            } else {
                overflow = true;
                break;
            }
        }
    }
    (entry_count, gpu_count, has_async, overflow)
}

/// Rebuilds the C hardirq nonstall fast-post table whenever events, `NONSTALL_ACTIONS`,
/// or active async SEMSURF/MemMapper waiters change. Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn sync_fast_nonstall_table(node: &Node) {
    use core::sync::atomic::Ordering;

    let ev_gen = node.classes.events.generation;
    let act_gen = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
    let has_async = u32::from(has_async_waiters(node));
    if LAST_FAST_EV_GEN.load(Ordering::Relaxed) == ev_gen
        && LAST_FAST_ACT_GEN.load(Ordering::Relaxed) == act_gen
        && LAST_FAST_ASYNC.load(Ordering::Relaxed) == has_async
    {
        return;
    }
    LAST_FAST_EV_GEN.store(ev_gen, Ordering::Relaxed);
    LAST_FAST_ACT_GEN.store(act_gen, Ordering::Relaxed);
    LAST_FAST_ASYNC.store(has_async, Ordering::Relaxed);

    let entries = unsafe { &mut *core::ptr::addr_of_mut!(FAST_NONSTALL_ENTRIES) };
    let gpus = unsafe { &mut *core::ptr::addr_of_mut!(FAST_NONSTALL_GPUS) };
    let (entry_count, gpu_count, has_async_bool, overflow) =
        build_fast_nonstall_table(node, entries, gpus);

    unsafe {
        nv_rs_rmapi_nonstall_fast_sync(
            entries.as_ptr(),
            entry_count as u32,
            gpus.as_ptr(),
            gpu_count as u32,
            has_async_bool,
            overflow,
        );
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn take_unposted_nonstall_os_mask(gpu: u32, engine_nonstall_mask: u32) -> u32 {
    if engine_nonstall_mask == 0 {
        return 0;
    }
    unsafe { nv_rs_rmapi_nonstall_fast_take_unposted(gpu, engine_nonstall_mask) }
}

#[cfg(nv_rs_edu_guest)]
#[inline]
fn take_unposted_nonstall_os_mask(_gpu: u32, engine_nonstall_mask: u32) -> u32 {
    engine_nonstall_mask
}

const DEFERRED_KCB_CAP: usize = 256;
/// Headroom reserved in `DEFERRED_KCBS` for `nv_rs_rmapi_lock`-held RM callers
/// (`poll_semsurf_waiters_and_queue` polls at most 8 waiters per batch), so concurrent
/// lock-decoupled fast-path pumps can never starve an already-capped RM batch.
const RM_DEFERRED_KCB_RESERVE: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum KcbQueueOutcome {
    /// Queued directly into `g.ev.kcb_ring` or deferred into `DEFERRED_KCBS`.
    Queued,
    /// GPU event delivery is stopped (`kcb_is_stopped()`); caller may drop cleanly.
    Stopped,
    /// Both `g.ev.kcb_ring` and available `DEFERRED_KCBS` headroom are full; preserve waiter.
    Full,
}

#[derive(Clone, Copy)]
struct DeferredKernelCb {
    used: bool,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
}

const EMPTY_DEFERRED_KCB: DeferredKernelCb = DeferredKernelCb {
    used: false,
    gpu: 0,
    cb: crate::ga10x_events::PendingKernelCb {
        gpu: 0,
        client: 0,
        class: 0,
        h_event: 0,
        data: 0,
        status: 0,
        callback_fn: 0,
        callback_arg: 0,
        ev_data: [0, 0],
        ev_data_words: 0,
    },
};

static mut DEFERRED_KCBS: [DeferredKernelCb; DEFERRED_KCB_CAP] =
    [EMPTY_DEFERRED_KCB; DEFERRED_KCB_CAP];
static mut DEFERRED_KCB_OVERFLOW: crate::kernel_vec::KernelVec<DeferredKernelCb> =
    crate::kernel_vec::KernelVec::new();

#[inline]
fn same_deferred_kcb(
    slot: &DeferredKernelCb,
    gpu: u32,
    cb: &crate::ga10x_events::PendingKernelCb,
) -> bool {
    slot.used
        && slot.gpu == gpu
        && slot.cb.client == cb.client
        && slot.cb.class == cb.class
        && slot.cb.h_event == cb.h_event
        && slot.cb.data == cb.data
        && slot.cb.status == cb.status
        && slot.cb.callback_fn == cb.callback_fn
        && slot.cb.callback_arg == cb.callback_arg
        && slot.cb.ev_data == cb.ev_data
        && slot.cb.ev_data_words == cb.ev_data_words
}

const KCB_TRACK_CAP: usize = 64;

/// Tracks `(gpu, client, h_event)` triples for which a `0x78`/`0x7e` kernel callback has been
/// queued or deferred and not yet canceled, allowing `RM_FREE 0x29` on unrelated objects to skip
/// `DEFERRED_KCBS` and `g.ev.cancel_kernel_cb` (which acquires `kcb_lock`) in O(1).
struct KcbTracker {
    entries: [(u32, u32, u32); KCB_TRACK_CAP],
    len: usize,
    overflow: bool,
}

impl KcbTracker {
    const EMPTY: Self = Self {
        entries: [(0, 0, 0); KCB_TRACK_CAP],
        len: 0,
        overflow: false,
    };

    fn add(&mut self, gpu: u32, client: u32, handle: u32) {
        if client == 0 || handle == 0 {
            self.overflow = true;
            return;
        }
        for &(g, c, h) in &self.entries[..self.len] {
            if g == gpu && c == client && h == handle {
                return;
            }
        }
        if self.len < KCB_TRACK_CAP {
            self.entries[self.len] = (gpu, client, handle);
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    fn may_exist(&self, client: u32, handle: u32) -> bool {
        if self.overflow {
            return true;
        }
        if self.len == 0 {
            return false;
        }
        for &(.., c, h) in &self.entries[..self.len] {
            if c == client && (handle == 0 || h == handle) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn may_exist_gpu(&self, gpu: u32, client: u32, handle: u32) -> bool {
        if self.overflow {
            return true;
        }
        if self.len == 0 {
            return false;
        }
        for &(g, c, h) in &self.entries[..self.len] {
            if (gpu == 0 || g == gpu) && c == client && (handle == 0 || h == handle) {
                return true;
            }
        }
        false
    }

    fn remove(&mut self, client: u32, handle: u32) {
        let mut i = 0;
        while i < self.len {
            let (_, c, h) = self.entries[i];
            if c == client && (handle == 0 || h == handle) {
                self.len -= 1;
                self.entries[i] = self.entries[self.len];
                self.entries[self.len] = (0, 0, 0);
            } else {
                i += 1;
            }
        }
    }

    fn remove_gpu(&mut self, gpu: u32, client: u32, handle: u32) {
        let mut i = 0;
        while i < self.len {
            let (g, c, h) = self.entries[i];
            if g == gpu && c == client && (handle == 0 || h == handle) {
                self.len -= 1;
                self.entries[i] = self.entries[self.len];
                self.entries[self.len] = (0, 0, 0);
            } else {
                i += 1;
            }
        }
    }

    fn remove_all_gpu(&mut self, gpu: u32) {
        let mut i = 0;
        while i < self.len {
            if self.entries[i].0 == gpu {
                self.len -= 1;
                self.entries[i] = self.entries[self.len];
                self.entries[self.len] = (0, 0, 0);
            } else {
                i += 1;
            }
        }
    }
}

/// Small per-`(gpu, client)` live-entry counter set with automatic overflow fallback and recovery
/// once total live count drops back to zero.
struct ClientRefTracker<const CAP: usize> {
    entries: [(u32, u32, u16); CAP],
    len: usize,
    total: usize,
    overflow: bool,
}

impl<const CAP: usize> ClientRefTracker<CAP> {
    const EMPTY: Self = Self {
        entries: [(0, 0, 0); CAP],
        len: 0,
        total: 0,
        overflow: false,
    };

    fn inc(&mut self, gpu: u32, client: u32) {
        self.total += 1;
        for entry in &mut self.entries[..self.len] {
            if entry.0 == gpu && entry.1 == client {
                match entry.2.checked_add(1) {
                    Some(next) => entry.2 = next,
                    None => self.overflow = true,
                }
                return;
            }
        }
        if self.len < CAP {
            self.entries[self.len] = (gpu, client, 1);
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }

    fn dec(&mut self, gpu: u32, client: u32) {
        self.total = self.total.saturating_sub(1);
        for i in 0..self.len {
            if self.entries[i].0 == gpu && self.entries[i].1 == client {
                if self.entries[i].2 > 1 {
                    self.entries[i].2 -= 1;
                } else {
                    self.len -= 1;
                    self.entries[i] = self.entries[self.len];
                    self.entries[self.len] = (0, 0, 0);
                }
                break;
            }
        }
        if self.total == 0 {
            self.len = 0;
            self.overflow = false;
        }
    }

    fn mark(&mut self, gpu: u32, client: u32) {
        for entry in &self.entries[..self.len] {
            if entry.0 == gpu && entry.1 == client {
                return;
            }
        }
        self.inc(gpu, client);
    }

    fn remove_gpu_client(&mut self, gpu: u32, client: u32) {
        let mut i = 0;
        while i < self.len {
            if self.entries[i].0 == gpu && self.entries[i].1 == client {
                let cnt = usize::from(self.entries[i].2);
                self.total = self.total.saturating_sub(cnt);
                self.len -= 1;
                self.entries[i] = self.entries[self.len];
                self.entries[self.len] = (0, 0, 0);
            } else {
                i += 1;
            }
        }
        if self.total == 0 && !self.overflow {
            self.len = 0;
        }
    }

    fn remove_gpu(&mut self, gpu: u32) {
        let mut i = 0;
        while i < self.len {
            if self.entries[i].0 == gpu {
                let cnt = usize::from(self.entries[i].2);
                self.total = self.total.saturating_sub(cnt);
                self.len -= 1;
                self.entries[i] = self.entries[self.len];
                self.entries[self.len] = (0, 0, 0);
            } else {
                i += 1;
            }
        }
        if self.total == 0 && !self.overflow {
            self.len = 0;
        }
    }

    #[inline]
    fn may_have_client(&self, client: u32) -> bool {
        if self.total == 0 {
            return false;
        }
        if self.overflow {
            return true;
        }
        for &(_, c, cnt) in &self.entries[..self.len] {
            if c == client && cnt > 0 {
                return true;
            }
        }
        false
    }
}

static mut KCB_TRACK: KcbTracker = KcbTracker::EMPTY;
static mut DISP_BIND_CLIENTS: ClientRefTracker<8> = ClientRefTracker::EMPTY;

#[inline]
fn kcb_track_add_locked(gpu: u32, client: u32, handle: u32) {
    unsafe { (*core::ptr::addr_of_mut!(KCB_TRACK)).add(gpu, client, handle) };
}

#[cfg(test)]
#[inline]
fn kcb_track_add(gpu: u32, client: u32, handle: u32) {
    let _guard = FastSemSurfLockGuard::acquire();
    kcb_track_add_locked(gpu, client, handle);
}

#[inline]
fn kcb_may_exist(client: u32, handle: u32) -> bool {
    let _guard = FastSemSurfLockGuard::acquire();
    unsafe { (*core::ptr::addr_of!(KCB_TRACK)).may_exist(client, handle) }
}

#[inline]
fn kcb_may_exist_gpu(gpu: u32, client: u32, handle: u32) -> bool {
    let _guard = FastSemSurfLockGuard::acquire();
    unsafe { (*core::ptr::addr_of!(KCB_TRACK)).may_exist_gpu(gpu, client, handle) }
}

#[inline]
fn kcb_track_remove(client: u32, handle: u32) {
    let _guard = FastSemSurfLockGuard::acquire();
    unsafe { (*core::ptr::addr_of_mut!(KCB_TRACK)).remove(client, handle) };
}

#[inline]
fn kcb_track_remove_gpu(gpu: u32, client: u32, handle: u32) {
    let _guard = FastSemSurfLockGuard::acquire();
    unsafe { (*core::ptr::addr_of_mut!(KCB_TRACK)).remove_gpu(gpu, client, handle) };
}

#[inline]
fn kcb_track_remove_all_gpu(gpu: u32) {
    let _guard = FastSemSurfLockGuard::acquire();
    unsafe { (*core::ptr::addr_of_mut!(KCB_TRACK)).remove_all_gpu(gpu) };
}

#[inline]
fn disp_bind_track_mark(gpu: u32, client: u32) {
    unsafe { (*core::ptr::addr_of_mut!(DISP_BIND_CLIENTS)).mark(gpu, client) };
}

#[inline]
fn disp_bind_track_remove_gpu_client(gpu: u32, client: u32) {
    unsafe { (*core::ptr::addr_of_mut!(DISP_BIND_CLIENTS)).remove_gpu_client(gpu, client) };
}

#[inline]
fn disp_bind_track_remove_gpu(gpu: u32) {
    unsafe { (*core::ptr::addr_of_mut!(DISP_BIND_CLIENTS)).remove_gpu(gpu) };
}

#[inline]
fn disp_bind_may_have_client(client: u32) -> bool {
    unsafe { (*core::ptr::addr_of!(DISP_BIND_CLIENTS)).may_have_client(client) }
}

/// Queues `cb` into `g.ev.kcb_ring` and records it in `KCB_TRACK` under the
/// caller's `FastSemSurfLockGuard`. Holding the guard across both operations
/// prevents `rm_free_object`'s `kcb_may_exist` check from observing a callback
/// already in `g.ev.kcb_ring` before its tracker record is published, and avoids
/// re-acquiring the spinlock from `flush_deferred_kcbs`.
#[inline]
fn queue_kernel_cb_tracked_locked(
    _guard: &FastSemSurfLockGuard,
    g: &crate::ga10x::Ga10xGpu,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
) -> bool {
    if g.ev.queue_kernel_cb(cb) {
        kcb_track_add_locked(gpu, cb.client, cb.h_event);
        true
    } else {
        false
    }
}

#[inline]
fn queue_kernel_cb_tracked(
    g: &crate::ga10x::Ga10xGpu,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
) -> bool {
    let guard = FastSemSurfLockGuard::acquire();
    queue_kernel_cb_tracked_locked(&guard, g, gpu, cb)
}

/// True if any deferred kernel callbacks are waiting for `gpu`.
pub(crate) fn has_deferred_kcbs(gpu: u32) -> bool {
    let in_static = {
        let _guard = FastSemSurfLockGuard::acquire();
        let buf = unsafe { &*core::ptr::addr_of!(DEFERRED_KCBS) };
        buf.iter().any(|s| s.used && s.gpu == gpu)
    };
    if in_static {
        return true;
    }
    let ov = unsafe { &*core::ptr::addr_of!(DEFERRED_KCB_OVERFLOW) };
    ov.as_slice().iter().any(|s| s.used && s.gpu == gpu)
}

/// True if any deferred kernel callbacks are waiting (optionally restricted to `gpu_filter`).
fn has_any_deferred_kcbs(gpu_filter: Option<u32>) -> bool {
    let in_static = {
        let _guard = FastSemSurfLockGuard::acquire();
        let buf = unsafe { &*core::ptr::addr_of!(DEFERRED_KCBS) };
        buf.iter()
            .any(|s| s.used && gpu_filter.is_none_or(|g| s.gpu == g))
    };
    if in_static {
        return true;
    }
    let ov = unsafe { &*core::ptr::addr_of!(DEFERRED_KCB_OVERFLOW) };
    ov.as_slice()
        .iter()
        .any(|s| s.used && gpu_filter.is_none_or(|g| s.gpu == g))
}

/// Drops deferred kernel callbacks for `(client, h_event)` (or all for `client` if `h_event == 0`).
fn purge_deferred_kcbs(client: u32, h_event: u32) {
    purge_deferred_kcbs_scoped(client, h_event, None);
}

/// Same, optionally restricted to the GPUs the session was authorized on. `None` keeps the whole
/// table in scope, which is right for a live owner; a retry under a stale owner must pass the
/// authorized set, because by then the handle may name another session on another GPU.
fn purge_deferred_kcbs_scoped(client: u32, h_event: u32, authorized: Option<&[u32]>) {
    let matches = |slot: &DeferredKernelCb| {
        slot.used
            && slot.cb.client == client
            && (h_event == 0 || slot.cb.h_event == h_event)
            && authorized.is_none_or(|ids| ids.contains(&slot.gpu))
    };
    {
        let _guard = FastSemSurfLockGuard::acquire();
        let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
        for slot in buf.iter_mut() {
            if matches(slot) {
                slot.used = false;
            }
        }
    }
    let ov = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCB_OVERFLOW) };
    ov.retain(|slot| !matches(slot));
    if ov.is_empty() {
        ov.clear_and_free();
    }
}

/// Drops all deferred kernel callbacks for `gpu` on GPU teardown.
fn purge_deferred_kcbs_gpu(gpu: u32) {
    {
        let _guard = FastSemSurfLockGuard::acquire();
        let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
        for slot in buf.iter_mut() {
            if slot.used && slot.gpu == gpu {
                slot.used = false;
            }
        }
    }
    let ov = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCB_OVERFLOW) };
    ov.retain(|slot| !(slot.used && slot.gpu == gpu));
    if ov.is_empty() {
        ov.clear_and_free();
    }
}

/// Attempts to flush deferred kernel callbacks for `gpu` into `g.ev.kcb_ring`.
/// Returns `true` if all deferred callbacks for `gpu` were queued, or `false` if the ring filled.
pub(crate) fn flush_deferred_kcbs(g: &crate::ga10x::Ga10xGpu, gpu: u32) -> bool {
    {
        let guard = FastSemSurfLockGuard::acquire();
        let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
        for slot in buf.iter_mut() {
            if slot.used && slot.gpu == gpu {
                if queue_kernel_cb_tracked_locked(&guard, g, gpu, slot.cb) {
                    slot.used = false;
                } else {
                    return false;
                }
            }
        }
    }
    let ov = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCB_OVERFLOW) };
    let mut ring_full = false;
    ov.retain(|slot| {
        if slot.used && slot.gpu == gpu && !ring_full {
            if queue_kernel_cb_tracked(g, gpu, slot.cb) {
                return false;
            }
            ring_full = true;
        }
        true
    });
    if ov.is_empty() {
        ov.clear_and_free();
    }
    !ring_full
}

/// Counts free slots in `DEFERRED_KCBS` under `FastSemSurfLockGuard`.
#[cfg(test)]
fn deferred_kcb_free_slots() -> usize {
    let _guard = FastSemSurfLockGuard::acquire();
    let buf = unsafe { &*core::ptr::addr_of!(DEFERRED_KCBS) };
    buf.iter().filter(|s| !s.used).count()
}

fn defer_kcb_inner(
    gpu: u32,
    ev: Option<&crate::ga10x_events::Events>,
    cb: crate::ga10x_events::PendingKernelCb,
    coalesce: bool,
    reserve_headroom: bool,
) -> KcbQueueOutcome {
    let _guard = FastSemSurfLockGuard::acquire();
    if let Some(e) = ev {
        if e.kcb_is_stopped() {
            return KcbQueueOutcome::Stopped;
        }
    }
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
    if coalesce {
        // Coalesce an identical pending entry so repeated interrupts do not exhaust `DEFERRED_KCBS`.
        for slot in buf.iter() {
            if same_deferred_kcb(slot, gpu, &cb) {
                kcb_track_add_locked(gpu, cb.client, cb.h_event);
                return KcbQueueOutcome::Queued;
            }
        }
    }
    let mut free_count = 0usize;
    let mut first_free: Option<usize> = None;
    for (idx, slot) in buf.iter().enumerate() {
        if !slot.used {
            if first_free.is_none() {
                first_free = Some(idx);
            }
            free_count += 1;
        }
    }
    if reserve_headroom && free_count <= RM_DEFERRED_KCB_RESERVE {
        return KcbQueueOutcome::Full;
    }
    if let Some(idx) = first_free {
        buf[idx] = DeferredKernelCb {
            used: true,
            gpu,
            cb,
        };
        kcb_track_add_locked(gpu, cb.client, cb.h_event);
        KcbQueueOutcome::Queued
    } else {
        KcbQueueOutcome::Full
    }
}

/// Defers `cb` into `DEFERRED_KCBS` first, falling back to the growable `DEFERRED_KCB_OVERFLOW`
/// slab when all 256 static slots are occupied (for explicit non-IRQ control notifications
/// holding the RM API lock). Does not coalesce identical pending entries so separate notifier
/// writes on channels sharing one `ContextDma` each retain their own callback delivery.
fn defer_kcb_or_grow_ev(
    gpu: u32,
    ev: Option<&crate::ga10x_events::Events>,
    cb: crate::ga10x_events::PendingKernelCb,
) -> bool {
    match defer_kcb_inner(gpu, ev, cb, false, false) {
        KcbQueueOutcome::Queued => return true,
        KcbQueueOutcome::Stopped => return false,
        KcbQueueOutcome::Full => {}
    }
    let ov = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCB_OVERFLOW) };
    let pushed = ov
        .push(DeferredKernelCb {
            used: true,
            gpu,
            cb,
        })
        .is_some();
    if pushed {
        let _guard = FastSemSurfLockGuard::acquire();
        kcb_track_add_locked(gpu, cb.client, cb.h_event);
    }
    pushed
}

#[cfg(test)]
fn defer_kcb_or_grow(gpu: u32, cb: crate::ga10x_events::PendingKernelCb) -> bool {
    defer_kcb_or_grow_ev(gpu, None, cb)
}

fn queue_or_defer_kcb_inner(
    g: &crate::ga10x::Ga10xGpu,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
    kcb_ring_full: &mut bool,
    growable: bool,
) -> bool {
    if !*kcb_ring_full && queue_kernel_cb_tracked(g, gpu, cb) {
        return true;
    }
    *kcb_ring_full = true;
    if growable {
        defer_kcb_or_grow_ev(gpu, Some(&g.ev), cb)
    } else {
        defer_kcb_inner(gpu, Some(&g.ev), cb, true, false) == KcbQueueOutcome::Queued
    }
}

/// Queues `cb` into `g.ev.kcb_ring`, falling back to non-coalescing `DEFERRED_KCBS` insertion
/// when the ring is full so every distinct semsurf waiter emits its own callback. Rechecks
/// `g.ev.kcb_is_stopped()` under `FastSemSurfLockGuard` so teardown purges cannot race inserts.
#[cfg(test)]
fn queue_or_defer_semsurf_kcb(
    g: &crate::ga10x::Ga10xGpu,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
    reserve_headroom: bool,
) -> KcbQueueOutcome {
    if queue_kernel_cb_tracked(g, gpu, cb) {
        return KcbQueueOutcome::Queued;
    }
    defer_kcb_inner(gpu, Some(&g.ev), cb, false, reserve_headroom)
}

/// Queues `cb` into `g.ev.kcb_ring`, falling back to `DEFERRED_KCBS` when the ring is full.
/// Sets `*kcb_ring_full = true` whenever deferral was needed; returns `false` only if
/// `DEFERRED_KCBS` is also full (or stopped) so the caller can preserve/re-queue the event source.
fn queue_or_defer_kcb(
    g: &crate::ga10x::Ga10xGpu,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
    kcb_ring_full: &mut bool,
) -> bool {
    queue_or_defer_kcb_inner(g, gpu, cb, kcb_ring_full, false)
}

/// Verifies that `[offset .. offset + span)` of a `Backing::System` allocation is DMA-contiguous
/// on `gpu_id`, returning the starting DMA address or `Err(ST_INVALID_ARGUMENT)` if non-contiguous.
#[inline(never)]
fn sysmem_contiguous_dma(
    gpu_id: u32,
    pages: u64,
    contiguous: bool,
    offset: u64,
    span: u64,
) -> Result<u64, u32> {
    if span == 0 {
        return Err(ST_INVALID_ARGUMENT);
    }
    let start_pg = offset >> 12;
    let end_pg = offset.checked_add(span - 1).ok_or(ST_INVALID_ARGUMENT)? >> 12;
    let mut first_dma = 0u64;
    if unsafe { nv_rs_rmapi_os_page_dma(gpu_id, pages, start_pg, &mut first_dma) } != 0
        || first_dma == 0
    {
        return Err(ST_INVALID_STATE);
    }
    if end_pg > start_pg && !contiguous {
        let mut prev = first_dma;
        for pg in (start_pg + 1)..=end_pg {
            let mut dma = 0u64;
            if unsafe { nv_rs_rmapi_os_page_dma(gpu_id, pages, pg, &mut dma) } != 0
                || dma != prev.saturating_add(0x1000)
            {
                return Err(ST_INVALID_ARGUMENT);
            }
            prev = dma;
        }
    }
    first_dma
        .checked_add(offset & 0xfff)
        .ok_or(ST_INVALID_ARGUMENT)
}

#[inline(never)]
fn set_disp_channel_pushbuf(
    g: &mut Ga10xGpu,
    node: &Node,
    gpu_id: u32,
    client: u32,
    class: u32,
    params: &[u8],
) -> u32 {
    let mut pb = [0u8; 56];
    let ch_inst = if params.len() >= 4 { rd(params, 0) } else { 0 };
    wr(&mut pb, 0x1c, class);
    wr(&mut pb, 0x20, ch_inst);
    if is_disp_dma_channel_class(class) && params.len() >= 8 {
        let h_ctxdma = rd(params, 4);
        let pb_size = if params.len() >= 0x20 {
            rd(params, 0x1c)
        } else {
            0
        };
        let subdev_id = if params.len() >= 0x24 {
            rd(params, 0x20)
        } else {
            0
        };
        wr(&mut pb, 0x2c, pb_size);
        wr(&mut pb, 0x30, subdev_id);
        let ctx_entry = node.classes.find(client, h_ctxdma);
        let h_mem = ctx_entry.map_or(0, |e| e.instance);
        let ctx_offset = ctx_entry.map_or(0, |e| e.ctxdma_offset);
        let ctx_limit = ctx_entry.map_or(0, |e| e.ctxdma_limit);
        let pb_desc: Option<(u32, u64, u64, u32)> =
            if let Some(mem) = node.classes.memory.find(client, h_mem) {
                match mem.backing {
                    nv_rs_core::rmapi::memory::Backing::System {
                        pages, contiguous, ..
                    } => {
                        if mem.size == 0 || ctx_offset >= mem.size {
                            return ST_INVALID_ARGUMENT;
                        }
                        let remaining = mem.size - ctx_offset;
                        let max_lim = remaining - 1;
                        if ctx_limit > max_lim {
                            return ST_INVALID_ARGUMENT;
                        }
                        let lim = if ctx_limit != 0 { ctx_limit } else { max_lim };
                        let phys = match sysmem_contiguous_dma(
                            gpu_id,
                            pages,
                            contiguous,
                            ctx_offset,
                            lim.saturating_add(1),
                        ) {
                            Ok(p) => p,
                            Err(st) => return st,
                        };
                        // Host sysmem pages in `rmapi_node.c` are mapped WB (`PAGE_KERNEL`), so the
                        // Display FE MUST use snooped coherent PCIe reads (`snoop=1`, `aperture=3`).
                        Some((1u32, phys, lim, 1u32))
                    }
                    nv_rs_core::rmapi::memory::Backing::Video {
                        offset,
                        bytes,
                        scatter_id,
                        ..
                    } => {
                        if scatter_id != 0 || bytes == 0 || ctx_offset >= bytes {
                            return ST_INVALID_ARGUMENT;
                        }
                        let remaining = bytes - ctx_offset;
                        let max_lim = remaining - 1;
                        if ctx_limit > max_lim {
                            return ST_INVALID_ARGUMENT;
                        }
                        let lim = if ctx_limit != 0 { ctx_limit } else { max_lim };
                        let Some(phys) = offset.checked_add(ctx_offset) else {
                            return ST_INVALID_ARGUMENT;
                        };
                        Some((2u32, phys, lim, 0u32))
                    }
                    _ => return ST_INVALID_STATE,
                }
            } else if let Some(res) = lookup_modeset_ctxdma(gpu_id, client, h_ctxdma) {
                let (is_vidmem, phys_addr, limit, _pte_kind, _flags) = match res {
                    Ok(v) => v,
                    Err(st) => return st,
                };
                if is_vidmem {
                    Some((2u32, phys_addr, limit, 0u32))
                } else {
                    Some((1u32, phys_addr, limit, 1u32))
                }
            } else {
                None
            };
        if let Some((addr_space, phys_addr, limit, snoop)) = pb_desc {
            let aperture = if addr_space == 1 && snoop != 0 {
                3u32
            } else if addr_space == 1 {
                2u32
            } else {
                1u32
            };
            wr(&mut pb, 0x00, addr_space);
            let _ = fw::wr64(&mut pb, 0x08, phys_addr);
            let _ = fw::wr64(&mut pb, 0x10, limit);
            wr(&mut pb, 0x18, snoop);
            pb[0x24] = 1; // valid = true
            wr(&mut pb, 0x28, aperture);
            trace(
                b"disp pb detail (pa_lo, pa_hi, ctxdma, mem)\0",
                phys_addr as u32,
                (phys_addr >> 32) as u32,
                h_ctxdma,
                h_mem,
            );
        }
    }
    match g.internal_control(0x2080_0a58, &mut pb) {
        Ok(()) => 0,
        Err(_) => 0xffff,
    }
}

/// Resolves a display channel handle (`h_channel`) into the v03_00 hardware channel number
/// (`kdispGetChannelNum_v03_00`, `0x1a2810`): Core = `0`, Window `w` = `1 + w`,
/// WindowImm `w` = `0x21 + w`, CursorImm `h` = `0x49 + h`, NvDisplay / DispAny = `0x7f`.
fn disp_channel_num(node: &Node, client: u32, h_channel: u32) -> Option<u32> {
    if h_channel == 0 {
        return Some(0x7f);
    }
    let cls = find(client, h_channel)?.class;
    let inst = node
        .classes
        .find(client, h_channel)
        .map_or(0, |e| e.instance);
    if matches!(
        cls,
        0xc370 | 0xc570 | 0xc670 | 0xc770 | 0xc970 | 0xca70 | 0xcb70
    ) {
        return Some(0x7f);
    }
    use nv_rs_core::gpu::display::display_channels::{nvdisp_v0300_channel_num, DispChannelClass};
    let dc = DispChannelClass::from_rm_class(cls).ok()?;
    nvdisp_v0300_channel_num(dc, inst, 0xff, 0xffff_ffff).ok()
}

/// Computes the 10-bit Display Instance Memory hash table index matching 580.178.04
/// `instmemHashFunc_v03_00` (`0x1a9f80`).
#[inline]
fn disp_instmem_hash(client: u32, h_ctxdma: u32, chn_num: u32) -> u32 {
    let d = ((client << 2) & 0x3fc) | (h_ctxdma >> 30);
    let c = ((chn_num << 6) & 0x3c0) | ((client >> 8) & 0x3f);
    let r8_hi = (chn_num >> 4) & 7;
    let x = ((h_ctxdma >> 20) ^ (h_ctxdma >> 10) ^ h_ctxdma) & 0x3ff;
    (c ^ d ^ r8_hi ^ x) & 0x3ff
}

/// Binds an `NV01_CONTEXT_DMA` (`h_ctxdma`) to a display channel (`h_channel`) in the 64 KiB
/// VRAM display instance memory (`disp_instmem_pa`, registered via `0x2080_0a49`), matching
/// 580.178.04 `instmemBindContextDma_IMPL` / `instmemCommitContextDma_v03_00` (`0x1aa030`).
#[inline(never)]
fn disp_instmem_bind(
    g: &mut Ga10xGpu,
    node: &Node,
    gpu_id: u32,
    client: u32,
    h_ctxdma: u32,
    h_channel: u32,
) -> u32 {
    if g.disp_instmem_pa == 0 {
        return ST_NOT_SUPPORTED;
    }
    let Some(chn_num) = disp_channel_num(node, client, h_channel) else {
        trace(
            b"disp bind: unknown channel (client, ctxdma, chan)\0",
            client,
            h_ctxdma,
            h_channel,
            0,
        );
        return ST_INVALID_ARGUMENT;
    };
    // Already bound to this channel -> idempotent OK.
    if g.disp_binds
        .iter()
        .any(|b| b.used && b.client == client && b.ctxdma == h_ctxdma && b.chn_num == chn_num)
    {
        return 0;
    }
    let Some(entry) = node.classes.find(client, h_ctxdma) else {
        return ST_INVALID_ARGUMENT;
    };
    let h_mem = entry.instance;
    let ctxdma_flags = entry.ctxdma_flags;
    let ctxdma_offset = entry.ctxdma_offset;
    let ctxdma_limit = entry.ctxdma_limit;
    let Some(mem) = node.classes.memory.find(client, h_mem) else {
        return ST_INVALID_ARGUMENT;
    };
    // Only memory of this GPU and a display channel of this GPU: another GPU's video
    // offset would point this display engine at this GPU's VRAM at that offset.
    let chan_gpu_ok = h_channel == 0 || find(client, h_channel).is_some_and(|c| c.gpu == gpu_id);
    if !nv_rs_core::rmapi::memory::usable_on_gpu(&mem, gpu_id) || !chan_gpu_ok {
        return ST_INVALID_ARGUMENT;
    }
    // Match 580.196.07 `instmemCommitContextDma_v03_00` (0x1aa1c5..0x1aa3c7):
    // - (flags >> 16) & 3: 1 = force BLOCK_LINEAR, 2 = force PITCH, 0 = auto from PTE kind, 3 = INVALID_STATE.
    // - (flags & 3) == 1: READ_ONLY (clears w0 bit 2).
    let kind_mode = (ctxdma_flags >> 16) & 3;
    if kind_mode == 3 {
        return ST_INVALID_STATE;
    }
    let read_only = (ctxdma_flags & 3) == 1;
    let (phys_addr, limit, target, block_linear) = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Video {
            offset,
            bytes,
            pte_kind,
            scatter_id,
            ..
        } => {
            if scatter_id != 0 {
                // NV_DISP ISO ContextDma hardware descriptors accept only a single contiguous
                // [base, end] physical range; refuse scattered VRAM so NVKMS/compositor stays
                // on GPU-MMU compositing instead of scanning out discontiguous memory.
                trace(
                    b"disp bind: non-contiguous vidmem refused (client, ctxdma, mem, scatter)\0",
                    client,
                    h_ctxdma,
                    h_mem,
                    scatter_id,
                );
                return ST_INVALID_ARGUMENT;
            }
            if ctxdma_offset >= bytes {
                return ST_INVALID_ARGUMENT;
            }
            let phys = offset.saturating_add(ctxdma_offset);
            if (phys & 0xfff) != 0 {
                // Match `dispchnBindCtx_IMPL` (0x1a5c1d..0x1a5cb2): ISO ctx dmas must be 4K aligned.
                return 0x37; // NV_ERR_INVALID_OBJECT_BUFFER
            }
            let avail = bytes - ctxdma_offset;
            let lim = if ctxdma_limit != 0 {
                ctxdma_limit.min(avail.saturating_sub(1))
            } else {
                avail.saturating_sub(1)
            };
            let bl = match kind_mode {
                1 => true,
                2 => false,
                _ => pte_kind != 0,
            };
            (phys, lim, 0x1u32, bl)
        }
        nv_rs_core::rmapi::memory::Backing::System {
            pages, contiguous, ..
        } => {
            if mem.size == 0 || ctxdma_offset >= mem.size {
                return ST_INVALID_ARGUMENT;
            }
            let avail = mem.size - ctxdma_offset;
            let max_lim = avail - 1;
            let lim = if ctxdma_limit != 0 {
                ctxdma_limit.min(max_lim)
            } else {
                max_lim
            };
            let phys = match sysmem_contiguous_dma(
                gpu_id,
                pages,
                contiguous,
                ctxdma_offset,
                lim.saturating_add(1),
            ) {
                Ok(p) => p,
                Err(st) => return st,
            };
            if (phys & 0xfff) != 0 {
                return 0x37;
            }
            let bl = kind_mode == 1;
            // Host sysmem pages are WB (`PAGE_KERNEL`), so always program `SYS_COH` (`0x3`).
            (phys, lim, 0x3u32, bl)
        }
        _ => return ST_INVALID_ARGUMENT,
    };
    let st = disp_instmem_bind_raw(
        g,
        client,
        h_ctxdma,
        h_channel,
        chn_num,
        phys_addr,
        limit,
        target,
        block_linear,
        read_only,
    );
    if st == 0 {
        disp_bind_track_mark(g.gpu_id, client);
    }
    st
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn disp_instmem_bind_raw(
    g: &mut Ga10xGpu,
    client: u32,
    h_ctxdma: u32,
    h_channel: u32,
    chn_num: u32,
    phys_addr: u64,
    limit: u64,
    target: u32,
    block_linear: bool,
    read_only: bool,
) -> u32 {
    if g.disp_instmem_pa == 0 {
        return ST_NOT_SUPPORTED;
    }
    let hi = usize::from(g.disp_binds_hi);
    if g.disp_binds[..hi]
        .iter()
        .any(|b| b.used && b.client == client && b.ctxdma == h_ctxdma && b.chn_num == chn_num)
    {
        return 0;
    }
    // Reuse existing descriptor slot if this ctxdma is already committed for another channel.
    let existing_idx = g.disp_binds[..hi]
        .iter()
        .find(|b| b.used && b.client == client && b.ctxdma == h_ctxdma)
        .map(|b| b.inst_32b_idx);
    let inst_32b_idx = if let Some(idx) = existing_idx {
        idx
    } else {
        let mut cand = g.disp_next_inst_idx.max(0x100);
        let mut found = None;
        for _ in 0..0x700u16 {
            if cand >= 0x800 {
                cand = 0x100;
            }
            let c = usize::from(cand);
            if (g.disp_inst_used[c >> 6] & (1u64 << (c & 63))) == 0 {
                found = Some(cand);
                break;
            }
            cand = cand.wrapping_add(1);
        }
        let Some(idx) = found else {
            return ST_NO_MEMORY;
        };
        g.disp_next_inst_idx = if idx + 1 >= 0x800 { 0x100 } else { idx + 1 };
        // Commit 5-dword descriptor at disp_instmem_pa + (idx << 5) (`instmemCommitContextDma_v03_00`).
        let desc_pa = g.disp_instmem_pa + (u64::from(idx) << 5);
        let end = phys_addr.saturating_add(limit);
        let w0 =
            target | if !read_only { 0x4 } else { 0 } | if block_linear { 0x10_0000 } else { 0 };
        let w1 = (phys_addr >> 8) as u32;
        let w2 = (phys_addr >> 40) as u32;
        let w3 = (end >> 8) as u32;
        let w4 = (end >> 40) as u32;
        g.mem.wr32_words(desc_pa, &[w0, w1, w2, w3, w4]);
        idx
    };
    // Find a free tracking slot in g.disp_binds.
    let Some(bind_slot) = g.disp_binds.iter().position(|b| !b.used) else {
        return ST_NO_MEMORY;
    };
    // O(1) linear probe of the 1024-entry hash table via `disp_hash_used` bitmask.
    let base_hash = disp_instmem_hash(client, h_ctxdma, chn_num);
    let mut hash_slot = None;
    for probe in 0..1024u32 {
        let s = ((base_hash + probe) & 0x3ff) as usize;
        if (g.disp_hash_used[s >> 6] & (1u64 << (s & 63))) == 0 {
            hash_slot = Some(s as u32);
            break;
        }
    }
    let Some(slot) = hash_slot else {
        return ST_NO_MEMORY;
    };
    let word1 =
        (client & 0x3fff) | ((u32::from(inst_32b_idx) << 14) & 0x01ff_c000) | (chn_num << 25);
    let ht_pa = g.disp_instmem_pa + u64::from(slot) * 8;
    g.mem.wr32_words(ht_pa, &[h_ctxdma, word1]);
    if g.fb_flush().is_err() {
        g.mem.wr32_words(ht_pa, &[0, 0]);
        return ST_INVALID_STATE;
    }
    let iu = usize::from(inst_32b_idx);
    g.disp_inst_used[iu >> 6] |= 1u64 << (iu & 63);
    let hs = slot as usize;
    g.disp_hash_used[hs >> 6] |= 1u64 << (hs & 63);
    g.disp_binds[bind_slot] = crate::ga10x::DispInstBind {
        used: true,
        client,
        ctxdma: h_ctxdma,
        chn_num,
        hash_slot: slot as u16,
        inst_32b_idx,
    };
    if bind_slot + 1 > usize::from(g.disp_binds_hi) {
        g.disp_binds_hi = (bind_slot + 1) as u16;
    }
    trace(
        b"disp instmem bind (ctxdma, chan, chn_num, slot)\0",
        h_ctxdma,
        h_channel,
        chn_num,
        slot,
    );
    0
}

fn clear_disp_bind_slot(g: &mut Ga10xGpu, i: usize) {
    let b = g.disp_binds[i];
    if !b.used {
        return;
    }
    let ht_pa = g.disp_instmem_pa + u64::from(b.hash_slot) * 8;
    g.mem.wr32_words(ht_pa, &[0, 0]);
    let hs = usize::from(b.hash_slot);
    g.disp_hash_used[hs >> 6] &= !(1u64 << (hs & 63));
    g.disp_binds[i].used = false;
    let mut hi = usize::from(g.disp_binds_hi);
    while hi > 0 && !g.disp_binds[hi - 1].used {
        hi -= 1;
    }
    g.disp_binds_hi = hi as u16;
    if !g.disp_binds[..hi]
        .iter()
        .any(|o| o.used && o.inst_32b_idx == b.inst_32b_idx)
    {
        let iu = usize::from(b.inst_32b_idx);
        g.disp_inst_used[iu >> 6] &= !(1u64 << (iu & 63));
    }
}

/// Unbinds `h_ctxdma` from `h_channel` in `disp_instmem_pa` (`0x0002_0103`).
#[inline(never)]
fn disp_instmem_unbind(
    g: &mut Ga10xGpu,
    node: &Node,
    client: u32,
    h_ctxdma: u32,
    h_channel: u32,
) -> u32 {
    if g.disp_instmem_pa == 0 {
        return 0;
    }
    let Some(chn_num) = disp_channel_num(node, client, h_channel) else {
        return ST_INVALID_ARGUMENT;
    };
    let mut cleared = false;
    let hi = usize::from(g.disp_binds_hi);
    for i in 0..hi {
        let b = g.disp_binds[i];
        if b.used && b.client == client && b.ctxdma == h_ctxdma && b.chn_num == chn_num {
            clear_disp_bind_slot(g, i);
            cleared = true;
        }
    }
    if cleared {
        let _ = g.fb_flush();
    }
    0
}

/// Unbinds all hash entries for `(client, h_ctxdma)` on `0x0002` free.
#[inline(never)]
fn disp_instmem_unbind_all(g: &mut Ga10xGpu, client: u32, h_ctxdma: u32) {
    if g.disp_instmem_pa == 0 {
        return;
    }
    let mut cleared = false;
    let hi = usize::from(g.disp_binds_hi);
    for i in 0..hi {
        let b = g.disp_binds[i];
        if b.used && b.client == client && b.ctxdma == h_ctxdma {
            clear_disp_bind_slot(g, i);
            cleared = true;
        }
    }
    if cleared {
        let _ = g.fb_flush();
    }
}

/// Unbinds all hash entries for `client` on client teardown.
#[inline(never)]
fn disp_instmem_unbind_client(g: &mut Ga10xGpu, client: u32) {
    if g.disp_instmem_pa == 0 {
        return;
    }
    let mut cleared = false;
    let hi = usize::from(g.disp_binds_hi);
    for i in 0..hi {
        let b = g.disp_binds[i];
        if b.used && b.client == client {
            clear_disp_bind_slot(g, i);
            cleared = true;
        }
    }
    if cleared {
        let _ = g.fb_flush();
    }
}

/// Updates an existing `NV01_CONTEXT_DMA` descriptor in `disp_instmem_pa` (`0x0002_0101`).
#[inline(never)]
fn disp_instmem_update(g: &mut Ga10xGpu, client: u32, h_ctxdma: u32, params: &[u8]) -> u32 {
    if g.disp_instmem_pa == 0 {
        return 0;
    }
    let embedded_h = rd(params, 0x14);
    if embedded_h != 0 && embedded_h != h_ctxdma {
        return ST_INVALID_ARGUMENT;
    }
    let hi = usize::from(g.disp_binds_hi);
    let Some(idx) = g.disp_binds[..hi]
        .iter()
        .find(|b| b.used && b.client == client && b.ctxdma == h_ctxdma)
        .map(|b| b.inst_32b_idx)
    else {
        return 0;
    };
    let flags = rd(params, 0x20);
    let desc_pa = g.disp_instmem_pa + (u64::from(idx) << 5);
    let old_base =
        (u64::from(g.mem.rd32(desc_pa + 4)) << 8) | (u64::from(g.mem.rd32(desc_pa + 8)) << 40);
    let old_end =
        (u64::from(g.mem.rd32(desc_pa + 12)) << 8) | (u64::from(g.mem.rd32(desc_pa + 16)) << 40);
    let mut base = old_base;
    let mut end = old_end;
    if flags & 1 != 0 {
        base = u64::from(rd(params, 0)) | (u64::from(rd(params, 4)) << 32);
        if flags & 2 == 0 {
            let rel_lim = old_end.saturating_sub(old_base);
            end = base.saturating_add(rel_lim);
        }
    }
    if flags & 2 != 0 {
        let lim = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
        end = base.saturating_add(lim);
    }
    g.mem.wr32_words(
        desc_pa + 4,
        &[
            (base >> 8) as u32,
            (base >> 40) as u32,
            (end >> 8) as u32,
            (end >> 40) as u32,
        ],
    );
    let _ = g.fb_flush();
    0
}

fn subdevice_of(client: u32, gpu: u32) -> Option<u32> {
    table()
        .iter()
        .find(|m| m.used && m.client == client && m.class == 0x2080 && m.gpu == gpu)
        .map(|m| m.object)
}

pub(crate) fn subdevice_of_for_gpu(client: u32, gpu: u32) -> Option<u32> {
    subdevice_of(client, gpu)
}

/// Cancels any deferred, queued, or in-flight kernel event callbacks for `(client, handle)`
/// across every active GPU ring. A channel on GPU A may trigger a same-client System ContextDma
/// event whose source retains GPU B (`ev.gpu_id`), so cancellation must not restrict itself to
/// `_gpu`.
#[inline(never)]
pub(crate) fn cancel_kernel_event(gpu: u32, client: u32, handle: u32) {
    if gpu != 0 {
        crate::ga10x_events::SEMSURF_KCB.cancel_scoped(client, handle, Some(&[gpu]));
    } else {
        crate::ga10x_events::SEMSURF_KCB.cancel(client, handle);
    }
    if !kcb_may_exist(client, handle) {
        return;
    }
    purge_deferred_kcbs(client, handle);
    ga10x::each_active(|g| {
        if kcb_may_exist_gpu(g.gpu_id, client, handle) {
            g.ev.cancel_kernel_cb(client, handle);
        }
    });
    kcb_track_remove(client, handle);
}
#[inline(never)]
/// Forgets every root mirror of `client` under `owner` without touching the firmware.
fn forget_client(client: u32, owner: u64) {
    let hi = mirror_hi();
    for i in 0..hi {
        let e = table()[i];
        if e.used && e.client == client && e.owner == owner {
            clear_mirror_slot(i);
        }
    }
}

/// The GPUs whose root mirror authorizes work on `client` for `owner`.
///
/// Handles are per-file names, not identities: two processes can own a root with the same value,
/// and a client freed by numeric handle travels to every GPU session that mirrors it.  Only the
/// caller's own mirror authorizes the free, so the mirror is filtered by owner here rather than
/// trusted by the handle alone.  The scope must be read while the mirrors still exist: the close
/// failure path forgets them, and after that no owner-scoped cleanup can name this client again.
fn authorized_gpus(client: u32, owner: u64) -> ([u32; 8], usize) {
    let mut a = [0u32; 8];
    let mut n = 0;
    for r in active_roots() {
        if r.used && r.client == client && r.owner == owner && n < 8 {
            a[n] = r.gpu;
            n += 1;
        }
    }
    (a, n)
}

#[inline(never)]
fn free_client(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    owner: u64,
) -> u32 {
    let (authorized, nauth) = authorized_gpus(client, owner);
    let authorized = &authorized[..nauth];
    // Every host-side cleanup below runs on the same authorization: after a handle is reused by a
    // session on another GPU, an unscoped purge would wipe that session's records and still leave
    // its firmware root bound.
    if !authorized.is_empty() {
        crate::ga10x_events::SEMSURF_KCB.cancel_scoped(client, 0, Some(authorized));
    }
    if kcb_may_exist(client, 0) {
        purge_deferred_kcbs_scoped(client, 0, Some(authorized));
        for &gpu in authorized {
            if let Some(g) = ga10x::get(gpu) {
                g.ev.cancel_kernel_cb(client, 0);
            }
            kcb_track_remove_gpu(gpu, client, 0);
        }
    }
    drop_mem_mapper_client(client, owner);
    clear_nonstall_actions_client(client, authorized);
    #[cfg(test)]
    run_test_close_hook(client, true);
    let mut status = 0u32;
    // A mixed result must not keep the scheduler records of the GPUs that did confirm the free: their
    // root mirror is already dropped, so no retry will ever come back for them, and the records would
    // sit there for the life of the driver.
    let mut cleared = [0u32; 8];
    let mut ncleared = 0;
    for &gpu in authorized {
        if let Some(g) = ga10x::get(gpu) {
            g.clear_nvenc_overflow_client(client);
            if g.compute_mode_res_client == client {
                g.compute_mode_res_client = 0;
            }
            if root_has_zbc_mutated(gpu, client) || g.zbc_mutated {
                g.rm_ctrl_cache.invalidate_keyed(0x9096_0107);
            }
            if g.disp_instmem_pa != 0 && g.disp_binds_hi != 0 && disp_bind_may_have_client(client) {
                disp_instmem_unbind_client(g, client);
            }
            disp_bind_track_remove_gpu_client(gpu, client);
            purge_modeset_client(gpu, client);
            let r = g.rm_free(client, 0, client);
            trace(
                b"free client (client, gpu, status)\0",
                client,
                gpu,
                err(r),
                0,
            );
            if rm_free_confirmed(r) {
                objs::client_free(g, client);
                // the client's events posted before the free must not wake a later client with the same handle
                g.purge_gsp_posted_events(client, None);
                // GSP-RM confirmed the free: the root mirror is dead state now. Confirmation
                // includes OBJECT_NOT_FOUND, because a retried free whose earlier reply was lost
                // finds the object already gone -- the same status the reclaimer and the KMS
                // teardown accept as a release.
                drop_client(gpu, client);
                if ncleared < cleared.len() {
                    cleared[ncleared] = gpu;
                    ncleared += 1;
                }
            } else {
                objs::retire_channels_host(g, client, None);
                if status == 0 {
                    // Keep the root mirror so the caller's retry re-issues rm_free instead of finding an
                    // empty table and reporting success.  A later failing GPU keeps the mirror too, but
                    // does not overwrite the first status this call reports.
                    status = err(r);
                }
            }
        } else {
            // No live GSP-RM session for this GPU, so nothing can be freed any more; drop the stale
            // mirror instead of retrying forever, and report that as a failure: "no session" is not
            // the firmware confirming the free.
            if status == 0 {
                status = ST_INVALID_STATE;
            }
            drop_client(gpu, client);
            if ncleared < cleared.len() {
                cleared[ncleared] = gpu;
                ncleared += 1;
            }
        }
    }
    if ncleared > 0 {
        // Scoped like the firmware free above: a handle another session reuses on another GPU keeps
        // its scheduler records, and a GPU whose free was refused keeps them for the retry.
        gpu_nice.remove_client_scoped(client, Some(&cleared[..ncleared]));
    }
    status
}

#[inline(never)]
fn apply_tsg_policy_ga10x(
    g: &mut Ga10xGpu,
    client: u32,
    tsg_handle: u32,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
    sched_now: bool,
    preempt_now: bool,
    preempt_wait: bool,
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let is_timeout = |r: Result<u32, i32>| matches!(r, Err(crate::ga10x_gsp::ETIMEDOUT) | Ok(0x65));
    let mut sched_outcome = SchedSyncOutcome::Applied;
    if sched_now {
        let mut il = (policy.interleave as u32).to_le_bytes();
        let r_il = g.rm_control_staged(
            client,
            tsg_handle,
            nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            &mut il,
        );
        if r_il != Ok(0) {
            trace(
                b"gpu_nice SET_INTERLEAVE err (tsg, status)\0",
                tsg_handle,
                err(r_il.map_err(|(e, _)| e)),
                0,
                0,
            );
            let (outcome, timed_out) = classify_ga10x_interleave_result(r_il);
            if timed_out {
                return (
                    outcome,
                    if preempt_now {
                        PreemptSyncOutcome::Rejected
                    } else {
                        PreemptSyncOutcome::Applied
                    },
                    true,
                );
            }
            sched_outcome = outcome;
        } else {
            let mut ts = policy.timeslice_us.to_le_bytes();
            let r_ts = g.rm_control(
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
                &mut ts,
            );
            if r_ts != Ok(0) {
                trace(
                    b"gpu_nice SET_TIMESLICE err (tsg, status)\0",
                    tsg_handle,
                    err(r_ts),
                    0,
                    0,
                );
                if is_timeout(r_ts) {
                    return (
                        SchedSyncOutcome::PartialUnknown,
                        if preempt_now {
                            PreemptSyncOutcome::Rejected
                        } else {
                            PreemptSyncOutcome::Applied
                        },
                        true,
                    );
                }
                sched_outcome = SchedSyncOutcome::PartialUnknown;
            }
        }
    }

    let mut preempt_outcome = PreemptSyncOutcome::Applied;
    if preempt_now {
        if sched_outcome != SchedSyncOutcome::Applied {
            preempt_outcome = PreemptSyncOutcome::Rejected;
        } else {
            let mut pr = [0u8; 8];
            if preempt_wait {
                pr[0] = 1; // bWait = NV_TRUE
                pr[1] = 1; // bManualTimeout = NV_TRUE
                wr(&mut pr, 4, 5_000);
            }
            let r_pr = g.rm_control_staged(
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_PREEMPT,
                &mut pr,
            );
            if r_pr != Ok(0) {
                trace(
                    b"gpu_nice PREEMPT err (tsg, status)\0",
                    tsg_handle,
                    err(r_pr.map_err(|(e, _)| e)),
                    0,
                    0,
                );
                let (po, ambiguous) = classify_ga10x_preempt_result(r_pr);
                if ambiguous {
                    return (sched_outcome, po, true);
                }
                preempt_outcome = po;
            }
        }
    }
    (sched_outcome, preempt_outcome, false)
}

/// Applies a pending `gpu_nice` TSG scheduling update onto an active GA10x+ GSP-RM session.
/// Caller holds `nv_rs_rmapi_lock`. Returns `(sched_outcome, preempt_outcome, channels_ok, timed_out)`.
#[inline(never)]
pub(crate) fn apply_gpu_nice_sync(
    action: &nv_rs_core::gpu_nice::TsgSyncAction,
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let Some(g) = ga10x::get(action.gpu_id) else {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    };
    if find(action.client, action.handle).is_none() {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    }
    let (sched_outcome, preempt_outcome, timed_out) = if action.sched_now || action.preempt_now {
        apply_tsg_policy_ga10x(
            g,
            action.client,
            action.handle,
            &action.policy,
            action.sched_now,
            action.preempt_now,
            action.preempt_wait,
        )
    } else {
        (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            false,
        )
    };
    (sched_outcome, preempt_outcome, true, timed_out)
}

#[cfg(test)]
static TEST_CLOSE_HOOK: std::sync::Mutex<Option<fn(u32, bool)>> = std::sync::Mutex::new(None);

#[cfg(test)]
fn run_test_close_hook(client: u32, after_action_clear: bool) {
    let hook = *TEST_CLOSE_HOOK.lock().unwrap();
    if let Some(f) = hook {
        f(client, after_action_clear);
    }
}

#[cfg(test)]
pub(crate) fn test_set_close_hook(hook: Option<fn(u32, bool)>) {
    *TEST_CLOSE_HOOK.lock().unwrap() = hook;
}

#[cfg(test)]
pub(crate) fn test_seed_client_root_and_action(
    gpu: u32,
    client: u32,
    owner: u64,
    source: u32,
    ev_idx: u32,
    action: u32,
) {
    assert!(add(Mirror {
        used: true,
        zbc_mutated: false,
        gpu,
        owner,
        client,
        parent: 0,
        object: client,
        class: CLASS_ROOT,
        engine_id: 0,
        descendant_alloc_key: 0,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        next: 0,
    }));
    set_nonstall_action(client, gpu, source, ev_idx, action);
}

#[cfg(test)]
pub(crate) fn test_has_nonstall_action(client: u32, source: u32, ev_idx: u32) -> bool {
    let table = unsafe { &*core::ptr::addr_of!(NONSTALL_ACTIONS) };
    table
        .iter()
        .any(|e| e.used && e.client == client && e.source == source && e.ev_idx == ev_idx)
}

#[cfg(test)]
pub(crate) fn test_clear_fast_nonstall_state() {
    let actions = unsafe { &mut *core::ptr::addr_of_mut!(NONSTALL_ACTIONS) };
    for e in actions.iter_mut() {
        *e = EMPTY_NONSTALL_ACTION;
    }
    LAST_FAST_EV_GEN.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    LAST_FAST_ACT_GEN.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    LAST_FAST_ASYNC.store(u32::MAX, core::sync::atomic::Ordering::Relaxed);
}

/// A file was released: its clients go, in GSP-RM too.
#[inline(never)]
pub(crate) fn close(gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable, owner: u64) {
    while let Some(c) = active_roots()
        .iter()
        .find(|e| e.used && e.owner == owner)
        .map(|e| e.client)
    {
        // One hook per client, not per attempt: it injects the interrupt that arrives
        // before this client's routing is touched, and a retry is the same teardown.
        #[cfg(test)]
        run_test_close_hook(c, false);
        unpublish_fast_semsurf_client(c);
        let mut status = 0u32;
        for _ in 0..CLOSE_FREE_TRIES {
            status = free_client(gpu_nice, c, owner);
            // `free_client` keeps the root mirror exactly when a retry still has something to free:
            // firmware refusing the free leaves it, a confirmed free and an absent session both drop
            // it.  Without the mirror a retry can only repeat the host-side cleanup and then report
            // the same failure, so stop here instead.
            if status == 0 || find_owned_root_any(c, owner).is_none() {
                break;
            }
        }
        if status != 0 {
            trace(b"close: client free failed (client, status)\0", c, status, 0, 0);
            // The scope must be read before the mirrors go: once they are forgotten no
            // owner-scoped cleanup can name this client again, and the scheduler records it may
            // have left behind would then occupy their slots for the life of the machine.
            let (authorized, nauth) = authorized_gpus(c, owner);
            forget_client(c, owner);
            // The TSGs stay behind only when the firmware refused the free; a handle another
            // session reuses on another GPU keeps its records.
            gpu_nice.remove_client_scoped(c, Some(&authorized[..nauth]));
        }
    }
}

/// nvdriver destroyed objects of `gpu` on its own (the last device-file close: `gpu_release_with`): their GSP-RM
/// mirrors go too, so a client reopening the GPU can use the same handles again.
#[inline(never)]
pub(crate) fn sync_gpu(node: &mut Node, gpu: u32) {
    let Some(g) = ga10x::get(gpu) else { return };
    loop {
        let gone = table()
            .iter()
            .find(|m| m.is_device_of(gpu) && node.classes.find(m.client, m.object).is_none())
            .copied();
        let Some(m) = gone else { break };
        let r = g.rm_free(m.client, m.parent, m.object);
        trace(
            b"free detached device (client, object, status)\0",
            m.client,
            m.object,
            err(r),
            0,
        );
        drop_subtree(
            &mut node.gpu_nice,
            Some(&mut *g),
            r == Ok(0),
            gpu,
            m.client,
            m.object,
        );
    }
}

// ---- Lock-decoupled 0x00da SemaphoreSurface fast path ----
//
// Stock OGKM 620.73.04 (`g_sem_surf_nvoc.c:152,167,182`, `sem_surf.c:1681`) marks
// `0x00da_0003` (`REGISTER_WAITER`) as `RMCTRL_FLAGS_NO_API_LOCK | RMCTRL_FLAGS_NO_GPUS_LOCK`
// and `0x00da_0004` / `0x00da_0005` as `RMCTRL_FLAGS_API_LOCK_READONLY | RMCTRL_FLAGS_NO_GPUS_LOCK`.
// Mirroring that split with a dedicated leaf spinlock (`FAST_SEMSURF_LOCK`) + per-slot
// `FAST_SEMSURF_INFLIGHT` pin counts eliminates 100% of compositor `D`-state freezes behind
// `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` while keeping zero-UAF teardown guarantees.

const MAX_FAST_SEMSURFS: usize = 512;
const MAX_FAST_SEMSURF_WAITERS: usize = 512;
const FAST_SEMSURF_BITMAP_WORDS: usize = MAX_FAST_SEMSURFS / 64;
const FAST_SEMSURF_STRIDE: u64 = nv_rs_core::rmapi::gpu::SEMSURF_STRIDE;
const FAST_SEMSURF_MONITORED_FENCE_OFF: u64 = nv_rs_core::rmapi::gpu::SEMSURF_MONITORED_FENCE_OFF;
const FAST_SEMSURF_MAX_SUBMITTED_OFF: u64 = nv_rs_core::rmapi::gpu::SEMSURF_MAX_SUBMITTED_OFF;
const ST_OUT_OF_RANGE: u32 = 0x2c;
const ST_ALREADY_SIGNALLED: u32 = 0x7b;

#[derive(Clone, Copy)]
struct FastSemSurf {
    active: bool,
    same_as_sem: bool,
    is_64bit: bool,
    monitored_fence: bool,
    atomic_pinned: bool,
    client: u32,
    handle: u32,
    parent: u32,
    device: u32,
    semsurf_id: u32,
    gpu: u32,
    sem_pages: u64,
    sem_size: u64,
    max_pages: u64,
    max_size: u64,
    slots: u64,
}

impl FastSemSurf {
    const EMPTY: Self = Self {
        active: false,
        same_as_sem: false,
        is_64bit: false,
        monitored_fence: false,
        atomic_pinned: false,
        client: 0,
        handle: 0,
        parent: 0,
        device: 0,
        semsurf_id: 0,
        gpu: 0,
        sem_pages: 0,
        sem_size: 0,
        max_pages: 0,
        max_size: 0,
        slots: 0,
    };
}

#[derive(Clone, Copy)]
struct FastSemWaiter {
    active: bool,
    firing: bool,
    satisfied: bool,
    cancel_requested: bool,
    direct_cb: bool,
    threshold_pending: bool,
    kcb_reserved: bool,
    surf_slot: u16,
    semsurf_id: u32,
    gpu: u32,
    client: u32,
    handle: u32,
    index: u64,
    wait_val: u64,
    new_val: u64,
    notify_handle: u64,
    callback_fn: u64,
    callback_arg: u64,
    order: u64,
}

impl FastSemWaiter {
    const EMPTY: Self = Self {
        active: false,
        firing: false,
        satisfied: false,
        cancel_requested: false,
        direct_cb: false,
        threshold_pending: false,
        kcb_reserved: false,
        surf_slot: 0,
        semsurf_id: 0,
        gpu: 0,
        client: 0,
        handle: 0,
        index: 0,
        wait_val: 0,
        new_val: 0,
        notify_handle: 0,
        callback_fn: 0,
        callback_arg: 0,
        order: 0,
    };
}

#[derive(Clone, Copy)]
struct FiredFastSemWaiter {
    handle: u32,
    callback_fn: u64,
    callback_arg: u64,
}

/// Dedicated lightweight leaf lock for `0x00da` SemaphoreSurface fast-path metadata & waiters.
/// Completely independent of `nv_rs_rm_api_lock`, `nv_rs_rmapi_lock`, and `nv_rs_kms_lock`.
/// NEVER held across sleeping calls (`OsMemory` / `nv_rs_rmapi_alloc_lock`) or external callbacks.
/// Backed by a real Linux `spinlock_t` in `rmapi_node.c` so `SCHED_FIFO` `ga10x_thread` cannot
/// preempt a `SCHED_OTHER` holder on preemptible kernels.
#[cfg(any(test, feature = "host"))]
static FAST_SEMSURF_LOCK: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static FAST_SEMSURF_COUNT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
static FAST_SEMSURF_WAITER_COUNT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
static FAST_SEMSURF_WAITERS_OVERFLOWED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static HAS_RM_SEMSURF_OR_MM_WAITERS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static FAST_THRESHOLD_RAISE_INFLIGHT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
static FAST_SEMSURF_INFLIGHT: [core::sync::atomic::AtomicU32; MAX_FAST_SEMSURFS] =
    [const { core::sync::atomic::AtomicU32::new(0) }; MAX_FAST_SEMSURFS];
static FAST_SEMSURF_THRESHOLD_GEN: [core::sync::atomic::AtomicU64; MAX_FAST_SEMSURFS] =
    [const { core::sync::atomic::AtomicU64::new(0) }; MAX_FAST_SEMSURFS];
static FAST_SEMSURF_CB_INFLIGHT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
static TEST_RM_ENGINE_EVENTS_KICKS: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
static TEST_QUEUED_KCBS: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
static TEST_FORCE_KCB_FULL: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static mut FAST_SEMSURFS: [FastSemSurf; MAX_FAST_SEMSURFS] =
    [FastSemSurf::EMPTY; MAX_FAST_SEMSURFS];
static mut FAST_SEMSURF_WAITERS: [FastSemWaiter; MAX_FAST_SEMSURF_WAITERS] =
    [FastSemWaiter::EMPTY; MAX_FAST_SEMSURF_WAITERS];

struct FastSemSurfLockGuard;

impl FastSemSurfLockGuard {
    #[inline(always)]
    fn acquire() -> Self {
        #[cfg(not(any(test, feature = "host")))]
        unsafe {
            nv_rs_fast_semsurf_lock_acquire();
        }
        #[cfg(any(test, feature = "host"))]
        {
            while FAST_SEMSURF_LOCK
                .compare_exchange_weak(
                    false,
                    true,
                    core::sync::atomic::Ordering::Acquire,
                    core::sync::atomic::Ordering::Relaxed,
                )
                .is_err()
            {
                core::hint::spin_loop();
            }
        }
        Self
    }
}

impl Drop for FastSemSurfLockGuard {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(not(any(test, feature = "host")))]
        unsafe {
            nv_rs_fast_semsurf_lock_release();
        }
        #[cfg(any(test, feature = "host"))]
        {
            FAST_SEMSURF_LOCK.store(false, core::sync::atomic::Ordering::Release);
        }
    }
}

/// Pins `FAST_SEMSURFS[idx]` so concurrent `RM_FREE` / `kms_semsurf_destroy` / `close`
/// waits for `FAST_SEMSURF_INFLIGHT[idx] == 0` before releasing the backing sysmem pages.
struct FastSemSurfPin {
    idx: usize,
    rec: FastSemSurf,
}

impl Drop for FastSemSurfPin {
    #[inline(always)]
    fn drop(&mut self) {
        FAST_SEMSURF_INFLIGHT[self.idx].fetch_sub(1, core::sync::atomic::Ordering::Release);
    }
}

#[inline(always)]
fn copy_fast_semsurf_fields(dst: &mut FastSemSurf, src: &FastSemSurf) {
    dst.active = src.active;
    dst.same_as_sem = src.same_as_sem;
    dst.is_64bit = src.is_64bit;
    dst.monitored_fence = src.monitored_fence;
    dst.atomic_pinned = src.atomic_pinned;
    dst.client = src.client;
    dst.handle = src.handle;
    dst.parent = src.parent;
    dst.device = src.device;
    dst.semsurf_id = src.semsurf_id;
    dst.gpu = src.gpu;
    dst.sem_pages = src.sem_pages;
    dst.sem_size = src.sem_size;
    dst.max_pages = src.max_pages;
    dst.max_size = src.max_size;
    dst.slots = src.slots;
}

/// Memory access contract for the lock-decoupled `0x00da` SemaphoreSurface fast path.
/// Implementations synchronize solely via `nv_rs_rmapi_alloc_lock` and MUST NOT require
/// `nv_rs_rmapi_lock`.
trait FastSemSurfMem {
    fn read_u64(&mut self, gpu: u32, pages: u64, offset: u64) -> Result<u64, nv_rs_abi::NvStatus>;
    fn read_u32(&mut self, gpu: u32, pages: u64, offset: u64) -> Result<u32, nv_rs_abi::NvStatus>;
    fn write_bytes(&mut self, gpu: u32, pages: u64, offset: u64, bytes: &[u8])
        -> nv_rs_abi::NvStatus;
    fn cmpxchg_u64(
        &mut self,
        gpu: u32,
        pages: u64,
        offset: u64,
        expected: u64,
        desired: u64,
    ) -> Result<u64, nv_rs_abi::NvStatus>;
    fn cmpxchg_u32(
        &mut self,
        gpu: u32,
        pages: u64,
        offset: u64,
        expected: u32,
        desired: u32,
    ) -> Result<u32, nv_rs_abi::NvStatus>;
    fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)>;
}

struct AllocLockedSemMem;

impl FastSemSurfMem for AllocLockedSemMem {
    fn read_u64(&mut self, gpu: u32, pages: u64, offset: u64) -> Result<u64, nv_rs_abi::NvStatus> {
        let mut buf = [0u8; 8];
        let st = crate::rmapi_node::memory_os::alloc_locked_kernel_read(gpu, pages, offset, &mut buf);
        if st == nv_rs_core::rmapi::status::OK {
            Ok(rd64(&buf, 0))
        } else {
            Err(st)
        }
    }
    fn read_u32(&mut self, gpu: u32, pages: u64, offset: u64) -> Result<u32, nv_rs_abi::NvStatus> {
        let mut buf = [0u8; 4];
        let st = crate::rmapi_node::memory_os::alloc_locked_kernel_read(gpu, pages, offset, &mut buf);
        if st == nv_rs_core::rmapi::status::OK {
            Ok(rd(&buf, 0))
        } else {
            Err(st)
        }
    }
    fn write_bytes(
        &mut self,
        gpu: u32,
        pages: u64,
        offset: u64,
        bytes: &[u8],
    ) -> nv_rs_abi::NvStatus {
        crate::rmapi_node::memory_os::alloc_locked_kernel_write(gpu, pages, offset, bytes)
    }
    fn cmpxchg_u64(
        &mut self,
        gpu: u32,
        pages: u64,
        offset: u64,
        expected: u64,
        desired: u64,
    ) -> Result<u64, nv_rs_abi::NvStatus> {
        crate::rmapi_node::memory_os::alloc_locked_cmpxchg_u64(gpu, pages, offset, expected, desired)
    }
    fn cmpxchg_u32(
        &mut self,
        gpu: u32,
        pages: u64,
        offset: u64,
        expected: u32,
        desired: u32,
    ) -> Result<u32, nv_rs_abi::NvStatus> {
        crate::rmapi_node::memory_os::alloc_locked_cmpxchg_u32(gpu, pages, offset, expected, desired)
    }
    fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)> {
        crate::rmapi_node::memory_os::read_kernel_callback_ex_ptr(addr)
    }
}

#[inline(always)]
fn schedule_engine_events_now() {
    #[cfg(not(any(test, feature = "host")))]
    unsafe {
        nv_rs_rmapi_engine_events_now();
    }
    #[cfg(test)]
    {
        TEST_RM_ENGINE_EVENTS_KICKS.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
    }
}

/// Registers a KMS-owned `0x00da` SemaphoreSurface handle into the lock-decoupled fast table.
/// Caller holds `nv_rs_rmapi_lock`.
#[inline(never)]
fn register_fast_semsurf(node: &Node, client: u32, handle: u32) {
    if client == 0 || handle == 0 {
        return;
    }
    let Some(entry) = node.classes.find(client, handle) else {
        return;
    };
    if entry.kind != nv_rs_core::rmapi::gpu::Kind::SemaphoreSurface || entry.instance == 0 {
        return;
    }
    let Some(rec) = node.classes.find_semsurf(entry.instance) else {
        return;
    };
    let Some(sem_mem) = node.classes.memory.find(0, rec.sem_pin) else {
        return;
    };
    let Backing::System {
        pages: sem_pages, ..
    } = sem_mem.backing
    else {
        return;
    };
    let (max_pages, max_size) = if !rec.same_as_sem && rec.max_pin != 0 {
        let Some(max_mem) = node.classes.memory.find(0, rec.max_pin) else {
            return;
        };
        let Backing::System { pages, .. } = max_mem.backing else {
            return;
        };
        (pages, max_mem.size)
    } else {
        (0u64, 0u64)
    };
    let Some(slots) = node.classes.semsurf_slot_count(&rec) else {
        return;
    };
    let device = match node.classes.find(client, entry.parent) {
        Some(p) if p.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice => p.parent,
        Some(_) => entry.parent,
        None => 0,
    };
    // Pin atomic-CAS eligibility on the backing sysmem pages so concurrent DMA mappings cannot
    // introduce bounced/non-coherent aliases while lockless `cmpxchg` auto-updates are active.
    // Non-coherent / bounced surfaces cleanly stay on the locked RM path.
    let mut os = crate::rmapi_node::memory_os::KernelOs;
    if os.pin_atomic_backing(rec.gpu, sem_pages, 0, sem_mem.size).is_err() {
        return;
    }
    let pinned_max = !rec.same_as_sem && max_pages != 0;
    if pinned_max && os.pin_atomic_backing(rec.gpu, max_pages, 0, max_size).is_err() {
        os.unpin_atomic_backing(rec.gpu, sem_pages);
        return;
    }
    let new_rec = FastSemSurf {
        active: true,
        same_as_sem: rec.same_as_sem,
        is_64bit: rec.is_64bit,
        monitored_fence: rec.monitored_fence,
        atomic_pinned: true,
        client,
        handle,
        parent: entry.parent,
        device,
        semsurf_id: rec.id,
        gpu: rec.gpu,
        sem_pages,
        sem_size: sem_mem.size,
        max_pages,
        max_size,
        slots,
    };
    let (inserted, replaced_existing) = publish_fast_semsurf_entry_ex(&new_rec);
    if !inserted || replaced_existing {
        // Table full (unpin newly acquired pins) or replaced existing slot (keep its original pin).
        os.unpin_atomic_backing(rec.gpu, sem_pages);
        if pinned_max {
            os.unpin_atomic_backing(rec.gpu, max_pages);
        }
    }
    if inserted {
        if let Some(g) = ga10x::get(rec.gpu) {
            crate::ga10x_events::arm(g);
        }
    }
}

#[cfg(test)]
#[inline(never)]
fn publish_fast_semsurf_entry(new_rec: &FastSemSurf) -> bool {
    publish_fast_semsurf_entry_ex(new_rec).0
}

#[inline(never)]
fn publish_fast_semsurf_entry_ex(new_rec: &FastSemSurf) -> (bool, bool) {
    let _guard = FastSemSurfLockGuard::acquire();
    let table = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURFS) };
    let mut free_slot: Option<usize> = None;
    let mut i = 0usize;
    while i < MAX_FAST_SEMSURFS {
        let e = &mut table[i];
        if e.active && e.client == new_rec.client && e.handle == new_rec.handle {
            let was_pinned = e.atomic_pinned;
            copy_fast_semsurf_fields(e, new_rec);
            e.atomic_pinned = was_pinned;
            return (true, true);
        }
        if !e.active
            && free_slot.is_none()
            && FAST_SEMSURF_INFLIGHT[i].load(core::sync::atomic::Ordering::Acquire) == 0
        {
            free_slot = Some(i);
        }
        i += 1;
    }
    let Some(slot) = free_slot else {
        return (false, false);
    };
    copy_fast_semsurf_fields(&mut table[slot], new_rec);
    FAST_SEMSURF_COUNT.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
    (true, false)
}

#[inline(never)]
fn unpublish_fast_semsurf_matching<F: Fn(&FastSemSurf) -> bool>(
    pred: F,
    notify_gpu_teardown: bool,
) {
    if FAST_SEMSURF_COUNT.load(core::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut mask = [0u64; FAST_SEMSURF_BITMAP_WORDS];
    let mut unpin_mask = [0u64; FAST_SEMSURF_BITMAP_WORDS];
    let mut any = false;
    {
        let _guard = FastSemSurfLockGuard::acquire();
        let table = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURFS) };
        let mut i = 0usize;
        while i < MAX_FAST_SEMSURFS {
            if table[i].active && pred(&table[i]) {
                table[i].active = false;
                FAST_SEMSURF_COUNT.fetch_sub(1, core::sync::atomic::Ordering::AcqRel);
                mask[i >> 6] |= 1u64 << (i & 63);
                // Hold one INFLIGHT pin on EVERY unpublished slot until in-flight pumps
                // drain and armed waiters are retired, preventing slot reuse in between.
                FAST_SEMSURF_INFLIGHT[i].fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                if table[i].atomic_pinned {
                    unpin_mask[i >> 6] |= 1u64 << (i & 63);
                }
                any = true;
            }
            i += 1;
        }
    }
    if !any {
        return;
    }
    // Wait outside `FAST_SEMSURF_LOCK` for every other in-flight read/write/pump pin on
    // the unpublished slot(s) to finish before retiring armed waiters or freeing pages.
    let mut w = 0usize;
    while w < FAST_SEMSURF_BITMAP_WORDS {
        let mut bits = mask[w];
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let idx = (w << 6) + bit;
            while FAST_SEMSURF_INFLIGHT[idx].load(core::sync::atomic::Ordering::Acquire) > 1 {
                core::hint::spin_loop();
            }
            bits &= bits - 1;
        }
        w += 1;
    }
    // All pumps on `mask` have drained (`firing == false` for every remaining waiter).
    // Retire remaining waiters; on GPU teardown (`notify_gpu_teardown`), queue an error
    // completion into `SEMSURF_KCB` for every armed `callback_fn != 0` waiter so DRM/KMS
    // fence waiters still release their refcounts even if the GPU disappears before cancel.
    let mut queued_teardown_kcb = false;
    {
        let _guard = FastSemSurfLockGuard::acquire();
        let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
        let mut w_idx = 0usize;
        while w_idx < MAX_FAST_SEMSURF_WAITERS {
            if waiters[w_idx].active {
                let s_idx = waiters[w_idx].surf_slot as usize;
                if s_idx < MAX_FAST_SEMSURFS && (mask[s_idx >> 6] & (1u64 << (s_idx & 63))) != 0 {
                    if notify_gpu_teardown && waiters[w_idx].callback_fn != 0 {
                        let cb = crate::ga10x_events::PendingKernelCb {
                            gpu: waiters[w_idx].gpu,
                            client: waiters[w_idx].client,
                            class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX,
                            h_event: waiters[w_idx].handle,
                            data: 0,
                            status: 0x0000_0059, // NV_ERR_OPERATING_SYSTEM
                            callback_fn: waiters[w_idx].callback_fn,
                            callback_arg: waiters[w_idx].callback_arg,
                            ev_data: [0, 0],
                            ev_data_words: 0,
                        };
                        let queued = if waiters[w_idx].kcb_reserved {
                            waiters[w_idx].kcb_reserved = false;
                            crate::ga10x_events::SEMSURF_KCB.queue_reserved(cb)
                        } else {
                            crate::ga10x_events::SEMSURF_KCB.queue(cb)
                        };
                        if queued {
                            queued_teardown_kcb = true;
                        }
                    }
                    retire_fast_semsurf_waiter(&mut waiters[w_idx]);
                }
            }
            w_idx += 1;
        }
    }
    if queued_teardown_kcb {
        schedule_engine_events_now();
    }
    // Release our slot-reuse guard pins and any atomic page pins.
    w = 0;
    while w < FAST_SEMSURF_BITMAP_WORDS {
        let mut bits = mask[w];
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let idx = (w << 6) + bit;
            let hold_pin = (unpin_mask[w] & (1u64 << bit)) != 0;
            let (sem_pages, max_pages, same_as_sem) = if hold_pin {
                let e = unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURFS))[idx] };
                let sp = e.sem_pages;
                let mp = e.max_pages;
                let same = e.same_as_sem;
                e.atomic_pinned = false;
                (sp, mp, same)
            } else {
                (0, 0, true)
            };
            FAST_SEMSURF_INFLIGHT[idx].fetch_sub(1, core::sync::atomic::Ordering::Release);
            if hold_pin {
                if sem_pages != 0 {
                    crate::rmapi_node::memory_os::alloc_locked_unpin_atomic(sem_pages);
                }
                if !same_as_sem && max_pages != 0 {
                    crate::rmapi_node::memory_os::alloc_locked_unpin_atomic(max_pages);
                }
            }
            bits &= bits - 1;
        }
        w += 1;
    }
    while FAST_SEMSURF_CB_INFLIGHT.load(core::sync::atomic::Ordering::Acquire) != 0 {
        core::hint::spin_loop();
    }
}

/// Unpublishes any fast `0x00da` surface matching `(client, handle)` or descending from
/// `handle` (e.g. parent subdevice/device free) and drains in-flight users before RM free.
#[inline(never)]
pub(crate) fn unpublish_fast_semsurf(client: u32, handle: u32) {
    if client == 0 || handle == 0 {
        return;
    }
    unpublish_fast_semsurf_matching(
        |e| e.client == client && (e.handle == handle || e.parent == handle || e.device == handle),
        false,
    );
}

/// Unpublishes every fast `0x00da` surface belonging to `client` and drains in-flight users.
#[inline(never)]
pub(crate) fn unpublish_fast_semsurf_client(client: u32) {
    if client == 0 {
        return;
    }
    unpublish_fast_semsurf_matching(|e| e.client == client, false);
}

/// Unpublishes every fast `0x00da` surface on `gpu`, notifies armed kernel-callback waiters
/// via `SEMSURF_KCB` so callers release waiter/fence refcounts, and drains in-flight users.
#[inline(never)]
pub(crate) fn unpublish_fast_semsurf_gpu(gpu: u32) {
    unpublish_fast_semsurf_matching(|e| e.gpu == gpu, true);
}

fn find_fast_semsurf_slot(
    table: &[FastSemSurf; MAX_FAST_SEMSURFS],
    client: u32,
    handle: u32,
) -> Option<usize> {
    let mut i = 0usize;
    while i < MAX_FAST_SEMSURFS {
        let e = &table[i];
        if e.active && e.client == client && e.handle == handle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(never)]
fn mark_fast_semsurf_overflowed(client: u32, handle: u32) {
    if client == 0
        || handle == 0
        || FAST_SEMSURF_COUNT.load(core::sync::atomic::Ordering::Acquire) == 0
    {
        return;
    }
    let _guard = FastSemSurfLockGuard::acquire();
    let table = unsafe { &*core::ptr::addr_of!(FAST_SEMSURFS) };
    if find_fast_semsurf_slot(table, client, handle).is_some() {
        // A KMS `REGISTER_WAITER` on a fast-published surface fell back to RM. Mark
        // overflow before RM inserts the waiter so concurrent fast `UNREGISTER_WAITER`
        // calls defer to RM-locked order arbitration.
        FAST_SEMSURF_WAITERS_OVERFLOWED.store(true, core::sync::atomic::Ordering::SeqCst);
    }
}

#[inline(never)]
fn acquire_fast_semsurf(client: u32, handle: u32) -> Option<FastSemSurfPin> {
    if client == 0
        || handle == 0
        || FAST_SEMSURF_COUNT.load(core::sync::atomic::Ordering::Acquire) == 0
    {
        return None;
    }
    let _guard = FastSemSurfLockGuard::acquire();
    let table = unsafe { &*core::ptr::addr_of!(FAST_SEMSURFS) };
    if let Some(i) = find_fast_semsurf_slot(table, client, handle) {
        let e = &table[i];
        FAST_SEMSURF_INFLIGHT[i].fetch_add(1, core::sync::atomic::Ordering::AcqRel);
        let mut rec = FastSemSurf::EMPTY;
        copy_fast_semsurf_fields(&mut rec, e);
        return Some(FastSemSurfPin { idx: i, rec });
    }
    None
}

#[inline(always)]
fn map_fast_semsurf_status(st: nv_rs_abi::NvStatus) -> u32 {
    if st == nv_rs_core::rmapi::status::BUSY_RETRY {
        ST_BUSY_RETRY
    } else if st == nv_rs_core::rmapi::status::NOT_SUPPORTED {
        ST_NOT_SUPPORTED
    } else {
        ST_INVALID_STATE
    }
}

/// Exact 580.178.04 `_semsurfGetValue` (`0x269700`) operating on pinned sysmem tokens
/// outside `nv_rs_rmapi_lock` and `FAST_SEMSURF_LOCK` (the `gpu.rs` copy requires
/// `memory::Table<A>` locked under `nv_rs_rmapi_lock`).
#[inline(never)]
fn read_fast_semsurf_value(
    rec: &FastSemSurf,
    index: u64,
    os: &mut dyn FastSemSurfMem,
) -> Result<u64, u32> {
    let off = index
        .checked_mul(FAST_SEMSURF_STRIDE)
        .ok_or(ST_INVALID_STATE)?;
    if off
        .checked_add(FAST_SEMSURF_STRIDE)
        .is_none_or(|end| end > rec.sem_size)
    {
        return Err(ST_INVALID_STATE);
    }
    if rec.is_64bit || (!rec.same_as_sem && rec.max_pages == 0) {
        return os
            .read_u64(rec.gpu, rec.sem_pages, off)
            .map_err(map_fast_semsurf_status);
    }
    let sem32 = u64::from(
        os.read_u32(rec.gpu, rec.sem_pages, off)
            .map_err(map_fast_semsurf_status)?,
    );
    let (max_pages, max_size) = if rec.same_as_sem {
        (rec.sem_pages, rec.sem_size)
    } else {
        (rec.max_pages, rec.max_size)
    };
    if max_pages == 0
        || off
            .checked_add(FAST_SEMSURF_STRIDE)
            .is_none_or(|end| end > max_size)
    {
        return Err(ST_INVALID_STATE);
    }
    let mut max_sub = os
        .read_u64(rec.gpu, max_pages, off + FAST_SEMSURF_MAX_SUBMITTED_OFF)
        .map_err(map_fast_semsurf_status)?;
    if (max_sub & 0xffff_ffff) < sem32 {
        max_sub = max_sub.wrapping_sub(0x1_0000_0000);
    }
    Ok((max_sub & 0xffff_ffff_0000_0000) | sem32)
}

/// Atomically raises a 64-bit little-endian sysmem word to `target` iff its stored value is
/// strictly below `target`. Returns `Ok(true)` if this call raised the word, `Ok(false)` if
/// another writer already advanced it to `>= target`.
#[inline(never)]
fn atomic_raise_u64(
    gpu: u32,
    pages: u64,
    offset: u64,
    target: u64,
    os: &mut dyn FastSemSurfMem,
) -> Result<bool, u32> {
    let mut iter = 0u32;
    while iter < 16 {
        let cur = os
            .read_u64(gpu, pages, offset)
            .map_err(map_fast_semsurf_status)?;
        if cur >= target {
            return Ok(false);
        }
        match os.cmpxchg_u64(gpu, pages, offset, cur, target) {
            Ok(prev) if prev == cur => return Ok(true),
            Ok(prev) if prev >= target => return Ok(false),
            Ok(_) => iter += 1,
            Err(st) => return Err(map_fast_semsurf_status(st)),
        }
    }
    Err(ST_BUSY_RETRY)
}

/// Atomically raises a semaphore slot to `target` iff its current value is `< target`
/// (used by waiter auto-update in both pump and immediate-hit `REGISTER_WAITER` paths so a
/// concurrent `SET_VALUE` or GPU advance can never be overwritten backwards).
#[inline(never)]
fn raise_fast_semsurf_value(
    rec: &FastSemSurf,
    index: u64,
    target: u64,
    os: &mut dyn FastSemSurfMem,
) -> Result<bool, u32> {
    let off = index
        .checked_mul(FAST_SEMSURF_STRIDE)
        .ok_or(ST_INVALID_STATE)?;
    if off
        .checked_add(FAST_SEMSURF_STRIDE)
        .is_none_or(|end| end > rec.sem_size)
    {
        return Err(ST_INVALID_STATE);
    }
    if rec.is_64bit || (!rec.same_as_sem && rec.max_pages == 0) {
        return atomic_raise_u64(rec.gpu, rec.sem_pages, off, target, os);
    }
    let (max_pages, max_size) = if rec.same_as_sem {
        (rec.sem_pages, rec.sem_size)
    } else {
        (rec.max_pages, rec.max_size)
    };
    if max_pages == 0
        || off
            .checked_add(FAST_SEMSURF_STRIDE)
            .is_none_or(|end| end > max_size)
    {
        return Err(ST_INVALID_STATE);
    }
    // Atomically raise 64-bit `maxSubmitted` first so concurrent writers never move it backwards.
    let _ = atomic_raise_u64(
        rec.gpu,
        max_pages,
        off + FAST_SEMSURF_MAX_SUBMITTED_OFF,
        target,
        os,
    )?;
    let mut iter = 0u32;
    while iter < 16 {
        let sem32 = u64::from(
            os.read_u32(rec.gpu, rec.sem_pages, off)
                .map_err(map_fast_semsurf_status)?,
        );
        let mut max_sub = os
            .read_u64(rec.gpu, max_pages, off + FAST_SEMSURF_MAX_SUBMITTED_OFF)
            .map_err(map_fast_semsurf_status)?;
        if (max_sub & 0xffff_ffff) < sem32 {
            max_sub = max_sub.wrapping_sub(0x1_0000_0000);
        }
        let cur = (max_sub & 0xffff_ffff_0000_0000) | sem32;
        if cur >= target {
            return Ok(false);
        }
        match os.cmpxchg_u32(rec.gpu, rec.sem_pages, off, sem32 as u32, target as u32) {
            Ok(prev) if prev == sem32 as u32 => return Ok(true),
            Ok(_) => iter += 1,
            Err(st) => return Err(map_fast_semsurf_status(st)),
        }
    }
    Err(ST_BUSY_RETRY)
}

/// Exact 580.178.04 `_semsurfSetValue` (`0x2697e0`) operating on pinned sysmem tokens
/// outside `nv_rs_rmapi_lock` and `FAST_SEMSURF_LOCK` (the `gpu.rs` copy requires
/// `memory::Table<A>` locked under `nv_rs_rmapi_lock`).
#[inline(never)]
fn write_fast_semsurf_value(
    rec: &FastSemSurf,
    index: u64,
    val: u64,
    os: &mut dyn FastSemSurfMem,
) -> Result<(), u32> {
    let off = index
        .checked_mul(FAST_SEMSURF_STRIDE)
        .ok_or(ST_INVALID_STATE)?;
    if off
        .checked_add(FAST_SEMSURF_STRIDE)
        .is_none_or(|end| end > rec.sem_size)
    {
        return Err(ST_INVALID_STATE);
    }
    if rec.is_64bit || (!rec.same_as_sem && rec.max_pages == 0) {
        let mut buf = [0u8; 8];
        wr64(&mut buf, 0, val);
        let st = os.write_bytes(rec.gpu, rec.sem_pages, off, &buf);
        return if st == nv_rs_core::rmapi::status::OK {
            Ok(())
        } else {
            Err(map_fast_semsurf_status(st))
        };
    }
    let (max_pages, max_size) = if rec.same_as_sem {
        (rec.sem_pages, rec.sem_size)
    } else {
        (rec.max_pages, rec.max_size)
    };
    if max_pages == 0
        || off
            .checked_add(FAST_SEMSURF_STRIDE)
            .is_none_or(|end| end > max_size)
    {
        return Err(ST_INVALID_STATE);
    }
    // Atomically raise `maxSubmitted` so two concurrent 32-bit `SET_VALUE` callers can never
    // overwrite a higher `maxSubmitted` with a stale lower value.
    let _ = atomic_raise_u64(
        rec.gpu,
        max_pages,
        off + FAST_SEMSURF_MAX_SUBMITTED_OFF,
        val,
        os,
    )?;
    let mut buf = [0u8; 4];
    wr(&mut buf, 0, val as u32);
    let st = os.write_bytes(rec.gpu, rec.sem_pages, off, &buf);
    if st != nv_rs_core::rmapi::status::OK {
        return Err(map_fast_semsurf_status(st));
    }
    Ok(())
}

#[inline(never)]
fn lower_fast_semsurf_threshold(
    rec: &FastSemSurf,
    index: u64,
    wait_val: u64,
    os: &mut dyn FastSemSurfMem,
) -> u32 {
    if !rec.monitored_fence {
        return 0;
    }
    let Some(off) = index
        .checked_mul(FAST_SEMSURF_STRIDE)
        .and_then(|base| base.checked_add(FAST_SEMSURF_MONITORED_FENCE_OFF))
    else {
        return ST_INVALID_STATE;
    };
    if off.checked_add(8).is_none_or(|end| end > rec.sem_size) {
        return ST_INVALID_STATE;
    }
    let mut iter = 0u32;
    while iter < 16 {
        match os.read_u64(rec.gpu, rec.sem_pages, off) {
            Ok(cur) if wait_val < cur => match os.cmpxchg_u64(rec.gpu, rec.sem_pages, off, cur, wait_val) {
                Ok(prev) if prev == cur || prev <= wait_val => return 0,
                Ok(_) => iter += 1,
                Err(st) if st == nv_rs_core::rmapi::status::NOT_SUPPORTED => {
                    let mut buf = [0u8; 8];
                    wr64(&mut buf, 0, wait_val);
                    let wst = os.write_bytes(rec.gpu, rec.sem_pages, off, &buf);
                    return if wst == nv_rs_core::rmapi::status::OK {
                        0
                    } else {
                        map_fast_semsurf_status(wst)
                    };
                }
                Err(st) => return map_fast_semsurf_status(st),
            },
            Ok(_) => return 0,
            Err(st) => return map_fast_semsurf_status(st),
        }
    }
    ST_BUSY_RETRY
}

#[inline(never)]
fn update_fast_semsurf_threshold(
    surf_slot: usize,
    rec: &FastSemSurf,
    index: u64,
    os: &mut dyn FastSemSurfMem,
) {
    if !rec.monitored_fence || surf_slot >= MAX_FAST_SEMSURFS {
        return;
    }
    let Some(off) = index
        .checked_mul(FAST_SEMSURF_STRIDE)
        .and_then(|base| base.checked_add(FAST_SEMSURF_MONITORED_FENCE_OFF))
    else {
        return;
    };
    if off.checked_add(8).is_none_or(|end| end > rec.sem_size) {
        return;
    }
    // Order threshold writes against concurrent `REGISTER_WAITER` insertions via per-slot
    // `FAST_SEMSURF_THRESHOLD_GEN` so a stale `u64::MAX` write can never stick over a newly
    // inserted waiter's lower threshold.
    let mut attempt = 0u32;
    let mut saw_race = false;
    while attempt < 8 {
        let (gen_before, min_fast) = {
            let _guard = FastSemSurfLockGuard::acquire();
            let g = FAST_SEMSURF_THRESHOLD_GEN[surf_slot].load(core::sync::atomic::Ordering::Acquire);
            let waiters = unsafe { &*core::ptr::addr_of!(FAST_SEMSURF_WAITERS) };
            let mut min_w: Option<u64> = None;
            let mut i = 0usize;
            while i < MAX_FAST_SEMSURF_WAITERS {
                let w = &waiters[i];
                if w.active
                    && !w.firing
                    && !w.satisfied
                    && w.semsurf_id == rec.semsurf_id
                    && w.index == index
                {
                    min_w = Some(match min_w {
                        Some(cur) => cur.min(w.wait_val),
                        None => w.wait_val,
                    });
                }
                i += 1;
            }
            (g, min_w)
        };
        let mut raised = false;
        if !HAS_RM_SEMSURF_OR_MM_WAITERS.load(core::sync::atomic::Ordering::Acquire) {
            struct RaiseGuard;
            impl Drop for RaiseGuard {
                fn drop(&mut self) {
                    FAST_THRESHOLD_RAISE_INFLIGHT
                        .fetch_sub(1, core::sync::atomic::Ordering::Release);
                }
            }
            FAST_THRESHOLD_RAISE_INFLIGHT.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
            let _raise_guard = RaiseGuard;
            if !HAS_RM_SEMSURF_OR_MM_WAITERS.load(core::sync::atomic::Ordering::SeqCst) {
                let target = min_fast.unwrap_or(u64::MAX);
                let mut buf = [0u8; 8];
                wr64(&mut buf, 0, target);
                let _ = os.write_bytes(rec.gpu, rec.sem_pages, off, &buf);
                raised = true;
            }
        }
        if !raised {
            if let Some(m) = min_fast {
                // RM or MemMapper also owns (or is registering) waiters: lower only, never raise over their threshold.
                let _ = lower_fast_semsurf_threshold(rec, index, m, os);
            }
        }
        let gen_after =
            FAST_SEMSURF_THRESHOLD_GEN[surf_slot].load(core::sync::atomic::Ordering::Acquire);
        if gen_after == gen_before {
            if saw_race {
                if let Some(m) = min_fast {
                    if let Ok(cur) = read_fast_semsurf_value(rec, index, os) {
                        if cur >= m {
                            schedule_engine_events_now();
                        }
                    }
                }
            }
            return;
        }
        saw_race = true;
        attempt += 1;
    }
    schedule_engine_events_now();
}

/// Re-lowers monitored-fence thresholds for active fast waiters after RM's own
/// `update_semsurf_threshold` may have raised a slot to `u64::MAX`.
#[inline(never)]
fn rearm_fast_semsurf_thresholds(gpu_filter: Option<u32>, os: &mut dyn FastSemSurfMem) {
    if FAST_SEMSURF_WAITER_COUNT.load(core::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut i = 0usize;
    while i < MAX_FAST_SEMSURF_WAITERS {
        let pin = {
            let _guard = FastSemSurfLockGuard::acquire();
            let w = unsafe { &(*core::ptr::addr_of!(FAST_SEMSURF_WAITERS))[i] };
            if !w.active || w.firing || gpu_filter.is_some_and(|g| g != w.gpu) {
                None
            } else {
                let s_idx = w.surf_slot as usize;
                if s_idx < MAX_FAST_SEMSURFS {
                    let s = unsafe { &(*core::ptr::addr_of!(FAST_SEMSURFS))[s_idx] };
                    if s.active && s.monitored_fence && s.semsurf_id == w.semsurf_id {
                        FAST_SEMSURF_INFLIGHT[s_idx]
                            .fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                        let mut rec = FastSemSurf::EMPTY;
                        copy_fast_semsurf_fields(&mut rec, s);
                        Some((FastSemSurfPin { idx: s_idx, rec }, w.index, w.wait_val))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };
        if let Some((pin, index, wait_val)) = pin {
            let _ = lower_fast_semsurf_threshold(&pin.rec, index, wait_val, os);
        }
        i += 1;
    }
}

#[inline]
fn retire_fast_semsurf_waiter(w: &mut FastSemWaiter) {
    if w.kcb_reserved {
        w.kcb_reserved = false;
        crate::ga10x_events::SEMSURF_KCB.release_reserve();
    }
    w.active = false;
    w.firing = false;
    w.satisfied = false;
    w.cancel_requested = false;
    FAST_SEMSURF_WAITER_COUNT.fetch_sub(1, core::sync::atomic::Ordering::AcqRel);
}

/// Scans `FAST_SEMSURF_WAITERS` (caller holds `FastSemSurfLockGuard`) for the lowest-order
/// removable (`!firing`) and lowest-order firing (`firing && !cancel_requested`) waiters
/// matching `(client, semsurf_id, index, wait_val, notify_handle)`.
fn find_fast_semsurf_waiter_candidates(
    waiters: &[FastSemWaiter; MAX_FAST_SEMSURF_WAITERS],
    client: u32,
    semsurf_id: u32,
    index: u64,
    wait_val: u64,
    notify_handle: u64,
) -> (Option<(u64, usize)>, Option<(u64, usize)>) {
    let mut first: Option<(u64, usize)> = None;
    let mut first_firing: Option<(u64, usize)> = None;
    let mut i = 0usize;
    while i < MAX_FAST_SEMSURF_WAITERS {
        let w = &waiters[i];
        if w.active
            && w.client == client
            && w.semsurf_id == semsurf_id
            && w.index == index
            && w.wait_val == wait_val
            && w.notify_handle == notify_handle
        {
            if !w.firing {
                if first.is_none_or(|(ord, _)| w.order < ord) {
                    first = Some((w.order, i));
                }
            } else if !w.cancel_requested
                && first_firing.is_none_or(|(ord, _)| w.order < ord)
            {
                first_firing = Some((w.order, i));
            }
        }
        i += 1;
    }
    (first, first_firing)
}

/// Rolls back a `firing = true` waiter after a transient error or KCB `Full`.
/// Returns `true` if a concurrent `UNREGISTER_WAITER` marked `cancel_requested` and the
/// waiter was retired instead of kept active for retry.
///
/// For kernel-callback waiters (`callback_fn != 0`), `UNREGISTER_WAITER` already returned
/// `ST_OBJECT_NOT_FOUND` when it observed `firing == true`, leaving callback/refcount
/// completion ownership with RM delivery; never retire without delivering the callback.
fn rollback_firing_waiter(slot: usize, order: u64, mark_satisfied_on_keep: bool) -> bool {
    let _guard = FastSemSurfLockGuard::acquire();
    let w = unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[slot] };
    if w.active && w.order == order {
        if w.cancel_requested && w.callback_fn == 0 {
            retire_fast_semsurf_waiter(w);
            true
        } else {
            w.firing = false;
            w.cancel_requested = false;
            if mark_satisfied_on_keep {
                w.satisfied = true;
                w.new_val = 0;
            }
            false
        }
    } else {
        false
    }
}

/// Arbitrates `NV_SEMAPHORE_SURFACE_CTRL_CMD_UNREGISTER_WAITER` (`0x00da_0005`) across
/// RM's `node.classes.semsurf_waiters` and `FAST_SEMSURF_WAITERS` under `nv_rs_rmapi_lock`.
///
/// Compares both tables by their shared monotonic registration `order` so duplicate-key
/// unregisters always remove the oldest waiter across tables, and applies `cancel_requested`
/// on a firing fast waiter atomically with the RM-table lookup (no rollback race window).
#[inline(never)]
fn pre_semsurf_unregister_with(
    node: &Node,
    owner: u64,
    client: u32,
    object: u32,
    params: &[u8],
    os: &mut dyn FastSemSurfMem,
) -> Option<u32> {
    if node.server.client_owner(client) != Some(owner) {
        return None;
    }
    let entry = node.classes.find(client, object)?;
    if entry.kind != nv_rs_core::rmapi::gpu::Kind::SemaphoreSurface {
        return None;
    }
    let rec = node.classes.find_semsurf(entry.instance)?;
    let sem_mem = node.classes.memory.find(0, rec.sem_pin)?;
    let Backing::System { .. } = sem_mem.backing else {
        return None;
    };
    let slot_count = node.classes.semsurf_slot_count(&rec)?;
    if params.len() < 24 {
        return None;
    }
    let index = rd64(params, 0);
    let wait_val = rd64(params, 8);
    let notify_handle = rd64(params, 16);
    if index >= slot_count {
        return None;
    }
    let pin = acquire_fast_semsurf(client, object)?;
    if pin.rec.semsurf_id != rec.id {
        return None;
    }
    let rm_ord =
        node.classes
            .oldest_semsurf_waiter_order(client, rec.id, index, wait_val, notify_handle);
    enum UnregAction {
        RemovedFast,
        DeferToRm,
        NotFound,
    }
    let action = {
        let _guard = FastSemSurfLockGuard::acquire();
        let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
        let (first, first_firing) = find_fast_semsurf_waiter_candidates(
            waiters,
            client,
            pin.rec.semsurf_id,
            index,
            wait_val,
            notify_handle,
        );
        if let Some((fast_ord, idx)) = first {
            if rm_ord.is_none_or(|ro| fast_ord < ro) {
                retire_fast_semsurf_waiter(&mut waiters[idx]);
                UnregAction::RemovedFast
            } else {
                UnregAction::DeferToRm
            }
        } else if rm_ord.is_some() {
            UnregAction::DeferToRm
        } else {
            if let Some((_, idx)) = first_firing {
                waiters[idx].cancel_requested = true;
            }
            UnregAction::NotFound
        }
    };
    match action {
        UnregAction::RemovedFast => {
            update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
            Some(0)
        }
        UnregAction::DeferToRm => None,
        UnregAction::NotFound => Some(ST_OBJECT_NOT_FOUND),
    }
}

/// Re-lowers monitored-fence thresholds for remaining fast waiters on `(client, object, index)`
/// after RM removed an RM waiter (whose `update_semsurf_threshold` may have raised to `u64::MAX`),
/// and schedules an immediate drain if a fast waiter is already satisfied.
#[inline(never)]
fn post_rm_semsurf_unregister(client: u32, object: u32, index: u64) {
    if FAST_SEMSURF_WAITER_COUNT.load(core::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let Some(pin) = acquire_fast_semsurf(client, object) else {
        return;
    };
    if index >= pin.rec.slots {
        return;
    }
    let mut os_mem = AllocLockedSemMem;
    update_fast_semsurf_threshold(pin.idx, &pin.rec, index, &mut os_mem);
    if let Ok(cur) = read_fast_semsurf_value(&pin.rec, index, &mut os_mem) {
        let any_ready = {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &*core::ptr::addr_of!(FAST_SEMSURF_WAITERS) };
            let mut found = false;
            let mut i = 0usize;
            while i < MAX_FAST_SEMSURF_WAITERS {
                let w = &waiters[i];
                if w.active
                    && !w.firing
                    && w.semsurf_id == pin.rec.semsurf_id
                    && w.index == index
                    && cur >= w.wait_val
                {
                    found = true;
                    break;
                }
                i += 1;
            }
            found
        };
        if any_ready {
            schedule_engine_events_now();
        }
    }
}

#[inline(never)]
fn dispatch_fired_fast_waiters(
    batch: &[core::mem::MaybeUninit<FiredFastSemWaiter>],
    count: usize,
) {
    if count == 0 {
        return;
    }
    let mut i = 0usize;
    while i < count {
        let f = unsafe { batch[i].assume_init() };
        if f.callback_fn != 0 {
            unsafe {
                let cb: extern "C" fn(
                    *mut core::ffi::c_void,
                    *mut core::ffi::c_void,
                    u32,
                    u32,
                    u32,
                ) = core::mem::transmute(f.callback_fn as usize);
                cb(
                    f.callback_arg as usize as *mut core::ffi::c_void,
                    core::ptr::null_mut(),
                    f.handle,
                    0,
                    0,
                );
            }
            FAST_SEMSURF_CB_INFLIGHT.fetch_sub(1, core::sync::atomic::Ordering::Release);
        }
        i += 1;
    }
}

/// Evaluates pending lock-decoupled `0x00da` waiters matching `(gpu_filter, sid_filter)`
/// without acquiring `nv_rs_rm_api_lock` or `nv_rs_rmapi_lock`.
#[inline(never)]
fn pump_fast_semsurf_waiters_inner(
    gpu_filter: Option<u32>,
    sid_filter: Option<u32>,
    can_invoke_direct: bool,
    kick_async: bool,
    os: &mut dyn FastSemSurfMem,
) -> bool {
    if FAST_SEMSURF_WAITER_COUNT.load(core::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let mut fired_any = false;
    let mut need_rm_kick = false;
    let mut chain_passes = 0u32;
    let mut batch: [core::mem::MaybeUninit<FiredFastSemWaiter>; 8] =
        [const { core::mem::MaybeUninit::uninit() }; 8];
    let mut batch_n = 0usize;

    loop {
        let mut wrote_new = false;
        let mut i = 0usize;
        while i < MAX_FAST_SEMSURF_WAITERS {
            let cand = {
                let _guard = FastSemSurfLockGuard::acquire();
                let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
                let w = &mut waiters[i];
                if !w.active
                    || w.firing
                    || gpu_filter.is_some_and(|g| g != w.gpu)
                    || sid_filter.is_some_and(|sid| sid != w.semsurf_id)
                {
                    None
                } else {
                    let s_idx = w.surf_slot as usize;
                    let surfs = unsafe { &*core::ptr::addr_of!(FAST_SEMSURFS) };
                    if s_idx < MAX_FAST_SEMSURFS
                        && surfs[s_idx].active
                        && surfs[s_idx].semsurf_id == w.semsurf_id
                    {
                        FAST_SEMSURF_INFLIGHT[s_idx]
                            .fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                        let mut rec = FastSemSurf::EMPTY;
                        copy_fast_semsurf_fields(&mut rec, &surfs[s_idx]);
                        Some((
                            FastSemSurfPin { idx: s_idx, rec },
                            w.index,
                            w.wait_val,
                            w.new_val,
                            w.order,
                            w.satisfied,
                            w.threshold_pending,
                            w.direct_cb,
                            w.gpu,
                            w.client,
                            w.handle,
                            w.callback_fn,
                            w.callback_arg,
                        ))
                    } else {
                        // Surface is being unpublished: leave waiter retirement (and GPU-teardown
                        // completion notification) to `unpublish_fast_semsurf_matching`, which
                        // holds an INFLIGHT pin until it retires all waiters on this slot.
                        None
                    }
                }
            };
            let Some((
                pin,
                index,
                wait_val,
                new_val,
                order,
                already_satisfied,
                thresh_pend,
                direct_cb,
                gpu,
                client,
                handle,
                callback_fn,
                callback_arg,
            )) = cand
            else {
                i += 1;
                continue;
            };
            let need_write = if already_satisfied {
                false
            } else {
                let Ok(cur) = read_fast_semsurf_value(&pin.rec, index, os) else {
                    drop(pin);
                    i += 1;
                    continue;
                };
                if cur < wait_val {
                    if thresh_pend
                        && lower_fast_semsurf_threshold(&pin.rec, index, wait_val, os) == 0
                    {
                        let _guard = FastSemSurfLockGuard::acquire();
                        let w =
                            unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[i] };
                        if w.active && w.order == order {
                            w.threshold_pending = false;
                        }
                    }
                    drop(pin);
                    i += 1;
                    continue;
                }
                new_val != 0 && new_val > cur
            };
            let invoke_direct = callback_fn != 0 && can_invoke_direct && direct_cb;
            let need_queued_kcb = callback_fn != 0 && !invoke_direct;
            // Claim exclusive ownership BEFORE writing `new_val` or queueing a deferred KCB
            // so a cancelled (`0x00da_0005`) or concurrently fired waiter can never write
            // `new_val`, and revalidate write state under the claim lock so a stale pump
            // snapshot cannot repeat an already-committed auto-update after a lower SET_VALUE.
            let (claimed, do_write, hold_firing) = {
                let _guard = FastSemSurfLockGuard::acquire();
                let w = unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[i] };
                if w.active && !w.firing && w.order == order {
                    let do_write = need_write && !w.satisfied && w.new_val != 0;
                    let hold = do_write || need_queued_kcb;
                    if hold {
                        w.firing = true;
                        w.cancel_requested = false;
                    } else {
                        retire_fast_semsurf_waiter(w);
                    }
                    (true, do_write, hold)
                } else {
                    (false, false, false)
                }
            };
            if !claimed {
                drop(pin);
                i += 1;
                continue;
            }
            if do_write {
                match raise_fast_semsurf_value(&pin.rec, index, new_val, os) {
                    Ok(raised) => {
                        if raised {
                            wrote_new = true;
                            if HAS_RM_SEMSURF_OR_MM_WAITERS
                                .load(core::sync::atomic::Ordering::Acquire)
                            {
                                need_rm_kick = true;
                            }
                        }
                        if need_queued_kcb {
                            let _guard = FastSemSurfLockGuard::acquire();
                            let w = unsafe {
                                &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[i]
                            };
                            if w.active && w.order == order {
                                w.new_val = 0;
                                w.satisfied = true;
                            }
                        }
                    }
                    Err(st) => {
                        if rollback_firing_waiter(i, order, false) {
                            update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
                        } else if st == ST_BUSY_RETRY {
                            need_rm_kick = true;
                        }
                        drop(pin);
                        i += 1;
                        continue;
                    }
                }
            }
            if need_queued_kcb {
                let cb = crate::ga10x_events::PendingKernelCb {
                    gpu,
                    client,
                    class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX,
                    h_event: handle,
                    data: 0,
                    status: 0,
                    callback_fn,
                    callback_arg,
                    ev_data: [0, 0],
                    ev_data_words: 0,
                };
                #[cfg(test)]
                let outcome = if let Some(g) = ga10x::get(gpu) {
                    queue_or_defer_semsurf_kcb(g, gpu, cb, true)
                } else if TEST_FORCE_KCB_FULL.load(core::sync::atomic::Ordering::Acquire) {
                    KcbQueueOutcome::Full
                } else {
                    TEST_QUEUED_KCBS.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                    KcbQueueOutcome::Queued
                };
                #[cfg(not(test))]
                let outcome = {
                    let _guard = FastSemSurfLockGuard::acquire();
                    let w = unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[i] };
                    let queued = if w.active && w.order == order && w.kcb_reserved {
                        w.kcb_reserved = false;
                        crate::ga10x_events::SEMSURF_KCB.queue_reserved(cb)
                    } else {
                        crate::ga10x_events::SEMSURF_KCB.queue(cb)
                    };
                    if queued {
                        KcbQueueOutcome::Queued
                    } else {
                        KcbQueueOutcome::Full
                    }
                };
                match outcome {
                    KcbQueueOutcome::Queued => {
                        need_rm_kick = true;
                    }
                    KcbQueueOutcome::Stopped => {}
                    KcbQueueOutcome::Full => {
                        let retired_on_cancel = rollback_firing_waiter(i, order, true);
                        update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
                        if !retired_on_cancel {
                            need_rm_kick = true;
                        }
                        drop(pin);
                        i += 1;
                        continue;
                    }
                }
            }
            if hold_firing {
                let _guard = FastSemSurfLockGuard::acquire();
                let w = unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[i] };
                if w.active && w.order == order {
                    retire_fast_semsurf_waiter(w);
                }
            }
            update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
            fired_any = true;
            if invoke_direct {
                // Pin direct callback BEFORE `drop(pin)` releases `FAST_SEMSURF_INFLIGHT`
                // so concurrent `unpublish_fast_semsurf*` cannot return during the gap
                // between `drop(pin)` and `dispatch_fired_fast_waiters`.
                FAST_SEMSURF_CB_INFLIGHT.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                batch[batch_n].write(FiredFastSemWaiter {
                    handle,
                    callback_fn,
                    callback_arg,
                });
                batch_n += 1;
            }
            drop(pin);
            if batch_n == batch.len() {
                dispatch_fired_fast_waiters(&batch, batch_n);
                batch_n = 0;
            }
            i += 1;
        }
        if batch_n > 0 {
            dispatch_fired_fast_waiters(&batch, batch_n);
            batch_n = 0;
        }
        chain_passes += 1;
        if !wrote_new {
            break;
        }
        if chain_passes >= 4 {
            need_rm_kick = true;
            break;
        }
    }
    if need_rm_kick && kick_async {
        schedule_engine_events_now();
    }
    fired_any
}

/// Evaluates lock-decoupled `0x00da` SemaphoreSurface waiters for `gpu` outside
/// `nv_rs_rmapi_lock` and invokes satisfied kernel callbacks immediately.
/// Fast-path no-op (single atomic load) when no lock-decoupled waiters exist.
#[inline(never)]
pub(crate) fn pump_fast_semsurf_waiters(gpu: u32) {
    if FAST_SEMSURF_WAITER_COUNT.load(core::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let _ = pump_fast_semsurf_waiters_inner(
        Some(gpu),
        None,
        true,
        true,
        &mut AllocLockedSemMem,
    );
}

/// Lock-decoupled fast path for `nv_rs_modeset_semsurf_read` (wired once PR #1233 merges).
#[cfg(test)]
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn fast_semsurf_read(
    h_client: u32,
    h_semsurf: u32,
    index: u64,
) -> Option<Result<u64, i32>> {
    fast_semsurf_read_with(h_client, h_semsurf, index, &mut AllocLockedSemMem)
}

#[cfg(test)]
#[inline(never)]
fn fast_semsurf_read_with(
    h_client: u32,
    h_semsurf: u32,
    index: u64,
    os: &mut dyn FastSemSurfMem,
) -> Option<Result<u64, i32>> {
    let pin = acquire_fast_semsurf(h_client, h_semsurf)?;
    if index >= pin.rec.slots {
        return Some(Err(-34)); // -ERANGE
    }
    let sid = pin.rec.semsurf_id;
    let res = read_fast_semsurf_value(&pin.rec, index, os);
    drop(pin);
    if FAST_SEMSURF_WAITER_COUNT.load(core::sync::atomic::Ordering::Acquire) != 0 {
        let _ = pump_fast_semsurf_waiters_inner(None, Some(sid), true, true, os);
    }
    match res {
        Ok(val) => Some(Ok(val)),
        Err(ST_BUSY_RETRY) => Some(Err(-11)), // -EAGAIN
        Err(_) => Some(Err(-5)),              // -EIO
    }
}

/// Lock-decoupled fast path for `NV_SEMAPHORE_SURFACE` controls (`0x00da_0003` REGISTER_WAITER,
/// `0x00da_0004` SET_VALUE, `0x00da_0005` UNREGISTER_WAITER), matching stock OGKM 620.73.04
/// `RMCTRL_FLAGS_NO_API_LOCK | RMCTRL_FLAGS_NO_GPUS_LOCK`.
/// Returns `Some(rm_status)` when handled without RM locks, or `None` to fall back.
#[inline(never)]
pub(crate) fn fast_semsurf_control(
    h_client: u32,
    h_semsurf: u32,
    cmd: u32,
    params: &mut [u8],
    direct_cb: bool,
) -> Option<u32> {
    fast_semsurf_control_with(
        h_client,
        h_semsurf,
        cmd,
        params,
        direct_cb,
        &mut AllocLockedSemMem,
    )
}

#[inline(never)]
fn fast_semsurf_control_with(
    h_client: u32,
    h_semsurf: u32,
    cmd: u32,
    params: &mut [u8],
    direct_cb: bool,
    os: &mut dyn FastSemSurfMem,
) -> Option<u32> {
    let pin = acquire_fast_semsurf(h_client, h_semsurf)?;
    match cmd {
        // NV_SEMAPHORE_SURFACE_CTRL_CMD_REGISTER_WAITER (32 B):
        // +0x00 index, +0x08 waitValue, +0x10 newValue, +0x18 notificationHandle.
        0x00da_0003 => {
            if params.len() < 32 {
                return Some(ST_INVALID_PARAM_STRUCT);
            }
            let index = rd64(params, 0);
            let wait_val = rd64(params, 8);
            let new_val = rd64(params, 16);
            let notify_handle = rd64(params, 24);
            if index >= pin.rec.slots {
                return Some(ST_OUT_OF_RANGE);
            }
            if new_val != 0 && new_val <= wait_val {
                return Some(ST_INVALID_ARGUMENT);
            }
            let mut callback_fn = 0u64;
            let mut callback_arg = 0u64;
            if notify_handle != 0 {
                let Some((f, a)) = os.read_kernel_callback_ex(notify_handle) else {
                    return Some(ST_INVALID_ARGUMENT);
                };
                if f == 0 {
                    return Some(ST_INVALID_ARGUMENT);
                }
                callback_fn = f;
                callback_arg = a;
            }
            let cur = match read_fast_semsurf_value(&pin.rec, index, os) {
                Ok(v) => v,
                Err(st) => return Some(st),
            };
            if cur >= wait_val {
                let sid = pin.rec.semsurf_id;
                let mut wrote = false;
                if new_val != 0 && new_val > cur {
                    match raise_fast_semsurf_value(&pin.rec, index, new_val, os) {
                        Ok(raised) => wrote = raised,
                        Err(ST_NOT_SUPPORTED) => return None,
                        Err(st) => return Some(st),
                    }
                }
                drop(pin);
                if wrote {
                    if HAS_RM_SEMSURF_OR_MM_WAITERS.load(core::sync::atomic::Ordering::Acquire) {
                        schedule_engine_events_now();
                    }
                    let _ = pump_fast_semsurf_waiters_inner(None, Some(sid), direct_cb, true, os);
                }
                return Some(if notify_handle == 0 {
                    0
                } else {
                    ST_ALREADY_SIGNALLED
                });
            }
            enum InsertFastWaiter {
                Inserted(usize),
                TableFull,
                SurfaceGone,
            }
            let my_order = nv_rs_core::rmapi::gpu::next_semsurf_waiter_order();
            let insert_res = {
                let _guard = FastSemSurfLockGuard::acquire();
                let surfs = unsafe { &*core::ptr::addr_of!(FAST_SEMSURFS) };
                if !surfs[pin.idx].active || surfs[pin.idx].semsurf_id != pin.rec.semsurf_id {
                    InsertFastWaiter::SurfaceGone
                } else {
                    let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
                    let mut slot: Option<usize> = None;
                    let mut i = 0usize;
                    while i < MAX_FAST_SEMSURF_WAITERS {
                        if !waiters[i].active {
                            slot = Some(i);
                            break;
                        }
                        i += 1;
                    }
                    if let Some(s) = slot {
                        let kcb_reserved = if callback_fn != 0 {
                            if !crate::ga10x_events::SEMSURF_KCB
                                .try_reserve(RM_DEFERRED_KCB_RESERVE)
                            {
                                FAST_SEMSURF_WAITERS_OVERFLOWED
                                    .store(true, core::sync::atomic::Ordering::Release);
                                slot = None;
                                false
                            } else {
                                true
                            }
                        } else {
                            false
                        };
                        if let Some(s) = slot {
                            let w = &mut waiters[s];
                            w.active = true;
                            w.firing = false;
                            w.satisfied = false;
                            w.cancel_requested = false;
                            w.direct_cb = direct_cb;
                            w.threshold_pending = false;
                            w.kcb_reserved = kcb_reserved;
                            w.surf_slot = pin.idx as u16;
                            w.semsurf_id = pin.rec.semsurf_id;
                            w.gpu = pin.rec.gpu;
                            w.client = h_client;
                            w.handle = h_semsurf;
                            w.index = index;
                            w.wait_val = wait_val;
                            w.new_val = new_val;
                            w.notify_handle = notify_handle;
                            w.callback_fn = callback_fn;
                            w.callback_arg = callback_arg;
                            w.order = my_order;
                            FAST_SEMSURF_THRESHOLD_GEN[pin.idx]
                                .fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                            FAST_SEMSURF_WAITER_COUNT
                                .fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                            InsertFastWaiter::Inserted(s)
                        } else {
                            InsertFastWaiter::TableFull
                        }
                    } else {
                        FAST_SEMSURF_WAITERS_OVERFLOWED
                            .store(true, core::sync::atomic::Ordering::Release);
                        InsertFastWaiter::TableFull
                    }
                }
            };
            let w_slot = match insert_res {
                InsertFastWaiter::Inserted(s) => s,
                InsertFastWaiter::SurfaceGone => return Some(ST_OBJECT_NOT_FOUND),
                InsertFastWaiter::TableFull => return None,
            };
            let tst = lower_fast_semsurf_threshold(&pin.rec, index, wait_val, os);
            let mut need_threshold_retry = false;
            if tst == ST_BUSY_RETRY {
                let _guard = FastSemSurfLockGuard::acquire();
                let w = unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[w_slot] };
                if w.active && w.order == my_order {
                    w.threshold_pending = true;
                    need_threshold_retry = true;
                }
            } else if tst != 0 {
                let removed = {
                    let _guard = FastSemSurfLockGuard::acquire();
                    let w =
                        unsafe { &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[w_slot] };
                    if w.active && !w.firing && w.order == my_order {
                        retire_fast_semsurf_waiter(w);
                        true
                    } else {
                        false
                    }
                };
                return Some(if removed { tst } else { 0 });
            }
            // Re-check after lowering monitoredFenceThreshold to close the lost-IRQ window
            // if the GPU wrote `>= wait_val` right before threshold lowering became visible.
            if let Ok(cur2) = read_fast_semsurf_value(&pin.rec, index, os) {
                if cur2 >= wait_val {
                    let need_write = new_val != 0 && new_val > cur2;
                    let (claimed, do_write) = {
                        let _guard = FastSemSurfLockGuard::acquire();
                        let w = unsafe {
                            &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))[w_slot]
                        };
                        if w.active && !w.firing && w.order == my_order {
                            if w.satisfied {
                                // Another pump already committed the auto-update and rolled
                                // back on KCB Full; leave it for the pump retry so we never
                                // double-write `new_val` or return `ST_ALREADY_SIGNALLED`.
                                (false, false)
                            } else {
                                let do_write = need_write && w.new_val != 0;
                                if do_write {
                                    w.firing = true;
                                    w.cancel_requested = false;
                                } else {
                                    retire_fast_semsurf_waiter(w);
                                }
                                (true, do_write)
                            }
                        } else {
                            (false, false)
                        }
                    };
                    if claimed {
                        let sid = pin.rec.semsurf_id;
                        let mut wrote = false;
                        if do_write {
                            match raise_fast_semsurf_value(&pin.rec, index, new_val, os) {
                                Ok(raised) => {
                                    wrote = raised;
                                    let _guard = FastSemSurfLockGuard::acquire();
                                    let w = unsafe {
                                        &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))
                                            [w_slot]
                                    };
                                    if w.active && w.order == my_order {
                                        retire_fast_semsurf_waiter(w);
                                    }
                                }
                                Err(ST_BUSY_RETRY) => {
                                    if rollback_firing_waiter(w_slot, my_order, false) {
                                        update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
                                    } else {
                                        schedule_engine_events_now();
                                    }
                                    drop(pin);
                                    return Some(0);
                                }
                                Err(st) => {
                                    {
                                        let _guard = FastSemSurfLockGuard::acquire();
                                        let w = unsafe {
                                            &mut (*core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS))
                                                [w_slot]
                                        };
                                        if w.active && w.order == my_order {
                                            retire_fast_semsurf_waiter(w);
                                        }
                                    }
                                    update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
                                    return if st == ST_NOT_SUPPORTED {
                                        None
                                    } else {
                                        Some(st)
                                    };
                                }
                            }
                        }
                        update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
                        drop(pin);
                        if wrote {
                            if HAS_RM_SEMSURF_OR_MM_WAITERS
                                .load(core::sync::atomic::Ordering::Acquire)
                            {
                                schedule_engine_events_now();
                            }
                            let _ = pump_fast_semsurf_waiters_inner(
                                None,
                                Some(sid),
                                direct_cb,
                                true,
                                os,
                            );
                        }
                        return Some(if notify_handle == 0 {
                            0
                        } else {
                            ST_ALREADY_SIGNALLED
                        });
                    }
                    // Another CPU already claimed and fired this waiter -> return NV_OK
                    // so `kms_semsurf_register_waiter` never double-fires the callback.
                    return Some(0);
                }
            }
            if need_threshold_retry {
                schedule_engine_events_now();
            }
            Some(0)
        }
        // NV_SEMAPHORE_SURFACE_CTRL_CMD_SET_VALUE (16 B):
        // +0x00 index, +0x08 newValue.
        0x00da_0004 => {
            if params.len() < 16 {
                return Some(ST_INVALID_PARAM_STRUCT);
            }
            let index = rd64(params, 0);
            let new_val = rd64(params, 8);
            if index >= pin.rec.slots {
                return Some(ST_OUT_OF_RANGE);
            }
            if let Err(st) = write_fast_semsurf_value(&pin.rec, index, new_val, os) {
                return if st == ST_NOT_SUPPORTED {
                    None
                } else {
                    Some(st)
                };
            }
            let sid = pin.rec.semsurf_id;
            drop(pin);
            if HAS_RM_SEMSURF_OR_MM_WAITERS.load(core::sync::atomic::Ordering::Acquire) {
                schedule_engine_events_now();
            }
            let _ = pump_fast_semsurf_waiters_inner(None, Some(sid), direct_cb, true, os);
            Some(0)
        }
        // NV_SEMAPHORE_SURFACE_CTRL_CMD_UNREGISTER_WAITER (24 B):
        // +0x00 index, +0x08 waitValue, +0x10 notificationHandle.
        0x00da_0005 => {
            if params.len() < 24 {
                return Some(ST_INVALID_PARAM_STRUCT);
            }
            let index = rd64(params, 0);
            let wait_val = rd64(params, 8);
            let notify_handle = rd64(params, 16);
            if index >= pin.rec.slots {
                return Some(ST_OUT_OF_RANGE);
            }
            let removed = {
                let _guard = FastSemSurfLockGuard::acquire();
                if FAST_SEMSURF_WAITERS_OVERFLOWED.load(core::sync::atomic::Ordering::Acquire) {
                    // Checked under `FastSemSurfLockGuard` (the same lock held by
                    // `mark_fast_semsurf_overflowed` and `TableFull`): overflowed waiters may
                    // sit in RM's table with an older registration order, so defer to
                    // `pre_semsurf_unregister_with` under `nv_rs_rmapi_lock`.
                    return None;
                }
                let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
                let (first, first_firing) = find_fast_semsurf_waiter_candidates(
                    waiters,
                    h_client,
                    pin.rec.semsurf_id,
                    index,
                    wait_val,
                    notify_handle,
                );
                if let Some((_, idx)) = first {
                    retire_fast_semsurf_waiter(&mut waiters[idx]);
                    true
                } else {
                    if let Some((_, idx)) = first_firing {
                        waiters[idx].cancel_requested = true;
                    }
                    false
                }
            };
            if removed {
                update_fast_semsurf_threshold(pin.idx, &pin.rec, index, os);
                return Some(0);
            }
            Some(ST_OBJECT_NOT_FOUND)
        }
        _ => None,
    }
}

// ---- RM events (GA10x and GV100) ----

/// Evaluates active `0x00da` semaphore surface waiters under `nv_rs_rmapi_lock`, queuing any
/// satisfied kernel callbacks (`NVOS10_EVENT_KERNEL_CALLBACK_EX`) onto the GPU's deferred ring
/// and posting any satisfied userspace OS-event FDs. Returns `(fired_any, still_waiting)`.
#[inline(never)]
fn poll_semsurf_waiters_and_queue(
    node: &mut Node,
    engine: &mut dyn Engine,
    gpu_filter: Option<u32>,
    remaining: &mut usize,
) -> (bool, bool) {
    let mut fired_any = false;
    let mut mm_pending = false;
    for _pass in 0..8 {
        let (mm_sig, pend) = pump_all_mem_mappers(node, engine, gpu_filter, remaining);
        mm_pending = pend;
        let mut pass_fired = false;
        if FAST_SEMSURF_WAITER_COUNT.load(core::sync::atomic::Ordering::Acquire) != 0
            && pump_fast_semsurf_waiters_inner(
                gpu_filter,
                None,
                false,
                false,
                &mut AllocLockedSemMem,
            )
        {
            fired_any = true;
            pass_fired = true;
        }
        loop {
            let cap = crate::ga10x_events::SEMSURF_KCB.free_slots().min(8);
            if cap == 0 {
                break;
            }
            let mut batch = [nv_rs_core::rmapi::gpu::FiredSemWaiter::default(); 8];
            let n = node.classes.poll_semsurf_waiters(
                gpu_filter,
                &mut crate::rmapi_node::memory_os::KernelOs,
                &mut batch[..cap],
            );
            if n == 0 {
                break;
            }
            fired_any = true;
            pass_fired = true;
            for f in &batch[..n] {
                if f.callback_fn != 0 {
                    let cb = crate::ga10x_events::PendingKernelCb {
                        gpu: f.gpu,
                        client: f.client,
                        class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX,
                        h_event: f.handle,
                        data: 0,
                        status: 0,
                        callback_fn: f.callback_fn,
                        callback_arg: f.callback_arg,
                        ev_data: [0, 0],
                        ev_data_words: 0,
                    };
                    let _ = crate::ga10x_events::SEMSURF_KCB.queue(cb);
                } else if f.os_file != 0 {
                    unsafe { nv_rs_rmapi_file_post(f.os_file) };
                }
            }
            if n < cap {
                break;
            }
        }
        if !mm_sig && !pass_fired {
            break;
        }
    }
    if mm_pending {
        mm_pending = rearm_mem_mapper_thresholds(node);
    }
    rearm_fast_semsurf_thresholds(gpu_filter, &mut AllocLockedSemMem);
    (
        fired_any,
        node.classes.has_semsurf_waiters()
            || FAST_SEMSURF_WAITER_COUNT.load(core::sync::atomic::Ordering::Acquire) != 0
            || mm_pending
            || has_any_deferred_kcbs(gpu_filter),
    )
}

#[inline(never)]
fn rearm_mem_mapper_thresholds(node: &mut Node) -> bool {
    let mut pending = false;
    for i in 0..MAX_MEM_MAPPERS {
        let mm = mem_mappers()[i];
        if !mm.used || (mm.queue.q_head == 0 && !mm.notification_pending) {
            continue;
        }
        if mm.queue.q_head == 0 {
            pending = true;
            continue;
        }
        let Some(&op) = mm.queue.peek(mm_pool()) else {
            continue;
        };
        if op.op_type == 3 {
            if let Err(st) = verify_mem_mapper_op(node, mm, &op) {
                fail_mem_mapper(i, st);
                pending |= publish_mem_mapper_failure(node, i);
                continue;
            }
            if let Some((rec, slots)) = mem_mapper_semsurf(node, mm.client, mm.h_semsurf) {
                let sem_idx = u64::from(op.h_virt);
                if sem_idx < slots {
                    let st = node.classes.lower_semsurf_threshold(
                        &rec,
                        sem_idx,
                        op.virt_off,
                        &mut crate::rmapi_node::memory_os::KernelOs,
                    );
                    if st != nv_rs_core::rmapi::status::OK && st.0 != ST_BUSY_RETRY {
                        fail_mem_mapper(i, st.0);
                        pending |= publish_mem_mapper_failure(node, i);
                        continue;
                    }
                }
            }
        }
        pending = true;
    }
    pending
}

/// The deferred retry of RM events (rmapi_node.c's work item, under the RM API node's lock): what the IRQ threads
/// could not post because the node stayed busy is posted now. Snapshots any pending modeset IRQ work into
/// `modeset_out[..modeset_cap]` for dispatch after `nv_rs_rmapi_lock` is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events_retry(
    node: *mut core::ffi::c_void,
    modeset_out: *mut crate::ga10x_events::PendingModeset,
    modeset_cap: u32,
) -> u32 {
    let out_slice = if !modeset_out.is_null() && modeset_cap != 0 {
        unsafe { core::slice::from_raw_parts_mut(modeset_out, modeset_cap as usize) }
    } else {
        &mut []
    };
    let mut remaining = MAX_MM_OPS_PER_DRAIN;
    let still_waiting = if !node.is_null() {
        let node = unsafe { &mut *(node as *mut Node) };
        node.classes
            .channels
            .retry_xid_notifications(&mut crate::rmapi_node::memory_os::KernelOs);
        let (_, waiting) = unsafe {
            crate::rmapi_node::with_live_engines_locked(|engine| {
                poll_semsurf_waiters_and_queue(node, engine, None, &mut remaining)
            })
        };
        #[cfg(not(nv_rs_edu_guest))]
        sync_fast_nonstall_table(node);
        waiting
    } else {
        false
    };
    let count = crate::ga10x_events::retry(
        |gpu, mask| {
            unsafe { gpu_events(node, gpu, mask, &mut remaining) };
        },
        out_slice,
    ) as u32;
    if !node.is_null() {
        // Xids an RPC wait read from MSGQ (`Ga10xGsp::xids_later`): `retry` posts only GPUs whose events are on and
        // pending, so print them here whatever the GPU's event state.
        ga10x::each_active(|g| g.log_gsp_xids(g.gpu_id));
    }
    if still_waiting {
        unsafe extern "C" {
            fn nv_rs_rmapi_engine_events_later();
        }
        unsafe { nv_rs_rmapi_engine_events_later() };
    }
    count
}

/// Dispatches any deferred `0x78`/`0x7e` kernel callbacks queued while holding `nv_rs_rmapi_lock`
/// (e.g. immediately satisfied `NV_SEMAPHORE_SURFACE` waiters).
///
/// # Safety
/// Caller MUST NOT hold `nv_rs_rmapi_lock`, `nv_rs_rm_api_lock`, or `nvidia-modeset.ko` locks.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_dispatch_pending_kcbs() {
    ga10x::each_active(|g| {
        if g.ev.has_pending_kcb() {
            g.ev.dispatch_kernel_cbs();
        }
    });
    if crate::ga10x_events::SEMSURF_KCB.has_pending() {
        crate::ga10x_events::SEMSURF_KCB.dispatch();
    }
}

/// Dispatches snapshotted modeset VBLANK/hotplug work outside `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events_dispatch_modeset(
    modeset: *const crate::ga10x_events::PendingModeset,
    count: u32,
) {
    if modeset.is_null() || count == 0 {
        return;
    }
    let slice = unsafe { core::slice::from_raw_parts(modeset, count as usize) };
    for &pm in slice {
        crate::ga10x_events::dispatch_one_modeset(pm);
    }
}

/// The interrupts of nvdriver's GPU `gpu` whose slots are in `mask` happened:
/// - Non-stall engine slots (GR0, CE0..9): every OS-event file registered for one of them on a subdevice of `gpu` is
///   posted (`engineNonStallIntrNotify` -> `nv_post_event`: dataless, the file's poll reports it).
/// - GSP stall slot (`SLOT_GSP`): drains GSP-RM's async MSGQ (`EVENT_POST_EVENT` `0x1003`), queuing hotplug masks
///   for post-lock modeset dispatch and waking matching RM OS-event FDs.
/// Returns the number of non-stall events registered on the GPU for any slot. Runs under the RM API node's lock
/// (`rmapi_node.c` `nv_rs_rmapi_engine_events`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events(
    node: *mut core::ffi::c_void,
    gpu: u32,
    mask: u32,
) -> u32 {
    let mut remaining = MAX_MM_OPS_PER_DRAIN;
    unsafe { gpu_events(node, gpu, mask, &mut remaining) }
}

unsafe fn gpu_events(
    node: *mut core::ffi::c_void,
    gpu: u32,
    mask: u32,
    remaining: &mut usize,
) -> u32 {
    unsafe {
        if node.is_null() {
            return 0;
        }
        let node = &mut *(node as *mut Node);
        let (_, still_waiting) = crate::rmapi_node::with_live_engines_locked(|engine| {
            poll_semsurf_waiters_and_queue(node, engine, Some(gpu), remaining)
        });
        #[cfg(not(nv_rs_edu_guest))]
        sync_fast_nonstall_table(node);
        if still_waiting {
            unsafe extern "C" {
                fn nv_rs_rmapi_engine_events_later();
            }
            nv_rs_rmapi_engine_events_later();
        }
        let events = &node.classes.events;
        let mut kcb_ring_full = false;
        if let Some(g) = ga10x::get(gpu) {
            if mask & (1 << crate::ga10x_events::SLOT_GSP) != 0 {
                let _ = g.drain_gsp_msgq();
            }
            kcb_ring_full = !flush_deferred_kcbs(g, gpu);
            while !kcb_ring_full {
                let Some(pe) = g.take_gsp_posted_event() else {
                    break;
                };
                let idx = pe.notify_index & 0xffff;
                // NV2080_NOTIFIERS_HOTPLUG (0x70) or explicit plug/unplug display masks.
                if idx == 0x70 || pe.plug_mask != 0 || pe.unplug_mask != 0 {
                    g.ev.queue_hotplug(pe.plug_mask, pe.unplug_mask);
                }
                let _ = (pe.data, pe.info16, pe.notify_list);
                for e in events.events.iter().flatten() {
                    // `gpu`'s GSP-RM posted the record, so only an event on `gpu` is its target. The same
                    // (hClient, hEvent) can name another owner's event on another GPU: a client whose free
                    // this GSP-RM refused keeps its firmware events (and their posts) after `close` forgets
                    // it, and its handles are free for reuse.
                    let on_gpu = e.gpu_id == gpu && e.client == pe.client;
                    let exact = on_gpu && pe.event != 0 && e.handle == pe.event;
                    let by_idx = on_gpu && pe.event == 0 && (e.notify_index & 0xffff) == idx;
                    if exact || by_idx {
                        if e.callback_fn != 0 {
                            let ev_words = if pe.plug_mask != 0 || pe.unplug_mask != 0 {
                                2
                            } else {
                                0
                            };
                            let cb = crate::ga10x_events::PendingKernelCb {
                                gpu,
                                client: e.client,
                                class: e.class,
                                h_event: e.handle,
                                data: pe.data,
                                status: pe.status,
                                callback_fn: e.callback_fn,
                                callback_arg: e.callback_arg,
                                ev_data: [pe.plug_mask, pe.unplug_mask],
                                ev_data_words: ev_words,
                            };
                            if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                crate::ga10x_gsp::error(
                                    g.pci,
                                    b"kcb: deferred table full (gpu, client, event, status)\0",
                                    u64::from(gpu),
                                    u64::from(e.client),
                                    u64::from(e.handle),
                                    u64::from(pe.status),
                                );
                            }
                        } else if let Some(os) =
                            events.os.iter().flatten().find(|o| o.serial == e.record)
                        {
                            nv_rs_rmapi_file_post(os.file);
                        }
                    }
                }
            }
            g.log_gsp_xids(gpu);
            if mask & (1 << crate::ga10x_events::SLOT_DISP) != 0 {
                let awaken_win = g.ev.take_awaken_win();
                let awaken_core = g.ev.take_awaken_core();
                let win_sem = g.ev.take_win_sem();
                let mut rg_sem = [0u32; 4];
                let mut any_rg_sem = false;
                for head in 0..4 {
                    rg_sem[head] = g.ev.take_rg_sem(head);
                    if rg_sem[head] != 0 {
                        any_rg_sem = true;
                    }
                }
                if awaken_win != 0 || awaken_core != 0 || win_sem != 0 || any_rg_sem {
                    let mut requeue_disp = false;
                    for e in events.events.iter().flatten() {
                        let nidx = e.notify_index & 0xffff;
                        if e.gpu_id != gpu || nidx > 2 {
                            continue;
                        }
                        let Some(m_src) = find(e.client, e.source) else {
                            continue;
                        };
                        if m_src.gpu != gpu {
                            continue;
                        }
                        let src_inst = node
                            .classes
                            .find(e.client, e.source)
                            .map_or(0, |en| en.instance);
                        let is_win = matches!(
                            m_src.class,
                            0xc37e | 0xc57e | 0xc67e | 0xc97e | 0xca7e | 0xcb7e
                        );
                        let is_core = matches!(
                            m_src.class,
                            0xc37d | 0xc57d | 0xc67d | 0xc77d | 0xc97d | 0xca7d | 0xcb7d
                        );
                        let is_disp_obj = matches!(
                            m_src.class,
                            0xc370 | 0xc570 | 0xc670 | 0xc770 | 0xc970 | 0xca70 | 0xcb70
                        );
                        let win_hit =
                            is_win && src_inst < 32 && (awaken_win & (1 << src_inst)) != 0;
                        let core_hit = is_core && awaken_core != 0;
                        let awaken_hit = nidx == 0 && (win_hit || core_hit);
                        if awaken_hit {
                            if e.callback_fn != 0 {
                                let cb = crate::ga10x_events::PendingKernelCb {
                                    gpu,
                                    client: e.client,
                                    class: e.class,
                                    h_event: e.handle,
                                    data: 0,
                                    status: 0,
                                    callback_fn: e.callback_fn,
                                    callback_arg: e.callback_arg,
                                    ev_data: [0, 0],
                                    ev_data_words: 0,
                                };
                                if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                    if win_hit {
                                        g.ev.requeue_awaken_win(1 << src_inst);
                                    }
                                    if core_hit {
                                        g.ev.requeue_awaken_core(awaken_core);
                                    }
                                    requeue_disp = true;
                                }
                            } else if let Some(os) =
                                events.os.iter().flatten().find(|o| o.serial == e.record)
                            {
                                nv_rs_rmapi_file_post(os.file);
                            }
                        }
                        if is_disp_obj && win_sem != 0 && nidx == 2 {
                            if e.callback_fn != 0 {
                                let cb = crate::ga10x_events::PendingKernelCb {
                                    gpu,
                                    client: e.client,
                                    class: e.class,
                                    h_event: e.handle,
                                    data: 0,
                                    status: 0,
                                    callback_fn: e.callback_fn,
                                    callback_arg: e.callback_arg,
                                    ev_data: [win_sem, 0],
                                    ev_data_words: 1,
                                };
                                if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                    g.ev.requeue_win_sem(win_sem);
                                    requeue_disp = true;
                                }
                            } else if let Some(os) =
                                events.os.iter().flatten().find(|o| o.serial == e.record)
                            {
                                nv_rs_rmapi_file_post(os.file);
                            }
                        }
                        if is_disp_obj && any_rg_sem && nidx == 1 {
                            for (head, &sem_bits) in rg_sem.iter().enumerate() {
                                if sem_bits == 0 {
                                    continue;
                                }
                                for sem_idx in 0..6u32 {
                                    if (sem_bits & (1 << sem_idx)) == 0 {
                                        continue;
                                    }
                                    if e.callback_fn != 0 {
                                        let cb = crate::ga10x_events::PendingKernelCb {
                                            gpu,
                                            client: e.client,
                                            class: e.class,
                                            h_event: e.handle,
                                            data: 0,
                                            status: 0,
                                            callback_fn: e.callback_fn,
                                            callback_arg: e.callback_arg,
                                            ev_data: [head as u32, sem_idx],
                                            ev_data_words: 2,
                                        };
                                        if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                            g.ev.requeue_rg_sem(head, 1 << sem_idx);
                                            requeue_disp = true;
                                        }
                                    } else if let Some(os) =
                                        events.os.iter().flatten().find(|o| o.serial == e.record)
                                    {
                                        nv_rs_rmapi_file_post(os.file);
                                    }
                                }
                            }
                        }
                    }
                    if requeue_disp {
                        g.ev.requeue_pending(1 << crate::ga10x_events::SLOT_DISP);
                    }
                }
            }
        }
        let engine_nonstall_mask = mask
            & !((1u32 << crate::ga10x_events::SLOT_GSP) | (1u32 << crate::ga10x_events::SLOT_DISP));
        let unposted_os_mask = take_unposted_nonstall_os_mask(gpu, engine_nonstall_mask);
        let mut registered = 0u32;
        for e in events.events.iter().flatten() {
            if e.gpu_id != gpu {
                continue;
            }
            let Some(slot_mask) = active_nonstall_slot_mask(e) else {
                continue;
            };
            registered += 1;
            let fired_bits = mask & slot_mask;
            if fired_bits == 0 {
                continue;
            }
            if e.callback_fn != 0 {
                if let Some(g) = ga10x::get(gpu) {
                    let cb = crate::ga10x_events::PendingKernelCb {
                        gpu,
                        client: e.client,
                        class: e.class,
                        h_event: e.handle,
                        data: 0,
                        status: 0,
                        callback_fn: e.callback_fn,
                        callback_arg: e.callback_arg,
                        ev_data: [0, 0],
                        ev_data_words: 0,
                    };
                    if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                        g.ev.requeue_pending(fired_bits);
                    }
                }
            } else if (fired_bits & unposted_os_mask) != 0 {
                if let Some(os) = events.os.iter().flatten().find(|o| o.serial == e.record) {
                    nv_rs_rmapi_file_post(os.file);
                }
            }
        }
        if kcb_ring_full {
            unsafe extern "C" {
                fn nv_rs_rmapi_engine_events_later();
            }
            nv_rs_rmapi_engine_events_later();
        }
        registered
    }
}

// ---- for nvdriver's UVM node (/dev/nvidia-rs-uvm) on a GA10x GPU ----

/// UVM stops a channel (`stop_channel_context`, before it unmaps the channel's buffers): a GA10x channel lives in
/// GSP-RM, so the stop and the eviction of its GR context go there. `None`: not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_stop_channel(
    client: u32,
    handle: u32,
    immediate: bool,
) -> Option<nv_rs_core::uvm::channel_stop::ChannelStop> {
    let m = find(client, handle)?;
    if !is_gsp_channel_class(m.class) {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    let sub = subdevice_of(client, m.gpu).unwrap_or(0);
    Some(objs::stop_channel(g, client, sub, handle, immediate))
}

/// True when `gpu` is a Turing–Blackwell GPU run by GSP-RM.
pub(crate) fn ga10x_gpu(gpu: u32) -> bool {
    ga10x::is_ga10x(gpu) || crate::gsp_bringup::has_active_session(gpu)
}

/// True when `root` is a live kernel-managed VA-space PD3 root owned by GA10x GPU `gpu`.
pub(crate) fn ga10x_has_vas_root(gpu: u32, root: u64) -> bool {
    if root == 0 {
        return false;
    }
    ga10x::get(gpu).is_some_and(|g| objs::has_vas_root(g, root))
}

/// True when the specific GA10x address space `(gpu, root, space_id)` may still have active
/// page-table entries or unretired TLB state. Returns `false` once the owning VA space has been
/// confirmed torn down and flushed/invalidated by `vas_release` (even if `root` was later
/// recycled for another client under a new `space_id`).
pub(crate) fn ga10x_space_active(gpu: u32, root: u64, space_id: u64) -> bool {
    let Some(g) = ga10x::get(gpu) else {
        return crate::gsp_bringup::has_active_session(gpu);
    };
    if root == 0 {
        return objs::has_any_device_default_vas(g);
    }
    objs::has_vas_root_for_space(g, root, space_id)
        || objs::is_vas_space_unretired(g, root, space_id)
}

pub(crate) fn ga10x_space_retired(gpu: u32, root: u64, space_id: u64) -> bool {
    ga10x::get(gpu).is_some_and(|g| objs::has_retired_vas(g, root, space_id))
}

/// Retires `[va, va + size)` from a GA10x kernel-managed PD3 `root` bound to `space_id` and
/// flushes FB + TLB (optionally restoring `SPARSE_PTE` when `restore_sparse` is true).
/// Returns `None` if `gpu` is not an active GA10x GPU owning `(root, space_id)` (never touching
/// a recycled root owned by a different client's `space_id`). If `(root, space_id)` was
/// quarantined after a failed `vas_release` invalidation, retries FB flush + TLB invalidation.
pub(crate) fn ga10x_unmap_root(
    gpu: u32,
    root: u64,
    space_id: u64,
    va: u64,
    size: u64,
    restore_sparse: bool,
) -> Option<nv_rs_abi::NvStatus> {
    if root == 0 || size == 0 {
        return None;
    }
    let g = ga10x::get(gpu)?;
    if objs::has_vas_root_for_space(g, root, space_id) {
        if !restore_sparse {
            // Final teardown/invalidation (including sparse reservation retirement when
            // `pre_free_virtual_sparse` was bypassed): clear any sparse PD1/PD0 directory entries
            // as well as 2 MiB / 64 KiB / 4 KiB leaf PTEs covering `[va, va + size)`.
            if g.mem.unsparsify_range(root, va, size).is_err() {
                let _ = g.fb_flush();
                let _ = g.mem.tlb_invalidate(root);
                return Some(nv_rs_core::rmapi::status::NO_MEMORY);
            }
        } else {
            let total_pages = size.div_ceil(0x1000);
            const MAX_UNMAP_CHUNK: u64 = 0x10_0000;
            let mut done = 0u64;
            while done < total_pages {
                let chunk = (total_pages - done).min(MAX_UNMAP_CHUNK);
                let cur_va = va + (done << 12);
                if g.mem.unmap4k_range_opt(root, cur_va, chunk, true).is_err() {
                    let _ = g.fb_flush();
                    let _ = g.mem.tlb_invalidate(root);
                    return Some(nv_rs_core::rmapi::status::NO_MEMORY);
                }
                done += chunk;
            }
        }
        if g.fb_flush().is_err() || g.mem.tlb_invalidate(root).is_err() {
            return Some(nv_rs_core::rmapi::status::TIMEOUT);
        }
        return Some(nv_rs_core::rmapi::status::OK);
    }
    if let Some(retired) = objs::retry_unretired_vas(g, root, space_id) {
        return Some(if retired {
            nv_rs_core::rmapi::status::OK
        } else {
            nv_rs_core::rmapi::status::TIMEOUT
        });
    }
    None
}

/// Handles `LiveEnginePool::unmap_default_vram_checked` for a GA10x GPU when `space_pdb == 0`.
/// Every live GA10x default-VAS mapping binds its `(root, space_id)` in `post_map_memory_dma`
/// and routes through `ga10x_unmap_root`; this confirms `OK` when no device default VA spaces
/// exist (or after retiring any quarantined VAS) and fails closed otherwise.
pub(crate) fn ga10x_unmap_default_root(
    gpu: u32,
    _va: u64,
    size: u64,
    _restore_sparse: bool,
) -> Option<nv_rs_abi::NvStatus> {
    if size == 0 {
        return Some(nv_rs_core::rmapi::status::OK);
    }
    let Some(g) = ga10x::get(gpu) else {
        if !crate::gsp_bringup::has_active_session(gpu) {
            return Some(nv_rs_core::rmapi::status::OK);
        }
        return None;
    };
    if !objs::has_any_device_default_vas(g) {
        return Some(nv_rs_core::rmapi::status::OK);
    }
    if let Some(retired) = objs::retry_unretired_vas(g, 0, 0) {
        if retired && !objs::has_any_device_default_vas(g) {
            return Some(nv_rs_core::rmapi::status::OK);
        }
        if !retired {
            return Some(nv_rs_core::rmapi::status::TIMEOUT);
        }
    }
    None
}

/// A leaf PTE for a GA10x GPU: the Volta kinds UVM uses mapped to Ampere's (GENERIC_16BX2 0xfe -> GENERIC_MEMORY 0x06,
/// SMSKED_MESSAGE 0xca -> 0x0f; NVIDIA's Ampere `dev_mmu.h`), and from Hopper on (`v3`, [`mmu_v3`]) in MMU format
/// version 3. It reads no GPU state: the UVM page tree, also under `.mmap` without the RM API lock, passes what it
/// learned of the GPU ([`ga10x_gpu`]) when it was made.
pub(crate) fn ga10x_kind(pte: u64, v3: bool) -> u64 {
    if pte & 1 == 0 {
        return pte;
    }
    let kind = match (pte >> 56) & 0xff {
        0xfe => 0x06,
        0xca => 0x0f,
        k => k,
    };
    let pte = (pte & !(0xffu64 << 56)) | (kind << 56);
    if v3 {
        nv_rs_core::uvm::mmu_v3::from_v2_pte(pte)
    } else {
        pte
    }
}

/// Whether `gpu` is run by GSP-RM and its page tables are MMU format version 3 (Hopper and later).
pub(crate) fn mmu_v3(gpu: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| g.mem.v3)
}

/// Where the doorbell page is in `gpu`'s BAR1. `None`: only in BAR0 (before Hopper).
pub(crate) fn bar1_doorbell(gpu: u32) -> Option<u64> {
    ga10x::get(gpu)
        .map(|g| g.mem.bar1_doorbell)
        .filter(|d| *d != 0)
}

/// Zeroes newly allocated video memory of a GA10x GPU. `None`: not one.
pub(crate) fn zero_video(gpu: u32, phys: u64, bytes: u64) -> Option<bool> {
    ga10x::get(gpu).map(|g| crate::ga10x_scrub::zero_vram(g, phys, bytes).is_ok())
}

/// CE scrubber is up and may own scrub-on-free. `false` for a non-GA10x gpu.
pub(crate) fn scrub_active(gpu: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::is_active(g))
}

pub(crate) fn scrub_submit(gpu: u32, base: u64, bytes: u64) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::submit_range(g, base, bytes).is_ok())
}

/// CPU-zero of a range the CE did not finish. `None`: not a GSP-RM gpu.
pub(crate) fn scrub_sync_zero(gpu: u32, phys: u64, bytes: u64) -> Option<bool> {
    ga10x::get(gpu).map(|g| crate::ga10x_scrub::sync_zero_vram(g, phys, bytes).is_ok())
}

/// New scrub channel after a clean stop. False when the old client is still live.
pub(crate) fn scrub_rearm(gpu: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::rearm(g))
}

/// Semaphore value after draining the GSP queue. `None` when the channel is not active,
/// the read failed, or an RC is pending. `None` is not seq 0.
pub(crate) fn scrub_sample(gpu: u32) -> Option<u32> {
    ga10x::get(gpu).and_then(|g| crate::ga10x_scrub::sample(g))
}

/// `Some(clean)` when a scrub-channel fault or an earlier retire still needs the RM node.
pub(crate) fn scrub_take_fault(gpu: u32) -> Option<bool> {
    ga10x::get(gpu).and_then(|g| crate::ga10x_scrub::take_fault(g))
}

pub(crate) fn scrub_retired_clean(gpu: u32) -> bool {
    ga10x::get(gpu)
        .map(|g| crate::ga10x_scrub::retired_clean(g))
        .unwrap_or(true)
}

pub(crate) fn scrub_wait(gpu: u32, seq: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::wait(g, seq).is_ok())
}

pub(crate) fn scrub_chunks() -> usize {
    crate::ga10x_scrub::noted_len()
}

pub(crate) fn scrub_chunk(index: usize) -> (u64, u64, u32) {
    crate::ga10x_scrub::noted_chunk(index)
}

pub(crate) fn scrub_retire(gpu: u32) {
    if let Some(g) = ga10x::get(gpu) {
        crate::ga10x_scrub::fail(g);
    }
}

/// TLB invalidate of a GA10x GPU (all PDBs), after the posted BAR1 writes of video memory page tables are drained.
/// `None`: not one; `Some(false)`: the flush or the invalidate timed out.
pub(crate) fn ga10x_flush(gpu: u32) -> Option<bool> {
    let g = ga10x::get(gpu)?;
    let ok = g.fb_flush().is_ok() & g.mem.tlb_invalidate(0).is_ok();
    if !ok {
        crate::ga10x_gsp::error(g.pci, b"FB flush or TLB invalidate timed out\0", 0, 0, 0, 0);
    }
    Some(ok)
}

/// Flushes MMU TLBs on every active GSP-RM GPU (for broadcast `gpu_id == 0` flushes on
/// pure GSP-RM or mixed Pre-GSP + GSP-RM hosts, #127). Returns whether there was such a GPU
/// and whether every invalidate completed.
pub(crate) fn ga10x_flush_all() -> (bool, bool) {
    let mut issued = false;
    let mut completed = true;
    ga10x::each_active(|g| {
        issued = true;
        if !(g.fb_flush().is_ok() & g.mem.tlb_invalidate(0).is_ok()) {
            completed = false;
            crate::ga10x_gsp::error(g.pci, b"FB flush or TLB invalidate timed out\0", 0, 0, 0, 0);
        }
    });
    (issued, completed)
}

pub(crate) fn ga10x_page_directory_target(client: u32, vas: u32) -> Option<(u32, u32)> {
    let m = find(client, vas)?;
    if m.class != 0x90f1 {
        return None;
    }
    let parent = find(client, m.parent)?;
    let device = if parent.class == 0x2080 {
        parent.parent
    } else {
        parent.object
    };
    Some((m.gpu, device))
}

pub(crate) use crate::ga10x_mem::PtWindow;

/// A zeroed 4 KiB UVM page table in `gpu`'s kernel-side video memory ([`nv_rs_core::uvm::mmu_v2::uvm_pt_in_vidmem`]),
/// the [`uvm_pt_generation`] of the allocator it came from, and the BAR1 window the tree writes it through
/// ([`uvm_pt_wr64`], also under `.mmap` without this lock). `None`: `option_sys`, not a GA10x GPU, no BAR1
/// write-combined window, or past half the area. The caller holds the RM API node's lock.
pub(crate) fn uvm_pt_alloc(gpu: u32, option_sys: bool) -> Option<(u64, u32, PtWindow)> {
    let g = ga10x::get(gpu)?;
    let area = g.mem.int_top - g.mem.int_floor;
    let window = g.mem.pt_window();
    if !nv_rs_core::uvm::mmu_v2::uvm_pt_in_vidmem(option_sys, window.is_some(), g.mem.int_used, area) {
        return None;
    }
    Some((g.mem.alloc(0x1000, 0x1000)?, g.mem.generation, window?))
}

/// The generation of `gpu`'s kernel-side video memory allocator; `None`: it has none now. The caller holds the RM
/// API node's lock (a GA10x GPU is freed only under it).
pub(crate) fn uvm_pt_generation(gpu: u32) -> Option<u32> {
    ga10x::get(gpu).map(|g| g.mem.generation)
}

/// Returns a table of [`uvm_pt_alloc`] to the allocator of the current [`uvm_pt_generation`]. The caller holds the RM
/// API node's lock.
pub(crate) fn uvm_pt_free(gpu: u32, pa: u64) {
    if let Some(g) = ga10x::get(gpu) {
        g.mem.free(pa, 0x1000);
    }
}

/// One entry of a table of [`uvm_pt_alloc`] through `window`, which reads no GA10x state. The caller holds the UVM
/// lock and the window is still mapped: the tree has not lost its video memory (`uvm_node::nv_rs_uvm_vid_area_lost`
/// runs under that lock before the allocator's `fini`). False: not written (`pa` outside the window, or the write
/// failed).
pub(crate) fn uvm_pt_wr64(window: &PtWindow, pa: u64, v: u64) -> bool {
    window.wr64(pa, v)
}

/// One entry of a table of [`uvm_pt_alloc`] through `window`, the read beside [`uvm_pt_wr64`]. `None`: `pa` is
/// outside the window, or the BAR1 read failed. A failed read is not a zero entry.
pub(crate) fn uvm_pt_rd64(window: &PtWindow, pa: u64) -> Option<u64> {
    window.rd64(pa)
}

/// The UVM page directory of an externally owned VA space of a GA10x GPU: SET_PAGE_DIRECTORY (root, its
/// entries, aperture) or UNSET_PAGE_DIRECTORY in GSP-RM, on the device above the space. `None`: not one.
#[inline(never)]
pub(crate) fn ga10x_page_directory(
    client: u32,
    vas: u32,
    root: Option<u64>,
    sysmem: bool,
) -> Option<Result<u32, (i32, bool)>> {
    let (gpu, device) = ga10x_page_directory_target(client, vas)?;
    let g = ga10x::get(gpu)?;
    let r = match root {
        Some(r) => {
            static NOTES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
            let st = objs::set_page_directory(g, client, device, vas, r, sysmem);
            let n = NOTES.fetch_add(1, core::sync::atomic::Ordering::Relaxed).wrapping_add(1);
            if !matches!(st, Ok(0)) || nv_rs_core::uvm::mmu_v2::rate_limited_note(n) {
                crate::ga10x_gsp::note(
                    g.pci,
                    b"UVM page directory (VA space, root, sysmem, status)\0",
                    u64::from(vas),
                    r,
                    u64::from(sysmem),
                    u64::from(err(st.map_err(|(errno, _)| errno))),
                );
            }
            st
        }
        None => objs::unset_page_directory(g, client, device, vas),
    };
    trace(
        b"page directory (VA space, set, root, status)\0",
        vas,
        u32::from(root.is_some()),
        (root.unwrap_or(0) >> 12) as u32,
        err(r.map_err(|(errno, _)| errno)),
    );
    Some(r)
}

/// UVM_REGISTER_CHANNEL on a GA10x channel, out of line (keeps nvdriver's generic frame small): fills `out` with
/// the channel's runlist, group and context buffers; false when the channel is not a GA10x one.
#[inline(never)]
pub(crate) fn ga10x_retain_into(
    client: u32,
    object: u32,
    out: &mut nv_rs_core::uvm::va_space::ChannelInfo,
) -> bool {
    let Some(m) = find(client, object) else {
        return false;
    };
    if !is_gsp_channel_class(m.class) {
        return false;
    }
    let Some(g) = ga10x::get(m.gpu) else {
        return false;
    };
    let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
    let Some((runlist, tsg, n)) =
        objs::channel_info(g, client, object, &mut ids, &mut pa, &mut size)
    else {
        return false;
    };
    out.token = (u64::from(client) << 32) | u64::from(object);
    out.runlist_id = runlist;
    out.tsg = Some(tsg);
    let n = n.min(out.resources.len());
    for i in 0..n {
        out.resources[i] = nv_rs_core::uvm::va_space::ChannelResource {
            id: ids[i],
            descriptor: pa[i],
            alignment: 4096,
            size: size[i],
            page_size: 4096,
        };
    }
    out.resource_count = n;
    trace(
        b"UVM retain channel (channel, runlist, group, buffers)\0",
        object,
        runlist,
        tsg,
        n as u32,
    );
    true
}

/// The binding of a GA10x channel's context buffers at the VAs UVM chose: PROMOTE_CTX with VAs in GSP-RM. `None`:
/// not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_bind(client: u32, handle: u32, resources: &[(u32, u64)]) -> Option<u32> {
    let m = find(client, handle)?;
    if !is_gsp_channel_class(m.class) {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    if resources.is_empty() {
        // a channel without a GR context (copy engines): nothing to bind (NVIDIA's UVM sends no PROMOTE_CTX either)
        return Some(0);
    }
    let sub = subdevice_of(client, m.gpu)?;
    let (mut ids, mut vas) = ([0u32; 16], [0u64; 16]);
    let n = resources.len().min(16);
    for i in 0..n {
        ids[i] = resources[i].0;
        vas[i] = resources[i].1;
    }
    let st = status(objs::bind_channel(
        g,
        client,
        sub,
        handle,
        &ids[..n],
        &vas[..n],
    ));
    trace(
        b"UVM bind channel (channel, buffers, main VA, status)\0",
        handle,
        n as u32,
        (vas[0] >> 12) as u32,
        st,
    );
    Some(st)
}

/// P2P between GPUs one of which is a GA10x: the bus address of `owner`'s video memory at `vram_off` (`len` bytes)
/// through its BAR1 identity window (the GA10x one maps all of VRAM; a V100's nvdriver window as far as
/// `bar1_identity_bytes` says). The mapping GPU's PTEs then point there with the system-memory aperture: a PCIe write
/// to the peer's BAR (no mailbox, nothing asked of GSP-RM). `None`: not such a pair, or outside the window.
#[inline(never)]
pub(crate) fn ga10x_peer_bar1(local: u32, owner: u32, vram_off: u64, len: u64) -> Option<u64> {
    if !ga10x_gpu(local) && !ga10x_gpu(owner) {
        return None;
    }
    if !unsafe { crate::rmapi_node::pcie_p2p_allowed(local, owner) } {
        return None;
    }
    let end = vram_off.checked_add(len)?;
    if let Some(g) = ga10x::get(owner) {
        if end > g.mem.bar1_mapped {
            return None;
        }
        return Some(g.mem.bar1_phys + vram_off);
    }
    if end > crate::rmapi_node::bar1_identity_bytes(owner) {
        return None;
    }
    unsafe { crate::rmapi_node::bar1_p2p_bus_base(owner) }.map(|b| b + vram_off)
}

// ---- for nvidia_rs_modeset.ko (display scanout / pushbuffer memory & CtxDMA) ----

// A display buffer and its ContextDma are identified by the GPU they were registered on as well as by the
// client number: a number is only unique within one GSP-RM session, and a client whose free was refused
// keeps its records while the number can already belong to a file on another GPU.
#[derive(Clone, Copy)]
struct ModesetMemRec {
    used: bool,
    gpu: u32,
    client: u32,
    h_device: u32,
    h_mem: u32,
    is_vidmem: bool,
    phys_addr: u64,
    size: u64,
    pte_kind: u32,
}

impl ModesetMemRec {
    const EMPTY: Self = Self {
        used: false,
        gpu: 0,
        client: 0,
        h_device: 0,
        h_mem: 0,
        is_vidmem: false,
        phys_addr: 0,
        size: 0,
        pte_kind: 0,
    };
}

#[derive(Clone, Copy)]
struct ModesetCtxRec {
    used: bool,
    gpu: u32,
    client: u32,
    h_device: u32,
    h_ctxdma: u32,
    h_mem: u32,
    flags: u32,
    offset: u64,
    limit: u64,
}

impl ModesetCtxRec {
    const EMPTY: Self = Self {
        used: false,
        gpu: 0,
        client: 0,
        h_device: 0,
        h_ctxdma: 0,
        h_mem: 0,
        flags: 0,
        offset: 0,
        limit: 0,
    };
}

static mut MODESET_MEMS: [ModesetMemRec; 512] = [ModesetMemRec::EMPTY; 512];
static mut MODESET_CTXS: [ModesetCtxRec; 512] = [ModesetCtxRec::EMPTY; 512];
static mut MODESET_MEMS_LIVE: usize = 0;
static mut MODESET_CTXS_LIVE: usize = 0;
static mut MODESET_CLIENTS: ClientRefTracker<8> = ClientRefTracker::EMPTY;

#[inline]
fn modeset_may_have_client(client: u32) -> bool {
    unsafe { (*core::ptr::addr_of!(MODESET_CLIENTS)).may_have_client(client) }
}

fn has_mirror_slots(need: usize) -> bool {
    let mut free = 0usize;
    for e in table().iter() {
        if !e.used {
            free += 1;
            if free >= need {
                return true;
            }
        }
    }
    false
}

fn has_mirror_capacity() -> bool {
    has_mirror_slots(1)
}

fn has_modeset_mem_capacity(gpu: u32, client: u32, h_mem: u32) -> bool {
    unsafe {
        let tbl = &*core::ptr::addr_of!(MODESET_MEMS);
        tbl.iter().any(|m| {
            !m.used || (m.gpu == gpu && m.client == client && m.h_mem == h_mem)
        })
    }
}

fn has_modeset_ctx_capacity(gpu: u32, client: u32, h_ctxdma: u32) -> bool {
    unsafe {
        let tbl = &*core::ptr::addr_of!(MODESET_CTXS);
        tbl.iter().any(|c| {
            !c.used || (c.gpu == gpu && c.client == client && c.h_ctxdma == h_ctxdma)
        })
    }
}

/// Whether this GPU already has backing for the client's memory object. The client and memory
/// numbers only identify an allocation inside one GSP-RM session, so a record made for another GPU
/// says nothing about this one: allocation uses this predicate to decide whether it must register
/// the backing, and bind resolves the record through the same three fields.
fn has_modeset_mem(gpu: u32, client: u32, h_mem: u32) -> bool {
    unsafe {
        if *core::ptr::addr_of!(MODESET_MEMS_LIVE) == 0 || !modeset_may_have_client(client) {
            return false;
        }
        (*core::ptr::addr_of!(MODESET_MEMS))
            .iter()
            .any(|m| m.used && m.gpu == gpu && m.client == client && m.h_mem == h_mem)
    }
}

fn record_modeset_mem(
    gpu: u32,
    client: u32,
    h_device: u32,
    h_mem: u32,
    is_vidmem: bool,
    phys_addr: u64,
    size: u64,
    pte_kind: u32,
) -> bool {
    unsafe {
        let tbl = &mut *core::ptr::addr_of_mut!(MODESET_MEMS);
        let idx = tbl
            .iter()
            .position(|m| m.used && m.gpu == gpu && m.client == client && m.h_mem == h_mem)
            .or_else(|| tbl.iter().position(|m| !m.used));
        if let Some(i) = idx {
            let was_used = tbl[i].used;
            tbl[i] = ModesetMemRec {
                used: true,
                gpu,
                client,
                h_device,
                h_mem,
                is_vidmem,
                phys_addr,
                size,
                pte_kind,
            };
            if !was_used {
                *core::ptr::addr_of_mut!(MODESET_MEMS_LIVE) += 1;
                (*core::ptr::addr_of_mut!(MODESET_CLIENTS)).inc(gpu, client);
            }
            true
        } else {
            false
        }
    }
}

fn record_modeset_ctx(
    gpu: u32,
    client: u32,
    h_device: u32,
    h_ctxdma: u32,
    h_mem: u32,
    flags: u32,
    offset: u64,
    limit: u64,
) -> bool {
    unsafe {
        let tbl = &mut *core::ptr::addr_of_mut!(MODESET_CTXS);
        let idx = tbl
            .iter()
            .position(|c| c.used && c.gpu == gpu && c.client == client && c.h_ctxdma == h_ctxdma)
            .or_else(|| tbl.iter().position(|c| !c.used));
        if let Some(i) = idx {
            let was_used = tbl[i].used;
            tbl[i] = ModesetCtxRec {
                used: true,
                gpu,
                client,
                h_device,
                h_ctxdma,
                h_mem,
                flags,
                offset,
                limit,
            };
            if !was_used {
                *core::ptr::addr_of_mut!(MODESET_CTXS_LIVE) += 1;
                (*core::ptr::addr_of_mut!(MODESET_CLIENTS)).inc(gpu, client);
            }
            true
        } else {
            false
        }
    }
}

fn lookup_modeset_ctxdma(
    gpu: u32,
    client: u32,
    h_ctxdma: u32,
) -> Option<Result<(bool, u64, u64, u32, u32), u32>> {
    unsafe {
        let ctxs = &*core::ptr::addr_of!(MODESET_CTXS);
        let mems = &*core::ptr::addr_of!(MODESET_MEMS);
        let c = ctxs
            .iter()
            .find(|c| c.used && c.gpu == gpu && c.client == client && c.h_ctxdma == h_ctxdma)?;
        let m = mems
            .iter()
            .find(|m| m.used && m.gpu == gpu && m.client == client && m.h_mem == c.h_mem)?;
        if m.size == 0 || c.offset >= m.size {
            return Some(Err(ST_INVALID_ARGUMENT));
        }
        let remaining = m.size - c.offset;
        let max_lim = remaining - 1;
        if c.limit > max_lim {
            return Some(Err(ST_INVALID_ARGUMENT));
        }
        let Some(phys) = m.phys_addr.checked_add(c.offset) else {
            return Some(Err(ST_INVALID_ARGUMENT));
        };
        let lim = if c.limit != 0 { c.limit } else { max_lim };
        Some(Ok((m.is_vidmem, phys, lim, m.pte_kind, c.flags)))
    }
}

fn remove_host_only_modeset_ctx(client: u32, object: u32) -> bool {
    let mut removed = false;
    unsafe {
        if *core::ptr::addr_of!(MODESET_CTXS_LIVE) == 0 || !modeset_may_have_client(client) {
            return false;
        }
        for c in (*core::ptr::addr_of_mut!(MODESET_CTXS)).iter_mut() {
            if c.used && c.client == client && c.h_ctxdma == object {
                c.used = false;
                let live = &mut *core::ptr::addr_of_mut!(MODESET_CTXS_LIVE);
                *live = live.saturating_sub(1);
                (*core::ptr::addr_of_mut!(MODESET_CLIENTS)).dec(c.gpu, client);
                removed = true;
            }
        }
    }
    removed
}

/// Purges modeset bookkeeping for `object` (a ContextDma, backing memory, or owning device
/// handle) and unbinds every cleared ContextDma from display instance memory.
///
/// Entries of another GPU are left alone when the caller knows which GPU it is freeing on: the same
/// client number can be live in two GSP-RM sessions at once.
fn purge_and_unbind_modeset(g: Option<&mut Ga10xGpu>, client: u32, object: u32) {
    if !modeset_may_have_client(client) {
        return;
    }
    let mut g = g;
    let gpu = g.as_deref().map(|gpu| gpu.gpu_id);
    unsafe {
        let mems = &mut *core::ptr::addr_of_mut!(MODESET_MEMS);
        let ctxs = &mut *core::ptr::addr_of_mut!(MODESET_CTXS);
        let mems_live = &mut *core::ptr::addr_of_mut!(MODESET_MEMS_LIVE);
        let ctxs_live = &mut *core::ptr::addr_of_mut!(MODESET_CTXS_LIVE);
        let clients = &mut *core::ptr::addr_of_mut!(MODESET_CLIENTS);
        // Clear any memory entries matching `object` directly or owned by device `object`.
        if *mems_live > 0 {
            for m in mems.iter_mut() {
                if m.used
                    && m.client == client
                    && gpu.is_none_or(|gpu| m.gpu == gpu)
                    && (m.h_mem == object || m.h_device == object)
                {
                    let freed_mem = m.h_mem;
                    m.used = false;
                    *mems_live = mems_live.saturating_sub(1);
                    clients.dec(m.gpu, client);
                    if *ctxs_live > 0 {
                        for c in ctxs.iter_mut() {
                            if c.used
                                && c.client == client
                                && gpu.is_none_or(|gpu| c.gpu == gpu)
                                && c.h_mem == freed_mem
                            {
                                let h_ctx = c.h_ctxdma;
                                c.used = false;
                                *ctxs_live = ctxs_live.saturating_sub(1);
                                clients.dec(c.gpu, client);
                                if let Some(gpu) = g.as_deref_mut() {
                                    disp_instmem_unbind_all(gpu, client, h_ctx);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Clear any ContextDma entries matching `object` directly or owned by device `object`.
        if *ctxs_live > 0 {
            for c in ctxs.iter_mut() {
                if c.used
                    && c.client == client
                    && gpu.is_none_or(|gpu| c.gpu == gpu)
                    && (c.h_ctxdma == object || c.h_device == object)
                {
                    let h_ctx = c.h_ctxdma;
                    c.used = false;
                    *ctxs_live = ctxs_live.saturating_sub(1);
                    clients.dec(c.gpu, client);
                    if let Some(gpu) = g.as_deref_mut() {
                        disp_instmem_unbind_all(gpu, client, h_ctx);
                    }
                }
            }
        }
    }
}

fn find_root_by_client(client: u32) -> Option<Mirror> {
    active_roots()
        .iter()
        .find(|r| r.used && r.client == client)
        .map(|r| table()[r.mirror_idx as usize])
}

/// The root mirror that `client`'s number still has for `owner`, on whichever GPU holds it.
///
/// A mirror outlives its native object when the firmware refuses the free, and the number can be live in
/// another session meanwhile, so a lookup by number alone can select a root that is not the caller's.
/// `free_client()` scopes its work by the same owner, so this only decides whether the retry has anything
/// of the caller's to act on.
fn find_owned_root_any(client: u32, owner: u64) -> Option<Mirror> {
    active_roots()
        .iter()
        .find(|r| r.used && r.client == client && r.owner == owner)
        .map(|r| table()[r.mirror_idx as usize])
}

/// Drops the display bookkeeping of `client` on `gpu` only.  Scoping it to the GPU is what keeps a close
/// from clearing the records of a live session on another GPU that happens to hold the same client number.
fn purge_modeset_client(gpu: u32, client: u32) {
    if !modeset_may_have_client(client) {
        return;
    }
    unsafe {
        let mems_live = &mut *core::ptr::addr_of_mut!(MODESET_MEMS_LIVE);
        let ctxs_live = &mut *core::ptr::addr_of_mut!(MODESET_CTXS_LIVE);
        let clients = &mut *core::ptr::addr_of_mut!(MODESET_CLIENTS);
        if *mems_live > 0 {
            for m in (*core::ptr::addr_of_mut!(MODESET_MEMS)).iter_mut() {
                if m.used && m.gpu == gpu && m.client == client {
                    m.used = false;
                    *mems_live = mems_live.saturating_sub(1);
                    clients.dec(gpu, client);
                }
            }
        }
        if *ctxs_live > 0 {
            for c in (*core::ptr::addr_of_mut!(MODESET_CTXS)).iter_mut() {
                if c.used && c.gpu == gpu && c.client == client {
                    c.used = false;
                    *ctxs_live = ctxs_live.saturating_sub(1);
                    clients.dec(gpu, client);
                }
            }
        }
    }
}

/// Registers a kernel-side VRAM or DMA-coherent display buffer handle with GSP-RM on `gpu_id`.
///
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`
/// order). Returns `0` (`NV_OK`) on success, or `0x56` (`NV_ERR_NOT_SUPPORTED`) when `gpu_id`
/// does not have an active GSP-RM session.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn modeset_gsp_detach_pushbuf(gpu_id: u32, h_client: u32, class: u32, inst: u32) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || class == 0 || !is_disp_channel_class(class) {
        return ST_INVALID_ARGUMENT;
    }
    let mut pb = [0u8; 56];
    wr(&mut pb, 0x1c, class);
    wr(&mut pb, 0x20, inst);
    // The 580 ABI carries the display subdevice instance in the last dword; nouveau always uses BIT(0).
    wr(&mut pb, 0x30, 1);
    pb[0x24] = if (class & 0xff) != 0x7a { 1 } else { 0 };
    // The firmware's own status, not a collapsed 0xffff: the teardown log has to show whether GSP-RM
    // refused the detach or the control never reached it (`0x8000_0000 | errno` from `err()`).
    let rc = err(g.internal_control_status(0x2080_0a58, &mut pb));
    trace(
        b"modeset gsp detach_pushbuf (class, inst, client, status)\0",
        class,
        inst,
        h_client,
        rc,
    );
    rc
}

pub(crate) fn modeset_gsp_register_mem(
    gpu_id: u32,
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    h_class: u32,
    phys_addr: u64,
    size: u64,
    pte_kind: u32,
    flags: u32,
) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || h_device == 0 || h_memory == 0 || size == 0 {
        return ST_INVALID_ARGUMENT;
    }
    if !ensure_client(g, h_client, KERNEL_MODESET_OWNER) {
        return ST_INVALID_STATE;
    }
    // Map standard RM memory classes (`0x0040` / `0x003e`) to GSP-RM's `NV01_MEMORY_LIST_FBMEM`
    // (`0x0082`, LOCATION_VIDMEM 0x200) / `NV01_MEMORY_LIST_SYSTEM` (`0x0081`, LOCATION_PCI 0x0)
    // matching 580.178.04 `memRegisterWithGsp_IMPL` + `RmDeprecatedConvertOs32ToOs02Flags`.
    let (rm_class, location, loc_flags) = match h_class {
        0 | 0x0040 | 0x0082 => (0x0082u32, 0u32, 0x4000_0200u32), // VIDMEM
        0x003e | 0x0081 => (0x0081u32, 1u32, 0x4000_1000u32),     // PCI / SYSMEM (cached)
        other => (other, 0u32, 0x4000_0200u32),
    };
    if find(h_client, h_memory).is_some() {
        if !record_modeset_mem(
            gpu_id,
            h_client,
            h_device,
            h_memory,
            rm_class == 0x0082,
            phys_addr,
            size,
            pte_kind,
        ) {
            return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
        }
        return 0;
    }
    if !has_modeset_mem_capacity(gpu_id, h_client, h_memory) || !has_mirror_capacity() {
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    let hdr = nv_rs_core::gpu::gsp_rpc::AllocMemoryHeader {
        client: h_client,
        device: h_device,
        memory: h_memory,
        class: rm_class,
        flags: flags | loc_flags,
        pte_adjust: (phys_addr & 0xfff) as u32,
        format: pte_kind,
        length: size,
        page_count: 1,
    };
    let mut r = g.rm_alloc_memory_contiguous(&hdr, phys_addr);
    if r != Ok(0) {
        let p = scratch(128);
        wr(p, 0x00, h_client);
        wr(p, 0x04, 0);
        // FLAG_FIXED (0x10) | FLAG_MAP_NOT_REQUIRED (0x8000), clearing FLAG_VIRTUAL (0x8_0000).
        wr(p, 0x08, (flags & !0x0008_0000) | 0x0000_8010);
        // PHYSICALITY_CONTIGUOUS (2 << 27) | LOCATION (location << 25) | PAGE_SIZE_BIG/64K (2 << 23).
        wr(p, 0x18, (2u32 << 27) | (location << 25) | (2u32 << 23));
        wr(p, 0x20, pte_kind);
        let _ = fw::wr64(p, 0x40, size);
        let _ = fw::wr64(p, 0x48, 0x1_0000);
        let _ = fw::wr64(p, 0x50, phys_addr);
        let _ = fw::wr64(p, 0x58, size.saturating_sub(1));
        r = g.rm_alloc(h_client, h_device, h_memory, rm_class, p);
    }
    trace(
        b"modeset gsp register_mem (client, mem, class, status)\0",
        h_client,
        h_memory,
        rm_class,
        err(r),
    );
    if r != Ok(0) {
        return status(r);
    }
    if !record_modeset_mem(
        gpu_id,
        h_client,
        h_device,
        h_memory,
        rm_class == 0x0082,
        phys_addr,
        size,
        pte_kind,
    ) {
        let _ = g.rm_free(h_client, h_device, h_memory);
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    record(
        g,
        Mirror {
            used: true,
            zbc_mutated: false,
            gpu: gpu_id,
            owner: KERNEL_MODESET_OWNER,
            client: h_client,
            parent: h_device,
            object: h_memory,
            class: rm_class,
            engine_id: 0,
            descendant_alloc_key: 0,
            cuda_limit_refcnt: 0,
            cuda_limit_desynced: false,
            next: 0,
        },
    )
    .err()
    .unwrap_or(0)
}

/// Allocates an `NV01_CONTEXT_DMA` (`0x0002`) object on GSP-RM matching 580.178.04
/// `RmDeprecatedAllocContextDma` (`GSP_RM_ALLOC` with 32-byte `NV_CONTEXT_DMA_ALLOCATION_PARAMS`).
///
/// Caller holds `nv_rs_rmapi_lock`. Returns `0` (`NV_OK`) on success or `0x56`
/// (`NV_ERR_NOT_SUPPORTED`) when `gpu_id` does not have an active GSP-RM session.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn modeset_gsp_alloc_ctxdma(
    gpu_id: u32,
    h_client: u32,
    h_device: u32,
    h_subdevice: u32,
    h_ctxdma: u32,
    h_memory: u32,
    flags: u32,
    offset: u64,
    limit: u64,
) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || h_device == 0 || h_ctxdma == 0 || h_memory == 0 {
        return ST_INVALID_ARGUMENT;
    }
    if !ensure_client(g, h_client, KERNEL_MODESET_OWNER) {
        return ST_INVALID_STATE;
    }
    // `NV01_CONTEXT_DMA` (`0x0002`) is 100% host-side in 580.x open-RM (`ctxdmaConstruct_IMPL`);
    // never forward `0x0002` to 580 GSP-RM (which rejects it on Ada/Blackwell/Ampere firmware).
    // Recording host-side regardless of `g.disp_instmem_pa` ensures `set_disp_channel_pushbuf`
    // (`0x2080_0a58`) always resolves `hObjectBuffer` on Blackwell CA (`0xca7d`/`0xca7e`) even
    // when display instance memory hash binding is unused.
    let _ = (g, h_subdevice);
    if !has_modeset_ctx_capacity(gpu_id, h_client, h_ctxdma) {
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    let mut has_mem = has_modeset_mem(gpu_id, h_client, h_memory);
    if !has_mem {
        let mut info = crate::modeset_ffi::NvRsModesetVramAlloc::default();
        if unsafe { crate::rmapi_node::query_modeset_rm_mem(h_client, h_memory, &mut info) } == 0
            && info.size != 0
        {
            if !record_modeset_mem(
                gpu_id,
                h_client,
                h_device,
                h_memory,
                true,
                info.vram_offset,
                info.size,
                u32::from(info.pte_kind),
            ) {
                return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
            }
            has_mem = true;
        }
    }
    if !has_mem {
        return nv_rs_core::rmapi::status::INVALID_OBJECT_HANDLE.0;
    }
    if !record_modeset_ctx(
        gpu_id,
        h_client,
        h_device,
        h_ctxdma,
        h_memory,
        flags,
        offset,
        limit,
    ) {
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    0
}

/// Binds an allocated `NV01_CONTEXT_DMA` (`h_ctxdma`) to display channel `h_channel` on GSP-RM
/// matching 580.178.04 `RmDeprecatedBindContextDma` (`GSP_RM_CONTROL`
/// `NV0002_CTRL_CMD_BIND_CONTEXTDMA` = `0x0002_0102`, 4-byte `hChannel` payload).
///
/// Caller holds `nv_rs_rmapi_lock`. Returns `0` (`NV_OK`) on success or `0x56`
/// (`NV_ERR_NOT_SUPPORTED`) when `gpu_id` does not have an active GSP-RM session.
#[inline(never)]
pub(crate) fn modeset_gsp_bind_ctxdma(
    gpu_id: u32,
    h_client: u32,
    h_channel: u32,
    h_ctxdma: u32,
) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || h_channel == 0 || h_ctxdma == 0 {
        return ST_INVALID_ARGUMENT;
    }
    if g.disp_instmem_pa != 0 {
        if let Some(res) = lookup_modeset_ctxdma(gpu_id, h_client, h_ctxdma) {
            let (is_vidmem, phys_addr, limit, pte_kind, ctxdma_flags) = match res {
                Ok(v) => v,
                Err(st) => return st,
            };
            if let Some(m) = find(h_client, h_channel) {
                let inst = unsafe { crate::rmapi_node::lookup_class_instance(h_client, h_channel) };
                use nv_rs_core::gpu::display::display_channels::{
                    nvdisp_v0300_channel_num, DispChannelClass,
                };
                if let Ok(dc) = DispChannelClass::from_rm_class(m.class) {
                    if let Ok(chn_num) = nvdisp_v0300_channel_num(dc, inst, 0xff, 0xffff_ffff) {
                        if (phys_addr & 0xfff) != 0 {
                            return 0x37;
                        }
                        let kind_mode = (ctxdma_flags >> 16) & 3;
                        if kind_mode == 3 {
                            return ST_INVALID_STATE;
                        }
                        let read_only = (ctxdma_flags & 3) == 1;
                        let target = if is_vidmem { 0x1u32 } else { 0x3u32 };
                        let block_linear = match kind_mode {
                            1 => true,
                            2 => false,
                            _ => is_vidmem && pte_kind != 0,
                        };
                        let st = disp_instmem_bind_raw(
                            g,
                            h_client,
                            h_ctxdma,
                            h_channel,
                            chn_num,
                            phys_addr,
                            limit,
                            target,
                            block_linear,
                            read_only,
                        );
                        if st == 0 {
                            disp_bind_track_mark(g.gpu_id, h_client);
                        }
                        return st;
                    }
                }
            }
        }
    }
    // Fallback for non-instmem channels.
    let p = scratch(4);
    wr(p, 0x00, h_channel);
    let r = g.rm_control(h_client, h_ctxdma, 0x0002_0102, p);
    trace(
        b"modeset gsp bind_ctxdma (client, ctxdma, chan, status)\0",
        h_client,
        h_ctxdma,
        h_channel,
        err(r),
    );
    status(r)
}

/// `gpuCreateRusdMemory_IMPL` for a GA10x GPU just booted: the RM API node's buffer for the GPU (made at the first
/// boot, kept across GSP-RM restarts), handed to GSP-RM (`gpuRusdInitPhysical_KERNEL`, 0x2080_0afe with the page's
/// DMA address, `memdescGetPhysAddr(AT_GPU)`), then the initial poll request. Failures are logged and leave the GPU
/// without RUSD data, as the stock init path ignores them. Under GSP-RM 580 the buffer is a shadow one
/// (`rusd::SHADOW_PAGES`): GSP-RM gets the address `rusd::SHADOW_GSP_OFFSET` bytes in and writes the 580 layout
/// there (`_gpushareddataInitGsp` and `_gpushareddataInitPollingFrequency` of 580.178.04, the same two controls).
#[inline(never)]
pub(crate) fn rusd_link(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    g: &mut Ga10xGpu,
) {
    if g.rusd_linked {
        return;
    }
    let gpu = g.gpu_id;
    let shadow = !g.gmc();
    let b = match node.rusd_buffer(os, gpu, g.mem.info.is_tesla, shadow) {
        Ok(b) => b,
        Err(st) => {
            trace(b"RUSD buffer not made (status)\0", st.0, 0, 0, 0);
            return;
        }
    };
    let mut dma = 0u64;
    if unsafe { nv_rs_rmapi_os_page_dma(gpu, b.pages, 0, &mut dma) } != 0 || dma == 0 {
        trace(b"RUSD buffer has no DMA address\0", 0, 0, 0, 0);
        return;
    }
    // a byte offset, not page 1: on a 64 KiB-page kernel page 1 is not where `rusd::refresh_shadow` reads
    if shadow {
        dma = rusd::shadow_gsp_dma(dma);
    }
    let mut p = rusd::init_params(true, dma);
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    let r = g.rm_control(c, s, rusd::cmd_init_user_shared_data(), &mut p);
    g.rusd_linked = r == Ok(0);
    crate::ga10x_gsp::note(
        g.pci,
        b"RUSD buffer linked (DMA address, status, default poll interval ms, 620 shadow)\0",
        dma,
        u64::from(err(r)),
        u64::from(b.default_interval_ms),
        u64::from(shadow),
    );
    // a GSP-RM without the buffer gets no poll requests (nothing would be written for them); the buffer stays
    // reserved and the next boot links it again (rusd_linked stays false)
    if !g.rusd_linked {
        return;
    }
    // through `g`, which this path already holds: a lookup (`rusd_send`) would make a second `&mut` to it. GSP-RM
    // 580 is told the interval once, in this first request (`_gpushareddataInitPollingFrequency`)
    let mut first = true;
    let _ = node.classes.rusd.link(gpu, |_, req| {
        let with_interval = core::mem::take(&mut first) || !shadow;
        rusd_send_on(g, req, with_interval)
    });
    rusd_refresh_gpu(node, gpu);
}

/// The SET_DATA_POLL RPC of `rmapi::rusd` (`_gpushareddataSendDataPollRpc`) on GSP-RM's internal subdevice.
fn rusd_send(gpu: u32, req: rusd::PollRequest) -> nv_rs_abi::NvStatus {
    let Some(g) = ga10x::get(gpu) else {
        return nv_rs_abi::NvStatus(ST_INVALID_STATE);
    };
    let with_interval = g.gmc();
    rusd_send_on(g, req, with_interval)
}

/// [`rusd_send`] on a GPU the caller already holds. Without `with_interval` the request carries `pollFrequencyMs`
/// 0, as 580.178.04's `_gpushareddataSendDataPollRpc` sends every request after the first.
fn rusd_send_on(
    g: &mut Ga10xGpu,
    req: rusd::PollRequest,
    with_interval: bool,
) -> nv_rs_abi::NvStatus {
    // a GSP-RM without the buffer (INIT refused, or not linked again yet) gets no poll requests: refused, so the
    // table's confirmed state stays as it was and the next `rusd_link` sends the objects' aggregate
    if !g.rusd_linked {
        return nv_rs_abi::NvStatus(ST_INVALID_STATE);
    }
    let sent = rusd::PollRequest {
        mask: req.mask,
        interval_ms: if with_interval { req.interval_ms } else { 0 },
    };
    let mut p = rusd::set_data_poll_params(sent);
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    let r = g.rm_control(c, s, rusd::cmd_set_data_poll(), &mut p);
    trace(
        b"RUSD SET_DATA_POLL (mask lo, mask hi, interval ms, status)\0",
        sent.mask as u32,
        (sent.mask >> 32) as u32,
        sent.interval_ms,
        err(r),
    );
    match r {
        Ok(st) => nv_rs_abi::NvStatus(st),
        // the transport failed: GSP-RM may have applied the request without our seeing its answer
        Err(_) => rusd::UNCONFIRMED,
    }
}

/// The poll update of `0xde` objects freed since the last call (their destructors' `_handlePollMaskHelper`).
pub(crate) fn rusd_reconcile(node: &mut Node) {
    if node.classes.rusd.needs_reconcile() {
        node.classes.rusd.reconcile(rusd_send);
    }
}

/// `0xde0001` / `0xde0002` on a `0xde` object that maps a GPU's buffer, with the size and rights checks of every
/// control (`validate`); `None` for any other object (nvdriver's server answers).
fn rusd_control(
    node: &mut Node,
    owner: u64,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<u32> {
    let gpu = node.classes.rusd.object_gpu(client, object)?;
    if find_root(gpu, client).is_none_or(|r| r.owner != owner) {
        return None;
    }
    if let Err(st) = validate(cmd, params.len(), owner == KERNEL_MODESET_OWNER, false) {
        return Some(st);
    }
    let st = if cmd == rusd::CMD_REQUEST_DATA_POLL {
        node.classes
            .rusd
            .request_data_poll(client, object, rd64(params, 0), rusd_send)
    } else {
        node.classes
            .rusd
            .request_poll_interval(client, object, rd(params, 0), rusd_send)
    };
    trace(
        b"RUSD control (object, command, argument, status)\0",
        object,
        cmd,
        rd(params, 0),
        st.0,
    );
    rusd_refresh_gpu(node, gpu);
    Some(st.0)
}

/// The shadow buffer of `gpu`, if any, brought up to date with what GSP-RM 580 wrote (`rusd::refresh_shadow`).
fn rusd_refresh_gpu(node: &mut Node, gpu: u32) {
    let Some(b) = node.classes.rusd.buffer(gpu).filter(|b| b.shadow) else {
        return;
    };
    let base = unsafe { nv_rs_rmapi_os_kernel_address(b.pages) } as usize;
    if base == 0 {
        return;
    }
    let mut io = ShadowPages(base);
    let n = rusd::refresh_shadow(&mut io);
    if n != 0 {
        // what the power and thermal readers see: the shadow's avgPowerUsage, instPowerUsage, powerPolicyStatus and
        // temperatures[GPU] timestamps after the copy
        let ts = |offset| rusd::ShadowIo::load(&io, offset) as u32;
        trace(
            b"RUSD shadow refresh (gpu, blocks copied, gpu temp ts lo, power policy ts lo)\0",
            gpu,
            n,
            ts(2312),
            ts(2520),
        );
        trace(
            b"RUSD shadow refresh (gpu, avg power ts lo, inst power ts lo)\0",
            gpu,
            ts(2472),
            ts(2496),
            0,
        );
    }
}

/// The shortest poll interval (ms) of the shadows some `0xde` object maps; 0 for none.
fn rusd_shadow_interval(node: &Node) -> u32 {
    node.classes
        .rusd
        .mapped_shadows()
        .map(|b| b.interval_ms.max(1))
        .min()
        .unwrap_or(0)
}

/// [`rusd_refresh_gpu`] for every shadow some `0xde` object maps; returns when to call it again (ms), 0 when no
/// shadow is mapped. The caller holds the RM API node's lock.
pub(crate) fn rusd_refresh(node: &mut Node) -> u32 {
    let mut i = 0;
    loop {
        let Some(b) = node.classes.rusd.mapped_shadows().nth(i) else {
            break;
        };
        rusd_refresh_gpu(node, b.gpu);
        i += 1;
    }
    rusd_shadow_interval(node)
}

/// A shadow buffer's kernel mapping (`rusd::SHADOW_PAGES` pages of one coherent DMA range, `alloc_shared_data`).
struct ShadowPages(usize);

const SHADOW_BYTES: usize = rusd::SHADOW_PAGES as usize * 0x1000;

impl rusd::ShadowIo for ShadowPages {
    fn load(&self, offset: usize) -> u64 {
        if offset > SHADOW_BYTES - 8 || offset % 8 != 0 {
            return 0;
        }
        // SAFETY: an aligned word of the buffer's kernel mapping, which lives while the buffer is in the table (the
        // caller holds the RM API node's lock); GSP-RM writes the source concurrently, hence volatile
        unsafe { core::ptr::read_volatile((self.0 + offset) as *const u64) }
    }
    fn store(&mut self, offset: usize, value: u64) {
        if offset > SHADOW_BYTES - 8 || offset % 8 != 0 {
            return;
        }
        // SAFETY: as for `load`; userspace reads the shadow concurrently, hence volatile
        unsafe { core::ptr::write_volatile((self.0 + offset) as *mut u64, value) }
    }
}

/// Turns a `rm_control_with_copyback` result into an RM status only when a `status == 0`
/// reply actually copied back the full parameter buffer; a short copyback returns
/// `ST_INVALID_STATE` so callers never decode stale/zeroed request bytes.
fn require_copyback(r: Result<(u32, bool), i32>) -> Result<u32, i32> {
    match r {
        Ok((0, true)) => Ok(0),
        Ok((0, false)) => Ok(ST_INVALID_STATE),
        Ok((st, _)) => Ok(st),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga10x_gsp::{ENODEV, ETIMEDOUT};
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};

    #[test]
    fn mapper_rejects_reused_operands_and_notifies_without_another_submit() {
        use nv_rs_core::rmapi::{
            server::{Alloc, Caller, NoObjects},
            status,
        };

        let client = 1;
        let mut node = Node::new();
        let caller = Caller {
            owner: 1,
            pid: 0,
            admin: false,
            gpu_access: 0,
            pinned: false,
        };
        let mut alloc = Alloc {
            root: client,
            parent: 0,
            new: client,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(
            node.server
                .alloc(&caller, &mut alloc, false, &mut [], &mut NoObjects),
            status::OK
        );

        let idx = 0;
        for (op_type, operand) in [(1, 2), (1, 3), (2, 2), (3, 4), (4, 4)] {
            let (mut h_virt, mut h_phys, mut h_semsurf) = (2, 3, 4);
            for (handle, class) in [
                (&mut h_virt, 0x70),
                (&mut h_phys, 0x3e),
                (&mut h_semsurf, 0xda),
            ] {
                node.server
                    .alloc_internal_resource(client, client, handle, class)
                    .unwrap();
            }
            let mm = MemMapper {
                client,
                h_semsurf,
                semsurf_instance: node.server.resource_instance_id(client, h_semsurf).unwrap(),
                queue: MemMapperQueue::with_max_size(2),
                notification: MemMapperNotification {
                    handle: 5,
                    instance: 9,
                    offset: 8,
                },
                ..EMPTY_MEM_MAPPER
            };
            mem_mapper_set(idx, mm);
            let mut op = MemMapperNode {
                op_type,
                h_virt: if op_type <= 2 { h_virt } else { 0 },
                h_phys,
                ..MemMapperNode::EMPTY
            };
            let memory_object = |handle| nv_rs_core::rmapi::memory::Object {
                client,
                handle,
                gpu: 0,
                size: 0x1000,
                backing: Backing::Virtual {
                    space: 0,
                    range: None,
                    pte_kind: 0,
                    page_size: 0x1000,
                    sparse: false,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            };
            if op_type <= 2 {
                node.classes.memory.insert(memory_object(h_virt)).unwrap();
                node.classes.memory.insert(memory_object(h_phys)).unwrap();
                node.classes.stamp_mem_mapper_op(client, h_semsurf, &mut op);
            }
            assert!(mm_push(idx, op));
            assert!(mm_push(
                idx,
                MemMapperNode {
                    op_type: 4,
                    ..MemMapperNode::EMPTY
                }
            ));

            let mut remaining = MAX_MM_OPS_PER_DRAIN;
            assert!(drain_mem_mapper(idx, &mut remaining, |op| {
                verify_mem_mapper_op(&node, mm, op)?;
                Err(ST_BUSY_RETRY)
            }));
            assert!(!mem_mappers()[idx].notification_pending);
            assert!(node.server.free_object(client, operand, &mut NoObjects));
            let mut reused = operand;
            let class = [0x70, 0x3e, 0xda][(operand - 2) as usize];
            node.server
                .alloc_internal_resource(client, client, &mut reused, class)
                .unwrap();
            assert_eq!(reused, operand);
            let expected = if op_type <= 2 {
                node.classes.memory.remove(client, operand).unwrap();
                node.classes.memory.insert(memory_object(operand)).unwrap();
                status::OBJECT_NOT_FOUND
            } else {
                status::INVALID_OBJECT_HANDLE
            };
            let mut replayed = 0;
            assert!(!drain_mem_mapper(idx, &mut remaining, |op| {
                replayed += 1;
                assert_eq!(op.op_type, op_type);
                verify_mem_mapper_op(&node, mm, op)?;
                panic!("replayed an operation after its operand was replaced");
            }));
            assert_eq!(replayed, 1);

            let mm = &mut mem_mappers()[idx];
            let mut notifier = [0u8; 16];
            mm.publish_failure(|_, _| ST_BUSY_RETRY);
            assert!(mm.notification_pending);
            mm.publish_failure(|notification, status| {
                assert_eq!((notification.handle, notification.instance), (5, 9));
                let offset = notification.offset as usize;
                notifier[offset..offset + 4].copy_from_slice(&status.to_le_bytes());
                0
            });
            mm.publish_failure(|_, _| panic!("published the same failure twice"));
            assert_eq!(&notifier[8..12], &expected.0.to_le_bytes());
            assert_eq!(mm.queue.failed_status, expected.0);
            assert_eq!(mm.queue.q_len, 0);
            if op_type <= 2 {
                node.classes.memory.remove(client, h_virt).unwrap();
                node.classes.memory.remove(client, h_phys).unwrap();
            }
            for handle in [h_virt, h_phys, h_semsurf] {
                assert!(node.server.free_object(client, handle, &mut NoObjects));
            }
        }
        mem_mappers()[idx].queue = MemMapperQueue::with_max_size(MAX_MM_OPS_PER_DRAIN as u32 + 1);
        for n in 0..=MAX_MM_OPS_PER_DRAIN {
            assert!(mm_push(
                idx,
                MemMapperNode {
                    op_type: 4,
                    virt_off: n as u64,
                    ..MemMapperNode::EMPTY
                }
            ));
        }
        let mut remaining = MAX_MM_OPS_PER_DRAIN;
        let mut executed = 0;
        assert!(drain_mem_mapper(idx, &mut remaining, |op| {
            assert_eq!(op.virt_off, executed);
            executed += 1;
            Ok(true)
        }));
        assert_eq!(executed, MAX_MM_OPS_PER_DRAIN as u64);
        assert_eq!(remaining, 0);
        assert_eq!(mem_mappers()[idx].queue.q_len, 1);

        remaining = MAX_MM_OPS_PER_DRAIN;
        assert!(!drain_mem_mapper(idx, &mut remaining, |op| {
            assert_eq!(op.virt_off, executed);
            Ok(true)
        }));
        assert_eq!(remaining, MAX_MM_OPS_PER_DRAIN - 1);
        assert_eq!(*mm_pending_count(), 0);
        mem_mapper_clear(idx);
    }

    #[test]
    fn require_copyback_rejects_short_zero_status_reply() {
        assert_eq!(require_copyback(Ok((0, true))), Ok(0));
        assert_eq!(require_copyback(Ok((0, false))), Ok(ST_INVALID_STATE));
        assert_eq!(
            require_copyback(Ok((ST_INVALID_ARGUMENT, false))),
            Ok(ST_INVALID_ARGUMENT)
        );
        assert_eq!(
            require_copyback(Ok((ST_NOT_SUPPORTED, true))),
            Ok(ST_NOT_SUPPORTED)
        );
        assert_eq!(require_copyback(Err(ETIMEDOUT)), Err(ETIMEDOUT));
    }

    #[test]
    fn dispatch_scheduling_enodev_respects_publication() {
        use nv_rs_core::rmapi::channel::{NoEngine, CMD_SET_TIMESLICE, ENGINE_GR0};
        use nv_rs_core::rmapi::gpu::CMD_GR_SET_CTXSW_PREEMPTION_MODE;

        let gpu = 1;
        let client = 2;
        let tsg = 3;
        let subdevice = 4;
        let channel = 5;
        let owner = 1;

        let mut preempt_params = [0; 32];
        wr(&mut preempt_params, 0, 3);
        wr(&mut preempt_params, 4, channel);
        for (cmd, object, class, params) in [
            (CMD_SET_TIMESLICE, tsg, 0xa06c, &8000u64.to_le_bytes()[..]),
            (
                CMD_GR_SET_CTXSW_PREEMPTION_MODE,
                subdevice,
                0x2080,
                &preempt_params[..],
            ),
        ] {
            for published in [false, true] {
                let mut node = Node::new();
                let policy = node
                    .gpu_nice
                    .register_tsg(
                        6, 7, 1000, b"worker", false, 0, gpu, client, tsg, subdevice, ENGINE_GR0,
                    )
                    .unwrap();
                node.gpu_nice
                    .attach_gr_object(client, tsg, channel, false)
                    .unwrap();
                node.gpu_nice.mark_tsg_channels_preempt_synced(
                    client,
                    tsg,
                    policy.gfx_preempt_mode,
                    policy.compute_preempt_mode,
                );
                node.gpu_nice.confirm_tsg_applied(client, tsg, policy);
                assert!(node.gpu_nice.pop_next_sync().is_none());

                let mut top = [0; 32];
                wr(&mut top, 0, client);
                wr(&mut top, 4, object);
                wr(&mut top, 8, cmd);
                wr(&mut top, 24, params.len() as u32);
                wr(&mut top, 28, ST_BUSY_RETRY);
                let mut params = params.to_vec();
                let result = crate::ga10x_gsp::with_test_enodev_transport(published, |gsp| {
                    ga10x::with_test_control_gpu(gpu, gsp, || {
                        assert!(add(Mirror {
                            gpu,
                            owner,
                            client,
                            object: client,
                            ..EMPTY
                        }));
                        assert!(add(Mirror {
                            gpu,
                            owner,
                            client,
                            parent: client,
                            object,
                            class,
                            ..EMPTY
                        }));
                        let result = pre(
                            &mut node,
                            &mut NoEngine,
                            owner,
                            true,
                            0x2a,
                            &mut top,
                            &mut params,
                            &mut [],
                        );
                        drop_client(gpu, client);
                        result
                    })
                });

                let state = node
                    .gpu_nice
                    .channel_preempt_state(client, channel)
                    .unwrap();
                let sync = node.gpu_nice.pop_next_sync();
                if !published {
                    assert_eq!(result, None, "{cmd:#x}");
                    assert_eq!(rd(&top, 28), ST_BUSY_RETRY, "{cmd:#x}");
                    assert!(sync.is_none());
                    assert!(
                        !state.gfx_unknown && !state.compute_unknown && !state.preempt_needs_sync
                    );
                    continue;
                }

                assert_eq!(result, Some(0), "{cmd:#x}");
                assert_eq!(rd(&top, 28), ST_INVALID_STATE, "{cmd:#x}");
                let sync = sync.unwrap();
                assert_eq!((sync.client, sync.handle), (client, tsg));
                if cmd == CMD_SET_TIMESLICE {
                    assert!(sync.sched_now);
                    assert_eq!(sync.prev_applied_policy, None);
                } else {
                    assert!(state.gfx_unknown && state.compute_unknown && state.preempt_needs_sync);
                    assert!(sync.channel_preempt_now);
                }
            }
        }
    }

    #[test]
    fn direct_scheduling_status_maps_staged_replies() {
        assert_eq!(
            direct_sched_status(Err((ENODEV, true))),
            Some(ST_INVALID_STATE)
        );
        assert_eq!(direct_sched_status(Err((ENODEV, false))), None);
        assert_eq!(direct_sched_status(Ok(ST_NOT_SUPPORTED)), None);
        assert_eq!(direct_sched_status(Ok(ST_TIMEOUT)), Some(ST_TIMEOUT));
        assert_eq!(direct_sched_status(Ok(0)), Some(0));
    }

    #[test]
    fn staged_error_distinguishes_stopped_transport_from_post_publish_enodev() {
        // Pre-publication ENODEV (transport already stopped) -> confirmed rejection.
        assert!(!is_ga10x_ambiguous_staged(Err((ENODEV, false))));
        assert_eq!(
            classify_ga10x_interleave_result(Err((ENODEV, false))),
            (SchedSyncOutcome::UnchangedFailed, false)
        );
        assert_eq!(
            classify_ga10x_preempt_result(Err((ENODEV, false))),
            (PreemptSyncOutcome::Rejected, false)
        );

        // Post-publication ENODEV (e.g. drop_message stopped transport in wait()) -> potentially applied.
        assert!(is_ga10x_ambiguous_staged(Err((ENODEV, true))));
        assert_eq!(
            classify_ga10x_interleave_result(Err((ENODEV, true))),
            (SchedSyncOutcome::PartialUnknown, false)
        );
        assert_eq!(
            classify_ga10x_preempt_result(Err((ENODEV, true))),
            (PreemptSyncOutcome::AmbiguousTimeout, true)
        );

        // Timeout (0x65 or post-publish ETIMEDOUT) -> ambiguous + timed_out = true.
        assert!(is_ga10x_ambiguous_staged(Ok(0x65)));
        assert_eq!(
            classify_ga10x_interleave_result(Err((ETIMEDOUT, true))),
            (SchedSyncOutcome::PartialUnknown, true)
        );
    }

    #[test]
    fn interleave_staged_error_status_preserves_620_timeouts() {
        for reply in [Ok(ST_TIMEOUT), Err((ETIMEDOUT, true)), Err((ETIMEDOUT, false))] {
            assert_eq!(interleave_staged_error_status(true, reply), ST_NOT_SUPPORTED);
            assert_eq!(interleave_staged_error_status(false, reply), ST_TIMEOUT);
        }
        assert_eq!(
            interleave_staged_error_status(true, Err((ENODEV, true))),
            ST_NOT_SUPPORTED
        );
        assert_eq!(
            interleave_staged_error_status(false, Err((ENODEV, true))),
            ST_INVALID_STATE
        );
        assert_eq!(
            interleave_staged_error_status(false, Ok(ST_INVALID_ARGUMENT)),
            ST_INVALID_ARGUMENT
        );
    }

    #[test]
    fn route_caches_key_isolate_and_purge_per_gpu() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        purge_route_caches_gpu(0xb00);
        purge_route_caches_gpu(0xc00);

        // Descendant engine cache: keyed by (gpu, class, parent_engine, alloc_key), ignores 0x9072.
        let k_empty = descendant_alloc_key(0xc7b5, &[]);
        let mut v1 = [0u8; 8];
        wr(&mut v1, 0, 1);
        wr(&mut v1, 4, 11);
        let k_ce2 = descendant_alloc_key(0xc7b5, &v1);
        assert_ne!(k_empty, k_ce2);
        assert_eq!(descendant_alloc_key(0xc9c0, &v1), 0);

        descendant_engine_cache_put(0xb00, 0xc7b5, 1, k_empty, 11);
        descendant_engine_cache_put(0xb00, 0xc7b5, 1, k_ce2, 12);
        descendant_engine_cache_put(0xb00, 0x9072, 1, 0, 99);
        assert_eq!(descendant_engine_cache_get(0xb00, 0xc7b5, 1, k_empty), 11);
        assert_eq!(descendant_engine_cache_get(0xb00, 0xc7b5, 1, k_ce2), 12);
        assert_eq!(descendant_engine_cache_get(0xc00, 0xc7b5, 1, k_empty), 0);
        assert_eq!(descendant_engine_cache_get(0xb00, 0x9072, 1, 0), 0);

        // Skyline cache (688 B): per-GPU and exact length match.
        let mut sky = [0u8; 688];
        wr(&mut sky, 0, 4);
        wr(&mut sky, 684, 0xdead_beef);
        skyline_cache_put(0xb00, &sky);
        let mut sky_out = [0u8; 688];
        assert!(skyline_cache_get(0xb00, &mut sky_out));
        assert_eq!(rd(&sky_out, 0), 4);
        assert_eq!(rd(&sky_out, 684), 0xdead_beef);
        let mut sky_wrong_len = [0u8; 400];
        assert!(!skyline_cache_get(0xb00, &mut sky_wrong_len));
        assert!(!skyline_cache_get(0xc00, &mut sky_out));

        purge_route_caches_gpu(0xb00);
        assert_eq!(descendant_engine_cache_get(0xb00, 0xc7b5, 1, k_empty), 0);
        assert!(!skyline_cache_get(0xb00, &mut sky_out));
    }

    #[test]
    fn host_watchdog_controls_match_expected_commands() {
        for cmd in [
            0x2080_2205,
            0x2080_2209,
            0x2080_220a,
            0x2080_220b,
            0x2080_220c,
            0x2080_2210,
        ] {
            assert!(is_host_watchdog_control(cmd), "{cmd:#x}");
        }
        for cmd in [0x2080_2204, 0x2080_2206, 0x2080_2208, 0x2080_220d, 0x2080_0130] {
            assert!(!is_host_watchdog_control(cmd), "{cmd:#x}");
        }
    }

    #[test]
    fn cuda_limit_reconcile_distinguishes_rejected_vs_ambiguous() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 0xd00;
        let owner = 0x7777;
        let client = 0xc1d0_0001;
        let dev = 0xd1d0_0001;
        drop_client(gpu, client);
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            object: client,
            class: CLASS_ROOT,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: client,
            object: dev,
            class: 0x80,
            cuda_limit_refcnt: 2,
            ..EMPTY
        }));
        let slot = find_slot(client, dev).expect("device mirror present");

        // Definite rejection (copyback=false, status != 0x65) rolls back refcnt without desyncing.
        reconcile_cuda_limit(Some((slot, 1)), Ok((0x1f, false)));
        assert_eq!(table()[slot].cuda_limit_refcnt, 1);
        assert!(!table()[slot].cuda_limit_desynced);

        // Post-publish transport failure / timeout (`copyback=true` or `0x65`) latches desynced.
        table()[slot].cuda_limit_refcnt = 2;
        reconcile_cuda_limit(Some((slot, 1)), Err((-5, true)));
        assert_eq!(table()[slot].cuda_limit_refcnt, 2);
        assert!(table()[slot].cuda_limit_desynced);

        table()[slot].cuda_limit_desynced = false;
        reconcile_cuda_limit(Some((slot, 1)), Ok((0x65, false)));
        assert!(table()[slot].cuda_limit_desynced);

        drop_client(gpu, client);
    }

    #[test]
    fn cuda_limit_native_fallback_syncs_mirror_on_success_and_keeps_rollback_on_failure() {
        use nv_rs_core::rmapi::channel::NoEngine;
        use nv_rs_core::rmapi::client::UserWrites;
        use nv_rs_core::rmapi::memory::NoOs;
        use nv_rs_core::rmapi::node::Call;
        use nv_rs_core::rmapi::server::Caller;
        use nv_rs_core::rmapi::status;
        use nv_rs_core::rmapi::system::Gpu;

        let gpu = 1u32;
        let owner = 0x7788u64;
        let client = 0xc1d0_0099u32;
        let dev = 0x0080_0099u32;

        let mut node = Node::new();
        node.gpus
            .add(Gpu {
                card: nv_rs_abi::CardInfo {
                    valid: 0,
                    pci_info: nv_rs_abi::PciInfo {
                        domain: 0,
                        bus: 0x65,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2204,
                    },
                    gpu_id: gpu,
                    interrupt_line: 0xd3,
                    reg_address: 0xa900_0000,
                    reg_size: 0x100_0000,
                    fb_address: 0x3870_0000_0000,
                    fb_size: 0x4_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(nv_rs_core::rmapi::gpu::GpuFacts::new(
                    0x1720_00a1,
                    0x2204_10de,
                    0,
                    0xa1,
                )),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(0).unwrap();

        // Allocate client + device natively in `node` so native `0x0080_1909` fallback executes.
        let caller = Caller {
            owner,
            pid: 100,
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut writes = UserWrites::default();
        let mut root_top = [0u8; 0x30];
        wr(&mut root_top, 0, client);
        wr(&mut root_top, 8, client);
        wr(&mut root_top, 12, 0x0041);
        assert_eq!(
            node.execute_full(
                &mut NoOs,
                &mut NoEngine,
                &Call {
                    caller,
                    escape: 0x2b,
                    control_node: true,
                },
                &mut root_top,
                &mut [],
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(rd(&root_top, 40), status::OK.0);

        let mut dev_top = [0u8; 0x30];
        wr(&mut dev_top, 0, client);
        wr(&mut dev_top, 4, client);
        wr(&mut dev_top, 8, dev);
        wr(&mut dev_top, 12, 0x0080);
        wr(&mut dev_top, 16, 0x1000);
        wr(&mut dev_top, 24, 56);
        let mut dev_params = [0u8; 56];
        assert_eq!(
            node.execute_full(
                &mut NoOs,
                &mut NoEngine,
                &Call {
                    caller,
                    escape: 0x2b,
                    control_node: true,
                },
                &mut dev_top,
                &mut dev_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(rd(&dev_top, 40), status::OK.0);

        let result = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                drop_client(gpu, client);
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    object: client,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: client,
                    object: dev,
                    class: 0x80,
                    ..EMPTY
                }));

                let slot = find_slot(client, dev).expect("device mirror present");
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);

                // 1) Failed native fallback (`value != 0` / `st != 0`) keeps rollback at 0.
                let mut fail_top = [0u8; 32];
                wr(&mut fail_top, 0, client);
                wr(&mut fail_top, 4, dev);
                wr(&mut fail_top, 8, 0x0080_1909);
                wr(&mut fail_top, 16, 0x1000);
                wr(&mut fail_top, 24, 1);
                wr(&mut fail_top, 28, status::INVALID_REQUEST.0);
                let mut fail_params = [1u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut fail_top,
                        &mut fail_params,
                        &mut [],
                    ),
                    None
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x2a,
                    &mut fail_top,
                    &mut fail_params,
                    owner,
                    0,
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);

                // 2) Successful native fallback on enable (`0 -> 1`) syncs Mirror::cuda_limit_refcnt to 1.
                let mut en_top = [0u8; 32];
                wr(&mut en_top, 0, client);
                wr(&mut en_top, 4, dev);
                wr(&mut en_top, 8, 0x0080_1909);
                wr(&mut en_top, 16, 0x1000);
                wr(&mut en_top, 24, 1);
                let mut en_params = [1u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut en_top,
                        &mut en_params,
                        &mut [],
                    ),
                    None
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);
                let val = node.execute_full(
                    &mut NoOs,
                    &mut NoEngine,
                    &Call {
                        caller,
                        escape: 0x2a,
                        control_node: true,
                    },
                    &mut en_top,
                    &mut en_params,
                    &mut [],
                    &mut writes,
                );
                assert_eq!(val, 0);
                assert_eq!(rd(&en_top, 28), status::OK.0);
                assert_eq!(node.gpus.facts_mut(gpu).unwrap().props.cuda_limit_refs, 1);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x2a,
                    &mut en_top,
                    &mut en_params,
                    owner,
                    val,
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 1);

                // 3) Balanced disable (`1 -> 0`) succeeds via native fallback and returns refcnt to 0.
                let mut dis_top = [0u8; 32];
                wr(&mut dis_top, 0, client);
                wr(&mut dis_top, 4, dev);
                wr(&mut dis_top, 8, 0x0080_1909);
                wr(&mut dis_top, 16, 0x1000);
                wr(&mut dis_top, 24, 1);
                let mut dis_params = [0u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut dis_top,
                        &mut dis_params,
                        &mut [],
                    ),
                    None
                );
                let val = node.execute_full(
                    &mut NoOs,
                    &mut NoEngine,
                    &Call {
                        caller,
                        escape: 0x2a,
                        control_node: true,
                    },
                    &mut dis_top,
                    &mut dis_params,
                    &mut [],
                    &mut writes,
                );
                assert_eq!(val, 0);
                assert_eq!(rd(&dis_top, 28), status::OK.0);
                assert_eq!(node.gpus.facts_mut(gpu).unwrap().props.cuda_limit_refs, 0);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x2a,
                    &mut dis_top,
                    &mut dis_params,
                    owner,
                    val,
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);

                // 4) Extra disable from count 0 is rejected with INVALID_REQUEST.
                let mut extra_top = [0u8; 32];
                wr(&mut extra_top, 0, client);
                wr(&mut extra_top, 4, dev);
                wr(&mut extra_top, 8, 0x0080_1909);
                wr(&mut extra_top, 16, 0x1000);
                wr(&mut extra_top, 24, 1);
                let mut extra_params = [0u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut extra_top,
                        &mut extra_params,
                        &mut [],
                    ),
                    Some(0)
                );
                assert_eq!(rd(&extra_top, 28), status::INVALID_REQUEST.0);

                drop_client(gpu, client);
            })
        });
        let _ = result;
    }

    #[test]
    fn info_v2_skips_host_fast_path_for_device_class() {
        let mut v2 = [0u8; 12];
        wr(&mut v2, 0, 1);
        wr(&mut v2, 4, 0x3d);

        let result = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(1, gsp, || {
                let g = ga10x::get(1).expect("test gpu");
                // Device class (0x0080) must NOT hit the 0x2080_0102 host fast-path;
                // it falls through to GSP-RM transport (ENODEV -> Err(-19)).
                assert_eq!(info_v2(g, 0x0080, 1, 2, 0x2080_0102, &mut v2), Err(-19));
                assert_eq!(rd(&v2, 8), 0);

                // Subdevice class (0x2080) resolves index 0x3d on the host without RPC.
                assert_eq!(info_v2(g, 0x2080, 1, 2, 0x2080_0102, &mut v2), Ok(0));
                assert_eq!(rd(&v2, 8), 1);
            })
        });
        let _ = result;
    }

    #[test]
    fn failed_record_rollback_preserves_chan_and_blocks_duplicate_retry() {
        let gpu = 0x0007_0003u32;
        let client = 0xc1e0_0003u32;
        let parent = 0xa06c_0003u32;
        let handle = 0xc56f_0003u32;

        // Fill the mirror table so `record()` hits `add() == false` and must roll back.
        let mut filled = Vec::new();
        for i in 0..MAX_MIRRORS {
            let obj = 0x7000_0000u32 + (i as u32);
            if add(Mirror {
                gpu,
                owner: 100 + (i as u64 & 1),
                client,
                parent: client,
                object: obj,
                class: 0x0080,
                ..EMPTY
            }) {
                filled.push(i);
            }
        }
        assert!(!filled.is_empty());
        assert!(table().iter().all(|m| m.used));

        let (rec_res, retry_st, chan_records) =
            crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let g = ga10x::get(gpu).unwrap();
                    g.objs.test_seed_chan(0, client, parent, handle, 8);

                    let rec_res = record(
                        g,
                        Mirror {
                            gpu,
                            owner: 1,
                            client,
                            parent,
                            object: handle,
                            class: 0xc56f,
                            ..EMPTY
                        },
                    );
                    let mut user = [0u8; 0x170];
                    let retry_st = objs::channel_alloc(
                        g, client, parent, handle, 0xc56f, &mut user, 0x10_0000, 0, 0, 0, 0, false,
                        0, 0, 0, 0,
                    );
                    let chan_records = g.objs.test_count_chan(client, handle);
                    (rec_res, retry_st, chan_records)
                })
            });

        drop_client(gpu, client);
        assert_eq!(rec_res, Err(ST_NO_MEMORY));
        assert_eq!(retry_st, Ok(nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0));
        assert_eq!(chan_records, 1);
    }

    #[test]
    fn post_alloc_forwards_events_to_gsp_rm_as_client_rm() {
        use nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES as H;
        use nv_rs_core::rmapi::event::FLAG_CLIENT_RM;
        let gpu = 0x0007_0007u32;
        let client = 0xc1e0_0007u32;
        let compute = 0xc5c0_0007u32;
        let event = 0x0079_0007u32;
        assert!(add(Mirror {
            gpu,
            owner: 1,
            client,
            parent: client,
            object: compute,
            class: 0xc5c0,
            ..EMPTY
        }));
        // NV0005_ALLOC_PARAMETERS: hParentClient, hSrcResource, hClass, notifyIndex, data (OS event pointer).
        // TURING_COMPUTE_A notifier 1 is one of the SM-exception events libcuda waits on after a trap.
        let mut params = [0u8; 0x18];
        wr(&mut params, 0x08, 0x79);
        wr(&mut params, 0x0c, 1);
        wr(&mut params, 0x10, 0xdead_beef);
        let reply = [0u8; H];
        let mut node = Node::new();
        let (st, sent) = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::GSP_RM_ALLOC, &reply)],
            |gsp| {
                let st = ga10x::with_test_control_gpu(gpu, gsp, || {
                    post_alloc(&mut node, client, compute, event, 0x79, &mut params, 1)
                });
                (st, gsp.test_cmdq_payload(0, H + 0x18))
            },
        );
        drop_client(gpu, client);
        assert_eq!(st, Some(0));
        // GSP_RM_ALLOC (client, parent, object, class), then the event's parameters
        assert_eq!(
            [rd(&sent, 0), rd(&sent, 4), rd(&sent, 8), rd(&sent, 12)],
            [client, compute, event, 0x79]
        );
        // hSrcResource filled in, the OS-event pointer stays kernel-side, and GSP-RM is asked to post the event
        // back to the client RM (`EVENT_POST_EVENT`) as NVIDIA's GSP client does
        assert_eq!(rd(&sent, H + 4), compute);
        assert_eq!(rd(&sent, H + 0x10), 0);
        assert_eq!(rd(&sent, H + 0x0c), FLAG_CLIENT_RM | 1);
    }

    #[test]
    fn freed_event_and_client_drop_their_queued_gsp_posts() {
        use nv_rs_core::gpu::gsp_rpc::FREE_PAYLOAD_BYTES;
        let gpu = 0x0007_0008u32;
        let owner = 0x7778u64;
        let client = 0xc1e0_0008u32;
        let other = 0xc1e0_0009u32;
        let compute = 0xc5c0_0008u32;
        let event = 0x0079_0008u32;
        let event2 = 0x0079_0009u32;
        drop_client(gpu, client);
        for (parent, object, class) in [
            (0, client, CLASS_ROOT),
            (client, compute, 0xc5c0),
            (compute, event, 0x79),
        ] {
            assert!(add(Mirror {
                gpu,
                owner,
                client,
                parent,
                object,
                class,
                ..EMPTY
            }));
        }
        let free_reply = [0u8; FREE_PAYLOAD_BYTES];
        let mut node = Node::new();
        // `queued`: what the IRQ drain or an earlier RPC `wait()` read and gpu_events has not delivered yet
        let mut free_with_queued = |queued: &[(u32, u32)], free: &mut dyn FnMut(&mut Node)| {
            crate::ga10x_gsp::with_test_rm_replies(&[(fw::function::FREE, &free_reply)], |gsp| {
                for &(c, e) in queued {
                    gsp.test_post_event(c, e);
                }
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    free(&mut node);
                    let g = ga10x::get(gpu).unwrap();
                    let mut left = std::vec::Vec::new();
                    while let Some(pe) = g.take_gsp_posted_event() {
                        left.push((pe.client, pe.event));
                    }
                    left
                })
            })
        };
        let after_event_free = free_with_queued(
            &[
                (client, event),
                (other, event),
                (client, event2),
                (client, event),
            ],
            &mut |node| {
                assert_eq!(
                    rm_free_object(&mut node.gpu_nice, client, compute, event, true),
                    Some(Ok(0))
                );
            },
        );
        let after_client_free = free_with_queued(&after_event_free, &mut |node| {
            assert_eq!(free_client(&mut node.gpu_nice, client, owner), 0);
        });
        drop_client(gpu, client);
        // the freed event's posts go; another client's post for the same handle and the client's other event stay
        assert_eq!(after_event_free, [(other, event), (client, event2)]);
        // the freed client's posts go
        assert_eq!(after_client_free, [(other, event)]);
    }

    #[test]
    fn gsp_posts_wake_only_events_on_the_posting_gpu() {
        use nv_rs_core::rmapi::event::{Event, OsEvent, CLASS_OS_EVENT};
        unsafe extern "C" {
            fn nv_rs_test_fast_nonstall_clear_posts();
            fn nv_rs_test_fast_nonstall_posted_count(owner: u64) -> u32;
        }
        let gpu = 0x0007_000au32;
        let other_gpu = 0x0007_000bu32;
        let client = 0xc1e0_000au32;
        let stale = 0x0079_000au32;
        let live = 0x0079_000bu32;
        let (file_other, file_ours) = (0x7779u64, 0x777au64);
        let mut node = Node::new();
        // `(client, stale)` is another owner's event on `other_gpu` (the handles of a client whose free
        // `gpu`'s GSP-RM refused, reused there); `(client, live)` is an event on `gpu`
        let registered = [(1, file_other, stale, other_gpu), (2, file_ours, live, gpu)];
        for (serial, file, handle, gpu_id) in registered {
            let fd = serial as u32;
            *node.classes.events.os.ensure_slot().unwrap() = Some(OsEvent {
                client,
                fd,
                file,
                serial,
            });
            *node.classes.events.events.ensure_slot().unwrap() = Some(Event {
                client,
                handle,
                class: CLASS_OS_EVENT,
                source: 0x2080_000a,
                notify_index: 0,
                record: serial,
                callback_fn: 0,
                callback_arg: 0,
                nonstall: false,
                gpu_id,
            });
        }
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        crate::ga10x_gsp::with_test_rm_replies(&[], |gsp| {
            // by handle, then by notifier index (hEvent 0)
            for e in [stale, live, 0] {
                gsp.test_post_event(client, e);
            }
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut remaining = MAX_MM_OPS_PER_DRAIN;
                unsafe { gpu_events((&raw mut node).cast(), gpu, 0, &mut remaining) };
                assert!(!ga10x::get(gpu).unwrap().has_posted_events());
            });
        });
        let posted = unsafe {
            [
                nv_rs_test_fast_nonstall_posted_count(file_other),
                nv_rs_test_fast_nonstall_posted_count(file_ours),
            ]
        };
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        // `gpu`'s records never reach the event on `other_gpu`; the one on `gpu` gets its own and the by-index one
        assert_eq!(posted, [0, 2]);
    }

    #[test]
    fn post_alloc_reserves_mirror_slot_before_channel_or_share_alloc() {
        let gpu = 0x0007_0006u32;
        let client = 0xc1e0_0006u32;
        let tsg = 0xa06c_0006u32;
        let share = 0x9067_0006u32;
        let chan = 0xc56f_0006u32;

        // Seed parent TSG mirror and fill every remaining mirror slot.
        assert!(add(Mirror {
            gpu,
            owner: 1,
            client,
            parent: client,
            object: tsg,
            class: 0xa06c,
            ..EMPTY
        }));
        for i in 0..MAX_MIRRORS {
            let obj = 0x7100_0000u32 + (i as u32);
            let _ = add(Mirror {
                gpu,
                owner: 100 + (i as u64 % 3),
                client,
                parent: client,
                object: obj,
                class: 0x0080,
                ..EMPTY
            });
        }
        assert!(!has_mirror_slots(1));

        let mut node = Node::new();
        let mut share_params = [0u8; 12];
        let mut chan_params = [0u8; 0x170];
        let (share_res, chan_res, share_cnt, chan_cnt) =
            crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let share_res =
                        post_alloc(&mut node, client, tsg, share, 0x9067, &mut share_params, 1);
                    let chan_res =
                        post_alloc(&mut node, client, tsg, chan, 0xc56f, &mut chan_params, 1);
                    let g = ga10x::get(gpu).unwrap();
                    (
                        share_res,
                        chan_res,
                        g.objs.test_count_share(client, share),
                        g.objs.test_count_chan(client, chan),
                    )
                })
            });

        drop_client(gpu, client);
        assert_eq!(share_res, Some(ST_NO_MEMORY));
        assert_eq!(chan_res, Some(ST_NO_MEMORY));
        assert_eq!(share_cnt, 0);
        assert_eq!(chan_cnt, 0);
    }

    #[test]
    fn post_alloc_routes_kepler_device_vgpu_a080_to_gsp() {
        let gpu = 0x0007_0007u32;
        let client = 0xc1e0_0007u32;
        let device = 0x0080_0007u32;
        let vgpu_obj = 0xa080_0007u32;

        // Seed parent device mirror and fill remaining mirror slots so post_alloc
        // hits the mirror-slot reservation check inside the 0xa080 arm (proving
        // 0xa080 is routed to GSP-RM rather than returning None / local-only).
        assert!(add(Mirror {
            gpu,
            owner: 1,
            client,
            parent: client,
            object: device,
            class: 0x0080,
            ..EMPTY
        }));
        for i in 0..MAX_MIRRORS {
            let obj = 0x7200_0000u32 + (i as u32);
            let _ = add(Mirror {
                gpu,
                owner: 100 + (i as u64 % 3),
                client,
                parent: client,
                object: obj,
                class: 0x0080,
                ..EMPTY
            });
        }
        assert!(!has_mirror_slots(1));

        let mut node = Node::new();
        let mut params = [0u8; 4];
        let res = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                post_alloc(&mut node, client, device, vgpu_obj, 0xa080, &mut params, 1)
            })
        });

        drop_client(gpu, client);
        assert_eq!(res, Some(ST_NO_MEMORY));
    }

    #[test]
    fn v1_pointer_controls_never_forward_flat_on_wrong_class_or_size() {
        use nv_rs_core::rmapi::channel::NoEngine;

        let gpu = 1;
        let client = 2;
        let dev = 3;
        let subdev = 4;
        let owner = 1;

        for (cmd, wrong_obj, wrong_class) in [
            (0x2080_1301, dev, 0x0080),
            (0x2080_1802, dev, 0x0080),
            (0x2080_0802, dev, 0x0080),
            (0x2080_0101, dev, 0x0080),
            (0x2080_0123, dev, 0x0080),
            (0x0080_0201, subdev, 0x2080),
            (0x0080_1104, subdev, 0x2080),
            (0x0080_1b01, subdev, 0x2080),
        ] {
            let mut node = Node::new();
            let mut top_bytes = [0u8; 32];
            wr(&mut top_bytes, 0, client);
            wr(&mut top_bytes, 4, wrong_obj);
            wr(&mut top_bytes, 8, cmd);
            wr(&mut top_bytes, 24, 16);
            wr(&mut top_bytes, 28, ST_BUSY_RETRY);
            let mut params16 = [0u8; 16];
            let res_wrong_class = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu,
                        owner,
                        client,
                        parent: client,
                        object: wrong_obj,
                        class: wrong_class,
                        ..EMPTY
                    }));
                    let r = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut top_bytes,
                        &mut params16,
                        &mut [],
                    );
                    drop_client(gpu, client);
                    r
                })
            });
            assert_eq!(
                res_wrong_class, None,
                "{cmd:#x} on class {wrong_class:#x} must fall back to host, never forward flat"
            );

            // Wrong params length with empty nested must be rejected by validate(), never forwarded flat.
            wr(&mut top_bytes, 24, 8);
            wr(&mut top_bytes, 28, ST_BUSY_RETRY);
            let mut params8 = [0u8; 8];
            let res_wrong_len = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu,
                        owner,
                        client,
                        parent: client,
                        object: wrong_obj,
                        class: wrong_class,
                        ..EMPTY
                    }));
                    let r = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut top_bytes,
                        &mut params8,
                        &mut [],
                    );
                    drop_client(gpu, client);
                    r
                })
            });
            if nv_rs_core::rmapi::server::control_info(cmd).is_some() {
                assert_eq!(res_wrong_len, Some(0), "{cmd:#x} short params");
                assert_eq!(rd(&top_bytes, 28), ST_INVALID_ARGUMENT, "{cmd:#x} short params");
            } else {
                assert_eq!(res_wrong_len, None, "{cmd:#x} short params host fallback");
            }
        }

        // Matching class with short params for 0x2080_1301 & 0x2080_1802 must also reject cleanly,
        // never forwarding flat.
        for cmd in [0x2080_1301u32, 0x2080_1802] {
            let mut node = Node::new();
            let mut top_bytes = [0u8; 32];
            wr(&mut top_bytes, 0, client);
            wr(&mut top_bytes, 4, subdev);
            wr(&mut top_bytes, 8, cmd);
            wr(&mut top_bytes, 24, 8);
            wr(&mut top_bytes, 28, ST_BUSY_RETRY);
            let mut params8 = [0u8; 8];
            let res = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu,
                        owner,
                        client,
                        parent: client,
                        object: subdev,
                        class: 0x2080,
                        ..EMPTY
                    }));
                    let r = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut top_bytes,
                        &mut params8,
                        &mut [],
                    );
                    drop_client(gpu, client);
                    r
                })
            });
            assert_eq!(res, Some(0), "{cmd:#x} short params on 0x2080");
            assert_eq!(rd(&top_bytes, 28), ST_INVALID_ARGUMENT, "{cmd:#x} short params on 0x2080");
        }
    }

    #[test]
    fn post_free_retries_owned_retained_root_on_invalid_client_after_handle_reuse() {
        use nv_rs_core::rmapi::channel::NoEngine;
        use nv_rs_core::rmapi::memory::NoOs;

        let gpu = 0x0000_0100u32;
        let client = 0xc1d0_0042u32;
        let orig_owner = 0x1111u64;
        let reuse_owner = 0x2222u64;
        let unrelated_owner = 0x3333u64;

        let mut node = Node::new();

        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                // 1. Original owner has a retained root mirror (firmware free failed earlier);
                //    another file (`reuse_owner`) now holds the same client handle on the GPU.
                assert!(add(Mirror {
                    gpu,
                    owner: orig_owner,
                    client,
                    object: client,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));
                assert!(add(Mirror {
                    gpu,
                    owner: reuse_owner,
                    client,
                    object: client,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));

                // 2. Unrelated caller (`unrelated_owner`) getting `INVALID_CLIENT` must NOT retry.
                let mut top_unrel = [0u8; 16];
                wr(&mut top_unrel, 0, client);
                wr(&mut top_unrel, 4, client);
                wr(&mut top_unrel, 8, client);
                wr(&mut top_unrel, 12, ST_INVALID_CLIENT);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut top_unrel,
                    &mut [],
                    unrelated_owner,
                    0,
                );
                assert_eq!(rd(&top_unrel, 12), ST_INVALID_CLIENT);
                assert!(find_owned_root_any(client, orig_owner).is_some());
                assert!(find_owned_root_any(client, reuse_owner).is_some());

                // 3. Original owner retries `0x29` and native server returns `INVALID_CLIENT` due
                //    to handle reuse; with ENODEV transport, the retry fails before sending and
                //    retains BOTH mirrors while changing status from `ST_INVALID_CLIENT`.
                let mut top_fail = [0u8; 16];
                wr(&mut top_fail, 0, client);
                wr(&mut top_fail, 4, client);
                wr(&mut top_fail, 8, client);
                wr(&mut top_fail, 12, ST_INVALID_CLIENT);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut top_fail,
                    &mut [],
                    orig_owner,
                    0,
                );
                assert_ne!(rd(&top_fail, 12), 0);
                assert_ne!(rd(&top_fail, 12), ST_INVALID_CLIENT);
                assert!(find_owned_root_any(client, orig_owner).is_some());
                assert!(find_owned_root_any(client, reuse_owner).is_some());

                // 4. Clean up test mirrors.
                drop_client(gpu, client);
            })
        });
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn fast_nonstall_posts_in_hardirq_with_async_waiters_and_kcb_without_double_post() {
        use core::sync::atomic::Ordering;
        use nv_rs_core::rmapi::event::{Event, OsEvent};

        unsafe extern "C" {
            fn nv_rs_test_fast_nonstall_reset();
            fn nv_rs_test_fast_nonstall_clear_posts();
            fn nv_rs_test_fast_nonstall_posted_count(owner: u64) -> u32;
            fn nv_rs_test_fast_nonstall_total_posts() -> u32;
        }

        let _lock = crate::rmapi_node::lock_test_engine_pool();
        struct CleanupGuard(u32);
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                drop_mem_mapper(0x9999_0001, 0x9999_0003);
                clear_nonstall_actions_client(1, &[self.0]);
                test_clear_fast_nonstall_state();
                unsafe { nv_rs_test_fast_nonstall_reset() };
            }
        }
        let gpu = 7u32;
        let _cleanup = CleanupGuard(gpu);
        test_clear_fast_nonstall_state();
        unsafe { nv_rs_test_fast_nonstall_reset() };

        let mut node = Node::new();
        let gr0_slot = crate::ga10x_events::slot_of_notifier(0x0c).expect("GR0 slot");
        let ce0_slot = crate::ga10x_events::slot_of_notifier(0x17).expect("CE0 slot");
        let gr0_bit = 1u32 << gr0_slot;
        let ce0_bit = 1u32 << ce0_slot;

        // Register two CUDA OS-event files (GR0 and CE0) and one KCB on GR0.
        node.classes.events.os.insert(OsEvent {
            client: 1,
            fd: 10,
            file: 0x1001,
            serial: 1,
        });
        node.classes.events.os.insert(OsEvent {
            client: 1,
            fd: 11,
            file: 0x1002,
            serial: 2,
        });
        node.classes.events.events.insert(Event {
            client: 1,
            handle: 0x10,
            class: 0x79,
            source: 0x2080,
            notify_index: 0x0c,
            record: 1,
            callback_fn: 0,
            callback_arg: 0,
            nonstall: true,
            gpu_id: gpu,
        });
        node.classes.events.events.insert(Event {
            client: 1,
            handle: 0x11,
            class: 0x79,
            source: 0x2080,
            notify_index: 0x17,
            record: 2,
            callback_fn: 0,
            callback_arg: 0,
            nonstall: true,
            gpu_id: gpu,
        });
        node.classes.events.events.insert(Event {
            client: 2,
            handle: 0x12,
            class: 0x7e,
            source: 0x2080,
            notify_index: 0x0c,
            record: 0,
            callback_fn: 0xdead_beef,
            callback_arg: 0,
            nonstall: true,
            gpu_id: gpu,
        });

        // Also register an active MemMapper so `has_async_waiters(&node) == true` (live desktop).
        let mm_idx = mem_mappers()
            .iter()
            .position(|m| !m.used)
            .expect("mapper slot");
        mem_mapper_set(
            mm_idx,
            MemMapper {
                used: true,
                gpu,
                client: 0x9999_0001,
                parent: 0x9999_0002,
                object: 0x9999_0003,
                ..EMPTY_MEM_MAPPER
            },
        );

        let mut entries = [FastNonstallEntry {
            gpu_id: 0,
            slot_mask: 0,
            owner: 0,
        }; FAST_NONSTALL_MAX];
        let mut gpus = [FastNonstallGpu {
            gpu_id: 0,
            fallback_mask: 0,
        }; FAST_NONSTALL_MAX_GPUS];

        let (entry_count, gpu_count, has_async, overflow) =
            build_fast_nonstall_table(&node, &mut entries, &mut gpus);
        assert!(has_async);
        assert!(!overflow);
        assert_eq!(entry_count, 2);
        assert_eq!(gpu_count, 1);
        assert_eq!(gpus[0].gpu_id, gpu);
        assert_eq!(gpus[0].fallback_mask, gr0_bit);

        // Exercise the real C FFI fast-post + threaded `nv_rs_gpu_events` handoff end-to-end.
        sync_fast_nonstall_table(&node);

        // 1) Desktop (`has_async == true`) + GR0 KCB overlap: hardirq posts CUDA GR0 OS-event
        //    immediately, wakes IRQ thread for async/KCB (`rem == gr0_bit`), and threaded
        //    `nv_rs_gpu_events` sees `take_unposted == 0` so it does NOT double-post `0x1001`.
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        let rem = crate::ga10x_events::fast_post_nonstall(gpu, gr0_bit);
        assert_eq!(rem, gr0_bit);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1001) }, 1);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 1);
        let registered = unsafe { nv_rs_gpu_events((&raw mut node).cast(), gpu, rem) };
        assert_eq!(registered, 3);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1001) }, 1);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 1);

        // 2) Drop MemMapper -> `has_async == false`: CE0 posts in hardirq with `rem == 0`
        //    (no IRQ thread wake); GR0 still posts OS-event in hardirq and returns `rem == gr0_bit`
        //    for the KCB alone without setting `unposted`.
        drop_mem_mapper(0x9999_0001, 0x9999_0003);
        sync_fast_nonstall_table(&node);
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        assert_eq!(crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit), 0);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }, 1);
        let rem_gr = crate::ga10x_events::fast_post_nonstall(gpu, gr0_bit);
        assert_eq!(rem_gr, gr0_bit);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1001) }, 1);
        assert_eq!(take_unposted_nonstall_os_mask(gpu, rem_gr), 0);

        // 3) Genuine overflow / invalidation -> hardirq skips posting and marks `unposted`; even
        //    if ready/non-overflow is restored before threaded IRQ runs, `nv_rs_gpu_events`
        //    still delivers `0x1002` exactly once and clears `unposted`.
        unsafe {
            nv_rs_test_fast_nonstall_clear_posts();
            nv_rs_rmapi_nonstall_fast_sync(
                core::ptr::null(),
                0,
                core::ptr::null(),
                0,
                false,
                true,
            );
        }
        assert_eq!(crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit), ce0_bit);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 0);
        invalidate_fast_nonstall_table();
        sync_fast_nonstall_table(&node);
        let _ = unsafe { nv_rs_gpu_events((&raw mut node).cast(), gpu, ce0_bit) };
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }, 1);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 1);
        let _ = unsafe { nv_rs_gpu_events((&raw mut node).cast(), gpu, ce0_bit) };
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }, 1);

        // 4) Subdevice actions change the generation but do not silence the CE0 listener.
        let post = |node: &Node| {
            sync_fast_nonstall_table(node);
            unsafe { nv_rs_test_fast_nonstall_clear_posts() };
            assert_eq!(crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit), 0);
            unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }
        };
        let gen0 = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
        set_nonstall_action(1, gpu, 0x2080, 0x17, 0);
        let gen1 = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
        assert_ne!(gen1, gen0);
        let disabled = post(&node);
        set_nonstall_action(1, gpu, 0x2080, 0x17, 2);
        let gen2 = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
        assert_ne!(gen2, gen1);
        let enabled = post(&node);

        // 5) A replacement FIFO listener still receives both paths after a subdevice disable.
        let (_, ce) = node.classes.events.release(1, 0x11, 0).unwrap();
        let fifo = Event { notify_index: 0x3800_0023, ..ce };
        node.classes.events.events.insert(fifo).unwrap();
        set_nonstall_action(1, gpu, 0x2080, 0x23, 0);
        node.classes.events.release(1, fifo.handle, 0).unwrap();
        node.classes.events.events.insert(Event { handle: 0x13, ..fifo }).unwrap();
        assert_eq!(nonstall_action(gpu, 1, 0x2080, 0x23), 0);
        let fast = post(&node);
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        invalidate_fast_nonstall_table();
        let rem = crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit);
        assert_eq!(rem, ce0_bit);
        sync_fast_nonstall_table(&node);
        unsafe { nv_rs_gpu_events((&raw mut node).cast(), gpu, rem) };
        let threaded = unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) };
        assert_eq!((disabled, enabled, fast, threaded), (1, 1, 1, 1));
    }

    struct MockSemOs {
        mem: [u8; 256],
        max_mem: [u8; 256],
        on_read_once: Option<fn()>,
        on_write_once: Option<fn()>,
        on_cmpxchg_mut_once: Option<fn(&mut [u8], &mut [u8])>,
        fail_next_write: bool,
        fail_next_cmpxchg: Option<nv_rs_abi::NvStatus>,
    }

    impl MockSemOs {
        fn new() -> Self {
            let mut s = Self {
                mem: [0u8; 256],
                max_mem: [0u8; 256],
                on_read_once: None,
                on_write_once: None,
                on_cmpxchg_mut_once: None,
                fail_next_write: false,
                fail_next_cmpxchg: None,
            };
            // Initialize slot 0 monitoredFenceThreshold (+0x10) to u64::MAX
            s.mem[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
            s
        }
        fn slice(&self, tok: u64) -> Option<&[u8]> {
            match tok {
                0x1001 => Some(&self.mem),
                0x1002 => Some(&self.max_mem),
                _ => None,
            }
        }
        fn slice_mut(&mut self, tok: u64) -> Option<&mut [u8]> {
            match tok {
                0x1001 => Some(&mut self.mem),
                0x1002 => Some(&mut self.max_mem),
                _ => None,
            }
        }
        fn rd64(&self, tok: u64, off: usize) -> u64 {
            let b = self.slice(tok).unwrap();
            u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
        }
        fn wr64(&mut self, tok: u64, off: usize, v: u64) {
            let b = self.slice_mut(tok).unwrap();
            b[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        fn wr32(&mut self, tok: u64, off: usize, v: u32) {
            let b = self.slice_mut(tok).unwrap();
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    impl FastSemSurfMem for MockSemOs {
        fn read_u64(
            &mut self,
            _: u32,
            pages: u64,
            offset: u64,
        ) -> Result<u64, nv_rs_abi::NvStatus> {
            if let Some(hook) = self.on_read_once.take() {
                hook();
            }
            let Some(s) = self.slice(pages) else {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            };
            let off = offset as usize;
            if off + 8 > s.len() {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            }
            Ok(u64::from_le_bytes(s[off..off + 8].try_into().unwrap()))
        }
        fn read_u32(
            &mut self,
            _: u32,
            pages: u64,
            offset: u64,
        ) -> Result<u32, nv_rs_abi::NvStatus> {
            let Some(s) = self.slice(pages) else {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            };
            let off = offset as usize;
            if off + 4 > s.len() {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            }
            Ok(u32::from_le_bytes(s[off..off + 4].try_into().unwrap()))
        }
        fn write_bytes(
            &mut self,
            _: u32,
            pages: u64,
            offset: u64,
            bytes: &[u8],
        ) -> nv_rs_abi::NvStatus {
            if let Some(hook) = self.on_write_once.take() {
                hook();
            }
            if self.fail_next_write {
                self.fail_next_write = false;
                return nv_rs_core::rmapi::status::BUSY_RETRY;
            }
            let Some(s) = self.slice_mut(pages) else {
                return nv_rs_core::rmapi::status::INVALID_ARGUMENT;
            };
            let off = offset as usize;
            if off + bytes.len() > s.len() {
                return nv_rs_core::rmapi::status::INVALID_ARGUMENT;
            }
            s[off..off + bytes.len()].copy_from_slice(bytes);
            nv_rs_core::rmapi::status::OK
        }
        fn cmpxchg_u64(
            &mut self,
            _: u32,
            pages: u64,
            offset: u64,
            expected: u64,
            desired: u64,
        ) -> Result<u64, nv_rs_abi::NvStatus> {
            if let Some(hook) = self.on_write_once.take() {
                hook();
            }
            if let Some(hook) = self.on_cmpxchg_mut_once.take() {
                hook(&mut self.mem, &mut self.max_mem);
            }
            if let Some(st) = self.fail_next_cmpxchg.take() {
                return Err(st);
            }
            if self.fail_next_write {
                self.fail_next_write = false;
                return Err(nv_rs_core::rmapi::status::BUSY_RETRY);
            }
            let Some(s) = self.slice_mut(pages) else {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            };
            let off = offset as usize;
            if off + 8 > s.len() {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            }
            let prev = u64::from_le_bytes(s[off..off + 8].try_into().unwrap());
            if prev == expected {
                s[off..off + 8].copy_from_slice(&desired.to_le_bytes());
            }
            Ok(prev)
        }
        fn cmpxchg_u32(
            &mut self,
            _: u32,
            pages: u64,
            offset: u64,
            expected: u32,
            desired: u32,
        ) -> Result<u32, nv_rs_abi::NvStatus> {
            if let Some(hook) = self.on_write_once.take() {
                hook();
            }
            if let Some(hook) = self.on_cmpxchg_mut_once.take() {
                hook(&mut self.mem, &mut self.max_mem);
            }
            if let Some(st) = self.fail_next_cmpxchg.take() {
                return Err(st);
            }
            if self.fail_next_write {
                self.fail_next_write = false;
                return Err(nv_rs_core::rmapi::status::BUSY_RETRY);
            }
            let Some(s) = self.slice_mut(pages) else {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            };
            let off = offset as usize;
            if off + 4 > s.len() {
                return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
            }
            let prev = u32::from_le_bytes(s[off..off + 4].try_into().unwrap());
            if prev == expected {
                s[off..off + 4].copy_from_slice(&desired.to_le_bytes());
            }
            Ok(prev)
        }
        fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)> {
            if addr == 0 {
                return None;
            }
            unsafe {
                let p = addr as *const u64;
                Some((*p, *p.add(1)))
            }
        }
    }

    static TEST_FAST_SEMSURF_SERIAL: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(false);

    struct FastSemSurfTestGuard;

    impl FastSemSurfTestGuard {
        fn acquire() -> Self {
            use core::sync::atomic::Ordering;
            while TEST_FAST_SEMSURF_SERIAL
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                core::hint::spin_loop();
            }
            // Reset global fast-semsurf state cleanly before each serialized test.
            unpublish_fast_semsurf_matching(|_| true, false);
            HAS_RM_SEMSURF_OR_MM_WAITERS.store(false, Ordering::Release);
            FAST_SEMSURF_WAITERS_OVERFLOWED.store(false, Ordering::Release);
            TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
            TEST_QUEUED_KCBS.store(0, Ordering::Release);
            Self
        }
    }

    impl Drop for FastSemSurfTestGuard {
        fn drop(&mut self) {
            use core::sync::atomic::Ordering;
            unpublish_fast_semsurf_matching(|_| true, false);
            HAS_RM_SEMSURF_OR_MM_WAITERS.store(false, Ordering::Release);
            FAST_SEMSURF_WAITERS_OVERFLOWED.store(false, Ordering::Release);
            TEST_FAST_SEMSURF_SERIAL.store(false, Ordering::Release);
        }
    }

    #[test]
    fn fast_semsurf_register_signal_unregister_wait_and_signal_and_threshold() {
        use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

        let _serial = FastSemSurfTestGuard::acquire();

        static FIRED_COUNT: AtomicUsize = AtomicUsize::new(0);
        static LAST_ARG: AtomicU64 = AtomicU64::new(0);
        static LAST_HANDLE: AtomicU32 = AtomicU32::new(0);
        static SEEN_CB_INFLIGHT: AtomicU32 = AtomicU32::new(0);

        extern "C" fn test_cb(
            arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            h_ev: u32,
            _data: u32,
            _st: u32,
        ) {
            SEEN_CB_INFLIGHT.store(
                FAST_SEMSURF_CB_INFLIGHT.load(Ordering::Acquire),
                Ordering::Release,
            );
            FIRED_COUNT.fetch_add(1, Ordering::AcqRel);
            LAST_ARG.store(arg as usize as u64, Ordering::Release);
            LAST_HANDLE.store(h_ev, Ordering::Release);
        }

        FIRED_COUNT.store(0, Ordering::Release);
        LAST_ARG.store(0, Ordering::Release);
        LAST_HANDLE.store(0, Ordering::Release);
        SEEN_CB_INFLIGHT.store(0, Ordering::Release);

        let mut os = MockSemOs::new();
        let entry = FastSemSurf {
            active: true,
            same_as_sem: false,
            is_64bit: true,
            monitored_fence: true,
            atomic_pinned: false,
            client: 0xc1d0_0001,
            handle: 0x000b_0001,
            parent: 0x80002,
            device: 0x80001,
            semsurf_id: 77,
            gpu: 0x100,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0,
            max_size: 0,
            slots: 8,
        };
        assert!(publish_fast_semsurf_entry(&entry));

        // 1. Direct lock-decoupled read observes GPU memory writes.
        os.wr64(0x1001, 0, 5);
        assert_eq!(
            fast_semsurf_read_with(0xc1d0_0001, 0x000b_0001, 0, &mut os),
            Some(Ok(5))
        );
        assert_eq!(
            fast_semsurf_read_with(0xc1d0_0001, 0x000b_0001, 8, &mut os),
            Some(Err(-34))
        );

        // 2. Register waiter already satisfied -> 0x7b (NV_ERR_ALREADY_SIGNALLED), no callback.
        let kcb1: [u64; 2] = [test_cb as *const () as usize as u64, 0x1111];
        let mut reg = [0u8; 32];
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&5u64.to_le_bytes());
        reg[16..24].copy_from_slice(&0u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb1.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(ST_ALREADY_SIGNALLED)
        );
        assert_eq!(FIRED_COUNT.load(Ordering::Acquire), 0);

        // 3. Pending waiter lowers monitoredFenceThreshold -> GPU write + pump fires callback directly.
        let kcb2: [u64; 2] = [test_cb as *const () as usize as u64, 0x2222];
        reg[8..16].copy_from_slice(&10u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb2.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 16), 10);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);

        os.wr64(0x1001, 0, 10);
        assert!(pump_fast_semsurf_waiters_inner(
            Some(0x100),
            None,
            true,
            true,
            &mut os
        ));
        assert_eq!(FIRED_COUNT.load(Ordering::Acquire), 1);
        assert_eq!(SEEN_CB_INFLIGHT.load(Ordering::Acquire), 1);
        assert_eq!(FAST_SEMSURF_CB_INFLIGHT.load(Ordering::Acquire), 0);
        assert_eq!(LAST_ARG.load(Ordering::Acquire), 0x2222);
        assert_eq!(LAST_HANDLE.load(Ordering::Acquire), 0x000b_0001);
        assert_eq!(os.rd64(0x1001, 16), u64::MAX);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        // 4. wait_and_signal (notify=0, wait=20, new=30) + downstream waiter (wait=30) chained by 0x00da_0004.
        let mut ws = [0u8; 32];
        ws[8..16].copy_from_slice(&20u64.to_le_bytes());
        ws[16..24].copy_from_slice(&30u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0003,
                &mut ws,
                true,
                &mut os
            ),
            Some(0)
        );
        let kcb3: [u64; 2] = [test_cb as *const () as usize as u64, 0x3333];
        reg[8..16].copy_from_slice(&30u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb3.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 16), 20);

        let mut set_p = [0u8; 16];
        set_p[8..16].copy_from_slice(&20u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0004,
                &mut set_p,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 0), 30);
        assert_eq!(FIRED_COUNT.load(Ordering::Acquire), 2);
        assert_eq!(LAST_ARG.load(Ordering::Acquire), 0x3333);
        assert_eq!(os.rd64(0x1001, 16), u64::MAX);

        // 5. Unregister restores threshold (and preserves RM threshold when HAS_RM_SEMSURF_OR_MM_WAITERS=true).
        let kcb4: [u64; 2] = [test_cb as *const () as usize as u64, 0x4444];
        reg[8..16].copy_from_slice(&40u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb4.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 16), 40);
        HAS_RM_SEMSURF_OR_MM_WAITERS.store(true, Ordering::Release);
        let mut unreg = [0u8; 24];
        unreg[8..16].copy_from_slice(&40u64.to_le_bytes());
        unreg[16..24].copy_from_slice(&(kcb4.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0005,
                &mut unreg,
                true,
                &mut os
            ),
            Some(0)
        );
        // Must NOT clobber RM threshold with u64::MAX while HAS_RM_SEMSURF_OR_MM_WAITERS is true!
        assert_eq!(os.rd64(0x1001, 16), 40);
        // Duplicate unregister returns OBJECT_NOT_FOUND without touching RM lock.
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0005,
                &mut unreg,
                true,
                &mut os
            ),
            Some(ST_OBJECT_NOT_FOUND)
        );
        HAS_RM_SEMSURF_OR_MM_WAITERS.store(false, Ordering::Release);

        // 6. Cascading parent subdevice unpublish clears surface & waiters cleanly.
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0001,
                0x000b_0001,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);
        unpublish_fast_semsurf(0xc1d0_0001, 0x80002);
        assert_eq!(FAST_SEMSURF_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(
            fast_semsurf_read_with(0xc1d0_0001, 0x000b_0001, 0, &mut os),
            None
        );

        // 7. 32-bit split maxSubmitted wraparound parity (_semsurfGetValue / _semsurfSetValue).
        let entry32 = FastSemSurf {
            active: true,
            same_as_sem: false,
            is_64bit: false,
            monitored_fence: false,
            atomic_pinned: false,
            client: 0xc1d0_0002,
            handle: 0x000b_0002,
            parent: 0x80002,
            device: 0x80001,
            semsurf_id: 78,
            gpu: 0x100,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0x1002,
            max_size: 256,
            slots: 8,
        };
        assert!(publish_fast_semsurf_entry(&entry32));
        os.wr64(0x1002, 24, 0x0000_0002_0000_0003); // maxSubmitted = 2<<32 | 3
        os.wr32(0x1001, 0, 0xffff_fffe); // wrapped behind low32 -> upper epoch is 1
        assert_eq!(
            fast_semsurf_read_with(0xc1d0_0002, 0x000b_0002, 0, &mut os),
            Some(Ok(0x0000_0001_ffff_fffe))
        );
        set_p[8..16].copy_from_slice(&0x0000_0002_0000_0009u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d0_0002,
                0x000b_0002,
                0x00da_0004,
                &mut set_p,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1002, 24), 0x0000_0002_0000_0009);
        assert_eq!(
            fast_semsurf_read_with(0xc1d0_0002, 0x000b_0002, 0, &mut os),
            Some(Ok(0x0000_0002_0000_0009))
        );
        unpublish_fast_semsurf_client(0xc1d0_0002);
        assert_eq!(FAST_SEMSURF_COUNT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn fast_semsurf_cb_inflight_pinned_before_drop_pin_and_gpu_unpublish() {
        use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

        let _serial = FastSemSurfTestGuard::acquire();

        let mut os = MockSemOs::new();
        let entry = FastSemSurf {
            active: true,
            same_as_sem: false,
            is_64bit: true,
            monitored_fence: true,
            atomic_pinned: false,
            client: 0xc1d1_0001,
            handle: 0x000c_0001,
            parent: 0x80002,
            device: 0x80001,
            semsurf_id: 901,
            gpu: 0x201,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0,
            max_size: 0,
            slots: 8,
        };
        assert!(publish_fast_semsurf_entry(&entry));

        static CB_ENTERED: AtomicBool = AtomicBool::new(false);
        static CB_RELEASE: AtomicBool = AtomicBool::new(false);
        static CB_SEEN_INFLIGHT: AtomicU32 = AtomicU32::new(0);
        static UNPUBLISH_DONE: AtomicBool = AtomicBool::new(false);

        extern "C" fn blocking_cb(
            _arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            _h_ev: u32,
            _data: u32,
            _st: u32,
        ) {
            CB_SEEN_INFLIGHT.store(
                FAST_SEMSURF_CB_INFLIGHT.load(Ordering::Acquire),
                Ordering::Release,
            );
            CB_ENTERED.store(true, Ordering::Release);
            while !CB_RELEASE.load(Ordering::Acquire) {
                core::hint::spin_loop();
            }
        }

        CB_ENTERED.store(false, Ordering::Release);
        CB_RELEASE.store(false, Ordering::Release);
        CB_SEEN_INFLIGHT.store(0, Ordering::Release);
        UNPUBLISH_DONE.store(false, Ordering::Release);

        let kcb: [u64; 2] = [blocking_cb as *const () as usize as u64, 0x5555];
        let mut reg = [0u8; 32];
        reg[8..16].copy_from_slice(&10u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d1_0001,
                0x000c_0001,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 10);

        #[cfg(feature = "host")]
        {
            let unpub = std::thread::spawn(|| {
                while !CB_ENTERED.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                unpublish_fast_semsurf_gpu(0x201);
                UNPUBLISH_DONE.store(true, Ordering::Release);
            });
            let releaser = std::thread::spawn(|| {
                while !CB_ENTERED.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                // Give unpublish_fast_semsurf_gpu time to reach the CB_INFLIGHT drain loop
                // and verify it MUST NOT finish while blocking_cb is still executing.
                std::thread::sleep(std::time::Duration::from_millis(15));
                assert!(!UNPUBLISH_DONE.load(Ordering::Acquire));
                CB_RELEASE.store(true, Ordering::Release);
            });
            assert!(pump_fast_semsurf_waiters_inner(
                Some(0x201),
                None,
                true,
                true,
                &mut os
            ));
            unpub.join().unwrap();
            releaser.join().unwrap();
            assert!(UNPUBLISH_DONE.load(Ordering::Acquire));
        }
        #[cfg(not(feature = "host"))]
        {
            CB_RELEASE.store(true, Ordering::Release);
            assert!(pump_fast_semsurf_waiters_inner(
                Some(0x201),
                None,
                true,
                true,
                &mut os
            ));
            unpublish_fast_semsurf_gpu(0x201);
        }

        assert_eq!(CB_SEEN_INFLIGHT.load(Ordering::Acquire), 1);
        assert_eq!(FAST_SEMSURF_CB_INFLIGHT.load(Ordering::Acquire), 0);
        assert_eq!(FAST_SEMSURF_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn fast_semsurf_stock_nvkms_kick_async_separated_from_direct_cb() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        let _serial = FastSemSurfTestGuard::acquire();

        static DIRECT_HITS: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn dummy_cb(
            _arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            _h_ev: u32,
            _data: u32,
            _st: u32,
        ) {
            DIRECT_HITS.fetch_add(1, Ordering::AcqRel);
        }
        DIRECT_HITS.store(0, Ordering::Release);

        let mut os = MockSemOs::new();
        let entry = FastSemSurf {
            active: true,
            same_as_sem: false,
            is_64bit: true,
            monitored_fence: true,
            atomic_pinned: false,
            client: 0xc1d2_0001,
            handle: 0x000d_0001,
            parent: 0x80002,
            device: 0x80001,
            semsurf_id: 902,
            gpu: 0x202,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0,
            max_size: 0,
            slots: 8,
        };
        assert!(publish_fast_semsurf_entry(&entry));

        // 1. Stock nvidia-modeset.ko (`direct_cb = false`) calls 0x00da_0004 SET_VALUE:
        // must queue KCB (not invoke directly) AND kick async worker (`kick_async = true`).
        let kcb: [u64; 2] = [dummy_cb as *const () as usize as u64, 0x6666];
        let mut reg = [0u8; 32];
        reg[8..16].copy_from_slice(&10u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d2_0001,
                0x000d_0001,
                0x00da_0003,
                &mut reg,
                false,
                &mut os
            ),
            Some(0)
        );
        TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
        TEST_QUEUED_KCBS.store(0, Ordering::Release);
        let mut set_p = [0u8; 16];
        set_p[8..16].copy_from_slice(&10u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d2_0001,
                0x000d_0001,
                0x00da_0004,
                &mut set_p,
                false,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(DIRECT_HITS.load(Ordering::Acquire), 0);
        assert_eq!(TEST_QUEUED_KCBS.load(Ordering::Acquire), 1);
        assert_eq!(TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Acquire), 1);

        // 2. Stock nvidia-modeset.ko `wait_and_signal` with RM waiters present:
        // `can_invoke_direct = false, kick_async = true` must still kick RM events worker.
        HAS_RM_SEMSURF_OR_MM_WAITERS.store(true, Ordering::Release);
        let mut ws = [0u8; 32];
        ws[8..16].copy_from_slice(&20u64.to_le_bytes());
        ws[16..24].copy_from_slice(&30u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d2_0001,
                0x000d_0001,
                0x00da_0003,
                &mut ws,
                false,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 20);
        TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
        assert!(pump_fast_semsurf_waiters_inner(
            None,
            Some(902),
            false,
            true,
            &mut os
        ));
        assert_eq!(os.rd64(0x1001, 0), 30);
        assert_eq!(TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Acquire), 1);

        // 3. RM-locked caller passes `kick_async = false`: queues KCB + writes new_val,
        // does NOT kick async worker from inside the lock.
        ws[8..16].copy_from_slice(&40u64.to_le_bytes());
        ws[16..24].copy_from_slice(&50u64.to_le_bytes());
        ws[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d2_0001,
                0x000d_0001,
                0x00da_0003,
                &mut ws,
                false,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 40);
        TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
        TEST_QUEUED_KCBS.store(0, Ordering::Release);
        assert!(pump_fast_semsurf_waiters_inner(
            None,
            Some(902),
            false,
            false,
            &mut os
        ));
        assert_eq!(os.rd64(0x1001, 0), 50);
        assert_eq!(DIRECT_HITS.load(Ordering::Acquire), 0);
        assert_eq!(TEST_QUEUED_KCBS.load(Ordering::Acquire), 1);
        assert_eq!(TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Acquire), 0);
    }

    #[test]
    fn fast_semsurf_concurrency_races_unpublish_cancel_firing_and_bounds() {
        use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let _serial = FastSemSurfTestGuard::acquire();

        static CB_HITS: AtomicUsize = AtomicUsize::new(0);
        static SAW_FIRING_BIT: AtomicBool = AtomicBool::new(false);

        extern "C" fn race_cb(
            _arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            _h_ev: u32,
            _data: u32,
            _st: u32,
        ) {
            CB_HITS.fetch_add(1, Ordering::AcqRel);
        }
        CB_HITS.store(0, Ordering::Release);
        SAW_FIRING_BIT.store(false, Ordering::Release);

        let mut os = MockSemOs::new();
        let entry = FastSemSurf {
            active: true,
            same_as_sem: false,
            is_64bit: true,
            monitored_fence: true,
            atomic_pinned: false,
            client: 0xc1d3_0001,
            handle: 0x000e_0001,
            parent: 0x80002,
            device: 0x80001,
            semsurf_id: 903,
            gpu: 0x203,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0,
            max_size: 0,
            slots: 8,
        };
        assert!(publish_fast_semsurf_entry(&entry));

        // 5a: Concurrent unpublish between `acquire_fast_semsurf` and waiter insertion in 0x00da_0003
        // MUST return ST_OBJECT_NOT_FOUND and leave 0 zombie waiters.
        fn simulate_concurrent_unpublish() {
            let _guard = FastSemSurfLockGuard::acquire();
            let table = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURFS) };
            for e in table.iter_mut() {
                if e.active && e.semsurf_id == 903 {
                    e.active = false;
                    FAST_SEMSURF_COUNT.fetch_sub(1, Ordering::AcqRel);
                }
            }
        }
        os.on_read_once = Some(simulate_concurrent_unpublish);
        let kcb: [u64; 2] = [race_cb as *const () as usize as u64, 0x7777];
        let mut reg = [0u8; 32];
        reg[8..16].copy_from_slice(&10u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d3_0001,
                0x000e_0001,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(ST_OBJECT_NOT_FOUND)
        );
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        // 5b-1: Concurrent cancel (0x00da_0005) between read and claim in pump_fast_semsurf_waiters_inner
        // MUST NOT write `new_val` or fire the callback.
        assert!(publish_fast_semsurf_entry(&entry));
        let mut ws = [0u8; 32];
        ws[8..16].copy_from_slice(&10u64.to_le_bytes());
        ws[16..24].copy_from_slice(&99u64.to_le_bytes());
        ws[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d3_0001,
                0x000e_0001,
                0x00da_0003,
                &mut ws,
                true,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 10);
        fn simulate_concurrent_cancel() {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            for w in waiters.iter_mut() {
                if w.active && w.semsurf_id == 903 {
                    retire_fast_semsurf_waiter(w);
                }
            }
        }
        os.on_read_once = Some(simulate_concurrent_cancel);
        assert!(!pump_fast_semsurf_waiters_inner(
            Some(0x203),
            None,
            true,
            true,
            &mut os
        ));
        assert_eq!(os.rd64(0x1001, 0), 10);
        assert_eq!(CB_HITS.load(Ordering::Acquire), 0);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        // 5b-2: Claim sets `firing = true` BEFORE `write_fast_semsurf_value`, blocking concurrent
        // unregister during the write and rolling back `firing = false` on transient BUSY_RETRY.
        os.wr64(0x1001, 0, 0);
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d3_0001,
                0x000e_0001,
                0x00da_0003,
                &mut ws,
                true,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 10);
        fn assert_firing_set() {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &*core::ptr::addr_of!(FAST_SEMSURF_WAITERS) };
            if waiters
                .iter()
                .any(|w| w.active && w.firing && w.semsurf_id == 903)
            {
                SAW_FIRING_BIT.store(true, Ordering::Release);
            }
        }
        os.on_write_once = Some(assert_firing_set);
        os.fail_next_write = true;
        assert!(!pump_fast_semsurf_waiters_inner(
            Some(0x203),
            None,
            true,
            true,
            &mut os
        ));
        assert!(SAW_FIRING_BIT.load(Ordering::Acquire));
        assert_eq!(os.rd64(0x1001, 0), 10);
        assert_eq!(CB_HITS.load(Ordering::Acquire), 0);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);

        // Second pump succeeds now that BUSY_RETRY cleared: writes 99 and fires callback once.
        assert!(pump_fast_semsurf_waiters_inner(
            Some(0x203),
            None,
            true,
            true,
            &mut os
        ));
        assert_eq!(os.rd64(0x1001, 0), 99);
        assert_eq!(CB_HITS.load(Ordering::Acquire), 1);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        // 5c: Out-of-bounds `surf_slot` in `rearm_fast_semsurf_thresholds` is safely ignored.
        {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            waiters[0] = FastSemWaiter::EMPTY;
            waiters[0].active = true;
            waiters[0].surf_slot = MAX_FAST_SEMSURFS as u16;
            waiters[0].gpu = 0x203;
            waiters[0].semsurf_id = 903;
            FAST_SEMSURF_WAITER_COUNT.fetch_add(1, Ordering::AcqRel);
        }
        rearm_fast_semsurf_thresholds(Some(0x203), &mut os);
        {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            retire_fast_semsurf_waiter(&mut waiters[0]);
        }
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn fast_semsurf_atomic_raise_threshold_gen_order_and_busy_retry_kick() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        let _serial = FastSemSurfTestGuard::acquire();
        static HITS: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn cb_hit(
            _arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            _h: u32,
            _d: u32,
            _st: u32,
        ) {
            HITS.fetch_add(1, Ordering::AcqRel);
        }
        HITS.store(0, Ordering::Release);
        let kcb: [u64; 2] = [cb_hit as *const () as usize as u64, 0x9999];

        let mut os = MockSemOs::new();
        let entry = FastSemSurf {
            active: true,
            same_as_sem: false,
            is_64bit: true,
            monitored_fence: true,
            atomic_pinned: false,
            client: 0xc1d4_0001,
            handle: 0x000b_0401,
            parent: 0x80002,
            device: 0x80001,
            semsurf_id: 904,
            gpu: 0x204,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0,
            max_size: 0,
            slots: 8,
        };
        assert!(publish_fast_semsurf_entry(&entry));

        // 1. Concurrent SET_VALUE(20) landing before pump's auto-update (new_val=10):
        //    atomic CAS raise MUST leave the slot at 20 (never overwrite backwards to 10!).
        os.wr64(0x1001, 0, 1);
        let mut reg = [0u8; 32];
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&5u64.to_le_bytes());
        reg[16..24].copy_from_slice(&10u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d4_0001,
                0x000b_0401,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 5);
        os.on_cmpxchg_mut_once = Some(|mem, _max| {
            mem[0..8].copy_from_slice(&20u64.to_le_bytes());
        });
        assert!(pump_fast_semsurf_waiters_inner(
            Some(0x204),
            None,
            true,
            true,
            &mut os
        ));
        assert_eq!(os.rd64(0x1001, 0), 20);
        assert_eq!(HITS.load(Ordering::Acquire), 1);

        // 2. Same non-regression guarantee in 32-bit split mode (sem32 + maxSubmitted):
        //    neither maxSubmitted nor sem32 can move backwards when a concurrent writer raises to 20.
        let entry32 = FastSemSurf {
            active: true,
            same_as_sem: false,
            is_64bit: false,
            monitored_fence: false,
            atomic_pinned: false,
            client: 0xc1d4_0002,
            handle: 0x000b_0402,
            parent: 0x80002,
            device: 0x80001,
            semsurf_id: 905,
            gpu: 0x204,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0x1002,
            max_size: 256,
            slots: 8,
        };
        assert!(publish_fast_semsurf_entry(&entry32));
        let off1 = FAST_SEMSURF_STRIDE as usize;
        let max1 = off1 + FAST_SEMSURF_MAX_SUBMITTED_OFF as usize;
        os.wr32(0x1001, off1, 1);
        os.wr64(0x1002, max1, 1);
        reg[0..8].copy_from_slice(&1u64.to_le_bytes());
        reg[8..16].copy_from_slice(&5u64.to_le_bytes());
        reg[16..24].copy_from_slice(&10u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d4_0002,
                0x000b_0402,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        os.wr32(0x1001, off1, 5);
        os.wr64(0x1002, max1, 5);
        os.on_cmpxchg_mut_once = Some(|mem, max| {
            let o1 = FAST_SEMSURF_STRIDE as usize;
            let m1 = o1 + FAST_SEMSURF_MAX_SUBMITTED_OFF as usize;
            max[m1..m1 + 8].copy_from_slice(&20u64.to_le_bytes());
            mem[o1..o1 + 4].copy_from_slice(&20u32.to_le_bytes());
        });
        assert!(pump_fast_semsurf_waiters_inner(
            Some(0x204),
            Some(905),
            true,
            true,
            &mut os
        ));
        assert_eq!(os.rd64(0x1002, max1), 20);
        assert_eq!(
            u32::from_le_bytes(os.mem[off1..off1 + 4].try_into().unwrap()),
            20
        );

        // 3. NOT_SUPPORTED on cmpxchg falls back to RM (None) on REGISTER_WAITER immediate-hit
        //    and 32-bit SET_VALUE without corrupting semaphore values.
        os.wr64(0x1001, 0, 20);
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&20u64.to_le_bytes());
        reg[16..24].copy_from_slice(&25u64.to_le_bytes());
        os.fail_next_cmpxchg = Some(nv_rs_core::rmapi::status::NOT_SUPPORTED);
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d4_0001,
                0x000b_0401,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            None
        );
        assert_eq!(os.rd64(0x1001, 0), 20);

        // 4. REGISTER_WAITER on monitored fence when lower_fast_semsurf_threshold hits BUSY_RETRY:
        //    sets threshold_pending AND schedules an event-service pass immediately.
        os.wr64(0x1001, 0, 20);
        os.wr64(0x1001, 16, u64::MAX);
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&50u64.to_le_bytes());
        reg[16..24].copy_from_slice(&0u64.to_le_bytes());
        TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
        os.fail_next_cmpxchg = Some(nv_rs_core::rmapi::status::BUSY_RETRY);
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d4_0001,
                0x000b_0401,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Acquire), 1);

        // 5. Stale threshold write in update_fast_semsurf_threshold racing a concurrent
        //    REGISTER_WAITER(wait_val=30): FAST_SEMSURF_THRESHOLD_GEN forces retry so
        //    threshold finishes at 30 (NOT u64::MAX!).
        let mut unreg = [0u8; 24];
        unreg[0..8].copy_from_slice(&0u64.to_le_bytes());
        unreg[8..16].copy_from_slice(&50u64.to_le_bytes());
        unreg[16..24].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        fn insert_racing_waiter_30() {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            let mut slot = 0usize;
            while slot < MAX_FAST_SEMSURF_WAITERS && waiters[slot].active {
                slot += 1;
            }
            waiters[slot] = FastSemWaiter::EMPTY;
            waiters[slot].active = true;
            waiters[slot].surf_slot = 0;
            waiters[slot].semsurf_id = 904;
            waiters[slot].gpu = 0x204;
            waiters[slot].client = 0xc1d4_0001;
            waiters[slot].handle = 0x000b_0401;
            waiters[slot].index = 0;
            waiters[slot].wait_val = 30;
            waiters[slot].order = nv_rs_core::rmapi::gpu::next_semsurf_waiter_order();
            FAST_SEMSURF_THRESHOLD_GEN[0].fetch_add(1, Ordering::AcqRel);
            FAST_SEMSURF_WAITER_COUNT.fetch_add(1, Ordering::AcqRel);
        }
        os.on_write_once = Some(insert_racing_waiter_30);
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d4_0001,
                0x000b_0401,
                0x00da_0005,
                &mut unreg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 16), 30);
    }

    #[test]
    fn fast_semsurf_invalidate_protects_rm_threshold_chain_cap_kicks_and_deferred_kcb() {
        use core::sync::atomic::Ordering;

        let _serial = FastSemSurfTestGuard::acquire();
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_FORCE_KCB_FULL.store(false, Ordering::Release);
                purge_deferred_kcbs_gpu(0x205);
            }
        }
        let _reset = Reset;

        let mut os = MockSemOs::new();
        os.wr64(0x1001, 0, 0);
        os.wr64(0x1001, 16, u64::MAX);
        assert!(publish_fast_semsurf_entry(&FastSemSurf {
            active: true,
            monitored_fence: true,
            is_64bit: true,
            atomic_pinned: false,
            client: 0xc1d5_0001,
            handle: 0x000b_0501,
            gpu: 0x205,
            semsurf_id: 905,
            sem_pages: 0x1001,
            sem_size: 256,
            max_pages: 0,
            max_size: 0,
            slots: 4,
            ..FastSemSurf::EMPTY
        }));

        // 1. invalidate_fast_nonstall_table() marks HAS_RM_SEMSURF_OR_MM_WAITERS=true before
        //    RM REGISTER_WAITER lowers threshold; a concurrent fast unregister must NOT clobber
        //    the RM-lowered threshold (12) with u64::MAX.
        extern "C" fn noop_cb(
            _arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            _h: u32,
            _d: u32,
            _st: u32,
        ) {
        }
        let kcb: [u64; 2] = [noop_cb as *const () as usize as u64, 0x1111];
        let mut reg = [0u8; 32];
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&50u64.to_le_bytes());
        reg[16..24].copy_from_slice(&0u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0003,
                &mut reg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 16), 50);

        invalidate_fast_nonstall_table();
        assert!(HAS_RM_SEMSURF_OR_MM_WAITERS.load(Ordering::Acquire));
        os.wr64(0x1001, 16, 12); // RM REGISTER_WAITER lowers threshold during call
        let mut unreg = [0u8; 24];
        unreg[0..8].copy_from_slice(&0u64.to_le_bytes());
        unreg[8..16].copy_from_slice(&50u64.to_le_bytes());
        unreg[16..24].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0005,
                &mut unreg,
                true,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 16), 12);
        HAS_RM_SEMSURF_OR_MM_WAITERS.store(false, Ordering::Release);

        // 2. 5-step chained waiter hits the 4-pass limit with wrote_new=true -> MUST call
        //    schedule_engine_events_now() when kick_async=true so step 5 does not stall!
        //    Register in reverse order so each pass fires exactly one step (5 passes total).
        os.wr64(0x1001, 0, 0);
        for &(wait_v, new_v) in &[(5u64, 6u64), (4, 5), (3, 4), (2, 3), (1, 2)] {
            reg[0..8].copy_from_slice(&0u64.to_le_bytes());
            reg[8..16].copy_from_slice(&wait_v.to_le_bytes());
            reg[16..24].copy_from_slice(&new_v.to_le_bytes());
            reg[24..32].copy_from_slice(&0u64.to_le_bytes());
            assert_eq!(
                fast_semsurf_control_with(
                    0xc1d5_0001,
                    0x000b_0501,
                    0x00da_0003,
                    &mut reg,
                    true,
                    &mut os
                ),
                Some(0)
            );
        }
        TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
        let mut set_v = [0u8; 16];
        set_v[0..8].copy_from_slice(&0u64.to_le_bytes());
        set_v[8..16].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0004,
                &mut set_v,
                true,
                &mut os
            ),
            Some(0)
        );
        // After 4 passes, value reached 5, 5th waiter is still pending, and async kick fired!
        assert_eq!(os.rd64(0x1001, 0), 5);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);
        assert_eq!(TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Acquire), 1);
        // Next scheduled pass drains the 5th waiter to 6 cleanly.
        assert!(pump_fast_semsurf_waiters_inner(
            Some(0x205),
            None,
            true,
            true,
            &mut os
        ));
        assert_eq!(os.rd64(0x1001, 0), 6);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        // 3. Deferred KCB path: non-coalescing for semsurf completions, honors kcb_is_stopped
        //    under FastSemSurfLockGuard, reserves RM headroom, and preserves fast waiters on Full!
        let cb = crate::ga10x_events::PendingKernelCb {
            gpu: 0x205,
            client: 0xc1d5_0001,
            class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX,
            h_event: 0x000b_0501,
            data: 0,
            status: 0,
            callback_fn: 0x1234,
            callback_arg: 0x5678,
            ev_data: [0, 0],
            ev_data_words: 0,
        };
        assert!(!has_deferred_kcbs(0x205));
        let base_free = deferred_kcb_free_slots();
        // 3a. Distinct semsurf completions with identical PendingKernelCb do NOT coalesce.
        assert_eq!(
            defer_kcb_inner(0x205, None, cb, false, true),
            KcbQueueOutcome::Queued
        );
        assert_eq!(
            defer_kcb_inner(0x205, None, cb, false, true),
            KcbQueueOutcome::Queued
        );
        assert_eq!(deferred_kcb_free_slots(), base_free - 2);
        assert!(has_deferred_kcbs(0x205));
        assert!(has_any_deferred_kcbs(Some(0x205)));
        // 3b. Stopped Events rejects insertion under FastSemSurfLockGuard.
        let stopped_ev = crate::ga10x_events::Events::new_stopped_for_test();
        assert_eq!(
            defer_kcb_inner(0x205, Some(&stopped_ev), cb, false, true),
            KcbQueueOutcome::Stopped
        );
        assert_eq!(deferred_kcb_free_slots(), base_free - 2);
        // 3c. Fast-path headroom stops at RM_DEFERRED_KCB_RESERVE while RM path can still use it.
        while deferred_kcb_free_slots() > RM_DEFERRED_KCB_RESERVE {
            assert_eq!(
                defer_kcb_inner(0x205, None, cb, false, true),
                KcbQueueOutcome::Queued
            );
        }
        assert_eq!(
            defer_kcb_inner(0x205, None, cb, false, true),
            KcbQueueOutcome::Full
        );
        assert_eq!(
            defer_kcb_inner(0x205, None, cb, false, false),
            KcbQueueOutcome::Queued
        );
        purge_deferred_kcbs_gpu(0x205);
        assert!(!has_deferred_kcbs(0x205));

        // 4. Full KCB ring + deferred table preserves queued fast waiter (active=true, firing=false)
        //    and kicks async retry; subsequent pump delivers and retires once space opens!
        os.wr64(0x1001, 0, 10);
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&20u64.to_le_bytes());
        reg[16..24].copy_from_slice(&25u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0003,
                &mut reg,
                false,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 20);
        TEST_QUEUED_KCBS.store(0, Ordering::Release);
        TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
        TEST_FORCE_KCB_FULL.store(true, Ordering::Release);
        assert!(!pump_fast_semsurf_waiters_inner(
            Some(0x205),
            None,
            false,
            true,
            &mut os
        ));
        TEST_FORCE_KCB_FULL.store(false, Ordering::Release);
        // Waiter raised value to 25, kept waiter alive for callback retry, and kicked async!
        assert_eq!(os.rd64(0x1001, 0), 25);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);
        assert_eq!(TEST_QUEUED_KCBS.load(Ordering::Acquire), 0);
        assert_eq!(TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Acquire), 1);
        // 4a. Even if a subsequent SET_VALUE lowers the 64-bit slot below wait_val (25 -> 10),
        //     the already-satisfied waiter MUST still deliver its callback on retry!
        set_v[0..8].copy_from_slice(&0u64.to_le_bytes());
        set_v[8..16].copy_from_slice(&10u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0004,
                &mut set_v,
                false,
                &mut os
            ),
            Some(0)
        );
        assert_eq!(os.rd64(0x1001, 0), 10);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(TEST_QUEUED_KCBS.load(Ordering::Acquire), 1);

        // 5. Concurrent UNREGISTER_WAITER while a kernel-callback waiter is firing + Full retry:
        //    UNREGISTER_WAITER returns ST_OBJECT_NOT_FOUND (caller retains ref waiting for
        //    callback), so on Full rollback the pump preserves the callback obligation and
        //    delivers it on the follow-up pump once queue space returns (never leaking the ref).
        static UNREG_NOTIFY_HANDLE: core::sync::atomic::AtomicU64 =
            core::sync::atomic::AtomicU64::new(0);
        UNREG_NOTIFY_HANDLE.store(kcb.as_ptr() as usize as u64, Ordering::Release);
        os.wr64(0x1001, 0, 0);
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&30u64.to_le_bytes());
        reg[16..24].copy_from_slice(&35u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0003,
                &mut reg,
                false,
                &mut os
            ),
            Some(0)
        );
        os.wr64(0x1001, 0, 30);
        TEST_QUEUED_KCBS.store(0, Ordering::Release);
        TEST_FORCE_KCB_FULL.store(true, Ordering::Release);
        os.on_cmpxchg_mut_once = Some(|_mem, _max| {
            let mut u = [0u8; 24];
            u[0..8].copy_from_slice(&0u64.to_le_bytes());
            u[8..16].copy_from_slice(&30u64.to_le_bytes());
            u[16..24].copy_from_slice(&UNREG_NOTIFY_HANDLE.load(Ordering::Acquire).to_le_bytes());
            let mut dummy_os = MockSemOs::new();
            assert_eq!(
                fast_semsurf_control_with(
                    0xc1d5_0001,
                    0x000b_0501,
                    0x00da_0005,
                    &mut u,
                    false,
                    &mut dummy_os
                ),
                Some(ST_OBJECT_NOT_FOUND)
            );
        });
        assert!(!pump_fast_semsurf_waiters_inner(
            Some(0x205),
            None,
            false,
            true,
            &mut os
        ));
        TEST_FORCE_KCB_FULL.store(false, Ordering::Release);
        // Pump preserved the callback waiter on Full and delivers it on retry!
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);
        assert_eq!(TEST_QUEUED_KCBS.load(Ordering::Acquire), 0);
        assert!(pump_fast_semsurf_waiters_inner(
            Some(0x205),
            None,
            false,
            true,
            &mut os
        ));
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(TEST_QUEUED_KCBS.load(Ordering::Acquire), 1);

        // 6. Reused waiter slot after unpublish MUST reset `satisfied` and `cancel_requested`:
        //    poison slot 0 inactive with satisfied=true, register a waiter with wait_val=100
        //    while slot value is 0 -> next pump MUST NOT spuriously fire it!
        TEST_QUEUED_KCBS.store(0, Ordering::Release);
        {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            waiters[0].active = false;
            waiters[0].satisfied = true;
            waiters[0].cancel_requested = true;
        }
        os.wr64(0x1001, 0, 0);
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&100u64.to_le_bytes());
        reg[16..24].copy_from_slice(&0u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0003,
                &mut reg,
                false,
                &mut os
            ),
            Some(0)
        );
        assert!(!pump_fast_semsurf_waiters_inner(
            Some(0x205),
            None,
            false,
            true,
            &mut os
        ));
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);
        assert_eq!(TEST_QUEUED_KCBS.load(Ordering::Acquire), 0);

        // 7. Overflowed fast table: fast UNREGISTER_WAITER returns None (RM fallback) WITHOUT
        //    removing or marking a fast waiter (RM-locked `pre_semsurf_unregister_with` handles
        //    cross-table order arbitration and atomic firing-waiter cancel marking).
        {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            waiters[0].firing = true;
        }
        FAST_SEMSURF_WAITERS_OVERFLOWED.store(true, Ordering::Release);
        let mut u = [0u8; 24];
        u[0..8].copy_from_slice(&0u64.to_le_bytes());
        u[8..16].copy_from_slice(&100u64.to_le_bytes());
        u[16..24].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(
                0xc1d5_0001,
                0x000b_0501,
                0x00da_0005,
                &mut u,
                false,
                &mut os
            ),
            None
        );
        {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &*core::ptr::addr_of!(FAST_SEMSURF_WAITERS) };
            assert!(waiters[0].active && waiters[0].firing && !waiters[0].cancel_requested);
        }
        FAST_SEMSURF_WAITERS_OVERFLOWED.store(false, Ordering::Release);
    }

    #[test]
    fn fast_semsurf_overflow_cross_table_fifo_and_atomic_firing_cancel() {
        use core::sync::atomic::Ordering;
        use nv_rs_abi::{CardInfo, NvStatus, PciInfo};
        use nv_rs_core::rmapi::client::UserWrites;
        use nv_rs_core::rmapi::gpu::{GpuFacts, Kind, SemSurfWaiter};
        use nv_rs_core::rmapi::memory::{self, MappingContext, OsMemory, OsToken};
        use nv_rs_core::rmapi::node::Call;
        use nv_rs_core::rmapi::server::Caller;
        use nv_rs_core::rmapi::system::Gpu;
        use nv_rs_core::rmapi::{escape, status};

        struct RmTestOs {
            next_tok: u64,
            sem_buf: [u8; 4096],
        }
        impl OsMemory for RmTestOs {
            fn alloc_pages(
                &mut self,
                _: u32,
                _: u64,
                _: u64,
                _: bool,
                _: u32,
                _: i32,
            ) -> Result<OsToken, NvStatus> {
                self.next_tok += 1;
                Ok(self.next_tok)
            }
            fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
            fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
                Ok(())
            }
            fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
            fn user_map(
                &mut self,
                _: OsToken,
                _: u64,
                _: u32,
                _: u64,
                _: u32,
            ) -> Result<u64, NvStatus> {
                Ok(0x1000)
            }
            fn user_unmap(&mut self, _: OsToken, _: u64) {}
            fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
                Some(0)
            }
            fn add_context(&mut self, _: &MappingContext) -> NvStatus {
                status::OK
            }
            fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
            fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn register_user_pages(
                &mut self,
                _: u32,
                _: OsToken,
                _: u64,
                _: bool,
            ) -> Result<OsToken, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
            fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
                status::OK
            }
            fn flush_gpu_cache(&mut self, _: u32) {}
            fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn unmap_video(&mut self, _: u32, _: u64) {}
            fn map_register(
                &mut self,
                _: u32,
                _: u64,
                _: u64,
                _: bool,
                _: i32,
            ) -> Result<u64, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn kernel_read_u64_status(
                &mut self,
                _: u32,
                _: OsToken,
                offset: u64,
            ) -> Result<u64, NvStatus> {
                let off = offset as usize;
                self.sem_buf
                    .get(off..off + 8)
                    .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
                    .ok_or(status::INVALID_ARGUMENT)
            }
            fn kernel_write(
                &mut self,
                _: u32,
                _: OsToken,
                offset: u64,
                bytes: &[u8],
            ) -> NvStatus {
                let off = offset as usize;
                let Some(dst) = self.sem_buf.get_mut(off..off + bytes.len()) else {
                    return status::INVALID_ARGUMENT;
                };
                dst.copy_from_slice(bytes);
                status::OK
            }
        }

        let _test_guard = FastSemSurfTestGuard::acquire();
        let mut node = std::boxed::Box::new(Node::new());
        let pci_id = (0x2208u32 << 16) | 0x10de;
        let gpu = Gpu {
            card: CardInfo {
                valid: 0,
                pci_info: PciInfo {
                    domain: 0,
                    bus: 0x02,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x2208,
                },
                gpu_id: 0x206,
                interrupt_line: 0xd3,
                reg_address: 0xa900_0000,
                reg_size: 0x100_0000,
                fb_address: 0x3870_0000_0000,
                fb_size: 0x6_0000_0000,
                minor_number: 0,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(GpuFacts::new(0x1720_00a1, pci_id, pci_id, 0xa1)),
            opens: 0,
        };
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();

        let mut rm_os = RmTestOs {
            next_tok: 0x2000,
            sem_buf: [0u8; 4096],
        };
        let mut engine = nv_rs_core::rmapi::channel::NoEngine;
        let mut writes = UserWrites::default();
        let owner = KERNEL_MODESET_OWNER;
        let caller = Caller {
            owner,
            admin: true,
            pid: 0,
            gpu_access: 1,
            pinned: false,
        };
        let alloc_obj = |n: &mut Node,
                         o: &mut RmTestOs,
                         e: &mut nv_rs_core::rmapi::channel::NoEngine,
                         cli: u32,
                         par: u32,
                         h: u32,
                         cls: u32,
                         p: &mut [u8],
                         w: &mut UserWrites|
         -> u32 {
            let mut top = [0u8; 48];
            top[0..4].copy_from_slice(&cli.to_le_bytes());
            top[4..8].copy_from_slice(&par.to_le_bytes());
            top[8..12].copy_from_slice(&h.to_le_bytes());
            top[12..16].copy_from_slice(&cls.to_le_bytes());
            if !p.is_empty() {
                top[16..24].copy_from_slice(&1u64.to_le_bytes());
                top[32..36].copy_from_slice(&(p.len() as u32).to_le_bytes());
            }
            let call = Call {
                caller,
                escape: escape::RM_ALLOC,
                control_node: true,
            };
            assert_eq!(n.execute_full(o, e, &call, &mut top, p, &mut [], w), 0);
            u32::from_le_bytes(top[40..44].try_into().unwrap())
        };

        let mut root_top = [0u8; 48];
        let root_call = Call {
            caller,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(
                &mut rm_os,
                &mut engine,
                &root_call,
                &mut root_top,
                &mut [],
                &mut [],
                &mut writes
            ),
            0
        );
        assert_eq!(u32::from_le_bytes(root_top[40..44].try_into().unwrap()), 0);
        let client = u32::from_le_bytes(root_top[8..12].try_into().unwrap());
        let mut dev_p = [0u8; 56];
        dev_p[0..4].copy_from_slice(&0u32.to_le_bytes());
        dev_p[4..8].copy_from_slice(&client.to_le_bytes());
        dev_p[48] = 2;
        assert_eq!(
            alloc_obj(&mut node, &mut rm_os, &mut engine, client, client, 0x101, 0x80, &mut dev_p, &mut writes),
            0
        );
        assert_eq!(
            alloc_obj(&mut node, &mut rm_os, &mut engine, client, 0x101, 0x102, 0x2080, &mut [0; 4], &mut writes),
            0
        );
        let mut sys_p = [0u8; memory::PARAMS];
        sys_p[0..4].copy_from_slice(&0x7368_696du32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
        sys_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(
            alloc_obj(
                &mut node,
                &mut rm_os,
                &mut engine,
                client,
                0x101,
                0x103,
                memory::CLASS_SYSTEM,
                &mut sys_p,
                &mut writes
            ),
            0
        );
        let mut ss_p = [0u8; 16];
        ss_p[0..4].copy_from_slice(&0x103u32.to_le_bytes());
        ss_p[4..8].copy_from_slice(&0x103u32.to_le_bytes());
        assert_eq!(
            alloc_obj(&mut node, &mut rm_os, &mut engine, client, 0x102, 0x104, 0x00da, &mut ss_p, &mut writes),
            0
        );

        let entry = node.classes.find(client, 0x104).unwrap();
        assert_eq!(entry.kind, Kind::SemaphoreSurface);
        let rec = node.classes.find_semsurf(entry.instance).unwrap();
        let slots = node.classes.semsurf_slot_count(&rec).unwrap();

        let mut fast_os = MockSemOs::new();
        assert!(publish_fast_semsurf_entry(&FastSemSurf {
            active: true,
            same_as_sem: rec.same_as_sem,
            is_64bit: rec.is_64bit,
            monitored_fence: rec.monitored_fence,
            atomic_pinned: false,
            client,
            handle: 0x104,
            parent: 0x102,
            device: 0x101,
            semsurf_id: rec.id,
            gpu: rec.gpu,
            sem_pages: 0x1001,
            sem_size: 0x1000,
            max_pages: 0,
            max_size: 0,
            slots,
        }));

        // A. Older RM waiter (wait=10, new=11) + newer fast waiter (wait=10, new=12):
        //    overflowed unregister MUST defer to RM so older RM waiter (11) is removed,
        //    leaving newer fast waiter (12) intact.
        let mk_rm_waiter = |wait_val: u64, new_val: u64| SemSurfWaiter {
            semsurf_id: rec.id,
            gpu: rec.gpu,
            client,
            handle: 0x104,
            index: 0,
            wait_val,
            new_val,
            notify_handle: 0,
            callback_fn: 0,
            callback_arg: 0,
            os_record: 0,
            order: 0,
            threshold_pending: false,
        };
        assert_eq!(
            node.classes
                .register_semsurf_waiter(&rec, mk_rm_waiter(10, 11), &mut rm_os),
            status::OK
        );
        let mut reg = [0u8; 32];
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&10u64.to_le_bytes());
        reg[16..24].copy_from_slice(&12u64.to_le_bytes());
        reg[24..32].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(client, 0x104, 0x00da_0003, &mut reg, false, &mut fast_os),
            Some(0)
        );
        FAST_SEMSURF_WAITERS_OVERFLOWED.store(true, Ordering::Release);
        let mut unreg = [0u8; 24];
        unreg[0..8].copy_from_slice(&0u64.to_le_bytes());
        unreg[8..16].copy_from_slice(&10u64.to_le_bytes());
        unreg[16..24].copy_from_slice(&0u64.to_le_bytes());
        // Fast path defers when overflowed; RM-locked arbitration defers to RM because RM is older.
        assert_eq!(
            fast_semsurf_control_with(client, 0x104, 0x00da_0005, &mut unreg, false, &mut fast_os),
            None
        );
        assert_eq!(
            pre_semsurf_unregister_with(&node, owner, client, 0x104, &unreg, &mut fast_os),
            None
        );
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);
        assert!(node.classes.remove_semsurf_waiter(client, rec.id, 0, 10, 0));
        // Now only the newer fast waiter (new=12) remains: next unregister removes it!
        assert_eq!(
            pre_semsurf_unregister_with(&node, owner, client, 0x104, &unreg, &mut fast_os),
            Some(0)
        );
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        // B. Older fast waiter (wait=20, new=21) + newer RM waiter (wait=20, new=22):
        //    pre_semsurf_unregister_with removes the older fast waiter (21), leaving RM (22).
        reg[8..16].copy_from_slice(&20u64.to_le_bytes());
        reg[16..24].copy_from_slice(&21u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(client, 0x104, 0x00da_0003, &mut reg, false, &mut fast_os),
            Some(0)
        );
        assert_eq!(
            node.classes
                .register_semsurf_waiter(&rec, mk_rm_waiter(20, 22), &mut rm_os),
            status::OK
        );
        unreg[8..16].copy_from_slice(&20u64.to_le_bytes());
        assert_eq!(
            pre_semsurf_unregister_with(&node, owner, client, 0x104, &unreg, &mut fast_os),
            Some(0)
        );
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);
        assert!(node.classes.has_semsurf_waiters());
        assert!(node.classes.remove_semsurf_waiter(client, rec.id, 0, 20, 0));

        // C. Firing fast waiter under overflow:
        //    C1: when RM also has a same-key waiter, pre_semsurf_unregister_with defers to RM
        //        WITHOUT marking the firing fast waiter canceled.
        reg[8..16].copy_from_slice(&30u64.to_le_bytes());
        reg[16..24].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(client, 0x104, 0x00da_0003, &mut reg, false, &mut fast_os),
            Some(0)
        );
        let firing_ord = {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            waiters[0].firing = true;
            waiters[0].order
        };
        assert_eq!(
            node.classes
                .register_semsurf_waiter(&rec, mk_rm_waiter(30, 0), &mut rm_os),
            status::OK
        );
        unreg[8..16].copy_from_slice(&30u64.to_le_bytes());
        assert_eq!(
            pre_semsurf_unregister_with(&node, owner, client, 0x104, &unreg, &mut fast_os),
            None
        );
        {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &*core::ptr::addr_of!(FAST_SEMSURF_WAITERS) };
            assert!(!waiters[0].cancel_requested);
        }
        assert!(node.classes.remove_semsurf_waiter(client, rec.id, 0, 30, 0));

        //    C2: once no RM waiter matches, pre_semsurf_unregister_with atomically marks the
        //        firing fast waiter canceled and returns ST_OBJECT_NOT_FOUND (zero gap); rollback
        //        then retires it immediately.
        assert_eq!(
            pre_semsurf_unregister_with(&node, owner, client, 0x104, &unreg, &mut fast_os),
            Some(ST_OBJECT_NOT_FOUND)
        );
        assert!(rollback_firing_waiter(0, firing_ord, false));
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        //    C3: if rollback ran BEFORE pre_semsurf_unregister_with, unregister sees it as
        //        non-firing and removes it cleanly returning Some(0).
        assert_eq!(
            fast_semsurf_control_with(client, 0x104, 0x00da_0003, &mut reg, false, &mut fast_os),
            Some(0)
        );
        let ord2 = {
            let _guard = FastSemSurfLockGuard::acquire();
            let waiters = unsafe { &mut *core::ptr::addr_of_mut!(FAST_SEMSURF_WAITERS) };
            waiters[0].firing = true;
            waiters[0].order
        };
        assert!(!rollback_firing_waiter(0, ord2, false));
        assert_eq!(
            pre_semsurf_unregister_with(&node, owner, client, 0x104, &unreg, &mut fast_os),
            Some(0)
        );
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);

        // D. has_async_waiters() keeps OVERFLOWED while RM waiters remain and resets it once
        //    all RM waiters drain.
        assert_eq!(
            node.classes
                .register_semsurf_waiter(&rec, mk_rm_waiter(40, 0), &mut rm_os),
            status::OK
        );
        FAST_SEMSURF_WAITERS_OVERFLOWED.store(true, Ordering::Release);
        assert!(has_async_waiters(&node));
        assert!(FAST_SEMSURF_WAITERS_OVERFLOWED.load(Ordering::Acquire));
        assert!(node.classes.remove_semsurf_waiter(client, rec.id, 0, 40, 0));
        assert!(has_async_waiters(&node)); // fast surface still published
        assert!(!FAST_SEMSURF_WAITERS_OVERFLOWED.load(Ordering::Acquire));
    }

    std::thread_local! {
        static POSTED_FILES: std::cell::RefCell<std::vec::Vec<u64>> =
            const { std::cell::RefCell::new(std::vec::Vec::new()) };
        static POSTED_EVENT_DATA: std::cell::RefCell<std::vec::Vec<(u64, u32, u32, u32, u16)>> =
            const { std::cell::RefCell::new(std::vec::Vec::new()) };
        static EVENT_DATA_QUEUE_FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static EVENTS_LATER_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn event_data_queue_fail() -> bool {
        EVENT_DATA_QUEUE_FAIL.with(|f| f.get())
    }

    pub(super) fn record_posted_file(owner: u64) {
        POSTED_FILES.with(|files| files.borrow_mut().push(owner));
    }

    pub(super) fn record_posted_event_data(
        owner: u64,
        h_object: u32,
        notify_index: u32,
        info32: u32,
        info16: u16,
    ) {
        POSTED_EVENT_DATA.with(|evs| {
            evs.borrow_mut()
                .push((owner, h_object, notify_index, info32, info16))
        });
    }

    pub(super) fn record_events_later() {
        EVENTS_LATER_CALLS.with(|n| n.set(n.get() + 1));
    }

    fn take_posted_files() -> std::vec::Vec<u64> {
        POSTED_FILES.with(|files| core::mem::take(&mut *files.borrow_mut()))
    }

    fn take_posted_event_data() -> std::vec::Vec<(u64, u32, u32, u32, u16)> {
        POSTED_EVENT_DATA.with(|evs| core::mem::take(&mut *evs.borrow_mut()))
    }

    fn take_events_later_calls() -> u32 {
        EVENTS_LATER_CALLS.with(|n| n.replace(0))
    }

    fn insert_test_ctxdma<const N: usize, A: nv_rs_core::rmapi::slab::RmAlloc>(
        classes: &mut nv_rs_core::rmapi::gpu::GpuClasses<N, A>,
        client: u32,
        gpu: u32,
        handle: u32,
    ) -> u64 {
        classes
            .insert_entry(nv_rs_core::rmapi::gpu::Entry {
                client,
                handle,
                parent: client,
                kind: nv_rs_core::rmapi::gpu::Kind::ContextDma,
                gpu_id: gpu,
                instance: 0,
                cache_instance: None,
                watchdog: nv_rs_core::rmapi::providers::kernel_rc::Requests::default(),
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
                resource_locks: [0; 3],
            })
            .unwrap();
        classes.context_dma_object_id(client, handle).unwrap()
    }

    #[test]
    fn set_error_notifier_notifies_ctxdma_index0_listeners_only_on_success() {
        use nv_rs_core::rmapi::channel::NoEngine;
        use nv_rs_core::rmapi::event::{Request, Source, CLASS_KERNEL_CALLBACK_EX, CLASS_OS_EVENT};

        extern "C" fn record_kcb(
            arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            h_event: u32,
            data: u32,
            _status: u32,
        ) {
            let log = unsafe { &*(arg as *const [core::sync::atomic::AtomicU32; 2]) };
            log[0].store(h_event, core::sync::atomic::Ordering::Relaxed);
            log[1].store(data, core::sync::atomic::Ordering::Relaxed);
        }

        let gpu = 1u32;
        let client = 0xc1d0_0001u32;
        let other_client = 0xc1d0_0002u32;
        let ctxdma = 0x2000_0001u32;
        let other_ctxdma = 0x2000_0002u32;
        let channel = 0xc36f_0001u32;
        let owner = 1u64;
        let os_file_idx0 = 0xaaaa_0001u64;
        let os_file_idx1 = 0xaaaa_0002u64;
        let os_file_other_src = 0xaaaa_0003u64;
        let os_file_other_client = 0xaaaa_0004u64;
        let os_file_idx0_data = 0xaaaa_0005u64;

        let mut node = Node::new();
        let ctxdma_id = insert_test_ctxdma(&mut node.classes, client, gpu, ctxdma);
        for (c, fd, file) in [
            (client, 10u32, os_file_idx0),
            (client, 11, os_file_idx1),
            (client, 12, os_file_other_src),
            (other_client, 13, os_file_other_client),
            (client, 14, os_file_idx0_data),
        ] {
            let mut esc = [0u8; 16];
            wr(&mut esc, 0, c);
            wr(&mut esc, 4, 0x0080_0001);
            wr(&mut esc, 8, fd);
            node.classes.events.alloc_os_event(file, &mut esc).unwrap();
            assert_eq!(rd(&esc, 12), 0);
        }

        let lookup_source = |_src: u32| Some((Source::Notifier, gpu));
        let mut register_os = |c: u32, h: u32, src: u32, idx: u32, fd: u32| {
            let mut p = [0u8; 24];
            wr(&mut p, 0, c);
            wr(&mut p, 4, src);
            wr(&mut p, 8, CLASS_OS_EVENT);
            wr(&mut p, 12, idx);
            p[16..20].copy_from_slice(&fd.to_le_bytes());
            assert_eq!(
                node.classes
                    .events
                    .construct(
                        &mut Request {
                            client: c,
                            handle: h,
                            class: CLASS_OS_EVENT,
                            kernel: false,
                            kernel_cb_ex: None,
                            params: &mut p,
                        },
                        &lookup_source,
                    )
                    .0,
                0
            );
        };
        // Index-0 OS event with FLAG_WITHOUT_EVENT_DATA -> wake-only dataless post.
        register_os(
            client,
            0xe000_0001,
            ctxdma,
            nv_rs_core::rmapi::event::FLAG_WITHOUT_EVENT_DATA,
            10,
        );
        // Index-0 data-bearing OS event (without FLAG_WITHOUT_EVENT_DATA) -> queued NvUnixEvent.
        register_os(client, 0xe000_0006, ctxdma, 0, 14);
        // Index-1 OS event on same ctxdma -> must NOT fire.
        register_os(client, 0xe000_0002, ctxdma, 1, 11);
        // Index-0 OS event on different ctxdma -> must NOT fire.
        register_os(client, 0xe000_0003, other_ctxdma, 0, 12);
        // Index-0 OS event on different client -> must NOT fire.
        register_os(other_client, 0xe000_0004, ctxdma, 0, 13);

        // Index-0 kernel callback event on matching client/ctxdma -> must queue KCB with data = ctxdma.
        let kcb_fired = [
            core::sync::atomic::AtomicU32::new(0),
            core::sync::atomic::AtomicU32::new(0),
        ];
        let mut p_kcb = [0u8; 24];
        wr(&mut p_kcb, 0, client);
        wr(&mut p_kcb, 4, ctxdma);
        wr(&mut p_kcb, 8, CLASS_KERNEL_CALLBACK_EX);
        wr(&mut p_kcb, 12, 0);
        assert_eq!(
            node.classes
                .events
                .construct(
                    &mut Request {
                        client,
                        handle: 0xe000_0005,
                        class: CLASS_KERNEL_CALLBACK_EX,
                        kernel: true,
                        kernel_cb_ex: Some((
                            record_kcb as *const () as usize as u64,
                            kcb_fired.as_ptr() as usize as u64,
                        )),
                        params: &mut p_kcb,
                    },
                    &lookup_source,
                )
                .0,
            0
        );

        let _ = take_posted_files();
        let _ = take_posted_event_data();
        let _ = take_events_later_calls();
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = ga10x::get(gpu).unwrap();
                assert_eq!(
                    notify_error_notifier_listeners(
                        g,
                        gpu,
                        &node.classes,
                        client,
                        ctxdma,
                        ctxdma_id,
                    ),
                    0
                );
                assert_eq!(take_posted_files(), std::vec![os_file_idx0]);
                assert_eq!(
                    take_posted_event_data(),
                    std::vec![(os_file_idx0_data, 0xe000_0006, 0, 0, 0)]
                );
                assert!(g.ev.has_pending_kcb());
                assert_eq!(take_events_later_calls(), 1);
                g.ev.dispatch_kernel_cbs();
                assert_eq!(
                    kcb_fired[0].load(core::sync::atomic::Ordering::Relaxed),
                    0xe000_0005
                );
                assert_eq!(
                    kcb_fired[1].load(core::sync::atomic::Ordering::Relaxed),
                    ctxdma
                );
                assert!(!g.ev.has_pending_kcb());

                // Repeated error-notifier notifications queue distinct data-bearing records
                // without coalescing.
                assert_eq!(
                    notify_error_notifier_listeners(
                        g,
                        gpu,
                        &node.classes,
                        client,
                        ctxdma,
                        ctxdma_id,
                    ),
                    0
                );
                assert_eq!(
                    notify_error_notifier_listeners(
                        g,
                        gpu,
                        &node.classes,
                        client,
                        ctxdma,
                        ctxdma_id,
                    ),
                    0
                );
                assert_eq!(
                    take_posted_event_data(),
                    std::vec![
                        (os_file_idx0_data, 0xe000_0006, 0, 0, 0),
                        (os_file_idx0_data, 0xe000_0006, 0, 0, 0),
                    ]
                );
                let _ = take_posted_files();
                let _ = take_events_later_calls();
                g.ev.dispatch_kernel_cbs();

                // Queue admission failure (OOM or full event queue) must report ST_NO_MEMORY
                // while still delivering to sibling listeners.
                EVENT_DATA_QUEUE_FAIL.with(|f| f.set(true));
                let fail_st = notify_error_notifier_listeners(
                    g,
                    gpu,
                    &node.classes,
                    client,
                    ctxdma,
                    ctxdma_id,
                );
                EVENT_DATA_QUEUE_FAIL.with(|f| f.set(false));
                assert_eq!(fail_st, ST_NO_MEMORY);
                assert_eq!(take_posted_files(), std::vec![os_file_idx0]);
                assert!(take_posted_event_data().is_empty());
                let _ = take_events_later_calls();
                g.ev.dispatch_kernel_cbs();

                // FIFO trigger path passes data = 0 to CLASS_KERNEL_CALLBACK_EX.
                let kcb_event = node
                    .classes
                    .events
                    .events
                    .iter()
                    .flatten()
                    .find(|e| e.handle == 0xe000_0005)
                    .copied()
                    .unwrap();
                let mut ring_full = false;
                let mut queued = false;
                assert!(deliver_matched_event(
                    g,
                    gpu,
                    &node.classes.events,
                    &kcb_event,
                    0,
                    &mut ring_full,
                    &mut queued,
                ));
                g.ev.dispatch_kernel_cbs();
                assert_eq!(
                    kcb_fired[1].load(core::sync::atomic::Ordering::Relaxed),
                    0
                );

                // Freeing ContextDma `ctxdma` and allocating a new ContextDma with the same handle
                // must NOT notify listeners attached to the replacement object via stale `ctxdma_id`.
                assert!(node.classes.remove_entry(client, ctxdma).is_some());
                let reused_ctxdma_id = insert_test_ctxdma(&mut node.classes, client, gpu, ctxdma);
                assert_ne!(reused_ctxdma_id, ctxdma_id);
                assert_eq!(
                    notify_error_notifier_listeners(
                        g,
                        gpu,
                        &node.classes,
                        client,
                        ctxdma,
                        ctxdma_id,
                    ),
                    0
                );
                assert!(take_posted_files().is_empty());
                assert!(take_posted_event_data().is_empty());
                assert!(!g.ev.has_pending_kcb());
                assert_eq!(take_events_later_calls(), 0);

                // End-to-end pre() path on a channel with missing notifier (err_pa == 0) must fail
                // with ST_OBJECT_NOT_FOUND and never notify ContextDma listeners.
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    object: client,
                    ..EMPTY
                }));
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: client,
                    object: channel,
                    class: 0xc56f,
                    ..EMPTY
                }));
                objs::seed_test_channel(g, client, channel, 0x3000_0001, ctxdma);
                let mut top = [0; 32];
                wr(&mut top, 0, client);
                wr(&mut top, 4, channel);
                wr(&mut top, 8, fw::CMD_CHANNEL_SET_ERROR_NOTIFIER);
                wr(&mut top, 24, 1);
                let mut params = [0u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut top,
                        &mut params,
                        &mut []
                    ),
                    Some(0)
                );
                assert_eq!(rd(&top, 28), ST_OBJECT_NOT_FOUND);
                assert!(take_posted_files().is_empty());
                assert!(!g.ev.has_pending_kcb());
                assert_eq!(take_events_later_calls(), 0);
                drop_client(gpu, client);
            });
        });
    }

    #[test]
    fn set_error_notifier_retains_more_than_768_kernel_callbacks_across_flushes() {
        use nv_rs_core::rmapi::event::{Request, Source, CLASS_KERNEL_CALLBACK_EX};

        extern "C" fn count_kcb(
            arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            _h_event: u32,
            _data: u32,
            _status: u32,
        ) {
            let count = unsafe { &*(arg as *const core::sync::atomic::AtomicU32) };
            count.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }

        let gpu = 1u32;
        let client = 0xc1d0_0010u32;
        let ctxdma = 0x2000_0010u32;
        let total = 1100u32;
        let delivered = core::sync::atomic::AtomicU32::new(0);
        let mut node = Node::new();
        let ctxdma_id = insert_test_ctxdma(&mut node.classes, client, gpu, ctxdma);
        let lookup_source = |_src: u32| Some((Source::Notifier, gpu));

        for i in 0..total {
            let mut p = [0u8; 24];
            wr(&mut p, 0, client);
            wr(&mut p, 4, ctxdma);
            wr(&mut p, 8, CLASS_KERNEL_CALLBACK_EX);
            wr(&mut p, 12, 0);
            assert_eq!(
                node.classes
                    .events
                    .construct(
                        &mut Request {
                            client,
                            handle: 0xe100_0000 + i,
                            class: CLASS_KERNEL_CALLBACK_EX,
                            kernel: true,
                            kernel_cb_ex: Some((
                                count_kcb as *const () as usize as u64,
                                (&delivered as *const core::sync::atomic::AtomicU32) as usize
                                    as u64,
                            )),
                            params: &mut p,
                        },
                        &lookup_source,
                    )
                    .0,
                0
            );
        }

        let _ = take_events_later_calls();
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = ga10x::get(gpu).unwrap();
                assert_eq!(
                    notify_error_notifier_listeners(
                        g,
                        gpu,
                        &node.classes,
                        client,
                        ctxdma,
                        ctxdma_id,
                    ),
                    0
                );
                assert_eq!(take_events_later_calls(), 1);
                assert!(has_deferred_kcbs(gpu));
                let mut passes = 0u32;
                loop {
                    passes += 1;
                    assert!(passes <= 8, "overflowed callbacks did not drain in time");
                    let mut modeset_out = [crate::ga10x_events::PendingModeset {
                        gpu_id: 0,
                        vblank_heads: 0,
                        plug_mask: 0,
                        unplug_mask: 0,
                    }; 4];
                    // Drive retry() with g.ev.on == false (no post_now IRQ pass) to verify
                    // overflowed callbacks still flush and dispatch outside RM locks.
                    let count = crate::ga10x_events::retry(
                        |_, _| panic!("post_now must not run while ev.on is false"),
                        &mut modeset_out,
                    );
                    for &pm in &modeset_out[..count] {
                        crate::ga10x_events::dispatch_one_modeset(pm);
                    }
                    if !has_deferred_kcbs(gpu) && !g.ev.has_pending_kcb() {
                        break;
                    }
                }
                assert!(!has_deferred_kcbs(gpu));
                assert_eq!(
                    delivered.load(core::sync::atomic::Ordering::Relaxed),
                    total
                );
            });
        });
    }

    #[test]
    fn cross_gpu_error_notifier_callback_cancels_across_all_active_rings() {
        use nv_rs_core::rmapi::event::{Request, Source, CLASS_KERNEL_CALLBACK_EX};

        extern "C" fn record_kcb(
            arg: *mut core::ffi::c_void,
            _ev: *mut core::ffi::c_void,
            h_event: u32,
            _data: u32,
            _status: u32,
        ) {
            let slot = unsafe { &*(arg as *const core::sync::atomic::AtomicU32) };
            slot.fetch_add(h_event, core::sync::atomic::Ordering::Relaxed);
        }

        let gpu_a = 1u32;
        let gpu_b = 2u32;
        let client = 0xc1d0_0022u32;
        let ctxdma_b = 0x2000_0022u32;
        let ctxdma_a = 0x2000_0023u32;
        let ev_cross_ring = 0xe200_0001u32;
        let ev_cross_deferred = 0xe200_0002u32;
        let ev_same_a = 0xe200_0003u32;
        let fired_cross = core::sync::atomic::AtomicU32::new(0);
        let fired_same = core::sync::atomic::AtomicU32::new(0);

        let mut node = Node::new();
        let ctxdma_b_id = insert_test_ctxdma(&mut node.classes, client, gpu_b, ctxdma_b);
        let ctxdma_a_id = insert_test_ctxdma(&mut node.classes, client, gpu_a, ctxdma_a);

        let register = |node: &mut Node,
                        source: u32,
                        source_gpu: u32,
                        handle: u32,
                        counter: &core::sync::atomic::AtomicU32| {
            let lookup = |_src: u32| Some((Source::Notifier, source_gpu));
            let mut p = [0u8; 24];
            wr(&mut p, 0, client);
            wr(&mut p, 4, source);
            wr(&mut p, 8, CLASS_KERNEL_CALLBACK_EX);
            wr(&mut p, 12, 0);
            assert_eq!(
                node.classes
                    .events
                    .construct(
                        &mut Request {
                            client,
                            handle,
                            class: CLASS_KERNEL_CALLBACK_EX,
                            kernel: true,
                            kernel_cb_ex: Some((
                                record_kcb as *const () as usize as u64,
                                (counter as *const core::sync::atomic::AtomicU32) as usize as u64,
                            )),
                            params: &mut p,
                        },
                        &lookup,
                    )
                    .0,
                0
            );
        };
        register(&mut node, ctxdma_b, gpu_b, ev_cross_ring, &fired_cross);
        register(&mut node, ctxdma_a, gpu_a, ev_same_a, &fired_same);

        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_two_test_control_gpus(gpu_a, gpu_b, gsp, || {
                let g_a = ga10x::get(gpu_a).unwrap();
                assert!(ga10x::get(gpu_b).is_some());

                // Queue cross-GPU listener (source on GPU B) onto GPU A's ring, plus a same-GPU
                // listener on GPU A and a deferred cross-GPU callback tagged with GPU A.
                assert_eq!(
                    notify_error_notifier_listeners(
                        g_a,
                        gpu_a,
                        &node.classes,
                        client,
                        ctxdma_b,
                        ctxdma_b_id,
                    ),
                    0
                );
                assert_eq!(
                    notify_error_notifier_listeners(
                        g_a,
                        gpu_a,
                        &node.classes,
                        client,
                        ctxdma_a,
                        ctxdma_a_id,
                    ),
                    0
                );
                let mut ring_full = true;
                assert!(queue_or_defer_kcb_inner(
                    g_a,
                    gpu_a,
                    crate::ga10x_events::PendingKernelCb {
                        gpu: gpu_a,
                        client,
                        class: CLASS_KERNEL_CALLBACK_EX,
                        h_event: ev_cross_deferred,
                        data: 0,
                        status: 0,
                        callback_fn: record_kcb as *const () as usize as u64,
                        callback_arg: (&fired_cross as *const core::sync::atomic::AtomicU32)
                            as usize as u64,
                        ev_data: [0, 0],
                        ev_data_words: 0,
                    },
                    &mut ring_full,
                    true,
                ));
                assert!(has_deferred_kcbs(gpu_a));

                // Source destruction cancels using ev.gpu_id (GPU B); both the ring callback on
                // GPU A and the deferred callback on GPU A must be cancelled, while same-GPU
                // delivery on GPU A remains intact.
                cancel_kernel_event(gpu_b, client, ev_cross_ring);
                cancel_kernel_event(gpu_b, client, ev_cross_deferred);
                assert!(!has_deferred_kcbs(gpu_a));

                assert!(flush_deferred_kcbs(g_a, gpu_a));
                g_a.ev.dispatch_kernel_cbs();
                assert_eq!(fired_cross.load(core::sync::atomic::Ordering::Relaxed), 0);
                assert_eq!(
                    fired_same.load(core::sync::atomic::Ordering::Relaxed),
                    ev_same_a
                );
            });
        });
    }

    #[test]
    fn purge_deferred_kcbs_scoped_preserves_unauthorized_gpu_overflow() {
        use nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu_a = 0x51a0u32;
        let gpu_b = 0x51b0u32;
        let client = 0xc1d0_5100u32;
        purge_deferred_kcbs_gpu(gpu_a);
        purge_deferred_kcbs_gpu(gpu_b);

        let make_cb = |h_event: u32| crate::ga10x_events::PendingKernelCb {
            gpu: gpu_a,
            client,
            class: CLASS_KERNEL_CALLBACK_EX,
            h_event,
            data: 0,
            status: 0,
            callback_fn: 1,
            callback_arg: 0,
            ev_data: [0, 0],
            ev_data_words: 0,
        };

        // Fill the static buffer so subsequent entries spill into DEFERRED_KCB_OVERFLOW.
        for i in 0..DEFERRED_KCB_CAP {
            assert!(defer_kcb_or_grow(gpu_a, make_cb(0x1000 + i as u32)));
        }
        let ov_a_ev = 0x2001u32;
        let ov_b_ev = 0x2002u32;
        assert!(defer_kcb_or_grow(gpu_a, make_cb(ov_a_ev)));
        assert!(defer_kcb_or_grow(gpu_b, make_cb(ov_b_ev)));
        assert!(has_deferred_kcbs(gpu_a));
        assert!(has_deferred_kcbs(gpu_b));

        // Scoped purge for GPU A removes GPU A's static + overflow entries while keeping GPU B's
        // overflow entry intact.
        purge_deferred_kcbs_scoped(client, 0, Some(&[gpu_a]));
        assert!(!has_deferred_kcbs(gpu_a));
        assert!(has_deferred_kcbs(gpu_b));

        // Unscoped purge (authorized = None) removes the remaining GPU B overflow entry.
        purge_deferred_kcbs_scoped(client, 0, None);
        assert!(!has_deferred_kcbs(gpu_b));
    }

    #[test]
    fn defer_kcb_or_grow_preserves_duplicate_explicit_deliveries_while_irq_coalesces() {
        use core::sync::atomic::{AtomicU32, Ordering};
        use nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX;

        unsafe extern "C" fn count_kcb(
            arg: *mut core::ffi::c_void,
            _p_event_data: *mut core::ffi::c_void,
            _h_event: u32,
            _data: u32,
            _status: u32,
        ) {
            let counter = unsafe { &*(arg as *const AtomicU32) };
            counter.fetch_add(1, Ordering::Relaxed);
        }

        let gpu_id = 0x51c0u32;
        let client = 0xc1d0_5200u32;

        let make_cb = |h_event: u32, counter: &AtomicU32| crate::ga10x_events::PendingKernelCb {
            gpu: gpu_id,
            client,
            class: CLASS_KERNEL_CALLBACK_EX,
            h_event,
            data: 0,
            status: 0,
            callback_fn: count_kcb as *const () as usize as u64,
            callback_arg: (counter as *const AtomicU32) as usize as u64,
            ev_data: [0, 0],
            ev_data_words: 0,
        };

        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                purge_deferred_kcbs_gpu(gpu_id);
                let g = ga10x::get(gpu_id).unwrap();

                // 1. Explicit deferral in static DEFERRED_KCBS retains duplicate deliveries.
                let explicit_static = AtomicU32::new(0);
                let cb_static = make_cb(0x3001, &explicit_static);
                assert!(defer_kcb_or_grow(gpu_id, cb_static));
                assert!(defer_kcb_or_grow(gpu_id, cb_static));

                // 2. Interrupt deferral in DEFERRED_KCBS still coalesces identical retries.
                let irq_counter = AtomicU32::new(0);
                let cb_irq = make_cb(0x3002, &irq_counter);
                assert_eq!(
                    defer_kcb_inner(gpu_id, None, cb_irq, true, false),
                    KcbQueueOutcome::Queued
                );
                assert_eq!(
                    defer_kcb_inner(gpu_id, None, cb_irq, true, false),
                    KcbQueueOutcome::Queued
                );

                assert!(flush_deferred_kcbs(g, gpu_id));
                g.ev.dispatch_kernel_cbs();
                assert_eq!(explicit_static.load(Ordering::Relaxed), 2);
                assert_eq!(irq_counter.load(Ordering::Relaxed), 1);

                // 3. Explicit deferral spilling into DEFERRED_KCB_OVERFLOW retains duplicates too.
                let filler_counter = AtomicU32::new(0);
                for i in 0..DEFERRED_KCB_CAP {
                    assert!(defer_kcb_or_grow(
                        gpu_id,
                        make_cb(0x4000 + i as u32, &filler_counter)
                    ));
                }
                let explicit_ov = AtomicU32::new(0);
                let cb_ov = make_cb(0x5001, &explicit_ov);
                assert!(defer_kcb_or_grow(gpu_id, cb_ov));
                assert!(defer_kcb_or_grow(gpu_id, cb_ov));

                while !flush_deferred_kcbs(g, gpu_id) {
                    g.ev.dispatch_kernel_cbs();
                }
                g.ev.dispatch_kernel_cbs();
                assert_eq!(filler_counter.load(Ordering::Relaxed), DEFERRED_KCB_CAP as u32);
                assert_eq!(explicit_ov.load(Ordering::Relaxed), 2);
                purge_deferred_kcbs_gpu(gpu_id);
            });
        });
    }

    #[test]
    fn roots_index_and_per_client_zbc_tracking_o3_o6a() {
        // Use high synthetic client/gpu handles isolated from any other test.
        let gpu = 0x7777_0001u32;
        let c1 = 0xc1e1_0001u32;
        let c2 = 0xc1e1_0002u32;

        let make_root = |client| Mirror {
            used: true,
            gpu,
            owner: 0xfeed_0001,
            client,
            parent: client,
            object: client,
            class: CLASS_ROOT,
            ..EMPTY
        };

        assert!(add(make_root(c1)));
        assert!(add(make_root(c2)));
        assert_eq!(find_root(gpu, c1).map(|m| m.client), Some(c1));
        assert_eq!(find_root(gpu, c2).map(|m| m.client), Some(c2));
        assert_eq!(find_root_by_client(c1).map(|m| m.gpu), Some(gpu));
        assert_eq!(
            find_owned_root_any(c1, 0xfeed_0001).map(|m| m.gpu),
            Some(gpu)
        );
        assert!(find_owned_root_any(c1, 0xfeed_0002).is_none());

        // Neither client has mutated ZBC yet.
        assert!(!root_has_zbc_mutated(gpu, c1));
        assert!(!root_has_zbc_mutated(gpu, c2));

        // Client 1 mutates a 0x9096 object: only client 1 tracks ZBC mutation; client 2 stays clean.
        assert!(root_inc_zbc_mutated(gpu, c1));
        assert!(root_has_zbc_mutated(gpu, c1));
        assert!(!root_has_zbc_mutated(gpu, c2));

        // Freeing client 1's mutated object decrements its count back to 0.
        root_dec_zbc_mutated(gpu, c1);
        assert!(!root_has_zbc_mutated(gpu, c1));

        // Clean up both synthetic roots and verify hi-water shrinks / lookup returns None.
        let r1 = find_root_slot(gpu, c1).unwrap();
        let m1 = active_roots()[r1].mirror_idx as usize;
        clear_mirror_slot(m1);
        let r2 = find_root_slot(gpu, c2).unwrap();
        let m2 = active_roots()[r2].mirror_idx as usize;
        clear_mirror_slot(m2);
        assert!(find_root(gpu, c1).is_none());
        assert!(find_root(gpu, c2).is_none());
    }

    #[test]
    fn kcb_and_client_ref_trackers_fast_skip_and_recover() {
        // KcbTracker: empty -> false; add -> exact GPU/client/handle match; remove clears.
        let mut kcb = KcbTracker::EMPTY;
        assert!(!kcb.may_exist(0xc1, 0x10));
        assert!(!kcb.may_exist_gpu(1, 0xc1, 0x10));

        kcb.add(1, 0xc1, 0x10);
        kcb.add(1, 0xc1, 0x10); // dedup
        kcb.add(2, 0xc1, 0x10);
        kcb.add(1, 0xc2, 0x20);
        assert_eq!(kcb.len, 3);
        assert!(kcb.may_exist(0xc1, 0x10));
        assert!(kcb.may_exist(0xc1, 0));
        assert!(!kcb.may_exist(0xc1, 0x99));
        assert!(!kcb.may_exist(0xc3, 0x10));

        // Removing on GPU 1 leaves GPU 2 tracked.
        kcb.remove_gpu(1, 0xc1, 0x10);
        assert!(!kcb.may_exist_gpu(1, 0xc1, 0x10));
        assert!(kcb.may_exist_gpu(2, 0xc1, 0x10));
        assert!(kcb.may_exist(0xc1, 0x10));

        // Wildcard remove for client 0xc1 clears GPU 2 too without disturbing 0xc2.
        kcb.remove(0xc1, 0);
        assert!(!kcb.may_exist(0xc1, 0x10));
        assert!(kcb.may_exist(0xc2, 0x20));

        // GPU teardown drops remaining GPU 1 entries.
        kcb.remove_all_gpu(1);
        assert_eq!(kcb.len, 0);
        assert!(!kcb.may_exist(0xc2, 0x20));

        // Overflow stays conservatively true.
        for i in 0..(KCB_TRACK_CAP as u32 + 2) {
            kcb.add(1, 0xc100 + i, 1);
        }
        assert!(kcb.overflow);
        assert!(kcb.may_exist(0xffff, 0xdead));

        // ClientRefTracker: per-(gpu, client) counts, remove_gpu, overflow & auto-recovery.
        let mut refs = ClientRefTracker::<2>::EMPTY;
        assert!(!refs.may_have_client(0xa1));
        refs.inc(1, 0xa1);
        refs.inc(1, 0xa1);
        refs.inc(2, 0xa2);
        assert!(refs.may_have_client(0xa1));
        assert!(refs.may_have_client(0xa2));
        assert!(!refs.may_have_client(0xa3));

        refs.dec(1, 0xa1);
        assert!(refs.may_have_client(0xa1));
        refs.dec(1, 0xa1);
        assert!(!refs.may_have_client(0xa1));
        assert!(refs.may_have_client(0xa2));

        // Trigger overflow with 3 distinct clients, then drain back to 0 to verify recovery.
        refs.inc(1, 0xb1);
        refs.inc(1, 0xb2);
        assert!(refs.overflow);
        assert!(refs.may_have_client(0xdead));
        refs.dec(2, 0xa2);
        refs.dec(1, 0xb1);
        refs.dec(1, 0xb2);
        assert_eq!(refs.total, 0);
        assert!(!refs.overflow);
        assert!(!refs.may_have_client(0xdead));

        // remove_gpu drops only matching GPU entries; mark/remove_gpu_client preserve other GPUs.
        let mut refs_multi = ClientRefTracker::<4>::EMPTY;
        refs_multi.inc(1, 0xc1);
        refs_multi.inc(2, 0xc1);
        refs_multi.inc(2, 0xc2);
        refs_multi.remove_gpu(1);
        assert!(refs_multi.may_have_client(0xc1));
        assert!(refs_multi.may_have_client(0xc2));
        refs_multi.remove_gpu_client(2, 0xc1);
        assert!(!refs_multi.may_have_client(0xc1));
        refs_multi.mark(2, 0xc2);
        refs_multi.mark(2, 0xc2);
        assert!(refs_multi.may_have_client(0xc2));
        refs_multi.remove_gpu_client(2, 0xc2);
        assert!(!refs_multi.may_have_client(0xc2));
        assert_eq!(refs_multi.total, 0);

        // Overflowing remove_gpu stays fail-closed while untracked refs remain.
        refs.inc(1, 0xd1);
        refs.inc(2, 0xd2);
        refs.inc(2, 0xd3);
        assert!(refs.overflow);
        refs.remove_gpu(1);
        assert!(refs.may_have_client(0xd3));
    }

    #[test]
    fn unconfirmed_zbc_free_keeps_root_eviction_pending() {
        let gpu = 0x7777_0002u32;
        let c1 = 0xc1e2_0001u32;
        let c2 = 0xc1e2_0002u32;
        let zbc_obj = 0x9096_0001u32;
        let zbc_obj2 = 0x9096_0002u32;

        let make_zbc_reply = |val: u32| {
            let mut buf = [0u8; 56];
            wr(&mut buf, 44, 5); // index
            wr(&mut buf, 52, 1); // tableType = COLOR
            wr(&mut buf, 0, val);
            buf
        };

        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = ga10x::get(gpu).expect("test gpu");
                let mut gpu_nice = nv_rs_core::gpu_nice::GpuNiceTable::new();

                assert!(add(Mirror {
                    used: true,
                    gpu,
                    owner: 0xfeed_1001,
                    client: c1,
                    parent: c1,
                    object: c1,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));
                assert!(add(Mirror {
                    used: true,
                    gpu,
                    owner: 0xfeed_1002,
                    client: c2,
                    parent: c2,
                    object: c2,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));
                assert!(add(Mirror {
                    used: true,
                    gpu,
                    owner: 0xfeed_1001,
                    client: c1,
                    parent: c1,
                    object: zbc_obj,
                    class: 0x9096,
                    zbc_mutated: true,
                    ..EMPTY
                }));
                assert!(root_inc_zbc_mutated(gpu, c1));

                // Populate cached 0x9096_0107 entry.
                let reply1 = make_zbc_reply(0xaaaa);
                let k1 = g.rm_ctrl_cache.pre_key(0x9096, 0x9096_0107, &reply1);
                g.rm_ctrl_cache.store(0x9096, 0x9096_0107, k1, &reply1);

                // Firmware refuses individual free (`release_fw = false`) while host drops mirror.
                let slot = find_slot(c1, zbc_obj).expect("zbc mirror slot");
                let m = table()[slot];
                drop_mirror_slot(&mut gpu_nice, Some(g), false, slot, c1, m);

                // Immediate drop evicted the cache, AND root stays marked for later root free.
                let mut probe = make_zbc_reply(0);
                assert!(!g.rm_ctrl_cache.try_get(0x9096, 0x9096_0107, &mut probe));
                assert!(root_has_zbc_mutated(gpu, c1));
                assert!(!root_has_zbc_mutated(gpu, c2));
                assert!(!g.zbc_mutated);

                // A later confirmed free of another mutated object must NOT clear the sticky marker.
                assert!(add(Mirror {
                    used: true,
                    gpu,
                    owner: 0xfeed_1001,
                    client: c1,
                    parent: c1,
                    object: zbc_obj2,
                    class: 0x9096,
                    zbc_mutated: true,
                    ..EMPTY
                }));
                assert!(root_inc_zbc_mutated(gpu, c1));
                let slot2 = find_slot(c1, zbc_obj2).expect("second zbc mirror slot");
                let m2 = table()[slot2];
                drop_mirror_slot(&mut gpu_nice, Some(g), true, slot2, c1, m2);
                assert!(root_has_zbc_mutated(gpu, c1));

                // Client B repopulates the cache; c1's root teardown still sees `root_has_zbc_mutated`
                // and evicts it.
                let reply2 = make_zbc_reply(0xbbbb);
                let k2 = g.rm_ctrl_cache.pre_key(0x9096, 0x9096_0107, &reply2);
                g.rm_ctrl_cache.store(0x9096, 0x9096_0107, k2, &reply2);
                assert!(g.rm_ctrl_cache.try_get(0x9096, 0x9096_0107, &mut probe));
                if root_has_zbc_mutated(gpu, c1) || g.zbc_mutated {
                    g.rm_ctrl_cache.invalidate_keyed(0x9096_0107);
                }
                assert!(!g.rm_ctrl_cache.try_get(0x9096, 0x9096_0107, &mut probe));

                // Dropping an unconfirmed mutated mirror whose root is already gone latches `g.zbc_mutated`.
                drop_client(gpu, c1);
                drop_client(gpu, c2);
                assert!(add(Mirror {
                    used: true,
                    gpu,
                    owner: 0xfeed_1001,
                    client: c1,
                    parent: c1,
                    object: zbc_obj,
                    class: 0x9096,
                    zbc_mutated: true,
                    ..EMPTY
                }));
                let orphan_slot = find_slot(c1, zbc_obj).expect("orphan zbc mirror");
                let orphan = table()[orphan_slot];
                drop_mirror_slot(&mut gpu_nice, Some(g), false, orphan_slot, c1, orphan);
                assert!(g.zbc_mutated);
            });
        });
    }

    #[test]
    fn gmc_pass_through_e0af_invalidates_a026_except_definite_rejection() {
        let mut cache = nv_rs_core::gpu::rm_ctrl_cache::RmCtrlCache::new();
        let seed_a026 = |cache: &mut nv_rs_core::gpu::rm_ctrl_cache::RmCtrlCache| {
            let mut vp = [0u8; 532];
            wr(&mut vp, 0, 3);
            let key = cache.pre_key(0x2080, 0x2080_a026, &vp);
            assert!(key.is_some());
            wr(&mut vp, 8, 2_100_000);
            cache.store(0x2080, 0x2080_a026, key, &vp);
        };
        let has_a026 = |cache: &nv_rs_core::gpu::rm_ctrl_cache::RmCtrlCache| {
            let mut req = [0u8; 532];
            wr(&mut req, 0, 3);
            cache.try_get(0x2080, 0x2080_a026, &mut req)
        };

        let params = [0u8; 16];
        seed_a026(&mut cache);
        assert!(has_a026(&cache));

        // Definite RM rejection preserves cached 0x2080_a026 reply.
        let st_rej = finish_gmc_pass_through(
            &mut cache,
            0x2080,
            0x2080_e0af,
            None,
            &params,
            Ok((ST_INSUFFICIENT_PERMISSIONS, false)),
        );
        assert_eq!(st_rej, ST_INSUFFICIENT_PERMISSIONS);
        assert!(has_a026(&cache));

        // Successful GMC pass-through invalidates cached 0x2080_a026.
        let st_ok = finish_gmc_pass_through(
            &mut cache,
            0x2080,
            0x2080_e0af,
            None,
            &params,
            Ok((0, true)),
        );
        assert_eq!(st_ok, 0);
        assert!(!has_a026(&cache));

        // Successful status without copyback and transport errors also invalidate conservatively.
        seed_a026(&mut cache);
        let st_nocopy = finish_gmc_pass_through(
            &mut cache,
            0x2080,
            0x2080_e0af,
            None,
            &params,
            Ok((0, false)),
        );
        assert_eq!(st_nocopy, ST_INVALID_STATE);
        assert!(!has_a026(&cache));

        // Timeout is ambiguous (firmware may still apply the update): invalidate cached
        // 0x2080_a026 reply and return ST_TIMEOUT unchanged.
        seed_a026(&mut cache);
        let st_timeout = finish_gmc_pass_through(
            &mut cache,
            0x2080,
            0x2080_e0af,
            None,
            &params,
            Ok((ST_TIMEOUT, false)),
        );
        assert_eq!(st_timeout, ST_TIMEOUT);
        assert!(!has_a026(&cache));

        seed_a026(&mut cache);
        let st_err = finish_gmc_pass_through(
            &mut cache,
            0x2080,
            0x2080_e0af,
            None,
            &params,
            Err(-5),
        );
        assert_eq!(st_err, ST_INVALID_STATE);
        assert!(!has_a026(&cache));
    }

    #[test]
    fn cancel_kernel_event_inactive_gpu_cancels_callback_on_other_active_gpu() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        static FIRED: AtomicUsize = AtomicUsize::new(0);
        static LAST_ARG: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn test_kcb(arg: *mut core::ffi::c_void) {
            FIRED.fetch_add(1, Ordering::SeqCst);
            LAST_ARG.store(arg as usize, Ordering::SeqCst);
        }

        FIRED.store(0, Ordering::SeqCst);
        LAST_ARG.store(0, Ordering::SeqCst);
        let gpu_inactive = 0x7777_00a1u32;
        let gpu_active = 0x7777_00b2u32;
        let client = 0xc1e3_0001u32;
        let h_cancel = 0xe700_0001u32;
        let h_keep = 0xe700_0002u32;

        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu_active, gsp, || {
                let g = ga10x::get(gpu_active).expect("active test gpu");
                assert!(ga10x::get(gpu_inactive).is_none());

                let cb_cancel = crate::ga10x_events::PendingKernelCb {
                    gpu: gpu_active,
                    client,
                    class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                    h_event: h_cancel,
                    data: 0,
                    status: 0,
                    callback_fn: test_kcb as *const () as usize as u64,
                    callback_arg: h_cancel as u64,
                    ev_data: [0; 2],
                    ev_data_words: 0,
                };
                let cb_keep = crate::ga10x_events::PendingKernelCb {
                    h_event: h_keep,
                    callback_arg: h_keep as u64,
                    ..cb_cancel
                };
                assert!(g.ev.queue_kernel_cb(cb_cancel));
                kcb_track_add(gpu_active, client, h_cancel);
                assert!(g.ev.queue_kernel_cb(cb_keep));
                kcb_track_add(gpu_active, client, h_keep);

                assert!(!kcb_may_exist_gpu(gpu_inactive, client, h_cancel));
                assert!(kcb_may_exist(client, h_cancel));

                // Freeing registration on inactive GPU A must still cancel the callback queued on
                // active GPU B's ring via the GPU-independent `may_exist` fallback.
                cancel_kernel_event(gpu_inactive, client, h_cancel);
                assert!(!kcb_may_exist(client, h_cancel));
                assert!(kcb_may_exist_gpu(gpu_active, client, h_keep));

                // Dispatching GPU B's ring invokes only the surviving callback (`h_keep`), never `h_cancel`.
                g.ev.dispatch_kernel_cbs();
                assert_eq!(FIRED.load(Ordering::SeqCst), 1);
                assert_eq!(LAST_ARG.load(Ordering::SeqCst), h_keep as usize);

                kcb_track_remove_all_gpu(gpu_active);
            });
        });
    }

    #[test]
    fn cancel_kernel_event_active_gpu_purges_deferred_callback_tracked_on_other_gpu() {
        extern "C" fn noop_kcb(_arg: *mut core::ffi::c_void) {}

        let gpu_a = 0x7777_00c3u32;
        let gpu_b = 0x7777_00d4u32;
        let client = 0xc1e3_0002u32;
        let h_cancel = 0xe700_0011u32;
        let h_keep = 0xe700_0012u32;

        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu_a, gsp, || {
                assert!(ga10x::get(gpu_a).is_some());

                let cb_cancel = crate::ga10x_events::PendingKernelCb {
                    gpu: gpu_b,
                    client,
                    class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                    h_event: h_cancel,
                    data: 0,
                    status: 0,
                    callback_fn: noop_kcb as *const () as usize as u64,
                    callback_arg: h_cancel as u64,
                    ev_data: [0; 2],
                    ev_data_words: 0,
                };
                let cb_keep = crate::ga10x_events::PendingKernelCb {
                    h_event: h_keep,
                    callback_arg: h_keep as u64,
                    ..cb_cancel
                };

                assert_eq!(
                    defer_kcb_inner(gpu_b, None, cb_cancel, true, false),
                    KcbQueueOutcome::Queued
                );
                assert_eq!(
                    defer_kcb_inner(gpu_b, None, cb_keep, true, false),
                    KcbQueueOutcome::Queued
                );
                assert!(has_deferred_kcbs(gpu_b));
                assert!(!kcb_may_exist_gpu(gpu_a, client, h_cancel));
                assert!(kcb_may_exist_gpu(gpu_b, client, h_cancel));
                assert!(kcb_may_exist(client, h_cancel));

                // Freeing registration on active GPU A must still purge deferred callbacks
                // tracked under GPU B via the GPU-independent `kcb_may_exist` check.
                cancel_kernel_event(gpu_a, client, h_cancel);

                let buf = unsafe { &*core::ptr::addr_of!(DEFERRED_KCBS) };
                assert!(
                    !buf.iter().any(|s| {
                        s.used && s.gpu == gpu_b && s.cb.client == client && s.cb.h_event == h_cancel
                    }),
                    "deferred callback for canceled handle on GPU B must be purged"
                );
                assert!(
                    buf.iter().any(|s| {
                        s.used && s.gpu == gpu_b && s.cb.client == client && s.cb.h_event == h_keep
                    }),
                    "unrelated deferred callback on GPU B must be preserved"
                );

                purge_deferred_kcbs_gpu(gpu_b);
                kcb_track_remove_all_gpu(gpu_b);
                kcb_track_remove_all_gpu(gpu_a);
            });
        });
    }

    #[test]
    fn flush_deferred_kcbs_reuses_held_guard_and_roots_match_mirrors() {
        extern "C" fn noop_kcb(_arg: *mut core::ffi::c_void) {}

        assert_eq!(MAX_ROOTS, MAX_MIRRORS);

        let gpu = 0x7777_00e5u32;
        let client = 0xc1e3_0009u32;
        let h_ev = 0xe700_0099u32;

        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = ga10x::get(gpu).expect("test gpu");
                let cb = crate::ga10x_events::PendingKernelCb {
                    gpu,
                    client,
                    class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                    h_event: h_ev,
                    data: 0,
                    status: 0,
                    callback_fn: noop_kcb as *const () as usize as u64,
                    callback_arg: h_ev as u64,
                    ev_data: [0; 2],
                    ev_data_words: 0,
                };
                assert_eq!(
                    defer_kcb_inner(gpu, Some(&g.ev), cb, false, false),
                    KcbQueueOutcome::Queued
                );
                assert!(has_deferred_kcbs(gpu));
                // Must flush cleanly without re-acquiring FastSemSurfLockGuard.
                assert!(flush_deferred_kcbs(g, gpu));
                assert!(!has_deferred_kcbs(gpu));
                assert!(kcb_may_exist_gpu(gpu, client, h_ev));

                g.ev.cancel_kernel_cb(client, h_ev);
                kcb_track_remove_all_gpu(gpu);
            });
        });
    }

    #[test]
    fn semsurf_kcb_cancel_scoped_and_gpu_unpublish_notifies_armed_waiters() {
        use core::sync::atomic::{AtomicU32, Ordering};
        let _serial = FastSemSurfTestGuard::acquire();

        static FIRED_ARG: AtomicU32 = AtomicU32::new(0);
        static FIRED_STATUS: AtomicU32 = AtomicU32::new(0);
        static FIRED_COUNT: AtomicU32 = AtomicU32::new(0);
        extern "C" fn record_cb(
            arg: *mut core::ffi::c_void,
            _data: *mut core::ffi::c_void,
            _h_event: u32,
            _data_val: u32,
            status: u32,
        ) {
            FIRED_ARG.store(arg as usize as u32, Ordering::Release);
            FIRED_STATUS.store(status, Ordering::Release);
            FIRED_COUNT.fetch_add(1, Ordering::AcqRel);
        }

        // 1. Scoped cancellation isolates same numeric client across GPUs.
        let shared_client = 0xc1d9_0001u32;
        FIRED_ARG.store(0, Ordering::Release);
        FIRED_STATUS.store(0, Ordering::Release);
        FIRED_COUNT.store(0, Ordering::Release);
        let mk_cb = |gpu: u32, tag: u32| crate::ga10x_events::PendingKernelCb {
            gpu,
            client: shared_client,
            class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX,
            h_event: 0x000b_0901,
            data: 0,
            status: 0,
            callback_fn: record_cb as *const () as usize as u64,
            callback_arg: u64::from(tag),
            ev_data: [0, 0],
            ev_data_words: 0,
        };
        assert!(crate::ga10x_events::SEMSURF_KCB.queue(mk_cb(0x301, 0xaa)));
        assert!(crate::ga10x_events::SEMSURF_KCB.queue(mk_cb(0x302, 0xbb)));
        crate::ga10x_events::SEMSURF_KCB.cancel_scoped(shared_client, 0, Some(&[0x301]));
        crate::ga10x_events::SEMSURF_KCB.dispatch();
        assert_eq!(FIRED_COUNT.load(Ordering::Acquire), 1);
        assert_eq!(FIRED_ARG.load(Ordering::Acquire), 0xbb);

        // 2. GPU teardown unpublish notifies armed callback waiters via SEMSURF_KCB.
        let mut os = MockSemOs::new();
        os.wr64(0x1001, 0, 0);
        let surf = FastSemSurf {
            active: true,
            atomic_pinned: false,
            is_64bit: true,
            same_as_sem: true,
            monitored_fence: true,
            client: 0xc1d9_0002,
            handle: 0x000b_0902,
            parent: 0x80002,
            device: 0x80001,
            gpu: 0x303,
            semsurf_id: 903,
            sem_pages: 0x1001,
            sem_size: 4096,
            max_pages: 0x1001,
            max_size: 4096,
            slots: 128,
        };
        assert!(publish_fast_semsurf_entry(&surf));
        let kcb: [u64; 2] = [record_cb as *const () as usize as u64, 0xcc];
        let mut reg = [0u8; 32];
        reg[0..8].copy_from_slice(&0u64.to_le_bytes());
        reg[8..16].copy_from_slice(&50u64.to_le_bytes());
        reg[16..24].copy_from_slice(&0u64.to_le_bytes());
        reg[24..32].copy_from_slice(&(kcb.as_ptr() as usize as u64).to_le_bytes());
        assert_eq!(
            fast_semsurf_control_with(0xc1d9_0002, 0x000b_0902, 0x00da_0003, &mut reg, false, &mut os),
            Some(0)
        );
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 1);
        TEST_RM_ENGINE_EVENTS_KICKS.store(0, Ordering::Release);
        FIRED_COUNT.store(0, Ordering::Release);
        FIRED_ARG.store(0, Ordering::Release);
        FIRED_STATUS.store(0, Ordering::Release);

        unpublish_fast_semsurf_gpu(0x303);
        assert_eq!(FAST_SEMSURF_WAITER_COUNT.load(Ordering::Acquire), 0);
        assert!(TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Acquire) >= 1);
        crate::ga10x_events::SEMSURF_KCB.dispatch();
        assert_eq!(FIRED_COUNT.load(Ordering::Acquire), 1);
        assert_eq!(FIRED_ARG.load(Ordering::Acquire), 0xcc);
        assert_eq!(FIRED_STATUS.load(Ordering::Acquire), 0x0000_0059);

        // 3. Repeated teardown rounds without draining SEMSURF_KCB never drop an admitted
        //    waiter's teardown completion: once capacity + RM headroom is reached, new fast
        //    callback registrations fall back to RM (`None`) until SEMSURF_KCB drains.
        FIRED_COUNT.store(0, Ordering::Release);
        let mut admitted = 0usize;
        for round in 0..3u32 {
            let mut s = surf;
            s.gpu = 0x310 + round;
            s.semsurf_id = 910 + round;
            assert!(publish_fast_semsurf_entry(&s));
            for slot_i in 0..MAX_FAST_SEMSURF_WAITERS {
                reg[8..16].copy_from_slice(&((50 + slot_i) as u64).to_le_bytes());
                if fast_semsurf_control_with(
                    s.client,
                    s.handle,
                    0x00da_0003,
                    &mut reg,
                    false,
                    &mut os,
                ) == Some(0)
                {
                    admitted += 1;
                } else {
                    break;
                }
            }
            unpublish_fast_semsurf_gpu(s.gpu);
        }
        // Capacity capped at 1024 - RM_DEFERRED_KCB_RESERVE (8) = 1016 across all rounds.
        assert_eq!(admitted, 1024 - RM_DEFERRED_KCB_RESERVE);
        assert_eq!(
            crate::ga10x_events::SEMSURF_KCB.free_slots(),
            RM_DEFERRED_KCB_RESERVE
        );
        crate::ga10x_events::SEMSURF_KCB.dispatch();
        assert_eq!(FIRED_COUNT.load(Ordering::Acquire) as usize, admitted);
        assert_eq!(crate::ga10x_events::SEMSURF_KCB.free_slots(), 1024);
    }
}
