//! Kernel C-ABI FFI bridge for `nvidia-modeset` (`nv-modeset-interface.h`, 580.178.04).
//!
//! Exposes `nv_rs_modeset_*` entry points backed by `nv_rs_core::gpu::display::ModesetRegistry`,
//! synchronized via `nv_rs_rm_api_lock`/`unlock`. Prefixed `nv_rs_modeset_*` so `nvidia_rs.ko`
//! can coexist with stock `nvidia.ko` during side-by-side Dual-GPU Parity runs without
//! colliding on Linux's global `EXPORT_SYMBOL(nvidia_get_rm_ops)` namespace.

use crate::rmapi_node::RmapiNodeLockGuard;
use core::sync::atomic::{AtomicU32, Ordering};
use core::{ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::display::display_channels::{
    DispIrqEventKind, DispIrqRegistry, DisplayEngineState, RmKernelOp, MAX_DISP_IRQ_CALLBACKS,
    NV_OK,
};
use nv_rs_core::gpu::display::{
    DisplayProfile, ModesetRegistry, NvGpuInfo, NvGpuPciInfo, NvModesetCallbacks, NvModesetRmOps,
    NvModesetSystemInfo, NV_MAX_GPUS, NV_MODESET_VERSION_STRING,
};

unsafe extern "C" {
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_trylock() -> bool;
    fn nv_rs_rm_api_unlock();
    fn nv_rs_rmapi_kernel_open_gpu(gpu_id: u32) -> i32;
    fn nv_rs_rmapi_kernel_close_gpu(gpu_id: u32);
    fn nv_rs_rmapi_os_free_pages(token: u64);
}

/// Registered `NVOS61` (`0x3d` `Nv04AddVblankCallbackKernel`) callback entry for stock `nvidia-modeset.ko`.
#[derive(Clone, Copy, Default)]
struct Nvos61VblankCb {
    active: bool,
    h_client: u32,
    h_vblank: u32,
    gpu_id: u32,
    head: u32,
    p_proc: usize,
    p_parm1: usize,
    p_parm2: usize,
}

const MAX_NVOS61_VBLANK_CBS: usize = 16;

/// Compact dispatch record for `NVOS61` vblank callbacks (24 bytes each, keeping
/// `[VblankDispatchItem; MAX_NVOS61_VBLANK_CBS]` at 384 bytes on the kernel stack).
#[derive(Clone, Copy, Default)]
struct VblankDispatchItem {
    p_proc: usize,
    p_parm1: usize,
    p_parm2: usize,
}

/// Compact dispatch record for registered `DISP_IRQS` slot callbacks.
#[derive(Clone, Copy, Default)]
struct IrqDispatchItem {
    slot: u8,
    callback_fn: usize,
    user_data: usize,
}

/// Per-slot in-flight callback counters for `DISP_IRQS`.
/// Incremented under `nv_rs_rm_api_lock` when `nv_rs_modeset_dispatch_irq` collects a slot
/// and decremented (`Release`) after its callback returns, so `nv_rs_modeset_unregister_irq_callback`
/// can wait (`Acquire`) outside `nv_rs_rm_api_lock` for any in-flight invocation to finish.
static IRQ_SLOT_INFLIGHT: [AtomicU32; MAX_DISP_IRQ_CALLBACKS] =
    [const { AtomicU32::new(0) }; MAX_DISP_IRQ_CALLBACKS];

/// Per-slot in-flight callback counters for `NVOS61_VBLANK_CBS`.
/// Incremented under `nv_rs_rm_api_lock` when `nv_rs_modeset_dispatch_irq` collects an entry
/// and decremented (`Release`) after its callback returns, so `NVOS61` removal can release
/// `nv_rs_rm_api_lock` and wait (`Acquire`) before returning `NV_OK` or allowing slot reuse.
static NVOS61_VBLANK_INFLIGHT: [AtomicU32; MAX_NVOS61_VBLANK_CBS] =
    [const { AtomicU32::new(0) }; MAX_NVOS61_VBLANK_CBS];

#[inline(always)]
fn arch_family_from_boot0(boot0: u32) -> nv_rs_core::gpu::chip_arch::ArchFamily {
    use nv_rs_core::gpu::chip_arch::ArchFamily;
    // The arch ladder lives in one place: `ArchFamily::from_boot0_arch`.
    // An unrecognised architecture keeps the historical Volta fallback.
    match ArchFamily::from_boot0_arch((boot0 >> 20) & 0x1ff) {
        Some(family) => family,
        None => ArchFamily::Volta,
    }
}

static mut MODESET_REG: ModesetRegistry = ModesetRegistry::new();
static mut DISP_IRQS: DispIrqRegistry = DispIrqRegistry::new();
static mut NVOS61_VBLANK_CBS: [Nvos61VblankCb; MAX_NVOS61_VBLANK_CBS] = [Nvos61VblankCb {
    active: false,
    h_client: 0,
    h_vblank: 0,
    gpu_id: 0,
    head: 0,
    p_proc: 0,
    p_parm1: 0,
    p_parm2: 0,
}; MAX_NVOS61_VBLANK_CBS];
static mut DISP_ENGINE: DisplayEngineState = DisplayEngineState::new_headless();
static mut MODESET_VERSION_CSTR: [u8; 64] = [0; 64];

/// Configures the live `DisplayEngineState` when a GPU's `NV_FUSE_STATUS_OPT_DISPLAY`
/// (`0x21c04`, REA `_nv030372rm`) reports display hardware is NOT fused off (`bit 0 == 0`).
///
/// # Safety
/// Must be called while `nv_rs_rm_api_lock` is already held (identical to `register_live_gpu`).
#[inline(never)]
pub(crate) unsafe fn configure_live_display(boot0: u32, opt_display_fuse: u32) {
    unsafe {
        if (opt_display_fuse & 1) != 0 {
            return;
        }
        let family = arch_family_from_boot0(boot0);
        // Standard 4-head NVDisplay configuration (Titan V / Quadro GV100 / Turing-Blackwell desktop).
        disp_mut().configure_display(family, 4, 0xff, 0x0f, &[]);
    }
}

pub(crate) struct LockGuard;

impl LockGuard {
    #[inline(always)]
    pub(crate) unsafe fn acquire() -> Self {
        unsafe {
            nv_rs_rm_api_lock();
            Self
        }
    }

    #[inline(always)]
    unsafe fn try_acquire() -> Option<Self> {
        if unsafe { nv_rs_rm_api_trylock() } {
            Some(Self)
        } else {
            None
        }
    }
}

impl Drop for LockGuard {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { nv_rs_rm_api_unlock() };
    }
}

#[inline(always)]
unsafe fn reg_mut() -> &'static mut ModesetRegistry {
    unsafe { &mut *ptr::addr_of_mut!(MODESET_REG) }
}

#[inline(always)]
unsafe fn irqs_mut() -> &'static mut DispIrqRegistry {
    unsafe { &mut *ptr::addr_of_mut!(DISP_IRQS) }
}

#[inline(always)]
unsafe fn vblank_cbs_mut() -> &'static mut [Nvos61VblankCb; MAX_NVOS61_VBLANK_CBS] {
    unsafe { &mut *ptr::addr_of_mut!(NVOS61_VBLANK_CBS) }
}

unsafe fn any_vblank_listener(gpu_id: u32, head: u32) -> bool {
    unsafe {
        if irqs_mut().has_active(DispIrqEventKind::Vblank, gpu_id, head) {
            return true;
        }
        for cb in vblank_cbs_mut().iter() {
            if cb.active && cb.gpu_id == gpu_id && cb.head == head {
                return true;
            }
        }
        false
    }
}

/// Handles `NVOS61_PARAMETERS` (`op = 0x3d`, `Nv04AddVblankCallbackKernel`, verified at `0x134ee0`).
///
/// Layout at `nvos61` (`ops_cmd + 8`):
/// `+0x00 hClient`, `+0x04 hDevice`, `+0x08 hVblank`, `+0x10 pProc`, `+0x18 LogicalHead`,
/// `+0x20 pParm1`, `+0x28 pParm2`, `+0x30 bAdd`, `+0x34 status`.
/// Takes ownership of `LockGuard` so the removal path can release `nv_rs_rm_api_lock` and wait
/// for any in-flight vblank callback on the removed slot before returning `NV_OK`.
#[inline(never)]
unsafe fn handle_nvos61_vblank_cb(nvos61: *mut u8, guard: LockGuard) {
    unsafe {
        let h_client = ptr::read_unaligned(nvos61.add(0x00) as *const u32);
        let h_device = ptr::read_unaligned(nvos61.add(0x04) as *const u32);
        let h_vblank = ptr::read_unaligned(nvos61.add(0x08) as *const u32);
        let p_proc = ptr::read_unaligned(nvos61.add(0x10) as *const u64) as usize;
        let head = ptr::read_unaligned(nvos61.add(0x18) as *const u32);
        let p_parm1 = ptr::read_unaligned(nvos61.add(0x20) as *const u64) as usize;
        let p_parm2 = ptr::read_unaligned(nvos61.add(0x28) as *const u64) as usize;
        let b_add = ptr::read_unaligned(nvos61.add(0x30) as *const u32);
        let status_ptr = nvos61.add(0x34) as *mut u32;

        let gpu_id_opt = {
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::query_object_gpu_id(h_client, h_device)
        };

        if b_add != 0 {
            let Some(gpu_id) = gpu_id_opt else {
                ptr::write_unaligned(
                    status_ptr,
                    nv_rs_core::rmapi::status::INVALID_OBJECT_PARENT.0,
                );
                return;
            };
            if p_proc == 0 || head >= 8 {
                ptr::write_unaligned(status_ptr, 0x1f); // NV_ERR_INVALID_ARGUMENT
                return;
            }
            let cbs = vblank_cbs_mut();
            let mut slot = None;
            for (i, cb) in cbs.iter().enumerate() {
                if !cb.active && NVOS61_VBLANK_INFLIGHT[i].load(Ordering::Acquire) == 0 {
                    slot = Some(i);
                    break;
                }
            }
            let Some(idx) = slot else {
                ptr::write_unaligned(status_ptr, 0x26); // NV_ERR_INSUFFICIENT_RESOURCES
                return;
            };
            cbs[idx] = Nvos61VblankCb {
                active: true,
                h_client,
                h_vblank,
                gpu_id,
                head,
                p_proc,
                p_parm1,
                p_parm2,
            };
            #[cfg(not(nv_rs_edu_guest))]
            {
                let _node_guard = RmapiNodeLockGuard::acquire();
                if let Some(g) = crate::ga10x::get(gpu_id) {
                    crate::ga10x_events::set_vblank_intr(g, head, true);
                    crate::ga10x_events::arm(g);
                }
            }
            ptr::write_unaligned(status_ptr, NV_OK);
        } else {
            let cbs = vblank_cbs_mut();
            let mut removed: Option<(usize, u32, u32)> = None;
            for (i, cb) in cbs.iter_mut().enumerate() {
                if cb.active && cb.h_client == h_client && cb.h_vblank == h_vblank {
                    removed = Some((i, cb.gpu_id, cb.head));
                    cb.active = false;
                    cb.p_proc = 0;
                    break;
                }
            }
            #[cfg(not(nv_rs_edu_guest))]
            if let Some((_, rem_gpu, rem_head)) = removed {
                if !any_vblank_listener(rem_gpu, rem_head) {
                    let _node_guard = RmapiNodeLockGuard::acquire();
                    if let Some(g) = crate::ga10x::get(rem_gpu) {
                        crate::ga10x_events::set_vblank_intr(g, rem_head, false);
                    }
                }
            }
            drop(guard);
            if let Some((idx, _, _)) = removed {
                let inflight = &NVOS61_VBLANK_INFLIGHT[idx];
                while inflight.load(Ordering::Acquire) != 0 {
                    core::hint::spin_loop();
                }
            }
            ptr::write_unaligned(status_ptr, NV_OK);
        }
    }
}

#[inline(always)]
unsafe fn disp_mut() -> &'static mut DisplayEngineState {
    unsafe { &mut *ptr::addr_of_mut!(DISP_ENGINE) }
}

/// Registers a live probed GPU in the `nvidia-modeset` RM registry.
///
/// # Safety
/// Must be called while `nv_rs_rm_api_lock` is already held (e.g., from `activate_runtime`
/// on `nvidia_rs_rt` while the opener thread holds `nv_rs_rm_api_lock`). Re-acquiring the
/// lock here would self-deadlock.
#[inline(never)]
pub(crate) unsafe fn register_live_gpu(gpu_id: u32) {
    unsafe {
        let info = NvGpuInfo {
            gpu_id,
            pci_info: NvGpuPciInfo {
                domain: (gpu_id >> 16) & 0xffff,
                bus: ((gpu_id >> 8) & 0xff) as u8,
                slot: (gpu_id & 0xff) as u8,
                function: 0,
            },
            needs_numa_setup: 0,
            os_device_ptr: 0,
        };
        let _ = reg_mut().register_gpu(info);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_register_gpu(
    gpu_id: u32,
    domain: u32,
    bus: u8,
    slot: u8,
    function: u8,
    os_device_ptr: *mut core::ffi::c_void,
) -> bool {
    unsafe {
        let info = NvGpuInfo {
            gpu_id,
            pci_info: NvGpuPciInfo {
                domain,
                bus,
                slot,
                function,
            },
            needs_numa_setup: 0,
            os_device_ptr: os_device_ptr as usize,
        };
        let (ok, probe_fn) = {
            let _guard = LockGuard::acquire();
            let existed = reg_mut().gpu_info(gpu_id).is_some();
            let ok = reg_mut().register_gpu(info);
            let probe_fn = if ok && !existed {
                reg_mut().callbacks().map_or(0, |cb| cb.probe)
            } else {
                0
            };
            (ok, probe_fn)
        };
        if probe_fn != 0 {
            let cb: extern "C" fn(*const NvGpuInfo) = core::mem::transmute(probe_fn);
            cb(&info);
        }
        ok
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_unregister_gpu(gpu_id: u32) -> bool {
    unsafe {
        let (removed, remove_fn) = {
            let _guard = LockGuard::acquire();
            let removed = reg_mut().unregister_gpu(gpu_id);
            let remove_fn = if removed {
                reg_mut().callbacks().map_or(0, |cb| cb.remove)
            } else {
                0
            };
            (removed, remove_fn)
        };
        if remove_fn != 0 {
            let cb: extern "C" fn(u32) = core::mem::transmute(remove_fn);
            cb(gpu_id);
        }
        removed
    }
}

/// Dispatches `nvidia_modeset_callbacks_t::suspend` matching `nv-modeset-interface.c`
/// and marks the GPU suspended in `DISP_IRQS`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_notify_suspend(gpu_id: u32) {
    unsafe {
        let suspend_fn = {
            let _guard = LockGuard::acquire();
            irqs_mut().set_gpu_suspended(gpu_id & 0x1f, true);
            reg_mut().callbacks().map_or(0, |cb| cb.suspend)
        };
        if suspend_fn != 0 {
            let cb: extern "C" fn(u32) = core::mem::transmute(suspend_fn);
            cb(gpu_id);
        }
    }
}

/// Dispatches `nvidia_modeset_callbacks_t::resume` matching `nv-modeset-interface.c`
/// and clears the GPU suspended flag in `DISP_IRQS`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_notify_resume(gpu_id: u32) {
    unsafe {
        let resume_fn = {
            let _guard = LockGuard::acquire();
            irqs_mut().set_gpu_suspended(gpu_id & 0x1f, false);
            reg_mut().callbacks().map_or(0, |cb| cb.resume)
        };
        if resume_fn != 0 {
            let cb: extern "C" fn(u32) = core::mem::transmute(resume_fn);
            cb(gpu_id);
        }
    }
}

/// Registers a hotplug (`1`), vblank (`2`), or RG-line (`3`) display IRQ callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_register_irq_callback(
    kind: u32,
    gpu_id: u32,
    head_or_dpy_mask: u32,
    rg_line_num: u32,
    callback_fn: usize,
    user_data: usize,
) -> i32 {
    unsafe {
        let Some(ev) = DispIrqEventKind::from_u32(kind) else {
            return -22;
        };
        let _guard = LockGuard::acquire();
        let slot = match irqs_mut().register(
            ev,
            gpu_id,
            head_or_dpy_mask,
            rg_line_num,
            callback_fn,
            user_data,
        ) {
            Ok(slot) => slot as i32,
            Err(_) => return -22,
        };
        #[cfg(not(nv_rs_edu_guest))]
        if matches!(ev, DispIrqEventKind::Hotplug | DispIrqEventKind::Vblank) {
            // Strict lock order: nv_rs_rm_api_lock (`_guard`) -> nv_rs_rmapi_lock (`_node_guard`).
            let _node_guard = RmapiNodeLockGuard::acquire();
            if let Some(g) = crate::ga10x::get(gpu_id) {
                if ev == DispIrqEventKind::Vblank {
                    crate::ga10x_events::set_vblank_intr(g, head_or_dpy_mask, true);
                }
                crate::ga10x_events::arm(g);
            }
        }
        slot
    }
}

/// Unregisters a display IRQ callback slot and waits (outside `nv_rs_rm_api_lock`) for any
/// already-collected invocation of that slot to complete before returning.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_unregister_irq_callback(slot: u32) -> bool {
    unsafe {
        let removed = {
            let _guard = LockGuard::acquire();
            let info = irqs_mut().slot_info(slot as usize);
            let removed = irqs_mut().unregister(slot as usize);
            #[cfg(not(nv_rs_edu_guest))]
            if removed {
                if let Some(cb) = info {
                    if cb.kind == DispIrqEventKind::Vblank as u32
                        && !any_vblank_listener(cb.gpu_id, cb.head_or_dpy_mask)
                    {
                        let _node_guard = RmapiNodeLockGuard::acquire();
                        if let Some(g) = crate::ga10x::get(cb.gpu_id) {
                            crate::ga10x_events::set_vblank_intr(g, cb.head_or_dpy_mask, false);
                        }
                    }
                }
            }
            #[cfg(nv_rs_edu_guest)]
            let _ = info;
            removed
        };
        if removed && (slot as usize) < MAX_DISP_IRQ_CALLBACKS {
            let inflight = &IRQ_SLOT_INFLIGHT[slot as usize];
            while inflight.load(Ordering::Acquire) != 0 {
                core::hint::spin_loop();
            }
        }
        removed
    }
}

/// Dispatches hotplug (`1`), vblank (`2`), or RG-line (`3`) display IRQ callbacks
/// without holding `nv_rs_rm_api_lock` during callback invocation.
/// Process/workqueue entry point. IRQ threads use `try_dispatch_irq`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_dispatch_irq(
    kind: u32,
    gpu_id: u32,
    head_or_dpy: u32,
    extra_unplug_mask: u32,
) -> u32 {
    let Some(ev) = DispIrqEventKind::from_u32(kind) else {
        return 0;
    };
    unsafe {
        dispatch_irq_locked(
            LockGuard::acquire(),
            ev,
            gpu_id,
            head_or_dpy,
            extra_unplug_mask,
        )
    }
}

/// Returns false on contention, before any IRQ state or callback slot changes.
pub(crate) fn try_dispatch_irq(
    ev: DispIrqEventKind,
    gpu_id: u32,
    head_or_dpy: u32,
    extra_unplug_mask: u32,
) -> bool {
    unsafe {
        let Some(guard) = LockGuard::try_acquire() else {
            return false;
        };
        dispatch_irq_locked(guard, ev, gpu_id, head_or_dpy, extra_unplug_mask);
        true
    }
}

#[inline(never)]
unsafe fn dispatch_irq_locked(
    guard: LockGuard,
    ev: DispIrqEventKind,
    gpu_id: u32,
    head_or_dpy: u32,
    extra_unplug_mask: u32,
) -> u32 {
    unsafe {
        let mut batch = [IrqDispatchItem::default(); 4];
        let mut vb_batch =
            [core::mem::MaybeUninit::<VblankDispatchItem>::uninit(); MAX_NVOS61_VBLANK_CBS];
        let mut vb_slots = [0u8; MAX_NVOS61_VBLANK_CBS];
        let mut count = 0usize;
        let mut vb_count = 0usize;
        {
            match ev {
                DispIrqEventKind::Hotplug => {
                    irqs_mut().record_hotplug(head_or_dpy, extra_unplug_mask)
                }
                DispIrqEventKind::Vblank => {
                    let _ = irqs_mut().increment_vblank(head_or_dpy);
                    for (slot, cb) in vblank_cbs_mut().iter().enumerate() {
                        if cb.active
                            && cb.gpu_id == gpu_id
                            && cb.head == head_or_dpy
                            && vb_count < vb_batch.len()
                        {
                            NVOS61_VBLANK_INFLIGHT[slot].fetch_add(1, Ordering::AcqRel);
                            vb_slots[vb_count] = slot as u8;
                            vb_batch[vb_count].write(VblankDispatchItem {
                                p_proc: cb.p_proc,
                                p_parm1: cb.p_parm1,
                                p_parm2: cb.p_parm2,
                            });
                            vb_count += 1;
                        }
                    }
                }
                DispIrqEventKind::RgLine => {}
            }
            let irqs = irqs_mut();
            let mut slot = 0usize;
            while slot < MAX_DISP_IRQ_CALLBACKS && count < batch.len() {
                if let Some(s) = irqs.slot_info(slot) {
                    if s.active && s.kind == ev as u32 && s.gpu_id == gpu_id {
                        let matched = match ev {
                            DispIrqEventKind::Hotplug => {
                                (s.head_or_dpy_mask & (head_or_dpy | extra_unplug_mask)) != 0
                            }
                            DispIrqEventKind::Vblank | DispIrqEventKind::RgLine => {
                                s.head_or_dpy_mask == head_or_dpy
                            }
                        };
                        if matched {
                            IRQ_SLOT_INFLIGHT[slot].fetch_add(1, Ordering::AcqRel);
                            batch[count] = IrqDispatchItem {
                                slot: slot as u8,
                                callback_fn: s.callback_fn,
                                user_data: s.user_data,
                            };
                            count += 1;
                        }
                    }
                }
                slot += 1;
            }
            drop(guard);
        }
        let mut i = 0;
        while i < count {
            if batch[i].callback_fn != 0 {
                let cb: extern "C" fn(usize, u32) = core::mem::transmute(batch[i].callback_fn);
                cb(batch[i].user_data, head_or_dpy);
            }
            IRQ_SLOT_INFLIGHT[batch[i].slot as usize].fetch_sub(1, Ordering::Release);
            i += 1;
        }
        let mut j = 0;
        while j < vb_count {
            let item = vb_batch[j].assume_init_read();
            if item.p_proc != 0 {
                let cb: extern "C" fn(usize, usize) = core::mem::transmute(item.p_proc);
                cb(item.p_parm1, item.p_parm2);
            }
            NVOS61_VBLANK_INFLIGHT[vb_slots[j] as usize].fetch_sub(1, Ordering::Release);
            j += 1;
        }
        (count + vb_count) as u32
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_alloc_stack(sp: *mut *mut core::ffi::c_void) -> i32 {
    unsafe {
        if !sp.is_null() {
            *sp = ptr::null_mut();
        }
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_free_stack(_sp: *mut core::ffi::c_void) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_enumerate_gpus(gpu_info: *mut NvGpuInfo) -> u32 {
    unsafe {
        if gpu_info.is_null() {
            return 0;
        }
        let _guard = LockGuard::acquire();
        let out = slice::from_raw_parts_mut(gpu_info, NV_MAX_GPUS);
        reg_mut().enumerate_gpus(out)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_open_gpu(gpu_id: u32, _sp: *mut core::ffi::c_void) -> i32 {
    unsafe {
        let rc = nv_rs_rmapi_kernel_open_gpu(gpu_id);
        if rc != 0 {
            return rc;
        }
        let open_res = {
            let _guard = LockGuard::acquire();
            reg_mut().open_gpu(gpu_id)
        };
        match open_res {
            Ok(_) => 0,
            Err(errno) => {
                nv_rs_rmapi_kernel_close_gpu(gpu_id);
                errno
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_close_gpu(gpu_id: u32, _sp: *mut core::ffi::c_void) {
    unsafe {
        let was_open = {
            let _guard = LockGuard::acquire();
            reg_mut().close_gpu(gpu_id).is_ok()
        };
        if was_open {
            nv_rs_rmapi_kernel_close_gpu(gpu_id);
        }
    }
}

/// Handles `NV0073` (`DispCommon`) RM control commands directly when invoked via
/// `nv_rs_modeset_op` (`RM_CONTROL` = `0x36`), returning `Some(status)` if handled.
#[inline(never)]
unsafe fn try_handle_disp_ctrl(cmd: u32, params_ptr: *mut u8, params_size: u32) -> Option<u32> {
    unsafe {
        if (cmd >> 16) != 0x0073 {
            return None;
        }
        if params_ptr.is_null() {
            return Some(nv_rs_core::gpu::display::display_channels::NV_ERR_INVALID_ARGUMENT);
        }
        let buf = slice::from_raw_parts_mut(params_ptr, params_size as usize);
        disp_mut().handle_nv0073_ctrl(cmd, buf, irqs_mut())
    }
}

/// Handles Display RM class allocation (`DispCommon`, `DispSfUser`, Core/Window/WindowImm/
/// Cursor/Overlay channels) via `nv_rs_modeset_op` (`RM_ALLOC` = `0x15`).
#[inline(never)]
unsafe fn try_handle_disp_alloc(nvos21: *mut u8) -> Option<u32> {
    unsafe {
        // NVOS21_PARAMETERS at ops_cmd + 8:
        // +0x00 hRoot, +0x04 hObjectParent, +0x08 hObjectNew, +0x0c hClass,
        // +0x10 pAllocParms (u64), +0x18 status (u32)
        let h_client = *(nvos21 as *const u32);
        let h_object_new = *(nvos21.add(0x08) as *const u32);
        let h_class = *(nvos21.add(0x0c) as *const u32);
        if !DisplayProfile::is_display_rm_class(h_class) {
            return None;
        }
        // RM handles are per-client across the whole object namespace. The
        // local display allocator only knows display slots, so reject a
        // display ALLOC whose handle the same client already owns in the
        // generic RM table; otherwise the client would hold two objects under
        // one handle and a later FREE would retire only the display one.
        // Strict lock order: nv_rs_rm_api_lock -> nv_rs_rmapi_lock.
        let duplicate = {
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::query_object_gpu_id(h_client, h_object_new).is_some()
        };
        if duplicate {
            return Some(nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0);
        }
        let alloc_parms = *(nvos21.add(0x10) as *const u64) as *const u32;
        let instance = if alloc_parms.is_null() {
            0
        } else {
            ptr::read_unaligned(alloc_parms)
        };
        let status = match disp_mut().alloc_object_for(h_client, h_object_new, h_class, instance, 0) {
            Ok(_) => NV_OK,
            Err(e) => e,
        };
        Some(status)
    }
}

/// Bitmask for `NvRsKmsGpuCaps::rm_abi_flags`: active RM interface is GMCAPI/R620+.
pub const NV_RS_KMS_ABI_FLAG_GMC: u32 = 1 << 0;

/// Per-GPU display & memory-layout capabilities exposed to standalone
/// `nvidia_rs_modeset.ko` and `nvidia_rs_drm.ko` (matching 580.178.04 DRM/KAPI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NvRsKmsGpuCaps {
    pub gpu_id: u32,
    pub boot0: u32,
    pub arch_family: u32,
    pub display_present: u8,
    pub is_gsp_rm: u8,
    pub max_heads: u8,
    pub max_sors: u8,
    pub max_windows: u8,
    pub generic_page_kind: u8,
    pub page_kind_generation: u8,
    pub sector_layout: u8,
    pub disp_class: u32,
    pub sf_user_class: u32,
    pub core_channel_class: u32,
    pub window_channel_class: u32,
    pub window_imm_channel_class: u32,
    pub cursor_channel_class: u32,
    pub rm_abi_flags: u32,
    pub bar0_phys: u64,
    pub bar0_size: u64,
    pub bar1_phys: u64,
    pub bar1_size: u64,
    pub os_device_ptr: usize,
}

#[inline(always)]
fn has_live_gsp_display() -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::ga10x::any_active() || crate::gsp_bringup::any_active_session()
    }
    #[cfg(nv_rs_edu_guest)]
    {
        false
    }
}

/// Queries live display, class, BAR, and tiling capabilities for `gpu_id`.
/// Returns `0` on success, `-19` (`-ENODEV`) if `gpu_id` is unknown, or `-22` (`-EINVAL`).
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_query_gpu_caps(
    gpu_id: u32,
    out: *mut NvRsKmsGpuCaps,
) -> i32 {
    unsafe {
        if out.is_null() {
            return -22;
        }
        let _guard = LockGuard::acquire();
        let Some(info) = reg_mut().gpu_info(gpu_id) else {
            return -19;
        };
        let hw_facts = {
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::query_gpu_hw_facts(gpu_id)
        };
        let Some((boot0, opt_display_fuse, bar0, bar0_size, bar1, bar1_size, uses_gsp)) = hw_facts
        else {
            return -19;
        };
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        let arch_id = (boot0 >> 20) & 0x1ff;
        let boot42_arch = (arch_id & 0x1f0) >> 4;
        let boot42_impl = arch_id & 0xf;
        let family = arch_family_from_boot0(boot0);
        let prof = DisplayProfile::for_chip(family, boot42_arch, boot42_impl);
        let is_turing_plus = matches!(
            family,
            ArchFamily::Turing
                | ArchFamily::Ampere
                | ArchFamily::Hopper
                | ArchFamily::Ada
                | ArchFamily::Blackwell1
                | ArchFamily::Blackwell2
                | ArchFamily::Rubin
        );
        // Turing+ desktop GOB page kind is 0x06 (gen 2, sector_layout 1); Maxwell–Volta is 0xfe (gen 0).
        let (generic_page_kind, page_kind_generation) = if is_turing_plus {
            (0x06u8, 2u8)
        } else {
            (0xfeu8, 0u8)
        };
        let display_present = u8::from((opt_display_fuse & 1) == 0);
        *out = NvRsKmsGpuCaps {
            gpu_id,
            boot0,
            arch_family: arch_id,
            display_present,
            is_gsp_rm: u8::from(uses_gsp || is_turing_plus),
            max_heads: prof.max_heads,
            max_sors: prof.max_sors,
            max_windows: prof.max_windows,
            generic_page_kind,
            page_kind_generation,
            sector_layout: 1,
            disp_class: prof.disp_class,
            sf_user_class: prof.sf_user_class,
            core_channel_class: prof.core_channel_class,
            window_channel_class: prof.window_channel_class,
            window_imm_channel_class: prof.window_imm_channel_class,
            cursor_channel_class: prof.cursor_channel_class,
            rm_abi_flags: if nv_rs_core::rmapi::abi::current() == nv_rs_core::rmapi::abi::Abi::Gmc {
                NV_RS_KMS_ABI_FLAG_GMC
            } else {
                0
            },
            bar0_phys: bar0,
            bar0_size,
            bar1_phys: bar1,
            bar1_size,
            os_device_ptr: info.os_device_ptr,
        };
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_op(
    sp: *mut core::ffi::c_void,
    ops_cmd: *mut core::ffi::c_void,
) {
    unsafe {
        if ops_cmd.is_null() {
            return;
        }
        // Lock-decoupled `0x00da` SemaphoreSurface fast path (stock OGKM 620.73.04
        // `RMCTRL_FLAGS_NO_API_LOCK | RMCTRL_FLAGS_NO_GPUS_LOCK`): handle
        // `REGISTER_WAITER` (`0x00da0003`), `SET_VALUE` (`0x00da0004`), and
        // `UNREGISTER_WAITER` (`0x00da0005`) BEFORE acquiring `nv_rs_rm_api_lock`
        // or `nv_rs_rmapi_lock` so compositor explicit-sync never blocks behind
        // multi-process RM lock convoys.
        #[cfg(not(nv_rs_edu_guest))]
        {
            let fast_op = *(ops_cmd as *const u32);
            if fast_op == RmKernelOp::Control as u32 {
                let nvos54 = (ops_cmd as *mut u8).add(8);
                let cmd = ptr::read_unaligned(nvos54.add(0x08) as *const u32);
                if matches!(cmd, 0x00da_0003 | 0x00da_0004 | 0x00da_0005) {
                    let params_size = ptr::read_unaligned(nvos54.add(0x18) as *const u32) as usize;
                    if params_size <= 4096 {
                        let h_client = ptr::read_unaligned(nvos54 as *const u32);
                        let h_object = ptr::read_unaligned(nvos54.add(0x04) as *const u32);
                        let params_ptr =
                            ptr::read_unaligned(nvos54.add(0x10) as *const u64) as *mut u8;
                        let params = if !params_ptr.is_null() && params_size != 0 {
                            slice::from_raw_parts_mut(params_ptr, params_size)
                        } else {
                            &mut []
                        };
                        if let Some(status) = crate::gsp_route::fast_semsurf_control(
                            h_client,
                            h_object,
                            cmd,
                            params,
                            sp.is_null(),
                        ) {
                            ptr::write_unaligned(nvos54.add(0x1c) as *mut u32, status);
                            return;
                        }
                    }
                }
            }
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = sp;
        let guard = LockGuard::acquire();
        let op_raw = *(ops_cmd as *const u32);
        // `NVOS61_PARAMETERS` (`0x3d` = `Nv04AddVblankCallbackKernel`): handle directly
        // for both GSP-RM and non-GSP GPUs so stock `nvidia-modeset.ko` receives real VBLANKs.
        if op_raw == RmKernelOp::Nvos61 as u32 {
            handle_nvos61_vblank_cb((ops_cmd as *mut u8).add(8), guard);
            return;
        }
        let _guard = guard;
        // Set when this op frees the RM client root; the client's local display
        // slots must be retired after the generic free succeeds.
        let mut retire_client = 0u32;
        // On live GSP-RM GPUs (Turing–Blackwell desktop), route Display RM allocs,
        // NV0073 controls, and frees directly through execute_kernel_rmapi_op -> GSP-RM
        // so GSP firmware drives real physical connectors, EDID, SORs, and heads.
        if !has_live_gsp_display() {
            match RmKernelOp::from_u32(op_raw) {
                Some(RmKernelOp::Control) => {
                    // NVOS54_PARAMETERS at ops_cmd + 8:
                    // +0x00 hClient, +0x04 hObject, +0x08 cmd, +0x0c flags,
                    // +0x10 params (u64), +0x18 paramsSize (u32), +0x1c status (u32)
                    let nvos54 = (ops_cmd as *mut u8).add(8);
                    let cmd = *(nvos54.add(0x08) as *const u32);
                    let params_ptr = *(nvos54.add(0x10) as *const u64) as *mut u8;
                    let params_size = *(nvos54.add(0x18) as *const u32);
                    if let Some(status) = try_handle_disp_ctrl(cmd, params_ptr, params_size) {
                        *(nvos54.add(0x1c) as *mut u32) = status;
                        return;
                    }
                }
                Some(RmKernelOp::Alloc) => {
                    // NVOS64_PARAMETERS at ops_cmd + 8 (48 bytes, status at +0x28).
                    let nvos64 = (ops_cmd as *mut u8).add(8);
                    if let Some(status) = try_handle_disp_alloc(nvos64) {
                        *(nvos64.add(0x28) as *mut u32) = status;
                        return;
                    }
                    // The generic allocator only sees its own table. A generic
                    // allocation to a handle a display object already owns
                    // would create a second object under one handle; answer
                    // the same way the generic duplicate check does.
                    let h_client = *(nvos64 as *const u32);
                    let h_object_new = *(nvos64.add(0x08) as *const u32);
                    if disp_mut().owns_channel_object_for(h_client, h_object_new) {
                        *(nvos64.add(0x28) as *mut u32) =
                            nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0;
                        return;
                    }
                }
                Some(RmKernelOp::DupObject) => {
                    // NVOS55_PARAMETERS at ops_cmd + 8:
                    // +0x00 hClient, +0x08 hObject, +0x18 status. A duplicate
                    // into a handle a display object owns is the same collision.
                    let nvos55 = (ops_cmd as *mut u8).add(8);
                    let h_client = *(nvos55 as *const u32);
                    let h_object = *(nvos55.add(0x08) as *const u32);
                    if disp_mut().owns_channel_object_for(h_client, h_object) {
                        *(nvos55.add(0x18) as *mut u32) =
                            nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0;
                        return;
                    }
                }
                Some(RmKernelOp::Free) => {
                    // NVOS00_PARAMETERS at ops_cmd + 8:
                    // +0x00 hRoot, +0x04 hObjectParent, +0x08 hObjectOld, +0x0c status
                    let nvos00 = (ops_cmd as *mut u8).add(8);
                    let h_client = *(nvos00 as *const u32);
                    let h_object_old = *(nvos00.add(0x08) as *const u32);
                    // `kms_close_device` frees the client root (hOld == hClient),
                    // not each display child. Remember the teardown so the
                    // client's slots do not leak after a successful free.
                    if h_client != 0 && h_object_old == h_client {
                        retire_client = h_client;
                    }
                    // Scope the free to the requesting client exactly: a
                    // handle owned by another client must take the RM path,
                    // not be refused here, and the internal handle-only owner
                    // sentinel never matches a real client. free_object_for
                    // retires memoryless slots. A backed slot
                    // is refused: this head has no token-release path, and
                    // detaching it would discard the only record of its
                    // backing. Leave it in place for the owner (RM memory
                    // free / close drain) and report the refusal instead of
                    // falling through to GSP-RM.
                    if disp_mut().free_object_for(h_client, h_object_old) {
                        *(nvos00.add(0x0c) as *mut u32) = NV_OK;
                        return;
                    }
                    if disp_mut().owns_channel_object_for(h_client, h_object_old) {
                        *(nvos00.add(0x0c) as *mut u32) =
                            nv_rs_core::gpu::display::display_channels::NV_ERR_NOT_SUPPORTED;
                        return;
                    }
                }
                _ => {}
            }
        }
        // Strict lock order: nv_rs_rm_api_lock (`_guard`) -> nv_rs_rmapi_lock (`_node_guard`).
        let _node_guard = RmapiNodeLockGuard::acquire();
        // Unpublish any lock-decoupled `0x00da` fast entry and drain its in-flight
        // pins BEFORE RM frees the handle or its client root (both GA10x and GV100).
        #[cfg(not(nv_rs_edu_guest))]
        if op_raw == RmKernelOp::Free as u32 {
            let nvos00 = (ops_cmd as *const u8).add(8);
            let h_client = ptr::read_unaligned(nvos00 as *const u32);
            let h_object_old = ptr::read_unaligned(nvos00.add(0x08) as *const u32);
            if h_client != 0 {
                if h_object_old == h_client {
                    crate::gsp_route::unpublish_fast_semsurf_client(h_client);
                } else if h_object_old != 0 {
                    crate::gsp_route::unpublish_fast_semsurf(h_client, h_object_old);
                }
            }
        }
        crate::rmapi_node::execute_kernel_rmapi_op(ops_cmd);
        drop(_node_guard);
        if retire_client != 0
            && ptr::read_unaligned((ops_cmd as *const u8).add(0x14) as *const u32) == NV_OK
        {
            // The client root is gone: retire its local display slots. Return
            // any backing token to the release owner (chunked to keep the
            // frame small).
            let mut tokens = [0u64; 8];
            loop {
                let n = disp_mut().take_client_memory_chunk(retire_client, &mut tokens);
                if n == 0 {
                    break;
                }
                let mut i = 0usize;
                while i < n {
                    if tokens[i] != 0 {
                        nv_rs_rmapi_os_free_pages(tokens[i]);
                    }
                    i += 1;
                }
            }
        }
    }
}

/// Contiguous VRAM scanout buffer descriptor returned by [`nv_rs_modeset_vram_alloc`].
/// Layout matches `struct nv_rs_modeset_vram_alloc` in `nv_rs_kms_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NvRsModesetVramAlloc {
    pub vram_offset: u64,
    pub bar1_phys: u64,
    pub size: u64,
    pub token: u64,
    pub pte_kind: u8,
    pub bar1_mappable: u8,
    pub pad: [u8; 6],
}

/// Allocates a contiguous VRAM scanout buffer out of `ControlNode.classes.memory` on `gpu_id`.
///
/// `flags & 1 != 0` (`BAR1_MAPPABLE`) constrains the allocation to the BAR1-mapped window.
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_vram_alloc(
    gpu_id: u32,
    size: u64,
    align: u64,
    flags: u32,
    out: *mut NvRsModesetVramAlloc,
) -> i32 {
    unsafe {
        if out.is_null() {
            return -22;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _guard = LockGuard::acquire();
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::modeset_vram_alloc(gpu_id, size, align, flags, &mut *out)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu_id, flags);
            *out = NvRsModesetVramAlloc {
                vram_offset: 0,
                bar1_phys: 0,
                size: 0,
                token: 0,
                pte_kind: 0,
                bar1_mappable: 0,
                pad: [0; 6],
            };
            if size == 0 || (align != 0 && !align.is_power_of_two()) {
                return -22;
            }
            -19 // -ENODEV
        }
    }
}

/// Frees a VRAM scanout buffer previously allocated via [`nv_rs_modeset_vram_alloc`].
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_vram_free(gpu_id: u32, token: u64) {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let _guard = LockGuard::acquire();
        let _node_guard = RmapiNodeLockGuard::acquire();
        crate::rmapi_node::modeset_vram_free(gpu_id, token);
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = (gpu_id, token);
}

/// Resolves the BAR1 physical address for `[vram_offset, vram_offset + size)` on `gpu_id`.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_vram_bar1_info(
    gpu_id: u32,
    vram_offset: u64,
    size: u64,
    out_bar1_phys: *mut u64,
) -> i32 {
    unsafe {
        if out_bar1_phys.is_null() {
            return -22;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _guard = LockGuard::acquire();
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::modeset_vram_bar1_info(
                gpu_id,
                vram_offset,
                size,
                &mut *out_bar1_phys,
            )
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu_id;
            *out_bar1_phys = 0;
            if size == 0 || vram_offset.checked_add(size).is_none() {
                return -22;
            }
            -19 // -ENODEV
        }
    }
}

/// Reserves a revocable contiguous dynamic BAR1 window for `[vram_offset, vram_offset + size)`.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_bar1_map(
    gpu_id: u32,
    vram_offset: u64,
    size: u64,
    out_bar1_phys: *mut u64,
    out_cookie: *mut u64,
) -> i32 {
    unsafe {
        if out_bar1_phys.is_null() || out_cookie.is_null() {
            return -22;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _guard = LockGuard::acquire();
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::modeset_bar1_map(
                gpu_id,
                vram_offset,
                size,
                &mut *out_bar1_phys,
                &mut *out_cookie,
            )
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu_id, vram_offset, size);
            *out_bar1_phys = 0;
            *out_cookie = 0;
            -95
        }
    }
}

/// Releases a revocable dynamic BAR1 mapping previously returned by [`nv_rs_modeset_bar1_map`].
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_bar1_unmap(gpu_id: u32, cookie: u64) {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let _guard = LockGuard::acquire();
        let _node_guard = RmapiNodeLockGuard::acquire();
        crate::rmapi_node::modeset_bar1_unmap(gpu_id, cookie);
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = (gpu_id, cookie);
}

/// Queries backing VRAM/BAR1/pte_kind metadata for an RM memory handle owned by `h_client`
/// (e.g. imported via `0x00003d06` or allocated via `0x0040`) so `nvidia_rs_modeset.ko` can
/// bind host-side `NV01_CONTEXT_DMA` descriptors on Ada/Ampere display channels.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_query_rm_mem(
    h_client: u32,
    h_memory: u32,
    out: *mut NvRsModesetVramAlloc,
) -> i32 {
    unsafe {
        if out.is_null() {
            return -22;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _guard = LockGuard::acquire();
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::query_modeset_rm_mem(h_client, h_memory, &mut *out)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (h_client, h_memory);
            *out = NvRsModesetVramAlloc::default();
            -19
        }
    }
}

/// Acquires retained CPU `struct page **` backing for a page-backed RM sysmem/user-pages
/// handle (`Backing::System` or `Backing::UserPages`) imported via `0x00003d06`.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` -> `nv_rs_rmapi_alloc_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_acquire_rm_sysmem_pages(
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
            return -22;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _guard = LockGuard::acquire();
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::acquire_modeset_rm_sysmem_pages(
                h_client,
                h_memory,
                out_pages,
                out_page_count,
                out_size,
                out_pin_token,
            )
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (h_client, h_memory);
            *out_pages = ptr::null_mut();
            *out_page_count = 0;
            *out_size = 0;
            *out_pin_token = 0;
            -19
        }
    }
}

/// Reads slot `index` of a `0x00da` `NV_SEMAPHORE_SURFACE` handle owned by modeset client
/// `h_client` directly from its retained RM backing.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_read_semsurf(
    h_client: u32,
    h_semsurf: u32,
    index: u64,
    out_value: *mut u64,
) -> i32 {
    unsafe {
        if out_value.is_null() {
            return -22;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let _guard = LockGuard::acquire();
            let _node_guard = RmapiNodeLockGuard::acquire();
            crate::rmapi_node::read_modeset_semsurf_value(h_client, h_semsurf, index, &mut *out_value)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (h_client, h_semsurf, index);
            *out_value = 0;
            -19
        }
    }
}

/// Registers a VRAM or DMA-coherent display memory handle with GSP-RM when active.
/// Returns `NV_OK` (`0`) on success or `0x56` (`NV_ERR_NOT_SUPPORTED`) when no GSP-RM GPU is active.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nv_rs_modeset_gsp_register_mem(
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
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let _guard = LockGuard::acquire();
        let _node_guard = RmapiNodeLockGuard::acquire();
        let rc = crate::gsp_route::modeset_gsp_register_mem(
            gpu_id, h_client, h_device, h_memory, h_class, phys_addr, size, pte_kind, flags,
        );
        if rc == 0 && (h_class == 0 || h_class == 0x0040) {
            let _ = crate::rmapi_node::register_modeset_video_mem(
                h_client,
                h_device,
                h_memory,
                gpu_id,
                phys_addr,
                size,
                pte_kind as u8,
            );
        }
        rc
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (
            gpu_id, h_client, h_device, h_memory, h_class, phys_addr, size, pte_kind, flags,
        );
        0x56
    }
}

/// Allocates an `NV01_CONTEXT_DMA` (`0x0002`) handle on GSP-RM when active.
/// Returns `NV_OK` (`0`) on success or `0x56` (`NV_ERR_NOT_SUPPORTED`) when no GSP-RM GPU is active.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nv_rs_modeset_gsp_alloc_ctxdma(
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
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let _guard = LockGuard::acquire();
        let _node_guard = RmapiNodeLockGuard::acquire();
        crate::gsp_route::modeset_gsp_alloc_ctxdma(
            gpu_id,
            h_client,
            h_device,
            h_subdevice,
            h_ctxdma,
            h_memory,
            flags,
            offset,
            limit,
        )
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (
            gpu_id,
            h_client,
            h_device,
            h_subdevice,
            h_ctxdma,
            h_memory,
            flags,
            offset,
            limit,
        );
        0x56
    }
}

/// Binds an allocated `NV01_CONTEXT_DMA` handle to display channel `h_channel` on GSP-RM when active.
/// Returns `NV_OK` (`0`) on success or `0x56` (`NV_ERR_NOT_SUPPORTED`) when no GSP-RM GPU is active.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_gsp_bind_ctxdma(
    gpu_id: u32,
    h_client: u32,
    h_channel: u32,
    h_ctxdma: u32,
) -> u32 {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let _guard = LockGuard::acquire();
        let _node_guard = RmapiNodeLockGuard::acquire();
        crate::gsp_route::modeset_gsp_bind_ctxdma(gpu_id, h_client, h_channel, h_ctxdma)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, h_client, h_channel, h_ctxdma);
        0x56
    }
}

/// Detaches display channel `class`/`inst` from its push buffer through
/// `NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER` (`0x2080_0a58`) with nothing bound, so the FE
/// push-buffer client stops reading instance memory the next driver will reuse. The equivalent of nouveau
/// `r535_chan_fini()` -> `r535_disp_chan_set_pushbuf(..., NULL)`.
/// Returns `NV_OK` (`0`) on success or `0x56` (`NV_ERR_NOT_SUPPORTED`) when no GSP-RM GPU is active.
///
/// Strict lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_gsp_detach_pushbuf(
    gpu_id: u32,
    h_client: u32,
    h_class: u32,
    h_instance: u32,
) -> u32 {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let _guard = LockGuard::acquire();
        let _node_guard = RmapiNodeLockGuard::acquire();
        crate::gsp_route::modeset_gsp_detach_pushbuf(gpu_id, h_client, h_class, h_instance)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, h_client, h_class, h_instance);
        0x56
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_set_callbacks(cb: *const NvModesetCallbacks) -> i32 {
    unsafe {
        let _guard = LockGuard::acquire();
        let val = if cb.is_null() { None } else { Some(*cb) };
        reg_mut().set_callbacks(val)
    }
}

unsafe fn publish_modeset_version_cstr(ver: &[u8]) -> usize {
    unsafe {
        let len = ver.len().min(63);
        let dst = ptr::addr_of_mut!(MODESET_VERSION_CSTR).cast::<u8>();
        let mut i = 0usize;
        while i < len {
            ptr::write_volatile(dst.add(i), ver[i]);
            i += 1;
        }
        ptr::write_volatile(dst.add(len), 0);
        dst as usize
    }
}

/// Fills `nvidia_modeset_rm_ops_t` after validating `version_string` against the exact
/// in-kernel callback ABI implemented by this table (`NV_MODESET_VERSION_STRING`).
///
/// Permissive userspace RMAPI negotiation (`strict_version_check=0`) intentionally does NOT
/// relax this kernel-to-kernel callback handshake: newer `nvidia-modeset.ko` releases (e.g.
/// 610+/620+) declare incompatible `open_gpu`/`close_gpu` signatures (`reset_aware` arg) that
/// this 580-ABI table does not implement.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_modeset_get_rm_ops(rm_ops: *mut NvModesetRmOps) -> u32 {
    unsafe {
        if rm_ops.is_null() {
            return NvStatus(0x1f).0; // NV_ERR_INVALID_ARGUMENT
        }
        let ver_ptr = (*rm_ops).version_string as *const u8;
        if ver_ptr.is_null() {
            return NvStatus(0x1f).0;
        }
        let mut caller = [0u8; 64];
        let mut caller_len = 0usize;
        let mut found_nul = false;
        while caller_len < caller.len() {
            let b = *ver_ptr.add(caller_len);
            caller[caller_len] = b;
            if b == 0 {
                found_nul = true;
                break;
            }
            caller_len += 1;
        }
        let _guard = LockGuard::acquire();
        // Honor the module-configured 580.x driver_version (e.g. `driver_version=580.196.07`
        // for Ubuntu 580-open stock `nvidia-modeset.ko`), while strictly enforcing the 580.x
        // ABI branch (`"580."` prefix) so incompatible 610+/620+ `open_gpu` ABIs remain rejected.
        let mut cfg_ver = [0u8; 64];
        let cfg_len = {
            let _ver_guard = crate::rmapi_node::VersionLockGuard::acquire();
            nv_rs_core::rmapi::client::copy_configured_driver_version(&mut cfg_ver)
        };
        let expected: &[u8] = if cfg_len >= 4
            && cfg_ver[0] == b'5'
            && cfg_ver[1] == b'8'
            && cfg_ver[2] == b'0'
            && cfg_ver[3] == b'.'
        {
            &cfg_ver[..cfg_len]
        } else {
            NV_MODESET_VERSION_STRING.as_bytes()
        };
        let mut matched = found_nul && caller_len == expected.len();
        if matched {
            let mut i = 0usize;
            while i < caller_len {
                if core::hint::black_box(caller[i]) != expected[i] {
                    matched = false;
                    break;
                }
                i += 1;
            }
        }
        (*rm_ops).version_string = publish_modeset_version_cstr(expected);
        if !matched {
            return NvStatus(0xffff).0; // NV_ERR_GENERIC (matches nv-modeset-interface.c)
        }
        (*rm_ops).system_info = NvModesetSystemInfo {
            allow_write_combining: 1,
        };
        (*rm_ops).alloc_stack = nv_rs_modeset_alloc_stack as *const () as usize;
        (*rm_ops).free_stack = nv_rs_modeset_free_stack as *const () as usize;
        (*rm_ops).enumerate_gpus = nv_rs_modeset_enumerate_gpus as *const () as usize;
        (*rm_ops).open_gpu = nv_rs_modeset_open_gpu as *const () as usize;
        (*rm_ops).close_gpu = nv_rs_modeset_close_gpu as *const () as usize;
        (*rm_ops).op = nv_rs_modeset_op as *const () as usize;
        (*rm_ops).set_callbacks = nv_rs_modeset_set_callbacks as *const () as usize;
        0
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: returns the exact 580.178.04
/// `paramsSize` for `cmd` (0 if out of range).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_param_size_580(cmd: u32) -> u32 {
    nv_rs_core::nvkms::param_size_580(cmd)
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_ALLOC_DEVICE`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_alloc_device(
    address: u64,
    size: u32,
    rm_device_id: u32,
    mig_device: u32,
) -> i32 {
    match nv_rs_core::nvkms::validate_alloc_device(address, size, rm_device_id, mig_device) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_DECLARE_EVENT_INTEREST`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_event_interest(address: u64, size: u32, mask: u32) -> i32 {
    match nv_rs_core::nvkms::validate_event_interest(address, size, mask) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_ALLOC_SWAP_GROUP`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_validate_alloc_swap_group(
    address: u64,
    size: u32,
    head_masks: *const u32,
) -> i32 {
    if head_masks.is_null() {
        return nv_rs_core::nvkms::EINVAL;
    }
    let mut masks = [0u32; 8];
    let mut i = 0;
    while i < 8 {
        masks[i] = unsafe { *head_masks.add(i) };
        i += 1;
    }
    match nv_rs_core::nvkms::validate_alloc_swap_group(address, size, &masks) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// Global NVKMS exclusive display ownership table; caller (`nvidia_rs_modeset.c`)
/// serializes all mutations under `nv_rs_modeset_owner_lock`.
static mut NVKMS_OWNERSHIP: nv_rs_core::nvkms::OwnershipTable =
    nv_rs_core::nvkms::OwnershipTable::new();

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_FREE_DEVICE`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_free_device(
    address: u64,
    size: u32,
    device_handle: u32,
) -> i32 {
    match nv_rs_core::nvkms::validate_free_device(address, size, device_handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_QUERY_DISP`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_query_disp(
    address: u64,
    size: u32,
    device_exists: u8,
    disp_handle: u32,
    num_disps: u32,
) -> i32 {
    match nv_rs_core::nvkms::validate_query_disp(
        address,
        size,
        device_exists != 0,
        disp_handle,
        num_disps,
    ) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_cursor_image(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_cursor_image(address, size, device_handle, disp_handle, head)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_move_cursor(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_move_cursor(address, size, device_handle, disp_handle, head)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_lut(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_lut(address, size, device_handle, disp_handle, head)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_check_lut_notifier(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_check_lut_notifier(address, size, device_handle, disp_handle, head)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_idle_base_channel(
    address: u64,
    size: u32,
    device_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_idle_base_channel(address, size, device_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_declare_dynamic_dpy_interest(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_declare_dynamic_dpy_interest(
        address,
        size,
        device_handle,
        disp_handle,
        dpy_id,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_grant_permissions(
    address: u64,
    size: u32,
    device_handle: u32,
    fd: i32,
    perm_type: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_grant_permissions(address, size, device_handle, fd, perm_type)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_acquire_permissions(
    address: u64,
    size: u32,
    device_handle: u32,
    fd: i32,
) -> i32 {
    nv_rs_core::nvkms::validate_acquire_permissions(address, size, device_handle, fd)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_revoke_permissions(
    address: u64,
    size: u32,
    device_handle: u32,
    perm_type: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_revoke_permissions(address, size, device_handle, perm_type)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_query_dpy_crc32(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_query_dpy_crc32(address, size, device_handle, disp_handle, dpy_id)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_join_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_join_swap_group(address, size, device_handle, swap_group_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_leave_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_leave_swap_group(address, size, device_handle, swap_group_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_swap_group_clip_list(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
    n_clip_rects: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_swap_group_clip_list(
        address,
        size,
        device_handle,
        swap_group_handle,
        n_clip_rects,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_enable_vblank_sync_object(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_enable_vblank_sync_object(
        address,
        size,
        device_handle,
        disp_handle,
        head,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_disable_vblank_sync_object(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_disable_vblank_sync_object(
        address,
        size,
        device_handle,
        disp_handle,
        head,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_notify_vblank(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_notify_vblank(address, size, device_handle, disp_handle, head)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_query_connector_static_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    connector_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_query_connector_static_data(
        address,
        size,
        device_handle,
        disp_handle,
        connector_handle,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_query_connector_dynamic_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    connector_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_query_connector_dynamic_data(
        address,
        size,
        device_handle,
        disp_handle,
        connector_handle,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_query_dpy_static_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_query_dpy_static_data(
        address,
        size,
        device_handle,
        disp_handle,
        dpy_id,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_query_dpy_dynamic_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_query_dpy_dynamic_data(
        address,
        size,
        device_handle,
        disp_handle,
        dpy_id,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_mode_index(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_mode_index(address, size, device_handle, disp_handle, dpy_id)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_mode(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_mode(address, size, device_handle, disp_handle, dpy_id)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_mode(
    address: u64,
    size: u32,
    device_handle: u32,
    requested_disps_bitmask: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_mode(address, size, device_handle, requested_disps_bitmask)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_flip(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_flip(address, size, device_handle, disp_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_dpy_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_dpy_attribute(address, size, device_handle, disp_handle, dpy_id)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_dpy_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_dpy_attribute(address, size, device_handle, disp_handle, dpy_id)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_dpy_attribute_valid_values(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_dpy_attribute_valid_values(
        address,
        size,
        device_handle,
        disp_handle,
        dpy_id,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_disp_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_disp_attribute(address, size, device_handle, disp_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_disp_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_disp_attribute(address, size, device_handle, disp_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_disp_attribute_valid_values(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_disp_attribute_valid_values(
        address,
        size,
        device_handle,
        disp_handle,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_framelock_attribute(
    address: u64,
    size: u32,
    framelock_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_framelock_attribute(address, size, framelock_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_framelock_attribute(
    address: u64,
    size: u32,
    framelock_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_framelock_attribute(address, size, framelock_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_framelock_attr_valid_values(
    address: u64,
    size: u32,
    framelock_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_framelock_attribute_valid_values(
        address,
        size,
        framelock_handle,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_clear_unicast_event(
    address: u64,
    size: u32,
    event_fd: i32,
) -> i32 {
    nv_rs_core::nvkms::validate_clear_unicast_event(address, size, event_fd)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_3dvision_dongle_param_bytes(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_3dvision_dongle_param_bytes(
        address,
        size,
        device_handle,
        disp_handle,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_3dvision_aegis_params(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_3dvision_aegis_params(address, size, device_handle, disp_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_layer_position(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_layer_position(address, size, device_handle, disp_handle, head)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_register_deferred_request_fifo(
    address: u64,
    size: u32,
    device_handle: u32,
    surface_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_register_deferred_request_fifo(
        address,
        size,
        device_handle,
        surface_handle,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_unregister_deferred_request_fifo(
    address: u64,
    size: u32,
    device_handle: u32,
    fifo_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_unregister_deferred_request_fifo(
        address,
        size,
        device_handle,
        fifo_handle,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_grant_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
    fd: i32,
) -> i32 {
    nv_rs_core::nvkms::validate_grant_swap_group(address, size, device_handle, swap_group_handle, fd)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_acquire_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    fd: i32,
) -> i32 {
    nv_rs_core::nvkms::validate_acquire_swap_group(address, size, device_handle, fd)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_release_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_release_swap_group(address, size, device_handle, swap_group_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_switch_mux(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_switch_mux(address, size, device_handle, disp_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_mux_state(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_get_mux_state(address, size, device_handle, disp_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_set_fliplock_group(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_set_fliplock_group(address, size, device_handle, disp_handle, head)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_enable_vblank_sem_control(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_enable_vblank_sem_control(
        address,
        size,
        device_handle,
        disp_handle,
        head,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_disable_vblank_sem_control(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_disable_vblank_sem_control(
        address,
        size,
        device_handle,
        disp_handle,
        head,
    )
    .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_accel_vblank_sem_controls(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_accel_vblank_sem_controls(address, size, device_handle, disp_handle)
        .map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_580_cmd_63(
    address: u64,
    size: u32,
    device_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_580_cmd_63(address, size, device_handle).map_or_else(|e| e, |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_580_cmd_64(
    address: u64,
    size: u32,
    device_handle: u32,
) -> i32 {
    nv_rs_core::nvkms::validate_580_cmd_64(address, size, device_handle).map_or_else(|e| e, |()| 0)
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_QUERY_FRAMELOCK`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_query_framelock(
    address: u64,
    size: u32,
    framelock_handle: u32,
    num_framelocks: u32,
) -> i32 {
    match nv_rs_core::nvkms::validate_query_framelock(
        address,
        size,
        framelock_handle,
        num_framelocks,
    ) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_GET_NEXT_EVENT`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_get_next_event(address: u64, size: u32) -> i32 {
    match nv_rs_core::nvkms::validate_get_next_event(address, size) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_FREE_SWAP_GROUP`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_free_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> i32 {
    match nv_rs_core::nvkms::validate_free_swap_group(
        address,
        size,
        device_handle,
        swap_group_handle,
    ) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: grabs exclusive display ownership.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_ownership_grab(
    rm_device_id: u32,
    file_id: u64,
    device_handle: u32,
) -> i32 {
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_OWNERSHIP) };
    match tbl.grab(rm_device_id, file_id, device_handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: releases exclusive display ownership.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_ownership_release(
    rm_device_id: u32,
    file_id: u64,
    device_handle: u32,
) -> i32 {
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_OWNERSHIP) };
    match tbl.release(rm_device_id, file_id, device_handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: checks exclusive display ownership.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_ownership_is_owner(
    rm_device_id: u32,
    file_id: u64,
    device_handle: u32,
) -> u8 {
    let tbl = unsafe { &*core::ptr::addr_of!(NVKMS_OWNERSHIP) };
    u8::from(tbl.is_owner(rm_device_id, file_id, device_handle))
}

/// FFI entry point for `nvidia_rs_modeset.ko`: clears ownership for one device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_ownership_release_device(file_id: u64, device_handle: u32) {
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_OWNERSHIP) };
    tbl.release_device(file_id, device_handle);
}

/// FFI entry point for `nvidia_rs_modeset.ko`: clears all ownership for a closed file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_ownership_release_file(file_id: u64) {
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_OWNERSHIP) };
    tbl.release_all_for_file(file_id);
}

static mut NVKMS_SURFACES: nv_rs_core::nvkms::SurfaceRegistry =
    nv_rs_core::nvkms::SurfaceRegistry::new();

/// FFI entry point for `nvidia_rs_modeset.ko`: registers a surface (`NVKMS_IOCTL_REGISTER_SURFACE`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_register(
    file_id: u64,
    device_handle: u32,
    rm_device_id: u32,
    use_fd: u8,
    plane0_fd: i32,
    plane0_offset: u64,
    plane0_pitch: u32,
    plane0_size: u64,
    width: u32,
    height: u32,
    layout: u32,
    format: u32,
    backing_token: u64,
    out_surface_handle: *mut u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    match reg.register_with_backing(
        file_id,
        device_handle,
        rm_device_id,
        use_fd != 0,
        plane0_fd,
        plane0_offset,
        plane0_pitch,
        plane0_size,
        width,
        height,
        layout,
        format,
        backing_token,
    ) {
        Ok(h) => {
            if !out_surface_handle.is_null() {
                unsafe { *out_surface_handle = h };
            }
            0
        }
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: unregisters a surface (`NVKMS_IOCTL_UNREGISTER_SURFACE`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_unregister(
    file_id: u64,
    device_handle: u32,
    surface_handle: u32,
    skip_sync: u8,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    match reg.unregister(file_id, device_handle, surface_handle, skip_sync != 0) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: binds a surface grant fd (`NVKMS_IOCTL_GRANT_SURFACE`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_grant(
    owner_file_id: u64,
    device_handle: u32,
    surface_handle: u32,
    grant_file_id: u64,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    match reg.grant(owner_file_id, device_handle, surface_handle, grant_file_id) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: queries the `rm_device_id` of a grant fd.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_grant_rm_device(
    grant_file_id: u64,
    out_rm_device_id: *mut u32,
) -> i32 {
    let reg = unsafe { &*core::ptr::addr_of!(NVKMS_SURFACES) };
    match reg.grant_target_rm_device_id(grant_file_id) {
        Some(rm_id) => {
            if !out_rm_device_id.is_null() {
                unsafe { *out_rm_device_id = rm_id };
            }
            0
        }
        None => nv_rs_core::nvkms::EINVAL,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: acquires a granted surface (`NVKMS_IOCTL_ACQUIRE_SURFACE`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_acquire(
    acquirer_file_id: u64,
    acquirer_device_handle: u32,
    acquirer_rm_device_id: u32,
    grant_file_id: u64,
    out_surface_handle: *mut u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    match reg.acquire(
        acquirer_file_id,
        acquirer_device_handle,
        acquirer_rm_device_id,
        grant_file_id,
    ) {
        Ok(h) => {
            if !out_surface_handle.is_null() {
                unsafe { *out_surface_handle = h };
            }
            0
        }
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: releases an acquired surface (`NVKMS_IOCTL_RELEASE_SURFACE`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_release(
    acquirer_file_id: u64,
    device_handle: u32,
    surface_handle: u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    match reg.release(acquirer_file_id, device_handle, surface_handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_modeset.ko`: releases all surfaces for one device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_release_device(file_id: u64, device_handle: u32) {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    reg.release_device(file_id, device_handle);
}

/// FFI entry point for `nvidia_rs_modeset.ko`: releases all surfaces/grants/acquires for a closed file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_release_file(file_id: u64) {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    reg.release_file(file_id);
}

/// FFI entry point for `nvidia_rs_modeset.ko`: pops the next backing token for a
/// fully reaped surface (0 when none remain).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_pop_reaped_backing() -> u64 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SURFACES) };
    reg.pop_reaped_backing()
}

/// FFI entry point for `nvidia_rs_modeset.ko`: validates `NVKMS_IOCTL_FRAMEBUFFER_CONSOLE_DISABLED`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_fbcon_disabled_userspace(
    address: u64,
    size: u32,
    device_exists: u8,
) -> i32 {
    match nv_rs_core::nvkms::validate_fbcon_disabled_userspace(address, size, device_exists != 0) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY`
/// via the unit-tested `nv_rs_core::drm::validate_gem_alloc_nvkms_with_page_size` implementation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_drm_validate_gem_alloc_nvkms(
    modeset_enabled: u8,
    pad0: u16,
    pad1: u32,
    memory_size: u64,
    page_size: u64,
    out_aligned_size: *mut u64,
) -> i32 {
    match nv_rs_core::drm::validate_gem_alloc_nvkms_with_page_size(
        modeset_enabled != 0,
        pad0,
        pad1,
        memory_size,
        page_size,
    ) {
        Ok(aligned) => {
            if !out_aligned_size.is_null() {
                unsafe { *out_aligned_size = aligned };
            }
            0
        }
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_GEM_IMPORT_USERSPACE_MEMORY`
/// via the unit-tested `nv_rs_core::drm::validate_gem_import_userspace_with_page_size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_drm_validate_gem_import_userspace(
    address: u64,
    size: u64,
    page_size: u64,
    out_pages_count: *mut u64,
) -> i32 {
    match nv_rs_core::drm::validate_gem_import_userspace_with_page_size(address, size, page_size) {
        Ok(pages_count) => {
            if !out_pages_count.is_null() {
                unsafe { *out_pages_count = pages_count };
            }
            0
        }
        Err(err) => err,
    }
}

fn gem_type_from_u32(v: u32) -> Option<nv_rs_core::drm::GemObjectType> {
    match v {
        0 => Some(nv_rs_core::drm::GemObjectType::NvkmsMemory),
        1 => Some(nv_rs_core::drm::GemObjectType::DmaBuf),
        2 => Some(nv_rs_core::drm::GemObjectType::UserMemory),
        3 => Some(nv_rs_core::drm::GemObjectType::SemSurf),
        4 => Some(nv_rs_core::drm::GemObjectType::PrimeFenceCtx),
        _ => None,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_SEMSURF_FENCE_CTX_CREATE`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_semsurf_fence_ctx_create(
    modeset_enabled: u8,
    pad: u32,
    nvkms_params_ptr: u64,
    nvkms_params_size: u64,
) -> i32 {
    match nv_rs_core::drm::validate_semsurf_fence_ctx_create(
        modeset_enabled != 0,
        pad,
        nvkms_params_ptr,
        nvkms_params_size,
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_SEMSURF_FENCE_CREATE`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_semsurf_fence_create(
    modeset_enabled: u8,
    pad: u32,
    ctx_type: u32,
) -> i32 {
    match nv_rs_core::drm::validate_semsurf_fence_create(
        modeset_enabled != 0,
        pad,
        gem_type_from_u32(ctx_type),
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_SEMSURF_FENCE_WAIT`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_semsurf_fence_wait(
    modeset_enabled: u8,
    fd: i32,
    pre_wait_value: u64,
    post_wait_value: u64,
    ctx_type: u32,
) -> i32 {
    match nv_rs_core::drm::validate_semsurf_fence_wait(
        modeset_enabled != 0,
        fd,
        pre_wait_value,
        post_wait_value,
        gem_type_from_u32(ctx_type),
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_SEMSURF_FENCE_ATTACH`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_semsurf_fence_attach(
    modeset_enabled: u8,
    target_present: u8,
    ctx_type: u32,
) -> i32 {
    match nv_rs_core::drm::validate_semsurf_fence_attach(
        modeset_enabled != 0,
        target_present != 0,
        gem_type_from_u32(ctx_type),
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_GEM_IMPORT_NVKMS_MEMORY`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_drm_validate_gem_import_nvkms(
    modeset_enabled: u8,
    mem_size: u64,
    nvkms_params_ptr: u64,
    nvkms_params_size: u64,
    page_size: u64,
    out_aligned_size: *mut u64,
) -> i32 {
    match nv_rs_core::drm::validate_gem_import_nvkms_with_page_size(
        modeset_enabled != 0,
        mem_size,
        nvkms_params_ptr,
        nvkms_params_size,
        page_size,
    ) {
        Ok(aligned) => {
            if !out_aligned_size.is_null() {
                unsafe { *out_aligned_size = aligned };
            }
            0
        }
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_gem_export_nvkms(
    modeset_enabled: u8,
    pad: u32,
    obj_type: u32,
    nvkms_params_ptr: u64,
    nvkms_params_size: u64,
) -> i32 {
    match nv_rs_core::drm::validate_gem_export_nvkms(
        modeset_enabled != 0,
        pad,
        gem_type_from_u32(obj_type),
        nvkms_params_ptr,
        nvkms_params_size,
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_gem_export_dmabuf(
    modeset_enabled: u8,
    pad: u32,
    obj_type: u32,
    nvkms_params_ptr: u64,
    nvkms_params_size: u64,
) -> i32 {
    match nv_rs_core::drm::validate_gem_export_dmabuf(
        modeset_enabled != 0,
        pad,
        gem_type_from_u32(obj_type),
        nvkms_params_ptr,
        nvkms_params_size,
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_PRIME_FENCE_CONTEXT_CREATE`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_prime_fence_ctx_create(
    modeset_enabled: u8,
    index: u32,
    size: u64,
    import_ptr: u64,
    import_size: u64,
    event_ptr: u64,
    event_size: u64,
) -> i32 {
    match nv_rs_core::drm::validate_prime_fence_ctx_create_with_index(
        modeset_enabled != 0,
        index,
        size,
        import_ptr,
        import_size,
        event_ptr,
        event_size,
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

/// FFI entry point for `nvidia_rs_drm.ko`: validates `DRM_IOCTL_NVIDIA_GEM_PRIME_FENCE_ATTACH`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_drm_validate_gem_prime_fence_attach(
    modeset_enabled: u8,
    pad: u32,
    target_present: u8,
    ctx_type: u32,
) -> i32 {
    match nv_rs_core::drm::validate_gem_prime_fence_attach(
        modeset_enabled != 0,
        pad,
        target_present != 0,
        gem_type_from_u32(ctx_type),
    ) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

// =========================================================================
// Stage 2 Standalone NVKMS Stateful Backend FFI Exports
// (All mutations serialized under `nv_rs_modeset_owner_lock` in C.)
// =========================================================================

static mut NVKMS_PERMS: nv_rs_core::nvkms::state::PermissionTable =
    nv_rs_core::nvkms::state::PermissionTable::new();
static mut NVKMS_FIFOS: nv_rs_core::nvkms::state::DeferredFifoRegistry =
    nv_rs_core::nvkms::state::DeferredFifoRegistry::new();
static mut NVKMS_SWAP_GROUPS: nv_rs_core::nvkms::state::SwapGroupRegistry =
    nv_rs_core::nvkms::state::SwapGroupRegistry::new();
static mut NVKMS_DISP_CTRL: nv_rs_core::nvkms::state::DisplayControlState =
    nv_rs_core::nvkms::state::DisplayControlState::new();

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_mode_from_edid(
    edid: *const u8,
    edid_len: u32,
    mode_index: u32,
    out_timing: *mut nv_rs_core::nvkms::modes::NvkmsModeTiming,
) -> i32 {
    if out_timing.is_null() {
        return nv_rs_core::nvkms::EINVAL;
    }
    let slice = if edid.is_null() || edid_len == 0 {
        &[][..]
    } else {
        let n = (edid_len as usize).min(2048);
        unsafe { core::slice::from_raw_parts(edid, n) }
    };
    let out = unsafe { &mut *out_timing };
    nv_rs_core::nvkms::modes::validate_mode_index_from_edid(slice, mode_index, out)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_mode_validate(
    timing: *const nv_rs_core::nvkms::modes::NvkmsModeTiming,
    max_w: u32,
    max_h: u32,
    max_pclk_khz: u32,
) -> i32 {
    if timing.is_null() {
        return nv_rs_core::nvkms::EINVAL;
    }
    let t = unsafe { &*timing };
    match nv_rs_core::nvkms::modes::validate_mode_timing(t, max_w, max_h, max_pclk_khz) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_edid_name(
    edid: *const u8,
    edid_len: u32,
    out_name: *mut u8,
    out_cap: u32,
) -> u32 {
    if edid.is_null() || edid_len < 128 || out_name.is_null() || out_cap == 0 {
        return 0;
    }
    let slice = unsafe { core::slice::from_raw_parts(edid, (edid_len as usize).min(2048)) };
    let dst = unsafe { core::slice::from_raw_parts_mut(out_name, (out_cap as usize).min(128)) };
    nv_rs_core::nvkms::modes::extract_edid_monitor_name(slice, dst) as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_surface_exists(
    file_id: u64,
    device_handle: u32,
    surface_handle: u32,
) -> u8 {
    let reg = unsafe { &*core::ptr::addr_of!(NVKMS_SURFACES) };
    if reg.exists(file_id, device_handle, surface_handle) {
        1
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_validate_flip_580(
    address: u64,
    size: u32,
    device_handle: u32,
    p_flip_head: u64,
    num_flip_heads: u32,
) -> i32 {
    match nv_rs_core::nvkms::validate_flip_580(
        address,
        size,
        device_handle,
        p_flip_head,
        num_flip_heads,
    ) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvkms_event_interest_ok(address: u64, size: u32, mask: u32) -> i32 {
    match nv_rs_core::nvkms::state::validate_event_interest_mask(address, size, mask) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_grant(
    owner_file_id: u64,
    owner_device_handle: u32,
    rm_device_id: u32,
    grant_file_id: u64,
    perm_type: u32,
    payload: *const u8,
) -> i32 {
    if payload.is_null() {
        return nv_rs_core::nvkms::EINVAL;
    }
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_PERMS) };
    let pay = unsafe { &*(payload as *const [u8; nv_rs_core::nvkms::state::PERM_PAYLOAD_BYTES]) };
    match tbl.grant(
        owner_file_id,
        owner_device_handle,
        rm_device_id,
        grant_file_id,
        perm_type,
        pay,
    ) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_grant_rm_dev(
    grant_file_id: u64,
    out_rm_device_id: *mut u32,
) -> i32 {
    let tbl = unsafe { &*core::ptr::addr_of!(NVKMS_PERMS) };
    match tbl.grant_rm_device(grant_file_id) {
        Ok(id) => {
            if !out_rm_device_id.is_null() {
                unsafe { *out_rm_device_id = id };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_acquire(
    acquirer_file_id: u64,
    acquirer_device_handle: u32,
    acquirer_rm_device_id: u32,
    grant_file_id: u64,
    out_perm_type: *mut u32,
    out_payload: *mut u8,
    out_pending_token: *mut u64,
) -> i32 {
    if out_payload.is_null() {
        return nv_rs_core::nvkms::EINVAL;
    }
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_PERMS) };
    let out_pay =
        unsafe { &mut *(out_payload as *mut [u8; nv_rs_core::nvkms::state::PERM_PAYLOAD_BYTES]) };
    match tbl.acquire(
        acquirer_file_id,
        acquirer_device_handle,
        acquirer_rm_device_id,
        grant_file_id,
        out_pay,
    ) {
        Ok((pt, tok)) => {
            if !out_perm_type.is_null() {
                unsafe { *out_perm_type = pt };
            }
            if !out_pending_token.is_null() {
                unsafe { *out_pending_token = tok };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_commit(grant_file_id: u64, pending_token: u64) {
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_PERMS) };
    tbl.commit_acquire(grant_file_id, pending_token);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_rollback(
    acquirer_file_id: u64,
    acquirer_device_handle: u32,
    grant_file_id: u64,
    pending_token: u64,
) {
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_PERMS) };
    tbl.rollback_acquire(
        acquirer_file_id,
        acquirer_device_handle,
        grant_file_id,
        pending_token,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_revoke_expl(
    owner_file_id: u64,
    rm_device_id: u32,
    perm_type: u32,
    payload: *const u8,
) -> i32 {
    if payload.is_null() {
        return nv_rs_core::nvkms::EINVAL;
    }
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_PERMS) };
    let pay = unsafe { &*(payload as *const [u8; nv_rs_core::nvkms::state::PERM_PAYLOAD_BYTES]) };
    match tbl.revoke_explicit(owner_file_id, rm_device_id, perm_type, pay) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_revoke(
    owner_file_id: u64,
    rm_device_id: u32,
    type_mask: u32,
    dpy_mask: u32,
) -> i32 {
    let tbl = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_PERMS) };
    match tbl.revoke(owner_file_id, rm_device_id, type_mask, dpy_mask) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_perm_has(
    file_id: u64,
    rm_device_id: u32,
    perm_type: u32,
) -> u8 {
    let tbl = unsafe { &*core::ptr::addr_of!(NVKMS_PERMS) };
    if tbl.has_permission(file_id, rm_device_id, perm_type) {
        1
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_fifo_register(
    file_id: u64,
    device_handle: u32,
    surface_handle: u32,
    out_fifo_handle: *mut u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_FIFOS) };
    match reg.register(file_id, device_handle, surface_handle) {
        Ok(h) => {
            if !out_fifo_handle.is_null() {
                unsafe { *out_fifo_handle = h };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_fifo_unregister(
    file_id: u64,
    device_handle: u32,
    fifo_handle: u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_FIFOS) };
    match reg.unregister(file_id, device_handle, fifo_handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_alloc(
    owner_file_id: u64,
    owner_device_handle: u32,
    rm_device_id: u32,
    head_masks: *const u32,
    num_disps: u32,
    num_heads: u32,
    out_handle: *mut u32,
) -> i32 {
    if head_masks.is_null() {
        return nv_rs_core::nvkms::EINVAL;
    }
    let mut masks = [0u32; 8];
    let mut i = 0;
    while i < 8 {
        masks[i] = unsafe { *head_masks.add(i) };
        i += 1;
    }
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.alloc(
        owner_file_id,
        owner_device_handle,
        rm_device_id,
        &masks,
        num_disps,
        num_heads,
    ) {
        Ok(h) => {
            if !out_handle.is_null() {
                unsafe { *out_handle = h };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_free(
    owner_file_id: u64,
    device_handle: u32,
    handle: u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.free(owner_file_id, device_handle, handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_grant(
    owner_file_id: u64,
    device_handle: u32,
    handle: u32,
    grant_file_id: u64,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.grant(owner_file_id, device_handle, handle, grant_file_id) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_grant_rm_dev(
    grant_file_id: u64,
    out_rm_device_id: *mut u32,
) -> i32 {
    let reg = unsafe { &*core::ptr::addr_of!(NVKMS_SWAP_GROUPS) };
    match reg.grant_rm_device(grant_file_id) {
        Ok(id) => {
            if !out_rm_device_id.is_null() {
                unsafe { *out_rm_device_id = id };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_acquire(
    acquirer_file_id: u64,
    acquirer_device_handle: u32,
    acquirer_rm_device_id: u32,
    grant_file_id: u64,
    out_handle: *mut u32,
    out_pending_token: *mut u64,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.acquire(
        acquirer_file_id,
        acquirer_device_handle,
        acquirer_rm_device_id,
        grant_file_id,
    ) {
        Ok((h, tok)) => {
            if !out_handle.is_null() {
                unsafe { *out_handle = h };
            }
            if !out_pending_token.is_null() {
                unsafe { *out_pending_token = tok };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_commit(grant_file_id: u64, pending_token: u64) {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    reg.commit_acquire(grant_file_id, pending_token);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_rollback(
    grant_file_id: u64,
    acquirer_file_id: u64,
    device_handle: u32,
    handle: u32,
    pending_token: u64,
) {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    reg.rollback_acquire(
        grant_file_id,
        acquirer_file_id,
        device_handle,
        handle,
        pending_token,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_release(
    acquirer_file_id: u64,
    device_handle: u32,
    handle: u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.release(acquirer_file_id, device_handle, handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_join(
    file_id: u64,
    device_handle: u32,
    handle: u32,
    member_id: u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.join_is_new(file_id, device_handle, handle, member_id) {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_leave(
    file_id: u64,
    device_handle: u32,
    handle: u32,
    member_id: u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.leave(file_id, device_handle, handle, member_id) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_sg_set_clip(
    file_id: u64,
    device_handle: u32,
    handle: u32,
    n_clip_rects: u32,
) -> i32 {
    let reg = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS) };
    match reg.set_clip_list(file_id, device_handle, handle, n_clip_rects) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_dpy_attr_set(
    rm_device_id: u32,
    dpy_id: u32,
    attr: u32,
    value: i64,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.set_dpy_attr(rm_device_id, dpy_id, attr, value) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_dpy_attr_get(
    rm_device_id: u32,
    dpy_id: u32,
    attr: u32,
    out_val: *mut i64,
) -> i32 {
    let st = unsafe { &*core::ptr::addr_of!(NVKMS_DISP_CTRL) };
    match st.get_dpy_attr(rm_device_id, dpy_id, attr) {
        Ok(v) => {
            if !out_val.is_null() {
                unsafe { *out_val = v };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_dpy_attr_valid(
    attr: u32,
    out_valid: *mut nv_rs_core::nvkms::state::NvkmsAttrValidValues,
) -> i32 {
    match nv_rs_core::nvkms::state::dpy_attr_spec(attr) {
        Some((_, vv)) => {
            if !out_valid.is_null() {
                unsafe { *out_valid = vv };
            }
            0
        }
        None => nv_rs_core::nvkms::EINVAL,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_disp_attr_set(
    rm_device_id: u32,
    disp_handle: u32,
    attr: u32,
    value: i64,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.set_disp_attr(rm_device_id, disp_handle, attr, value) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_disp_attr_get(
    rm_device_id: u32,
    disp_handle: u32,
    attr: u32,
    out_val: *mut i64,
) -> i32 {
    let st = unsafe { &*core::ptr::addr_of!(NVKMS_DISP_CTRL) };
    match st.get_disp_attr(rm_device_id, disp_handle, attr) {
        Ok(v) => {
            if !out_val.is_null() {
                unsafe { *out_val = v };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_disp_attr_valid(
    attr: u32,
    out_valid: *mut nv_rs_core::nvkms::state::NvkmsAttrValidValues,
) -> i32 {
    match nv_rs_core::nvkms::state::disp_attr_spec(attr) {
        Some((_, vv)) => {
            if !out_valid.is_null() {
                unsafe { *out_valid = vv };
            }
            0
        }
        None => nv_rs_core::nvkms::EINVAL,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_vblank_sync_en(
    file_id: u64,
    device_handle: u32,
    rm_device_id: u32,
    head: u32,
    out_handle: *mut u32,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.enable_vblank_sync(file_id, device_handle, rm_device_id, head) {
        Ok(h) => {
            if !out_handle.is_null() {
                unsafe { *out_handle = h };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_vblank_sync_dis(
    file_id: u64,
    device_handle: u32,
    head: u32,
    handle: u32,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.disable_vblank_sync(file_id, device_handle, head, handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_vblank_sem_en(
    file_id: u64,
    device_handle: u32,
    rm_device_id: u32,
    head: u32,
    out_handle: *mut u32,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.enable_vblank_sem(file_id, device_handle, rm_device_id, head) {
        Ok(h) => {
            if !out_handle.is_null() {
                unsafe { *out_handle = h };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_vblank_sem_dis(
    file_id: u64,
    device_handle: u32,
    head: u32,
    handle: u32,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.disable_vblank_sem(file_id, device_handle, head, handle) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_vblank_sem_accel(
    rm_device_id: u32,
    head_mask: u32,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.accel_vblank_sems(rm_device_id, head_mask) {
        Ok(_) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_fliplock_set(
    rm_device_id: u32,
    head: u32,
    group_id: u32,
) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.set_fliplock_group(rm_device_id, head, group_id) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_mux_switch(rm_device_id: u32, target_state: u32) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.switch_mux(rm_device_id, target_state) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_mux_get(rm_device_id: u32, out_state: *mut u32) -> i32 {
    let st = unsafe { &*core::ptr::addr_of!(NVKMS_DISP_CTRL) };
    match st.get_mux_state(rm_device_id) {
        Ok(v) => {
            if !out_state.is_null() {
                unsafe { *out_state = v };
            }
            0
        }
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_cmd64_mark(rm_device_id: u32, index: u32) -> i32 {
    let st = unsafe { &mut *core::ptr::addr_of_mut!(NVKMS_DISP_CTRL) };
    match st.mark_cmd64_slot(rm_device_id, index) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// Decodes a 32-byte (8x u32) hardware NVDisplay CRC32 DMA notifier (`nvkms-dma.c:394-458`).
/// Returns `0` when a valid CRC32 snapshot is decoded, `-EAGAIN` (`-11`) when pending/overflow,
/// or `-EINVAL` (`-22`) on invalid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_decode_crc32_notifier(
    words: *const u32,
    comp_out: *mut u32,
    rg_out: *mut u32,
    out_out: *mut u32,
) -> i32 {
    use nv_rs_core::nvkms::state::{Crc32BitField, decode_crc32_notifier};
    if words.is_null() {
        return -22;
    }
    let raw = unsafe { core::slice::from_raw_parts(words, 336) };
    // Exact stock 580.178.04 clc37dcrcnotif.h layout:
    //   STATUS_0 (word 0): DONE=0:0, COMPOSITOR/RG/PRIMARY_OUTPUT_OVERFLOW=5:3, COUNT=27:16
    //   CRC_ENTRY0: COMPOSITOR=word 11 (0x0B), RG=word 12 (0x0C), PRIMARY_OUTPUT=word 13 (0x0D)
    //   CRC_ENTRY1 starts at word 21 (0x15), stride = 10 words; 32 entries = 331 words <= 336.
    let count_f = Crc32BitField {
        word_offset: 0,
        base_bit: 16,
        extent_bit: 27,
    };
    let overflow_f = Crc32BitField {
        word_offset: 0,
        base_bit: 3,
        extent_bit: 5,
    };
    let comp_f = Crc32BitField {
        word_offset: 11,
        base_bit: 0,
        extent_bit: 31,
    };
    let rg_f = Crc32BitField {
        word_offset: 12,
        base_bit: 0,
        extent_bit: 31,
    };
    let out_f = Crc32BitField {
        word_offset: 13,
        base_bit: 0,
        extent_bit: 31,
    };
    let raw_count = (raw[0] >> 16) & 0xfff;
    let entry_index: usize = if raw_count == 0 {
        0
    } else {
        (raw_count - 1).min(31) as usize
    };
    match decode_crc32_notifier(
        raw,
        10,
        32,
        entry_index,
        count_f,
        overflow_f,
        comp_f,
        rg_f,
        out_f,
    ) {
        Ok((_, Some(snap))) => {
            if !comp_out.is_null() {
                unsafe { *comp_out = snap.compositor_crc32 };
            }
            if !rg_out.is_null() {
                unsafe { *rg_out = snap.raster_generator_crc32 };
            }
            if !out_out.is_null() {
                unsafe { *out_out = snap.output_crc32 };
            }
            0
        }
        Ok((_, None)) => -11,
        Err(e) => e,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_state_rel_dev(file_id: u64, device_handle: u32) {
    unsafe {
        (*core::ptr::addr_of_mut!(NVKMS_PERMS)).release_device(file_id, device_handle);
        (*core::ptr::addr_of_mut!(NVKMS_FIFOS)).release_device(file_id, device_handle);
        (*core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS)).release_device(file_id, device_handle);
        (*core::ptr::addr_of_mut!(NVKMS_DISP_CTRL)).release_device(file_id, device_handle);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nvkms_state_rel_file(file_id: u64) {
    unsafe {
        (*core::ptr::addr_of_mut!(NVKMS_PERMS)).release_file(file_id);
        (*core::ptr::addr_of_mut!(NVKMS_FIFOS)).release_file(file_id);
        (*core::ptr::addr_of_mut!(NVKMS_SWAP_GROUPS)).release_file(file_id);
        (*core::ptr::addr_of_mut!(NVKMS_DISP_CTRL)).release_file(file_id);
    }
}

/// Mode & sink descriptor passed to [`nv_rs_modeset_plan_dp_dsc`].
/// Layout matches `struct nv_rs_dp_dsc_mode` in `kernel-open/nvidia-modeset/nvidia_rs_modeset.c`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NvRsDpDscMode {
    pub pclk_hz: u64,
    pub core_class: u32,
    pub hactive: u32,
    pub htotal: u32,
    pub vactive: u32,
    pub bpc: u32,
    pub override_bpp_x16: u32,
    pub sink_fec_cap: u8,
    pub dual_mode: u8,
    pub sink_max_link_bw: u8,
    pub sink_max_lanes: u8,
    pub pad: [u8; 4],
}

/// Complete DP 1.4a DSC link, SST watermark, EVO3/EVO4 Core register, and 128-byte PPS plan.
/// Layout matches `struct nv_rs_dp_dsc_plan` in `kernel-open/nvidia-modeset/nvidia_rs_modeset.c`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NvRsDpDscPlan {
    pub dsc_enabled: u32,
    pub dual_mode: u32,
    pub bpp_x16: u32,
    pub slice_count: u32,
    pub slice_width: u32,
    pub slice_height: u32,
    pub slice_count_mask: u32,
    pub link_bw: u32,
    pub lane_count: u32,
    pub tu_size: u32,
    pub watermark: u32,
    pub hblank_sym: u32,
    pub vblank_sym: u32,
    pub dsc_ctrl_val: u32,
    pub dsc_pps_ctrl_val: u32,
    pub dsc_pps_head_val: u32,
    pub pps: [u32; 32],
}

const _: () = {
    assert!(core::mem::size_of::<NvRsDpDscMode>() == 40);
    assert!(core::mem::size_of::<NvRsDpDscPlan>() == 192);
};

/// Pure DP 1.4a DSC planner exported to `nvidia_rs_modeset.ko`.
///
/// Parses GPU `NV0073_CTRL_CMD_DP_GET_CAPS` (60 B R580 or 64 B R620+) and Sink DPCD
/// `0x00060..=0x0006f` + `0x00090`, computes the exact stock VESA DSC 1.2a PPS and
/// SST FEC watermarks (`tuSize`/`waterMark`/`hBlankSym`/`vBlankSym`), and encodes
/// EVO3/EVO4 `HEAD_SET_DSC_*` words directly into `out_plan` without extra stack copies.
///
/// Returns `0` on success, `-22` (`-EINVAL`) on bad arguments, `-95` (`-EOPNOTSUPP`) when
/// GPU/sink/FEC/format/bpc is unsupported, or `-34` (`-ERANGE`) on bandwidth/watermark failure.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_plan_dp_dsc(
    dp_caps_raw: *const u8,
    dp_caps_len: u32,
    sink_dpcd_60: *const u8,
    sink_dpcd_60_len: u32,
    mode: *const NvRsDpDscMode,
    out_plan: *mut NvRsDpDscPlan,
) -> i32 {
    use nv_rs_core::gpu::dp_dsc::{
        plan_dp14_dsc_into_pps, DpGpuDscCaps, DpSinkDscCaps, DscError, DscModeConfig,
        DPCD_DSC_CAPS_LEN,
    };

    if dp_caps_raw.is_null()
        || sink_dpcd_60.is_null()
        || mode.is_null()
        || out_plan.is_null()
        || (sink_dpcd_60_len as usize) < DPCD_DSC_CAPS_LEN
    {
        return -22; // -EINVAL
    }

    let out = unsafe { &mut *out_plan };
    out.dsc_enabled = 0;
    out.dual_mode = 0;
    out.bpp_x16 = 0;
    out.slice_count = 0;
    out.slice_width = 0;
    out.slice_height = 0;
    out.slice_count_mask = 0;
    out.link_bw = 0;
    out.lane_count = 0;
    out.tu_size = 0;
    out.watermark = 0;
    out.hblank_sym = 0;
    out.vblank_sym = 0;
    out.dsc_ctrl_val = 0;
    out.dsc_pps_ctrl_val = 0;
    out.dsc_pps_head_val = 0;

    let caps_slice = unsafe { slice::from_raw_parts(dp_caps_raw, dp_caps_len as usize) };
    let dpcd_slice = unsafe { slice::from_raw_parts(sink_dpcd_60, DPCD_DSC_CAPS_LEN) };
    let m = unsafe { *mode };

    let gpu = match DpGpuDscCaps::parse_dp_get_caps(caps_slice) {
        Ok(g) => g,
        Err(DscError::InvalidParameter) => return -22,
        Err(_) => return -95,
    };
    let sink = match DpSinkDscCaps::parse_dpcd(dpcd_slice, m.sink_fec_cap)
        .and_then(|s| s.with_link_caps(m.sink_max_link_bw, m.sink_max_lanes))
    {
        Ok(s) => s,
        Err(DscError::InvalidParameter) => return -22,
        Err(_) => return -95,
    };

    let cfg = DscModeConfig {
        active_width: m.hactive,
        active_height: m.vactive,
        htotal: m.htotal,
        pclk_hz: m.pclk_hz,
        bpc: m.bpc,
        convert_rgb: true,
        dual_mode: m.dual_mode != 0,
        override_bpp_x16: m.override_bpp_x16,
        forced_slice_count: 0,
    };

    match plan_dp14_dsc_into_pps(&gpu, &sink, m.core_class, &cfg, &mut out.pps) {
        Ok(meta) => {
            out.dsc_enabled = 1;
            out.dual_mode = u32::from(meta.dual_mode);
            out.bpp_x16 = meta.bpp_x16;
            out.slice_count = meta.slice_count;
            out.slice_width = meta.slice_width;
            out.slice_height = meta.slice_height;
            out.slice_count_mask = meta.slice_count_mask;
            out.link_bw = meta.link_bw;
            out.lane_count = meta.lane_count;
            out.tu_size = meta.watermark.tu_size;
            out.watermark = meta.watermark.watermark;
            out.hblank_sym = meta.watermark.hblank_sym;
            out.vblank_sym = meta.watermark.vblank_sym;
            out.dsc_ctrl_val = meta.dsc_ctrl_val;
            out.dsc_pps_ctrl_val = meta.dsc_pps_ctrl_val;
            out.dsc_pps_head_val = meta.dsc_pps_head_val;
            0
        }
        Err(
            DscError::UnsupportedByGpu
            | DscError::UnsupportedBySink
            | DscError::FecUnsupported
            | DscError::UnsupportedColorFormat
            | DscError::UnsupportedBpc
            | DscError::NoCommonSliceCount,
        ) => -95, // -EOPNOTSUPP
        Err(
            DscError::InsufficientBandwidth
            | DscError::WatermarkFailed
            | DscError::InvalidBpp
            | DscError::InvalidPeakThroughput
            | DscError::InvalidSliceWidth
            | DscError::InvalidSliceHeight,
        ) => -34, // -ERANGE
        Err(DscError::InvalidParameter) => -22, // -EINVAL
    }
}

/// Computes exact DP 1.4a uncompressed SST watermarks (`dp_watermark.cpp:isModePossibleSSTWithFEC`)
/// for `NV0073_CTRL_CMD_DP_CONFIG_STREAM` (`0x00731362`) when `DP_SET_MANUAL_DISPLAYPORT`
/// (`0x00731365`) is active on GSP-RM.
///
/// Returns `0` on success, `-22` (`-EINVAL`) on bad arguments, or `-34` (`-ERANGE`) on
/// insufficient bandwidth / watermark failure.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_modeset_calc_dp_sst_watermark(
    dp_caps_raw: *const u8,
    dp_caps_len: u32,
    link_bw: u32,
    lanes: u32,
    pclk_hz: u64,
    hactive: u32,
    htotal: u32,
    bpc: u32,
    out_tu_size: *mut u32,
    out_watermark: *mut u32,
    out_hblank_sym: *mut u32,
    out_vblank_sym: *mut u32,
) -> i32 {
    use nv_rs_core::gpu::dp_dsc::{
        calc_sst_watermark, dp14_rate_10m, DscError, DP_GET_CAPS_SIZE_580,
    };

    if out_tu_size.is_null()
        || out_watermark.is_null()
        || out_hblank_sym.is_null()
        || out_vblank_sym.is_null()
        || (bpc != 6 && bpc != 8 && bpc != 10 && bpc != 12)
    {
        return -22; // -EINVAL
    }
    let Some(rate_10m) = dp14_rate_10m(link_bw) else {
        return -22; // -EINVAL
    };
    let increased_wm = if !dp_caps_raw.is_null() && (dp_caps_len as usize) >= DP_GET_CAPS_SIZE_580 {
        let caps = unsafe { slice::from_raw_parts(dp_caps_raw, dp_caps_len as usize) };
        caps[0x16] != 0
    } else {
        false
    };
    match calc_sst_watermark(
        rate_10m,
        lanes,
        false,
        true,
        pclk_hz,
        hactive,
        htotal,
        3 * bpc,
        false,
        false,
        increased_wm,
    ) {
        Ok(w) => {
            unsafe {
                *out_tu_size = w.tu_size;
                *out_watermark = w.watermark;
                *out_hblank_sym = w.hblank_sym;
                *out_vblank_sym = w.vblank_sym;
            }
            0
        }
        Err(DscError::InvalidParameter) => -22,
        Err(_) => -34, // -ERANGE
    }
}
