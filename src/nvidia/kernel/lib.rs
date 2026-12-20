//! Copied-buffer FFI for the isolated nvidia-rsctl control device.
#![cfg_attr(not(feature = "host"), no_std)]
mod acr_bringup;
mod adapter_start;
mod bar1_bringup;
mod bar2_io;
#[allow(dead_code)]
mod bar2_tables;
#[allow(dead_code)]
mod clock;
#[allow(dead_code)]
mod clock_store;
#[cfg(feature = "codegen_audit")]
mod codegen_audit;
#[allow(dead_code)]
mod device_software;
#[cfg(not(nv_rs_edu_guest))]
mod devinit_bringup;
#[cfg(not(nv_rs_edu_guest))]
mod gp100_devinit;
#[cfg(not(nv_rs_edu_guest))]
mod gp100_events;
mod gp100_gate;
#[cfg(not(nv_rs_edu_guest))]
mod gp100_power;
#[allow(dead_code)]
mod dma;
#[allow(dead_code)]
mod fault_bar2;
#[allow(dead_code)]
mod fault_owner;
#[allow(dead_code)]
mod fault_ring;
#[allow(dead_code)]
mod fault_thread;
#[allow(dead_code)]
mod fifo;
mod fifo_bringup;
#[allow(dead_code)]
mod fifo_ids;
#[allow(dead_code)]
mod fifo_init;
#[allow(dead_code)]
mod fifo_memory;
#[allow(dead_code)]
mod fifo_methods;
#[allow(dead_code)]
mod fifo_ramfc;
#[allow(dead_code)]
mod fifo_reset;
#[allow(dead_code)]
mod firmware;
mod firmware_pack;
#[cfg(not(nv_rs_edu_guest))]
mod ga10x;
#[cfg(not(nv_rs_edu_guest))]
mod ga10x_events;
#[cfg(not(nv_rs_edu_guest))]
mod ga10x_gsp;
#[cfg(not(nv_rs_edu_guest))]
mod ga10x_mem;
#[cfg(not(nv_rs_edu_guest))]
mod ga10x_objects;
#[allow(dead_code)]
mod gpu;
#[allow(dead_code)]
mod gpu_registry;
mod gp100_gr;
mod gp107_firmware;
mod gp107_gr;
mod gr_bringup;
mod gsp_bringup;
#[cfg(not(nv_rs_edu_guest))]
mod gsp_route;
#[allow(dead_code)]
mod gv11b_platform;
#[allow(dead_code)]
mod hypervisor;
#[allow(dead_code)]
mod instance;
#[allow(dead_code)]
mod irq;
mod kernel_vec;
#[allow(dead_code)]
mod lsf_image;
#[allow(dead_code)]
mod mmu_init;
#[allow(dead_code)]
mod modeset_ffi;
#[allow(dead_code)]
mod nano_timer;
#[allow(dead_code)]
mod native_channel;
#[allow(dead_code)]
mod native_program;
mod nvdec_bringup;
#[allow(dead_code)]
mod page_tables;
#[allow(dead_code)]
mod pci;
#[allow(dead_code)]
mod pf_software;
mod pmu_bringup;
mod protocol;
#[allow(dead_code)]
mod registry;
#[allow(dead_code)]
mod rm_device_controls;
#[allow(dead_code)]
mod rm_devices;
mod rmapi_engine;
mod gm107_stock_replay;
mod rmapi_node;
#[allow(dead_code)]
mod rom;
#[allow(dead_code)]
mod rom_acquire;
#[allow(dead_code)]
mod rom_cache;
#[allow(dead_code)]
mod rom_fw;
#[allow(dead_code)]
mod rom_source;
#[allow(dead_code)]
mod runtime_threads;
#[allow(dead_code)]
mod scheduling;
#[allow(dead_code)]
mod shared_bar2;
#[allow(dead_code)]
mod small_vm;
#[allow(dead_code)]
mod software_manager;
#[allow(dead_code)]
mod system_memory;
mod system_memory_ffi;
#[allow(dead_code)]
mod system_os;
#[allow(dead_code)]
mod system_platform;
#[allow(dead_code)]
mod thread;
#[allow(dead_code)]
mod thread_state;
#[allow(dead_code)]
mod timeout_runtime;
#[allow(dead_code)]
mod timer;
#[allow(dead_code)]
mod timer_event;
#[allow(dead_code)]
mod uvm_interface_ffi;
mod uvm_node;
#[allow(dead_code)]
mod vram;
#[allow(dead_code)]
mod wpr_shadow;
use core::{mem, ptr, slice};
use protocol::{Device, File};
#[cfg(not(feature = "host"))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack))
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #0", options(noreturn, nostack))
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    loop {}
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_protocol_version() -> u32 {
    2
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_capabilities() -> u64 {
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_device_size() -> usize {
    mem::size_of::<Device>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_file_size() -> usize {
    mem::size_of::<File>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_state_align() -> usize {
    mem::align_of::<Device>().max(mem::align_of::<File>())
}
fn valid<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize).is_multiple_of(mem::align_of::<T>())
}
// C provides valid exclusive storage and holds device/file mutexes. No wire
// user pointer is dereferenced in the Rust layer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_device_init(p: *mut Device) -> i32 {
    unsafe {
        if !valid(p) {
            return -22;
        }
        // Device is an EventTable made of zero-valid numeric/bool fields. Do not add
        // non-zero-valid variants here without changing this in-place initialization.
        for i in 0..mem::size_of::<Device>() {
            ptr::write_volatile(p.cast::<u8>().add(i), 0);
        }
        0
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_open(d: *mut Device, f: *mut File) -> i32 {
    unsafe {
        if !valid(d) || !valid(f) {
            return -22;
        }
        match (&mut *d).open_handle() {
            Ok(handle) => {
                // Static valid template copied as MaybeUninit bytes preserves padding and
                // avoids large automatic File temporaries/GOT memcpy calls in kernel code.
                let src = ptr::addr_of!(protocol::EMPTY_FILE).cast::<mem::MaybeUninit<u8>>();
                let dst = f.cast::<mem::MaybeUninit<u8>>();
                for i in 0..mem::size_of::<File>() {
                    ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                }
                ptr::write(ptr::addr_of_mut!((*f).handle), Some(handle));
                0
            }
            Err(e) => e,
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_close(d: *mut Device, f: *mut File) -> i32 {
    unsafe {
        if !valid(d) || !valid(f) {
            return -22;
        }
        (&mut *d).close(&mut *f)
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_ioctl(
    d: *mut Device,
    f: *mut File,
    command: u32,
    data: *mut u8,
    length: usize,
) -> i32 {
    unsafe {
        if !valid(d) || !valid(f) || data.is_null() || length > protocol::OUTER_MAX {
            return -22;
        }
        (&mut *d).ioctl(&mut *f, command, slice::from_raw_parts_mut(data, length))
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_event_selftest() -> i32 {
    use nv_rs_core::events::{EventError, EventTable};
    let mut t = EventTable::<2, 1>::new();
    let Ok(f) = t.open_file() else { return -22 };
    let Ok(e) = t.allocate(f, 7, 9) else {
        return -22;
    };
    let Ok(p) = t.begin_post(e) else { return -22 };
    if t.close_file(f) != Err(EventError::Busy) {
        return -22;
    }
    if t.finish_post(p).is_err() {
        return -22;
    }
    if t.event_state(e) != Err(EventError::Stale) {
        return -22;
    }
    if t.close_file(f).is_err() {
        return -22;
    }
    0
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nested_plan(
    command: u32,
    data: *const u8,
    length: usize,
    pointer: *mut u64,
    size: *mut usize,
) -> i32 {
    unsafe {
        if data.is_null() || !valid(pointer) || !valid(size) || length > protocol::OUTER_MAX {
            return -22;
        }
        match protocol::nested_plan(command, slice::from_raw_parts(data, length)) {
            Ok((address, bytes)) => {
                ptr::write(pointer, address);
                ptr::write(size, bytes);
                0
            }
            Err(e) => e,
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rm_ioctl(
    d: *mut Device,
    f: *mut File,
    command: u32,
    data: *mut u8,
    length: usize,
    nested: *mut u8,
    nested_length: usize,
) -> i32 {
    unsafe {
        if !valid(d)
            || !valid(f)
            || data.is_null()
            || length > protocol::OUTER_MAX
            || nested_length > isize::MAX as usize
        {
            return -22;
        }
        let params = if nested_length == 0 {
            None
        } else {
            if nested.is_null() {
                return -22;
            }
            Some(slice::from_raw_parts_mut(nested, nested_length))
        };
        (&mut *d).rm_ioctl(
            &mut *f,
            command,
            slice::from_raw_parts_mut(data, length),
            params,
        )
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rm_preflight(
    d: *mut Device,
    f: *mut File,
    command: u32,
    data: *mut u8,
    length: usize,
) -> i32 {
    unsafe {
        if !valid(d) || !valid(f) || data.is_null() || length > protocol::OUTER_MAX {
            return -22;
        }
        (&mut *d).rm_preflight(&mut *f, command, slice::from_raw_parts_mut(data, length))
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_nested_copy_error(
    command: u32,
    data: *mut u8,
    length: usize,
    output: bool,
) -> i32 {
    unsafe {
        if data.is_null() || length > protocol::OUTER_MAX {
            return -22;
        }
        protocol::nested_copy_error(command, slice::from_raw_parts_mut(data, length), output)
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_admitted(
    class: u8,
    subclass: u32,
    vendor: u16,
    device: u16,
    subvendor: u16,
    subdevice: u16,
) -> bool {
    nv_rs_core::hardware::pci_admitted(class, subclass, vendor, device, subvendor, subdevice)
}

/// CPU manager startup precedes PCI registration; shutdown follows all owner
/// queues. Failed shutdown retains its resources and must prevent module unload.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_software_manager_init() -> i32 {
    hypervisor::BuildProduct::current()
        .map_err(|_| -95)
        .and_then(|product| {
            let hypervisor_type =
                nv_rs_core::hypervisor::detect_current_x86(product.is_vgx_hyper());
            software_manager::initialize(hypervisor_type)
        })
        .and_then(|()| runtime_threads::initialize())
        .map_or_else(|error| error, |()| 0)
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_software_manager_shutdown() -> i32 {
    runtime_threads::shutdown()
        .and_then(|()| software_manager::shutdown())
        .map_or_else(|error| error, |()| 0)
}
/// # Safety
/// Caller owns a live managed GPU base and invokes the actual software adapter
/// factory boundary, not PCI preparation. Physical HAL/access-policy admission
/// is held by the parent RM procedure. This constructs CPU state only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_software_prepare(storage: *mut gpu::KernelGpu) -> i32 {
    unsafe {
        let lease = match gpu::GpuLease::acquire_pinned(storage) {
            Ok(lease) => lease,
            Err(error) => return error,
        };
        let mut guard = match lease.lock_register_io() {
            Ok(guard) => guard,
            Err(error) => return error,
        };
        guard
            .with_power(|guard| {
                device_software::prepare(&lease, guard).map_err(|error| error.kernel)?;
                adapter_start::configure_timeout(
                    &lease,
                    guard,
                    nv_rs_gpu_software_prepare as *const () as u64,
                )
            })
            .and_then(|result| result)
            .map_or_else(|error| error, |()| 0)
    }
}

/// Polls live GSP-RM telemetry for `/sys/class/hwmon` on an active GA10x+ GPU.
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_hwmon_poll(
    gpu_id: u32,
    out: *mut nv_rs_core::gpu::hwmon_telemetry::HwmonSample,
) -> i32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        ga10x::hwmon_poll(gpu_id, out)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, out);
        -19
    }
}

/// Applies AC/battery power-source state (`0x2080_205b`) on an active GA10x+ GPU.
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_set_power_source(
    gpu_id: u32,
    on_battery: u32,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        ga10x::set_power_source(gpu_id, on_battery, out_aux_state, out_has_aux)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, on_battery, out_aux_state, out_has_aux);
        -19
    }
}

/// Applies ACPI D-notifier aux power state (`0x2080_2092`) on an active GA10x+ GPU.
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_set_aux_power_state(
    gpu_id: u32,
    aux_state: u32,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        ga10x::set_aux_power_state(gpu_id, aux_state, out_aux_state, out_has_aux)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, aux_state, out_aux_state, out_has_aux);
        -19
    }
}
