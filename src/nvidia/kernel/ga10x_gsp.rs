//! GA10x (GA102) GSP-RM 580.178.04 on real hardware: the boot and the RPC transport.
//!
//! Boot order (nouveau `ga102_gsp` / `r535_gsp_oneinit`, checked call by call against NVIDIA's open 580.178.04 kernel
//! modules on an RTX 3090): the VBIOS is read through the PROM window and FWSEC located in it; the bootloader, the
//! GSP-RM image (`.fwimage` of `gsp_ga10x.bin`, page by page under a radix3 table), the LibOS arguments and the two
//! message queues go to system memory; `GSP_SET_SYSTEM_INFO` and `SET_REGISTRY` are queued; FWSEC-FRTS runs on the
//! GSP falcon and carves WPR2; the GSP core is reset into RISC-V and Booter Load runs on SEC2 with the WPR metadata;
//! GSP-RM then runs the CPU sequencer through us and sends `GSP_INIT_DONE`. Unload: `UNLOADING_GUEST_DRIVER`,
//! FWSEC-SB, Booter Unload, then both falcons are reset before any system memory GSP-RM or the falcons used is freed.
//!
//! Turing (TU102..TU117) takes the same path with the TU102 HALs of 580.178.04 (`kgspBootstrap_TU102` is shared):
//! the falcons reset through their ENGINE register (`kflcnReset_TU102`), FWSEC (`FALCON_UCODE_DESC_V2`) runs on the
//! GSP falcon through the generic bootloader and Booter on SEC2 is written into IMEM / DMEM by the CPU
//! (`kgspExecuteHsFalcon_TU102`), and GSP-RM gets the LibOS2 heap and logs.
//!
//! The parsing and layouts are in `nv_rs_core::gpu::ga10x_gsp`; this file holds the register sequences and the
//! memory. Every caller after boot holds the RM API node's lock (rmapi_node.c), which serializes the RPCs.
use core::cell::Cell;
use core::ffi::c_void;
use core::ptr::{self, NonNull};

use crate::dma::LinuxDma;
use crate::kernel_vec::AutoKernelVec;
use crate::pci::{boot_dma_invalidated_for, BootBusMaster, ESTALE};
use nv_rs_core::dma::{Backend, Backing, DeviceMapping};
use nv_rs_core::gpu::fsp;
use nv_rs_core::gpu::ga10x_gsp::{self as fw, function, GSP_PAGE};
use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
use nv_rs_core::gpu::gsp_image::GspFirmware;
use nv_rs_core::gpu::gsp_sequencer::Command;
use nv_rs_core::gpu::{gsp_gmc, gsp_xid, msgq_gmc};

unsafe extern "C" {
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_write32_unless_suspend_revoked(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_widen_dma(pci: *mut c_void, bits: u32) -> i32;
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_os_sleep_us(microseconds: u32);
    fn nv_rs_clock_monotonic_ns() -> u64;
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_firmware_release(handle: *mut c_void);
    fn nv_rs_provenance_begin(pci: *mut c_void, generation: u64) -> u64;
    fn nv_rs_provenance_aux(pci: *mut c_void, attempt: u64, role: u32,
                            source: u32, data: *const u8, size: usize);
    fn nv_rs_provenance_staged(pci: *mut c_void, attempt: u64, role: u32,
                               handle: *const c_void, version: *const u8, version_len: u32);
    fn nv_rs_gsp_radix3_alloc(
        pci: *mut c_void,
        fw: *const u8,
        len: usize,
        out_lvl0: *mut u64,
        out_handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_gsp_radix3_free(handle: *mut c_void);
    fn nv_rs_gsp_radix3_abandon_pci(handle: *mut c_void);
    fn nv_rs_ga10x_note(pci: *mut c_void, what: *const u8, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_ga10x_error(pci: *mut c_void, what: *const u8, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_ga10x_text(
        pci: *mut c_void,
        what: *const u8,
        a: u32,
        b: u32,
        c: u32,
        text: *const u8,
        len: u32,
    );
    fn nv_rs_ga10x_xid(line: *const u8, len: u32);
    fn nv_rs_ga10x_cfg_read32(pci: *mut c_void, offset: u32, value: *mut u32) -> i32;
    fn nv_rs_ga10x_cfg_write32(pci: *mut c_void, offset: u32, value: u32) -> i32;
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut PciInfo) -> i32;
    fn nv_rs_ga10x_fill_acpi_sysinfo(pci: *mut c_void, sysinfo: *mut u8, len: u32);
    fn nv_rs_unlock_ada_tensor() -> bool;
    fn nv_rs_ada_tensor_unlock_log(gpu_id: u32, status: u8, plm: u32, ss0: u32, ss1: u32);
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_rmapi_set_tensor_fp32_rate(gpu_id: u32, rate: u8);
    fn nv_rs_dyn_bar1_p2p() -> bool;
    fn nv_rs_unpriv_profiling() -> bool;
    fn nv_rs_disable_ecc() -> bool;
    fn nv_rs_ga100_hbm_ndiv() -> u32;
    fn nv_rs_ga100_hbm_ndiv_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_hbm_clock_arch_log(
        arch_id: u32,
        from_khz: u32,
        to_khz: u32,
        from_ndiv: u32,
        to_ndiv: u32,
        lock_us: u32,
    );
    fn nv_rs_pci_bdf(
        pci: *mut c_void,
        domain: *mut u16,
        bus: *mut u8,
        dev: *mut u8,
        func: *mut u8,
    ) -> bool;
    fn nv_rs_rmapi_engine_events_later();
    fn nv_rs_rmapi_lock_is_contended() -> bool;
}

/// Thin `RegisterIo` adapter over the PCI IRQ-safe MMIO helpers for core `gsp_boot` routines.
struct PciRegIo<'a>(*mut c_void, Option<&'a Cell<bool>>);

impl PciRegIo<'_> {
    fn write(&self, offset: u32, value: u32) -> i32 {
        let offset = u64::from(offset);
        if let Some(failed) = self.1 {
            let rc = unsafe { nv_rs_pci_write32_unless_suspend_revoked(self.0, offset, value) };
            if rc != 0 {
                failed.set(true);
            }
            rc
        } else {
            unsafe { nv_rs_pci_write32_irq(self.0, offset, value) }
        }
    }
}

impl nv_rs_core::gpu::registers::RegisterIo for PciRegIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        let mut v = 0u32;
        if unsafe { nv_rs_pci_read32_irq(self.0, u64::from(offset), &mut v) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(v)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        if self.write(offset, value) != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(())
    }
}

pub(crate) const EIO: i32 = -5;
pub(crate) const E2BIG: i32 = -7;
pub(crate) const EFAULT: i32 = -14;
pub(crate) const ENOMEM: i32 = -12;
pub(crate) const EBUSY: i32 = -16;
pub(crate) const ENODEV: i32 = -19;
pub(crate) const EINVAL: i32 = -22;
pub(crate) const ENOSPC: i32 = -28;
pub(crate) const EOPNOTSUPP: i32 = -95;
pub(crate) const ETIMEDOUT: i32 = -110;
pub(crate) const EREMOTEIO: i32 = -121;

const GSP: u32 = 0x11_0000;
const SEC2: u32 = 0x84_0000;
/// falcon2 / RISC-V registers: falcon base + 0x1000.
const RV: u32 = 0x1000;
/// Element framing of this path's RPC transport. `gsprm_load` boots GSP-RM 580.178.04 and checks it, so the
/// transport speaks the 580 legacy element header whatever `gsp_abi` says: that parameter selects the firmware
/// and framing of `gsp_bringup`'s path, not this one.
const RPC_ABI: nv_rs_core::gpu::gsp_rpc::GspAbiVersion =
    nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R580;
/// The element and RPC headers at the start of a MSGQ message.
const MSGQ_HEAD_BYTES: usize = fw::ELEMENT_HEADER_BYTES + fw::RPC_HEADER_BYTES;
type MsgqHead = [u8; MSGQ_HEAD_BYTES];
const QUEUE_BYTES: u64 = 0x4_0000;
/// GSP pages per radix3 level-2 table page.
const RADIX3_L2_PAGES: u64 = 512;
const VBIOS_BYTES: usize = 0x10_0000;
const RPC_TIMEOUT_MS: u64 = 10_000;
const INIT_DONE_TIMEOUT_MS: u64 = 15_000;

// ---- GSP-RM 615.71.09 (module parameter `ga10x_gsp_rm=615`, AD10x, boot and unload only) ----
/// A firmware name of the active driver profile (`nvidia/<release>/...`, stored NUL-terminated) as `request_fw_path`
/// takes it.
fn profile_fw(z: &'static [u8]) -> &'static [u8] {
    match z {
        [name @ .., 0] => name,
        _ => z,
    }
}
/// 615: the LibOS log regions stock 615.71.09 maps on AD10x (LibOS 3), in its order
/// (`_kgspInitLibosLoggingStructures`: task logs with the default registry sizes, then `LOGKRNL`;
/// `nv_firmware_get_task_log_infos`). The 580 path keeps its three.
const LOGS_GMC: [(&[u8], u64); 8] = [
    (b"LOGINIT", 0x1_0000),
    (b"LOGINTR", 0x1_0000),
    (b"LOGRM", 0x1_0000),
    (b"LOGMNOC", 0x1_0000),
    (b"LOGDBG", 0x1_0000),
    (b"LOGROOT", 0x1000),
    (b"LOGRMON", 0x1000),
    (b"LOGKRNL", 0x1_0000),
];
/// `GspStatusQueueInit`: `msgqRxLink` is retried for 4 s.
const STATUS_LINK_TIMEOUT_US: u64 = 4_000_000;
/// 615: deferred event passes (`nv_rs_rmapi_engine_events_later`, about 1 ms apart) that still retry a status record
/// that could not be read (its shared-memory read failed, or GSP has not published all of its elements yet); later
/// passes wait for an interrupt or an RPC wait to read the queue again.
const GMC_RX_STALL_RETRIES: u8 = 8;
/// [`Ga10xGsp::gmc_head_settled`]: reads of a stalled status-queue head that fail are retried this many times,
/// 100 us apart, before the transport is stopped. A read that keeps failing then costs well under a millisecond
/// under the RM lock instead of the poll deadline (stock does not retry it at all).
const GMC_HEAD_READ_RETRIES: u32 = 3;
/// `GPU_TIMEOUT_DEFAULT` for the falcon waits.
const GPU_TIMEOUT_US: u64 = 4_000_000;
/// `kgspRecvPoll` without a slow RPC: 1.5 times the default timeout (`gpuRpcConditionWait` in `GSP_SUSPEND`).
const RPC_POLL_TIMEOUT_US: u64 = GPU_TIMEOUT_US + GPU_TIMEOUT_US / 2;
/// `NV_ERR_TIMEOUT`
const NV_ERR_TIMEOUT: u32 = 0x65;
/// `OS_HYPERVISOR_UNKNOWN` (`nv-hypervisor.h`): what `hypervisorGetHypervisorType` returns on bare metal.
const OS_HYPERVISOR_UNKNOWN: u32 = 4;

fn fw_errno(e: fw::Error) -> i32 {
    match e {
        fw::Error::Unsupported => EOPNOTSUPP,
        fw::Error::NotFound => -2,
        _ => EINVAL,
    }
}

/// The facts `GSP_SET_SYSTEM_INFO` and the kernel side need from Linux's PCI device.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PciInfo {
    pub bar: [u64; 6],
    pub bar_len: [u64; 6],
    pub io_bars: u32,
    pub vendor: u16,
    pub device: u16,
    pub subsystem_vendor: u16,
    pub subsystem_device: u16,
    pub revision: u8,
    pub flr_supported: u8,
    pub bar0_64b: u8,
    pub behind_bridge: u8,
    pub dev_id: u32,
    pub max_user_va: u64,
    pub page_size: u64,
    pub domain: u32,
    pub link_cap: u32,
    pub hypervisor_type: u32,
    pub is_passthru: u8,
    pub oor_arch: u8,
    pub upstream_l0s_unsupported: u8,
    pub upstream_l1_unsupported: u8,
    pub upstream_address_valid: u8,
    pub fhb_revision_id: u8,
    pub fhb_device_id: u16,
    pub fhb_vendor_id: u16,
    pub fhb_subdevice_id: u16,
    pub fhb_subvendor_id: u16,
    /// `nv->primary_vga` (nv-pci.c): the ROM resource is the shadowed boot VGA ROM.
    pub primary_vga: u8,
    pub pad2: [u8; 5],
    /// `nv_get_screen_info`'s size of a firmware framebuffer console mapped on this GPU, 0 without one.
    pub console_fb_size: u64,
    pub pf0_device_control2: u32,
    pub chipset_l1ss_enable: u32,
    pub pcie_atomics_cpl_dev_cap_mask: u32,
    pub pad3: u32,
    pub pcie_atomics_op_mask: u64,
}
const _: () = assert!(core::mem::size_of::<PciInfo>() == 200);

// ---- logging: a static message and up to four values ----

pub(crate) fn note(pci: *mut c_void, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
    unsafe { nv_rs_ga10x_note(pci, what.as_ptr(), a, b, c, d) };
}

pub(crate) fn error(pci: *mut c_void, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
    unsafe { nv_rs_ga10x_error(pci, what.as_ptr(), a, b, c, d) };
}

/// Prints one `NVRM: Xid` line ([`gsp_xid::format_line`]); the caller rate-limits per GPU ([`gsp_xid::XidQueue::admit`]).
pub(crate) fn xid_line(line: &[u8]) {
    unsafe { nv_rs_ga10x_xid(line.as_ptr(), line.len() as u32) };
}

pub(crate) fn now_ns() -> u64 {
    unsafe { nv_rs_clock_monotonic_ns() }
}

pub(crate) fn sleep_us(us: u32) {
    unsafe { nv_rs_os_sleep_us(us) };
}

pub(crate) fn busy_us(us: u32) {
    unsafe { nv_rs_os_busy_us(us) };
}

/// Busy-polls `cond` for up to `us` microseconds (short waits).
pub(crate) fn poll_busy(us: u64, mut cond: impl FnMut() -> bool) -> bool {
    let end = now_ns() + us * 1000;
    loop {
        if cond() {
            return true;
        }
        if now_ns() > end {
            return cond();
        }
        busy_us(1);
    }
}

/// Uncontended busy-spin ceiling for GSP-RM RPC polling (200 us).
const RPC_SPIN_NS: u64 = 200_000;
/// Contended busy-spin ceiling when another thread is waiting on `nv_rs_rmapi_lock` (50 us).
/// Yielding to `sleep_us(20)` past 50 us under contention stops Linux `mutex_spin_on_owner`
/// and `osq_lock` from burning multiple cores while the lock owner spins on-CPU.
const RPC_CONTENDED_SPIN_NS: u64 = 50_000;

#[inline]
const fn rpc_spin_should_continue(elapsed_ns: u64, lock_contended: bool) -> bool {
    if elapsed_ns < RPC_CONTENDED_SPIN_NS {
        true
    } else if elapsed_ns < RPC_SPIN_NS {
        !lock_contended
    } else {
        false
    }
}

#[inline]
fn keep_rpc_spinning(now: u64, start: u64) -> bool {
    let elapsed = now.saturating_sub(start);
    if elapsed < RPC_CONTENDED_SPIN_NS {
        return true;
    }
    if elapsed >= RPC_SPIN_NS {
        return false;
    }
    rpc_spin_should_continue(elapsed, unsafe { nv_rs_rmapi_lock_is_contended() })
}

/// Sleeping poll for up to `us` microseconds (process context): brief spin for up to 200 us
/// (capped at 50 us when `nv_rs_rmapi_lock` is contended) so fast GSP-RM RPCs complete without
/// scheduler sleep latency while contended stalls fall back to `sleep_us(20)`.
pub(crate) fn poll_sleep(us: u64, mut cond: impl FnMut() -> bool) -> bool {
    let start = now_ns();
    let end = start + us * 1000;
    loop {
        if cond() {
            return true;
        }
        let now = now_ns();
        if now > end {
            return cond();
        }
        if keep_rpc_spinning(now, start) {
            for _ in 0..16 {
                core::hint::spin_loop();
                if cond() {
                    return true;
                }
            }
        } else {
            sleep_us(20);
        }
    }
}

// ---- BAR0 ----

/// BAR0 of a GA10x GPU. The lock-free accessors: every user is serialized by the boot (before the GPU is published)
/// or by the RM API node's lock; the interrupt handler touches only its own interrupt registers.
#[derive(Clone, Copy)]
pub(crate) struct Regs(pub *mut c_void);

impl Regs {
    pub fn rd(&self, a: u32) -> u32 {
        let mut v = u32::MAX;
        unsafe { nv_rs_pci_read32_irq(self.0, u64::from(a), &mut v) };
        v
    }

    pub fn try_rd(&self, a: u32) -> Result<u32, i32> {
        let mut v = u32::MAX;
        let rc = unsafe { nv_rs_pci_read32_irq(self.0, u64::from(a), &mut v) };
        if rc == 0 { Ok(v) } else { Err(rc) }
    }

    pub fn wr(&self, a: u32, v: u32) {
        unsafe { nv_rs_pci_write32_irq(self.0, u64::from(a), v) };
    }

    pub fn try_wr(&self, a: u32, v: u32) -> Result<(), i32> {
        let rc = unsafe { nv_rs_pci_write32_irq(self.0, u64::from(a), v) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }
}

// ---- heap ----

/// `bytes` of zeroed kernel memory (kvzalloc), or null.
pub(crate) fn alloc_zeroed(bytes: usize) -> *mut u8 {
    unsafe { nv_rs_clock_store_alloc(bytes) }.cast()
}

pub(crate) fn free(p: *mut u8) {
    if !p.is_null() {
        let _ = unsafe { nv_rs_clock_store_free(p.cast()) };
    }
}

/// Zeroed heap memory for `T` (kvzalloc): kept off the 1 KiB kernel stack frames. `T` must be valid all-zero.
pub(crate) struct Heap<T>(NonNull<T>);

impl<T> Heap<T> {
    /// # Safety
    /// The all-zero bit pattern must be a valid `T`.
    pub unsafe fn zeroed() -> Option<Self> {
        unsafe {
            NonNull::new(nv_rs_clock_store_alloc(core::mem::size_of::<T>()).cast::<T>()).map(Self)
        }
    }

    pub fn get(&mut self) -> &mut T {
        unsafe { self.0.as_mut() }
    }

    pub fn into_raw(self) -> *mut T {
        let p = self.0.as_ptr();
        core::mem::forget(self);
        p
    }

    /// # Safety
    /// `p` came from [`Heap::into_raw`] and is not used again.
    pub unsafe fn from_raw(p: *mut T) -> Option<Self> {
        NonNull::new(p).map(Self)
    }
}

impl<T> Drop for Heap<T> {
    fn drop(&mut self) {
        unsafe {
            ptr::drop_in_place(self.0.as_ptr());
            let _ = nv_rs_clock_store_free(self.0.as_ptr().cast());
        }
    }
}

/// A heap byte buffer.
pub(crate) struct Bytes {
    p: NonNull<u8>,
    len: usize,
}

impl Bytes {
    pub fn zeroed(len: usize) -> Result<Self, i32> {
        let p = unsafe { nv_rs_clock_store_alloc(len) }.cast::<u8>();
        Ok(Self {
            p: NonNull::new(p).ok_or(ENOMEM)?,
            len,
        })
    }

    pub fn get(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.p.as_ptr(), self.len) }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.p.as_ptr().cast()) };
    }
}

// ---- radix3 tables ----

/// The GSP-RM image under a LibOS radix3 table (`kgspCreateRadix3`): the table pages and one host page
/// per data page, allocated page by page by `kernel-open/nvidia/gsp_dma_adapter.c`. No contiguous run of
/// any size is needed, so a fragmented ZONE_DMA32 cannot fail the boot (#1193); stock falls back the same
/// way when its `RM_PAGE_SIZE_HUGE` request fails.
#[derive(Clone, Copy)]
pub(crate) struct Radix3 {
    addr: u64,
    bytes: u64,
    handle: *mut c_void,
}

impl Radix3 {
    fn alloc(pci: *mut c_void, bytes: &[u8]) -> Result<Self, i32> {
        let mut addr = 0u64;
        let mut handle: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            nv_rs_gsp_radix3_alloc(pci, bytes.as_ptr(), bytes.len(), &mut addr, &mut handle)
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self {
            addr,
            bytes: bytes.len() as u64,
            handle,
        })
    }

    fn addr(&self) -> u64 {
        self.addr
    }

    fn pages(&self) -> u64 {
        self.bytes.div_ceil(GSP_PAGE)
    }

    /// Level-2 table pages (the `.fwimage`'s page count over 512 entries per table page).
    fn table_pages(&self) -> u64 {
        self.pages().div_ceil(RADIX3_L2_PAGES)
    }

    fn free(&mut self) {
        if !self.handle.is_null() {
            unsafe { nv_rs_gsp_radix3_free(self.handle) };
            self.handle = ptr::null_mut();
            self.addr = 0;
            self.bytes = 0;
        }
    }

    /// Drops the image's PCI lease without freeing it, for a teardown that could not prove the falcons
    /// stopped: firmware may still read the pages, so they stay mapped, but BAR0 must not stay claimed
    /// or the slot cannot be rebound. The caller has already verified PCIe DMA quiescence.
    fn abandon_pci(&mut self) {
        if self.handle.is_null() {
            return;
        }
        unsafe { nv_rs_gsp_radix3_abandon_pci(self.handle) };
        self.handle = ptr::null_mut();
        self.addr = 0;
        self.bytes = 0;
    }
}

// ---- DMA buffers ----

/// One coherent system-memory buffer of a [`LinuxDma`] context; `live` false = none (valid all-zero).
#[derive(Clone, Copy)]
pub(crate) struct DmaBuf {
    pub backing: Backing,
    pub mapping: DeviceMapping,
    pub live: bool,
}

impl DmaBuf {
    /// Allocates into `self` (no move of the descriptor: large moves lower to `memcpy`).
    #[inline(never)]
    pub fn alloc_into(&mut self, dma: &mut LinuxDma, bytes: u64) -> Result<(), i32> {
        let backing = dma
            .allocate(fw::align_up(bytes, GSP_PAGE), GSP_PAGE)
            .map_err(|e| e.0)?;
        match dma.map(&backing) {
            Ok(mapping) => {
                self.backing = backing;
                self.mapping = mapping;
                self.live = true;
                Ok(())
            }
            Err(e) => {
                let _ = dma.release(&backing);
                Err(e.0)
            }
        }
    }

    pub fn addr(&self) -> u64 {
        self.mapping.address
    }

    pub fn free(&mut self, dma: &mut LinuxDma) {
        if self.live {
            let _ = dma.unmap(&self.backing, &self.mapping);
            let _ = dma.release(&self.backing);
            self.live = false;
        }
    }

    pub fn write(&self, dma: &mut LinuxDma, off: u64, src: &[u8]) -> Result<(), i32> {
        unsafe { dma.write_backing(&self.backing, off, src) }.map_err(|e| e.0)
    }

    pub fn read(&self, dma: &mut LinuxDma, off: u64, dst: &mut [u8]) -> Result<(), i32> {
        unsafe { dma.read_backing(&self.backing, off, dst) }.map_err(|e| e.0)
    }

    pub fn rd32(&self, dma: &LinuxDma, off: u64) -> u32 {
        self.try_rd32(dma, off).unwrap_or(0)
    }

    /// DMA read of one word. `Err` is a failed read, not the value 0.
    pub fn try_rd32(&self, dma: &LinuxDma, off: u64) -> Result<u32, i32> {
        unsafe { dma.read_shared_word(&self.backing, &self.mapping, off) }.map_err(|e| e.0)
    }

    pub fn wr32(&self, dma: &LinuxDma, off: u64, v: u32) -> Result<(), i32> {
        unsafe { dma.write_shared_word(&self.backing, &self.mapping, off, v) }.map_err(|e| e.0)
    }
}

/// 615: `msgq.c`'s `READ_REG` / `WRITE_REG` on BAR0.
impl msgq_gmc::Regs for PciRegIo<'_> {
    fn read(&mut self, reg: u32) -> u32 {
        Regs(self.0).rd(reg)
    }
    fn write(&mut self, reg: u32, value: u32) {
        let _ = PciRegIo::write(self, reg, value);
    }
    fn try_write(&mut self, reg: u32, value: u32) -> bool {
        PciRegIo::write(self, reg, value) == 0
    }
}

/// 615: the queues' shared memory as `GspMsgQueueSendCommand` / `GspMsgQueueReceiveStatus` see it. A failed copy
/// returns `false`, and the queue stops before it publishes or consumes anything (`QueueError::Memory`).
struct ShmMem<'a> {
    dma: &'a mut LinuxDma,
    shm: DmaBuf,
    cmd: u64,
    stat: u64,
}

impl msgq_gmc::QueueMem for ShmMem<'_> {
    fn read_status(&mut self, offset: u32, dst: &mut [u8]) -> bool {
        self.shm
            .read(self.dma, self.stat + u64::from(offset), dst)
            .is_ok()
    }
    fn write_status_u32(&mut self, offset: u32, value: u32) -> bool {
        self.shm
            .wr32(self.dma, self.stat + u64::from(offset), value)
            .is_ok()
    }
    fn write_command(&mut self, offset: u32, src: &[u8]) -> bool {
        self.shm
            .write(self.dma, self.cmd + u64::from(offset), src)
            .is_ok()
    }
}

/// A heavy-secure ucode ready to run: its image in system memory and where its signatures are.
#[derive(Clone, Copy)]
struct Hs {
    buf: DmaBuf,
    ucode: fw::HsUcode,
    /// Where the signatures are: 1 = the VBIOS copy, 2 = Booter Load, 3 = Booter Unload; 0 = none.
    sig_src: u8,
    sigs_off: u32,
    patched: bool,
}

use nv_rs_core::gpu::gsp_ucode::{
    booters_for, FALCON_BL_CODE_SIZE, FALCON_BL_START_TAG, FALCON_BL_TU102,
};

const HS_NAMES: [&[u8]; 4] = [
    b"booter-load (halted, mbox0, mbox1, falcon)\0",
    b"booter-unload (halted, mbox0, mbox1, falcon)\0",
    b"fwsec-sb (halted, mbox0, mbox1, falcon)\0",
    b"fwsec-frts (halted, mbox0, mbox1, falcon)\0",
];

/// The VBIOS copy as a slice (not tied to a borrow of the state, so DMA writes can follow while it is in use).
fn rom_slice(p: *mut u8) -> &'static [u8] {
    if p.is_null() {
        return &[];
    }
    unsafe { core::slice::from_raw_parts(p, VBIOS_BYTES) }
}

/// Decoded `NV_VGPU_MSG_EVENT_POST_EVENT` (`0x1003`, `rpc_post_event_v17_00`) payload
/// verified against `_kgspRpcDrainEvents` (`0x21c760`) in 580.178.04 `nv-kernel.o_binary`.
///
/// Valid all-zero so it embeds directly inside zero-initialized `Ga10xGsp`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PostedEvent {
    pub client: u32,
    pub event: u32,
    pub notify_index: u32,
    pub data: u32,
    pub info16: u16,
    pub status: u32,
    pub notify_list: bool,
    pub plug_mask: u32,
    pub unplug_mask: u32,
}

const POSTED_EVENT_RING: usize = 256;

/// One GA10x GPU's GSP-RM: boot state, system memory, queues.
pub(crate) struct Ga10xGsp {
    pub pci: *mut c_void,
    pub regs: Regs,
    /// The GSP-RM release booted: the firmware file, its `.fwversion` and the Booters (all-zero = 580.178.04).
    release: nv_rs_core::gpu::gsp_image::GspFwRelease,
    fwsec2: fw::FwsecV2,
    /// `true` when the VBIOS FWSEC descriptor is V2 (Turing, or V2-only GA100 PROMs `#584`).
    fwsec_is_v2: bool,
    /// A Turing boot has started FWSEC-FRTS, or the FSP was sent the boot message: from here on the falcons may hold our
    /// addresses and WPR2 may be ours.
    frts_started: bool,
    dma: LinuxDma,
    dma_open: bool,
    bus_master: BootBusMaster,
    suspend_gen: u64,
    provenance_id: u64,
    tearing_down: bool,
    teardown_write_failed: Cell<bool>,
    /// Set right before the boot's first step that can start firmware on a falcon, once that step's fallible
    /// preparation has succeeded: the FSP COT send, the FMC BootROM reset, the AD10x scrubber run, the FWSEC-FRTS
    /// run, or the GSP reset into RISC-V before booter-load. A failure before it (a firmware file missing or refused,
    /// an image that does not build, LibOS / WPR2 / WPR-meta setup) started nothing on the GPU's falcons, so it is no
    /// boot attempt.
    launch_reached: bool,
    pub layout: fw::FbLayout,
    wpr: nv_rs_core::gpu::gsp_boot::GspFwWprMeta,
    queues: fw::Queues,
    vb: fw::VbiosFwsec,
    fwsec: fw::Fwsec,
    vbios: *mut u8,
    booter_load: Hs,
    booter_unload: Hs,
    fwsec_sb: Hs,
    frts: Hs,
    boot: DmaBuf,
    boot_code: u32,
    boot_data: u32,
    boot_manifest: u32,
    sig: DmaBuf,
    sig_len: u64,
    radix3: Radix3,
    image_len: u64,
    wpr_meta: DmaBuf,
    libos: DmaBuf,
    logs: [DmaBuf; 8],
    /// 615: `kgspAllocRmStateMonitorBuffer` (4 KiB, `GSP_ARGUMENTS_CACHED.rmStateMonitorBufferArgs`).
    rm_state_monitor: DmaBuf,
    /// R620 OOMRPT input: retained with the firmware DMA context until quiescence.
    oom_report: DmaBuf,
    rmargs: DmaBuf,
    shm: DmaBuf,
    /// Direct coherent CPU mapping of `shm` for lockless CMDQ/MSGQ polling and element copies.
    /// Cleared in `free_all()` before `self.shm.free(...)`.
    shm_cpu: *mut u8,
    shm_bytes: usize,
    /// Persistent 4 KiB coherent DMA page programmed into `NV_PFB_NISO_FLUSH_SYSMEM_ADDR(_HI)`
    /// (`0x100c10`/`0x100c40`) before GSP launch to prevent strict-IOMMU `IO_PAGE_FAULT`.
    sysmem_flush: DmaBuf,
    sysmem_flush_programmed: bool,
    /// GB20x: the GSP-FMC image and its `GSP_FMC_BOOT_PARAMS`, both read by the FSP and the GSP at boot.
    fmc: DmaBuf,
    fmc_args: DmaBuf,
    /// One element's worth of scratch, for building and for receiving.
    elem: *mut u8,
    cmdq_seq: u32,
    rpc_seq: u32,
    seq_save: [u32; 8],
    /// (function, sequence) of requests whose replies were not waited for or timed out: dropped when they come.
    stale: [(u32, u32); fw::RPC_STALE_SLOTS],
    stale_next: usize,
    pub running: bool,
    pub in_lockdown: bool,
    pub last_os_error: u32,
    /// Saved GA100 factory HBM2e `HbmCoeff` when `ga100_hbm_ndiv` tuned the PLL (`0` = untouched).
    ga100_hbm_baseline: u32,
    seq_mismatch: u32,
    pub boot_id: nv_rs_core::gpu::chip_arch::BootId,
    pub fw_family: nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily,
    /// True when `NV_FUSE_STATUS_OPT_DISPLAY` (`0x21c04` Turing / `0x820c04` Ampere+) reports
    /// display fused off (e.g. headless Ada L4, A100, H100, B200).
    pub display_fused_off: bool,
    /// Decoded `EVENT_POST_EVENT` (`0x1003`) FIFO drained by `ga10x_events` / `gsp_route`.
    posted_events: [PostedEvent; POSTED_EVENT_RING],
    posted_head: u16,
    posted_count: u16,
    /// Xids from `EVENT_OS_ERROR_LOG` / `EVENT_RC_TRIGGERED`, printed by `Ga10xGpu::log_gsp_xids`.
    pub(crate) xid: gsp_xid::XidQueue,
    /// Records read while `posted_events` was full (only an RPC `wait()` reads past a full ring), oldest at
    /// `posted_spill_head`. They come after every ring record, and the overflow is empty whenever the ring has room.
    /// The records already taken are dropped from the front before it grows ([`Self::reserve_spill_slot`]).
    posted_spill: AutoKernelVec<PostedEvent>,
    posted_spill_head: usize,
    /// GSP-RM 615.71.09 instead of 580.178.04 (`ga10x_gsp_rm=615`).
    pub gmc: bool,
    /// 615: `ucodes_ga10x.bin` under its radix3 table (`GSP_ARGUMENTS_CACHED.bindataArgs`).
    ucodes_radix3: Radix3,
    ucodes_len: u64,
    /// 615: the RM task queue pair (`msgq.c` state; head and tail live in GSP registers).
    mq: msgq_gmc::Msgq,
    /// 615: status-queue reads since the last record read that left the head record queued (a failed shared-memory
    /// read, a record not yet published whole, or a failed retirement); the first of a run is logged.
    gmc_rx_stalls: u8,
    /// 615: the static info from the `GSP_INIT` answer, in the form the kernel side uses.
    pub static_gmc: fw::StaticInfo,
    /// Channel id the CE scrubber is watching. `0` means none. An `EVENT_RC_TRIGGERED`
    /// for this id sets `scrub_rc`. The scrubber consumes the flag; this struct only records it.
    pub scrub_watch_chid: u32,
    pub scrub_rc: bool,
}

impl Ga10xGsp {
    fn new_into(g: &mut Self, pci: *mut c_void) {
        g.pci = pci;
        g.regs = Regs(pci);
    }

    fn note(&self, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
        note(self.pci, what, a, b, c, d);
    }

    fn error(&self, what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
        error(self.pci, what, a, b, c, d);
    }

    fn rd(&self, a: u32) -> u32 {
        self.regs.rd(a)
    }

    fn teardown_writes(&self) -> Option<&Cell<bool>> {
        self.tearing_down.then_some(&self.teardown_write_failed)
    }

    fn wr(&self, a: u32, v: u32) {
        PciRegIo(self.pci, self.teardown_writes()).write(a, v);
    }

    fn mask(&self, a: u32, m: u32, v: u32) {
        self.wr(a, (self.rd(a) & !m) | v);
    }

    fn fwr(&self, b: u32, o: u32, v: u32) {
        self.wr(b + o, v)
    }

    fn frd(&self, b: u32, o: u32) -> u32 {
        self.regs.rd(b + o)
    }

    /// `MAILBOX0 & 0x80000000` (LIBOS_INTERRUPT_PROCESSOR_SUSPENDED) from a read that succeeded: a failed BAR0 read
    /// or an all-ones word (a GPU off the bus) does not confirm suspension.
    fn gsp_suspended(&self) -> bool {
        let mut v = u32::MAX;
        let st = unsafe { nv_rs_pci_read32_irq(self.regs.0, u64::from(GSP + 0x040), &mut v) };
        st == 0 && v != u32::MAX && v & 0x8000_0000 != 0
    }

    fn fmask(&self, b: u32, o: u32, m: u32, v: u32) {
        self.mask(b + o, m, v);
    }

    // ---- falcon (nouveau nvkm/falcon/{ga102,gm200}.c) ----

    fn flcn_select(&self, b: u32) -> Result<(), i32> {
        if self.frd(b, RV + 0x668) & 0x10 != 0 {
            self.fwr(b, RV + 0x668, 0);
            if !poll_busy(10_000, || self.frd(b, RV + 0x668) & 1 != 0) {
                return Err(ETIMEDOUT);
            }
        }
        Ok(())
    }

    fn flcn_wait_scrub(&self, b: u32) -> Result<(), i32> {
        let _ = self.frd(b, 0x040);
        if !poll_busy(20_000, || self.frd(b, 0x0f4) & 0x1000 == 0) {
            return Err(ETIMEDOUT);
        }
        Ok(())
    }

    fn flcn_reset_eng(&self, b: u32) -> Result<(), i32> {
        let _ = self.frd(b, 0x0f4);
        let _ = poll_busy(150, || self.frd(b, 0x0f4) & 0x8000_0000 != 0);
        self.fmask(b, 0x3c0, 1, 1);
        busy_us(10);
        self.fmask(b, 0x3c0, 1, 0);
        self.flcn_wait_scrub(b)
    }
    #[inline(never)]
    fn flcn_reset(&self, b: u32) -> Result<(), i32> {
        self.flcn_select(b)?;
        self.fmask(b, 0x048, 3, 0);
        self.fwr(b, 0x014, 0xffff_ffff);
        self.flcn_reset_eng(b)?;
        self.flcn_reset_eng(b)?;
        self.flcn_select(b)?;
        self.flcn_wait_scrub(b)?;
        self.fwr(b, 0x084, self.rd(0));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn flcn_dma_wr(
        &self,
        b: u32,
        dma_addr: u64,
        dma_base: u32,
        imem: bool,
        mem_base: u32,
        len: u32,
        sec: bool,
    ) -> Result<(), i32> {
        if len == 0 || len & 255 != 0 {
            return Err(EINVAL);
        }
        let mut cmd = (8u32 - 2) << 8; // 256-byte blocks
        let (mut dst, mut src) = (mem_base, dma_base);
        let mut addr = dma_addr;
        let mut start = 0u32;
        if !imem {
            start = dma_base;
            addr += u64::from(dma_base);
        }
        if imem {
            cmd |= 0x10;
        }
        if sec {
            cmd |= 0x04;
        }
        self.fwr(b, 0x110, (addr >> 8) as u32);
        self.fwr(b, 0x128, ((addr >> 40) as u32) & 0x1ff);
        let mut left = len;
        while left >= 256 {
            self.fwr(b, 0x114, dst);
            self.fwr(b, 0x11c, src - start);
            self.fwr(b, 0x118, cmd);
            if !poll_busy(10_000, || self.frd(b, 0x118) & 2 != 0) {
                return Err(ETIMEDOUT);
            }
            src += 256;
            dst += 256;
            left -= 256;
        }
        Ok(())
    }

    fn turing(&self) -> bool {
        fw::is_turing(self.fw_family)
    }

    /// Turing falcons, Booters, LibOS2 and a V2 FWSEC: Turing and GA100 (`fw::uses_tu_falcons`).
    fn tu_falcons(&self) -> bool {
        fw::uses_tu_falcons(self.fw_family)
    }

    // ---- Turing falcons (580.178.04 kernel_falcon_tu102.c, kernel_gsp_falcon_tu102.c, kernel_gsp_booter_tu102.c) ----

    /// `kflcnReset_TU102`: `k{gsp,sec2}ResetHw_TU102` sets and clears `NV_P{GSP,SEC}_FALCON_ENGINE_RESET` with 10 reads
    /// after each write, `kflcnWaitForResetToFinish_TU102` waits for DMACTL's DMEM / IMEM scrubbing, and
    /// `FALCON_RM` gets `PMC_BOOT_0`. Turing has no core select: this is also `kflcnResetIntoRiscv_TU102`.
    #[inline(never)]
    fn tu_reset(&self, b: u32) -> Result<(), i32> {
        for v in [1, 0] {
            self.fmask(b, 0x3c0, 1, v);
            for _ in 0..10 {
                let _ = self.frd(b, 0x3c0);
            }
        }
        if !poll_busy(20_000, || self.frd(b, 0x10c) & 6 == 0) {
            return Err(ETIMEDOUT);
        }
        self.fwr(b, 0x084, self.rd(0));
        Ok(())
    }

    /// `kflcnReset_HAL` of this GPU.
    fn reset(&self, b: u32) -> Result<(), i32> {
        if self.tu_falcons() {
            self.tu_reset(b)
        } else {
            self.flcn_reset(b)
        }
    }

    /// `kflcnDisableCtxReq_TU102`: `FBIF_CTL.ALLOW_PHYS_NO_CTX`, `DMACTL` 0.
    fn disable_ctx_req(&self, b: u32) {
        self.fmask(b, 0x624, 0x80, 0x80);
        self.fwr(b, 0x10c, 0);
    }

    /// `s_imemCopyTo_TU102`: `src` into IMEM at `dst` through port 0 (auto-increment), each 256-byte block tagged from
    /// `tag >> 8` on.
    fn pio_imem(&self, b: u32, dst: u32, src: &[u8], secure: bool, tag: u32) -> Result<(), i32> {
        if dst & 0xff != 0 || src.len() & 3 != 0 {
            return Err(EINVAL);
        }
        self.fwr(b, 0x180, (dst & 0xfffc) | 1 << 24 | u32::from(secure) << 28);
        let mut tag = tag >> 8;
        for (i, w) in src.chunks_exact(4).enumerate() {
            if i & 63 == 0 {
                self.fwr(b, 0x188, tag & 0xffff);
                tag += 1;
            }
            self.fwr(b, 0x184, u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        }
        Ok(())
    }

    /// `s_dmemCopyTo_TU102`: `src` into DMEM at `dst` through port 0 (auto-increment).
    fn pio_dmem(&self, b: u32, dst: u32, src: &[u8]) -> Result<(), i32> {
        if dst & 3 != 0 || src.len() & 3 != 0 {
            return Err(EINVAL);
        }
        self.fwr(b, 0x1c0, (dst & 0xfffc) | 1 << 24);
        for w in src.chunks_exact(4) {
            self.fwr(b, 0x1c4, u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        }
        Ok(())
    }

    /// The end of `kgspExecuteHsFalcon_TU102`: the mailboxes if given, `kflcnStartCpu_TU102`, then wait for HALTED.
    #[inline(never)]
    fn tu_start(&self, b: u32, which: u8, mbox: Option<(u32, u32)>) -> Result<(u32, u32), i32> {
        if let Some((m0, m1)) = mbox {
            self.fwr(b, 0x040, m0);
            self.fwr(b, 0x044, m1);
        }
        if self.frd(b, 0x100) & 0x40 != 0 {
            self.fwr(b, 0x130, 2);
        } else {
            self.fwr(b, 0x100, 2);
        }
        let halted = poll_sleep(2_000_000, || self.frd(b, 0x100) & 0x10 != 0);
        let (m0, m1) = (self.frd(b, 0x040), self.frd(b, 0x044));
        self.note(
            HS_NAMES[usize::from(which.min(3))],
            u64::from(halted),
            u64::from(m0),
            u64::from(m1),
            u64::from(b),
        );
        if !halted {
            return Err(ETIMEDOUT);
        }
        Ok((m0, m1))
    }

    /// Booter Load (`which` 0) or Unload (1) on SEC2 (`kgspExecuteBooterLoad_TU102`,
    /// `kgspExecuteBooterUnloadIfNeeded_TU102`): SEC2 reset, the image with its signature in place
    /// (`s_patchBooterUcodeSignature`; the SEC2 fuse version reads 0 on Turing), then `s_prepareHsFalconDirect`:
    /// non-secure code at IMEM 0, secure code after it, data at DMEM 0, BOOTVEC 0.
    #[inline(never)]
    fn tu_booter(&mut self, which: u8, mbox0: u32, mbox1: u32) -> Result<(u32, u32), i32> {
        let (load, unload) = booters_for(self.fw_family, self.release).ok_or(EOPNOTSUPP)?;
        let blob = if which == 1 { unload } else { load };
        let bt = fw::parse_booter(blob).map_err(fw_errno)?;
        let u = bt.ucode;
        let len = u.image_len as usize;
        if len > fw::MAX_ELEMENT_BYTES {
            return Err(E2BIG);
        }
        let img = unsafe { core::slice::from_raw_parts_mut(self.elem, len) };
        fw::copy(
            img,
            fw::span(blob, bt.data_off as usize, len).map_err(fw_errno)?,
        );
        // `ksec2ReadUcodeFuseVersion_HAL`: 0 on Turing, the SEC2 ucode fuse on GA100
        let turing = self.turing();
        let idx = bt
            .signature_index(|| match turing {
                true => Ok(0),
                false => u.fuse_register().map(|r| self.rd(r)),
            })
            .map_err(fw_errno)?;
        let sig = fw::span(
            blob,
            (bt.sigs_off + idx * u.sig_size) as usize,
            u.sig_size as usize,
        )
        .map_err(fw_errno)?;
        fw::copy(
            fw::span_mut(img, u.sig_base_img as usize, sig.len()).map_err(fw_errno)?,
            sig,
        );
        let part = |o: u32, n: u32| fw::span(img, o as usize, n as usize).map_err(fw_errno);
        self.tu_reset(SEC2)?;
        self.disable_ctx_req(SEC2);
        self.pio_imem(SEC2, 0, part(bt.ns_off, bt.ns_size)?, false, bt.ns_off)?;
        let sec_at = fw::align_up(u64::from(bt.ns_size), 256) as u32;
        let sec = part(u.imem_base_img, u.imem_size)?;
        self.pio_imem(SEC2, sec_at, sec, true, u.imem_base_img)?;
        self.pio_dmem(SEC2, 0, part(u.dmem_base_img, u.dmem_size)?)?;
        self.fwr(SEC2, 0x104, 0);
        self.tu_start(SEC2, which, Some((mbox0, mbox1)))
    }

    /// FWSEC (`which` 2 SB, 3 FRTS) on the GSP falcon through the generic bootloader (`kgspExecuteFwsec_TU102`,
    /// `s_prepareHsFalconWithLoader`): GSP reset, its DMEM descriptor at DMEM 0, FBIF aperture `ctxDma` on coherent
    /// system memory, the bootloader's code at the top of IMEM, BOOTVEC at its start tag; no mailboxes.
    #[inline(never)]
    fn tu_fwsec(&mut self, which: u8) -> Result<(u32, u32), i32> {
        let f = self.fwsec2;
        let code = self.hs(which).buf.addr();
        let mut desc = [0u8; fw::BL_DMEM_DESC_BYTES];
        fw::write_bl_dmem_desc(&mut desc, code, code + u64::from(f.code_bytes()), &f)
            .map_err(fw_errno)?;
        self.tu_reset(GSP)?;
        self.disable_ctx_req(GSP);
        // FBIF_TRANSCFG(ctxDma): TARGET COHERENT_SYSMEM, MEM_TYPE PHYSICAL
        self.fmask(GSP, 0x600 + 4 * fw::BL_CTX_DMA, 0x7, 0x5);
        self.pio_dmem(GSP, 0, &desc)?;
        let blocks = self.frd(GSP, 0x108) & 0x1ff;
        let dst = blocks
            .checked_sub(FALCON_BL_CODE_SIZE / 256)
            .ok_or(EINVAL)?
            << 8;
        let tag = FALCON_BL_START_TAG << 8;
        let bl = &FALCON_BL_TU102[..FALCON_BL_CODE_SIZE as usize];
        self.pio_imem(GSP, dst, bl, false, tag)?;
        self.fwr(GSP, 0x104, tag);
        self.tu_start(GSP, which, None)
    }

    /// Picks the signature for this card's fuses and writes it into the image (once).
    #[inline(never)]
    fn hs_patch(&mut self, which: u8) -> Result<(), i32> {
        let (patched, sig_src, sigs_off) = {
            let h = self.hs(which);
            (h.patched, h.sig_src, h.sigs_off)
        };
        if patched {
            return Ok(());
        }
        let u = self.hs(which).ucode;
        let reg = u.fuse_register().map_err(fw_errno)?;
        let fuse = self.rd(reg);
        let idx = u.signature_index(fuse).map_err(|e| {
            self.error(
                b"ucode signature: no match for the fuses (fuse register, value, versions)\0",
                u64::from(reg),
                u64::from(fuse),
                u64::from(u.fuse_ver),
                0,
            );
            fw_errno(e)
        })?;
        let size = u.sig_size as usize;
        let at = sigs_off as usize + idx as usize * size;
        let booters = booters_for(self.fw_family, self.release);
        let src: &[u8] = match (sig_src, booters) {
            (1, _) => rom_slice(self.vbios),
            (2, Some((load, _))) => load,
            (3, Some((_, unload))) => unload,
            _ => return Err(EINVAL),
        };
        let sig = fw::span(src, at, size).map_err(fw_errno)?;
        let (backing, mapping) = {
            let h = self.hs(which);
            (h.buf.backing, h.buf.mapping)
        };
        let buf = DmaBuf {
            backing,
            mapping,
            live: true,
        };
        buf.write(&mut self.dma, u64::from(u.sig_base_img), sig)?;
        self.note(
            b"ucode signature patched (engine, ucode, index of count)\0",
            u64::from(u.engine_id),
            u64::from(u.ucode_id),
            u64::from(idx),
            u64::from(u.sig_count),
        );
        self.hs(which).patched = true;
        Ok(())
    }

    fn hs(&mut self, which: u8) -> &mut Hs {
        match which {
            0 => &mut self.booter_load,
            1 => &mut self.booter_unload,
            2 => &mut self.fwsec_sb,
            _ => &mut self.frts,
        }
    }

    /// Loads and runs a heavy-secure ucode on falcon `b` (nouveau `nvkm_falcon_fw_boot`, `ga102_flcn_fw_{load,boot}`).
    /// Returns the mailboxes after it halted.
    #[inline(never)]
    fn hs_run(
        &mut self,
        b: u32,
        which: u8,
        mbox0: u32,
        mbox1: Option<u32>,
    ) -> Result<(u32, u32), i32> {
        let u = self.hs(which).ucode;
        let addr = self.hs(which).buf.addr();
        let name = usize::from(which.min(3));
        self.flcn_reset(b)?;
        self.fmask(b, 0x624, 0x80, 0x80);
        self.fwr(b, 0x10c, 0);
        self.fmask(b, 0x600, 0x10007, (1 << 2) | 1);
        self.flcn_dma_wr(
            b,
            addr,
            u.imem_base_img,
            true,
            u.imem_base,
            u.imem_size,
            true,
        )?;
        self.flcn_dma_wr(
            b,
            addr,
            u.dmem_base_img,
            false,
            u.dmem_base,
            u.dmem_size,
            false,
        )?;
        self.fwr(b, RV + 0x210, u.dmem_sign);
        self.fwr(b, RV + 0x19c, u.engine_id);
        self.fwr(b, RV + 0x198, u.ucode_id);
        self.fwr(b, RV + 0x180, 1);
        self.fwr(b, 0x040, mbox0);
        if let Some(m1) = mbox1 {
            self.fwr(b, 0x044, m1);
        }
        self.fwr(b, 0x104, u.boot_addr);
        self.fwr(b, 0x100, 2);
        let halted = poll_sleep(2_000_000, || self.frd(b, 0x100) & 0x10 != 0);
        let (m0, m1) = (self.frd(b, 0x040), self.frd(b, 0x044));
        self.note(
            HS_NAMES[name],
            u64::from(halted),
            u64::from(m0),
            u64::from(m1),
            u64::from(b),
        );
        if !halted {
            return Err(ETIMEDOUT);
        }
        Ok((m0, m1))
    }
    #[inline(never)]
    fn run(
        &mut self,
        which: u8,
        b: u32,
        mbox0: u32,
        mbox1: Option<u32>,
    ) -> Result<(u32, u32), i32> {
        if self.tu_falcons() {
            return if which < 2 {
                self.tu_booter(which, mbox0, mbox1.unwrap_or(0))
            } else {
                self.tu_fwsec(which)
            };
        }
        if which >= 2 && self.fwsec_is_v2 {
            return self.tu_fwsec(which);
        }
        self.hs_patch(which)?;
        self.hs_run(b, which, mbox0, mbox1)
    }

    // ---- VBIOS and FWSEC ----
    #[inline(never)]
    fn vbios_load(&mut self) -> Result<(), i32> {
        let p = unsafe { nv_rs_clock_store_alloc(VBIOS_BYTES) }.cast::<u8>();
        if p.is_null() {
            return Err(ENOMEM);
        }
        self.vbios = p;
        let mut c50 = 0u32;
        unsafe { nv_rs_ga10x_cfg_read32(self.pci, 0x50, &mut c50) };
        if c50 & 1 != 0 {
            unsafe { nv_rs_ga10x_cfg_write32(self.pci, 0x50, c50 & !1) }; // PROM readable (ROM shadow off)
        }
        let rom = unsafe { core::slice::from_raw_parts_mut(p, VBIOS_BYTES) };
        // An "NVGI"-wrapped PROM (A100 PCIe) has its PCI ROM image later: copy from there, zero the tail, and never
        // read past the PROM window.
        let base = fw::pci_rom_offset(|o| self.rd(0x30_0000 + o as u32), VBIOS_BYTES);
        for b in &mut rom[VBIOS_BYTES - base..] {
            unsafe { ptr::write_volatile(b, 0) }; // volatile: no memset call in the module
        }
        let mut i = 0usize;
        while i < VBIOS_BYTES - base {
            let v = self.rd(0x30_0000 + (base + i) as u32).to_le_bytes();
            rom[i] = v[0];
            rom[i + 1] = v[1];
            rom[i + 2] = v[2];
            rom[i + 3] = v[3];
            i += 4;
        }
        if c50 & 1 != 0 {
            unsafe { nv_rs_ga10x_cfg_write32(self.pci, 0x50, c50) };
        }
        let rom: &[u8] = rom;
        let (vb, is_v2) = fw::find_fwsec_for_family(rom, self.fw_family).map_err(|e| {
            self.error(
                b"VBIOS: no FWSEC (error)\0",
                e as u64,
                u64::from(fw::rd16(rom, 0).unwrap_or(0)),
                0,
                0,
            );
            fw_errno(e)
        })?;
        self.vb = vb;
        self.fwsec_is_v2 = is_v2;
        if self.fwsec_is_v2 {
            self.fwsec2 = fw::parse_fwsec_v2(rom, &self.vb).map_err(|e| {
                self.error(
                    b"VBIOS: FWSEC V2 descriptor refused (error, desc)\0",
                    e as u64,
                    u64::from(self.vb.desc),
                    0,
                    0,
                );
                fw_errno(e)
            })?;
            self.note(
                b"VBIOS: image0, image 0xe0 at, FWSEC V2 desc, IMEM bytes\0",
                u64::from(self.vb.image0_size),
                u64::from(self.vb.imaged_addr),
                u64::from(self.vb.desc),
                u64::from(self.fwsec2.imem_size),
            );
            return Ok(());
        }
        self.fwsec = fw::parse_fwsec(rom, &self.vb).map_err(|e| {
            self.error(
                b"VBIOS: FWSEC descriptor refused (error, desc)\0",
                e as u64,
                u64::from(self.vb.desc),
                0,
                0,
            );
            fw_errno(e)
        })?;
        self.note(
            b"VBIOS: image0, image 0xe0 at, FWSEC desc, ucode id\0",
            u64::from(self.vb.image0_size),
            u64::from(self.vb.imaged_addr),
            u64::from(self.vb.desc),
            u64::from(self.fwsec.ucode.ucode_id),
        );
        Ok(())
    }

    /// FWSEC from the VBIOS with its DMEM patched for `cmd`, in a new system-memory image, into slot `which`
    /// (2 = FWSEC-SB, 3 = FWSEC-FRTS).
    #[inline(never)]
    fn fwsec_build(&mut self, cmd: u32, which: u8) -> Result<(), i32> {
        let (rom_image, rom_image_len, interface, rom_sigs) = (
            self.fwsec.rom_image,
            self.fwsec.rom_image_len,
            self.fwsec.interface,
            self.fwsec.rom_sigs,
        );
        let u = self.fwsec.ucode;
        {
            let (h, dma) = self.hs_and_dma(which);
            h.patched = false;
            h.sig_src = 1;
            h.sigs_off = rom_sigs;
            h.ucode = u;
            h.buf.alloc_into(dma, u64::from(u.image_len))?;
        }
        let r = (|| -> Result<(), i32> {
            let rom = rom_slice(self.vbios);
            let image =
                fw::span(rom, rom_image as usize, rom_image_len as usize).map_err(fw_errno)?;
            let dmem_len = (rom_image_len - u.imem_size) as usize;
            if dmem_len > fw::MAX_ELEMENT_BYTES {
                return Err(E2BIG);
            }
            let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
            let dmem = &mut elem[..dmem_len];
            fw::copy(dmem, &image[u.imem_size as usize..]);
            let cmd_off = fw::patch_fwsec_dmem(dmem, interface, cmd, self.layout.frts_addr)
                .map_err(|e| {
                    self.error(
                        b"FWSEC: DMEM mapper refused (error, command)\0",
                        e as u64,
                        u64::from(cmd),
                        0,
                        0,
                    );
                    fw_errno(e)
                })?;
            let (h, dma) = self.hs_and_dma(which);
            h.buf.write(dma, 0, &image[..u.imem_size as usize])?;
            h.buf.write(dma, u64::from(u.dmem_base_img), dmem)?;
            self.note(
                b"FWSEC built (command, cmd buffer at DMEM, IMEM, DMEM)\0",
                u64::from(cmd),
                u64::from(cmd_off),
                u64::from(u.imem_size),
                dmem_len as u64,
            );
            Ok(())
        })();
        if r.is_err() {
            let (h, dma) = self.hs_and_dma(which);
            h.buf.free(dma);
        }
        r
    }

    /// Turing FWSEC from the VBIOS in a new system-memory buffer for slot `which` (2 SB, 3 FRTS): the code
    /// (`codeSizeAligned` bytes, image at `imemNsPa`), then the data (`dataSizeAligned`, image at `dmemPa`) with its DMEM
    /// mapper patched for `cmd` (`s_vbiosFillFlcnUcodeFromDescV2`, `s_prepareForFwsec_TU102`).
    #[inline(never)]
    fn fwsec2_build(&mut self, cmd: u32, which: u8) -> Result<(), i32> {
        let f = self.fwsec2;
        let (code_len, data_len) = (f.code_bytes() as usize, f.data_bytes() as usize);
        if data_len > fw::MAX_ELEMENT_BYTES {
            return Err(E2BIG);
        }
        {
            let (h, dma) = self.hs_and_dma(which);
            h.patched = true;
            h.sig_src = 0;
            h.buf.alloc_into(dma, (code_len + data_len) as u64)?;
        }
        let r = (|| -> Result<(), i32> {
            let rom = rom_slice(self.vbios);
            let code =
                fw::span(rom, f.rom_code as usize, f.imem_size as usize).map_err(fw_errno)?;
            let data =
                fw::span(rom, f.rom_data as usize, f.dmem_size as usize).map_err(fw_errno)?;
            let dbuf = unsafe { core::slice::from_raw_parts_mut(self.elem, data_len) };
            fw::zero(dbuf);
            fw::copy(&mut dbuf[f.dmem_pa as usize..], data);
            let frts_addr = self.layout.frts_addr;
            let dmem_start = f.dmem_pa as usize;
            let dmem = &mut dbuf[dmem_start..dmem_start + f.dmem_size as usize];
            let cmd_off = fw::patch_fwsec_dmem(dmem, f.interface, cmd, frts_addr).map_err(|e| {
                self.error(
                    b"FWSEC: DMEM mapper refused (error, command)\0",
                    e as u64,
                    u64::from(cmd),
                    0,
                    0,
                );
                fw_errno(e)
            })?;
            let (h, dma) = self.hs_and_dma(which);
            h.buf.write(dma, u64::from(f.imem_ns_pa), code)?;
            h.buf.write(dma, code_len as u64, dbuf)?;
            self.note(
                b"FWSEC built (command, cmd buffer at DMEM, IMEM, DMEM)\0",
                u64::from(cmd),
                u64::from(cmd_off),
                u64::from(f.imem_size),
                u64::from(f.dmem_size),
            );
            Ok(())
        })();
        if r.is_err() {
            let (h, dma) = self.hs_and_dma(which);
            h.buf.free(dma);
        }
        r
    }

    /// Booter Load (slot 0) or Unload (slot 1) in a new system-memory image.
    /// Uses bundled GA102 images for `Ga10x`, and loads per-family firmware via
    /// `request_firmware` (patching its fuse signature immediately) for Ada. Turing and GA100 do not
    /// come here: `tu_booter` runs their Booters.
    #[inline(never)]
    fn booter_build(&mut self, which: u8) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        if self.fw_family == GspFirmwareChipFamily::Ga10x {
            let (load, unload) = booters_for(self.fw_family, self.release).ok_or(EOPNOTSUPP)?;
            let blob = if which == 1 { unload } else { load };
            return self.booter_build_from_blob(which, blob, false);
        }
        let (load_name, unload_name) =
            nv_rs_core::gpu::gsp_ucode::booter_firmware_names(self.fw_family).ok_or(EOPNOTSUPP)?;
        let path = if which == 1 { unload_name } else { load_name };
        let (data, size, handle) = self.request_fw_path(path)?;
        let blob = unsafe { core::slice::from_raw_parts(data, size) };
        let res = self.booter_build_from_blob(which, blob, true);
        if res.is_ok() { self.observe_aux(1 + u32::from(which), 1, blob); }
        unsafe { nv_rs_firmware_release(handle) };
        res
    }

    #[inline(never)]
    fn request_fw_path(&mut self, path: &str) -> Result<(*const u8, usize, *mut c_void), i32> {
        self.request_fw_bytes(path.as_bytes())
    }
    /// `request_fw_path` for a path given as bytes (a driver profile's firmware name; `core::str::from_utf8` is not
    /// built with the kernel's return thunks).
    fn request_fw_bytes(&mut self, raw: &[u8]) -> Result<(*const u8, usize, *mut c_void), i32> {
        let fw = unsafe { crate::firmware_pack::request_bytes(self.pci, raw) }
            .map_err(crate::firmware_pack::RequestError::errno)?;
        Ok((fw.data.as_ptr().cast_const(), fw.size, fw.handle.as_ptr()))
    }

    /// Builds an unpatched Booter image into an empty slot.
    #[inline(never)]
    fn booter_build_image(
        dma: &mut LinuxDma,
        h: &mut Hs,
        which: u8,
        blob: &[u8],
    ) -> Result<(), i32> {
        let b = fw::parse_booter(blob).map_err(fw_errno)?;
        let data =
            fw::span(blob, b.data_off as usize, b.ucode.image_len as usize).map_err(fw_errno)?;
        h.patched = false;
        h.sig_src = if which == 1 { 3 } else { 2 };
        h.sigs_off = b.sigs_off;
        h.ucode = b.ucode;
        h.buf.alloc_into(dma, u64::from(b.ucode.image_len))?;
        if let Err(e) = h.buf.write(dma, 0, data) {
            h.buf.free(dma);
            return Err(e);
        }
        Ok(())
    }

    #[inline(never)]
    fn booter_build_from_blob(
        &mut self,
        which: u8,
        blob: &[u8],
        patch_now: bool,
    ) -> Result<(), i32> {
        let (h, dma) = self.hs_and_dma(which);
        Self::booter_build_image(dma, h, which, blob)?;
        if patch_now {
            let (u, sigs_off) = {
                let h = self.hs(which);
                (h.ucode, h.sigs_off)
            };
            let reg = u.fuse_register().map_err(fw_errno)?;
            let fuse = self.rd(reg);
            let idx = u.signature_index(fuse).map_err(fw_errno)?;
            let size = u.sig_size as usize;
            let at = sigs_off as usize + idx as usize * size;
            let sig = fw::span(blob, at, size).map_err(fw_errno)?;
            let (h, dma) = self.hs_and_dma(which);
            h.buf.write(dma, u64::from(u.sig_base_img), sig)?;
            h.patched = true;
        }
        Ok(())
    }

    /// Replaces the bundled Booters only after both new images are ready.
    #[inline(never)]
    fn booter_rebuild_for_release(
        &mut self,
        release: nv_rs_core::gpu::gsp_image::GspFwRelease,
    ) -> Result<(), i32> {
        let (load, unload) = booters_for(self.fw_family, release).ok_or(EOPNOTSUPP)?;
        // Safety: all-zero Hs and DmaBuf fields are valid. Keep the two images on
        // the heap rather than introducing a large kernel-stack staging object.
        let mut staging = unsafe { Heap::<[Hs; 2]>::zeroed() }.ok_or(ENOMEM)?;
        let images = staging.get();
        let result = Self::booter_build_image(&mut self.dma, &mut images[0], 0, load)
            .and_then(|()| Self::booter_build_image(&mut self.dma, &mut images[1], 1, unload));
        if result.is_ok() {
            core::mem::swap(&mut self.booter_load, &mut images[0]);
            core::mem::swap(&mut self.booter_unload, &mut images[1]);
            self.release = release;
        }
        // On failure these are partial new images; on success they are the old
        // pair. The live pair and its release stay intact until the commit above.
        images[0].buf.free(&mut self.dma);
        images[1].buf.free(&mut self.dma);
        result
    }

    /// A ucode slot and the DMA context, borrowed together.
    fn hs_and_dma(&mut self, which: u8) -> (&mut Hs, &mut LinuxDma) {
        let h = match which {
            0 => &mut self.booter_load,
            1 => &mut self.booter_unload,
            2 => &mut self.fwsec_sb,
            _ => &mut self.frts,
        };
        (h, &mut self.dma)
    }

    // ---- GSP-RM image, bootloader, LibOS, queues ----
    #[inline(never)]
    fn bootloader_load(&mut self) -> Result<(), i32> {
        if let Some(u) = nv_rs_core::gpu::gsp_ucode::bootloader_for(self.fw_family) {
            self.boot.alloc_into(&mut self.dma, u.image.len() as u64)?;
            self.boot.write(&mut self.dma, 0, u.image)?;
            self.boot_code = u.code_offset;
            self.boot_data = u.data_offset;
            self.boot_manifest = u.manifest_offset;
            self.observe_aux(0, 0, u.image);
            return Ok(());
        }
        let path = nv_rs_core::gpu::gsp_ucode::bootloader_firmware_name(self.fw_family);
        let (data, size, handle) = self.request_fw_path(path)?;
        let bytes = unsafe { core::slice::from_raw_parts(data, size) };
        let res = (|| {
            let (img, code_off, data_off, manifest_off) =
                fw::parse_riscv_bootloader(bytes).map_err(fw_errno)?;
            self.boot.alloc_into(&mut self.dma, img.len() as u64)?;
            self.boot.write(&mut self.dma, 0, img)?;
            self.boot_code = code_off;
            self.boot_data = data_off;
            self.boot_manifest = manifest_off;
            Ok(())
        })();
        if res.is_ok() { self.observe_aux(0, 1, bytes); }
        unsafe { nv_rs_firmware_release(handle) };
        res
    }
    pub(crate) fn booted_driver_version(&self) -> &'static [u8] {
        // a driver profile (ga10x_gsp_rm) boots that release's GSP-RM and presents its interface
        if self.gmc {
            return nv_rs_core::rmapi::abi::identity(nv_rs_core::rmapi::abi::Abi::Gmc).driver_version;
        }
        match self.release {
            nv_rs_core::gpu::gsp_image::GspFwRelease::V580_196_07 => b"580.196.07",
            _ => b"580.178.04",
        }
    }

    pub(crate) fn provenance_enabled(&self) -> bool {
        self.provenance_id != 0
    }

    fn observe_aux(&self, role: u32, source: u32, bytes: &[u8]) {
        if self.provenance_id == 0 { return; }
        // Observation only; never change the existing preparation result.
        unsafe { nv_rs_provenance_aux(self.pci, self.provenance_id, role, source,
                                      bytes.as_ptr(), bytes.len()) };
    }

    fn begin_provenance(&mut self) {
        self.provenance_id = unsafe { nv_rs_provenance_begin(self.pci, self.suspend_gen) };
    }

    fn observe_staged(&self, role: u32, handle: *mut c_void) {
        if self.provenance_id == 0 { return; }
        let version = if self.gmc {
            nv_rs_core::profile::current().version.as_bytes()
        } else {
            self.booted_driver_version()
        };
        // This handle remains owned by the caller until release_firmware.
        unsafe { nv_rs_provenance_staged(self.pci, self.provenance_id, role, handle,
                                        version.as_ptr(), version.len() as u32) };
    }

    /// Facts already read by the existing owner. These partial observations
    /// do not constitute a complete topology or board-limit digest.
    pub(crate) fn observe_startup(&self, pci: &PciInfo, info: &fw::StaticInfo) {
        let id = self.provenance_id;
        if id == 0 { return; }
        let chip = self.boot_id;
        let product = u64::from(pci.vendor) << 16 | u64::from(pci.device);
        let subsystem = u64::from(pci.subsystem_vendor) << 16 | u64::from(pci.subsystem_device);
        self.note(b"provenance v2 identity (attempt, chip, product, subsystem)\0",
                  id, u64::from(chip.chip_id), product, subsystem);
        self.note(b"provenance v2 revisions (attempt, boot42 revisions, pci rev, gmc)\0",
                  id, u64::from(chip.major_rev << 8 | chip.minor_rev << 4 | chip.minor_ext_rev),
                  u64::from(pci.revision), u64::from(self.gmc));
        self.note(b"provenance v2 engine report (attempt, caps0, caps1, caps2)\0",
                  id, u64::from(info.engine_caps[0]), u64::from(info.engine_caps[1]), u64::from(info.engine_caps[2]));
        self.note(b"provenance v2 memory (attempt, fb bytes, heap base, heap limit)\0",
                  id, info.fb_length, info.heap_base, info.heap_limit);
        self.note(b"provenance v2 bars (attempt, bar0 bytes, bar1 bytes, bar2 bytes)\0",
                  id, pci.bar_len[0], pci.bar_len[1], pci.bar_len[2]);
        // before GSP-RM reports the user register access map: the stock heap size without it and without the CPU-RM
        // reserved memory
        self.note(b"provenance v2 limits (attempt, pma bytes, max user va, split vas)\0",
                  id, info.pma.total(0, 0), pci.max_user_va, u64::from(info.split_vas));
    }

    #[inline(never)]
    fn gsprm_load(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_image::{self, GspFwRelease};
        if self.gmc {
            return self.gsprm_load_gmc();
        }
        let auto = {
            let _ver_guard = crate::rmapi_node::VersionLockGuard::acquire();
            nv_rs_core::rmapi::client::is_auto_driver_version()
        };
        let fallback = if auto {
            let next = match self.release {
                GspFwRelease::V580_178_04 => Some(GspFwRelease::V580_196_07),
                GspFwRelease::V580_196_07 => Some(GspFwRelease::V580_178_04),
                _ => None,
            };
            // Turing and GA100 need bundled Booters for the fallback release.
            next.filter(|&n| !self.tu_falcons() || booters_for(self.fw_family, n).is_some())
        } else {
            None
        };
        let (active_release, fw) = match gsp_image::probe_firmware(
            self.fw_family,
            core::iter::once(self.release).chain(fallback),
            gsp_image::FirmwareRetryPolicy::MissingOnly,
            |name| unsafe { crate::firmware_pack::request_cstr(self.pci, name.as_ptr()) },
        ) {
            Ok(result) => result,
            Err(gsp_image::FirmwareProbeError::NoImage) => {
                self.error(
                    b"gsp firmware: no image of this release for the family\0",
                    0,
                    0,
                    0,
                    0,
                );
                return Err(EOPNOTSUPP);
            }
            Err(gsp_image::FirmwareProbeError::Request(failure)) => {
                let err = failure.errno();
                self.error(b"gsp firmware: request_firmware\0", err as u64, 0, 0, 0);
                return Err(err);
            }
        };
        let (data, size, handle) = (fw.data.as_ptr().cast_const(), fw.size, fw.handle.as_ptr());
        if active_release != self.release {
            if self.fw_family == nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily::Ga10x {
                if let Err(e) = self.booter_rebuild_for_release(active_release) {
                    unsafe { nv_rs_firmware_release(handle) };
                    return Err(e);
                }
            } else {
                self.release = active_release;
            }
        }
        let r = self.gsprm_copy(unsafe { core::slice::from_raw_parts(data, size) });
        if r.is_ok() {
            self.observe_staged(0, handle);
        }
        unsafe { nv_rs_firmware_release(handle) };
        r
    }
    /// 615 (`RmFetchGspRmImages`): `gsp_ga10x.bin` and `ucodes_ga10x.bin`, both required on AD10x. The second goes
    /// to GSP-RM under a radix3 table (`kgspCreateRadix3(pExternalBindata)`, `bindataArgs`).
    #[inline(never)]
    fn gsprm_load_gmc(&mut self) -> Result<(), i32> {
        let (data, size, handle) = self.request_fw_bytes(profile_fw(nv_rs_core::profile::current().firmware.gsp_ga10x)).inspect_err(|&e| {
            self.error(
                b"gmc: gsp firmware: nvidia/<profile release>/gsp_ga10x.bin (error)\0",
                e as u64,
                0,
                0,
                0,
            )
        })?;
        let r = self.gsprm_copy(unsafe { core::slice::from_raw_parts(data, size) });
        if r.is_ok() {
            self.observe_staged(0, handle);
        }
        unsafe { nv_rs_firmware_release(handle) };
        r?;
        let (data, size, handle) = self.request_fw_bytes(profile_fw(nv_rs_core::profile::current().firmware.ucodes_ga10x)).inspect_err(|&e| {
            self.error(
                b"gmc: gsp firmware: nvidia/<profile release>/ucodes_ga10x.bin (error)\0",
                e as u64,
                0,
                0,
                0,
            )
        })?;
        let bytes = unsafe { core::slice::from_raw_parts(data, size) };
        self.ucodes_radix3.free();
        let r = Radix3::alloc(self.pci, bytes).inspect_err(|&e| {
            self.error(
                b"ucodes_ga10x.bin: radix3 (error, bytes)\0",
                e as u64,
                size as u64,
                0,
                0,
            )
        });
        if r.is_ok() {
            self.observe_staged(1, handle);
        }
        unsafe { nv_rs_firmware_release(handle) };
        let radix3 = r?;
        self.ucodes_radix3 = radix3;
        self.ucodes_len = size as u64;
        self.note(
            b"ucodes_ga10x.bin: bytes, pages, table pages, radix3\0",
            self.ucodes_len,
            radix3.pages(),
            radix3.table_pages(),
            radix3.addr(),
        );
        Ok(())
    }

    #[inline(never)]
    fn gsprm_copy(&mut self, file: &[u8]) -> Result<(), i32> {
        let version = if self.gmc {
            nv_rs_core::profile::current().version
        } else {
            self.release.fw_version()
        };
        let elf = GspFirmware::parse(file).map_err(|_| EINVAL)?;
        if !elf.validate_version(version) {
            self.error(
                b"gsp firmware: .fwversion is not the release booted (the driver profile's with ga10x_gsp_rm)\0",
                0,
                0,
                0,
                0,
            );
            return Err(EINVAL);
        }
        let image = elf.fwimage().ok_or(EINVAL)?;
        let profile = self.boot_id.profile().ok_or(EOPNOTSUPP)?;
        let sig = elf.signature_for(&profile, false).ok_or(EINVAL)?;
        self.radix3.free();
        let radix3 = Radix3::alloc(self.pci, image)?;
        self.radix3 = radix3;
        self.image_len = image.len() as u64;
        self.sig_len = fw::align_up(sig.len() as u64, 256);
        self.sig.alloc_into(&mut self.dma, self.sig_len)?;
        self.sig.write(&mut self.dma, 0, sig)?;
        self.note(
            b"gsp_ga10x.bin: .fwimage bytes, pages, table pages, signature bytes\0",
            self.image_len,
            radix3.pages(),
            radix3.table_pages(),
            sig.len() as u64,
        );
        Ok(())
    }
    #[inline(never)]
    fn libos_init(&mut self) -> Result<(), i32> {
        self.libos.alloc_into(&mut self.dma, GSP_PAGE)?;
        // kgspSetupLibosInitArgs: the logs of the LibOS version (`nv_firmware_get_task_log_infos`: LOGINTR is
        // LibOS3 only), then RMARGS
        let names: &[&[u8]] = if self.tu_falcons() {
            &[b"LOGINIT", b"LOGRM"]
        } else {
            &[b"LOGINIT", b"LOGINTR", b"LOGRM"]
        };
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let args = &mut elem[..GSP_PAGE as usize];
        fw::zero(args);
        if self.gmc {
            // _setupLogBufferBaremetal: a zeroed contiguous buffer whose word 1 holds its own address
            let zero_page = unsafe {
                core::slice::from_raw_parts_mut(self.elem.add(GSP_PAGE as usize), GSP_PAGE as usize)
            };
            for (i, (name, size)) in LOGS_GMC.iter().enumerate() {
                self.logs[i].alloc_into(&mut self.dma, *size)?;
                let log_dma = self.logs[i].addr();
                fw::write_libos_arg(args, i, fw::libos_id8(name), log_dma, *size)
                    .map_err(fw_errno)?;
                fw::zero(zero_page);
                for off in (GSP_PAGE..*size).step_by(GSP_PAGE as usize) {
                    self.logs[i].write(&mut self.dma, off, zero_page)?;
                }
                fw::wr64(zero_page, 8, log_dma).map_err(fw_errno)?;
                self.logs[i].write(&mut self.dma, 0, zero_page)?;
            }
        }
        for (i, name) in names.iter().enumerate() {
            if self.gmc {
                break;
            }
            self.logs[i].alloc_into(&mut self.dma, fw::LIBOS_LOG_BYTES)?;
            let log_dma = self.logs[i].addr();
            fw::write_libos_arg(args, i, fw::libos_id8(name), log_dma, fw::LIBOS_LOG_BYTES)
                .map_err(fw_errno)?;
            let ptes = unsafe {
                core::slice::from_raw_parts_mut(
                    self.elem.add(GSP_PAGE as usize),
                    (fw::LIBOS_LOG_BYTES / GSP_PAGE * 8 + 8) as usize,
                )
            };
            fw::zero(ptes);
            fw::write_log_ptes(ptes, log_dma, fw::LIBOS_LOG_BYTES).map_err(fw_errno)?;
            self.logs[i].write(&mut self.dma, 0, ptes)?;
        }
        let shm_bytes = if self.gmc {
            // GspMsgQueuesInit: page table, command queue, status queue in one block
            gsp_gmc::queue_page_table(gsp_gmc::queue::command_queue_bytes(), gsp_gmc::queue::status_queue_bytes()).1
                + gsp_gmc::queue::command_queue_bytes()
                + gsp_gmc::queue::status_queue_bytes()
        } else {
            self.queues = fw::Queues::new(QUEUE_BYTES);
            self.queues.total_bytes()
        };
        self.shm.alloc_into(&mut self.dma, shm_bytes)?;
        if let Ok((cpu, bytes)) = unsafe {
            self.dma
                .shared_cpu_ptr(&self.shm.backing, &self.shm.mapping)
        } {
            self.shm_cpu = cpu;
            self.shm_bytes = bytes;
        }
        self.rmargs.alloc_into(&mut self.dma, GSP_PAGE)?;
        fw::write_libos_arg(
            args,
            if self.gmc {
                LOGS_GMC.len()
            } else {
                names.len()
            },
            fw::libos_id8(b"RMARGS"),
            self.rmargs.addr(),
            GSP_PAGE,
        )
        .map_err(fw_errno)?;
        self.append_oom_report(args, LOGS_GMC.len() + 1)?;
        self.libos.write(&mut self.dma, 0, args)?;
        if self.gmc {
            return self.queues_init_gmc();
        }
        // the PTE array and the command queue header (the first 2 pages of the shared memory)
        let q = self.queues;
        let head = &mut elem[..(q.cmdq + GSP_PAGE) as usize];
        fw::zero(head);
        let shm_dma = self.shm.addr();
        q.write_headers(head, shm_dma).map_err(fw_errno)?;
        self.shm.write(&mut self.dma, 0, head)?;
        let rm = &mut elem[..GSP_PAGE as usize];
        fw::zero(rm);
        q.write_rm_args(rm, shm_dma).map_err(fw_errno)?;
        self.rmargs.write(&mut self.dma, 0, rm)?;
        self.note(
            b"LibOS args, queues (dma, PTEs, entries)\0",
            self.libos.addr(),
            shm_dma,
            q.ptes,
            u64::from(q.count),
        );
        Ok(())
    }

    /// `_kgspAllocOomReportMemDesc` / `kgspSetupLibosInitArgs`, exact 620.85.02.
    /// Keep failures fatal here: this release's Turing RM unconditionally queries
    /// the normal OOMRPT region. A successful boot without the input is not valid.
    /// Other release profiles retain their current input contract until reviewed.
    #[inline(never)]
    fn append_oom_report(&mut self, args: &mut [u8], index: usize) -> Result<(), i32> {
        if !self.gmc
            || !core::ptr::eq(
                nv_rs_core::profile::current(),
                &nv_rs_core::profile::v620_85_02::PROFILE,
            )
        {
            return Ok(());
        }
        self.oom_report
            .alloc_into(&mut self.dma, fw::GSP_OOM_REPORT_BYTES)?;
        // Preserve the argument page while initializing every byte. Publish only
        // after the coherent backing's full fence succeeds. Partial allocations
        // remain owned by self.dma and use the existing checked fini path.
        let zeros = unsafe {
            core::slice::from_raw_parts_mut(self.elem.add(GSP_PAGE as usize), GSP_PAGE as usize)
        };
        fw::zero(zeros);
        for offset in (0..fw::GSP_OOM_REPORT_BYTES).step_by(GSP_PAGE as usize) {
            self.oom_report.write(&mut self.dma, offset, zeros)?;
        }
        self.dma
            .flush_backing(&self.oom_report.backing)
            .map_err(|e| e.0)?;
        fw::write_libos_arg(
            args,
            index,
            fw::libos_id8(b"OOMRPT"),
            self.oom_report.addr(),
            fw::GSP_OOM_REPORT_BYTES,
        )
        .map_err(fw_errno)
    }

    /// 615: `GspMsgQueuesInit` / `_gspMsgQueueInit` (page table, `msgqTxCreate` on the command queue with
    /// `NV_PGSP_QUEUE_HEAD/TAIL(0)`) and `kgspPopulateGspRmInitArgs` (normal boot, stack in DMEM as with the default
    /// registry, `bindataArgs` = the `ucodes_ga10x.bin` radix3 table).
    #[inline(never)]
    fn queues_init_gmc(&mut self) -> Result<(), i32> {
        let (ptes, pt_bytes) = gsp_gmc::queue_page_table(gsp_gmc::queue::command_queue_bytes(), gsp_gmc::queue::status_queue_bytes());
        let shm_dma = self.shm.addr();
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        // portMemSet(pVaKernel, 0, sharedBufSize)
        {
            let zero_page = &mut elem[..GSP_PAGE as usize];
            fw::zero(zero_page);
            for i in 0..u64::from(ptes) {
                self.shm.write(&mut self.dma, i * GSP_PAGE, zero_page)?;
            }
        }
        // memdescGetPhysAddrs(..., RM_PAGE_SIZE stride, pageTableEntryCount): the block is contiguous here
        let pt = &mut elem[..pt_bytes as usize];
        fw::zero(pt);
        for i in 0..u64::from(ptes) {
            fw::wr64(pt, (i * 8) as usize, shm_dma + i * GSP_PAGE).map_err(fw_errno)?;
        }
        self.shm.write(&mut self.dma, 0, pt)?;
        self.mq = msgq_gmc::Msgq::new();
        let shm = self.shm;
        let dma = &mut self.dma;
        // the command queue's header page (msgqTxHeader, the rest zero), stored before `regHead` is reset
        let r = self.mq.tx_create(
            &mut PciRegIo(self.pci, self.tearing_down.then_some(&self.teardown_write_failed)),
            gsp_gmc::queue::command_queue_bytes() as u32,
            gsp_gmc::queue::element_size_min(),
            gsp_gmc::queue::header_align(),
            gsp_gmc::queue::element_align(),
            msgq_gmc::gsp_queue_head(0),
            msgq_gmc::gsp_queue_tail(0),
            |hdr| {
                let head = &mut elem[..GSP_PAGE as usize];
                fw::zero(head);
                head[..msgq_gmc::TX_HEADER_BYTES].copy_from_slice(hdr);
                shm.write(dma, pt_bytes, head).is_ok()
            },
        );
        if r != 0 {
            self.error(b"gmc: msgqTxCreate (result)\0", r as u64, 0, 0, 0);
            return Err(EIO);
        }
        let rm = &mut elem[..GSP_PAGE as usize];
        fw::zero(rm);
        let a = gsp_gmc::RmArgs {
            shared_mem_pa: shm_dma,
            pte_count: ptes,
            page_table_bytes: pt_bytes,
            command_queue_bytes: gsp_gmc::queue::command_queue_bytes(),
            stack_in_dmem: true,
            gpu_instance: 0,
        };
        gsp_gmc::write_rm_args(rm, &a).map_err(fw_errno)?;
        // kgspAllocRmStateMonitorBuffer: 4 KiB, zeroed
        self.rm_state_monitor.alloc_into(&mut self.dma, GSP_PAGE)?;
        {
            let zero_page = unsafe {
                core::slice::from_raw_parts_mut(self.elem.add(GSP_PAGE as usize), GSP_PAGE as usize)
            };
            fw::zero(zero_page);
            self.rm_state_monitor.write(&mut self.dma, 0, zero_page)?;
        }
        fw::wr64(
            rm,
            gsp_gmc::rm_args::rm_state_monitor(),
            self.rm_state_monitor.addr(),
        )
        .map_err(fw_errno)?;
        fw::wr64(rm, gsp_gmc::rm_args::rm_state_monitor() + 8, GSP_PAGE).map_err(fw_errno)?;
        fw::wr64(rm, gsp_gmc::rm_args::bindata(), self.ucodes_radix3.addr()).map_err(fw_errno)?;
        fw::wr64(rm, gsp_gmc::rm_args::bindata() + 8, self.ucodes_len).map_err(fw_errno)?;
        self.rmargs.write(&mut self.dma, 0, rm)?;
        self.note(
            b"gmc: LibOS args, queues (dma, PTEs, msgCount, entryOff)\0",
            self.libos.addr(),
            shm_dma,
            u64::from(self.mq.tx.msg_count),
            u64::from(self.mq.tx.entry_off),
        );
        Ok(())
    }

    // ---- RPC transport (nouveau r535/rpc.c) ----

    #[inline]
    fn shm_rd32(&self, off: u64) -> u32 {
        if !self.shm_cpu.is_null() && (off & 3) == 0 && (off as usize) + 4 <= self.shm_bytes {
            let v = unsafe { ptr::read_volatile(self.shm_cpu.add(off as usize).cast::<u32>()) };
            core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
            return v;
        }
        self.shm.rd32(&self.dma, off)
    }

    #[inline]
    fn shm_wr32(&self, off: u64, val: u32) -> Result<(), i32> {
        if !self.shm_cpu.is_null() && (off & 3) == 0 && (off as usize) + 4 <= self.shm_bytes {
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            unsafe {
                ptr::write_volatile(self.shm_cpu.add(off as usize).cast::<u32>(), val);
            }
            return Ok(());
        }
        self.shm.wr32(&self.dma, off, val)
    }

    #[inline(never)]
    fn shm_copy_fast(dst: *mut u8, src: *const u8, len: usize) {
        let mut i = 0usize;
        while i + 8 <= len {
            unsafe {
                let v = core::hint::black_box(ptr::read_unaligned(src.add(i).cast::<u64>()));
                ptr::write_unaligned(dst.add(i).cast::<u64>(), v);
            }
            i += 8;
        }
        while i < len {
            unsafe {
                let v = core::hint::black_box(ptr::read(src.add(i)));
                ptr::write(dst.add(i), v);
            }
            i += 1;
        }
    }

    fn shm_write(&mut self, off: u64, src: &[u8]) -> Result<(), i32> {
        if !self.shm_cpu.is_null()
            && (off as usize)
                .checked_add(src.len())
                .is_some_and(|end| end <= self.shm_bytes)
        {
            if !src.is_empty() {
                Self::shm_copy_fast(
                    unsafe { self.shm_cpu.add(off as usize) },
                    src.as_ptr(),
                    src.len(),
                );
                core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            }
            return Ok(());
        }
        self.shm.write(&mut self.dma, off, src)
    }

    fn shm_read(&mut self, off: u64, dst: &mut [u8]) -> Result<(), i32> {
        if !self.shm_cpu.is_null()
            && (off as usize)
                .checked_add(dst.len())
                .is_some_and(|end| end <= self.shm_bytes)
        {
            if !dst.is_empty() {
                core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
                Self::shm_copy_fast(
                    dst.as_mut_ptr(),
                    unsafe { self.shm_cpu.add(off as usize) },
                    dst.len(),
                );
            }
            return Ok(());
        }
        self.shm.read(&mut self.dma, off, dst)
    }

    #[inline(never)]
    fn push(&mut self, function: u32, payload: &[u8], rpc_seq: u32) -> Result<(), i32> {
        // This path boots 580 firmware, which only accepts the legacy element header.
        let abi = RPC_ABI;
        if payload.len() > fw::max_rpc_payload(abi) {
            return Err(E2BIG);
        }
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let len = fw::frame_element_abi(elem, function, payload, rpc_seq, self.cmdq_seq, abi)
            .map_err(fw_errno)?;
        let q = self.queues;
        let cnt = q.count;
        let mut wptr = self.shm_rd32(q.cmdq_write_ptr());
        if wptr >= cnt {
            return Err(EIO);
        }
        let (mut off, mut left) = (0usize, len);
        while left > 0 {
            let end = now_ns() + 1_000_000_000;
            let free = loop {
                let rptr = self.shm_rd32(q.cmdq_read_ptr()) % cnt;
                let mut free = rptr + cnt - wptr - 1;
                if free >= cnt {
                    free -= cnt;
                }
                if free >= 1 {
                    break free;
                }
                if now_ns() > end {
                    return Err(ETIMEDOUT);
                }
                sleep_us(10);
            };
            let step = free.min(cnt - wptr);
            let size = left.min(step as usize * GSP_PAGE as usize);
            let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
            self.shm_write(q.cmdq_entry(wptr), &elem[off..off + size])?;
            wptr += (size as u64).div_ceil(GSP_PAGE) as u32;
            if wptr == cnt {
                wptr = 0;
            }
            off += size;
            left -= size;
        }
        self.shm_wr32(q.cmdq_write_ptr(), wptr)?;
        self.cmdq_seq = self.cmdq_seq.wrapping_add(1);
        self.wr(GSP + 0xc00, 0); // NV_PGSP_QUEUE_HEAD(0): the doorbell
        Ok(())
    }

    fn msgq_used(&self) -> u32 {
        let q = self.queues;
        let w = self.shm_rd32(q.msgq_write_ptr()) % q.count;
        let r = self.shm_rd32(q.msgq_read_ptr()) % q.count;
        fw::queue_used_normalized(w, r, q.count)
    }

    #[inline]
    fn msgq_used_from(&self, rptr: u32) -> u32 {
        let q = self.queues;
        let w = self.shm_rd32(q.msgq_write_ptr()) % q.count;
        fw::queue_used_normalized(w, rptr, q.count)
    }

    /// The element and RPC headers of the next message into `head`, read without consuming it, and the read pointer
    /// it is at. `Ok(None)`: none within `timeout_us`.
    #[inline]
    fn msgq_head(&mut self, timeout_us: u64, head: &mut MsgqHead) -> Result<Option<u32>, i32> {
        // The serialized host consumer owns the read cursor. Sample it
        // once per receive; continue to acquire-read producer availability.
        let q = self.queues;
        let rptr = self.shm_rd32(q.msgq_read_ptr()) % q.count;
        if timeout_us == 0 {
            if self.msgq_used_from(rptr) < 1 {
                return Ok(None);
            }
        } else if !poll_sleep(timeout_us, || self.msgq_used_from(rptr) >= 1) {
            return Ok(None);
        }
        self.shm_read(q.msgq_entry(rptr), head)?;
        Ok(Some(rptr))
    }

    /// One message into the element scratch (its RPC header and payload from offset 0). `Ok(None)`: none within
    /// `timeout_us`, or a malformed one was dropped. A message that cannot be dropped either (its element header's
    /// page count is no good) stops the transport: every later RPC fails with ENODEV until the GPU is torn down.
    #[inline(never)]
    fn recv(&mut self, timeout_us: u64) -> Result<Option<fw::RpcReply>, i32> {
        let mut head = [0u8; MSGQ_HEAD_BYTES];
        let Some(rptr) = self.msgq_head(timeout_us, &mut head)? else {
            return Ok(None);
        };
        let q = self.queues;
        let abi = RPC_ABI;
        let hdr = fw::element_header_bytes(abi);
        let rpc = match fw::parse_reply_abi(&head, abi) {
            Ok(r) if (r.length as usize) <= fw::MAX_ELEMENT_BYTES - hdr => r,
            _ => return self.drop_message(rptr, &head),
        };
        // GSP-RM moves its write pointer once the whole element is in place; a message longer than that is no good
        let pages = match fw::element_pages(&head, abi) {
            Ok(p) if (p as usize) * GSP_PAGE as usize >= hdr + rpc.length as usize => p,
            _ => (hdr + rpc.length as usize).div_ceil(GSP_PAGE as usize) as u32,
        };
        if timeout_us == 0 {
            let max_pages = (fw::MAX_ELEMENT_BYTES / GSP_PAGE as usize) as u32;
            if self.msgq_used_from(rptr) < pages {
                if pages == 0 || pages > max_pages || pages >= q.count {
                    return self.drop_message(rptr, &head);
                }
                return Ok(None);
            }
        } else if !poll_sleep(1_000_000, || self.msgq_used_from(rptr) >= pages) {
            return self.drop_message(rptr, &head);
        }
        let len = rpc.length as usize;
        let total = (q.count - rptr) as usize * GSP_PAGE as usize - hdr;
        let first = len.min(total);
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        self.shm_read(q.msgq_entry(rptr) + hdr as u64, &mut elem[..first])?;
        if first < len {
            self.shm_read(q.msgq_entry(0), &mut elem[first..len])?;
        }
        self.shm_wr32(q.msgq_read_ptr(), (rptr + pages) % q.count)?;
        Ok(Some(rpc))
    }

    /// A message whose RPC header is no good (length out of range, or longer than what GSP-RM wrote): skipped by the
    /// page count of its element header when that fits what is in the queue, so the queue keeps moving; otherwise the
    /// transport stops (`running` off), since the read pointer cannot be placed again.
    #[inline(never)]
    fn drop_message(&mut self, rptr: u32, head: &[u8]) -> Result<Option<fw::RpcReply>, i32> {
        let abi = RPC_ABI;
        let q = self.queues;
        let elem_pages = fw::element_pages(head, abi).unwrap_or(0);
        let (length, function) = match fw::parse_reply_abi(head, abi) {
            Ok(r) => (r.length, r.function),
            Err(_) => (0, 0),
        };
        let max_pages = (fw::MAX_ELEMENT_BYTES / GSP_PAGE as usize) as u32;
        if elem_pages == 0 || elem_pages > max_pages || elem_pages > self.msgq_used() {
            self.error(
                b"msgq: bad message, cannot skip it: GSP-RM transport stopped (length, function, pages, rptr)\0",
                u64::from(length),
                u64::from(function),
                u64::from(elem_pages),
                u64::from(rptr),
            );
            self.running = false;
            return Err(ENODEV);
        }
        self.error(
            b"msgq: bad message dropped (length, function, pages, rptr)\0",
            u64::from(length),
            u64::from(function),
            u64::from(elem_pages),
            u64::from(rptr),
        );
        self.shm_wr32(q.msgq_read_ptr(), (rptr + elem_pages) % q.count)?;
        Ok(None)
    }

    fn mark_stale(&mut self, function: u32, seq: u32) {
        self.stale[self.stale_next % self.stale.len()] = (function, seq);
        self.stale_next = self.stale_next.wrapping_add(1);
    }

    fn take_stale(&mut self, function: u32, seq: u32) -> bool {
        for s in self.stale.iter_mut() {
            if s.0 == function && s.0 != 0 && s.1 == seq {
                *s = (0, 0);
                return true;
            }
        }
        false
    }

    /// Waits for the reply to `function` (sequence `seq`), handling the events GSP-RM sends meanwhile. Replies left
    /// by requests that timed out or were sent without waiting are recognized by their sequence and dropped.
    #[inline(never)]
    fn wait(
        &mut self,
        function: u32,
        seq: u32,
        rx: &mut [u8],
        timeout_ms: u64,
    ) -> Result<(u32, usize), i32> {
        let end = now_ns() + timeout_ms * 1_000_000;
        loop {
            let left = end.saturating_sub(now_ns()) / 1000;
            if left == 0 {
                // which side stalled: GSP-RM not consuming commands, or replies not arriving
                let q = self.queues;
                let cmd_r = u64::from(self.shm_rd32(q.cmdq_read_ptr()));
                let cmd_w = u64::from(self.shm_rd32(q.cmdq_write_ptr()));
                let msg_r = u64::from(self.shm_rd32(q.msgq_read_ptr()));
                let msg_w = u64::from(self.shm_rd32(q.msgq_write_ptr()));
                self.error(
                    b"rpc timeout (fn, seq, cmdq r|w, msgq r|w)\0",
                    u64::from(function),
                    u64::from(seq),
                    (cmd_r << 32) | cmd_w,
                    (msg_r << 32) | msg_w,
                );
                self.dump(b"rpc timeout regs\0");
                self.mark_stale(function, seq);
                return Err(ETIMEDOUT);
            }
            // whatever ends the wait early, the request stays known: its reply, if it still comes, is dropped
            match self.posted_room_for_read(function, seq, left) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(e) => {
                    self.mark_stale(function, seq);
                    return Err(e);
                }
            }
            let m = match self.recv(left) {
                Ok(Some(m)) => m,
                Ok(None) => continue,
                Err(e) => {
                    self.mark_stale(function, seq);
                    return Err(e);
                }
            };
            let n = m.payload_len();
            if m.function == function {
                let event = function >= 0x1000;
                // a reply with another sequence answers another request (one given up on, or sent without
                // waiting): never this one's
                if !event && m.sequence != seq {
                    let known = self.take_stale(m.function, m.sequence);
                    if !known && self.seq_mismatch < 4 {
                        self.seq_mismatch += 1;
                        self.note(
                            b"rpc: reply to another request dropped (function, got, sent)\0",
                            u64::from(function),
                            u64::from(m.sequence),
                            u64::from(seq),
                            0,
                        );
                    }
                    continue;
                }
                let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
                let c = n.min(rx.len());
                fw::copy(
                    &mut rx[..c],
                    &elem[fw::RPC_HEADER_BYTES..fw::RPC_HEADER_BYTES + c],
                );
                return Ok((m.result, n));
            }
            if self.take_stale(m.function, m.sequence) {
                // a reply to a request sent without waiting (GSP_SET_SYSTEM_INFO, SET_REGISTRY) or given up on:
                // dropped, but an error in it is worth seeing
                if m.result != 0 {
                    self.error(
                        b"rpc: dropped reply carried an error (function, result, private, seq)\0",
                        u64::from(m.function),
                        u64::from(m.result),
                        u64::from(m.result_private),
                        u64::from(m.sequence),
                    );
                }
                continue;
            }
            if let Err(e) = self.event(&m) {
                self.mark_stale(function, seq);
                return Err(e);
            }
        }
    }
}

impl fw::LargeRpcIo for Ga10xGsp {
    fn take_seq(&mut self) -> u32 {
        let s = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        s
    }

    fn push_record(
        &mut self,
        function: u32,
        payload: &[u8],
        seq: u32,
    ) -> core::result::Result<(), i32> {
        Ga10xGsp::push(self, function, payload, seq)
    }

    fn wait_record(
        &mut self,
        function: u32,
        seq: u32,
        rx: &mut [u8],
    ) -> core::result::Result<(u32, usize), i32> {
        Ga10xGsp::wait(self, function, seq, rx, RPC_TIMEOUT_MS)
    }

    fn mark_stale_record(&mut self, function: u32, seq: u32) {
        Ga10xGsp::mark_stale(self, function, seq);
    }

    fn note_early_end(&mut self, function: u32, joined: usize, tx_len: usize) {
        self.error(
            b"rpc: large reply ended early (fn, len, tx_len)\0",
            u64::from(function),
            joined as u64,
            tx_len as u64,
            0,
        );
    }
}

/// [`fw::LargeRpcIo`] adapter for GMCAPI-generation RM RPCs (`CONTINUATION_RECORD` `0x47`).
struct GmcLargeRpcIo<'a> {
    gsp: &'a mut Ga10xGsp,
    max: usize,
    /// Shared reply deadline across all fragments of one logical large RPC.
    end: u64,
    /// Set if `push_gmc_record` failed ambiguously (after `msgqTxSubmitBuffers`), even on record 0.
    published_on_err: bool,
}

impl fw::LargeRpcIo for GmcLargeRpcIo<'_> {
    fn take_seq(&mut self) -> u32 {
        let s = self.gsp.rpc_seq;
        self.gsp.rpc_seq = self.gsp.rpc_seq.wrapping_add(1);
        s
    }

    fn push_record(
        &mut self,
        function: u32,
        payload: &[u8],
        seq: u32,
    ) -> core::result::Result<(), i32> {
        self.gsp
            .push_gmc_record(function, payload, seq, self.max, Some(self.end))
            .map_err(|(e, published)| {
                if published {
                    self.published_on_err = true;
                }
                e
            })
    }

    fn wait_record(
        &mut self,
        function: u32,
        seq: u32,
        rx: &mut [u8],
    ) -> core::result::Result<(u32, usize), i32> {
        self.gsp
            .wait_gmc_record(function, seq, rx, self.max, self.end)
    }

    fn mark_stale_record(&mut self, function: u32, seq: u32) {
        self.gsp.mark_stale(function, seq);
    }

    fn note_early_end(&mut self, function: u32, joined: usize, tx_len: usize) {
        self.gsp.error(
            b"gmc: large rpc reply ended early (fn, len, tx_len)\0",
            u64::from(function),
            joined as u64,
            tx_len as u64,
            0,
        );
    }
}

impl Ga10xGsp {
    #[inline(never)]
    fn event(&mut self, m: &fw::RpcReply) -> Result<(), i32> {
        let n = m.payload_len();
        let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
        let p = &elem[fw::RPC_HEADER_BYTES..fw::RPC_HEADER_BYTES + n];
        match m.function {
            function::EVENT_RUN_CPU_SEQUENCER => {
                if let Err(e) = self.run_sequencer(n) {
                    self.error(b"sequencer failed\0", e as u64, 0, 0, 0);
                }
            }
            function::EVENT_OS_ERROR_LOG => {
                // rpc_os_error_log_v17_00: exceptType, prevXid, runlistId, chid, errString
                if let Some(e) = gsp_xid::OsErrorLog::parse(p) {
                    self.os_error_log(&e);
                }
            }
            function::EVENT_RC_TRIGGERED => {
                // rpc_rc_triggered_v17_02: engine, chid, gfid, exceptLevel, exceptType, scope, ..., mmuFaultAddrLo / Hi
                if let Some(rc) = gsp_xid::RcTriggered::parse(p).filter(|_| n >= 0x2c) {
                    self.error(
                        b"GSP-RM: RC triggered (engine, chid, type, fault address)\0",
                        u64::from(rc.engine),
                        u64::from(rc.chid),
                        u64::from(rc.xid),
                        rc.fault_va,
                    );
                    if self.xid.push_rc_triggered(&rc) {
                        self.xids_later();
                    }
                    if rc.chid != 0 && rc.chid == self.scrub_watch_chid {
                        self.scrub_rc = true;
                    }
                }
            }
            function::EVENT_MMU_FAULT_QUEUED => {
                self.error(b"GSP-RM: MMU fault queued\0", 0, 0, 0, 0)
            }
            function::EVENT_POST_EVENT => {
                // Exact `rpc_post_event_v17_00` (`_kgspRpcDrainEvents` 0x21c760, 580.178.04):
                // +0x00 hClient, +0x04 hEvent, +0x08 notifyIndex, +0x0c data,
                // +0x10 info16 (u16), +0x14 status, +0x18 eventDataSize,
                // +0x1c bNotifyList (u8), +0x1d eventData[].
                if n >= 0x1d {
                    let notify_index = fw::rd32(p, 0x08).unwrap_or(0);
                    let mut plug_mask = 0u32;
                    let mut unplug_mask = 0u32;
                    if n >= 0x1d + 8 {
                        plug_mask = fw::rd32(p, 0x1d).unwrap_or(0);
                        unplug_mask = fw::rd32(p, 0x21).unwrap_or(0);
                    }
                    let ev = PostedEvent {
                        client: fw::rd32(p, 0x00).unwrap_or(0),
                        event: fw::rd32(p, 0x04).unwrap_or(0),
                        notify_index,
                        data: fw::rd32(p, 0x0c).unwrap_or(0),
                        info16: fw::rd16(p, 0x10).unwrap_or(0),
                        status: fw::rd32(p, 0x14).unwrap_or(0),
                        notify_list: p[0x1c] != 0,
                        plug_mask,
                        unplug_mask,
                    };
                    if !self.push_posted_event(ev) {
                        self.error(
                            b"msgq: posted_events FIFO full and its overflow not grown: post lost (client, event, notify_index, overflow)\0",
                            u64::from(ev.client),
                            u64::from(ev.event),
                            u64::from(ev.notify_index),
                            (self.posted_spill.0.len() - self.posted_spill_head) as u64,
                        );
                    }
                    unsafe { nv_rs_rmapi_engine_events_later() };
                }
            }
            function::EVENT_GSP_LOCKDOWN_NOTICE => {
                if n >= 4 {
                    self.in_lockdown = fw::rd32(p, 0).unwrap_or(0) != 0;
                    self.note(
                        b"GSP-RM: lockdown notice (lockdown)\0",
                        u64::from(self.in_lockdown),
                        0,
                        0,
                        0,
                    );
                }
            }
            function::EVENT_GSP_POST_NOCAT_RECORD | function::EVENT_UCODE_LIBOS_PRINT => {
                self.note(b"boot msg (function, length, w0, w1)\0", u64::from(m.function), n as u64,
                    u64::from(fw::rd32(p, 0).unwrap_or(0)), u64::from(fw::rd32(p, 4).unwrap_or(0)));
            }
            function::EVENT_PERF_BRIDGELESS_INFO_UPDATE
            | function::GSP_SET_SYSTEM_INFO
            | function::SET_REGISTRY => {}
            f => self.note(
                b"msg ignored (function, length, result)\0",
                u64::from(f),
                n as u64,
                u64::from(m.result),
                0,
            ),
        }
        Ok(())
    }

    /// Queues an `EVENT_OS_ERROR_LOG` for its `NVRM: Xid` line. A log that gets no such line keeps GSP-RM's text in a
    /// `ga10x:` line, which Xid parsers do not count: the log of an RC whose fallback line already printed (that line
    /// has none of the text), and a log a full ring drops.
    fn os_error_log(&mut self, e: &gsp_xid::OsErrorLog<'_>) {
        self.last_os_error = e.xid;
        let (what, b): (&[u8], u32) = match self.xid.push_os_error_log(e) {
            gsp_xid::LogPush::Queued => {
                self.xids_later();
                return;
            }
            gsp_xid::LogPush::RcPrinted if e.text.is_empty() && e.prev_xid == 0 => return,
            gsp_xid::LogPush::RcPrinted => (
                b"GSP-RM error log of a printed Xid: Xid, previous Xid, chid\0",
                e.prev_xid,
            ),
            // a full ring holds one rate-limit burst (`gsp_xid::RING`): the limit would suppress this line
            gsp_xid::LogPush::Full => (b"GSP-RM error log: Xid, runlist, chid\0", e.runlist),
        };
        unsafe {
            nv_rs_ga10x_text(
                self.pci,
                what.as_ptr(),
                e.xid,
                b,
                e.chid,
                e.text.as_ptr(),
                e.text.len() as u32,
            )
        };
    }

    /// A queued Xid is printed by the deferred event retry (`nv_rs_gpu_events_retry`) even when an RPC wait read it
    /// from MSGQ, with or without the GPU's event IRQs (`ga10x_events=0`). Called again once the GPU is published, for
    /// the Xids its boot queued while the retry skipped it. The reports are already decoded, so the retry prints them
    /// whether or not the transport still runs (a failed optional control can stop it without failing the boot).
    pub(crate) fn xids_later(&self) {
        if self.xid.front().is_some() {
            unsafe { nv_rs_rmapi_engine_events_later() };
        }
    }

    /// Prints the stock `NVRM: Xid` line of each queued Xid (`krcReportXid_IMPL`), rate-limited per GPU
    /// ([`gsp_xid::XidQueue::admit`]). `owner_process` gives the process that allocated a report's channel, with the
    /// name captured then; the line names it only when both its pid and its name were captured.
    ///
    /// Without `drain`, an empty error log still waiting for its RC ([`gsp_xid::XidQueue::hold_front`]) ends the
    /// pass, keeping the lines in order, and a later pass is scheduled for it. `drain` (teardown) prints every report.
    pub(crate) fn log_xids(
        &mut self,
        gpu: u32,
        drain: bool,
        owner_process: impl Fn(&gsp_xid::XidReport) -> Option<gsp_xid::ChannelProcess>,
    ) {
        while self.xid.front().is_some() {
            if !drain && self.xid.hold_front(now_ns()) {
                unsafe { nv_rs_rmapi_engine_events_later() };
                break;
            }
            let (print, missed) = self.xid.admit(now_ns());
            if missed != 0 {
                self.error(
                    b"GSP-RM: Xid lines suppressed by the per-GPU rate limit (count)\0",
                    u64::from(missed),
                    0,
                    0,
                    0,
                );
            }
            if print {
                let process = self.xid.front().and_then(&owner_process);
                let owner = process.as_ref().and_then(gsp_xid::ChannelProcess::owner);
                if let Some(line) = self.xid.format_front(gpu, owner) {
                    xid_line(line);
                }
            }
            self.xid.pop();
        }
    }

    /// Queues `ev` behind every queued record. `false` only when the ring is full, no queued record is identical
    /// and the overflow could not grow: the post is lost. A reader that goes on past a full ring checks
    /// [`Self::posted_room_for_read`] (615: [`Self::posted_room_for_gmc_read`]) before it takes a record, so it never
    /// gets here without a free slot.
    fn push_posted_event(&mut self, ev: PostedEvent) -> bool {
        if self.push_posted_ring(ev) {
            return true;
        }
        // Full (can only happen while an RPC `wait()` must keep reading MSGQ to reach its reply). The read pointer
        // has already moved past this record, and stock handles each post as it reads it (`_kgspRpcDrainEvents`),
        // so a distinct one is never dropped: an identical queued record absorbs it, else it goes to the overflow.
        let (wrapped, from_head) = self
            .posted_events
            .split_at_mut(usize::from(self.posted_head));
        let spilled = &mut self.posted_spill.0.as_mut_slice()[self.posted_spill_head..];
        for cur in from_head.iter_mut().chain(wrapped).chain(spilled) {
            if cur.client == ev.client
                && cur.event == ev.event
                && cur.notify_index == ev.notify_index
                && cur.data == ev.data
                && cur.info16 == ev.info16
                && cur.status == ev.status
                && cur.notify_list == ev.notify_list
            {
                cur.plug_mask |= ev.plug_mask;
                cur.unplug_mask |= ev.unplug_mask;
                return true;
            }
        }
        self.reserve_spill_slot() && self.posted_spill.0.push(ev).is_some()
    }

    /// A free overflow slot for one more record. When the allocation is full, the records already taken are dropped
    /// from its front first (the others keep their order), so it grows with the records not yet taken, not with all
    /// those that passed through it while the event pass took only some of them each time. `false` when every slot
    /// holds such a record and the allocation cannot grow.
    fn reserve_spill_slot(&mut self) -> bool {
        if self.posted_spill.0.len() == self.posted_spill.0.cap() && self.posted_spill_head > 0 {
            self.retain_spilled(|_| true);
        }
        self.posted_spill.0.reserve_one()
    }

    /// Keeps the overflow records not yet taken that `keep` accepts, in order, from the overflow's front.
    fn retain_spilled(&mut self, mut keep: impl FnMut(&PostedEvent) -> bool) {
        let taken = self.posted_spill_head;
        let mut idx = 0usize;
        self.posted_spill.0.retain(|ev| {
            idx += 1;
            idx > taken && keep(ev)
        });
        self.posted_spill_head = 0;
    }

    /// Room for one more `EVENT_POST_EVENT` record: a free ring slot, or else a free overflow slot.
    fn posted_room(&mut self) -> bool {
        usize::from(self.posted_count) < POSTED_EVENT_RING || self.reserve_spill_slot()
    }

    /// Before a reader that goes on past a full ring (an RPC wait for `function` / `seq` reaching its reply) takes the
    /// next message off GSP-RM's queue, waiting up to `timeout_us` for one: `Ok(true)` to read it, `Ok(false)` when
    /// none came. An `EVENT_POST_EVENT` read needs a free overflow slot, and the queue's read pointer moves past a
    /// message when it is read. Without one, the next message is looked at in place: any other message (the reply
    /// itself) is read, but a post (`ENOMEM`) is left in the queue for the event pass, which reads only while the
    /// ring has room, and the reader ends as when an event it handles fails: the post is delivered later, not read
    /// and lost with whatever waits for it (an OS event, a kernel callback).
    #[inline(never)]
    fn posted_room_for_read(&mut self, function: u32, seq: u32, timeout_us: u64) -> Result<bool, i32> {
        if self.posted_room() {
            return Ok(true);
        }
        let mut head = [0u8; MSGQ_HEAD_BYTES];
        if self.msgq_head(timeout_us, &mut head)?.is_none() {
            return Ok(false);
        }
        // a header that does not parse is no post: `recv` drops the message
        if fw::parse_reply_abi(&head, RPC_ABI).is_ok_and(|r| r.function == function::EVENT_POST_EVENT) {
            return Err(self.no_posted_room(function, seq));
        }
        Ok(true)
    }

    /// [`Self::posted_room_for_read`] on the 615 status queue, for an awaited `expected` / `seq`: `Ok(None)` to read
    /// the head record, `Ok(Some(_))` when there is none to read (an empty queue, a head not yet published whole;
    /// nothing consumed, as `recv_gmc` leaves them). Without room for a post, the head record is looked at in place
    /// and read unless it is an RM RPC `EVENT_POST_EVENT` (`ENOMEM`). A stale head (`MCTP_MAGIC_SEEN`) also ends the
    /// read with `ENOMEM`: the receive would retire it and read the record behind it, not looked at here.
    #[inline(never)]
    fn posted_room_for_gmc_read(&mut self, expected: u32, seq: u32) -> Result<Option<GmcRx>, i32> {
        if self.posted_room() {
            return Ok(None);
        }
        let (cmd, stat) = Self::stat_queue_offset_gmc();
        let mut mem = ShmMem {
            dma: &mut self.dma,
            shm: self.shm,
            cmd,
            stat,
        };
        let mut regs = PciRegIo(self.pci, self.tearing_down.then_some(&self.teardown_write_failed));
        // the MCTP/NVDM header and the RM RPC header up to its sequence (`classify_status_record`)
        let mut head = [0u8; ELEM_PAYLOAD + 28];
        let post = match msgq_gmc::peek_status(&mut self.mq, &mut regs, &mut mem) {
            Ok(msgq_gmc::StatusPeek::Empty) => return Ok(Some(GmcRx::Empty)),
            Ok(msgq_gmc::StatusPeek::Incomplete) => return Ok(Some(GmcRx::Incomplete)),
            Ok(msgq_gmc::StatusPeek::Stale(_)) => true,
            Ok(msgq_gmc::StatusPeek::Ready) => {
                let off = self.mq.rx_read_buffer(&mut regs, 0).ok_or(EIO)?;
                if !msgq_gmc::QueueMem::read_status(&mut mem, off, &mut head) {
                    return Err(EIO);
                }
                // MCTP_MSG_HEADER_NVDM_TYPE 31:24
                let nvdm_type = (fw::rd32(&head, 12).unwrap_or(0) >> 24) as u8;
                matches!(
                    gsp_gmc::classify_status_record(nvdm_type, status_payload(&head), expected, seq),
                    gsp_gmc::StatusRecord::RpcEvent { function: function::EVENT_POST_EVENT, .. }
                )
            }
            Err(_) => return Err(EIO),
        };
        if post {
            return Err(self.no_posted_room(expected, seq));
        }
        Ok(None)
    }

    /// A reader past a full ring stops before a post it has no room for: logged, `ENOMEM`.
    #[cold]
    fn no_posted_room(&mut self, function: u32, seq: u32) -> i32 {
        self.error(
            b"msgq: posted_events FIFO full and its overflow not grown: wait ended before a post (function, seq, overflow)\0",
            u64::from(function),
            u64::from(seq),
            (self.posted_spill.0.len() - self.posted_spill_head) as u64,
            0,
        );
        ENOMEM
    }

    /// Appends `ev` at the ring's tail; `false` when the ring is full.
    fn push_posted_ring(&mut self, ev: PostedEvent) -> bool {
        let cap = POSTED_EVENT_RING;
        if usize::from(self.posted_count) >= cap {
            return false;
        }
        let tail = (usize::from(self.posted_head) + usize::from(self.posted_count)) % cap;
        self.posted_events[tail] = ev;
        self.posted_count += 1;
        true
    }

    /// Takes the oldest overflow record, if any.
    fn pop_spilled(&mut self) -> Option<PostedEvent> {
        let ev = *self.posted_spill.0.as_slice().get(self.posted_spill_head)?;
        self.posted_spill_head += 1;
        if self.posted_spill_head == self.posted_spill.0.len() {
            // all taken: the allocation stays for the next burst
            self.posted_spill.0.clear_len();
            self.posted_spill_head = 0;
        }
        Some(ev)
    }

    /// True if any decoded `EVENT_POST_EVENT` records are queued in `posted_events`.
    pub(crate) fn has_posted_events(&self) -> bool {
        self.posted_count > 0
    }

    /// True if the GSP-RM message queue currently has unread pages. On the 615 path the status queue is the
    /// MCTP/NVDM one (`self.mq`); the 580 queue layout (`self.queues`) is never set up there.
    pub(crate) fn has_pending_msgq(&self) -> bool {
        if !self.running {
            return false;
        }
        if self.gmc {
            return self.mq.rx_maybe_available(&mut PciRegIo(self.pci, self.tearing_down.then_some(&self.teardown_write_failed)));
        }
        self.msgq_used() >= 1
    }

    /// Pops the next queued `EVENT_POST_EVENT` (`0x1003`) record, if any.
    pub(crate) fn take_posted_event(&mut self) -> Option<PostedEvent> {
        if self.posted_count == 0 {
            return None;
        }
        let cap = POSTED_EVENT_RING;
        let ev = self.posted_events[usize::from(self.posted_head)];
        self.posted_head = ((usize::from(self.posted_head) + 1) % cap) as u16;
        self.posted_count -= 1;
        // the oldest overflow record takes the freed slot, so the ring stays ahead of the overflow
        if let Some(next) = self.pop_spilled() {
            self.push_posted_ring(next);
        }
        if self.has_pending_msgq() && (self.posted_count as usize) < cap {
            unsafe { nv_rs_rmapi_engine_events_later() };
        }
        Some(ev)
    }

    /// Drops the queued `EVENT_POST_EVENT` records of `client` (with `Some(event)`, only those for its event `event`)
    /// and keeps the rest in order. Called once GSP-RM confirmed the free: records it posted before the free (read by
    /// that free's own `wait()` at the latest) would otherwise wait here for the next drain and wake whatever the
    /// client allocates next under the same handle. Stock resolves each record by handle as it reads it
    /// (`_kgspRpcPostEvent`), so none outlives the object. Returns the number dropped.
    pub(crate) fn purge_posted_events(&mut self, client: u32, event: Option<u32>) -> usize {
        let cap = POSTED_EVENT_RING;
        let head = usize::from(self.posted_head);
        let count = usize::from(self.posted_count);
        let purged = |ev: &PostedEvent| ev.client == client && event.is_none_or(|h| ev.event == h);
        let mut kept = 0usize;
        for off in 0..count {
            let ev = self.posted_events[(head + off) % cap];
            if purged(&ev) {
                continue;
            }
            self.posted_events[(head + kept) % cap] = ev;
            kept += 1;
        }
        self.posted_count = kept as u16;
        // the overflow likewise (and without the records already taken), then it tops the ring up in order
        let spilled = self.posted_spill.0.len() - self.posted_spill_head;
        self.retain_spilled(|ev| !purged(ev));
        let dropped = count - kept + spilled - self.posted_spill.0.len();
        while usize::from(self.posted_count) < cap {
            let Some(ev) = self.pop_spilled() else {
                break;
            };
            self.push_posted_ring(ev);
        }
        dropped
    }

    /// Non-blocking drain of unsolicited async events in GSP-RM's message queue
    /// (called under `nv_rs_rmapi_lock` when the GSP stall interrupt fires).
    /// Stops before `posted_events` fills so distinct completions are never dropped.
    /// Returns the number of events processed.
    #[inline(never)]
    pub(crate) fn drain_events(&mut self) -> usize {
        if !self.running {
            return 0;
        }
        if self.gmc {
            return self.drain_events_gmc();
        }
        let mut drained = 0usize;
        while drained < 64
            && (self.posted_count as usize) < POSTED_EVENT_RING
            && self.msgq_used() >= 1
        {
            let m = match self.recv(0) {
                Ok(Some(m)) => m,
                Ok(None) | Err(_) => break,
            };
            if self.take_stale(m.function, m.sequence) {
                continue;
            }
            if m.function >= 0x1000 {
                let _ = self.event(&m);
                drained += 1;
            }
        }
        if self.running && self.msgq_used() >= 1 {
            unsafe { nv_rs_rmapi_engine_events_later() };
        }
        drained
    }

    /// 615: [`Self::drain_events`] over the MCTP/NVDM status queue, one record at a time as `drain_gmc` takes them
    /// (`_kgspRpcDrainOneEvent` with no awaited function). No RPC is outstanding here (both run under
    /// `nv_rs_rmapi_lock`), so a record is an RM RPC event, a GMCAPI request, or a reply that came after its wait.
    #[inline(never)]
    fn drain_events_gmc(&mut self) -> usize {
        use gsp_gmc::StatusRecord;
        let mut drained = 0usize;
        let mut records = 0usize;
        while records < 64 && (self.posted_count as usize) < POSTED_EVENT_RING {
            records += 1;
            let t = match self.recv_gmc() {
                Ok(GmcRx::Record(t)) => t,
                Ok(GmcRx::Empty | GmcRx::Incomplete) | Err(_) => break,
            };
            let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
            match gsp_gmc::classify_status_record(t, status_payload(elem), 0, u32::MAX) {
                StatusRecord::RpcEvent { function, .. } => {
                    if self.rpc_event_gmc(function).is_err() {
                        break;
                    }
                    if function >= 0x1000 {
                        drained += 1;
                    }
                }
                StatusRecord::GmcEvent { command, size } => {
                    if self.gmc_event_gmc(command, size).is_err() {
                        break; // the transport was taken out of service
                    }
                    drained += 1;
                }
                StatusRecord::OversizedGmcEvent { command, size } => {
                    if self.oversized_gmc_event(command, size).is_err() {
                        break; // the transport was taken out of service
                    }
                }
                StatusRecord::Awaited | StatusRecord::Ignored => {}
            }
        }
        // a record that cannot be read is retried by a few deferred passes, not every millisecond for ever
        if self.has_pending_msgq() && self.gmc_rx_stalls < GMC_RX_STALL_RETRIES {
            unsafe { nv_rs_rmapi_engine_events_later() };
        }
        drained
    }

    /// One RPC: the request, then its reply (`(rpc_result, reply payload bytes)`; up to `rx.len()` copied).
    #[inline(never)]
    pub fn rpc(&mut self, function: u32, tx: &[u8], rx: &mut [u8]) -> Result<(u32, usize), i32> {
        if !self.running {
            return Err(ENODEV);
        }
        if self.gmc {
            // the 580 framing only; 615 callers use rpc_inplace
            return Err(EOPNOTSUPP);
        }
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        self.push(function, tx, seq)?;
        self.wait(function, seq, rx, RPC_TIMEOUT_MS)
    }

    /// One RPC with the request in `buf[..tx_len]`; the reply payload replaces it (`(rpc_result, reply bytes)`).
    #[allow(dead_code)]
    #[inline(never)]
    pub fn rpc_inplace(
        &mut self,
        function: u32,
        buf: &mut [u8],
        tx_len: usize,
    ) -> Result<(u32, usize), i32> {
        self.rpc_inplace_staged(function, buf, tx_len)
            .map_err(|(e, _)| e)
    }

    /// One RPC with the request in `buf[..tx_len]`, carrying `Err((errno, published))` so callers
    /// distinguish pre-publication rejections (e.g. transport already stopped) from post-publication
    /// receive/reply failures (including `ENODEV` if a malformed reply stops the transport).
    #[inline(never)]
    pub fn rpc_inplace_staged(
        &mut self,
        function: u32,
        buf: &mut [u8],
        tx_len: usize,
    ) -> Result<(u32, usize), (i32, bool)> {
        if !self.running {
            return Err((ENODEV, false));
        }
        let tx_len = tx_len.min(buf.len());
        if self.gmc {
            return self.rpc_gmc(function, buf, tx_len);
        }
        if tx_len > fw::max_rpc_payload(RPC_ABI) {
            return self.rpc_large(function, buf, tx_len);
        }
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        self.push(function, &buf[..tx_len], seq)
            .map_err(|e| (e, false))?;
        self.wait(function, seq, buf, RPC_TIMEOUT_MS)
            .map_err(|e| (e, true))
    }

    /// A request longer than one element, sent as stock rpc.c `_issueRpcLarge` sends it: the first record
    /// carries `function`, the rest are `CONTINUATION_RECORD`s, and each record takes its own sequence.
    #[inline(never)]
    fn rpc_large(
        &mut self,
        function: u32,
        buf: &mut [u8],
        tx_len: usize,
    ) -> Result<(u32, usize), (i32, bool)> {
        let buf_len = buf.len();
        fw::rpc_large(self, function, buf, tx_len, RPC_ABI).map_err(|e| match e {
            fw::LargeRpcErr::TooLarge => (E2BIG, false),
            fw::LargeRpcErr::Push(e, pushed) => (e, pushed),
            fw::LargeRpcErr::Wait(e) => (e, true),
            fw::LargeRpcErr::Overflow(len) => {
                self.error(
                    b"rpc: large reply does not fit the buffer (fn, len, buf)\0",
                    u64::from(function),
                    len as u64,
                    buf_len as u64,
                    0,
                );
                (EIO, true)
            }
        })
    }

    /// Stages and sends one RM RPC record over the MCTP/NVDM command queue (`_kgspRpcSendMessage` with
    /// `NVDM_TYPE_RM_RPC`). The message buffer is zeroed before the header is written (`rpcWriteCommonHeader`
    /// for record 0; zeroed `rpc_message_header_v` for `CONTINUATION_RECORD` per `rpc.c` `_issueRpcLarge`),
    /// so the tail of the last queue element is zero.
    ///
    /// Returns `Err((errno, published))`: `ETIMEDOUT`, `E2BIG`, and `EFAULT` return before
    /// `msgqTxSubmitBuffers`, so nothing was published; any other error is ambiguous and counted as published
    /// (with `(function, seq)` marked stale).
    #[inline(never)]
    fn push_gmc_record(
        &mut self,
        function: u32,
        payload: &[u8],
        seq: u32,
        max: usize,
        deadline: Option<u64>,
    ) -> Result<(), (i32, bool)> {
        use nv_rs_core::gpu::gsp_rpc::{func, RpcHeader, NVDM_TYPE_RM_RPC, RPC_HEADER_BYTES};
        if payload.len() + RPC_HEADER_BYTES > max {
            return Err((E2BIG, false));
        }
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let msg = &mut elem[ELEM_PAYLOAD..ELEM_PAYLOAD + max];
        // Only zero the unused tail of the final 4 KiB queue element (`send_command` copies
        // whole `ELEMENT_SIZE_MIN` slices up to `padded`).
        let total = ELEM_PAYLOAD + RPC_HEADER_BYTES + payload.len();
        let elem_min = msgq_gmc::ELEMENT_SIZE_MIN as usize;
        let padded = total.div_ceil(elem_min) * elem_min;
        let tail_end = (padded - ELEM_PAYLOAD).min(max);
        if RPC_HEADER_BYTES + payload.len() < tail_end {
            fw::zero(&mut msg[RPC_HEADER_BYTES + payload.len()..tail_end]);
        }
        let hdr = if function == func::CONTINUATION_RECORD {
            RpcHeader::continuation(payload.len() as u32, seq)
        } else {
            RpcHeader::request(function, payload.len() as u32, seq, 0)
        };
        hdr.encode(msg).map_err(|_| (EINVAL, false))?;
        fw::copy(
            &mut msg[RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload.len()],
            payload,
        );
        // the write pointer moves only after a successful BAR0 head write in msgqTxSubmitBuffers:
        // no room or expired deadline before it (ETIMEDOUT), a record too long (E2BIG), a failed
        // queue copy (EFAULT), or a refused head write before writel (ENODEV) published nothing;
        // any other failure is counted as published (ambiguous)
        self.send_gmc_until(
            NVDM_TYPE_RM_RPC,
            (RPC_HEADER_BYTES + payload.len()) as u32,
            deadline,
        )
        .map_err(|e| {
            let published = e != ETIMEDOUT && e != E2BIG && e != EFAULT && e != ENODEV;
            if published {
                self.mark_stale(function, seq);
            }
            (e, published)
        })
    }

    /// Waits for one RM RPC reply record `(function, seq)` over the MCTP/NVDM status queue
    /// (`_kgspRpcRecvPoll`) until `end`, copying up to `rx.len()` payload bytes into `rx` and
    /// returning `(rpc_result, payload_bytes)`. Marks `(function, seq)` stale if the wait aborts
    /// before the reply arrives so any late reply is dropped by [`Self::rpc_event_gmc`].
    #[inline(never)]
    fn wait_gmc_record(
        &mut self,
        function: u32,
        seq: u32,
        rx: &mut [u8],
        max: usize,
        end: u64,
    ) -> Result<(u32, usize), i32> {
        use nv_rs_core::gpu::gsp_rpc::RPC_HEADER_BYTES;
        // Spin-poll briefly (`kgspRecvPoll_IMPL` spins with `osSpinLoop()`) for up to 200 us
        // normally, or 50 us when `nv_rs_rmapi_lock` is contended, then fall back to `sleep_us(20)`
        // so waiters sleep instead of burning cores in `osq_lock` / `mutex_spin_on_owner`.
        let start = now_ns();
        loop {
            match self.drain_gmc(function, seq, end, &mut DrainOut::default()) {
                Ok(true) => break,
                Ok(false) => {}
                Err(e) => {
                    self.mark_stale(function, seq);
                    return Err(e);
                }
            }
            let now = now_ns();
            if now > end {
                self.error(
                    b"gmc: rpc timeout (function, sequence)\0",
                    u64::from(function),
                    u64::from(seq),
                    0,
                    0,
                );
                self.dump_gmc();
                self.mark_stale(function, seq);
                return Err(ETIMEDOUT);
            }
            if keep_rpc_spinning(now, start) {
                for _ in 0..8 {
                    core::hint::spin_loop();
                }
            } else {
                sleep_us(20);
            }
        }
        let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
        // the reply is read from its own record only: a length past the record or max_rpc_size is malformed
        let payload = status_payload(elem);
        let m = match fw::RpcReply::parse(payload) {
            Ok(m) if (m.length as usize) <= payload.len() && (m.length as usize) <= max => m,
            _ => return Err(EIO),
        };
        let n = m.payload_len();
        let c = n.min(rx.len());
        let from = ELEM_PAYLOAD + RPC_HEADER_BYTES;
        fw::copy(&mut rx[..c], &elem[from..from + c]);
        Ok((m.result, n))
    }

    /// Multi-record GMCAPI RM RPC (`CONTINUATION_RECORD` `0x47`), matching stock `rpc.c` `_issueRpcLarge`
    /// and paralleling 580's [`Self::rpc_large`] using the caller's scratch buffer (no large stack arrays).
    #[inline(never)]
    fn rpc_gmc_large(
        &mut self,
        function: u32,
        buf: &mut [u8],
        tx_len: usize,
        max: usize,
        max_payload: usize,
    ) -> Result<(u32, usize), (i32, bool)> {
        let buf_len = buf.len();
        let end = now_ns() + RPC_TIMEOUT_MS * 1_000_000;
        let mut io = GmcLargeRpcIo {
            gsp: self,
            max,
            end,
            published_on_err: false,
        };
        let res = fw::rpc_large_for(&mut io, function, buf, tx_len, max_payload);
        let published_on_err = io.published_on_err;
        res.map_err(|e| match e {
            fw::LargeRpcErr::TooLarge => (E2BIG, false),
            fw::LargeRpcErr::Push(e, pushed) => (e, pushed || published_on_err),
            fw::LargeRpcErr::Wait(e) => (e, true),
            fw::LargeRpcErr::Overflow(len) => {
                self.error(
                    b"gmc: large rpc reply does not fit the buffer (fn, len, buf)\0",
                    u64::from(function),
                    len as u64,
                    buf_len as u64,
                    0,
                );
                (EIO, true)
            }
        })
    }

    /// 615+: one RM RPC over the MCTP/NVDM queues (`_kgspRpcSendMessage` with `NVDM_TYPE_RM_RPC`, then
    /// `_kgspRpcRecvPoll` for function and sequence; the sequence counter is shared with GMCAPI requests).
    /// Requests larger than a single queue element are fragmented across `CONTINUATION_RECORD` (`0x47`)
    /// records via [`Self::rpc_gmc_large`], matching stock `rpc.c` `_issueRpcLarge`. The reply payload
    /// replaces `buf` (up to its length): `(rpc_result, reply payload bytes)`. Errors carry whether the
    /// request was published, as [`Self::rpc_inplace_staged`]'s do.
    #[inline(never)]
    fn rpc_gmc(
        &mut self,
        function: u32,
        buf: &mut [u8],
        tx_len: usize,
    ) -> Result<(u32, usize), (i32, bool)> {
        use nv_rs_core::gpu::gsp_rpc::RPC_HEADER_BYTES;
        let max = (gsp_gmc::gmc::max_rpc_size() as usize).min(fw::MAX_ELEMENT_BYTES - ELEM_PAYLOAD);
        let Some(max_payload) = max.checked_sub(RPC_HEADER_BYTES).filter(|&m| m > 0) else {
            return Err((E2BIG, false));
        };
        if tx_len > max_payload
            && fw::rpc_records_for(tx_len, max_payload) > fw::RPC_LARGE_MAX_RECORDS
        {
            return Err((E2BIG, false));
        }
        // before the request is staged: the drain below uses the same element scratch
        self.gmc_head_settled().map_err(|e| (e, false))?;
        if tx_len > max_payload {
            return self.rpc_gmc_large(function, buf, tx_len, max, max_payload);
        }
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        self.push_gmc_record(function, &buf[..tx_len], seq, max, None)?;
        let end = now_ns() + RPC_TIMEOUT_MS * 1_000_000;
        self.wait_gmc_record(function, seq, buf, max, end)
            .map_err(|e| (e, true))
    }

    /// Whether the DMA context is closed: GSP-RM and the falcons are stopped and their system memory freed.
    #[allow(dead_code)]
    pub fn dma_closed(&self) -> bool {
        !self.dma_open
    }

    /// A request whose reply is not waited for (it is dropped when it comes).
    #[inline(never)]
    fn send(&mut self, function: u32, tx: &[u8]) -> Result<(), i32> {
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        self.push(function, tx, seq)?;
        self.mark_stale(function, seq);
        Ok(())
    }

    // ---- the CPU sequencer (nouveau r535_gsp_msg_run_cpu_sequencer) ----

    /// `kgspExecuteCoreResume_TU102` (580: sequencer op `CORE_RESUME`; 615: the end of `EXEC_HS_BINARY`): GSP reset
    /// into RISC-V, LibOS arguments in its mailboxes, SEC2 started to reload GSP-RM, wait for
    /// `NV_PGC6_BSI_SECURE_SCRATCH_14_BOOT_STAGE_3_HANDOFF`, SEC2 mailbox0 must be 0, `FALCON_OS` = the bootloader's
    /// `appVersion` (0), RISC-V active.
    #[inline(never)]
    fn core_resume(&mut self, timeout_us: u64) -> Result<(), i32> {
        self.reset_riscv()?;
        self.fwr(GSP, 0x040, self.libos.addr() as u32);
        self.fwr(GSP, 0x044, (self.libos.addr() >> 32) as u32);
        if self.frd(SEC2, 0x100) & 0x40 != 0 {
            self.fwr(SEC2, 0x130, 2);
        } else {
            self.fwr(SEC2, 0x100, 2);
        }
        if !poll_sleep(timeout_us, || self.rd(0x11_80f8) & 0x0400_0000 != 0) {
            return Err(ETIMEDOUT);
        }
        if self.frd(SEC2, 0x040) != 0 {
            self.error(
                b"core resume: SEC2 mailbox0\0",
                u64::from(self.frd(SEC2, 0x040)),
                0,
                0,
                0,
            );
            return Err(EIO);
        }
        // FALCON_OS: kgspExecuteSequencerCommand_GA102 only
        if !self.tu_falcons() {
            self.fwr(GSP, 0x080, 0);
        }
        if !self.riscv_active() {
            return Err(EIO);
        }
        Ok(())
    }

    /// `kflcnResetIntoRiscv_HAL`.
    fn reset_riscv(&self) -> Result<(), i32> {
        if self.tu_falcons() {
            return self.tu_reset(GSP);
        }
        self.flcn_reset_eng(GSP)?;
        self.fmask(GSP, 0x1668, 0x111, 0x111);
        Ok(())
    }
    #[inline(never)]
    fn run_sequencer(&mut self, n: usize) -> Result<(), i32> {
        let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
        let p = &elem[fw::RPC_HEADER_BYTES..fw::RPC_HEADER_BYTES + n];
        let used = fw::rd32(p, 4).map_err(|_| EINVAL)? as usize;
        let stream = fw::span(p, 0x28, used * 4).map_err(|_| {
            self.error(
                b"sequencer: stream longer than the message (dwords, bytes)\0",
                used as u64,
                n as u64,
                0,
                0,
            );
            EINVAL
        })?;
        let (mut off, mut counts) = (0usize, [0u64; 4]);
        while off < stream.len() {
            let (cmd, len) = Command::decode(&stream[off..]).map_err(|_| {
                self.error(b"sequencer: bad command (offset)\0", off as u64, 0, 0, 0);
                EINVAL
            })?;
            off += len;
            match cmd {
                Command::RegWrite { addr, val } => {
                    self.wr(addr, val);
                    counts[0] += 1;
                }
                Command::RegModify { addr, mask, val } => {
                    self.mask(addr, mask, val);
                    counts[1] += 1;
                }
                Command::RegPoll {
                    addr,
                    mask,
                    val,
                    timeout_us,
                    ..
                } => {
                    let us = if timeout_us != 0 {
                        u64::from(timeout_us)
                    } else {
                        4_000_000
                    };
                    let _ = self.rd(addr);
                    if !poll_sleep(us, || self.rd(addr) & mask == val) {
                        self.error(
                            b"sequencer: poll timed out (register, mask, value, now)\0",
                            u64::from(addr),
                            u64::from(mask),
                            u64::from(val),
                            u64::from(self.rd(addr)),
                        );
                    }
                    counts[2] += 1;
                }
                Command::DelayUs { val } => {
                    busy_us(val.min(10_000));
                    counts[3] += 1;
                }
                Command::RegStore { addr, index } => {
                    if let Some(s) = self.seq_save.get_mut(index as usize) {
                        *s = self.regs.rd(addr);
                    }
                    counts[3] += 1;
                }
                Command::CoreReset => {
                    self.reset(GSP)?;
                    self.fmask(GSP, 0x624, 0x80, 0x80);
                    self.fwr(GSP, 0x10c, 0);
                    counts[3] += 1;
                }
                Command::CoreStart => {
                    if self.frd(GSP, 0x100) & 0x40 != 0 {
                        self.fwr(GSP, 0x130, 2);
                    } else {
                        self.fwr(GSP, 0x100, 2);
                    }
                    counts[3] += 1;
                }
                Command::CoreWaitForHalt => {
                    if !poll_sleep(2_000_000, || self.frd(GSP, 0x100) & 0x10 != 0) {
                        return Err(ETIMEDOUT);
                    }
                    counts[3] += 1;
                }
                Command::CoreResume => {
                    self.core_resume(2_000_000)?;
                    counts[3] += 1;
                }
            }
        }
        self.note(
            b"sequencer: writes, modifies, polls, other\0",
            counts[0],
            counts[1],
            counts[2],
            counts[3],
        );
        Ok(())
    }

    /// `kflcnIsRiscvActive_HAL`: `NV_PRISCV_RISCV_CORE_SWITCH_RISCV_STATUS.ACTIVE_STAT` on Turing, `RISCV_CPUCTL` bit 7
    /// on GA10x.
    fn riscv_active(&self) -> bool {
        if self.tu_falcons() {
            self.frd(GSP, RV + 0x240) & 1 != 0
        } else {
            self.frd(GSP, RV + 0x388) & 0x80 != 0
        }
    }

    // ---- boot ----
    #[inline(never)]
    fn fwsec_frts(&mut self) -> Result<(), i32> {
        // A WPR2 that is up at entry is not from this attempt. Stop before `frts_started` is set, so the unload path
        // runs no FWSEC-SB and no Booter Unload against it. GA100 runs no FWSEC-FRTS, but the same rule applies.
        if (self.rd(0x1f_a828) >> 4) != 0 {
            self.error(
                b"WPR2 already up: not running FWSEC-FRTS or Booter Load (lo, hi)\0",
                u64::from(self.rd(0x1f_a824)),
                u64::from(self.rd(0x1f_a828)),
                0,
                0,
            );
            return Err(EBUSY);
        }
        if self.fw_family == nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily::Ga100 {
            // `_nv041327rm`: GA100 has no VBIOS FRTS carveout (`frts_size == 0`). Booter Load comes next, so the
            // unload path must run Booter Unload from here on.
            self.frts_started = true;
            return Ok(());
        }
        if self.turing() {
            self.fwsec2_build(fw::FWSEC_CMD_FRTS, 3)?;
        } else {
            self.fwsec_build(fw::FWSEC_CMD_FRTS, 3)?;
        }
        if self.turing() {
            self.setup_sysmem_flush()?;
        }
        self.frts_started = true;
        self.launch_reached = true;
        let r = (|| -> Result<(), i32> {
            let (m0, m1) = self.run(3, GSP, 0, None)?;
            // the Turing FWSEC gets and returns no mailbox (kgspExecuteFwsec_TU102)
            if !self.turing() && m0 != 0 {
                self.error(
                    b"fwsec-frts: mailbox (mbox0, mbox1)\0",
                    u64::from(m0),
                    u64::from(m1),
                    0,
                    0,
                );
                return Err(EIO);
            }
            Ok(())
        })();
        // a falcon that did not halt may still read the image: on failure it goes in free_all, after the reset
        if r.is_ok() {
            let (h, dma) = self.hs_and_dma(3);
            h.buf.free(dma);
        }
        let err = self.rd(0x1438) >> 16;
        let wpr2_lo = self.rd(0x1f_a824);
        let wpr2_hi = self.rd(0x1f_a828);
        self.note(
            b"fwsec-frts: result, error, WPR2 lo, hi\0",
            r.err().unwrap_or(0) as u64,
            u64::from(err),
            u64::from(wpr2_lo),
            u64::from(wpr2_hi),
        );
        r?;
        // kgspExecuteFwsec_TU102 (Turing to Ada): FRTS error code 0, WPR2 up, and WPR2 starting at the FRTS region
        if err != 0 || (wpr2_hi >> 4) == 0 || u64::from(wpr2_lo >> 4) != self.layout.frts_addr >> 12
        {
            return Err(EIO);
        }
        Ok(())
    }

    /// Everything up to the boot that needs no change on the card: the VBIOS, FWSEC, the FB layout, the Booters.
    #[inline(never)]
    fn init(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::chip_arch::BootId;
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        let boot0 = self.rd(0);
        let boot42 = self.rd(0xa00);
        self.boot_id = BootId::from_pmc_boot(boot0, boot42);
        self.fw_family = GspFirmwareChipFamily::from_boot_id(&self.boot_id);
        let mut ver = [0u8; 64];
        let n = {
            let _ver_guard = crate::rmapi_node::VersionLockGuard::acquire();
            nv_rs_core::rmapi::client::copy_configured_driver_version(&mut ver)
        };
        self.release = nv_rs_core::gpu::gsp_image::GspFwRelease::for_driver_version(&ver[..n]);
        // Only downgrade to 580.178.04 when a bundled-booter family lacks 580.196.07 bundled
        // booters; external-booter families like Ada (AD10x, loading `ad102/gsp/*-580.bin`)
        // must keep the requested 580.x release so `580.196.07/gsp_ga10x.bin` is tried first.
        if booters_for(self.fw_family, nv_rs_core::gpu::gsp_image::GspFwRelease::V580_178_04)
            .is_some()
            && booters_for(self.fw_family, self.release).is_none()
        {
            self.release = nv_rs_core::gpu::gsp_image::GspFwRelease::V580_178_04;
        }
        self.note(
            b"GSP-RM release (580.196.07 = 1, else 580.178.04)\0",
            u64::from(self.release == nv_rs_core::gpu::gsp_image::GspFwRelease::V580_196_07),
            0,
            0,
            0,
        );
        // Accept all FWSEC-FRTS + SEC2 Booter GSP-RM generations:
        // Turing (TU10x/TU11x), Ampere (GA100/GA10x), and Ada (AD10x).
        if self.gmc && self.fw_family != GspFirmwareChipFamily::Ad10x {
            self.error(
                b"gmc: a GMCAPI driver profile is for AD10x only (PMC_BOOT_0)\0",
                u64::from(boot0),
                0,
                0,
                0,
            );
            return Err(EOPNOTSUPP);
        }
        if self.fw_family.boot_mode().is_none() {
            self.error(
                b"PMC_BOOT_0: unsupported GSP booter family\0",
                u64::from(boot0),
                u64::from(boot42),
                0,
                0,
            );
            return Err(EOPNOTSUPP);
        }
        // kgspIsDebugModeEnabled_HAL: debug mode needs the debug-signed Booter and FWSEC, and only the
        // production ones are bundled
        let debug = fw::gsp_debug_mode(self.fw_family, |r| self.rd(r));
        if let Some((_, true)) = debug {
            self.error(
                b"GSP debug mode fused on: no debug Booter here\0",
                0,
                0,
                0,
                0,
            );
            return Err(EOPNOTSUPP);
        }
        self.note(
            b"PMC_BOOT_0, GFW boot, WPR2 hi, GSP debug fuse\0",
            u64::from(boot0),
            u64::from(self.rd(0x11_8234)),
            u64::from(self.rd(0x1f_a828)),
            u64::from(debug.map_or(0, |d| d.0)),
        );
        let e = unsafe { nv_rs_clock_store_alloc(fw::MAX_ELEMENT_BYTES) }.cast::<u8>();
        if e.is_null() {
            return Err(ENOMEM);
        }
        self.elem = e;
        if !self.is_fmc_boot() {
            self.vbios_load()?;
        }
        // Match `kmemsysReadUsableFbSize_GA102`: `NV_USABLE_FB_SIZE_IN_MB` (`0x1183a4`) reports
        // the exact usable FB size (e.g. 8188 MiB on RTX 4060 AD107 vs 8192 MiB in `0x100ce0`),
        // preventing `FWSEC-FRTS` error `0xbf`. Fall back to `read_vram_bytes_for_family` when
        // `0x1183a4` is unpopulated (e.g. Turing).
        let usable_fb_mb = self.rd(0x11_83a4);
        // Turing takes kmemsysReadUsableFbSize_GP102: NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE (0x100ce0)
        let raw_fb_mb = if self.turing() {
            fw::local_memory_range_mb(self.rd(0x10_0ce0))
        } else if usable_fb_mb != 0 && usable_fb_mb != u32::MAX && usable_fb_mb >> 20 != 0xbad {
            usable_fb_mb
        } else {
            self.boot_id
                .arch_family()
                .and_then(|fam| {
                    nv_rs_core::mmu::vram::read_vram_bytes_for_family(fam, |reg| Some(self.rd(reg)))
                })
                .map(|bytes| (bytes >> 20) as u32)
                .unwrap_or(0)
        };
        // Keep WPR2 / FRTS / VGA workspace anchored at the real physical top-of-VRAM (`raw_fb_mb`);
        // any opt-in `vram_limit_mb` / `vram_limit_mb_map` ceiling is applied strictly to the
        // client heap (`Ga10xMem::init::client_last`, #174) so GSP-RM's top-of-VRAM layout stays intact.
        let has_frts = !self.is_fmc_boot() && self.fw_family != GspFirmwareChipFamily::Ga100;
        // Check `NV_FUSE_STATUS_OPT_DISPLAY`: `0x21c04` on Turing (`_nv030374rm`) and `0x820c04`
        // on Ampere/Ada/Hopper/Blackwell (`_nv030373rm`). When bit 0 is set (and not a PRI error
        // word `0xbadf****`), display is fused off (e.g. headless Ada L4, H100) so skip
        // reading `0x625f04` (which would return a PRI error word and trigger `BadLayout`).
        // GA100 reads no fuse and has no display (stock `gpuFuseSupportsDisplay_d69453`).
        let disp_fused_off = fw::display_fused_off(self.fw_family, |r| self.rd(r));
        self.display_fused_off = disp_fused_off;
        let vga = if disp_fused_off {
            0
        } else {
            self.rd(0x62_5f04)
        };
        self.layout = fw::fb_layout_for_family(raw_fb_mb, vga, has_frts).map_err(|e| {
            self.error(
                b"FB layout (FB MiB, VGA workspace)\0",
                u64::from(raw_fb_mb),
                u64::from(vga),
                0,
                0,
            );
            fw_errno(e)
        })?;
        if self.fw_family == GspFirmwareChipFamily::Ga100 {
            // memmgrReadMmuLock_GA100 (stock reads the lock on GA100 only): the VBIOS locks the FB above
            // the usable size (row remapper)
            let (plm, lo, hi) = (self.rd(0x1f_a7c8), self.rd(0x1f_a82c), self.rd(0x1f_a830));
            if let Some(lo) = fw::mmu_lock_lo(plm, lo, hi) {
                self.layout.cap_wpr_end(lo);
            }
            self.note(
                b"GA100 MMU lock (PLM, lo, hi, WPR2 end)\0",
                u64::from(plm),
                u64::from(lo),
                u64::from(hi),
                self.layout.wpr2_end(),
            );
        }
        if self.tu_falcons() {
            // the Booters go into SEC2 from the bundled images at each run: only their layout is checked now
            let (load, unload) = booters_for(self.fw_family, self.release).ok_or(EOPNOTSUPP)?;
            fw::parse_booter(load)
                .and(fw::parse_booter(unload))
                .map_err(fw_errno)?;
            // `tu_fwsec` starts FWSEC through the generic bootloader, which takes a V2 descriptor only (as
            // `kgspExecuteHsFalcon_TU102`). `find_fwsec_for_family` selects only V2 for these families, so a V3
            // descriptor here is a bug: refuse it at load, not at unload when FWSEC-SB must run.
            if !self.fwsec_is_v2 {
                self.error(b"FWSEC: V3 descriptor on Turing falcons\0", 0, 0, 0, 0);
                return Err(EOPNOTSUPP);
            }
            return self.fwsec2_build(fw::FWSEC_CMD_SB, 2);
        }
        if !self.is_fmc_boot() {
            self.booter_build(0)?;
            self.booter_build(1)?;
            if self.fwsec_is_v2 {
                self.fwsec2_build(fw::FWSEC_CMD_SB, 2)?;
            } else {
                self.fwsec_build(fw::FWSEC_CMD_SB, 2)?;
                // FWSEC-SB runs at unload, when the VBIOS copy is gone: its signature goes in now
                self.hs_patch(2)?;
            }
        }
        Ok(())
    }
    #[inline(never)]
    fn system_info(&mut self) -> Result<(), i32> {
        let mut info = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut info) } != 0 {
            return Err(ENODEV);
        }
        let (mirror_base, mirror_size) = fw::pci_config_mirror_for_boot(&self.boot_id);
        let bdf = (u64::from(info.domain) << 32)
            | u64::from(info.dev_id & 0xff00)
            | u64::from((info.dev_id >> 3) & 0x1f);
        let fhb = fw::BusInfo {
            device_id: info.fhb_device_id,
            vendor_id: info.fhb_vendor_id,
            subdevice_id: info.fhb_subdevice_id,
            subvendor_id: info.fhb_subvendor_id,
            revision_id: info.fhb_revision_id,
        };
        let s = fw::SystemInfo {
            bar0: info.bar[0],
            bar1: info.bar[1],
            bar3: info.bar[3],
            // `gpuPhysIoAddr` = `GPUATTACHARG.ioPhysAddr`, which the Linux open RM never sets (osinit.c zeroes the
            // attach arguments): 0, as for 615's GPU_PHYS_IO_ADDR
            io: 0,
            bdf,
            max_user_va: info.max_user_va,
            pci_config_mirror_base: mirror_base,
            pci_config_mirror_size: mirror_size,
            vendor: info.vendor,
            device: info.device,
            subsystem_vendor: info.subsystem_vendor,
            subsystem_device: info.subsystem_device,
            revision: info.revision,
            oor_arch: info.oor_arch,
            behind_bridge: info.behind_bridge != 0,
            flr_supported: info.flr_supported != 0,
            bar0_64b: info.bar0_64b != 0,
            upstream_l0s_unsupported: info.upstream_l0s_unsupported != 0,
            upstream_l1_unsupported: info.upstream_l1_unsupported != 0,
            upstream_address_valid: info.upstream_address_valid != 0,
            fhb_bus_info: fhb,
            chipset_id_info: fw::BusInfo::default(),
            hypervisor_type: info.hypervisor_type,
            is_passthru: info.is_passthru != 0,
            link_cap: info.link_cap,
            host_page_size: info.page_size,
        };
        note(
            self.pci,
            b"sysinfo (hypervisor, passthru, fhb vid:did, up_aspm_dis)\0",
            u64::from(info.hypervisor_type),
            u64::from(info.is_passthru),
            (u64::from(info.fhb_vendor_id) << 16) | u64::from(info.fhb_device_id),
            (u64::from(info.upstream_l1_unsupported) << 1)
                | u64::from(info.upstream_l0s_unsupported),
        );
        let mut b = Bytes::zeroed(fw::SYSTEM_INFO_BYTES)?;
        fw::write_system_info(b.get(), &s).map_err(fw_errno)?;
        // acpiMethodData (_DOD, JT and Optimus _DSM) and bIsPrimary, as nouveau and OpenRM fill them on Optimus
        unsafe {
            nv_rs_ga10x_fill_acpi_sysinfo(
                self.pci,
                b.get().as_mut_ptr(),
                fw::SYSTEM_INFO_BYTES as u32,
            );
        }
        self.send(function::GSP_SET_SYSTEM_INFO, b.get())?;
        let reg_opts = fw::BootRegistryOptions {
            enable_resizable_bar: true,
            enable_dyn_bar1_p2p: unsafe { nv_rs_dyn_bar1_p2p() },
            unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
            disable_ecc: unsafe { nv_rs_disable_ecc() },
        };
        if reg_opts.disable_ecc {
            self.note(
                b"SET_REGISTRY: RMEnableEcc=0 requested (disable_ecc=1)\0",
                1,
                0,
                0,
                0,
            );
        }
        let mut r = Bytes::zeroed(512)?;
        let n = fw::write_registry_with_options(r.get(), &reg_opts).map_err(fw_errno)?;
        self.send(function::SET_REGISTRY, &r.get()[..n])
    }
    #[inline]
    fn is_fmc_boot(&self) -> bool {
        self.fw_family.boot_mode() == Some(nv_rs_core::gpu::gsp_boot::GspBootMode::Fmc)
    }

    /// Allocates and programs a persistent 4 KiB coherent DMA page into `NV_PFB_NISO_FLUSH_SYSMEM_ADDR(_HI)`
    /// (`0x100c40`/`0x100c10`, matching `kmemsysProgramSysmemFlushBuffer_GA100`; on Turing
    /// `kmemsysProgramSysmemFlushBuffer_GM107` uses `0x100c10` only and requires a 40-bit DMA
    /// address) so `SYS_MEMBAR` and GSP boot flushes never trigger strict-IOMMU `IO_PAGE_FAULT`.
    #[inline(never)]
    fn setup_sysmem_flush(&mut self) -> Result<(), i32> {
        self.sysmem_flush.alloc_into(&mut self.dma, GSP_PAGE)?;
        let addr = self.sysmem_flush.addr();
        let turing = self.turing();
        if turing {
            if addr >> 40 != 0 {
                self.error(
                    b"Turing sysmem flush DMA address exceeds 40 bits (dma)\0",
                    addr,
                    0,
                    0,
                    0,
                );
                return Err(EINVAL);
            }
            if let Err(error) = unsafe { self.bus_master.enable(self.pci) } {
                self.sysmem_flush.free(&mut self.dma);
                return Err(error);
            }
        }
        self.sysmem_flush_programmed = true;
        if turing {
            self.wr(0x10_0c10, (addr >> 8) as u32);
        } else if fsp::boots_through_fsp(self.fw_family) {
            fsp::program_sysmem_flush(&mut PciRegIo(self.pci, None), addr).map_err(|_| EIO)?;
        } else {
            self.wr(0x10_0c40, (addr >> 40) as u32);
            self.wr(0x10_0c10, (addr >> 8) as u32);
        }
        self.note(
            b"sysmem flush buffer programmed (dma, hi, lo)\0",
            addr,
            (addr >> 40) & 0xffff_ffff,
            (addr >> 8) & 0xffff_ffff,
            0,
        );
        Ok(())
    }

    /// Runs `SecurescrubUcode_AD10X` on SEC2 before `FWSEC-FRTS` on cold-boot Ada Lovelace
    /// (`kgspExecuteScrubberIfNeeded_AD102`: `NV_PGC6_BSI_SECURE_SCRATCH_15 <= 0x5fff_ffff`).
    #[inline(never)]
    fn run_ad10x_scrubber_if_needed(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_boot::{ad102_scrubber_needed, GspFirmwareChipFamily};
        if self.fw_family != GspFirmwareChipFamily::Ad10x {
            return Ok(());
        }
        let mut io = PciRegIo(self.pci, None);
        if !ad102_scrubber_needed(&mut io).unwrap_or(false) {
            return Ok(());
        }
        let primary = nv_rs_core::gpu::gsp_ucode::scrubber_firmware_name(self.fw_family)
            .unwrap_or("nvidia/ad102/gsp/scrubber-580.bin");
        let (data, size, handle) = match self
            .request_fw_path(primary)
            .or_else(|_| self.request_fw_path("nvidia/ad102/sec2/scrubber-580.bin"))
        {
            Ok(fw) => fw,
            Err(e) => {
                self.error(
                    b"ad10x cold-boot scrubber missing (run tools/extract_gsp_boot_ucode.py --chip ad102)\0",
                    e as u64,
                    u64::from(self.rd(0x11_80fc)),
                    0,
                    0,
                );
                return Err(e);
            }
        };
        let blob = unsafe { core::slice::from_raw_parts(data, size) };
        // Reuse slot 3 (`frts`) before `fwsec_frts()` builds into it.
        let build_res = self.booter_build_from_blob(3, blob, true);
        unsafe { nv_rs_firmware_release(handle) };
        build_res?;
        self.launch_reached = true;
        let run_res = self.run(3, SEC2, 0, Some(0));
        self.frts.buf.free(&mut self.dma);
        let (m0, m1) = run_res?;
        let scratch15 = self.rd(0x11_80fc);
        self.note(
            b"ad10x scrubber done (mbox0, mbox1, scratch15)\0",
            u64::from(m0),
            u64::from(m1),
            u64::from(scratch15),
            0,
        );
        // Match `_nv041258rm` (`kgspExecuteScrubberIfNeeded_AD102`): verify post-scrub `scratch15 > 0x5fff_ffff`.
        if m0 != 0 || scratch15 <= 0x5fff_ffff {
            return Err(EIO);
        }
        Ok(())
    }

    /// `kgspBootstrap_GH100` on GB20x: the FSP authenticates the GSP-FMC and starts it, and the FMC starts GSP-RM.
    #[inline(never)]
    fn fsp_boot(&mut self, wpr_meta_dma: u64) -> Result<(), i32> {
        let mut io = PciRegIo(self.pci, None);
        // kfspWaitForSecureBoot_GB202
        if !poll_sleep(5_000_000, || fsp::boot_complete(&mut io) == Ok(true)) {
            self.error(b"FSP: its own boot did not complete\0", 0, 0, 0, 0);
            return Err(ETIMEDOUT);
        }
        let profile = self.boot_id.profile().ok_or(EOPNOTSUPP)?;
        let pmu =
            nv_rs_core::gpu::gsp_boot::wpr_params_for_profile(&profile, false).pmu_reserved_size;
        let mut packet = Bytes::zeroed(fsp::COT_PACKET_BYTES)?;
        let path = nv_rs_core::gpu::gsp_ucode::FMC_GB202_FIRMWARE;
        let (data, size, handle) = self.request_fw_path(path)?;
        let file = unsafe { core::slice::from_raw_parts(data, size) };
        let r = self.fsp_message(file, wpr_meta_dma, pmu, packet.get());
        unsafe { nv_rs_firmware_release(handle) };
        r?;

        if !poll_sleep(1_000_000, || fsp::can_send(&mut io) == Ok(true)) {
            self.fsp_dump(b"FSP: message queue busy\0", 0, 0);
            return Err(ETIMEDOUT);
        }
        self.frts_started = true;
        self.launch_reached = true;
        fsp::send(&mut io, packet.get()).map_err(|_| EINVAL)?;
        let mut reply = Ok(None);
        poll_sleep(5_000_000, || {
            reply = fsp::take_reply(&mut io);
            reply != Ok(None)
        });
        match reply {
            Ok(Some(r)) if r.error == 0 => {}
            Ok(Some(r)) => {
                self.fsp_dump(
                    b"FSP refused the GSP-FMC (error, command, FSP scratch)\0",
                    u64::from(r.error),
                    u64::from(r.command),
                );
                return Err(EIO);
            }
            _ => {
                self.fsp_dump(b"FSP: no valid reply to the GSP-FMC boot message\0", 0, 0);
                return Err(ETIMEDOUT);
            }
        }
        // kfspWaitForGspTargetMaskReleased_GH100: until then the GSP's registers answer only the FSP
        if !poll_sleep(5_000_000, || fsp::gsp_released(&mut io) == Ok(true)) {
            self.fsp_dump(b"FSP: GSP registers were not released\0", 0, 0);
            return Err(ETIMEDOUT);
        }
        // _kgspLockdownReleasedOrFmcError
        let args = self.fmc_args.addr();
        let mut done = Ok(false);
        poll_sleep(5_000_000, || {
            done = nv_rs_core::gpu::gsp_boot::poll_gh100_bcr_boot_done(&mut io, args);
            done != Ok(false)
        });
        if done != Ok(true) {
            self.fsp_dump(
                b"GSP-FMC failed (mbox0, mbox1, FSP scratch)\0",
                u64::from(self.frd(GSP, 0x040)),
                u64::from(self.frd(GSP, 0x044)),
            );
            return Err(EIO);
        }
        self.fwr(GSP, 0x080, 0); // the bootloader's appVersion
        if !self.riscv_active() {
            self.dump(b"RISC-V not active after the GSP-FMC\0");
            return Err(EIO);
        }
        Ok(())
    }

    /// Puts the GSP-FMC and its arguments into system memory and builds the FSP message for them.
    #[inline(never)]
    fn fsp_message(
        &mut self,
        file: &[u8],
        wpr_meta_dma: u64,
        pmu_reserved: u64,
        packet: &mut [u8],
    ) -> Result<(), i32> {
        let fmc = fsp::parse_fmc(file).map_err(fw_errno)?;
        self.fmc.alloc_into(&mut self.dma, fmc.image.len() as u64)?;
        self.fmc.write(&mut self.dma, 0, fmc.image)?;
        self.fmc_args.alloc_into(&mut self.dma, GSP_PAGE)?;
        fsp::write_fmc_args(packet, wpr_meta_dma, self.libos.addr()).map_err(fw_errno)?;
        self.fmc_args
            .write(&mut self.dma, 0, &packet[..fsp::FMC_ARGS_BYTES])?;
        fsp::write_cot_packet(
            packet,
            &fmc,
            self.fmc.addr(),
            self.fmc_args.addr(),
            fsp::frts_offset_from_fb_end(pmu_reserved),
        )
        .map_err(fw_errno)
    }

    /// `kfspDumpDebugState_GH100`.
    #[inline(never)]
    fn fsp_dump(&self, what: &'static [u8], a: u64, b: u64) {
        let s = |i: u32| u64::from(self.rd(fsp::SCRATCH_GROUP_2 + i * 4));
        self.error(what, a, b, s(0), s(1));
        self.error(
            b"  FSP scratch 2, 3; GSP HWCFG2\0",
            s(2),
            s(3),
            u64::from(self.frd(GSP, 0x0f4)),
            0,
        );
    }

    #[inline(never)]
    fn boot(&mut self) -> Result<(), i32> {
        if !self.turing() {
            self.setup_sysmem_flush()?;
        }
        self.bootloader_load()?;
        self.gsprm_load()?;
        if self.provenance_id != 0 {
            // Final release chosen, including any successful fallback and
            // transactional GA10x booter replacement. No stale pair is logged.
            let fmc = self.is_fmc_boot();
            if !fmc {
                self.observe_aux(3, 2, rom_slice(self.vbios));
                if self.tu_falcons() || self.fw_family == GspFirmwareChipFamily::Ga10x {
                    if let Some((load, unload)) = booters_for(self.fw_family, self.release) {
                        self.observe_aux(1, 0, load);
                        self.observe_aux(2, 0, unload);
                    }
                }
            }
            self.note(b"provenance v2 auxiliary set (attempt, required roles, reserved, reserved)\0",
                      self.provenance_id, if fmc { 1 } else { 15 }, 0, 0);
        }
        self.libos_init()?;
        if !self.gmc {
            // 615: GSP_SET_SYSTEM_INFO and SET_REGISTRY are deprecated; the data goes with GMCAPI GSP_INIT
            self.system_info()?;
        }
        let boot_len = self.boot.backing.bytes;
        self.layout
            .place_wpr2(boot_len, self.image_len, self.tu_falcons())
            .map_err(fw_errno)?;
        self.note(
            b"WPR2: start, heap, ELF, FRTS\0",
            self.layout.wpr2_addr,
            self.layout.heap_addr,
            self.layout.elf_addr,
            self.layout.frts_addr,
        );
        let (radix3, boot, sig) = (self.radix3.addr(), self.boot.addr(), self.sig.addr());
        let (image_len, sig_len) = (self.image_len, self.sig_len);
        let (code, data, manifest) = (
            u64::from(self.boot_code),
            u64::from(self.boot_data),
            u64::from(self.boot_manifest),
        );
        if self.is_fmc_boot() {
            use nv_rs_core::gpu::gsp_boot::{
                calculate_wpr_heap_size, init_wpr_meta_gb10b, init_wpr_meta_gh100,
                wpr_params_for_profile, Gh100WprInputs,
            };
            let profile = self.boot_id.profile().ok_or(EOPNOTSUPP)?;
            let wp = wpr_params_for_profile(&profile, false);
            let heap_size = calculate_wpr_heap_size(
                self.layout.fb_size,
                0,
                wp.heap_min_mb,
                wp.heap_max_mb,
                wp.heap_max_mb,
                wp.heap_extra_bytes,
                0,
            );
            let inp = Gh100WprInputs {
                pmu_reserved_size: wp.pmu_reserved_size as u32,
                sysmem_addr_of_radix3_elf: radix3,
                size_of_radix3_elf: image_len,
                sysmem_addr_of_bootloader: boot,
                size_of_bootloader: boot_len,
                bootloader_code_offset: code,
                bootloader_data_offset: data,
                bootloader_manifest_offset: manifest,
                sysmem_addr_of_signature: sig,
                size_of_signature: sig_len,
                non_wpr_heap_size: wp.non_wpr_heap_size,
                gsp_fw_heap_size: heap_size,
                frts_size: wp.frts_size,
                vf_partition_count: 0,
                sysmem_addr_of_crash_report: 0,
                size_of_crash_report: 0,
                sriov_enabled: false,
            };
            self.wpr = if profile.boot42_impl == 0xb {
                init_wpr_meta_gb10b(&inp)
            } else {
                init_wpr_meta_gh100(&inp)
            };
        } else {
            let layout = &self.layout;
            layout.fill_wpr_meta(
                &mut self.wpr,
                radix3,
                image_len,
                boot,
                boot_len,
                code,
                data,
                manifest,
                sig,
                sig_len,
            );
        }
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let bytes = &mut elem[..256];
        fw::zero(bytes);
        self.wpr.write_le_bytes(bytes).ok_or(EINVAL)?;
        self.wpr_meta.alloc_into(&mut self.dma, GSP_PAGE)?;
        self.wpr_meta.write(&mut self.dma, 0, bytes)?;

        let t0 = now_ns();
        let meta_dma = self.wpr_meta.addr();
        // Read-only SM Speed-Select probe (detects workstation SKUs and pre-boot external unlockers)
        // plus opt-in multi-gen (Turing/Ampere/Ada) pre-GSP FP32-accumulate Tensor unlock (#173).
        {
            use nv_rs_core::gpu::ada_tensor_unlock::{
                probe_tensor_speed_select, try_unlock_tensor_fp32_acc, AdaUnlockStatus,
                TensorFp32Rate,
            };
            let mut io = PciRegIo(self.pci, None);
            let gpu_id = unsafe { nv_rs_pci_gpu_id(self.pci) };
            let probe = probe_tensor_speed_select(&mut io);
            let mut final_rate = probe.rate;
            if probe.rate != TensorFp32Rate::Unknown {
                self.note(
                    b"pre-GSP tensor speed-select probe (rate, plm, ss0, readout)\0",
                    u64::from(probe.rate as u8),
                    u64::from(probe.plm),
                    u64::from(probe.ss0),
                    u64::from(probe.readout),
                );
            }
            if unsafe { nv_rs_unlock_ada_tensor() } {
                let st = try_unlock_tensor_fp32_acc(&mut io);
                let (tag, plm, ss0, ss1) = match st {
                    AdaUnlockStatus::Unlocked {
                        ss0_after,
                        ss1_after,
                        ..
                    } => {
                        final_rate = TensorFp32Rate::Full;
                        (1u8, probe.plm, ss0_after, ss1_after)
                    }
                    AdaUnlockStatus::AlreadyUnlocked => {
                        final_rate = TensorFp32Rate::Full;
                        (2u8, probe.plm, probe.ss0, probe.ss1)
                    }
                    AdaUnlockStatus::PlmLocked { plm } => (3u8, plm, probe.ss0, probe.ss1),
                    AdaUnlockStatus::UnsupportedArch { arch } => (4u8, arch, 0, 0),
                    AdaUnlockStatus::BusError => {
                        final_rate = TensorFp32Rate::Unknown;
                        (5u8, 0, 0, 0)
                    }
                };
                unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, tag, plm, ss0, ss1);
                }
                self.note(
                    b"pre-GSP tensor speed-select (status, plm, ss0, ss1)\0",
                    u64::from(tag),
                    u64::from(plm),
                    u64::from(ss0),
                    u64::from(ss1),
                );
            }
            unsafe {
                nv_rs_rmapi_set_tensor_fp32_rate(gpu_id, final_rate as u8);
            }
        }
        // Opt-in PCIe link-speed override (Gen1->Gen2/Gen3/Gen4 for CMP/legacy hosts, #168).
        {
            let mut io = PciRegIo(self.pci, None);
            if let Some((before, target, after)) =
                crate::adapter_start::apply_opt_in_pcie_gen_override(
                    self.pci,
                    &mut io,
                    nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen4,
                    sleep_us,
                )
            {
                self.note(
                    b"PCIe link speed override (before, target, after)\0",
                    before as u64,
                    target as u64,
                    after as u64,
                    0,
                );
            }
        }
        // each branch sets launch_reached at its first step that can start firmware on a falcon
        if fsp::boots_through_fsp(self.fw_family) {
            self.fsp_boot(meta_dma)?;
        } else if self.is_fmc_boot() {
            // Hopper (GH100) & Blackwell (GB10x/GB20x): FMC BootROM handshake (`_nv041419rm` / `_nv041222rm`).
            let mut io = PciRegIo(self.pci, None);
            self.launch_reached = true;
            nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_gh100(&mut io).map_err(|_| EIO)?;
            let args = nv_rs_core::gpu::gsp_boot::GspRiscvBootstrapArgs {
                class: nv_rs_core::gpu::gsp_boot::GspBootstrapClass::Gh100Blackwell,
                wpr_meta_dma: meta_dma,
                libos_args_dma: self.libos.addr(),
                bootloader_dma: boot,
                bootloader_code_offset: self.boot_code,
                bootloader_data_offset: self.boot_data,
                bootloader_manifest_offset: self.boot_manifest,
                os_version: 0,
                cc_scratch_val: 0,
            };
            nv_rs_core::gpu::gsp_boot::bootstrap_riscv_os_early(&mut io, &args).map_err(|_| EIO)?;
            let mut fmc_ok = false;
            let fmc_end = now_ns() + 5_000_000_000;
            loop {
                match nv_rs_core::gpu::gsp_boot::poll_gh100_bcr_boot_done(&mut io, meta_dma) {
                    Ok(true) => {
                        fmc_ok = true;
                        break;
                    }
                    Ok(false) => {}
                    Err(_) => {
                        self.dump(b"FMC boot error\0");
                        return Err(EIO);
                    }
                }
                if now_ns() > fmc_end {
                    break;
                }
                sleep_us(1000);
            }
            if !fmc_ok {
                self.dump(b"FMC boot timed out\0");
                return Err(ETIMEDOUT);
            }
            self.fwr(GSP, 0x040, self.libos.addr() as u32);
            self.fwr(GSP, 0x044, (self.libos.addr() >> 32) as u32);
            self.fwr(GSP, 0x080, 0);
        } else {
            self.run_ad10x_scrubber_if_needed()?;
            self.fwsec_frts()?;
            self.launch_reached = true;
            self.reset_riscv().map_err(|e| {
                self.error(b"GSP reset into RISC-V\0", e as u64, 0, 0, 0);
                e
            })?;
            self.fwr(GSP, 0x040, self.libos.addr() as u32);
            self.fwr(GSP, 0x044, (self.libos.addr() >> 32) as u32);
            let (m0, m1) = self.run(0, SEC2, meta_dma as u32, Some((meta_dma >> 32) as u32))?;
            if m0 != 0 {
                self.error(
                    b"booter-load: mailbox (mbox0, mbox1)\0",
                    u64::from(m0),
                    u64::from(m1),
                    0,
                    0,
                );
                self.dump(b"booter-load failed\0");
                return Err(EIO);
            }
            self.fwr(GSP, 0x080, 0); // the bootloader's appVersion
                                     // kgspBootstrap_TU102: running, or already suspended waiting for us (LIBOS_INTERRUPT_PROCESSOR_SUSPENDED;
                                     // 615 tests the bit of MAILBOX0, through the checked read so a failed read (all-ones) is none; the 580 path the whole value)
            let suspended = if self.gmc {
                self.gsp_suspended()
            } else {
                self.frd(GSP, 0x040) == 0x8000_0000
            };
            if !self.riscv_active() && !suspended {
                self.dump(b"RISC-V not active after booter-load\0");
                return Err(EIO);
            }
        }
        self.running = true;
        if self.gmc {
            return self.init_gmc(t0);
        }
        let seq = u32::MAX; // GSP_INIT_DONE is an event; it carries no sequence of ours
        let mut none = [0u8; 0];
        match self.wait(
            function::EVENT_GSP_INIT_DONE,
            seq,
            &mut none,
            INIT_DONE_TIMEOUT_MS,
        ) {
            Ok((res, _)) => {
                self.note(
                    b"GSP-RM up: ms after booter-load, result\0",
                    (now_ns() - t0) / 1_000_000,
                    u64::from(res),
                    0,
                    0,
                );
                // GSP_INIT_DONE carries GSP-RM's init status: a failed init (e.g. NV_ERR_INVALID_STATE 0x40) answers
                // no RPC afterwards, so the first one would only time out
                if res != 0 {
                    self.running = false;
                    self.dump(b"GSP_INIT_DONE reported an error\0");
                    return Err(EIO);
                }
            }
            Err(e) => {
                self.running = false;
                self.dump(b"no GSP_INIT_DONE\0");
                self.dump_libos_logs();
                return Err(e);
            }
        }
        // the VBIOS copy is no longer needed (FWSEC-SB is built)
        if !self.vbios.is_null() {
            unsafe { nv_rs_clock_store_free(self.vbios.cast()) };
            self.vbios = ptr::null_mut();
        }
        // Opt-in GA100 (A100 / CMP 170HX) post-GSP HBM2e clock override (default 0=leave unchanged, #170).
        if self.fw_family == nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily::Ga100 {
            self.apply_opt_in_ga100_hbm()?;
        }
        Ok(())
    }
    #[inline(never)]
    fn apply_opt_in_ga100_hbm(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::hbm_clock::{
            effective_hbm_ndiv_for_bdf, set_hbm_ndiv_for_profile, HbmArch, HbmUnlockStatus,
            PROFILE_GA100,
        };
        let global_ndiv = unsafe { nv_rs_ga100_hbm_ndiv() };
        let mut map_buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
        let map_len =
            unsafe { nv_rs_ga100_hbm_ndiv_map_copy(map_buf.as_mut_ptr().cast::<u8>(), 256) }
                .min(256);
        let mut dom = 0u16;
        let mut bus = 0u8;
        let mut dev = 0u8;
        let mut func = 0u8;
        let target = if map_len > 0
            && unsafe { nv_rs_pci_bdf(self.pci, &mut dom, &mut bus, &mut dev, &mut func) }
        {
            let slice =
                unsafe { core::slice::from_raw_parts(map_buf.as_ptr().cast::<u8>(), map_len) };
            effective_hbm_ndiv_for_bdf(global_ndiv, slice, dom, bus, dev, func)
        } else if global_ndiv > u32::from(u8::MAX) {
            u8::MAX
        } else {
            global_ndiv as u8
        };
        if target == 0 {
            return Ok(());
        }
        let mut io = PciRegIo(self.pci, None);
        match set_hbm_ndiv_for_profile(&mut io, &PROFILE_GA100, target, busy_us) {
            HbmUnlockStatus::Unlocked { from, to, lock_us } => {
                self.ga100_hbm_baseline = from.0;
                unsafe {
                    nv_rs_hbm_clock_arch_log(
                        HbmArch::Ga100.log_id(),
                        from.khz(),
                        to.khz(),
                        u32::from(from.ndiv()),
                        u32::from(to.ndiv()),
                        lock_us,
                    );
                }
                Ok(())
            }
            HbmUnlockStatus::FailedUnverified { from } => {
                self.ga100_hbm_baseline = from.0;
                self.error(
                    b"load: GA100 HBM rollback unverified; failing boot and retaining baseline\0",
                    u64::from(from.0),
                    u64::from(target),
                    0,
                    0,
                );
                Err(EIO)
            }
            _ => Ok(()),
        }
    }
    /// Raw tail of each LibOS log ring (`put`, then qwords), for decoding against the firmware ELF offline.
    #[inline(never)]
    fn dump_libos_logs(&self) {
        let cap = fw::LIBOS_LOG_BYTES / 8 - 1;
        for (li, buf) in self.logs.iter().enumerate() {
            if !buf.live {
                continue;
            }
            let q = |i: u64| {
                u64::from(buf.rd32(&self.dma, i * 8)) | u64::from(buf.rd32(&self.dma, i * 8 + 4)) << 32
            };
            let put = q(0);
            self.note(b"libos log (index, put)\0", li as u64, put, 0, 0);
            let n = put.min(768);
            let mut j = 0;
            while j < n {
                let at = |k: u64| if k < n { q(1 + (put - n + k) % cap) } else { 0 };
                self.note(
                    b"libos q (log<<32|pos, q0, q1, q2)\0",
                    (li as u64) << 32 | j,
                    at(j),
                    at(j + 1),
                    at(j + 2),
                );
                j += 3;
            }
            let put_after = q(0);
            if put_after != put {
                self.note(
                    b"libos log advanced during dump (index, put_before, put_after)\0",
                    li as u64,
                    put,
                    put_after,
                    0,
                );
            }
        }
    }

    #[inline(never)]
    fn dump(&self, when: &'static [u8]) {
        let (status, more) = if self.tu_falcons() {
            (0x240, 0x268)
        } else {
            (0x388, 0x400)
        };
        self.error(
            when,
            u64::from(self.rd(GSP + RV + status)),
            u64::from(self.rd(GSP + RV + more)),
            u64::from(self.rd(GSP + 0x040)),
            u64::from(self.rd(SEC2 + 0x040)),
        );
        self.error(
            b"  WPR2 lo, hi; FRTS error; 0x1180f8\0",
            u64::from(self.rd(0x1f_a824)),
            u64::from(self.rd(0x1f_a828)),
            u64::from(self.rd(0x1438)),
            u64::from(self.rd(0x11_80f8)),
        );
    }

    // ---- unload ----

    /// GSP-RM unload, FWSEC-SB, Booter Unload; then both falcons are reset. Returns whether the falcons are known
    /// to be stopped (only then may the system memory they used be freed).
    #[inline(never)]
    fn unload(&mut self) -> bool {
        if self.rd(0) == u32::MAX {
            self.error(b"unload: BAR0 reads all-ones (device gone)\0", 0, 0, 0, 0);
            self.running = false;
            return true;
        }
        if self.ga100_hbm_baseline != 0 {
            let mut io = PciRegIo(self.pci, self.teardown_writes());
            if nv_rs_core::gpu::hbm_clock::restore_hbm_for_profile(
                &mut io,
                &nv_rs_core::gpu::hbm_clock::PROFILE_GA100,
                nv_rs_core::gpu::hbm_clock::HbmCoeff(self.ga100_hbm_baseline),
                busy_us,
            ) {
                self.ga100_hbm_baseline = 0;
            } else {
                self.error(
                    b"unload: GA100 HBM baseline restore failed (retaining baseline)\0",
                    u64::from(self.ga100_hbm_baseline),
                    0,
                    0,
                    0,
                );
            }
        }
        if self.running && self.gmc {
            self.suspend_gmc();
            self.running = false;
        }
        if self.running {
            let un = [0u8; 8]; // rpc_unloading_guest_driver_v1F_07: bInPMTransition 0, bGc6Entering 0, newLevel 0
            let mut none = [0u8; 0];
            let r = self.rpc(function::UNLOADING_GUEST_DRIVER, &un, &mut none);
            if !poll_sleep(2_000_000, || self.frd(GSP, 0x040) == 0x8000_0000) {
                self.error(
                    b"unload: GSP mailbox0 after UNLOADING_GUEST_DRIVER (want 80000000)\0",
                    u64::from(self.frd(GSP, 0x040)),
                    r.err().unwrap_or(0) as u64,
                    0,
                    0,
                );
            }
            self.running = false;
        }
        // A boot that stopped before its first step that can start firmware on a falcon (for
        // example, Bus Master enable rejected by suspend revocation, or a Turing/GB20x boot
        // before FWSEC-FRTS / FSP FMC) gave no falcon an address and set up no WPR2.
        if (!self.launch_reached && !self.running && !self.frts_started)
            || ((self.tu_falcons() || fsp::boots_through_fsp(self.fw_family)) && !self.frts_started)
        {
            return true;
        }
        let mut booter_unload_ok = true;
        if !self.is_fmc_boot()
            && (self.rd(0x1f_a828) >> 4) != 0
            && (self.tu_falcons() || self.booter_unload.buf.live)
        {
            let _ = self.reset(GSP);
            if self.fwsec_sb.buf.live {
                let r = self.run(2, GSP, 0, None);
                self.note(
                    b"fwsec-sb: result, status\0",
                    r.err().unwrap_or(0) as u64,
                    u64::from(self.rd(0x1400 + 0x15 * 4) & 0xffff),
                    0,
                    0,
                );
            }
            let r = self.run(1, SEC2, 0xff, Some(0xff));
            let wpr2_lo = self.rd(0x1f_a824);
            let wpr2_hi = self.rd(0x1f_a828);
            // kgspExecuteBooterUnloadIfNeeded_TU102: mailbox 0 is 0 and WPR2 is down.
            match r {
                Err(e) => {
                    booter_unload_ok = false;
                    self.error(
                        b"booter-unload: transport failed (errno, WPR2 lo, hi)\0",
                        e as u64,
                        u64::from(wpr2_lo),
                        u64::from(wpr2_hi),
                        0,
                    );
                }
                Ok((m0, m1)) => match fw::classify_booter_unload(m0, wpr2_lo, wpr2_hi) {
                    fw::BooterUnloadOutcome::Clean => {
                        self.note(
                            b"booter-unload: result, WPR2 lo, hi\0",
                            0,
                            u64::from(wpr2_lo),
                            u64::from(wpr2_hi),
                            0,
                        );
                    }
                    fw::BooterUnloadOutcome::MailboxError(code) => {
                        booter_unload_ok = false;
                        self.error(
                            b"booter-unload: failed (mbox0, mbox1, WPR2 lo, hi)\0",
                            u64::from(code),
                            u64::from(m1),
                            u64::from(wpr2_lo),
                            u64::from(wpr2_hi),
                        );
                    }
                    fw::BooterUnloadOutcome::Wpr2StillUp { lo, hi } => {
                        booter_unload_ok = false;
                        self.error(
                            b"booter-unload: WPR2 still up after unload (lo, hi)\0",
                            u64::from(lo),
                            u64::from(hi),
                            0,
                            0,
                        );
                    }
                },
            }
        }
        if fsp::boots_through_fsp(self.fw_family) {
            // kgspTeardown_GH100: the FMC ends GSP-RM and halts the core (RISCV_CPUCTL.HALTED); nothing is reset here
            let halted = poll_sleep(2_000_000, || {
                let v = self.frd(GSP, RV + 0x388);
                v != u32::MAX && v & 0x10 != 0
            });
            let values = [RV + 0x388, 0x040, 0x044].map(|r| u64::from(self.frd(GSP, r)));
            self.note(
                b"unload: GSP halted, RISCV_CPUCTL, mailbox 0, 1\0",
                u64::from(halted),
                values[0],
                values[1],
                values[2],
            );
            return halted;
        }
        if self.is_fmc_boot() {
            // Wait for GSP RISC-V core to halt/idle after UNLOADING_GUEST_DRIVER before resetting falcon.
            let _ = poll_sleep(500_000, || {
                self.frd(GSP, RV + 0x388) & 0x80 == 0 || self.frd(GSP, 0x040) == 0x8000_0000
            });
            let mut io = PciRegIo(self.pci, self.teardown_writes());
            return nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_gh100(&mut io).is_ok();
        }
        // the falcons must not touch system memory any more: both reset and their state checked
        let gsp = self.reset(GSP);
        let sec2 = self.reset(SEC2);
        if gsp.is_err() || sec2.is_err() {
            self.error(
                b"unload: falcon reset failed (GSP, SEC2): system memory kept\0",
                gsp.err().unwrap_or(0) as u64,
                sec2.err().unwrap_or(0) as u64,
                0,
                0,
            );
            return false;
        }
        booter_unload_ok
    }
    #[inline(never)]
    fn free_all(&mut self) {
        self.shm_cpu = ptr::null_mut();
        self.shm_bytes = 0;
        let dma = &mut self.dma;
        for hs in [
            &mut self.booter_load,
            &mut self.booter_unload,
            &mut self.fwsec_sb,
            &mut self.frts,
        ] {
            hs.buf.free(dma);
        }
        self.radix3.free();
        self.ucodes_radix3.free();
        for b in [
            &mut self.boot,
            &mut self.sig,
            &mut self.wpr_meta,
            &mut self.libos,
            &mut self.rmargs,
            &mut self.shm,
            &mut self.sysmem_flush,
            &mut self.fmc,
            &mut self.fmc_args,
        ] {
            b.free(dma);
        }
        for b in self.logs.iter_mut() {
            b.free(dma);
        }
        self.rm_state_monitor.free(dma);
        self.oom_report.free(dma);
    }

    pub(crate) fn release_os(&mut self) {
        // the Xids still queued: a failed boot or kernel-side RM setup never published the GPU, so the event retry never
        // printed them, and the RPC waits of a teardown may have queued more. No process is named: the RM clients are
        // gone or were never made
        if self.xid.front().is_some() {
            self.log_xids(unsafe { nv_rs_pci_gpu_id(self.pci) }, true, |_| None);
        }
        if !self.vbios.is_null() {
            unsafe { nv_rs_clock_store_free(self.vbios.cast()) };
            self.vbios = ptr::null_mut();
        }
        if !self.elem.is_null() {
            unsafe { nv_rs_clock_store_free(self.elem.cast()) };
            self.elem = ptr::null_mut();
        }
    }

    /// Ends GSP-RM and frees what can be freed: system memory only once the falcons are stopped and
    /// PCI bus-master shutdown is verified (otherwise `bus_master` and DMA backing are preserved: a
    /// leak rather than a device writing into reused pages), then the flush register and DMA context.
    /// Reports both DMA closure and any unrestored GA100 HBM baseline so callers quarantine the slot rather
    /// than silently dropping an unrestored clock state.
    #[inline(never)]
    pub fn fini(&mut self) -> FiniStatus {
        let firmware_exposed = self.launch_reached || self.running || self.frts_started;
        let flush_exposed = self.sysmem_flush.live && self.sysmem_flush_programmed;
        let dma_exposed = firmware_exposed || flush_exposed;
        let mut quiesced = true;
        self.tearing_down = true;
        if dma_exposed || self.bus_master.may_be_enabled() {
            let invalidated = unsafe { boot_dma_invalidated_for(self.pci, self.suspend_gen) };
            if firmware_exposed || self.ga100_hbm_baseline != 0 {
                quiesced = !invalidated && self.unload();
            }
            let disabled = unsafe { self.bus_master.confirm_disabled_for_gen(self.pci, self.suspend_gen) };
            if let Err(rc) = disabled {
                if rc != ESTALE || dma_exposed {
                    quiesced = false;
                    self.error(
                        b"fini: PCI bus-master disable failed (errno): system memory kept\0",
                        rc as u64,
                        0,
                        0,
                        0,
                    );
                }
            }
            if quiesced && !invalidated && disabled.is_ok() && flush_exposed && self.rd(0) != u32::MAX {
                if fsp::boots_through_fsp(self.fw_family) {
                    let _ = fsp::program_sysmem_flush(&mut PciRegIo(self.pci, self.teardown_writes()), 0);
                } else {
                    self.wr(0x10_0c10, 0);
                    if !self.turing() {
                        self.wr(0x10_0c40, 0);
                    }
                }
            }
            quiesced &= !self.teardown_write_failed.get()
                && (!dma_exposed || !unsafe { boot_dma_invalidated_for(self.pci, self.suspend_gen) });
        }
        self.tearing_down = false;
        if quiesced {
            self.free_all();
            if self.dma_open && self.dma.close_in_place().is_ok() {
                self.dma_open = false;
            }
        }
        self.release_os();
        FiniStatus {
            dma_closed: quiesced && !self.dma_open,
            pending_hbm_baseline: self.ga100_hbm_baseline,
        }
    }

    /// Abandons the DMA context and the radix3 images after PCIe DMA quiescence was verified: their
    /// PCI leases are dropped, the memory stays (a leaked image, not a freed one). The radix3 handover
    /// cannot fail; `false` means the DMA context could not be abandoned, so BAR0 may stay claimed.
    pub(crate) fn abandon_dma_pci(&mut self) -> bool {
        if self.dma_open {
            if self.dma.abandon_pci().is_err() {
                return false;
            }
            self.dma_open = false;
        }
        self.radix3.abandon_pci();
        self.ucodes_radix3.abandon_pci();
        true
    }
}

/// Outcome of `Ga10xGsp::fini()` returned to teardown/boot error paths.
#[derive(Clone, Copy)]
pub(crate) struct FiniStatus {
    pub dma_closed: bool,
    pub pending_hbm_baseline: u32,
}

/// Retries restoring a pending GA100 HBMPLL stock baseline coefficient directly over BAR0
/// and returns `true` only after silicon canary check, PLL lock, and readback verification.
#[inline(never)]
pub(crate) fn retry_ga100_hbm_baseline_restore(pci: *mut c_void, baseline: u32) -> bool {
    if pci.is_null() || baseline == 0 {
        return false;
    }
    let mut io = PciRegIo(pci, None);
    nv_rs_core::gpu::hbm_clock::restore_hbm_for_profile(
        &mut io,
        &nv_rs_core::gpu::hbm_clock::PROFILE_GA100,
        nv_rs_core::gpu::hbm_clock::HbmCoeff(baseline),
        |us| unsafe { nv_rs_os_busy_us(us) },
    )
}

// ---- GSP-RM 615.71.09: transport, GSP_INIT, events, GSP_SUSPEND ----

/// Offsets in the element scratch: the element header, then the NVDM payload (RM RPC header or `GMCAPI_HEADER`),
/// then the GMCAPI data.
const ELEM_PAYLOAD: usize = 0x18;

/// What `recv_gmc` found at the head of the status queue.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GmcRx {
    /// A record was read into the element scratch: its NVDM type.
    Record(u8),
    Empty,
    /// The head record is not yet published whole: left queued.
    Incomplete,
}

/// How a `drain_gmc` ended, for a caller that waits on a condition between drains.
#[derive(Default)]
struct DrainOut {
    /// Status records taken from the queue.
    records: u32,
    /// The drain ended on an empty queue (not on a record still being published, nor on its deadline).
    empty: bool,
    /// The drain's error came from reading the queue head (`recv_gmc`), not from handling a record.
    rx_failed: bool,
}

/// The payload of the status record `recv_gmc` left in `elem`: its logical length is the element header's
/// size (offset 4, checked against `ELEMENT_HDR_BYTES..=ELEMENT_SIZE_MAX` by `receive_status`) less the header,
/// so classifying it does not read bytes of an earlier, longer record.
fn status_payload(elem: &[u8]) -> &[u8] {
    let total = u32::from_le_bytes([elem[4], elem[5], elem[6], elem[7]]) as usize;
    let end = total.clamp(ELEM_PAYLOAD, elem.len());
    &elem[ELEM_PAYLOAD..end]
}
const ELEM_GMC_DATA: usize = ELEM_PAYLOAD + nv_rs_core::gpu::gsp_rpc::GMCAPI_HEADER_BYTES;

/// `EXEC_HS_BINARY` on the GSP falcon: register access and the HAL steps of `kgspLoadAndExecuteHsBinary_GA102`.
struct GspHs<'a>(&'a mut Ga10xGsp);

impl gsp_gmc::HsFalconIo for GspHs<'_> {
    fn rd(&mut self, addr: u32) -> u32 {
        self.0.rd(addr)
    }
    fn wr(&mut self, addr: u32, value: u32) {
        self.0.wr(addr, value)
    }
    fn poll(&mut self, addr: u32, mask: u32, value: u32) -> Result<(), u32> {
        let g = &*self.0;
        if poll_sleep(GPU_TIMEOUT_US, || g.rd(addr) & mask == value) {
            Ok(())
        } else {
            Err(NV_ERR_TIMEOUT)
        }
    }
    fn wait_processor_suspend(&mut self) -> Result<(), u32> {
        let g = &*self.0;
        if poll_sleep(GPU_TIMEOUT_US, || g.gsp_suspended()) {
            Ok(())
        } else {
            Err(NV_ERR_TIMEOUT)
        }
    }
    fn falcon_reset(&mut self) -> Result<(), u32> {
        self.0.flcn_reset(GSP).map_err(|_| NV_ERR_TIMEOUT)
    }
    fn start_cpu(&mut self) {
        if self.0.frd(GSP, 0x100) & 0x40 != 0 {
            self.0.fwr(GSP, 0x130, 2);
        } else {
            self.0.fwr(GSP, 0x100, 2);
        }
    }
    fn wait_for_halt(&mut self) -> Result<(), u32> {
        let g = &*self.0;
        if poll_sleep(GPU_TIMEOUT_US, || g.frd(GSP, 0x100) & 0x10 != 0) {
            Ok(())
        } else {
            Err(NV_ERR_TIMEOUT)
        }
    }
    fn core_resume(&mut self) -> Result<(), u32> {
        self.0.core_resume(GPU_TIMEOUT_US).map_err(|e| {
            if e == ETIMEDOUT {
                NV_ERR_TIMEOUT
            } else {
                0x55 // NV_ERR_NOT_READY
            }
        })
    }
}

impl Ga10xGsp {
    fn stat_queue_offset_gmc() -> (u64, u64) {
        let pt = gsp_gmc::queue_page_table(gsp_gmc::queue::command_queue_bytes(), gsp_gmc::queue::status_queue_bytes()).1;
        (pt, pt + gsp_gmc::queue::command_queue_bytes())
    }

    /// `GspMsgQueueSendCommand`: the NVDM payload (`size` bytes) is at `ELEM_PAYLOAD` of the element scratch. The
    /// reference waits up to 1 s per element; here the whole record gets 1 s per element.
    #[inline(never)]
    fn send_gmc(&mut self, nvdm_type: u8, size: u32) -> Result<(), i32> {
        self.send_gmc_until(nvdm_type, size, None)
    }

    /// [`Self::send_gmc`] capped by an optional shared `deadline` (nanoseconds): refuses to wait
    /// or publish the command-head write past `deadline`, returning `ETIMEDOUT` before publishing.
    #[inline(never)]
    fn send_gmc_until(
        &mut self,
        nvdm_type: u8,
        size: u32,
        deadline: Option<u64>,
    ) -> Result<(), i32> {
        struct DeadlineRegs<'a> {
            inner: PciRegIo<'a>,
            deadline: Option<u64>,
            expired: bool,
        }
        impl msgq_gmc::Regs for DeadlineRegs<'_> {
            fn read(&mut self, reg: u32) -> u32 {
                msgq_gmc::Regs::read(&mut self.inner, reg)
            }
            fn write(&mut self, reg: u32, value: u32) {
                msgq_gmc::Regs::write(&mut self.inner, reg, value);
            }
            fn try_write(&mut self, reg: u32, value: u32) -> bool {
                if self.deadline.is_some_and(|d| now_ns() > d) {
                    self.expired = true;
                    return false;
                }
                msgq_gmc::Regs::try_write(&mut self.inner, reg, value)
            }
        }
        if deadline.is_some_and(|d| now_ns() > d) {
            self.error(
                b"gmc: command queue: rpc deadline expired before send (nvdm type, bytes)\0",
                u64::from(nvdm_type),
                u64::from(size),
                0,
                0,
            );
            return Err(ETIMEDOUT);
        }
        let (cmd, stat) = Self::stat_queue_offset_gmc();
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let elements = msgq_gmc::bytes_to_elements(msgq_gmc::ELEMENT_HDR_BYTES.saturating_add(size));
        let default_end = now_ns() + u64::from(elements.max(1)) * 1_000_000_000;
        let end = match deadline {
            Some(d) => default_end.min(d),
            None => default_end,
        };
        let mut mem = ShmMem {
            dma: &mut self.dma,
            shm: self.shm,
            cmd,
            stat,
        };
        let mut regs = DeadlineRegs {
            inner: PciRegIo(
                self.pci,
                self.tearing_down.then_some(&self.teardown_write_failed),
            ),
            deadline,
            expired: false,
        };
        let r = msgq_gmc::send_command(
            &mut self.mq,
            &mut regs,
            &mut mem,
            elem,
            nvdm_type,
            size,
            || {
                if now_ns() > end {
                    false
                } else {
                    sleep_us(10);
                    true
                }
            },
        );
        if let Err(e) = r {
            if e == msgq_gmc::QueueError::RegWrite && regs.expired {
                self.error(
                    b"gmc: command queue: rpc deadline expired before publish (nvdm type, bytes)\0",
                    u64::from(nvdm_type),
                    u64::from(size),
                    0,
                    0,
                );
                return Err(ETIMEDOUT);
            }
            if e == msgq_gmc::QueueError::Memory {
                self.error(
                    b"gmc: command queue: shared memory write failed (nvdm type, bytes)\0",
                    u64::from(nvdm_type),
                    u64::from(size),
                    0,
                    0,
                );
            } else if e == msgq_gmc::QueueError::RegWrite {
                self.error(
                    b"gmc: command queue: head register write refused (nvdm type, bytes)\0",
                    u64::from(nvdm_type),
                    u64::from(size),
                    0,
                    0,
                );
            } else {
                self.error(
                    b"gmc: command queue send (NV_STATUS, nvdm type, bytes)\0",
                    u64::from(e.nv_status()),
                    u64::from(nvdm_type),
                    u64::from(size),
                    0,
                );
            }
            // the first four return without advancing the command head, so the record was not published
            return Err(match e {
                msgq_gmc::QueueError::BusyRetry => ETIMEDOUT,
                msgq_gmc::QueueError::InvalidParamStruct => E2BIG,
                msgq_gmc::QueueError::Memory => EFAULT,
                msgq_gmc::QueueError::RegWrite => ENODEV,
                _ => EIO,
            });
        }
        Ok(())
    }

    /// `GspMsgQueueReceiveStatus` into the element scratch: a record (its NVDM type), an empty queue, or a head record
    /// not yet published whole (`msgq_gmc::peek_status`: left queued, read once complete, so the reference's
    /// retirement of a record's declared elements never passes ones it did not read).
    #[inline(never)]
    fn recv_gmc(&mut self) -> Result<GmcRx, i32> {
        let (cmd, stat) = Self::stat_queue_offset_gmc();
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let mut mem = ShmMem {
            dma: &mut self.dma,
            shm: self.shm,
            cmd,
            stat,
        };
        let r = msgq_gmc::receive_status_whole(&mut self.mq, &mut PciRegIo(self.pci, self.tearing_down.then_some(&self.teardown_write_failed)), &mut mem, elem);
        match r {
            Ok(msgq_gmc::Received::Record(t)) => {
                self.gmc_rx_stalls = 0;
                Ok(GmcRx::Record(t))
            }
            Ok(msgq_gmc::Received::Empty) => {
                self.gmc_rx_stalls = 0;
                Ok(GmcRx::Empty)
            }
            Ok(msgq_gmc::Received::Incomplete) => {
                // counted against the deferred passes, so a record GSP never completes does not keep them going
                if self.gmc_rx_stalls == 0 {
                    self.note(
                        b"gmc: status queue: head record not yet published whole (not logged again until a read)\0",
                        0,
                        0,
                        0,
                        0,
                    );
                }
                self.gmc_rx_stalls = self.gmc_rx_stalls.saturating_add(1);
                Ok(GmcRx::Incomplete)
            }
            Err(msgq_gmc::QueueError::Memory) => {
                // nothing consumed: the record stays queued. Logged once until a record is read again.
                if self.gmc_rx_stalls == 0 {
                    self.error(
                        b"gmc: status queue: shared memory read failed (not logged again until a read succeeds)\0",
                        0,
                        0,
                        0,
                        0,
                    );
                }
                self.gmc_rx_stalls = self.gmc_rx_stalls.saturating_add(1);
                Err(EIO)
            }
            Err(e) => {
                // a failed retirement may leave the head record queued: it counts against the deferred passes
                if e == msgq_gmc::QueueError::Generic {
                    self.gmc_rx_stalls = self.gmc_rx_stalls.saturating_add(1);
                }
                self.error(
                    b"gmc: status queue receive (NV_STATUS)\0",
                    u64::from(e.nv_status()),
                    0,
                    0,
                    0,
                );
                Err(EIO)
            }
        }
    }

    /// Before an RM RPC is published: a status queue head that stayed unreadable or incomplete through the deferred
    /// passes ([`GMC_RX_STALL_RETRIES`]) is drained again. A head still being published is waited for up to one
    /// receive poll timeout; a head whose read fails is retried [`GMC_HEAD_READ_RETRIES`] times only. When it still
    /// yields no record and no empty queue, the transport is taken out of service (`ENODEV`, nothing published), so
    /// callers do not publish behind it and wait out their RPC deadline one after another under the RM lock.
    #[cold]
    #[inline(never)]
    fn gmc_head_settled(&mut self) -> Result<(), i32> {
        if self.gmc_rx_stalls < GMC_RX_STALL_RETRIES {
            return Ok(());
        }
        let end = now_ns() + RPC_POLL_TIMEOUT_US * 1000;
        let mut read_failures = 0u32;
        loop {
            let mut out = DrainOut::default();
            let r = self.drain_gmc(u32::MAX, 0, end, &mut out);
            if r.is_ok() && (out.records > 0 || out.empty) {
                return Ok(());
            }
            if r.is_err() && out.rx_failed {
                read_failures += 1;
            }
            // a failed read of the head gets a few short retries (a transient read recovers, a persistent one does
            // not hold the RM lock); a failed dispatch of a record is final; a head still being published is waited
            // for until the deadline
            if (r.is_err() && !out.rx_failed) || read_failures > GMC_HEAD_READ_RETRIES || now_ns() > end {
                self.error(
                    b"gmc: status queue head stays unreadable or incomplete: GSP-RM transport stopped (stalls)\0",
                    u64::from(self.gmc_rx_stalls),
                    0,
                    0,
                    0,
                );
                self.running = false;
                return Err(ENODEV);
            }
            sleep_us(100);
        }
    }

    /// `_kgspRpcDrainEvents` / `_kgspRpcDrainOneEvent`: handles records until the queue is empty or `end` (ns) has
    /// passed (`Ok(false)`), or the awaited one is in the element scratch (`Ok(true)`). `expected` is an RM RPC
    /// function or a GMCAPI command ID (`u32::MAX`: none). `out` counts the status records taken from the queue and
    /// says whether the drain ended on an empty queue (not on a record still being published, nor on `end`).
    #[inline(never)]
    fn drain_gmc(
        &mut self,
        expected: u32,
        seq: u32,
        end: u64,
        out: &mut DrainOut,
    ) -> Result<bool, i32> {
        use gsp_gmc::StatusRecord;
        loop {
            if out.records > 0 && now_ns() > end {
                return Ok(false);
            }
            // an awaited record can sit behind posts read while the ring is full, as in `wait`
            if expected != u32::MAX {
                if let Some(rx) = self.posted_room_for_gmc_read(expected, seq)? {
                    out.empty = rx == GmcRx::Empty;
                    return Ok(false);
                }
            }
            let t = match self.recv_gmc().inspect_err(|_| out.rx_failed = true)? {
                GmcRx::Record(t) => t,
                GmcRx::Empty => {
                    out.empty = true;
                    return Ok(false);
                }
                GmcRx::Incomplete => return Ok(false),
            };
            out.records = out.records.saturating_add(1);
            let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
            match gsp_gmc::classify_status_record(t, status_payload(elem), expected, seq) {
                StatusRecord::Awaited => return Ok(true),
                StatusRecord::RpcEvent { function, .. } => self.rpc_event_gmc(function)?,
                StatusRecord::GmcEvent { command, size } => self.gmc_event_gmc(command, size)?,
                StatusRecord::OversizedGmcEvent { command, size } => {
                    self.oversized_gmc_event(command, size)?
                }
                StatusRecord::Ignored => self.note(
                    b"gmc: status record of another NVDM type dropped (type)\0",
                    u64::from(t),
                    0,
                    0,
                    0,
                ),
            }
        }
    }

    /// A GMCAPI event whose header declares more data than its record holds (`StatusRecord::OversizedGmcEvent`):
    /// logged and not dispatched (an `EXEC_HS_BINARY` request stops the transport, see [`Self::refused_gmc_event`]).
    #[cold]
    fn oversized_gmc_event(&mut self, command: u32, size: u32) -> Result<(), i32> {
        self.error(
            b"gmc: GMCAPI event larger than its record dropped (command, size)\0",
            u64::from(command),
            u64::from(size),
            0,
            0,
        );
        self.refused_gmc_event(command)
    }

    /// A GMCAPI event refused before dispatch. A notification is only dropped. An `EXEC_HS_BINARY` request is one
    /// GSP-RM may sit suspended on, waiting for the binary to run; dropping it would leave the queue empty with the
    /// firmware still waiting, and later RPCs would time out under the RM lock. Its payload is not executed, and the
    /// transport stops as when the binary's execution fails.
    #[cold]
    fn refused_gmc_event(&mut self, command: u32) -> Result<(), i32> {
        if command != nv_rs_core::gpu::gsp_rpc::gmcapi_cmd::EXEC_HS_BINARY {
            return Ok(());
        }
        self.error(
            b"gmc: EXEC_HS_BINARY request refused: GSP-RM transport stopped (GSP mailbox0, SEC2 mailbox0)\0",
            u64::from(self.frd(GSP, 0x040)),
            u64::from(self.frd(SEC2, 0x040)),
            0,
            0,
        );
        self.dump(b"gmc: EXEC_HS_BINARY\0");
        self.running = false;
        Err(ENODEV)
    }

    /// An RM RPC event (`_kgspProcessRpcEvent`): the RPC header and payload are moved to the start of the element
    /// scratch, where the 580 handler (`event`) reads them. 615 has no CPU sequencer: such an event is only logged.
    #[inline(never)]
    fn rpc_event_gmc(&mut self, function: u32) -> Result<(), i32> {
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        // header and declared length are checked against the event's own record, not the element scratch
        let record = status_payload(elem).len();
        let m = match fw::RpcReply::parse(&elem[ELEM_PAYLOAD..ELEM_PAYLOAD + record]) {
            Ok(m) if (m.length as usize) <= record => m,
            _ => {
                self.error(
                    b"gmc: RM RPC event with a bad header dropped (function)\0",
                    u64::from(function),
                    0,
                    0,
                    0,
                );
                return Ok(());
            }
        };
        if self.take_stale(m.function, m.sequence) {
            if m.result != 0 {
                self.error(
                    b"gmc: dropped reply carried an error (function, result, private, seq)\0",
                    u64::from(m.function),
                    u64::from(m.result),
                    u64::from(m.result_private),
                    u64::from(m.sequence),
                );
            }
            return Ok(());
        }
        if m.function == nv_rs_core::gpu::gsp_rpc::func::CONTINUATION_RECORD {
            self.note(
                b"gmc: unsolicited continuation record dropped (result, seq, len)\0",
                u64::from(m.result),
                u64::from(m.sequence),
                u64::from(m.length),
                0,
            );
            return Ok(());
        }
        if m.function == function::EVENT_RUN_CPU_SEQUENCER {
            self.error(b"gmc: GSP_RUN_CPU_SEQUENCER received (no CPU sequencer on the GMCAPI path): ignored (length)\0", u64::from(m.length), 0, 0, 0);
            return Ok(());
        }
        // forward byte copy towards the start (no memmove in the kernel object)
        for i in 0..m.length as usize {
            elem[i] = core::hint::black_box(elem[ELEM_PAYLOAD + i]);
        }
        self.event(&m)
    }

    /// A GMCAPI request from GSP-RM (`gmcapiCommand(pGpu, cmd, data, size, NULL, NULL)`): `EXEC_HS_BINARY` runs; other
    /// kernel-side commands are only logged in this boot-only mode; refusals are logged as the reference does.
    ///
    /// A failed `EXEC_HS_BINARY` takes the GSP-RM transport out of service (`running = false`, `Err(ENODEV)`), as a
    /// message that cannot be skipped does: GSP-RM may sit suspended waiting for the binary (the core is resumed
    /// only at its end), so no later RPC may be sent to it. The reference only logs here ("GMCAPI event failed") and
    /// relies on its RPC timeout and GPU recovery handling, which nvidia_rs does not have; every later request would
    /// otherwise wait out its timeout under `nv_rs_rmapi_lock`.
    #[inline(never)]
    fn gmc_event_gmc(&mut self, command: u32, size: u32) -> Result<(), i32> {
        let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
        // the GMCAPI header's data length must fit the event's own record (and so the element)
        let room = status_payload(elem)
            .len()
            .saturating_sub(nv_rs_core::gpu::gsp_rpc::GMCAPI_HEADER_BYTES);
        if size as usize > room {
            self.error(
                b"gmc: GMCAPI event larger than its record dropped (command, size, record data bytes)\0",
                u64::from(command),
                u64::from(size),
                room as u64,
                0,
            );
            return self.refused_gmc_event(command);
        }
        let data = &elem[ELEM_GMC_DATA..ELEM_GMC_DATA + size as usize];
        match gsp_gmc::check_gmc_event(command, data) {
            Ok(gsp_gmc::GmcEvent::ExecHsBinary(p)) => {
                self.note(
                    b"gmc: EXEC_HS_BINARY (imem FB address, dmem FB address, imem|dmem size, engine mask|ucode id)\0",
                    p.imem_phys_addr,
                    p.dmem_phys_addr,
                    u64::from(p.ucode_imem_size) << 32 | u64::from(p.ucode_dmem_size),
                    u64::from(p.engine_id_mask) << 32 | u64::from(p.ucode_id),
                );
                match gsp_gmc::exec_hs_binary(&mut GspHs(self), &p) {
                    Ok(()) => self.note(
                        b"gmc: EXEC_HS_BINARY done, GSP core resumed (mailbox0)\0",
                        u64::from(self.frd(GSP, 0x040)),
                        0,
                        0,
                        0,
                    ),
                    Err(s) => {
                        self.error(b"gmc: EXEC_HS_BINARY failed: GSP-RM transport stopped (NV_STATUS, GSP mailbox0, SEC2 mailbox0)\0", u64::from(s), u64::from(self.frd(GSP, 0x040)), u64::from(self.frd(SEC2, 0x040)), 0);
                        self.dump(b"gmc: EXEC_HS_BINARY\0");
                        self.running = false;
                        return Err(ENODEV);
                    }
                }
            }
            Ok(gsp_gmc::GmcEvent::Kernel(e)) => self.note(
                b"gmc: GMCAPI event not handled in boot-only mode (command, size)\0",
                u64::from(e.id),
                u64::from(size),
                0,
                0,
            ),
            Ok(gsp_gmc::GmcEvent::Physical(e)) => self.error(
                b"gmc: GMCAPI event with a GSP-side command ID (command, size)\0",
                u64::from(e.id),
                u64::from(size),
                0,
                0,
            ),
            Err(s) => {
                self.error(
                    b"gmc: GMCAPI event refused (command, NV_STATUS, size)\0",
                    u64::from(command),
                    u64::from(s),
                    u64::from(size),
                    0,
                );
                return self.refused_gmc_event(command);
            }
        }
        Ok(())
    }

    /// 615: what GSP-RM left behind when it did not come up: its mailboxes, the CrashCat wayfinder
    /// (`NV_PFALCON_FALCON_DEBUGINFO`, signature 0xdead in bits 15:0 when a crash report exists) and the four
    /// falcon scratch groups it points into (`kcrashcatEngineGetScratchOffsets_TU102`), the put pointer and first
    /// words of every LibOS log buffer, and the first 32 entry words of LOGINIT, LOGROOT and LOGKRNL.
    #[inline(never)]
    fn dump_gmc(&mut self) {
        self.error(
            b"gmc: GSP mailbox0, mailbox1, DEBUGINFO (CrashCat WFL0), RISC-V CPUCTL\0",
            u64::from(self.frd(GSP, 0x040)),
            u64::from(self.frd(GSP, 0x044)),
            u64::from(self.frd(GSP, 0x094)),
            u64::from(self.frd(GSP, RV + 0x388)),
        );
        for g in 0..4u32 {
            let r = |i: u32| u64::from(self.frd(GSP, 0x300 + g * 0x10 + i * 4));
            self.error(
                b"gmc: falcon scratch group (group, regs 0|1, 2|3)\0",
                u64::from(g),
                r(0) << 32 | r(1),
                r(2) << 32 | r(3),
                0,
            );
        }
        let mut w = [0u8; 32];
        let word = |w: &[u8; 32], i: usize| {
            u64::from_le_bytes([
                w[i * 8],
                w[i * 8 + 1],
                w[i * 8 + 2],
                w[i * 8 + 3],
                w[i * 8 + 4],
                w[i * 8 + 5],
                w[i * 8 + 6],
                w[i * 8 + 7],
            ])
        };
        for i in 0..LOGS_GMC.len() {
            if !self.logs[i].live || self.logs[i].read(&mut self.dma, 0, &mut w).is_err() {
                continue;
            }
            self.error(
                b"gmc: LibOS log (index, put pointer, word 2, word 3)\0",
                i as u64,
                word(&w, 0),
                word(&w, 2),
                word(&w, 3),
            );
        }
        for &i in &[0usize, 5, 7] {
            if !self.logs[i].live {
                continue;
            }
            for chunk in 0..8u64 {
                // entries start after the put pointer and the self address (words 0 and 1)
                if self.logs[i]
                    .read(&mut self.dma, 16 + chunk * 32, &mut w)
                    .is_err()
                {
                    break;
                }
                self.error(
                    b"gmc: LibOS log words (index<<32|first word, then words +0, +1, +2; +3 follows)\0",
                    (i as u64) << 32 | (2 + chunk * 4),
                    word(&w, 0),
                    word(&w, 1),
                    word(&w, 2),
                );
                self.error(
                    b"gmc: LibOS log word +3 (index<<32|word)\0",
                    (i as u64) << 32 | (5 + chunk * 4),
                    word(&w, 3),
                    0,
                    0,
                );
            }
        }
    }

    /// Builds the `gsp_gmc::SystemInfo` payload matching Stock `_kgspEncodeSystemInfo`
    /// (`ogkm-620.73.04/src/nvidia/src/kernel/gpu/gsp/kernel_gsp.c:6085-6207`).
    fn build_system_info_gmc(
        info: &PciInfo,
        fw_family: GspFirmwareChipFamily,
        primary: bool,
    ) -> gsp_gmc::SystemInfo<'static> {
        let (mirror_base, mirror_size) = fw::pci_config_mirror_for_family(fw_family);
        let bdf = (u64::from(info.domain) << 32)
            | u64::from(info.dev_id & 0xff00)
            | u64::from((info.dev_id >> 3) & 0x1f);
        gsp_gmc::SystemInfo {
            pci_device_id: u32::from(info.device) << 16 | u32::from(info.vendor),
            pci_sub_device_id: u32::from(info.subsystem_device) << 16
                | u32::from(info.subsystem_vendor),
            pci_revision_id: u32::from(info.revision),
            gpu_phys_addr: info.bar[0],
            gpu_phys_fb_addr: info.bar[1],
            gpu_phys_inst_addr: info.bar[3],
            // GPU_PHYS_IO_ADDR is `busInfo.gpuPhysIoAddr` = `GPUATTACHARG.ioPhysAddr`, which the Linux open RM never
            // sets (580 and 615 alike): 0, and GSP-RM reports BAR 3's offset as 0 (NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO)
            // as on stock
            gpu_phys_io_addr: 0,
            nv_domain_bus_device_func: bdf,
            host_arch: if cfg!(target_arch = "aarch64") { 4 } else { 1 },
            host_os_type: 1, // NVGMC_SI_HOST_OS_TYPE_UNIX
            bif: Some(gsp_gmc::Bif {
                pci_config_mirror_base: mirror_base,
                pci_config_mirror_size: mirror_size,
                flr_supported: info.flr_supported != 0,
                bar0_64b_supported: info.bar0_64b != 0,
                chipset_l1ss_enable: info.chipset_l1ss_enable,
                pf0_device_control2: info.pf0_device_control2,
                link_cap: info.link_cap,
                pcie_atomics_op_mask: info.pcie_atomics_op_mask,
                pcie_atomics_cpl_dev_cap_mask: info.pcie_atomics_cpl_dev_cap_mask,
                ..gsp_gmc::Bif::default()
            }),
            max_user_va: info.max_user_va,
            core_logic: Some(gsp_gmc::CoreLogic {
                flags: 1, // clPdbProperties bit 0, as on the 580 path
                fhb: gsp_gmc::BusInfo {
                    device_id: info.fhb_device_id,
                    vendor_id: info.fhb_vendor_id,
                    subdevice_id: info.fhb_subdevice_id,
                    subvendor_id: info.fhb_subvendor_id,
                    revision_id: info.fhb_revision_id,
                },
                ..gsp_gmc::CoreLogic::default()
            }),
            host_page_size: info.page_size as u32,
            hypervisor_type: info.hypervisor_type.min(OS_HYPERVISOR_UNKNOWN),
            gpu_behind_bridge: info.behind_bridge != 0,
            upstream_l0s_unsupported: info.upstream_l0s_unsupported != 0,
            upstream_l1_unsupported: info.upstream_l1_unsupported != 0,
            upstream_address_valid: info.upstream_address_valid != 0,
            is_passthru: info.is_passthru != 0,
            is_primary: primary,
            console_mem_size: gsp_gmc::reserved_console_size(
                info.console_fb_size,
                info.primary_vga != 0,
            ),
            reserve_zero_fb_addr_as_region: gsp_gmc::reserve_zero_fb_addr_as_region(fw_family),
            driver_version: gsp_gmc::driver_version(),
            driver_changelist: gsp_gmc::driver_changelist(),
            registry: &gsp_gmc::BOOT_REGISTRY,
            ..gsp_gmc::SystemInfo::default()
        }
    }

    /// `_kgspEncodeSystemInfo` input from this GPU, encoded as NVKV at `ELEM_GMC_DATA`; returns the word count.
    /// ACPI method data is not sent (GSP-RM then treats it as invalid; desktop boards without a mux).
    #[inline(never)]
    fn system_info_gmc(&mut self) -> Result<u64, i32> {
        let mut info = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut info) } != 0 {
            return Err(ENODEV);
        }
        // bIsPrimary as the 580 path's ACPI helper determines it
        let primary = {
            let mut b = Bytes::zeroed(fw::SYSTEM_INFO_BYTES)?;
            unsafe {
                nv_rs_ga10x_fill_acpi_sysinfo(
                    self.pci,
                    b.get().as_mut_ptr(),
                    fw::SYSTEM_INFO_BYTES as u32,
                )
            };
            b.get()[0x380] != 0
        };
        let s = Self::build_system_info_gmc(&info, self.fw_family, primary);
        // the 580 path's optional SET_REGISTRY entries are GSP-RM keys no open tree defines: whether a GMCAPI
        // release still reads them is not verified, so they are not sent; say so when one was asked for
        let (ecc_off, dyn_bar1, unpriv) = unsafe {
            (
                nv_rs_disable_ecc(),
                nv_rs_dyn_bar1_p2p(),
                nv_rs_unpriv_profiling(),
            )
        };
        if ecc_off || dyn_bar1 || unpriv {
            self.error(
                b"gmc: registry options not sent to this GSP-RM release (disable_ecc, dyn_bar1_p2p, unpriv_profiling)\0",
                u64::from(ecc_off),
                u64::from(dyn_bar1),
                u64::from(unpriv),
                0,
            );
        }
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let limit = (gsp_gmc::gmc::max_rpc_size() as usize
            - nv_rs_core::gpu::gsp_rpc::GMCAPI_HEADER_BYTES)
            & !7;
        let out = &mut elem[ELEM_GMC_DATA..ELEM_GMC_DATA + limit];
        gsp_gmc::encode_system_info(out, &s).map_err(|e| {
            let needed = match e {
                gsp_gmc::SystemInfoError::BufferTooSmall { needed_words } => needed_words,
                gsp_gmc::SystemInfoError::RegistryNameTooLong => 0,
            };
            self.error(
                b"gmc: system info encoding (needed words)\0",
                needed,
                0,
                0,
                0,
            );
            EINVAL
        })
    }

    /// After Booter Load on 615 (`kgspBootstrap_TU102`, normal boot): `GspStatusQueueInit`, then
    /// `kgspSendInitRpcs` (GMCAPI `GSP_INIT`: system info in, NVKV static info out), handling GSP-RM's events
    /// while waiting. Until `GSP_INIT` is answered, a failure leaves `running` off, so the unload goes straight to
    /// FWSEC-SB and Booter Unload instead of sending `GSP_SUSPEND` to a GSP-RM that was never initialized.
    #[inline(never)]
    fn init_gmc(&mut self, t0: u64) -> Result<(), i32> {
        let mut answered = false;
        let r = self.init_gmc_steps(t0, &mut answered);
        if r.is_err() && !answered {
            self.running = false;
        }
        r
    }

    #[inline(never)]
    fn init_gmc_steps(&mut self, t0: u64, answered: &mut bool) -> Result<(), i32> {
        let (_, stat) = Self::stat_queue_offset_gmc();
        let end = now_ns() + STATUS_LINK_TIMEOUT_US * 1000;
        let mut hdr = [0u8; msgq_gmc::TX_HEADER_BYTES];
        loop {
            self.shm.read(&mut self.dma, stat, &mut hdr)?;
            let their = msgq_gmc::TxHeader::from_bytes(&hdr).unwrap_or_default();
            let r = self.mq.rx_link(
                &mut PciRegIo(self.pci, self.tearing_down.then_some(&self.teardown_write_failed)),
                &their,
                gsp_gmc::queue::status_queue_bytes() as u32,
                gsp_gmc::queue::element_size_min(),
                msgq_gmc::gsp_msgq_head(0),
                msgq_gmc::gsp_msgq_tail(0),
            );
            if r == 0 {
                break;
            }
            if now_ns() > end {
                self.error(
                    b"gmc: status queue not linked within 4 s (msgqRxLink, version, size, msgCount)\0",
                    r as u64,
                    u64::from(their.version_major),
                    u64::from(their.size),
                    u64::from(their.msg_count),
                );
                self.dump(b"gmc: no status queue\0");
                self.dump_gmc();
                self.running = false;
                return Err(ETIMEDOUT);
            }
            sleep_us(10);
        }
        self.note(
            b"gmc: status queue linked (ms after booter-load, msgCount)\0",
            (now_ns() - t0) / 1_000_000,
            u64::from(self.mq.rx.msg_count),
            0,
            0,
        );
        // GSP_INIT
        let words = self.system_info_gmc()?;
        let size = (words * 8) as u32;
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        let n = gsp_gmc::stage_gmc_request(
            &mut elem[ELEM_PAYLOAD..],
            nv_rs_core::gpu::gsp_rpc::gmcapi_cmd::GSP_INIT,
            seq,
            size,
            gsp_gmc::gmc::gsp_init_max_response(),
        )
        .map_err(|s| {
            self.error(
                b"gmc: GSP_INIT request (NV_STATUS, bytes)\0",
                u64::from(s),
                u64::from(size),
                0,
                0,
            );
            EINVAL
        })?;
        if let Err(e) = self.send_gmc(nv_rs_core::gpu::gsp_rpc::NVDM_TYPE_GMCAPI, n) {
            self.running = false;
            return Err(e);
        }
        self.note(
            b"gmc: GSP_INIT sent (system info bytes, sequence)\0",
            u64::from(size),
            u64::from(seq),
            0,
            0,
        );
        let end = now_ns() + INIT_DONE_TIMEOUT_MS * 1_000_000;
        loop {
            match self.drain_gmc(
                nv_rs_core::gpu::gsp_rpc::gmcapi_cmd::GSP_INIT,
                seq,
                end,
                &mut DrainOut::default(),
            ) {
                Ok(true) => break,
                Ok(false) => {}
                Err(e) => {
                    self.running = false;
                    self.dump(b"gmc: status queue failed during GSP_INIT\0");
                    self.dump_gmc();
                    return Err(e);
                }
            }
            if now_ns() > end {
                self.error(
                    b"gmc: no GSP_INIT answer (ms)\0",
                    INIT_DONE_TIMEOUT_MS,
                    0,
                    0,
                    0,
                );
                self.dump(b"gmc: GSP_INIT timeout\0");
                self.dump_gmc();
                self.running = false;
                return Err(ETIMEDOUT);
            }
            sleep_us(100);
        }
        *answered = true;
        let elem = unsafe { core::slice::from_raw_parts(self.elem, fw::MAX_ELEMENT_BYTES) };
        let (status, len) = gsp_gmc::finish_gmc_response(
            status_payload(elem),
            gsp_gmc::gmc::gsp_init_max_response(),
        )
        .map_err(|s| {
            self.error(
                b"gmc: GSP_INIT answer larger than requested (NV_STATUS)\0",
                u64::from(s),
                0,
                0,
                0,
            );
            EIO
        })?;
        self.note(
            b"gmc: GSP_INIT answered (ms after booter-load, NV_STATUS, static info bytes)\0",
            (now_ns() - t0) / 1_000_000,
            u64::from(status),
            u64::from(len),
            0,
        );
        if status != 0 {
            self.running = false;
            self.dump(b"gmc: GSP_INIT reported an error\0");
            self.dump_gmc();
            return Err(EIO);
        }
        let mut si = unsafe { Heap::<gsp_gmc::StaticInfo>::zeroed() }.ok_or(ENOMEM)?;
        let kv = &elem[ELEM_GMC_DATA..ELEM_GMC_DATA + len as usize];
        if let Err(e) = gsp_gmc::decode_static_info(kv, u64::from(len) / 8, si.get()) {
            self.error(
                b"gmc: static info decode (NV_STATUS)\0",
                u64::from(e.nv_status()),
                0,
                0,
                0,
            );
            return Err(EIO);
        }
        let s = si.get();
        match gsp_gmc::static_info_for_ga10x(s) {
            Some(v) => self.static_gmc = v,
            None => {
                self.error(
                    b"gmc: static info has no usable FB region (regions)\0",
                    u64::from(s.num_fb_regions),
                    0,
                    0,
                    0,
                );
                return Err(EIO);
            }
        }
        let name_len = s
            .gpu_name
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(s.gpu_name.len());
        unsafe {
            nv_rs_ga10x_text(
                self.pci,
                b"gmc: static info: GPU name (FB regions, engine caps 0, 1)\0".as_ptr(),
                s.num_fb_regions,
                s.engine_caps[0],
                s.engine_caps[1],
                s.gpu_name.as_ptr(),
                name_len as u32,
            )
        };
        self.note(
            b"gmc: static info (fb_length, bar1 PDE base, bar2 PDE base, client|device handles)\0",
            s.fb_length,
            s.bar1_pde_base,
            s.bar2_pde_base,
            u64::from(s.internal_client) << 32 | u64::from(s.internal_device),
        );
        // the VBIOS copy is no longer needed (FWSEC-SB is built)
        if !self.vbios.is_null() {
            unsafe { nv_rs_clock_store_free(self.vbios.cast()) };
            self.vbios = ptr::null_mut();
        }
        Ok(())
    }

    /// `kgspUnloadRm_IMPL`, normal unload: GMCAPI `GSP_SUSPEND` (flags 0, fire-and-forget), then
    /// `kgspWaitForProcessorSuspend(TRUE)`: GSP-RM's events are handled until `MAILBOX0 & 0x80000000`.
    #[inline(never)]
    fn suspend_gmc(&mut self) {
        let elem = unsafe { core::slice::from_raw_parts_mut(self.elem, fw::MAX_ELEMENT_BYTES) };
        fw::zero(&mut elem[ELEM_GMC_DATA..ELEM_GMC_DATA + 8]); // GmcApiGspSuspendParams.flags
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);
        match gsp_gmc::stage_gmc_request(
            &mut elem[ELEM_PAYLOAD..],
            nv_rs_core::gpu::gsp_rpc::gmcapi_cmd::GSP_SUSPEND,
            seq,
            8,
            0,
        ) {
            Ok(n) => {
                if self
                    .send_gmc(nv_rs_core::gpu::gsp_rpc::NVDM_TYPE_GMCAPI, n)
                    .is_err()
                {
                    self.error(b"gmc: GSP_SUSPEND not sent\0", 0, 0, 0, 0);
                }
            }
            Err(s) => self.error(
                b"gmc: GSP_SUSPEND request (NV_STATUS)\0",
                u64::from(s),
                0,
                0,
                0,
            ),
        }
        // gpuRpcConditionWait -> kgspRecvPoll: each round drains the status queue, then checks the condition. GSP-RM
        // that posts EXEC_HS_BINARY and suspends to wait for it sets the same mailbox bit, and must get its binary run
        // first. GSP-RM posts its events before it sets the bit, so the bit is sampled before the drain, and the wait
        // ends only when it was set before a drain that took no record and ended on an empty queue (not on a record
        // still being published, nor on the deadline): every event posted before the bit has then been handled, and
        // none of them (an HS binary run) has woken GSP-RM again since the sample.
        let end = now_ns() + RPC_POLL_TIMEOUT_US * 1000;
        loop {
            let suspended = self.gsp_suspended();
            let mut out = DrainOut::default();
            match self.drain_gmc(u32::MAX, 0, end, &mut out) {
                Ok(_) => {}
                Err(e) => {
                    self.error(
                        b"gmc: status queue failed while unloading (error)\0",
                        e as u64,
                        0,
                        0,
                        0,
                    );
                    break;
                }
            };
            if suspended && out.records == 0 && out.empty {
                self.note(
                    b"gmc: GSP-RM suspended (mailbox0)\0",
                    u64::from(self.frd(GSP, 0x040)),
                    0,
                    0,
                    0,
                );
                break;
            }
            if now_ns() > end {
                self.error(
                    b"gmc: GSP-RM not suspended within 6 s (mailbox0)\0",
                    u64::from(self.frd(GSP, 0x040)),
                    0,
                    0,
                    0,
                );
                break;
            }
            sleep_us(100);
        }
    }
}

/// A driver profile is active (module parameter `ga10x_gsp_rm=<release>|<major>|auto`): boot that release's GSP-RM
/// on the GMCAPI path.
pub(crate) fn gmc_active() -> bool {
    nv_rs_core::profile::active().is_some()
}

/// The zeroed state [`boot`] runs on, or `None` when the allocation fails (nothing touched).
pub(crate) fn alloc_state() -> Option<Heap<Ga10xGsp>> {
    // Safety: every field of Ga10xGsp is valid all-zero (integers, bools, raw pointers, `LinuxDma` = no context, an
    // empty `AutoKernelVec`).
    unsafe { Heap::<Ga10xGsp>::zeroed() }
}

#[cfg(test)]
fn with_test_transport_inner<T>(
    running: bool,
    msgq_writes: u32,
    expect_cmdq_writes: u32,
    expect_running_after: bool,
    run: impl FnOnce(&mut Ga10xGsp) -> T,
) -> T {
    let queues    = fw::Queues::new(3 * GSP_PAGE);
    let mut shm   = std::vec![0u32; queues.total_bytes() as usize / 4];
    let mut elem  = std::vec![0; fw::MAX_ELEMENT_BYTES];
    let mut state = alloc_state().unwrap();
    let gsp       = state.get();
    gsp.queues    = queues;
    gsp.shm_cpu   = shm.as_mut_ptr().cast();
    gsp.shm_bytes = queues.total_bytes() as usize;
    gsp.elem      = elem.as_mut_ptr();
    gsp.running   = running;
    // A queued zeroed record has no valid RPC header or page count.
    gsp.shm_wr32(queues.msgq_write_ptr(), msgq_writes).unwrap();

    let result = run(gsp);
    assert_eq!(gsp.shm_rd32(queues.cmdq_write_ptr()), expect_cmdq_writes);
    assert_eq!(gsp.running, expect_running_after);
    result
}

#[cfg(test)]
pub(crate) fn with_test_rm_replies<T>(
    replies: &[(u32, &[u8])],
    run: impl FnOnce(&mut Ga10xGsp) -> T,
) -> T {
    let total_pages = 32u64;
    let queues = fw::Queues::new(total_pages * GSP_PAGE);
    let mut shm = std::vec![0u32; queues.total_bytes() as usize / 4];
    let mut elem = std::vec![0u8; fw::MAX_ELEMENT_BYTES];
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    gsp.queues = queues;
    gsp.shm_cpu = shm.as_mut_ptr().cast();
    gsp.shm_bytes = queues.total_bytes() as usize;
    gsp.elem = elem.as_mut_ptr();
    gsp.running = true;

    let mut wptr = 0u32;
    for (idx, &(function, payload)) in replies.iter().enumerate() {
        let mut framed = std::vec![0u8; fw::MAX_ELEMENT_BYTES];
        let len = fw::frame_element_abi(&mut framed, function, payload, idx as u32, idx as u32, RPC_ABI)
            .unwrap();
        let hdr = fw::element_header_bytes(RPC_ABI);
        fw::wr32(&mut framed, hdr + 16, 0).unwrap(); // rpc_result = 0 (reply)
        fw::wr32(&mut framed, hdr + 20, 0).unwrap(); // rpc_result_private = 0
        fw::wr32(&mut framed, 32, 0).unwrap();
        let mut sum = 0u64;
        for w in 0..len / 8 {
            sum ^= fw::rd64(&framed, w * 8).unwrap();
        }
        fw::wr32(&mut framed, 32, ((sum >> 32) ^ sum) as u32).unwrap();
        let pages = (len as u64).div_ceil(GSP_PAGE) as u32;
        assert!(wptr + pages < queues.count);
        gsp.shm_write(queues.msgq_entry(wptr), &framed[..len]).unwrap();
        wptr += pages;
    }
    gsp.shm_wr32(queues.msgq_write_ptr(), wptr).unwrap();

    let result = run(gsp);
    assert_eq!(gsp.shm_rd32(queues.msgq_read_ptr()), wptr);
    result
}

#[cfg(test)]
pub(crate) fn with_test_enodev_transport<T>(published: bool, run: impl FnOnce(&mut Ga10xGsp) -> T) -> T {
    with_test_transport_inner(
        published,
        u32::from(published),
        u32::from(published),
        false,
        run,
    )
}

#[cfg(test)]
pub(crate) fn with_test_running_no_send_transport<T>(run: impl FnOnce(&mut Ga10xGsp) -> T) -> T {
    with_test_transport_inner(true, 0, 0, true, run)
}

#[cfg(test)]
impl Ga10xGsp {
    /// The first `len` payload bytes (after the element and RPC headers) of the RPC element at CMDQ page `page`.
    pub(crate) fn test_cmdq_payload(&mut self, page: u32, len: usize) -> std::vec::Vec<u8> {
        let off = fw::element_header_bytes(RPC_ABI) + fw::RPC_HEADER_BYTES;
        let mut b = std::vec![0u8; off + len];
        self.shm_read(self.queues.cmdq_entry(page), &mut b).unwrap();
        b.split_off(off)
    }

    /// Queues an `EVENT_POST_EVENT` record for `(client, event)` as a drain or an RPC `wait()` does.
    pub(crate) fn test_post_event(&mut self, client: u32, event: u32) {
        assert!(self.push_posted_event(PostedEvent {
            client,
            event,
            ..PostedEvent::default()
        }));
    }
}

#[cfg(test)]
#[test]
fn purge_posted_events_keeps_the_order_of_other_records_across_the_wrap() {
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    // start two slots before the end of the ring so the queued records wrap
    gsp.posted_head = (POSTED_EVENT_RING - 2) as u16;
    for (client, event) in [(1, 0xa), (2, 0xa), (1, 0xb), (1, 0xa), (3, 0xa)] {
        gsp.test_post_event(client, event);
    }
    // one event of client 1
    assert_eq!(gsp.purge_posted_events(1, Some(0xa)), 2);
    // all of client 3
    assert_eq!(gsp.purge_posted_events(3, None), 1);
    // nothing of a client without records
    assert_eq!(gsp.purge_posted_events(4, None), 0);
    let mut left = std::vec::Vec::new();
    while let Some(ev) = gsp.take_posted_event() {
        left.push((ev.client, ev.event));
    }
    assert_eq!(left, [(2, 0xa), (1, 0xb)]);
    assert!(!gsp.has_posted_events());
}

/// An `EVENT_POST_EVENT` payload (`rpc_post_event_v17_00`, no event data) for `(client, event)`.
#[cfg(test)]
fn test_post_event_payload(client: u32, event: u32) -> [u8; 0x1d] {
    let mut p = [0u8; 0x1d];
    fw::wr32(&mut p, 0x00, client).unwrap();
    fw::wr32(&mut p, 0x04, event).unwrap();
    p
}

#[cfg(test)]
#[test]
fn rpc_wait_keeps_distinct_posts_read_while_the_posted_ring_is_full() {
    let first = test_post_event_payload(2, 0x100);
    let second = test_post_event_payload(2, 0x101);
    // GSP-RM posts two events, then answers the request sent with sequence 2
    let replies: [(u32, &[u8]); 3] = [
        (function::EVENT_POST_EVENT, &first),
        (function::EVENT_POST_EVENT, &second),
        (function::GSP_RM_CONTROL, &[]),
    ];
    with_test_rm_replies(&replies, |gsp| {
        // 255 records queued across the ring's end: the first post fills the ring, the second finds it full
        gsp.posted_head = (POSTED_EVENT_RING - 2) as u16;
        for event in 0..(POSTED_EVENT_RING - 1) as u32 {
            gsp.test_post_event(1, event);
        }
        let mut rx = [0u8; 4];
        assert_eq!(
            gsp.wait(function::GSP_RM_CONTROL, 2, &mut rx, 1000),
            Ok((0, 0))
        );
        assert_eq!(usize::from(gsp.posted_count), POSTED_EVENT_RING);
        assert_eq!(gsp.posted_spill.0.len(), 1);
        let mut got = std::vec::Vec::new();
        while let Some(ev) = gsp.take_posted_event() {
            got.push((ev.client, ev.event));
        }
        let mut want: std::vec::Vec<_> = (0..(POSTED_EVENT_RING - 1) as u32)
            .map(|e| (1, e))
            .collect();
        want.extend([(2, 0x100), (2, 0x101)]);
        assert_eq!(got, want);
        assert!(!gsp.has_posted_events());
    });
}

#[cfg(test)]
#[test]
fn posted_overflow_refills_the_ring_in_order_through_takes_and_purges() {
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    gsp.posted_head = 5;
    for event in 0..POSTED_EVENT_RING as u32 {
        gsp.test_post_event(1, event);
    }
    // the ring is full: the distinct posts go to the overflow, the one identical to a queued record is absorbed
    for (client, event) in [(2, 0xa), (3, 0xa), (2, 0xb), (1, 7)] {
        gsp.test_post_event(client, event);
    }
    assert_eq!(gsp.posted_spill.0.len(), 3);
    // a take moves the oldest overflow record into the ring
    assert_eq!(
        gsp.take_posted_event().map(|ev| (ev.client, ev.event)),
        Some((1, 0))
    );
    assert_eq!(usize::from(gsp.posted_count), POSTED_EVENT_RING);
    // a purge drops from the ring and the overflow, then tops the ring up
    assert_eq!(gsp.purge_posted_events(1, Some(7)), 1);
    assert_eq!(gsp.purge_posted_events(2, None), 2);
    let mut left = std::vec::Vec::new();
    while let Some(ev) = gsp.take_posted_event() {
        left.push((ev.client, ev.event));
    }
    let mut want: std::vec::Vec<_> = (1..POSTED_EVENT_RING as u32)
        .filter(|&e| e != 7)
        .map(|e| (1, e))
        .collect();
    want.push((3, 0xa));
    assert_eq!(left, want);
    assert_eq!(gsp.posted_spill.0.len(), 0);
}

#[cfg(test)]
#[test]
fn posted_overflow_stays_within_its_live_records_through_partial_takes() {
    use crate::kernel_vec::{Heap as _, UvmHeap};
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    for event in 0..POSTED_EVENT_RING as u32 {
        gsp.test_post_event(1, event);
    }
    // three overflow records stay queued: each pass reads two more posts, and the event pass takes only two
    let mut next = 0u32;
    let mut post = |gsp: &mut Ga10xGsp, n: u32| {
        for _ in 0..n {
            gsp.test_post_event(2, next);
            next += 1;
        }
    };
    post(gsp, 3);
    let mut got = std::vec::Vec::new();
    for _ in 0..1000 {
        post(gsp, 2);
        for _ in 0..2 {
            let ev = gsp.take_posted_event().unwrap();
            got.push((ev.client, ev.event));
        }
        assert_eq!(gsp.posted_spill.0.len() - gsp.posted_spill_head, 3);
        // at most five live records: the first allocation holds them all, whatever has passed through it
        assert_eq!(gsp.posted_spill.0.cap(), UvmHeap::INITIAL_CAP);
    }
    while let Some(ev) = gsp.take_posted_event() {
        got.push((ev.client, ev.event));
    }
    let want: std::vec::Vec<_> = (0..POSTED_EVENT_RING as u32)
        .map(|e| (1, e))
        .chain((0..2003).map(|e| (2, e)))
        .collect();
    assert_eq!(got, want);
    assert_eq!(gsp.posted_spill.0.len(), 0);
}

#[cfg(test)]
#[test]
fn rpc_wait_leaves_a_post_queued_when_the_full_ring_has_no_overflow_slot() {
    let first = test_post_event_payload(2, 0x100);
    let second = test_post_event_payload(2, 0x101);
    // GSP-RM posts two events, then answers the request sent with sequence 2
    let replies: [(u32, &[u8]); 3] = [
        (function::EVENT_POST_EVENT, &first),
        (function::EVENT_POST_EVENT, &second),
        (function::GSP_RM_CONTROL, &[]),
    ];
    with_test_rm_replies(&replies, |gsp| {
        // 255 records queued: the first post fills the ring, and the overflow cannot be allocated for the second
        for event in 0..(POSTED_EVENT_RING - 1) as u32 {
            gsp.test_post_event(1, event);
        }
        let mut rx = [0u8; 4];
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(
                gsp.wait(function::GSP_RM_CONTROL, 2, &mut rx, 1000),
                Err(ENOMEM)
            );
        }
        // the second post and the reply are still in GSP-RM's queue, nothing was dropped
        assert_eq!(usize::from(gsp.posted_count), POSTED_EVENT_RING);
        assert_eq!(gsp.posted_spill.0.len(), 0);
        assert!(gsp.has_pending_msgq());
        // once the event pass has taken records, the next drain reads the post and drops the stale reply
        let mut got = std::vec::Vec::new();
        for _ in 0..2 {
            let ev = gsp.take_posted_event().unwrap();
            got.push((ev.client, ev.event));
        }
        assert_eq!(gsp.drain_events(), 1);
        assert!(!gsp.has_pending_msgq());
        while let Some(ev) = gsp.take_posted_event() {
            got.push((ev.client, ev.event));
        }
        let mut want: std::vec::Vec<_> = (0..(POSTED_EVENT_RING - 1) as u32)
            .map(|e| (1, e))
            .collect();
        want.extend([(2, 0x100), (2, 0x101)]);
        assert_eq!(got, want);
    });
}

#[cfg(test)]
#[test]
fn rpc_wait_reads_its_reply_when_the_full_ring_has_no_overflow_slot() {
    let post = test_post_event_payload(2, 0x100);
    // GSP-RM answers the request sent with sequence 0, then posts an event
    let replies: [(u32, &[u8]); 2] = [
        (function::GSP_RM_CONTROL, &[]),
        (function::EVENT_POST_EVENT, &post),
    ];
    with_test_rm_replies(&replies, |gsp| {
        for event in 0..POSTED_EVENT_RING as u32 {
            gsp.test_post_event(1, event);
        }
        let mut rx = [0u8; 4];
        {
            // no room for a post: the reply is read all the same, the post behind it is not
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(
                gsp.wait(function::GSP_RM_CONTROL, 0, &mut rx, 1000),
                Ok((0, 0))
            );
        }
        assert!(!gsp.take_stale(function::GSP_RM_CONTROL, 0));
        assert_eq!(usize::from(gsp.posted_count), POSTED_EVENT_RING);
        assert_eq!(gsp.posted_spill.0.len(), 0);
        assert!(gsp.has_pending_msgq());
        // the event pass reads the post once it has taken a record
        let mut got = std::vec::Vec::new();
        let ev = gsp.take_posted_event().unwrap();
        got.push((ev.client, ev.event));
        assert_eq!(gsp.drain_events(), 1);
        assert!(!gsp.has_pending_msgq());
        while let Some(ev) = gsp.take_posted_event() {
            got.push((ev.client, ev.event));
        }
        let mut want: std::vec::Vec<_> = (0..POSTED_EVENT_RING as u32).map(|e| (1, e)).collect();
        want.push((2, 0x100));
        assert_eq!(got, want);
    });
}

/// A 615 transport over the DMA and GSP register fixtures: the status queue linked, `records` (NVDM type, payload)
/// published in it one element each, and the posted ring full.
#[cfg(test)]
fn with_test_gmc_status<T>(records: &[(u8, &[u8])], run: impl FnOnce(&mut Ga10xGsp) -> T) -> T {
    use nv_rs_core::gpu::gsp_rpc::{MCTP_MAGIC, MCTP_MSG_HEADER_VENDOR_ID_NV};
    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_close(pci: *mut c_void) -> i32;
        fn fixture_gsp_regs(on: bool);
    }
    struct RegsOff;
    impl Drop for RegsOff {
        fn drop(&mut self) {
            unsafe { fixture_gsp_regs(false) };
        }
    }
    let pci = unsafe { fixture_pci_create() };
    assert!(!pci.is_null());
    unsafe { fixture_gsp_regs(true) };
    let _regs_off = RegsOff;
    let mut elem = std::vec![0u8; fw::MAX_ELEMENT_BYTES];
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    gsp.dma = unsafe { LinuxDma::from_owned_pci(pci, 47) }.ok().unwrap();
    gsp.elem = elem.as_mut_ptr();
    gsp.gmc = true;
    gsp.running = true;
    let (_, stat) = Ga10xGsp::stat_queue_offset_gmc();
    let size = gsp_gmc::queue::status_queue_bytes() as u32;
    gsp.shm.alloc_into(&mut gsp.dma, stat + u64::from(size)).unwrap();
    let msg = gsp_gmc::queue::element_size_min();
    let mut regs = PciRegIo(ptr::null_mut(), None);
    let r = gsp.mq.tx_create(
        &mut regs,
        gsp_gmc::queue::command_queue_bytes() as u32,
        msg,
        gsp_gmc::queue::header_align(),
        gsp_gmc::queue::element_align(),
        msgq_gmc::gsp_queue_head(0),
        msgq_gmc::gsp_queue_tail(0),
        |_| true,
    );
    assert_eq!(r, 0);
    let entry_off = 1u32 << gsp_gmc::queue::element_align();
    let their = msgq_gmc::TxHeader {
        version_major: msgq_gmc::VERSION_MAJOR,
        version_minor: 0,
        size,
        msg_size: msg,
        msg_count: (size - entry_off) / msg,
        entry_off,
    };
    let r = gsp.mq.rx_link(
        &mut regs,
        &their,
        size,
        msg,
        msgq_gmc::gsp_msgq_head(0),
        msgq_gmc::gsp_msgq_tail(0),
    );
    assert_eq!(r, 0);
    for (i, &(nvdm_type, payload)) in records.iter().enumerate() {
        let len = ELEM_PAYLOAD + payload.len();
        let mut rec = std::vec![0u8; len];
        fw::wr32(&mut rec, 0, MCTP_MAGIC).unwrap();
        fw::wr32(&mut rec, 4, len as u32).unwrap();
        fw::wr32(&mut rec, 8, 1).unwrap(); // MCTP_HEADER_VERSION
        fw::wr32(&mut rec, 12, (MCTP_MSG_HEADER_VENDOR_ID_NV << 8) | (u32::from(nvdm_type) << 24)).unwrap();
        rec[ELEM_PAYLOAD..].copy_from_slice(payload);
        let off = stat + u64::from(entry_off + i as u32 * msg);
        gsp.shm.write(&mut gsp.dma, off, &rec).unwrap();
    }
    Regs(ptr::null_mut()).wr(msgq_gmc::gsp_msgq_head(0), records.len() as u32);
    for event in 0..POSTED_EVENT_RING as u32 {
        gsp.test_post_event(1, event);
    }

    let result = run(gsp);
    gsp.shm.free(&mut gsp.dma);
    assert!(gsp.dma.close_in_place().is_ok());
    drop(state);
    assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    result
}

/// An RM RPC header (`rpc_message_header_v`) for a 615 status record: `function` at 12, `sequence` at 24.
#[cfg(test)]
fn test_gmc_rpc_header(function: u32, sequence: u32) -> [u8; 32] {
    let mut p = [0u8; 32];
    fw::wr32(&mut p, 12, function).unwrap();
    fw::wr32(&mut p, 24, sequence).unwrap();
    p
}

#[cfg(test)]
#[test]
fn gmc_drain_reads_the_awaited_reply_when_the_full_ring_has_no_overflow_slot() {
    use nv_rs_core::gpu::gsp_rpc::NVDM_TYPE_RM_RPC as RM_RPC;
    let reply = test_gmc_rpc_header(function::GSP_RM_CONTROL, 5);
    let post = test_gmc_rpc_header(function::EVENT_POST_EVENT, 0);
    // GSP-RM answers the request sent with sequence 5, then posts an event
    with_test_gmc_status(&[(RM_RPC, &reply), (RM_RPC, &post)], |gsp| {
        let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
        // no room for a post: the awaited reply is read all the same
        let mut out = DrainOut::default();
        assert_eq!(
            gsp.drain_gmc(function::GSP_RM_CONTROL, 5, u64::MAX, &mut out),
            Ok(true)
        );
        assert_eq!(out.records, 1);
        assert!(gsp.has_pending_msgq());
        // the post behind it is not: the next awaited drain ends before it, and it stays queued
        let mut out = DrainOut::default();
        assert_eq!(
            gsp.drain_gmc(function::GSP_RM_CONTROL, 6, u64::MAX, &mut out),
            Err(ENOMEM)
        );
        assert_eq!(out.records, 0);
        assert!(gsp.has_pending_msgq());
        assert_eq!(usize::from(gsp.posted_count), POSTED_EVENT_RING);
        assert_eq!(gsp.posted_spill.0.len(), 0);
    });
}

#[cfg(test)]
#[test]
fn fini_prints_the_xids_a_failed_boot_queued() {
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    gsp.suspend_gen = 1;
    // rpc_os_error_log_v17_00 of Xid 79 without a channel, as an init RPC wait reads it while the slot is BOOTING
    let mut p = [0u8; 0x20];
    fw::wr32(&mut p, 0x00, 79).unwrap();
    fw::wr32(&mut p, 0x0c, u32::MAX).unwrap();
    p[0x10..0x15].copy_from_slice(b"boot\0");
    let log = gsp_xid::OsErrorLog::parse(&p).unwrap();
    assert_eq!(gsp.xid.push_os_error_log(&log), gsp_xid::LogPush::Queued);
    assert!(gsp.fini().dma_closed);
    assert!(gsp.xid.front().is_none());
}

#[cfg(test)]
#[test]
fn teardown_prints_an_empty_error_log_still_waiting_for_its_rc() {
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    gsp.suspend_gen = 1;
    let last_xid_line = || {
        let mut line = [0u8; gsp_xid::LINE_BYTES];
        let n = unsafe { nv_rs_test_last_xid_line(line.as_mut_ptr(), line.len() as u32) };
        std::vec::Vec::from(&line[..n as usize])
    };
    // rpc_os_error_log_v17_00 of Xid 31 on ChID 8 with an empty errString
    let mut p = [0u8; 0x20];
    fw::wr32(&mut p, 0x00, 31).unwrap();
    fw::wr32(&mut p, 0x08, 1).unwrap();
    fw::wr32(&mut p, 0x0c, 8).unwrap();
    let empty = gsp_xid::OsErrorLog::parse(&p).unwrap();
    let _ = last_xid_line();
    // a print pass leaves it queued for its RC, a draining pass prints it as it is
    assert_eq!(gsp.xid.push_os_error_log(&empty), gsp_xid::LogPush::Queued);
    gsp.log_xids(0x0000_0100, false, |_| None);
    assert!(gsp.xid.front().is_some());
    assert_eq!(last_xid_line(), b"");
    gsp.log_xids(0x0000_0100, true, |_| None);
    assert!(gsp.xid.front().is_none());
    assert_eq!(last_xid_line(), b"NVRM: Xid (PCI:0000:01:00): 31, ");
    // its RC, after the line printed, adds none
    let mut rc = [0u8; 0x30];
    fw::wr32(&mut rc, 0x04, 8).unwrap();
    fw::wr32(&mut rc, 0x10, 31).unwrap();
    assert!(!gsp.xid.push_rc_triggered(&gsp_xid::RcTriggered::parse(&rc).unwrap()));
    // the teardown prints one that a pass held
    assert_eq!(gsp.xid.push_os_error_log(&empty), gsp_xid::LogPush::Queued);
    gsp.log_xids(0x0000_0100, false, |_| None);
    assert_eq!(last_xid_line(), b"");
    assert!(gsp.fini().dma_closed);
    assert!(gsp.xid.front().is_none());
    assert_eq!(last_xid_line(), b"NVRM: Xid (PCI:ffff:ff:ff): 31, ");
}

#[cfg(test)]
unsafe extern "C" {
    /// The last line `nv_rs_ga10x_text` printed since the previous call (tests/kernel-unit/ffi.c), 0 bytes for none.
    fn nv_rs_test_last_text_line(out: *mut u8, len: u32) -> u32;
    /// The last line `nv_rs_ga10x_xid` printed since the previous call (tests/kernel-unit/ffi.c), 0 bytes for none.
    fn nv_rs_test_last_xid_line(out: *mut u8, len: u32) -> u32;
}

#[cfg(test)]
#[test]
fn late_error_log_of_a_printed_rc_keeps_its_text_off_the_xid_lines() {
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    let last_text = || {
        let mut line = [0u8; 512];
        let n = unsafe { nv_rs_test_last_text_line(line.as_mut_ptr(), line.len() as u32) };
        std::vec::Vec::from(&line[..n as usize])
    };
    let last_xid_line = || {
        let mut line = [0u8; gsp_xid::LINE_BYTES];
        let n = unsafe { nv_rs_test_last_xid_line(line.as_mut_ptr(), line.len() as u32) };
        std::vec::Vec::from(&line[..n as usize])
    };
    let fallback = b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000000";
    let mut rc = [0u8; 0x30];
    fw::wr32(&mut rc, 0x04, 8).unwrap();
    fw::wr32(&mut rc, 0x10, 31).unwrap();
    let rc = gsp_xid::RcTriggered::parse(&rc).unwrap();
    // rpc_os_error_log_v17_00 of the same (Xid, ChID), runlist 1
    let mut p = [0u8; 0x20];
    fw::wr32(&mut p, 0x00, 31).unwrap();
    fw::wr32(&mut p, 0x08, 1).unwrap();
    fw::wr32(&mut p, 0x0c, 8).unwrap();
    let empty = p;
    p[0x10..0x15].copy_from_slice(b"late\0");
    let log = gsp_xid::OsErrorLog::parse(&p).unwrap();
    let empty = gsp_xid::OsErrorLog::parse(&empty).unwrap();
    let _ = last_text();
    let _ = last_xid_line();

    // the RC printed its fallback line before its log came: the log adds no Xid line and its text is kept
    assert!(gsp.xid.push_rc_triggered(&rc));
    gsp.log_xids(0x0000_0100, false, |_| None);
    assert_eq!(last_xid_line(), fallback);
    gsp.os_error_log(&log);
    assert!(gsp.xid.front().is_none());
    assert_eq!(last_xid_line(), b"");
    assert_eq!(
        last_text(),
        b"ga10x: GSP-RM error log of a printed Xid: Xid, previous Xid, chid 31 0 8: late"
    );
    // an empty late log has nothing to keep
    assert!(gsp.xid.push_rc_triggered(&rc));
    gsp.log_xids(0x0000_0100, false, |_| None);
    assert_eq!(last_xid_line(), fallback);
    gsp.os_error_log(&empty);
    assert!(gsp.xid.front().is_none());
    assert_eq!(last_xid_line(), b"");
    assert_eq!(last_text(), b"");
    // a log whose RC is still queued gives that report its Xid line, not a text line
    assert!(gsp.xid.push_rc_triggered(&rc));
    gsp.os_error_log(&log);
    assert!(gsp.xid.front().is_some());
    assert_eq!(last_xid_line(), b"");
    assert_eq!(last_text(), b"");
}

#[cfg(test)]
#[test]
fn stale_prelaunch_cleanup_retains_programmed_flush_dma() {
    let mut state = alloc_state().unwrap();
    let gsp = state.get();
    gsp.suspend_gen = 1;
    assert!(gsp.fini().dma_closed);

    gsp.sysmem_flush.live = true;
    gsp.sysmem_flush_programmed = true;
    assert!(!gsp.fini().dma_closed);
    assert!(gsp.sysmem_flush.live);
}

pub(crate) struct BootFailure {
    pub error: i32,
    pub dma_leaked: bool,
    pub pending_hbm: u32,
    pub launch_reached: bool,
    pub retained: Option<Heap<Ga10xGsp>>,
}

/// Boots GSP-RM using the zeroed state from [`alloc_state`]. On failure the caller
/// retains any DMA owner still holding the PCI lease and any unrestored GA100 HBM baseline.
pub(crate) fn boot(
    mut h: Heap<Ga10xGsp>,
    pci: *mut c_void,
    suspend_gen: u64,
) -> Result<Heap<Ga10xGsp>, BootFailure> {
    let g = h.get();
    Ga10xGsp::new_into(g, pci);
    g.suspend_gen = suspend_gen;
    g.gmc = gmc_active();
    if g.gmc {
        note(
            pci,
            b"gmc: GSP-RM of the driver profile (ga10x_gsp_rm) with its RM API\0",
            0,
            0,
            0,
            0,
        );
    }
    // master's `gsp_abi` picks the firmware and the framing of gsp_bringup's path; this one boots a 580 GSP-RM
    // (580.196.07 on TU102 / TU116 / GA102 when driver_version is 580.196.07, else 580.178.04; its .fwversion is
    // checked) or, with ga10x_gsp_rm=615, GSP-RM 615.71.09, and speaks that ABI whatever `gsp_abi` says
    if crate::gsp_bringup::gsp_abi() != nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R580 {
        note(
            pci,
            b"GSP-RM 580 (gsp_abi is for gsp_bringup's path, not this one; driver_version picks 580.178.04 or 580.196.07)\0",
            0,
            0,
            0,
            0,
        );
    }
    let boot_id = nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(g.regs.rd(0), g.regs.rd(0xa00));
    let family = GspFirmwareChipFamily::from_boot_id(&boot_id);
    if fw::uses_tu_falcons(family) && (g.rd(0x1f_a828) >> 4) != 0 {
        error(
            pci,
            b"WPR2 already up at attach: refusing before DMA setup (lo, hi)\0",
            u64::from(g.rd(0x1f_a824)),
            u64::from(g.rd(0x1f_a828)),
            0,
            0,
        );
        return Err(BootFailure {
            error: EBUSY,
            dma_leaked: false,
            pending_hbm: 0,
            launch_reached: false,
            retained: None,
        });
    }
    // GA10x addresses 47 bits. nvdriver's probe holds the device at 32 bits for its lifetime: widen the streaming
    // mask first, or the system memory of every client (mapped per page with the DMA API) would be bounced through
    // swiotlb. The coherent mask stays at the probe's width, so our own buffers come from below 4 GiB (a 47-bit context
    // is refused while the probe's 32-bit lease holds: the 32-bit one is taken then).
    let widen = unsafe { nv_rs_pci_widen_dma(pci, 47) };
    if widen != 0 {
        error(
            pci,
            b"DMA mask not widened to 47 bits (error): staying at the probe's\0",
            widen as u64,
            0,
            0,
            0,
        );
    }
    let dma = match unsafe { LinuxDma::from_owned_pci(pci, 47) } {
        Ok(d) => Ok(d),
        Err(e) if e.0 == EBUSY => unsafe { LinuxDma::from_owned_pci(pci, 32) },
        Err(e) => Err(e),
    };
    g.dma = dma.map_err(|e| {
        error(pci, b"DMA context\0", e.0 as u64, 0, 0, 0);
        BootFailure {
            error: e.0,
            dma_leaked: false,
            pending_hbm: 0,
            launch_reached: false,
            retained: None,
        }
    })?;
    g.dma_open = true;
    g.begin_provenance();
    // Turing turns bus mastering on only once FWSEC-FRTS is about to run (`fwsec_frts`), so a refusal before it
    // leaves the device as it was
    let r = if !fw::is_turing(family) {
        unsafe { g.bus_master.enable(pci) }
    } else {
        Ok(())
    }
    .and_then(|()| g.init())
    .and_then(|()| g.boot());
    if let Err(e) = r {
        error(pci, b"boot failed\0", e as u64, 0, 0, 0);
        let launch_reached = g.launch_reached;
        #[cfg(not(test))]
        let _node_guard = crate::gsp_bringup::NodeLockGuard::acquire();
        let fini = g.fini();
        let dma_leaked = !fini.dma_closed;
        let retained = (dma_leaked && !g.abandon_dma_pci()).then_some(h);
        return Err(BootFailure {
            error: e,
            dma_leaked,
            pending_hbm: fini.pending_hbm_baseline,
            launch_reached,
            retained,
        });
    }
    Ok(h)
}

#[cfg(test)]
#[test]
fn build_system_info_gmc_wires_pcie_corelogic_and_bif_fields() {
    let info = PciInfo {
        bar: [0xfe00_0000, 0x10_0000_0000, 0, 0x12_0000_0000, 0, 0],
        bar_len: [0x100_0000, 0x1_0000_0000, 0, 0x200_0000, 0, 0],
        vendor: 0x10de,
        device: 0x2704,
        subsystem_vendor: 0x10de,
        subsystem_device: 0x16bc,
        revision: 0xa1,
        flr_supported: 1,
        bar0_64b: 1,
        behind_bridge: 1,
        dev_id: 0x0100,
        max_user_va: 0x0000_7fff_ffff_f000,
        page_size: 4096,
        domain: 0,
        link_cap: 0x0043_e844,
        hypervisor_type: 3, // KVM
        is_passthru: 1,
        upstream_l0s_unsupported: 1,
        upstream_l1_unsupported: 1,
        upstream_address_valid: 1,
        fhb_revision_id: 0x07,
        fhb_device_id: 0x14d8,
        fhb_vendor_id: 0x1022,
        fhb_subdevice_id: 0x14d8,
        fhb_subvendor_id: 0x1022,
        primary_vga: 1,
        console_fb_size: 0x0100_0000,
        pf0_device_control2: 0x0000_0050,
        chipset_l1ss_enable: 0x0000_000f,
        pcie_atomics_cpl_dev_cap_mask: 0x7f,
        pcie_atomics_op_mask: 0x7,
        ..PciInfo::default()
    };
    let s = Ga10xGsp::build_system_info_gmc(&info, GspFirmwareChipFamily::Ad10x, true);
    assert!(s.gpu_behind_bridge);
    assert!(s.upstream_l0s_unsupported);
    assert!(s.upstream_l1_unsupported);
    assert!(s.upstream_address_valid);
    assert_eq!(s.hypervisor_type, 3);
    assert!(s.is_passthru);
    assert!(s.is_primary);
    assert_eq!(
        s.console_mem_size,
        gsp_gmc::reserved_console_size(info.console_fb_size, true)
    );
    let bif = s.bif.expect("bif populated");
    assert_eq!(bif.pf0_device_control2, 0x0000_0050);
    assert_eq!(bif.chipset_l1ss_enable, 0x0000_000f);
    assert_eq!(bif.pcie_atomics_cpl_dev_cap_mask, 0x7f);
    assert_eq!(bif.pcie_atomics_op_mask, 0x7);
    assert_eq!(bif.link_cap, 0x0043_e844);
    assert!(bif.flr_supported);
    assert!(bif.bar0_64b_supported);
    let cl = s.core_logic.expect("core_logic populated");
    assert_eq!(cl.flags, 1);
    assert_eq!(cl.fhb.vendor_id, 0x1022);
    assert_eq!(cl.fhb.device_id, 0x14d8);
    assert_eq!(cl.fhb.subvendor_id, 0x1022);
    assert_eq!(cl.fhb.subdevice_id, 0x14d8);
    assert_eq!(cl.fhb.revision_id, 0x07);

    // Clamping of out-of-range hypervisor_type to OS_HYPERVISOR_UNKNOWN.
    let mut bare = info;
    bare.hypervisor_type = 99;
    let s_bare = Ga10xGsp::build_system_info_gmc(&bare, GspFirmwareChipFamily::Ad10x, false);
    assert_eq!(s_bare.hypervisor_type, OS_HYPERVISOR_UNKNOWN);

    // Encodes cleanly through gsp_gmc::encode_system_info into a standard NVKV buffer.
    let mut buf = [0u8; 4096];
    let words = gsp_gmc::encode_system_info(&mut buf, &s).expect("encode_system_info");
    assert!(words > 16);
}

#[cfg(test)]
mod tests {
    use super::rpc_spin_should_continue;

    #[test]
    fn rpc_spin_policy_respects_50us_contended_and_200us_uncontended_ceilings() {
        assert!(rpc_spin_should_continue(0, false));
        assert!(rpc_spin_should_continue(0, true));
        assert!(rpc_spin_should_continue(49_999, true));
        assert!(!rpc_spin_should_continue(50_000, true));
        assert!(rpc_spin_should_continue(50_000, false));
        assert!(rpc_spin_should_continue(199_999, false));
        assert!(!rpc_spin_should_continue(199_999, true));
        assert!(!rpc_spin_should_continue(200_000, false));
        assert!(!rpc_spin_should_continue(200_000, true));
    }
}
