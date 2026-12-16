//! GA102/GA106 HS-Falcon FWSEC/Booter & R620 `GSP_INIT` live boot path and FB topology probe.
//!
//! Implements the clean-room GA102/GA106 GSP-RM boot pipeline sliced from PR #363:
//! - VBIOS FWSEC-FRTS (`ensure_wpr2_frts_ga102`) and FWSEC-SB (`run_fwsec_sb_ga102`) on GSP Falcon
//! - SEC2 HS Booter Load/Unload preparation (`prepare_booter_dma_into`, `GspBootPack`)
//! - Radix3 firmware/ucodes DMA (`Radix3Owned`) and shared sysmem message queue (`SharedQueueOwned`)
//! - R620 `GMCAPI_CMD_GSP_INIT` (`0x0001_0001`) + async `EXEC_GENERIC_BOOTLOADER` /
//!   `EXEC_HS_BINARY` / `GSP_RUN_CPU_SEQUENCER` handshake (`run_gsp_init_620_live`)
//! - Synchronous R620/R580 sysmem RPC transport (`sysmem_rpc_call` / `sysmem_rpc_call_tracked`)
//! - Post-boot FB topology probe via RM control `0x2080_1303` (`probe_gsp_fb_topology`)
//! - LibOS ring log tail dumper (`dump_libos_log_tail`)

#![cfg_attr(test, allow(dead_code))]

use crate::{
    dma::LinuxDma,
    firmware_pack::{self, RequestError, Requested},
    gpu::{GpuLease, LockedGpuRegisters},
};
use core::{
    ffi::c_void,
    mem,
    ptr::{self, NonNull},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        chip_arch::{ArchFamily, BootId},
        ga10x_gsp::{classify_booter_unload, BooterUnloadOutcome},
        gsp_boot::{
            calculate_wpr_heap_size, init_wpr_meta_tu102, program_libos_boot_args_addr, riscv_reg,
            verify_frts_wpr2, GspFirmwareChipFamily, GspFwWprMeta, Tu102WprInputs,
        },
        gsp_hs_falcon::{
            decode_usable_fb_size_gp102, execute_hs_falcon_ga102,
            handle_exec_generic_bootloader_ga102, handle_exec_hs_binary_ga102, is_debug_mode_ga100,
            is_riscv_active_ga102, pack_kind, parse_fwsec_from_vbios, patch_booter_signature,
            patch_fwsec_frts_image, patch_fwsec_sb_image, read_gsp_ucode_fuse_version_ga100,
            read_sec2_ucode_fuse_version_ga100, reset_falcon_ga102, reset_into_riscv_ga102,
            BooterHeader, BooterPatchMeta, FalconRegs, GenericBlDesc, GspBootPack,
            GspLoadExecGenericBootloaderParams, GspLoadExecHsBinaryParams, HsFalconExecError,
            HsFalconExecParams, HsFalconOutcome, RiscvBootDesc, flcn_off,
        },
        gsp_image::{self, GspFirmware, GspFwRelease},
        gsp_msgq::{
            execute_gsp_sequencer_core_op, init_libos_log_page_table, write_gsp_rm_init_args,
            write_gsp_rm_init_args_620, write_libos_init_args_v3, write_libos_init_args_v3_620,
            GspStaticInfo, GspSystemInfoParams, SysmemGspQueue, GSP_CMDQ_BYTES, GSP_CMDQ_OFFSET,
            GSP_OOM_REPORT_BYTES, GSP_QUEUE_ELEM_SIZE_MAX_620, GSP_SHARED_QUEUE_BYTES,
            GSP_SHARED_QUEUE_BYTES_620, GSP_SHARED_QUEUE_PAGES_620, GSP_STATQ_BYTES,
            GSP_STATQ_BYTES_620, GSP_STATQ_OFFSET, GSP_STATIC_INFO_BYTES, LIBOS3_LOGINIT_BYTES,
            LIBOS3_SMALL_LOG_BYTES, LIBOS_LOG_BUFFER_BYTES, MSG_580_PAYLOAD_OFFSET,
            MSG_620_NVDM_PAYLOAD_OFFSET, MSG_620_RPC_PAYLOAD_OFFSET, RM_STATE_MONITOR_BYTES,
        },
        gsp_rpc::{
            event, func, gmcapi_cmd, ContinuationAssembler, GmcApiHeader, GspAbiVersion,
            GspUnlockRegistryConfig, RmControlHeader, RpcHeader, UnloadingGuestDriverPayload,
            GMCAPI_HEADER_BYTES, MSG_ELEM_HDR_620_NO_ENC, MSG_PAGE_BYTES, NVDM_TYPE_GMCAPI,
            NVDM_TYPE_RM_RPC, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_HEAD_0, NV_PGSP_QUEUE_HEAD_0,
            RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES, RPC_MAX_LENGTH,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        },
        gsp_sequencer::{execute_rpc_sequencer, SequencerHost},
        nvkv::{host_arch, R620GspStaticConfig, R620SystemInfo},
        registers::RegisterIo,
    },
    le::idx,
    rmapi::gpu::FbTopology,
};

use super::{
    gsp_abi, nv_rs_bringup_note, nv_rs_clock_store_alloc, nv_rs_clock_store_free,
    nv_rs_disable_ecc, nv_rs_dyn_bar1_p2p, nv_rs_firmware_release, nv_rs_os_busy_us,
    nv_rs_pci_gpu_id, nv_rs_pci_read32, nv_rs_pci_write32, nv_rs_unlock_ada_tensor,
    nv_rs_unpriv_profiling, nv_rs_ada_tensor_unlock_log, nv_rs_rmapi_set_tensor_fp32_rate,
    GSP_BOOT_POLL_ITERS, GSP_DEFAULT_FB_SIZE, GSP_MAX_RPC_PAYLOAD, GSP_RPC_POLL_ITERS,
    GSP_WPR_META_DMA_BYTES, NOTE_GSP_FW_STATUS, NOTE_GSP_SEQ_CMDS, NOTE_GSP_STAGE,
};

const GA102_SCRATCH_BYTES: usize = GSP_QUEUE_ELEM_SIZE_MAX_620;
const REG_PFB_CSTATUS: u32 = 0x0010_0ce0;
const REG_PFB_NISO_FLUSH_SYSMEM_ADDR: u32 = 0x0010_0c10;
const REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: u32 = 0x0010_0c40;
const REG_PDISP_VGA_WORKSPACE_BASE: u32 = 0x0062_5f04;
const VBIOS_MAX_BYTES: usize = 0x10_0000;
const R620_MAX_STATIC_INFO_BYTES: u32 = 48 * 1024;
const SEC2_BL_IMG_MAX_BYTES: usize = 0x4000;
const GSP_RPC_MAX_RX_PACKETS: u32 = 4096;
const EBUSY: i32 = -16;

static mut GSP_BOOT_FW_BUF: [u8; 256] = [0; 256];
static mut GSP_BOOT_FW_LEN: usize = 0;

/// Optional module-parameter override for the `NVRSGB01` boot firmware pack path.
#[allow(dead_code)]
pub fn set_gsp_boot_fw_override(path: &[u8]) {
    let n = path.len().min(255);
    unsafe {
        let dst = ptr::addr_of_mut!(GSP_BOOT_FW_BUF).cast::<u8>();
        let mut i = 0usize;
        while i < n {
            ptr::write_volatile(dst.add(i), path[i]);
            i += 1;
        }
        ptr::write_volatile(dst.add(n), 0);
        *ptr::addr_of_mut!(GSP_BOOT_FW_LEN) = n;
    }
}

/// C-ABI PCI metadata returned by `nv_rs_gsp_pci_info` (`kernel-open/nvidia/gsp_dma_adapter.h`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct GspPciInfo {
    pub bar0_phys: u64,
    pub bar1_phys: u64,
    pub bar2_phys: u64,
    pub max_user_va: u64,
    pub host_page_size: u64,
    pub domain: u32,
    pub vendor_id: u16,
    pub device_id: u16,
    pub subvendor_id: u16,
    pub subdevice_id: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub revision_id: u8,
    pub is_primary: u8,
    pub pad: [u8; 3],
}

unsafe extern "C" {
    fn nv_rs_gsp_radix3_alloc(
        pci: *mut c_void,
        fw_bytes: *const u8,
        fw_len: usize,
        out_lvl0_dma: *mut u64,
        out_handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_gsp_radix3_free(handle: *mut c_void);
    fn nv_rs_gsp_radix3_abandon_pci(handle: *mut c_void);

    fn nv_rs_gsp_queue_alloc(
        pci: *mut c_void,
        cmdq_bytes: u32,
        statq_bytes: u32,
        out_pt_dma: *mut u64,
        out_vmap: *mut *mut u8,
        out_total_bytes: *mut usize,
        out_pt_entries: *mut u32,
        out_handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_gsp_queue_sync_write(handle: *mut c_void);
    fn nv_rs_gsp_queue_sync_write_range(handle: *mut c_void, byte_off: usize, len: usize);
    fn nv_rs_gsp_queue_sync_page(handle: *mut c_void, byte_off: usize);
    fn nv_rs_gsp_queue_sync_read(handle: *mut c_void);
    fn nv_rs_gsp_queue_sync_read_range(handle: *mut c_void, byte_off: usize, len: usize);
    fn nv_rs_gsp_queue_free(handle: *mut c_void);
    fn nv_rs_gsp_queue_abandon_pci(handle: *mut c_void);

    fn nv_rs_gsp_pci_info(pci: *mut c_void, out: *mut GspPciInfo) -> i32;
    fn nv_rs_gsp_read_vbios(
        pci: *mut c_void,
        dst: *mut u8,
        max_bytes: usize,
        out_bytes: *mut usize,
    ) -> i32;
    fn nv_rs_gsp_log(pci: *mut c_void, stage: u32, a: u32, b: u32);
}

#[inline]
fn log_dma_addr(pci: *mut c_void, stage: u32, addr: u64) {
    unsafe { nv_rs_gsp_log(pci, stage, (addr >> 32) as u32, addr as u32) };
}

#[inline(never)]
pub(crate) fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus::OK => 0,
        NvStatus::NOT_SUPPORTED => -95,
        NvStatus::INVALID_ARGUMENT => -22,
        NvStatus(0x65) => -110,
        _ => -5,
    }
}

/// Returns the ordered `NVRSGB01` boot-pack firmware search candidates for `family`.
pub(crate) fn boot_pack_candidates(family: GspFirmwareChipFamily) -> [&'static [u8]; 3] {
    match family {
        GspFirmwareChipFamily::Tu10x => [
            b"nvidia/nvdriver/tu102_boot.fw\0",
            b"nvidia-rs/620.73.04/tu102_boot.fw\0",
            b"nvidia-rs/580.178.04/tu102_boot.fw\0",
        ],
        GspFirmwareChipFamily::Tu11x => [
            b"nvidia/nvdriver/tu116_boot.fw\0",
            b"nvidia-rs/620.73.04/tu116_boot.fw\0",
            b"nvidia-rs/580.178.04/tu116_boot.fw\0",
        ],
        GspFirmwareChipFamily::Ga100 => [
            b"nvidia/nvdriver/ga100_boot.fw\0",
            b"nvidia-rs/620.73.04/ga100_boot.fw\0",
            b"nvidia-rs/580.178.04/ga100_boot.fw\0",
        ],
        GspFirmwareChipFamily::Ad10x => [
            b"nvidia/nvdriver/ad102_boot.fw\0",
            b"nvidia-rs/620.73.04/ad102_boot.fw\0",
            b"nvidia-rs/580.178.04/ad102_boot.fw\0",
        ],
        _ => [
            b"nvidia/nvdriver/ga102_boot.fw\0",
            b"nvidia-rs/620.73.04/ga102_boot.fw\0",
            b"nvidia-rs/580.178.04/ga102_boot.fw\0",
        ],
    }
}

/// Owned Linux `request_firmware` image for GSP ELF, R620 ucodes, and `NVRSGB01` boot packs.
pub(crate) struct LoadedFirmware {
    handle: NonNull<c_void>,
    data: NonNull<u8>,
    size: usize,
}

impl LoadedFirmware {
    unsafe fn request_name(pci: *mut c_void, name: &[u8]) -> Result<Self, i32> {
        let Requested { handle, data, size } =
            unsafe { firmware_pack::request_cstr(pci, name.as_ptr()) }
                .map_err(RequestError::errno)?;
        Ok(Self { handle, data, size })
    }

    pub(crate) fn request_gsp_with<T>(
        abi: GspAbiVersion,
        family: GspFirmwareChipFamily,
        ver_hint: &[u8],
        mut request: impl FnMut(&[u8]) -> Result<T, i32>,
    ) -> Result<(T, Option<T>, GspAbiVersion, GspFwRelease), i32> {
        let mut last = -95;
        for release in gsp_image::releases_for_abi_with_hint(abi, ver_hint)
            .into_iter()
            .flatten()
        {
            let Some(name) = gsp_image::firmware_filename_cstr_for_release(family, release) else {
                continue;
            };
            match request(name) {
                Ok(fw) => {
                    if abi == GspAbiVersion::R620 {
                        let Some(uc_name) =
                            gsp_image::ucodes_filename_cstr_for_release(family, release)
                        else {
                            continue;
                        };
                        match request(uc_name) {
                            Ok(uc) => return Ok((fw, Some(uc), abi, release)),
                            Err(err) => {
                                last = err;
                                continue;
                            }
                        }
                    }
                    return Ok((fw, None, abi, release));
                }
                Err(err) => last = err,
            }
        }
        Err(last)
    }

    pub(crate) unsafe fn request_gsp(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
    ) -> Result<(Self, Option<Self>, GspAbiVersion, GspFwRelease), i32> {
        let abi = gsp_abi();
        let mut ver_buf = [0u8; 64];
        let ver_len = nv_rs_core::rmapi::client::copy_configured_driver_version(&mut ver_buf);
        Self::request_gsp_with(abi, family, &ver_buf[..ver_len], |name| unsafe {
            Self::request_name(pci, name)
        })
    }

    pub(crate) unsafe fn request_boot_pack(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
    ) -> Result<Self, i32> {
        unsafe {
            let ov_len = *ptr::addr_of!(GSP_BOOT_FW_LEN);
            if ov_len > 0 {
                let ov = core::slice::from_raw_parts(
                    ptr::addr_of!(GSP_BOOT_FW_BUF).cast::<u8>(),
                    ov_len + 1,
                );
                return Self::request_name(pci, ov);
            }
            let mut last = -2;
            for cand in boot_pack_candidates(family) {
                match Self::request_name(pci, cand) {
                    Ok(fw) => return Ok(fw),
                    Err(e) => last = e,
                }
            }
            Err(last)
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }
}

impl Drop for LoadedFirmware {
    fn drop(&mut self) {
        unsafe { nv_rs_firmware_release(self.handle.as_ptr()) };
    }
}

/// Owned 3-level Radix3 DMA page-table allocation backed by `gsp_dma_adapter.c`.
pub(crate) struct Radix3Owned {
    handle: *mut c_void,
    pub lvl0_dma: u64,
}

impl Radix3Owned {
    pub(crate) fn allocate(pci: *mut c_void, fwimage: &[u8]) -> Result<Self, i32> {
        let mut lvl0_dma = 0u64;
        let mut handle = ptr::null_mut();
        let err = unsafe {
            nv_rs_gsp_radix3_alloc(
                pci,
                fwimage.as_ptr(),
                fwimage.len(),
                &mut lvl0_dma,
                &mut handle,
            )
        };
        if err != 0 || handle.is_null() {
            return Err(if err != 0 { err } else { -12 });
        }
        Ok(Self { handle, lvl0_dma })
    }

    pub(crate) fn abandon_pci(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            unsafe { nv_rs_gsp_radix3_abandon_pci(h) };
        }
    }
}

impl Drop for Radix3Owned {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            unsafe { nv_rs_gsp_radix3_free(h) };
        }
    }
}

/// Owned shared sysmem command/status queue backed by `gsp_dma_adapter.c`.
pub(crate) struct SharedQueueOwned {
    pub handle: *mut c_void,
    pub pt_dma: u64,
    vmap: *mut u8,
    total_bytes: usize,
    pub pt_entries: u32,
}

impl SharedQueueOwned {
    pub(crate) const fn empty() -> Self {
        Self {
            handle: ptr::null_mut(),
            pt_dma: 0,
            vmap: ptr::null_mut(),
            total_bytes: 0,
            pt_entries: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_slice(buf: &mut [u8]) -> Self {
        Self {
            handle: ptr::null_mut(),
            pt_dma: 0,
            vmap: buf.as_mut_ptr(),
            total_bytes: buf.len(),
            pt_entries: 0,
        }
    }

    pub(crate) fn allocate(pci: *mut c_void, abi: GspAbiVersion) -> Result<Self, i32> {
        let (statq_bytes, min_total) = match abi {
            GspAbiVersion::R620 => (GSP_STATQ_BYTES_620 as u32, GSP_SHARED_QUEUE_BYTES_620),
            GspAbiVersion::R580 => (GSP_STATQ_BYTES as u32, GSP_SHARED_QUEUE_BYTES),
        };
        let mut q = Self::empty();
        let err = unsafe {
            nv_rs_gsp_queue_alloc(
                pci,
                GSP_CMDQ_BYTES as u32,
                statq_bytes,
                &mut q.pt_dma,
                &mut q.vmap,
                &mut q.total_bytes,
                &mut q.pt_entries,
                &mut q.handle,
            )
        };
        if err != 0 || q.handle.is_null() || q.vmap.is_null() || q.total_bytes < min_total {
            q.free_now();
            return Err(if err != 0 { err } else { -12 });
        }
        Ok(q)
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.vmap, self.total_bytes) }
    }

    pub(crate) fn sync_write(&self) {
        if !self.handle.is_null() {
            unsafe { nv_rs_gsp_queue_sync_write(self.handle) };
        }
    }

    pub(crate) fn free_now(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            self.vmap = ptr::null_mut();
            self.total_bytes = 0;
            unsafe { nv_rs_gsp_queue_free(h) };
        }
    }

    pub(crate) fn abandon_pci(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            self.vmap = ptr::null_mut();
            self.total_bytes = 0;
            unsafe { nv_rs_gsp_queue_abandon_pci(h) };
        }
    }
}

impl Drop for SharedQueueOwned {
    fn drop(&mut self) {
        self.free_now();
    }
}

struct HeapBuf {
    ptr: NonNull<u8>,
    len: usize,
}

impl HeapBuf {
    fn allocate(len: usize) -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(len) }.cast::<u8>();
        NonNull::new(raw).map(|ptr| Self { ptr, len }).ok_or(-12)
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for HeapBuf {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.ptr.as_ptr().cast()) };
    }
}

pub(crate) struct DmaBuffer {
    backing: Backing,
    mapping: DeviceMapping,
}

impl DmaBuffer {
    fn allocate(dma: &mut LinuxDma, bytes: u64) -> Result<Self, i32> {
        let aligned = (bytes.max(0x1000) + 0xfff) & !0xfff;
        let backing = dma.allocate(aligned, 0x1000).map_err(|e| e.0)?;
        let mapping = match dma.map(&backing) {
            Ok(m) => m,
            Err(e) => {
                let _ = dma.release(&backing);
                return Err(e.0);
            }
        };
        Ok(Self { backing, mapping })
    }

    fn write_all(&self, dma: &mut LinuxDma, data: &[u8]) -> Result<(), i32> {
        unsafe { dma.write_backing(&self.backing, 0, data).map_err(|e| e.0)? };
        dma.flush_backing(&self.backing).map_err(|e| e.0)
    }

    fn release(self, dma: &mut LinuxDma) {
        let _ = dma.unmap(&self.backing, &self.mapping);
        let _ = dma.release(&self.backing);
    }
}

/// Host abstraction for `sysmem_rpc_call` / `run_gsp_init_620_live` supporting both live PCI BAR0
/// and synthetic unit-test responders.
pub(crate) trait GspCallHost: SequencerHost {
    fn log_gsp(&self, _stage: u32, _a: u32, _b: u32) {}
    fn handle_gmcapi(&mut self, _cid: u32, _body: &[u8]) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// BAR0 + sequencer host operating over `LockedGpuRegisters` during boot.
pub(crate) struct BootBar0Host<'a> {
    pub regs: &'a mut LockedGpuRegisters,
    pub reg_save_area: [u32; 8],
    pub libos_args_dma: u64,
    pub boot_app_version: u32,
}

impl RegisterIo for BootBar0Host<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.regs.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.regs.write32(offset, value)
    }
}

impl SequencerHost for BootBar0Host<'_> {
    fn delay_us(&mut self, us: u32) {
        unsafe { nv_rs_os_busy_us(us) };
    }
    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }
    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        execute_gsp_sequencer_core_op(
            self.regs,
            op,
            self.libos_args_dma,
            self.boot_app_version,
            |us| unsafe { nv_rs_os_busy_us(us) },
        )
        .map_err(HsFalconExecError::status)
    }
}

impl GspCallHost for BootBar0Host<'_> {}

/// Live PCI BAR0 + sequencer + GMCAPI host used for post-boot RPCs (e.g. `probe_gsp_fb_topology`).
pub(crate) struct GspPciHost {
    pci: *mut c_void,
    reg_save_area: [u32; 8],
    libos_args_dma: u64,
    boot_app_version: u32,
    bl_desc: Option<GenericBlDesc>,
    bl_img_ptr: *const u8,
    bl_img_len: usize,
}

impl GspPciHost {
    pub(crate) fn new(pci: *mut c_void) -> Self {
        Self {
            pci,
            reg_save_area: [0; 8],
            libos_args_dma: 0,
            boot_app_version: 0,
            bl_desc: None,
            bl_img_ptr: ptr::null(),
            bl_img_len: 0,
        }
    }

    pub(crate) fn with_ws(pci: *mut c_void, ws: &Ga102BootWorkspace) -> Self {
        Self {
            pci,
            reg_save_area: [0; 8],
            libos_args_dma: ws.libos_args_dma,
            boot_app_version: ws.boot_app_version,
            bl_desc: ws.bl_desc,
            bl_img_ptr: ws.bl_img.as_ptr(),
            bl_img_len: ws.bl_img_len,
        }
    }
}

impl RegisterIo for GspPciHost {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut val) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(NvStatus(0x40))
        }
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(offset), value) };
        if rc == 0 {
            Ok(())
        } else {
            Err(NvStatus(0x40))
        }
    }
}

impl SequencerHost for GspPciHost {
    fn delay_us(&mut self, us: u32) {
        unsafe { nv_rs_os_busy_us(us) };
    }

    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }

    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        let pci = self.pci;
        let libos_args = self.libos_args_dma;
        let app_ver = self.boot_app_version;
        let mut raw_io = GspPciHost::new(pci);
        execute_gsp_sequencer_core_op(&mut raw_io, op, libos_args, app_ver, |us| unsafe {
            nv_rs_os_busy_us(us)
        })
        .map_err(HsFalconExecError::status)
    }
}

impl GspCallHost for GspPciHost {
    fn log_gsp(&self, stage: u32, a: u32, b: u32) {
        if !self.pci.is_null() {
            unsafe { nv_rs_gsp_log(self.pci, stage, a, b) };
        }
    }

    fn handle_gmcapi(&mut self, cid: u32, body: &[u8]) -> Result<(), NvStatus> {
        match cid {
            gmcapi_cmd::EXEC_GENERIC_BOOTLOADER => {
                let bl_params = GspLoadExecGenericBootloaderParams::parse(body)?;
                let bl_desc = self.bl_desc.ok_or(NvStatus::INVALID_ARGUMENT)?;
                if self.bl_img_ptr.is_null() || self.bl_img_len == 0 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let bl_img =
                    unsafe { core::slice::from_raw_parts(self.bl_img_ptr, self.bl_img_len) };
                let pci = self.pci;
                let libos_args = self.libos_args_dma;
                let app_ver = self.boot_app_version;
                let mut raw_io = GspPciHost::new(pci);
                handle_exec_generic_bootloader_ga102(
                    &mut raw_io,
                    &bl_params,
                    &bl_desc,
                    bl_img,
                    libos_args,
                    app_ver,
                    |us| unsafe { nv_rs_os_busy_us(us) },
                )
                .map_err(HsFalconExecError::status)
            }
            gmcapi_cmd::EXEC_HS_BINARY => {
                let hs_params = GspLoadExecHsBinaryParams::parse(body)?;
                let pci = self.pci;
                let libos_args = self.libos_args_dma;
                let app_ver = self.boot_app_version;
                let mut raw_io = GspPciHost::new(pci);
                handle_exec_hs_binary_ga102(
                    &mut raw_io,
                    &hs_params,
                    libos_args,
                    app_ver,
                    |us| unsafe { nv_rs_os_busy_us(us) },
                )
                .map_err(HsFalconExecError::status)
            }
            _ => Ok(()),
        }
    }
}

/// Heap-allocated workspace for the GA102/R620 boot pipeline (keeps kernel frames <= 1 KiB).
pub(crate) struct Ga102BootWorkspace {
    pub wpr_meta: GspFwWprMeta,
    pub wpr_bytes: [u8; 256],
    pub page_tmp: [u8; MSG_PAGE_BYTES],
    pub scratch: [u8; GA102_SCRATCH_BYTES],
    pub nvdm_buf: [u8; GA102_SCRATCH_BYTES],
    pub tx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    pub rx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    pub pci_info: GspPciInfo,
    pub booter_load_params: Option<HsFalconExecParams>,
    pub bl_desc: Option<GenericBlDesc>,
    pub bl_img: [u8; SEC2_BL_IMG_MAX_BYTES],
    pub bl_img_len: usize,
    pub libos_args_dma: u64,
    pub boot_app_version: u32,
}

struct HeapGa102Workspace(NonNull<Ga102BootWorkspace>);

impl HeapGa102Workspace {
    fn allocate() -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<Ga102BootWorkspace>()) }
            .cast::<Ga102BootWorkspace>();
        NonNull::new(raw).map(Self).ok_or(-12)
    }

    fn as_mut(&mut self) -> &mut Ga102BootWorkspace {
        unsafe { self.0.as_mut() }
    }
}

impl Drop for HeapGa102Workspace {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.0.as_ptr().cast()) };
    }
}

/// Heap-allocated session state for the GA102/R620 boot & FB topology probe.
pub(crate) struct Ga102BootSession {
    pub pci: *mut c_void,
    pub gpu_id: u32,
    pub family: ArchFamily,
    pub abi: GspAbiVersion,
    pub fw_release: GspFwRelease,
    pub queue: SysmemGspQueue,
    pub shared: SharedQueueOwned,
    pub fw_radix3: Option<Radix3Owned>,
    pub ucodes_radix3: Option<Radix3Owned>,
    pub wpr_dma: Option<DmaBuffer>,
    pub rmargs_dma: Option<DmaBuffer>,
    pub libos_args_dma: Option<DmaBuffer>,
    pub loginit_dma: Option<DmaBuffer>,
    pub logintr_dma: Option<DmaBuffer>,
    pub logrm_dma: Option<DmaBuffer>,
    pub logmnoc_dma: Option<DmaBuffer>,
    pub logdbg_dma: Option<DmaBuffer>,
    pub logroot_dma: Option<DmaBuffer>,
    pub logrmon_dma: Option<DmaBuffer>,
    pub logkrnl_dma: Option<DmaBuffer>,
    pub oom_report_dma: Option<DmaBuffer>,
    pub rm_state_monitor_dma: Option<DmaBuffer>,
    pub notify_op_dma: Option<DmaBuffer>,
    pub crash_report_dma: Option<DmaBuffer>,
    pub sysmem_flush_dma: Option<DmaBuffer>,
    pub boot_img_dma: Option<DmaBuffer>,
    pub boot_sig_dma: Option<DmaBuffer>,
    pub booter_load_dma: Option<DmaBuffer>,
    pub booter_unload_dma: Option<DmaBuffer>,
    pub booter_unload_params: Option<HsFalconExecParams>,
    pub static_info: GspStaticInfo,
    pub static_info_620: R620GspStaticConfig,
    pub has_static_info: bool,
    pub firmware_dma_exposed: bool,
    pub sysmem_flush_programmed: bool,
    pub unquiesced_hs_exec: bool,
    pub fwsec_dma_retained: bool,
}

struct HeapGa102Session(NonNull<Ga102BootSession>);

impl HeapGa102Session {
    fn allocate(
        pci: *mut c_void,
        gpu_id: u32,
        family: ArchFamily,
        abi: GspAbiVersion,
        fw_release: GspFwRelease,
        shared: SharedQueueOwned,
        fw_radix3: Radix3Owned,
        ucodes_radix3: Option<Radix3Owned>,
    ) -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<Ga102BootSession>()) }
            .cast::<Ga102BootSession>();
        let Some(ptr) = NonNull::new(raw) else {
            return Err(-12);
        };
        unsafe {
            let s = &mut *ptr.as_ptr();
            s.pci = pci;
            s.gpu_id = gpu_id;
            s.family = family;
            s.abi = abi;
            s.fw_release = fw_release;
            s.queue = SysmemGspQueue::new();
            s.shared = shared;
            s.fw_radix3 = Some(fw_radix3);
            s.ucodes_radix3 = ucodes_radix3;
            s.wpr_dma = None;
            s.rmargs_dma = None;
            s.libos_args_dma = None;
            s.loginit_dma = None;
            s.logintr_dma = None;
            s.logrm_dma = None;
            s.logmnoc_dma = None;
            s.logdbg_dma = None;
            s.logroot_dma = None;
            s.logrmon_dma = None;
            s.logkrnl_dma = None;
            s.oom_report_dma = None;
            s.rm_state_monitor_dma = None;
            s.notify_op_dma = None;
            s.crash_report_dma = None;
            s.sysmem_flush_dma = None;
            s.boot_img_dma = None;
            s.boot_sig_dma = None;
            s.booter_load_dma = None;
            s.booter_unload_dma = None;
            s.booter_unload_params = None;
            s.has_static_info = false;
            s.firmware_dma_exposed = false;
            s.sysmem_flush_programmed = false;
            s.unquiesced_hs_exec = false;
            s.fwsec_dma_retained = false;
        }
        Ok(Self(ptr))
    }

    fn as_mut(&mut self) -> &mut Ga102BootSession {
        unsafe { self.0.as_mut() }
    }
}

impl Drop for HeapGa102Session {
    fn drop(&mut self) {
        unsafe {
            ptr::drop_in_place(self.0.as_ptr());
            let _ = nv_rs_clock_store_free(self.0.as_ptr().cast());
        }
    }
}

struct RetainedGa102Dma {
    dma: LinuxDma,
    shared: SharedQueueOwned,
    fw_radix3: Option<Radix3Owned>,
    ucodes_radix3: Option<Radix3Owned>,
}

// Ownership is transferred into `DmaRetirementSlot`, which serializes access
// via atomic CAS before any drop or PCI lease abandonment.
unsafe impl Send for RetainedGa102Dma {}

impl RetainedGa102Dma {
    fn abandon_pci(&mut self) -> bool {
        if self.dma.abandon_pci().is_err() {
            return false;
        }
        self.shared.abandon_pci();
        if let Some(ref mut r) = self.fw_radix3 {
            r.abandon_pci();
        }
        if let Some(ref mut r) = self.ucodes_radix3 {
            r.abandon_pci();
        }
        true
    }
}

static GA102_DMA_RETIREMENTS: [super::DmaRetirementSlot<RetainedGa102Dma>;
    super::MAX_QUARANTINED_GPUS] =
    [const { super::DmaRetirementSlot::new() }; super::MAX_QUARANTINED_GPUS];

/// Retries PCI lease abandonment for any retained GA102 diagnostic DMA bundles on `gpu_id`.
pub(crate) fn retry_retained_dma(gpu_id: u32) -> bool {
    let mut drained = true;
    for slot in &GA102_DMA_RETIREMENTS {
        drained &= slot.retry(gpu_id, |bundle| bundle.abandon_pci());
    }
    drained
}

#[inline(never)]
fn retire_ga102_dma(
    gpu_id: u32,
    reservation: super::DmaReservation<'static, RetainedGa102Dma>,
    dma: LinuxDma,
    session: &mut Ga102BootSession,
) {
    super::NATIVE_DMA_QUARANTINE.record(gpu_id);
    let bundle = RetainedGa102Dma {
        dma,
        shared: mem::replace(&mut session.shared, SharedQueueOwned::empty()),
        fw_radix3: session.fw_radix3.take(),
        ucodes_radix3: session.ucodes_radix3.take(),
    };
    reservation.abandon_or_retain(bundle, |b| b.abandon_pci());
}

/// Resets both SEC2 and GSP Falcons and verifies both DMA engines report idle (`DMATRFCMD_IDLE`).
#[inline(never)]
pub(crate) fn verify_gsp_sec2_stopped(
    io: &mut impl RegisterIo,
    mut delay_us: impl FnMut(u32),
) -> bool {
    let sec2_reset_ok = reset_falcon_ga102(io, FalconRegs::GA102_SEC2, 200_000, &mut delay_us).is_ok();
    let gsp_reset_ok = reset_falcon_ga102(io, FalconRegs::GA102_GSP, 200_000, &mut delay_us).is_ok();
    if !sec2_reset_ok || !gsp_reset_ok {
        return false;
    }
    let sec2_dma_idle = io
        .read32(FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD)
        .is_ok_and(|v| v != u32::MAX && (v & flcn_off::DMATRFCMD_IDLE) != 0);
    let gsp_dma_idle = io
        .read32(FalconRegs::GA102_GSP.reg_base + flcn_off::DMATRFCMD)
        .is_ok_and(|v| v != u32::MAX && (v & flcn_off::DMATRFCMD_IDLE) != 0);
    sec2_dma_idle && gsp_dma_idle
}

/// Clears `NV_PFB_NISO_FLUSH_SYSMEM_ADDR` (`0x100c10`) and `_HI` (`0x100c40`) before releasing
/// the sysmem flush page so stale IOVAs cannot be dereferenced by later FB flushes.
#[inline(never)]
pub(crate) fn clear_sysmem_flush_regs(io: &mut impl RegisterIo) -> bool {
    if !io.read32(0).is_ok_and(|v| v != u32::MAX) {
        return false;
    }
    let lo_ok = io.write32(REG_PFB_NISO_FLUSH_SYSMEM_ADDR, 0).is_ok();
    let hi_ok = io.write32(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, 0).is_ok();
    lo_ok
        && hi_ok
        && io.read32(REG_PFB_NISO_FLUSH_SYSMEM_ADDR).is_ok_and(|v| v == 0)
        && io
            .read32(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI)
            .is_ok_and(|v| v == 0)
}

/// Confirms SEC2 Booter Unload succeeded and actually tore down WPR2, matching split-RM's
/// `classify_booter_unload` check and treating failed WPR2 reads (`u32::MAX` sentinel) as
/// unconfirmed teardown.
#[inline]
pub(crate) fn booter_unload_confirmed(
    sb_ok: bool,
    ul_res: &Result<HsFalconOutcome, HsFalconExecError>,
    io: &mut impl RegisterIo,
) -> bool {
    let wpr2_lo = io
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
        .unwrap_or(u32::MAX);
    let wpr2_hi = io
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .unwrap_or(u32::MAX);
    sb_ok
        && wpr2_lo != u32::MAX
        && matches!(
            ul_res,
            Ok(o) if classify_booter_unload(o.mailbox0, wpr2_lo, wpr2_hi)
                == BooterUnloadOutcome::Clean
        )
}

/// Acquires a DMA context preferring 47-bit addressing and falling back to a compatible 32-bit
/// lease when the PCI device already holds a narrower lease (`-EBUSY`), matching split-RM without
/// weakening the adapter's width check.
#[inline]
pub(crate) fn acquire_dma_with_fallback<T>(
    mut acquire: impl FnMut(u32) -> Result<T, i32>,
) -> Result<T, i32> {
    match acquire(47) {
        Ok(dma) => Ok(dma),
        Err(EBUSY) => acquire(32),
        Err(err) => Err(err),
    }
}

/// Returns `true` only when every DMA containment condition is confirmed and firmware-visible
/// DMA backing may be safely unmapped and freed.
#[inline]
pub(crate) const fn can_release_diagnostic_dma(
    dma_exposed: bool,
    engines_stopped: bool,
    mastering_disabled: bool,
    flush_cleared: bool,
    post_invalidated: bool,
) -> bool {
    engines_stopped && mastering_disabled && flush_cleared && (!dma_exposed || !post_invalidated)
}

impl Ga102BootSession {
    /// Releases all DMA buffers owned by this session after GSP/SEC2 quiescence and
    /// PCI bus-master disable are confirmed.
    #[inline(never)]
    fn release_all_dma(&mut self, dma: &mut LinuxDma) {
        for slot in [
            &mut self.wpr_dma,
            &mut self.rmargs_dma,
            &mut self.libos_args_dma,
            &mut self.loginit_dma,
            &mut self.logintr_dma,
            &mut self.logrm_dma,
            &mut self.logmnoc_dma,
            &mut self.logdbg_dma,
            &mut self.logroot_dma,
            &mut self.logrmon_dma,
            &mut self.logkrnl_dma,
            &mut self.oom_report_dma,
            &mut self.rm_state_monitor_dma,
            &mut self.notify_op_dma,
            &mut self.crash_report_dma,
            &mut self.sysmem_flush_dma,
            &mut self.boot_img_dma,
            &mut self.boot_sig_dma,
            &mut self.booter_load_dma,
            &mut self.booter_unload_dma,
        ] {
            if let Some(buf) = slot.take() {
                buf.release(dma);
            }
        }
        self.shared.free_now();
        self.fw_radix3 = None;
        self.ucodes_radix3 = None;
    }

    /// Cleanly unloads GSP-RM (`UNLOADING_GUEST_DRIVER`, FWSEC-SB, SEC2 Booter Unload, falcon resets)
    /// and returns `true` only if GSP and SEC2 are confirmed stopped with no unquiesced execution
    /// or retained FWSEC DMA buffer.
    #[inline(never)]
    fn teardown_engines_and_verify_quiesced(
        &mut self,
        dma: &mut LinuxDma,
        ws: &mut Ga102BootWorkspace,
        send_unload_rpc: bool,
        invalidated: bool,
    ) -> bool {
        let dma_exposed = self.firmware_dma_exposed || self.sysmem_flush_programmed;
        if !dma_exposed && !self.unquiesced_hs_exec && !self.fwsec_dma_retained {
            return true;
        }
        if invalidated || self.pci.is_null() {
            return false;
        }
        let mut unload_rpc_ok = true;
        if send_unload_rpc {
            let mut host = GspPciHost::with_ws(self.pci, ws);
            let mut unload_buf = [0u8; UNLOADING_GUEST_DRIVER_V1_BYTES];
            let payload = UnloadingGuestDriverPayload {
                in_pm_transition: false,
                gc6_entering: false,
                new_level: 0,
            };
            unload_rpc_ok = payload.encode_v1(&mut unload_buf).is_ok()
                && matches!(
                    sysmem_rpc_call(
                        self.abi,
                        &mut self.queue,
                        &mut self.shared,
                        &mut host,
                        &mut ws.scratch,
                        &mut ws.nvdm_buf,
                        func::UNLOADING_GUEST_DRIVER,
                        &unload_buf,
                        &mut ws.rx_payload,
                        0,
                        GSP_RPC_POLL_ITERS,
                    ),
                    Ok((NvStatus::OK, _))
                );
        }
        let mut host = GspPciHost::new(self.pci);
        let gsp_pre_reset_ok =
            reset_falcon_ga102(&mut host, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            })
            .is_ok();
        let mut booter_unload_ok = true;
        if self.firmware_dma_exposed {
            if let Some(ul_params) = self.booter_unload_params {
                let wpr2_hi = host
                    .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
                    .unwrap_or(u32::MAX);
                if wpr2_hi == u32::MAX {
                    booter_unload_ok = false;
                } else if (wpr2_hi >> 4) != 0 {
                    let sb_ok = run_fwsec_sb_ga102(
                        self.pci,
                        dma,
                        &mut host,
                        &mut self.fwsec_dma_retained,
                    )
                    .is_ok();
                    if self.fwsec_dma_retained {
                        self.unquiesced_hs_exec = true;
                    }
                    let ul_res = execute_hs_falcon_ga102(
                        &mut host,
                        FalconRegs::GA102_SEC2,
                        &ul_params,
                        |us| unsafe { nv_rs_os_busy_us(us) },
                    );
                    if !hs_falcon_exec_is_quiesced(&ul_res) {
                        self.unquiesced_hs_exec = true;
                    }
                    match ul_res {
                        Ok(o) => unsafe { nv_rs_gsp_log(self.pci, 91, o.mailbox0, o.mailbox1) },
                        Err(er) => unsafe {
                            nv_rs_gsp_log(self.pci, 91, 0x8000_0000 | er.status().0, 0);
                        },
                    }
                    booter_unload_ok = booter_unload_confirmed(sb_ok, &ul_res, &mut host);
                }
            }
        }
        let final_stopped =
            verify_gsp_sec2_stopped(&mut host, |us| unsafe { nv_rs_os_busy_us(us) });
        !self.unquiesced_hs_exec
            && !self.fwsec_dma_retained
            && unload_rpc_ok
            && gsp_pre_reset_ok
            && booter_unload_ok
            && final_stopped
    }
}

/// Sends one synchronous RM RPC over `SysmemGspQueue` (dispatched by `abi`: R620 MCTP+NVDM or R580).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sysmem_rpc_call<H: GspCallHost>(
    abi: GspAbiVersion,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut H,
    scratch: &mut [u8],
    nvdm_buf: &mut [u8],
    function: u32,
    tx_payload: &[u8],
    rx_out: &mut [u8],
    expected_rx_len: usize,
    max_polls: u32,
) -> Result<(NvStatus, usize), NvStatus> {
    sysmem_rpc_call_tracked(
        abi,
        queue,
        shared,
        host,
        scratch,
        nvdm_buf,
        function,
        tx_payload,
        rx_out,
        expected_rx_len,
        max_polls,
    )
    .map_err(|(st, _)| st)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sysmem_rpc_call_tracked<H: GspCallHost>(
    abi: GspAbiVersion,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut H,
    scratch: &mut [u8],
    nvdm_buf: &mut [u8],
    function: u32,
    tx_payload: &[u8],
    rx_out: &mut [u8],
    expected_rx_len: usize,
    max_polls: u32,
) -> Result<(NvStatus, usize), (NvStatus, bool)> {
    let q_handle = shared.handle;
    let shared_mem = shared.as_mut_slice();
    let (start_seq, _packets) = match abi {
        GspAbiVersion::R620 => queue.send_rpc_fragmented_620_ranged(
            shared_mem,
            scratch,
            nvdm_buf,
            host,
            function,
            tx_payload,
            0,
            GSP_QUEUE_ELEM_SIZE_MAX_620 - MSG_ELEM_HDR_620_NO_ENC - RPC_HEADER_BYTES,
            |off, len| unsafe {
                if !q_handle.is_null() {
                    nv_rs_gsp_queue_sync_write_range(q_handle, off, len);
                }
            },
        )?,
        GspAbiVersion::R580 => queue.send_fragmented_580_tracked(
            shared_mem,
            scratch,
            function,
            tx_payload,
            0,
            RPC_MAX_LENGTH,
            || host.write32(NV_PGSP_QUEUE_HEAD_0, 0),
            || unsafe {
                if !q_handle.is_null() {
                    nv_rs_gsp_queue_sync_write(q_handle);
                }
            },
        )?,
    };

    let cap = expected_rx_len.min(rx_out.len());
    let mut asm = ContinuationAssembler::new(function, start_seq, cap);
    let polls = max_polls.max(1);
    let sync_r = || unsafe {
        if !q_handle.is_null() {
            nv_rs_gsp_queue_sync_read(q_handle);
        }
    };
    let sync_r_range = |off: usize, len: usize| unsafe {
        if !q_handle.is_null() {
            nv_rs_gsp_queue_sync_read_range(q_handle, off, len);
        }
    };
    let sync_w_page = |off: usize| unsafe {
        if !q_handle.is_null() {
            nv_rs_gsp_queue_sync_page(q_handle, off);
        }
    };

    // Spin briefly before calling udelay (matching stock `kgspRecvPoll_IMPL`'s `osSpinLoop()`),
    // keeping the full `polls * 10 us` wall-time budget for long boot/unload RPCs while also
    // bounding total received packets so a continuous stream of async events cannot stall teardown.
    let max_rx_packets = polls.clamp(32, GSP_RPC_MAX_RX_PACKETS);
    let mut empty_spin = 0u32;
    let mut delay_polls = 0u32;
    let mut rx_packets = 0u32;
    while delay_polls < polls && rx_packets < max_rx_packets {
        let shared_mem = shared.as_mut_slice();
        match abi {
            GspAbiVersion::R620 => {
                let recv = queue
                    .recv_one_620_ranged(shared_mem, scratch, host, sync_r_range, sync_w_page)
                    .map_err(|e| (e, true))?;
                match recv {
                    Some((nvdm_type, nvdm_len)) => {
                        rx_packets += 1;
                        if nvdm_type == NVDM_TYPE_GMCAPI {
                            let gmc_slice = &scratch[MSG_620_NVDM_PAYLOAD_OFFSET
                                ..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len];
                            if let Ok(hdr) = GmcApiHeader::decode(gmc_slice) {
                                let cid = hdr.command_id();
                                host.log_gsp(89, cid, hdr.param);
                                if !hdr.is_response() {
                                    let body = &gmc_slice[GMCAPI_HEADER_BYTES..];
                                    host.handle_gmcapi(cid, body).map_err(|e| (e, true))?;
                                }
                            } else {
                                host.log_gsp(89, 0x6d63_ffff, nvdm_len as u32);
                            }
                            continue;
                        }
                        if nvdm_type != NVDM_TYPE_RM_RPC {
                            host.log_gsp(89, 0x6e76_0000 | u32::from(nvdm_type), nvdm_len as u32);
                            continue;
                        }
                        let rpc = RpcHeader::decode(
                            &scratch[MSG_620_NVDM_PAYLOAD_OFFSET
                                ..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len],
                        )
                        .map_err(|_| (NvStatus(0x2f), true))?;
                        if rpc.length as usize > nvdm_len {
                            return Err((NvStatus(0x2f), true));
                        }
                        let plen = (rpc.length as usize).saturating_sub(RPC_HEADER_BYTES);
                        if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                            host.log_gsp(89, 0x1002_0000, plen as u32);
                            let _ = execute_rpc_sequencer(
                                host,
                                &scratch
                                    [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                            )
                            .map_err(|e| (e, true))?;
                            continue;
                        }
                        if rpc.function >= event::FIRST_EVENT {
                            let ev_off = MSG_620_RPC_PAYLOAD_OFFSET;
                            if rpc.function == event::RC_TRIGGERED && plen >= 0x28 {
                                let eng = idx::u32(scratch, ev_off);
                                let chid = idx::u32(scratch, ev_off + 0x04);
                                let xid = idx::u32(scratch, ev_off + 0x10);
                                let fault_lo = idx::u32(scratch, ev_off + 0x1c);
                                let fault_hi = idx::u32(scratch, ev_off + 0x20);
                                let fault_ty = idx::u32(scratch, ev_off + 0x24);
                                host.log_gsp(89, 0xee00_1004, xid);
                                host.log_gsp(89, (eng << 16) | (chid & 0xffff), fault_ty);
                                host.log_gsp(89, fault_hi, fault_lo);
                            } else if rpc.function == event::OS_ERROR_LOG && plen >= 0x10 {
                                let xid = idx::u32(scratch, ev_off);
                                let chid = idx::u32(scratch, ev_off + 0x0c);
                                host.log_gsp(89, 0xee00_1006, (xid << 16) | (chid & 0xffff));
                            } else {
                                host.log_gsp(89, 0xee00_0000 | rpc.function, rpc.rpc_result);
                            }
                            continue;
                        }
                        if !asm.received_primary() && queue.consume_stale_reply(&rpc, start_seq) {
                            host.log_gsp(89, 0x25ee_0000 | (rpc.function & 0xffff), rpc.sequence);
                            continue;
                        }
                        let done = asm
                            .push(
                                &rpc,
                                &scratch
                                    [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                                &mut rx_out[..cap],
                            )
                            .map_err(|_| {
                                host.log_gsp(89, 0x2500_0000 | rpc.function, rpc.sequence);
                                (NvStatus(0x25), true)
                            })?;
                        if done {
                            return Ok((asm.primary_status(), asm.received_bytes()));
                        }
                    }
                    None => {
                        if empty_spin < 512 {
                            empty_spin += 1;
                            core::hint::spin_loop();
                        } else if empty_spin < 712 {
                            empty_spin += 1;
                            host.delay_us(1);
                        } else {
                            delay_polls += 1;
                            host.delay_us(10);
                        }
                    }
                }
            }
            GspAbiVersion::R580 => {
                let recv = queue
                    .recv_one_580(shared_mem, scratch, sync_r, sync_w_page)
                    .map_err(|e| (e, true))?;
                match recv {
                    Some((_seq, rpc, plen)) => {
                        rx_packets += 1;
                        if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                            let _ = execute_rpc_sequencer(
                                host,
                                &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                            )
                            .map_err(|e| (e, true))?;
                            continue;
                        }
                        if rpc.function >= event::FIRST_EVENT {
                            continue;
                        }
                        if !asm.received_primary() && queue.consume_stale_reply(&rpc, start_seq) {
                            host.log_gsp(89, 0x25ee_0000 | (rpc.function & 0xffff), rpc.sequence);
                            continue;
                        }
                        let done = asm
                            .push(
                                &rpc,
                                &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                                &mut rx_out[..cap],
                            )
                            .map_err(|_| (NvStatus(0x25), true))?;
                        if done {
                            return Ok((asm.primary_status(), asm.received_bytes()));
                        }
                    }
                    None => {
                        if empty_spin < 512 {
                            empty_spin += 1;
                            core::hint::spin_loop();
                        } else if empty_spin < 712 {
                            empty_spin += 1;
                            host.delay_us(1);
                        } else {
                            delay_polls += 1;
                            host.delay_us(10);
                        }
                    }
                }
            }
        }
    }
    queue.record_stale_request(function, start_seq, asm.expected_seq(), asm.received_primary());
    host.log_gsp(89, 0x6500_0000 | function, start_seq);
    Err((NvStatus(0x65), true))
}

/// Dumps up to 24 recent records from a LibOS ring log DMA buffer via `nv_rs_gsp_log`.
#[inline(never)]
pub(crate) fn dump_libos_log_tail(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    buf: &DmaBuffer,
    buf_bytes: usize,
    scratch: &mut [u8],
    tag: u32,
) {
    let read_len = buf_bytes.min(scratch.len());
    if read_len < 64 {
        return;
    }
    let slice = &mut scratch[..read_len];
    if unsafe { dma.read_backing(&buf.backing, 0, slice) }.is_err() {
        return;
    }
    let cap = ((slice.len() >> 3) - 1) as u64;
    let put = idx::u64(slice, 0);
    unsafe { nv_rs_gsp_log(pci, tag, 0xffff_0000 | (tag & 0xffff), put as u32) };
    let mut cur = put;
    let floor = put.saturating_sub(cap);
    for rec_idx in 0..24u32 {
        if cur < floor + 2 {
            break;
        }
        let meta_idx = 1 + ((cur - 2) % cap) as usize;
        let meta = idx::u64(slice, meta_idx * 8);
        let qwords = (meta >> 48) & 0xff;
        if !(2..=22).contains(&qwords) || cur < floor + qwords {
            break;
        }
        let base = cur - qwords;
        let arg0 = if qwords > 2 {
            let a0_idx = 1 + (base % cap) as usize;
            idx::u64(slice, a0_idx * 8)
        } else {
            0
        };
        let arg1 = if qwords > 3 {
            let a1_idx = 1 + ((base + 1) % cap) as usize;
            idx::u64(slice, a1_idx * 8)
        } else {
            0
        };
        unsafe {
            nv_rs_gsp_log(pci, tag, (meta >> 32) as u32, meta as u32);
            nv_rs_gsp_log(
                pci,
                tag + 200,
                (rec_idx << 24) | ((arg0 >> 32) as u32 & 0x00ff_ffff),
                arg0 as u32,
            );
            if qwords > 3 {
                nv_rs_gsp_log(
                    pci,
                    tag + 220,
                    (rec_idx << 24) | ((arg1 >> 32) as u32 & 0x00ff_ffff),
                    arg1 as u32,
                );
            }
        }
        cur = base;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_booter_dma_into(
    dma: &mut LinuxDma,
    pack: &GspBootPack<'_>,
    debug_mode: bool,
    fuse_ver: u32,
    is_load: bool,
    wpr_meta_dma: u64,
    out_buf: &mut Option<DmaBuffer>,
    out_params: &mut Option<HsFalconExecParams>,
) -> Result<(), i32> {
    let (k_hdr, k_img, k_sig, k_loc, k_meta, k_num) = match (is_load, debug_mode) {
        (true, false) => (
            pack_kind::LOAD_HDR_PROD,
            pack_kind::LOAD_IMG_PROD,
            pack_kind::LOAD_SIG_PROD,
            pack_kind::LOAD_PATCH_LOC,
            pack_kind::LOAD_PATCH_META,
            pack_kind::LOAD_NUM_SIGS,
        ),
        (true, true) => (
            pack_kind::LOAD_HDR_DBG,
            pack_kind::LOAD_IMG_DBG,
            pack_kind::LOAD_SIG_DBG,
            pack_kind::LOAD_PATCH_LOC,
            pack_kind::LOAD_PATCH_META,
            pack_kind::LOAD_NUM_SIGS,
        ),
        (false, false) => (
            pack_kind::UNLOAD_HDR_PROD,
            pack_kind::UNLOAD_IMG_PROD,
            pack_kind::UNLOAD_SIG_PROD,
            pack_kind::UNLOAD_PATCH_LOC,
            pack_kind::UNLOAD_PATCH_META,
            pack_kind::UNLOAD_NUM_SIGS,
        ),
        (false, true) => (
            pack_kind::UNLOAD_HDR_DBG,
            pack_kind::UNLOAD_IMG_DBG,
            pack_kind::UNLOAD_SIG_DBG,
            pack_kind::UNLOAD_PATCH_LOC,
            pack_kind::UNLOAD_PATCH_META,
            pack_kind::UNLOAD_NUM_SIGS,
        ),
    };
    let hdr_b = pack.section(k_hdr).ok_or(-22)?;
    let img_b = pack.section(k_img).ok_or(-22)?;
    let sig_b = pack.section(k_sig).ok_or(-22)?;
    let loc_b = pack.section(k_loc).ok_or(-22)?;
    let meta_b = pack.section(k_meta).ok_or(-22)?;
    let num_b = pack.section(k_num).ok_or(-22)?;
    if loc_b.len() < 4 || num_b.len() < 4 {
        return Err(-22);
    }
    let hdr = BooterHeader::parse(hdr_b).map_err(status_errno)?;
    let meta = BooterPatchMeta::parse(meta_b).map_err(status_errno)?;
    let patch_loc = idx::u32(loc_b, 0);
    let num_sigs = idx::u32(num_b, 0);

    let imem_off = usize::try_from(hdr.app_code_offset).map_err(|_| -22)?;
    let imem_sz = usize::try_from(hdr.app_code_size).map_err(|_| -22)?;
    let dmem_off = usize::try_from(hdr.os_data_offset).map_err(|_| -22)?;
    let dmem_sz = usize::try_from(hdr.os_data_size).map_err(|_| -22)?;
    let imem_end = imem_off.checked_add(imem_sz).ok_or(-22)?;
    let dmem_end = dmem_off.checked_add(dmem_sz).ok_or(-22)?;
    if imem_end > img_b.len() || dmem_end > img_b.len() {
        return Err(-22);
    }
    let imem_dma_sz = imem_sz.checked_add(0xff).ok_or(-22)? & !0xff;
    let dmem_dma_sz = dmem_sz.checked_add(0xff).ok_or(-22)? & !0xff;
    let imem_dma_end = imem_off.checked_add(imem_dma_sz).ok_or(-22)?;
    let dmem_dma_end = dmem_off.checked_add(dmem_dma_sz).ok_or(-22)?;
    let staged_len = img_b.len().max(imem_dma_end).max(dmem_dma_end);

    let mut tmp = HeapBuf::allocate(staged_len)?;
    idx::zero(tmp.as_mut_slice());
    idx::copy(&mut tmp.as_mut_slice()[..img_b.len()], img_b);
    patch_booter_signature(
        &mut tmp.as_mut_slice()[..img_b.len()],
        sig_b,
        num_sigs,
        patch_loc,
        fuse_ver,
    )
    .map_err(status_errno)?;

    let buf = DmaBuffer::allocate(dma, staged_len as u64)?;
    if let Err(e) = buf.write_all(dma, tmp.as_mut_slice()) {
        buf.release(dma);
        return Err(e);
    }
    let img_dma = buf.mapping.address;
    let (mb0_in, mb1_in) = if is_load {
        (wpr_meta_dma as u32, (wpr_meta_dma >> 32) as u32)
    } else {
        (0xff, 0xff)
    };
    *out_buf = Some(buf);
    *out_params = Some(HsFalconExecParams::from_booter(
        img_dma, &hdr, &meta, patch_loc, mb0_in, mb1_in,
    ));
    Ok(())
}

/// Returns whether a completed/errored `execute_hs_falcon_ga102` call already guarantees
/// the falcon is quiesced and safe for immediate DMA unmap.
#[inline]
pub(crate) fn hs_falcon_exec_is_quiesced(
    res: &Result<HsFalconOutcome, HsFalconExecError>,
) -> bool {
    match res {
        Ok(_) => true,
        Err(err) => err.is_quiesced(),
    }
}

#[inline(never)]
fn release_fwsec_dma_after_exec(
    regs: &mut impl RegisterIo,
    dma: &mut LinuxDma,
    fwsec_dma: DmaBuffer,
    quiesced: bool,
) -> bool {
    if quiesced {
        fwsec_dma.release(dma);
        return true;
    }
    // On unquiesced failure/timeout, reset the GSP Falcon and verify its DMA engine is idle
    // before unmapping/releasing the staging buffer. If reset or idle verification fails,
    // leave the mapping intact and return `false` so teardown retires and quarantines DMA.
    let reset_ok = reset_falcon_ga102(regs, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
        nv_rs_os_busy_us(us);
    })
    .is_ok();
    let dma_idle = regs
        .read32(FalconRegs::GA102_GSP.reg_base + flcn_off::DMATRFCMD)
        .is_ok_and(|v| v != u32::MAX && (v & flcn_off::DMATRFCMD_IDLE) != 0);
    if reset_ok && dma_idle {
        fwsec_dma.release(dma);
        true
    } else {
        false
    }
}

/// Ensures WPR2 FRTS is carved on GA102/GA106 by running VBIOS FWSEC-FRTS on the GSP HS Falcon
/// when `NV_PFB_PRI_MMU_WPR2_ADDR_HI` is not yet populated.
#[inline(never)]
pub(crate) fn ensure_wpr2_frts_ga102(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    regs: &mut LockedGpuRegisters,
    frts_offset: u64,
    frts_size: u64,
    fwsec_dma_retained: &mut bool,
) -> Result<(), i32> {
    let wpr2_hi = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .map_err(status_errno)?;
    if (wpr2_hi >> 4) != 0 {
        unsafe { nv_rs_gsp_log(pci, 50, wpr2_hi, 0) };
        verify_frts_wpr2(regs, frts_offset, true).map_err(status_errno)?;
        return Ok(());
    }
    let mut vbios_buf = HeapBuf::allocate(VBIOS_MAX_BYTES)?;
    let mut vbios_len = 0usize;
    let rc = unsafe {
        nv_rs_gsp_read_vbios(
            pci,
            vbios_buf.as_mut_slice().as_mut_ptr(),
            VBIOS_MAX_BYTES,
            &mut vbios_len,
        )
    };
    if rc != 0 || vbios_len < 512 {
        unsafe { nv_rs_gsp_log(pci, 51, rc as u32, vbios_len as u32) };
        return Err(if rc != 0 { rc } else { -5 });
    }
    let vbios = &vbios_buf.as_mut_slice()[..vbios_len];
    unsafe { nv_rs_gsp_log(pci, 51, vbios_len as u32, idx::u32(vbios, 0)) };
    let desc = match parse_fwsec_from_vbios(vbios) {
        Ok(d) => {
            unsafe { nv_rs_gsp_log(pci, 53, d.image_offset as u32, d.image_size as u32) };
            d
        }
        Err(st) => {
            unsafe { nv_rs_gsp_log(pci, 53, 0x8000_0000 | st.0, vbios_len as u32) };
            return Err(status_errno(st));
        }
    };
    let fuse_ver =
        read_gsp_ucode_fuse_version_ga100(regs, u32::from(desc.ucode_id)).map_err(status_errno)?;

    let mut fwsec_tmp = HeapBuf::allocate(desc.image_size)?;
    idx::copy(
        fwsec_tmp.as_mut_slice(),
        &vbios[desc.image_offset..desc.image_offset + desc.image_size],
    );
    if let Err(st) = patch_fwsec_frts_image(
        fwsec_tmp.as_mut_slice(),
        vbios,
        &desc,
        fuse_ver,
        frts_offset,
        frts_size,
    ) {
        unsafe {
            nv_rs_gsp_log(
                pci,
                54,
                0x8000_0000 | st.0,
                (fuse_ver << 16) | u32::from(desc.sig_versions),
            )
        };
        return Err(status_errno(st));
    }
    unsafe { nv_rs_gsp_log(pci, 54, fuse_ver, u32::from(desc.sig_versions)) };

    let fwsec_dma = DmaBuffer::allocate(dma, desc.image_size as u64)?;
    log_dma_addr(pci, 118, fwsec_dma.mapping.address);
    if let Err(e) = fwsec_dma.write_all(dma, fwsec_tmp.as_mut_slice()) {
        fwsec_dma.release(dma);
        return Err(e);
    }
    let exec = HsFalconExecParams {
        image_dma: fwsec_dma.mapping.address,
        imem_off: 0,
        imem_size: desc.imem_load_size,
        imem_pa: desc.imem_phys_base,
        imem_va: desc.imem_virt_base,
        dmem_off: desc.imem_load_size,
        dmem_size: desc.dmem_load_size,
        dmem_pa: desc.dmem_phys_base,
        dmem_va: u32::MAX,
        pkc_data_offset: desc.pkc_data_offset,
        engine_id_mask: u32::from(desc.engine_id_mask),
        ucode_id: desc.ucode_id,
        mailbox0_in: 0,
        mailbox1_in: 0,
        max_poll_iters: 200_000,
    };
    let out = execute_hs_falcon_ga102(regs, FalconRegs::GA102_GSP, &exec, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    let quiesced = hs_falcon_exec_is_quiesced(&out);
    if !release_fwsec_dma_after_exec(regs, dma, fwsec_dma, quiesced) {
        *fwsec_dma_retained = true;
    }
    let out = out.map_err(|e| status_errno(e.status()))?;
    let scratch_e = regs.read32(0x0000_1438).unwrap_or(0);
    unsafe { nv_rs_gsp_log(pci, 52, out.mailbox0, scratch_e) };
    if (scratch_e >> 16) != 0 {
        return Err(-5);
    }
    verify_frts_wpr2(regs, frts_offset, true).map_err(status_errno)?;
    let wlo = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
        .unwrap_or(0);
    let whi = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .unwrap_or(0);
    unsafe { nv_rs_gsp_log(pci, 55, wlo, whi) };
    Ok(())
}

/// Runs VBIOS FWSEC-SB on the GA102/GA106 GSP HS Falcon prior to SEC2 Booter Unload.
#[inline(never)]
pub(crate) fn run_fwsec_sb_ga102(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    regs: &mut impl RegisterIo,
    fwsec_dma_retained: &mut bool,
) -> Result<(), i32> {
    let mut vbios_buf = HeapBuf::allocate(VBIOS_MAX_BYTES)?;
    let mut vbios_len = 0usize;
    let rc = unsafe {
        nv_rs_gsp_read_vbios(
            pci,
            vbios_buf.as_mut_slice().as_mut_ptr(),
            VBIOS_MAX_BYTES,
            &mut vbios_len,
        )
    };
    if rc != 0 || vbios_len < 512 {
        return Err(if rc != 0 { rc } else { -5 });
    }
    let vbios = &vbios_buf.as_mut_slice()[..vbios_len];
    let desc = parse_fwsec_from_vbios(vbios).map_err(status_errno)?;
    let fuse_ver =
        read_gsp_ucode_fuse_version_ga100(regs, u32::from(desc.ucode_id)).map_err(status_errno)?;

    let mut fwsec_tmp = HeapBuf::allocate(desc.image_size)?;
    idx::copy(
        fwsec_tmp.as_mut_slice(),
        &vbios[desc.image_offset..desc.image_offset + desc.image_size],
    );
    patch_fwsec_sb_image(fwsec_tmp.as_mut_slice(), vbios, &desc, fuse_ver).map_err(status_errno)?;

    let fwsec_dma = DmaBuffer::allocate(dma, desc.image_size as u64)?;
    log_dma_addr(pci, 118, fwsec_dma.mapping.address);
    if let Err(e) = fwsec_dma.write_all(dma, fwsec_tmp.as_mut_slice()) {
        fwsec_dma.release(dma);
        return Err(e);
    }
    let exec = HsFalconExecParams {
        image_dma: fwsec_dma.mapping.address,
        imem_off: 0,
        imem_size: desc.imem_load_size,
        imem_pa: desc.imem_phys_base,
        imem_va: desc.imem_virt_base,
        dmem_off: desc.imem_load_size,
        dmem_size: desc.dmem_load_size,
        dmem_pa: desc.dmem_phys_base,
        dmem_va: u32::MAX,
        pkc_data_offset: desc.pkc_data_offset,
        engine_id_mask: u32::from(desc.engine_id_mask),
        ucode_id: desc.ucode_id,
        mailbox0_in: flcn_off::FLCN_ERR_BINARY_NOT_STARTED,
        mailbox1_in: 0,
        max_poll_iters: 200_000,
    };
    let pre_s234 = regs.read32(0x0011_8234).unwrap_or(0);
    let pre_s1454 = regs.read32(0x0000_1454).unwrap_or(0);
    unsafe { nv_rs_gsp_log(pci, 48, pre_s234, pre_s1454) };
    let _ = reset_falcon_ga102(regs, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    let pre_gsp_dbg = regs.read32(0x0011_0094).unwrap_or(0);
    let pre_gsp_exci = regs.read32(0x0011_00d0).unwrap_or(0);
    let pre_gsp_sctl = regs.read32(0x0011_0240).unwrap_or(0);
    let pre_gsp_b190 = regs.read32(0x0011_1190).unwrap_or(0);
    unsafe {
        nv_rs_gsp_log(pci, 73, pre_gsp_exci, pre_gsp_dbg);
        nv_rs_gsp_log(pci, 74, pre_gsp_sctl, pre_gsp_b190);
    }
    let out = execute_hs_falcon_ga102(regs, FalconRegs::GA102_GSP, &exec, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    let quiesced = hs_falcon_exec_is_quiesced(&out);
    if !release_fwsec_dma_after_exec(regs, dma, fwsec_dma, quiesced) {
        *fwsec_dma_retained = true;
    }
    let out = out.map_err(|e| status_errno(e.status()))?;
    let s128 = regs.read32(0x0011_8128).unwrap_or(0);
    let s234 = regs.read32(0x0011_8234).unwrap_or(0);
    let s1454 = regs.read32(0x0000_1454).unwrap_or(0);
    let gsp_cpuctl = regs.read32(0x0011_0100).unwrap_or(0);
    let gsp_sctl = regs.read32(0x0011_0240).unwrap_or(0);
    unsafe {
        nv_rs_gsp_log(
            pci,
            56,
            out.mailbox0,
            (s1454 << 16) | (s234 & 0xff) | ((s128 & 1) << 8),
        );
        if (s234 & 0xff) != 0xff {
            nv_rs_gsp_log(pci, 49, gsp_cpuctl, gsp_sctl);
            let exci = regs.read32(0x0011_00d0).unwrap_or(0);
            let dbginfo = regs.read32(0x0011_0094).unwrap_or(0);
            let bvec = regs.read32(0x0011_0104).unwrap_or(0);
            let brom_180 = regs.read32(0x0011_1180).unwrap_or(0);
            let brom_190 = regs.read32(0x0011_1190).unwrap_or(0);
            let brom_194 = regs.read32(0x0011_1194).unwrap_or(0);
            let s1450 = regs.read32(0x0000_1450).unwrap_or(0);
            nv_rs_gsp_log(pci, 75, exci, dbginfo);
            nv_rs_gsp_log(pci, 76, bvec, brom_180);
            nv_rs_gsp_log(pci, 77, brom_190, brom_194);
            nv_rs_gsp_log(
                pci,
                78,
                s1450,
                u32::from(desc.engine_id_mask) | (u32::from(desc.ucode_id) << 16),
            );
        }
    }
    Ok(())
}

/// Computes the R620 GSP firmware heap size (`_kgspCalculateFwHeapSize` on GA10x) clamped to
/// `[37 MiB, 220 MiB]` so it fits inside the 256 MiB pre-scrubbed top-of-FB window.
#[inline]
pub(crate) fn compute_r620_fw_heap_size_ga10x(fb_size: u64) -> u64 {
    let gb_ceil = (fb_size.wrapping_add(0x3fff_ffff) >> 30) as u32;
    let per_gb = (gb_ceil.saturating_mul(96 << 10) + 0xf_ffff) & !0xf_ffff;
    let raw = (7u64 << 20) + (8u64 << 20) + (55u64 << 20) + (96u64 << 20) + u64::from(per_gb);
    raw.clamp(37u64 << 20, 220u64 << 20)
}

#[inline]
const fn current_host_arch() -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        host_arch::AARCH64
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        host_arch::X86_64
    }
}

#[inline]
fn build_r620_system_info(
    family: ArchFamily,
    fw_release: GspFwRelease,
    p: &GspPciInfo,
    notify_op_addr: u64,
    enable_dyn_bar1_p2p: bool,
    unpriv_profiling: bool,
    disable_ecc: bool,
) -> R620SystemInfo {
    let (drv_ver, drv_cl) = match fw_release {
        GspFwRelease::V620_85_02 => ("620.85.02", 39540525u32),
        GspFwRelease::V620_73_04 => ("620.73.04", 39357056u32),
        _ => ("620.70.06", 39357056u32),
    };
    let (pci_config_mirror_base, pci_config_mirror_size) = if matches!(
        family,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
    ) {
            (0, 0)
        } else {
            (0x0008_8000, 0x0000_1000)
        };
    R620SystemInfo {
        gpu_phys_addr: p.bar0_phys,
        gpu_phys_fb_addr: p.bar1_phys,
        gpu_phys_inst_addr: p.bar2_phys,
        gpu_phys_io_addr: 0,
        domain: p.domain,
        bus: p.bus,
        device: p.device,
        function: p.function,
        vendor_id: p.vendor_id,
        device_id: p.device_id,
        subvendor_id: p.subvendor_id,
        subdevice_id: p.subdevice_id,
        revision_id: p.revision_id,
        host_arch: current_host_arch(),
        pci_config_mirror_base,
        pci_config_mirror_size,
        flr_supported: false,
        bar0_64b_supported: p.bar0_phys > u64::from(u32::MAX),
        is_primary: p.is_primary != 0,
        console_mem_size: 0,
        max_user_va: p.max_user_va,
        host_page_size: p.host_page_size,
        notify_op_shared_surface_phys_addr: notify_op_addr,
        enable_resizable_bar: true,
        enable_dyn_bar1_p2p,
        unpriv_profiling,
        disable_ecc,
        hypervisor_type: 4, // OS_HYPERVISOR_UNKNOWN
        is_grid_build: false,
        sriov_total_vfs: 0,
        sriov_first_vf_offset: 0,
        sriov_vf_flags: 0,
        vf_first_bar0: 0,
        vf_first_bar1: 0,
        vf_first_bar2: 0,
        driver_version: drv_ver,
        driver_changelist: drv_cl,
    }
}

/// R620 init handshake: links `statq` v2.0, sends `GMCAPI_CMD_GSP_INIT` (`0x0001_0001`),
/// and services async `EXEC_GENERIC_BOOTLOADER` (`0x0001_0002`), `EXEC_HS_BINARY` (`0x0001_0003`),
/// and `GSP_RUN_CPU_SEQUENCER` (`0x1002`) until the `GMCAPI_CMD_GSP_INIT` response arrives.
#[inline(never)]
pub(crate) fn run_gsp_init_620_live(
    pci: *mut c_void,
    session: &mut Ga102BootSession,
    state: &mut Ga102BootWorkspace,
    host: &mut BootBar0Host<'_>,
) -> Result<u32, i32> {
    let notify_op_addr = session.notify_op_dma.as_ref().ok_or(-12)?.mapping.address;
    let si = build_r620_system_info(
        session.family,
        session.fw_release,
        &state.pci_info,
        notify_op_addr,
        unsafe { nv_rs_dyn_bar1_p2p() },
        unsafe { nv_rs_unpriv_profiling() },
        unsafe { nv_rs_disable_ecc() },
    );
    let q_handle = session.shared.handle;
    let libos_args_dma = host.libos_args_dma;
    let boot_app_version = host.boot_app_version;
    let seq_cmds = run_gsp_init_620_with_host(
        pci,
        &mut session.queue,
        &mut session.shared,
        &mut session.static_info,
        &mut session.static_info_620,
        &mut session.has_static_info,
        state,
        host,
        &si,
        libos_args_dma,
        boot_app_version,
        GSP_BOOT_POLL_ITERS,
        || unsafe {
            if !q_handle.is_null() {
                nv_rs_gsp_queue_sync_write(q_handle);
            }
        },
        || unsafe {
            if !q_handle.is_null() {
                nv_rs_gsp_queue_sync_read(q_handle);
            }
        },
        |off| unsafe {
            if !q_handle.is_null() {
                nv_rs_gsp_queue_sync_page(q_handle, off);
            }
        },
    )?;
    let uuid_w0 = idx::u32(&session.static_info.gpu_uuid, 0);
    unsafe {
        nv_rs_gsp_log(pci, 80, 0, uuid_w0);
        nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, seq_cmds);
        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
    }
    Ok(seq_cmds)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_gsp_init_620_with_host<H: GspCallHost>(
    pci: *mut c_void,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    static_info: &mut GspStaticInfo,
    static_info_620: &mut R620GspStaticConfig,
    has_static_info: &mut bool,
    state: &mut Ga102BootWorkspace,
    host: &mut H,
    si: &R620SystemInfo,
    libos_args_dma: u64,
    boot_app_version: u32,
    max_polls: u32,
    mut sync_write: impl FnMut(),
    mut sync_read: impl FnMut(),
    mut sync_page: impl FnMut(usize),
) -> Result<u32, i32> {
    let mut linked = false;
    for _ in 0..max_polls {
        sync_read();
        match queue.try_link_statq_620(shared.as_mut_slice(), host) {
            Ok(true) => {
                linked = true;
                break;
            }
            Ok(false) => host.delay_us(10),
            Err(e) => return Err(status_errno(e)),
        }
    }
    if !linked {
        if !pci.is_null() {
            unsafe { nv_rs_gsp_log(pci, 70, 0xffff_fffe, 0) };
        }
        return Err(-110);
    }
    if !pci.is_null() {
        unsafe { nv_rs_gsp_log(pci, 71, queue.statq_count, 620) };
    }

    let si_len = si
        .encode_nvkv(&mut state.tx_payload)
        .map_err(status_errno)?;
    let init_seq = queue
        .send_gmcapi_620(
            shared.as_mut_slice(),
            &mut state.scratch,
            &mut state.nvdm_buf,
            host,
            gmcapi_cmd::GSP_INIT,
            &state.tx_payload[..si_len],
            R620_MAX_STATIC_INFO_BYTES,
            &mut sync_write,
        )
        .map_err(status_errno)?;

    let mut seq_cmds = 0u32;
    for _ in 0..max_polls {
        let recv = queue
            .recv_one_620(
                shared.as_mut_slice(),
                &mut state.scratch,
                host,
                &mut sync_read,
                &mut sync_page,
            )
            .map_err(status_errno)?;
        match recv {
            Some((NVDM_TYPE_GMCAPI, nvdm_len)) => {
                let gmc_slice = &state.scratch
                    [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len];
                let hdr = GmcApiHeader::decode(gmc_slice)
                    .map_err(|_| NvStatus(0x2f))
                    .map_err(status_errno)?;
                let body = &gmc_slice[GMCAPI_HEADER_BYTES..];
                let cid = hdr.command_id();
                if hdr.is_response() && cid == gmcapi_cmd::GSP_INIT && hdr.sequence == init_seq {
                    if hdr.param != 0 {
                        if !pci.is_null() {
                            unsafe { nv_rs_gsp_log(pci, 73, hdr.param, seq_cmds) };
                        }
                        return Err(status_errno(NvStatus(hdr.param)));
                    }
                    let pay_len = hdr.size as usize;
                    if pay_len > body.len() {
                        return Err(status_errno(NvStatus(0x2f)));
                    }
                    R620GspStaticConfig::decode_into(&body[..pay_len], static_info_620)
                        .map_err(status_errno)?;
                    idx::copy(&mut static_info.gpu_uuid, &static_info_620.gpu_uuid);
                    idx::copy(&mut static_info.gpu_name, &static_info_620.gpu_name);
                    idx::copy(
                        &mut static_info.gpu_short_name,
                        &static_info_620.gpu_short_name,
                    );
                    static_info.chip_sub_rev = static_info_620.chip_sub_rev;
                    *has_static_info = true;
                    return Ok(seq_cmds);
                } else if !hdr.is_response() && cid == gmcapi_cmd::EXEC_GENERIC_BOOTLOADER {
                    let bl_params =
                        GspLoadExecGenericBootloaderParams::parse(body).map_err(status_errno)?;
                    let bl_desc = state.bl_desc.ok_or(-22)?;
                    let bl_img = &state.bl_img[..state.bl_img_len];
                    handle_exec_generic_bootloader_ga102(
                        host,
                        &bl_params,
                        &bl_desc,
                        bl_img,
                        libos_args_dma,
                        boot_app_version,
                        |us| unsafe { nv_rs_os_busy_us(us) },
                    )
                    .map_err(|e| status_errno(e.status()))?;
                    seq_cmds = seq_cmds.saturating_add(1);
                } else if !hdr.is_response() && cid == gmcapi_cmd::EXEC_HS_BINARY {
                    let hs_params = GspLoadExecHsBinaryParams::parse(body).map_err(status_errno)?;
                    handle_exec_hs_binary_ga102(
                        host,
                        &hs_params,
                        libos_args_dma,
                        boot_app_version,
                        |us| unsafe { nv_rs_os_busy_us(us) },
                    )
                    .map_err(|e| status_errno(e.status()))?;
                    seq_cmds = seq_cmds.saturating_add(1);
                } else if !pci.is_null() {
                    unsafe { nv_rs_gsp_log(pci, 72, hdr.command, hdr.size) };
                }
            }
            Some((NVDM_TYPE_RM_RPC, nvdm_len)) => {
                let rpc = RpcHeader::decode(
                    &state.scratch
                        [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len],
                )
                .map_err(|_| NvStatus(0x2f))
                .map_err(status_errno)?;
                if rpc.length as usize > nvdm_len {
                    return Err(status_errno(NvStatus(0x2f)));
                }
                let plen = (rpc.length as usize).saturating_sub(RPC_HEADER_BYTES);
                if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                    let ran = execute_rpc_sequencer(
                        host,
                        &state.scratch
                            [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                    )
                    .map_err(status_errno)?;
                    seq_cmds = seq_cmds.saturating_add(ran);
                }
            }
            Some(_) => {}
            None => host.delay_us(10),
        }
    }
    let rx_head = host.read32(NV_PGSP_MSGQ_HEAD_0).unwrap_or(u32::MAX);
    let cmd_tail = host.read32(NV_PGSP_CMDQ_TAIL_0).unwrap_or(u32::MAX);
    if !pci.is_null() {
        unsafe { nv_rs_gsp_log(pci, 70, rx_head, cmd_tail) };
    }
    Err(-110)
}

#[inline(never)]
fn wait_gsp_init_done_live(
    pci: *mut c_void,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut BootBar0Host<'_>,
    scratch: &mut [u8],
) -> Result<u32, i32> {
    let q_handle = shared.handle;
    let mut linked = false;
    for _ in 0..GSP_BOOT_POLL_ITERS {
        unsafe { nv_rs_gsp_queue_sync_read(q_handle) };
        match queue.try_link_statq(shared.as_mut_slice()) {
            Ok(true) => {
                linked = true;
                break;
            }
            Ok(false) => unsafe { nv_rs_os_busy_us(10) },
            Err(e) => return Err(status_errno(e)),
        }
    }
    if !linked {
        return Err(-110);
    }
    unsafe { nv_rs_gsp_log(pci, 71, queue.statq_count, 580) };

    let mut seq_cmds = 0u32;
    for _ in 0..GSP_BOOT_POLL_ITERS {
        let recv = queue
            .recv_one_580(
                shared.as_mut_slice(),
                scratch,
                || unsafe { nv_rs_gsp_queue_sync_read(q_handle) },
                |off| unsafe { nv_rs_gsp_queue_sync_page(q_handle, off) },
            )
            .map_err(status_errno)?;
        match recv {
            Some((_seq, rpc, plen)) => {
                if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                    let ran = execute_rpc_sequencer(
                        host,
                        &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                    )
                    .map_err(status_errno)?;
                    seq_cmds = seq_cmds.saturating_add(ran);
                } else if rpc.function == event::GSP_INIT_DONE {
                    unsafe { nv_rs_gsp_log(pci, 73, rpc.rpc_result, seq_cmds) };
                    if rpc.rpc_result != 0 {
                        return Err(status_errno(NvStatus(rpc.rpc_result)));
                    }
                    return Ok(seq_cmds);
                }
            }
            None => unsafe { nv_rs_os_busy_us(10) },
        }
    }
    Err(-110)
}

#[inline(never)]
fn allocate_session_dma_buffers(
    session: &mut Ga102BootSession,
    dma: &mut LinuxDma,
) -> Result<(), i32> {
    session.wpr_dma = Some(DmaBuffer::allocate(dma, GSP_WPR_META_DMA_BYTES)?);
    session.rmargs_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.libos_args_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.loginit_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logintr_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logrm_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logmnoc_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logdbg_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    let logroot_bytes = if session.abi == GspAbiVersion::R620 {
        LIBOS3_SMALL_LOG_BYTES
    } else {
        LIBOS_LOG_BUFFER_BYTES
    };
    session.logroot_dma = Some(DmaBuffer::allocate(dma, logroot_bytes as u64)?);
    session.logrmon_dma = Some(DmaBuffer::allocate(dma, LIBOS3_SMALL_LOG_BYTES as u64)?);
    session.logkrnl_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.oom_report_dma = Some(DmaBuffer::allocate(dma, GSP_OOM_REPORT_BYTES as u64)?);
    session.rm_state_monitor_dma = Some(DmaBuffer::allocate(dma, RM_STATE_MONITOR_BYTES as u64)?);
    session.notify_op_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.crash_report_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.sysmem_flush_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    Ok(())
}

#[inline(never)]
fn log_session_dma_layout(
    pci: *mut c_void,
    session: &Ga102BootSession,
    radix3_lvl0_dma: u64,
    ucodes_lvl0_dma: u64,
    boot_dma_addr: u64,
    sig_dma_addr: u64,
) {
    if let Some(ref b) = session.wpr_dma {
        log_dma_addr(pci, 100, b.mapping.address);
    }
    if let Some(ref b) = session.rmargs_dma {
        log_dma_addr(pci, 101, b.mapping.address);
    }
    if let Some(ref b) = session.libos_args_dma {
        log_dma_addr(pci, 102, b.mapping.address);
    }
    log_dma_addr(pci, 103, session.shared.pt_dma);
    if let Some(ref b) = session.loginit_dma {
        log_dma_addr(pci, 104, b.mapping.address);
    }
    if let Some(ref b) = session.logintr_dma {
        log_dma_addr(pci, 105, b.mapping.address);
    }
    if let Some(ref b) = session.logrm_dma {
        log_dma_addr(pci, 106, b.mapping.address);
    }
    if let Some(ref b) = session.logmnoc_dma {
        log_dma_addr(pci, 107, b.mapping.address);
    }
    if let Some(ref b) = session.logdbg_dma {
        log_dma_addr(pci, 108, b.mapping.address);
    }
    if let Some(ref b) = session.logroot_dma {
        log_dma_addr(pci, 109, b.mapping.address);
    }
    if let Some(ref b) = session.logrmon_dma {
        log_dma_addr(pci, 110, b.mapping.address);
    }
    if let Some(ref b) = session.logkrnl_dma {
        log_dma_addr(pci, 111, b.mapping.address);
    }
    if let Some(ref b) = session.oom_report_dma {
        log_dma_addr(pci, 112, b.mapping.address);
    }
    if let Some(ref b) = session.rm_state_monitor_dma {
        log_dma_addr(pci, 113, b.mapping.address);
    }
    if let Some(ref b) = session.notify_op_dma {
        log_dma_addr(pci, 114, b.mapping.address);
    }
    if let Some(ref b) = session.crash_report_dma {
        log_dma_addr(pci, 115, b.mapping.address);
    }
    log_dma_addr(pci, 116, radix3_lvl0_dma);
    if ucodes_lvl0_dma != 0 {
        log_dma_addr(pci, 117, ucodes_lvl0_dma);
    }
    log_dma_addr(pci, 119, boot_dma_addr);
    log_dma_addr(pci, 120, sig_dma_addr);
}

#[inline(never)]
fn maybe_unlock_ada_tensor(guard: &mut LockedGpuRegisters, gpu_id: u32) {
    use nv_rs_core::gpu::ada_tensor_unlock::{
        probe_tensor_speed_select, try_unlock_tensor_fp32_acc, AdaUnlockStatus, TensorFp32Rate,
    };
    let probe = probe_tensor_speed_select(guard);
    let mut final_rate = probe.rate;
    if unsafe { nv_rs_unlock_ada_tensor() } {
        match try_unlock_tensor_fp32_acc(guard) {
            AdaUnlockStatus::Unlocked {
                ss0_after,
                ss1_after,
                ..
            } => {
                final_rate = TensorFp32Rate::Full;
                unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 1, probe.plm, ss0_after, ss1_after);
                }
            }
            AdaUnlockStatus::AlreadyUnlocked => {
                final_rate = TensorFp32Rate::Full;
                unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 2, probe.plm, probe.ss0, probe.ss1);
                }
            }
            AdaUnlockStatus::PlmLocked { plm } => unsafe {
                nv_rs_ada_tensor_unlock_log(gpu_id, 3, plm, probe.ss0, probe.ss1);
            },
            AdaUnlockStatus::UnsupportedArch { arch } => unsafe {
                nv_rs_ada_tensor_unlock_log(gpu_id, 4, arch, 0, 0);
            },
            AdaUnlockStatus::BusError => {
                final_rate = TensorFp32Rate::Unknown;
                unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 5, 0, 0, 0);
                }
            }
        }
    }
    unsafe {
        nv_rs_rmapi_set_tensor_fp32_rate(gpu_id, final_rate as u8);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stage_wpr_and_init_rpcs(
    pci: *mut c_void,
    guard: &mut LockedGpuRegisters,
    dma: &mut LinuxDma,
    session: &mut Ga102BootSession,
    state: &mut Ga102BootWorkspace,
    radix3_lvl0_dma: u64,
    fwimage_len: u64,
    ucodes_lvl0_dma: u64,
    ucodes_len: u64,
    boot_dma_addr: u64,
    boot_img_len: u64,
    boot_desc: &RiscvBootDesc,
    sig_dma_addr: u64,
    sig_len: u64,
) -> Result<(), i32> {
    let local_mem_range = guard.read(REG_PFB_CSTATUS).unwrap_or(0);
    // Program a live 4 KiB sysmem flush page (`kmemsysProgramSysmemFlushBuffer_GA100`)
    // before any Falcon/GSP boot so stale IOVAs left in `0x100c10`/`0x100c40` from a
    // prior driver load cannot trigger periodic AMD-Vi/DMAR read faults on FB flushes.
    if let Some(ref flush) = session.sysmem_flush_dma {
        let shifted = flush.mapping.address >> 8;
        let lo = shifted as u32;
        let hi = ((shifted >> 32) as u32) & 0x7f;
        session.sysmem_flush_programmed = true;
        let _ = guard.write(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, hi);
        let _ = guard.write(REG_PFB_NISO_FLUSH_SYSMEM_ADDR, lo);
    }
    let decoded_fb = decode_usable_fb_size_gp102(local_mem_range);
    let fb_size = if decoded_fb >= (64u64 << 20) {
        decoded_fb
    } else {
        GSP_DEFAULT_FB_SIZE
    };
    let fb_mb = (fb_size >> 20) as u32;
    let vga_reg = guard.read(REG_PDISP_VGA_WORKSPACE_BASE).unwrap_or(0);
    let vga_workspace_offset = if (vga_reg & (1 << 3)) != 0 {
        Some(u64::from(vga_reg & !0xff) << 8)
    } else {
        None
    };

    let gsp_fw_heap_size = match session.abi {
        GspAbiVersion::R620 => compute_r620_fw_heap_size_ga10x(fb_size),
        GspAbiVersion::R580 => calculate_wpr_heap_size(fb_size, 0, 88, 256, u32::MAX, 0x0160_0000, 0),
    };

    let (crash_report_addr, crash_report_size) =
        if matches!(session.family, ArchFamily::Blackwell2 | ArchFamily::Rubin) {
            let addr = session
                .crash_report_dma
                .as_ref()
                .ok_or(-12)?
                .mapping
                .address;
            (addr, MSG_PAGE_BYTES as u32)
        } else {
            (0, 0)
        };
    let wpr_inp = Tu102WprInputs {
        fb_size,
        vga_workspace_offset,
        fb_cap_offset: None,
        top_reserved_size: 0,
        frts_size: 0x10_0000,
        sysmem_addr_of_radix3_elf: radix3_lvl0_dma,
        size_of_radix3_elf: fwimage_len,
        sysmem_addr_of_bootloader: boot_dma_addr,
        size_of_bootloader: boot_img_len,
        bootloader_code_offset: u64::from(boot_desc.code_offset),
        bootloader_data_offset: u64::from(boot_desc.data_offset),
        bootloader_manifest_offset: u64::from(boot_desc.manifest_offset),
        sysmem_addr_of_signature: sig_dma_addr,
        size_of_signature: sig_len,
        non_wpr_heap_size: 0x10_0000,
        gsp_fw_heap_size,
        sysmem_addr_of_crash_report: crash_report_addr,
        size_of_crash_report: crash_report_size,
        vf_partition_count: 0,
        boost_clocks: true,
    };
    state.wpr_meta = init_wpr_meta_tu102(&wpr_inp).ok_or(-22)?;
    state
        .wpr_meta
        .write_le_bytes(&mut state.wpr_bytes)
        .ok_or(-22)?;
    session
        .wpr_dma
        .as_ref()
        .ok_or(-12)?
        .write_all(dma, &state.wpr_bytes)?;

    let init_log = |buf: &Option<DmaBuffer>,
                    bytes: usize,
                    dma: &mut LinuxDma,
                    tmp: &mut [u8]|
     -> Result<u64, i32> {
        let b = buf.as_ref().ok_or(-12)?;
        let addr = b.mapping.address;
        init_libos_log_page_table(tmp, addr, bytes).map_err(status_errno)?;
        b.write_all(dma, tmp)?;
        Ok(addr)
    };
    let logintr_addr = init_log(
        &session.logintr_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logrm_addr = init_log(
        &session.logrm_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logmnoc_addr = init_log(
        &session.logmnoc_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logdbg_addr = init_log(
        &session.logdbg_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logroot_bytes = if session.abi == GspAbiVersion::R620 {
        LIBOS3_SMALL_LOG_BYTES
    } else {
        LIBOS_LOG_BUFFER_BYTES
    };
    let logroot_addr = init_log(
        &session.logroot_dma,
        logroot_bytes,
        dma,
        &mut state.page_tmp,
    )?;
    let loginit_addr = init_log(
        &session.loginit_dma,
        if session.abi == GspAbiVersion::R620 {
            LIBOS_LOG_BUFFER_BYTES
        } else {
            LIBOS3_LOGINIT_BYTES
        },
        dma,
        &mut state.page_tmp,
    )?;
    let logkrnl_addr = init_log(
        &session.logkrnl_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;

    let rmargs_addr = session.rmargs_dma.as_ref().ok_or(-12)?.mapping.address;
    let q_handle = session.shared.handle;

    if session.abi == GspAbiVersion::R620 {
        let logrmon_addr = init_log(
            &session.logrmon_dma,
            LIBOS3_SMALL_LOG_BYTES,
            dma,
            &mut state.page_tmp,
        )?;
        let oom_addr = session.oom_report_dma.as_ref().ok_or(-12)?.mapping.address;
        let rm_mon_addr = session
            .rm_state_monitor_dma
            .as_ref()
            .ok_or(-12)?
            .mapping
            .address;

        session
            .queue
            .init_cmdq_620(session.shared.as_mut_slice(), guard)
            .map_err(status_errno)?;
        session.shared.sync_write();

        write_gsp_rm_init_args_620(
            &mut state.page_tmp,
            session.shared.pt_dma,
            GSP_SHARED_QUEUE_PAGES_620,
            GSP_CMDQ_OFFSET as u64,
            GSP_STATQ_OFFSET as u64,
            rm_mon_addr,
            RM_STATE_MONITOR_BYTES as u64,
            ucodes_lvl0_dma,
            ucodes_len,
        )
        .map_err(status_errno)?;
        session
            .rmargs_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;

        write_libos_init_args_v3_620(
            &mut state.page_tmp,
            loginit_addr,
            logintr_addr,
            logrm_addr,
            logmnoc_addr,
            logdbg_addr,
            logroot_addr,
            logrmon_addr,
            logkrnl_addr,
            rmargs_addr,
            oom_addr,
        )
        .map_err(status_errno)?;
        session
            .libos_args_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;
    } else {
        session
            .queue
            .init_cmdq(session.shared.as_mut_slice())
            .map_err(status_errno)?;
        write_gsp_rm_init_args(
            &mut state.page_tmp,
            session.shared.pt_dma,
            session.shared.pt_entries,
            GSP_CMDQ_OFFSET as u64,
            GSP_STATQ_OFFSET as u64,
        )
        .map_err(status_errno)?;
        session
            .rmargs_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;
        write_libos_init_args_v3(
            &mut state.page_tmp,
            logintr_addr,
            logrm_addr,
            logmnoc_addr,
            logdbg_addr,
            logroot_addr,
            loginit_addr,
            logkrnl_addr,
            rmargs_addr,
        )
        .map_err(status_errno)?;
        session
            .libos_args_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;

        let notify_op_addr = session.notify_op_dma.as_ref().ok_or(-12)?.mapping.address;
        let p = state.pci_info;
        let sys_params = GspSystemInfoParams {
            gpu_phys_addr: p.bar0_phys,
            gpu_phys_fb_addr: p.bar1_phys,
            gpu_phys_inst_addr: p.bar2_phys,
            domain: p.domain,
            bus: p.bus,
            device: p.device,
            function: p.function,
            vendor_id: p.vendor_id,
            device_id: p.device_id,
            subvendor_id: p.subvendor_id,
            subdevice_id: p.subdevice_id,
            revision_id: p.revision_id,
            is_primary: p.is_primary != 0,
            max_user_va: p.max_user_va,
            host_page_size: p.host_page_size,
            notify_op_shared_surface_phys_addr: notify_op_addr,
        };
        let sys_len = sys_params
            .encode(&mut state.tx_payload)
            .map_err(status_errno)?;
        let _ = session
            .queue
            .send_one_580(
                session.shared.as_mut_slice(),
                &mut state.scratch,
                func::GSP_SET_SYSTEM_INFO,
                &state.tx_payload[..sys_len],
                0,
                || Ok(()),
                || unsafe { nv_rs_gsp_queue_sync_write(q_handle) },
            )
            .map_err(status_errno)?;

        let reg_cfg = GspUnlockRegistryConfig {
            enable_resizable_bar: true,
            enable_dyn_bar1_p2p: unsafe { nv_rs_dyn_bar1_p2p() },
            unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
            disable_ecc: unsafe { nv_rs_disable_ecc() },
        };
        let reg_len =
            nv_rs_core::gpu::gsp_rpc::pack_unlock_registry(reg_cfg, &mut state.tx_payload)
                .map_err(|_| -22)?;
        let _ = session
            .queue
            .send_one_580(
                session.shared.as_mut_slice(),
                &mut state.scratch,
                func::SET_REGISTRY,
                &state.tx_payload[..reg_len],
                0,
                || Ok(()),
                || unsafe { nv_rs_gsp_queue_sync_write(q_handle) },
            )
            .map_err(status_errno)?;
        session.shared.sync_write();
    }

    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 2);
        nv_rs_gsp_log(pci, 20, fb_mb, (state.wpr_meta.frts_offset >> 20) as u32);
    }
    log_session_dma_layout(
        pci,
        session,
        radix3_lvl0_dma,
        ucodes_lvl0_dma,
        boot_dma_addr,
        sig_dma_addr,
    );
    Ok(())
}

#[inline(never)]
fn stage_execute_and_wait_gsp(
    pci: *mut c_void,
    guard: &mut LockedGpuRegisters,
    dma: &mut LinuxDma,
    session: &mut Ga102BootSession,
    state: &mut Ga102BootWorkspace,
    boot_app_version: u32,
) -> Result<u32, i32> {
    let pre_wlo = guard
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
        .unwrap_or(0)
        >> 4;
    let pre_whi = guard
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .unwrap_or(0)
        >> 4;
    let frts_lo_4k = (state.wpr_meta.frts_offset >> 12) as u32;
    unsafe { nv_rs_gsp_log(pci, 57, pre_wlo, pre_whi) };
    if pre_whi != 0 && pre_wlo < frts_lo_4k {
        if let Some(ul_params) = session.booter_unload_params {
            session.firmware_dma_exposed = true;
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let _ = run_fwsec_sb_ga102(pci, dma, guard, &mut session.fwsec_dma_retained);
            if session.fwsec_dma_retained {
                session.unquiesced_hs_exec = true;
            }
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_SEC2, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let ul_res =
                execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &ul_params, |us| unsafe {
                    nv_rs_os_busy_us(us);
                });
            if !hs_falcon_exec_is_quiesced(&ul_res) {
                session.unquiesced_hs_exec = true;
            }
            match ul_res {
                Ok(o) => unsafe { nv_rs_gsp_log(pci, 58, o.mailbox0, o.mailbox1) },
                Err(e) => unsafe { nv_rs_gsp_log(pci, 58, 0x8000_0000 | e.status().0, 0) },
            }
        }
    }

    session.firmware_dma_exposed = true;
    let frts_res = ensure_wpr2_frts_ga102(
        pci,
        dma,
        guard,
        state.wpr_meta.frts_offset,
        state.wpr_meta.frts_size,
        &mut session.fwsec_dma_retained,
    );
    if session.fwsec_dma_retained {
        session.unquiesced_hs_exec = true;
    }
    frts_res?;

    reset_into_riscv_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
        nv_rs_os_busy_us(us);
    })
    .map_err(status_errno)?;
    let libos_addr = session.libos_args_dma.as_ref().ok_or(-12)?.mapping.address;
    program_libos_boot_args_addr(guard, libos_addr).map_err(status_errno)?;

    let bl_params = *state.booter_load_params.as_ref().ok_or(-22)?;
    let bl_res = execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &bl_params, |us| unsafe {
        nv_rs_os_busy_us(us)
    });
    if !hs_falcon_exec_is_quiesced(&bl_res) {
        session.unquiesced_hs_exec = true;
    }
    let mut bl_out = bl_res.map_err(|e| status_errno(e.status()))?;
    unsafe { nv_rs_gsp_log(pci, 60, bl_out.mailbox0, bl_out.mailbox1) };
    if bl_out.mailbox0 == 0x29 {
        if let Some(ul_params) = session.booter_unload_params {
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let _ = run_fwsec_sb_ga102(pci, dma, guard, &mut session.fwsec_dma_retained);
            if session.fwsec_dma_retained {
                session.unquiesced_hs_exec = true;
            }
            let ul_res =
                execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &ul_params, |us| unsafe {
                    nv_rs_os_busy_us(us)
                });
            if !hs_falcon_exec_is_quiesced(&ul_res) {
                session.unquiesced_hs_exec = true;
            }
            if let Ok(o) = ul_res {
                if o.mailbox0 == 0 {
                    let retry_frts = ensure_wpr2_frts_ga102(
                        pci,
                        dma,
                        guard,
                        state.wpr_meta.frts_offset,
                        state.wpr_meta.frts_size,
                        &mut session.fwsec_dma_retained,
                    );
                    if session.fwsec_dma_retained {
                        session.unquiesced_hs_exec = true;
                    }
                    retry_frts?;
                    reset_into_riscv_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    })
                    .map_err(status_errno)?;
                    program_libos_boot_args_addr(guard, libos_addr).map_err(status_errno)?;
                    let retry_bl = execute_hs_falcon_ga102(
                        guard,
                        FalconRegs::GA102_SEC2,
                        &bl_params,
                        |us| unsafe { nv_rs_os_busy_us(us) },
                    );
                    if !hs_falcon_exec_is_quiesced(&retry_bl) {
                        session.unquiesced_hs_exec = true;
                    }
                    bl_out = retry_bl.map_err(|e| status_errno(e.status()))?;
                }
            }
        }
    }
    if bl_out.mailbox0 != 0 {
        return Err(-5);
    }

    guard
        .write32(riscv_reg::NV_PGSP_FALCON_OS, boot_app_version)
        .map_err(status_errno)?;
    let riscv_active = is_riscv_active_ga102(guard, FalconRegs::GA102_GSP).unwrap_or(false);
    let br_ret = guard.read32(0x0011_165c).unwrap_or(0);
    unsafe { nv_rs_gsp_log(pci, 61, u32::from(riscv_active), br_ret) };

    let mut host = BootBar0Host {
        regs: guard,
        reg_save_area: [0; 8],
        libos_args_dma: libos_addr,
        boot_app_version,
    };
    state.libos_args_dma = libos_addr;
    state.boot_app_version = boot_app_version;

    let init_res = match session.abi {
        GspAbiVersion::R620 => run_gsp_init_620_live(pci, session, state, &mut host),
        GspAbiVersion::R580 => match wait_gsp_init_done_live(
            pci,
            &mut session.queue,
            &mut session.shared,
            &mut host,
            &mut state.scratch,
        ) {
            Err(e) => Err(e),
            Ok(seq_cmds) => {
                idx::zero(&mut state.tx_payload[..GSP_STATIC_INFO_BYTES]);
                match sysmem_rpc_call(
                    GspAbiVersion::R580,
                    &mut session.queue,
                    &mut session.shared,
                    &mut host,
                    &mut state.scratch,
                    &mut state.nvdm_buf,
                    func::GET_GSP_STATIC_INFO,
                    &state.tx_payload[..GSP_STATIC_INFO_BYTES],
                    &mut state.rx_payload,
                    GSP_STATIC_INFO_BYTES,
                    GSP_RPC_POLL_ITERS,
                )
                .map_err(status_errno)
                {
                    Err(e) => Err(e),
                    Ok((st_info, info_len)) => {
                        if st_info == NvStatus::OK
                            && GspStaticInfo::parse_into(
                                &state.rx_payload[..info_len],
                                &mut session.static_info,
                            )
                        {
                            session.has_static_info = true;
                        }
                        unsafe {
                            nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, seq_cmds);
                            nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
                        }
                        if st_info != NvStatus::OK {
                            Err(status_errno(st_info))
                        } else if !session.has_static_info {
                            Err(status_errno(nv_rs_core::rmapi::status::INVALID_DATA))
                        } else {
                            Ok(seq_cmds)
                        }
                    }
                }
            }
        },
    };

    if let Err(e) = init_res {
        if let Some(ref b) = session.loginit_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut state.rx_payload, 102);
        }
        if let Some(ref b) = session.logrm_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut state.rx_payload, 103);
        }
        if let Some(ref b) = session.logkrnl_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut state.rx_payload, 105);
        }
        return Err(e);
    }
    init_res
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_ga102_boot_sequence(
    lease: &GpuLease,
    pci: *mut c_void,
    suspend_gen: u64,
    dma: &mut LinuxDma,
    session: &mut Ga102BootSession,
    state: &mut Ga102BootWorkspace,
    pack: &GspBootPack<'_>,
    signature: &[u8],
    radix3_lvl0_dma: u64,
    fwimage_len: u64,
    ucodes_lvl0_dma: u64,
    ucodes_len: u64,
) -> Result<u32, i32> {
    let res = (|| -> Result<u32, i32> {
        allocate_session_dma_buffers(session, dma)?;

        if let (Some(bl_d), Some(bl_i)) = (
            pack.section(pack_kind::SEC2_BL_DESC),
            pack.section(pack_kind::SEC2_BL_IMG),
        ) {
            state.bl_desc = GenericBlDesc::parse(bl_d).ok();
            let n = bl_i.len().min(state.bl_img.len());
            idx::copy(&mut state.bl_img[..n], &bl_i[..n]);
            state.bl_img_len = n;
        }

        let s_dma = DmaBuffer::allocate(dma, signature.len() as u64)?;
        let s_addr = s_dma.mapping.address;
        session.boot_sig_dma = Some(s_dma);
        if let Some(ref b) = session.boot_sig_dma {
            b.write_all(dma, signature)?;
        }

        let mut guard = unsafe { lease.lock_register_io() }?;
        if unsafe { crate::pci::boot_dma_invalidated_for(pci, suspend_gen) } {
            return Err(-5);
        }
        maybe_unlock_ada_tensor(&mut guard, session.gpu_id);

        let debug_mode = is_debug_mode_ga100(&mut guard).map_err(status_errno)?;
        let (k_bdesc, k_bimg) = if debug_mode {
            (pack_kind::BOOT_DESC_DBG, pack_kind::BOOT_IMG_DBG)
        } else {
            (pack_kind::BOOT_DESC_PROD, pack_kind::BOOT_IMG_PROD)
        };
        let boot_desc =
            RiscvBootDesc::parse(pack.section(k_bdesc).ok_or(-22)?).map_err(status_errno)?;
        let boot_img = pack.section(k_bimg).ok_or(-22)?;
        let b_dma = DmaBuffer::allocate(dma, boot_img.len() as u64)?;
        let b_addr = b_dma.mapping.address;
        session.boot_img_dma = Some(b_dma);
        if let Some(ref b) = session.boot_img_dma {
            b.write_all(dma, boot_img)?;
        }

        let meta_load =
            BooterPatchMeta::parse(pack.section(pack_kind::LOAD_PATCH_META).ok_or(-22)?)
                .map_err(status_errno)?;
        let sec2_fuse_load = read_sec2_ucode_fuse_version_ga100(&mut guard, meta_load.ucode_id)
            .map_err(status_errno)?;
        let meta_unload =
            BooterPatchMeta::parse(pack.section(pack_kind::UNLOAD_PATCH_META).ok_or(-22)?)
                .map_err(status_errno)?;
        let sec2_fuse_unload = read_sec2_ucode_fuse_version_ga100(&mut guard, meta_unload.ucode_id)
            .map_err(status_errno)?;
        unsafe {
            nv_rs_gsp_log(
                pci,
                10,
                u32::from(debug_mode),
                (sec2_fuse_unload << 16) | (sec2_fuse_load & 0xffff),
            );
        }

        let wpr_meta_addr = session.wpr_dma.as_ref().ok_or(-12)?.mapping.address;
        prepare_booter_dma_into(
            dma,
            pack,
            debug_mode,
            sec2_fuse_load,
            true,
            wpr_meta_addr,
            &mut session.booter_load_dma,
            &mut state.booter_load_params,
        )?;
        prepare_booter_dma_into(
            dma,
            pack,
            debug_mode,
            sec2_fuse_unload,
            false,
            wpr_meta_addr,
            &mut session.booter_unload_dma,
            &mut session.booter_unload_params,
        )?;
        if let Some(ref b) = session.booter_load_dma {
            log_dma_addr(pci, 121, b.mapping.address);
        }
        if let Some(ref b) = session.booter_unload_dma {
            log_dma_addr(pci, 122, b.mapping.address);
        }

        stage_wpr_and_init_rpcs(
            pci,
            &mut guard,
            dma,
            session,
            state,
            radix3_lvl0_dma,
            fwimage_len,
            ucodes_lvl0_dma,
            ucodes_len,
            b_addr,
            boot_img.len() as u64,
            &boot_desc,
            s_addr,
            signature.len() as u64,
        )?;

        stage_execute_and_wait_gsp(pci, &mut guard, dma, session, state, boot_desc.app_version)
    })();

    // On a successful boot, GSP is executing out of WPR2 and no longer reads the boot image,
    // signature, or booter-load buffers. On boot failure, retain them in `session` until
    // teardown quiesces GSP/SEC2.
    if res.is_ok() && !session.unquiesced_hs_exec {
        if let Some(b) = session.booter_load_dma.take() {
            b.release(dma);
        }
        if let Some(b) = session.boot_img_dma.take() {
            b.release(dma);
        }
        if let Some(b) = session.boot_sig_dma.take() {
            b.release(dma);
        }
    }
    res
}

/// Sends a single `GSP_RM_CONTROL` (`0x4c`) RPC whose params are already staged at
/// `ws.tx_payload[RM_CONTROL_HEADER_BYTES..RM_CONTROL_HEADER_BYTES + params_size]`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn send_gsp_rm_control_in_ws<H: GspCallHost>(
    abi: GspAbiVersion,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut H,
    ws: &mut Ga102BootWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    params_size: usize,
    max_polls: u32,
) -> Result<(NvStatus, usize), NvStatus> {
    let total = RM_CONTROL_HEADER_BYTES
        .checked_add(params_size)
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let hdr = RmControlHeader {
        client,
        object,
        cmd,
        status: 0,
        params_size: 0,
    };
    hdr.encode(&[], &mut ws.tx_payload[..RM_CONTROL_HEADER_BYTES])
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    idx::put_u32(&mut ws.tx_payload, 16, params_size as u32);
    sysmem_rpc_call(
        abi,
        queue,
        shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::GSP_RM_CONTROL,
        &ws.tx_payload[..total],
        &mut ws.rx_payload,
        total,
        max_polls,
    )
}

/// Queries live FB topology (`FBP_COUNT`, `BUS_WIDTH`, `RAM_TYPE`, `FBP_MASK`, `L2CACHE_SIZE`,
/// `LTC_COUNT`, `LTC_MASK`, and optional `BANK_SWIZZLE_ALIGNMENT`) from GSP-RM via
/// `NV2080_CTRL_CMD_FB_GET_INFO_V2` (`0x2080_1303`).
#[inline(never)]
pub(crate) fn probe_gsp_fb_topology(
    session: &mut Ga102BootSession,
    ws: &mut Ga102BootWorkspace,
) -> Option<FbTopology> {
    let (ic, isub) = if session.abi == GspAbiVersion::R620 {
        (
            session.static_info_620.internal_client,
            session.static_info_620.internal_subdevice,
        )
    } else {
        (
            session.static_info.internal_client,
            session.static_info.internal_subdevice,
        )
    };
    if ic == 0 || isub == 0 || session.pci.is_null() {
        return None;
    }
    let mut host = GspPciHost::with_ws(session.pci, ws);
    probe_gsp_fb_topology_with_host(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        &mut host,
        ws,
        ic,
        isub,
        GSP_RPC_POLL_ITERS,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn probe_gsp_fb_topology_with_host<H: GspCallHost>(
    abi: GspAbiVersion,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut H,
    ws: &mut Ga102BootWorkspace,
    ic: u32,
    isub: u32,
    max_polls: u32,
) -> Option<FbTopology> {
    const V2_BYTES: usize = 1028;
    const INDICES: [u32; 7] = [
        0x04, // FBP_COUNT
        0x0b, // BUS_WIDTH
        0x0d, // RAM_TYPE
        0x1a, // FBP_MASK
        0x1b, // L2CACHE_SIZE
        0x22, // LTC_COUNT
        0x2b, // LTC_MASK
    ];
    let base = RM_CONTROL_HEADER_BYTES;
    if base + V2_BYTES > ws.tx_payload.len() || base + V2_BYTES > ws.rx_payload.len() {
        return None;
    }
    idx::zero(&mut ws.tx_payload[base..base + V2_BYTES]);
    idx::put_u32(&mut ws.tx_payload, base, INDICES.len() as u32);
    for (i, &info_idx) in INDICES.iter().enumerate() {
        idx::put_u32(&mut ws.tx_payload, base + 4 + i * 8, info_idx);
    }
    let Ok((NvStatus::OK, rx_len)) = send_gsp_rm_control_in_ws(
        abi,
        queue,
        shared,
        host,
        ws,
        ic,
        isub,
        0x2080_1303,
        V2_BYTES,
        max_polls,
    ) else {
        return None;
    };
    if rx_len < base + 4 + INDICES.len() * 8 {
        return None;
    }
    let fbp_count = idx::u32(&ws.rx_payload, base + 8);
    let bus_width = idx::u32(&ws.rx_payload, base + 16);
    let ram_type = idx::u32(&ws.rx_payload, base + 24);
    let fbp_mask = idx::u32(&ws.rx_payload, base + 32);
    let l2_size = idx::u32(&ws.rx_payload, base + 40);
    let ltc_count = idx::u32(&ws.rx_payload, base + 48);
    let ltc_mask = idx::u32(&ws.rx_payload, base + 56);
    if bus_width == 0 {
        return None;
    }
    let bank_swizzle_alignment = {
        idx::zero(&mut ws.tx_payload[base..base + V2_BYTES]);
        idx::put_u32(&mut ws.tx_payload, base, 1);
        idx::put_u32(&mut ws.tx_payload, base + 4, 0x06); // BANK_SWIZZLE_ALIGNMENT
        match send_gsp_rm_control_in_ws(
            abi,
            queue,
            shared,
            host,
            ws,
            ic,
            isub,
            0x2080_1303,
            V2_BYTES,
            max_polls,
        ) {
            Ok((NvStatus::OK, sw_len)) if sw_len >= base + 12 => {
                Some(idx::u32(&ws.rx_payload, base + 8))
            }
            _ => None,
        }
    };
    Some(FbTopology {
        bus_width,
        ram_type,
        fbp_count,
        fbp_mask,
        ltc_count,
        ltc_mask,
        lts_count: 0,
        l2_size,
        bank_swizzle_alignment,
    })
}

/// Runs the GA102/GA106 HS-Falcon FWSEC/Booter + R620 `GSP_INIT` diagnostic boot sequence
/// and FB topology probe, then cleanly tears down GSP-RM before returning.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn boot_ga102_r620_diagnostic(
    lease: &GpuLease,
    boot_id: BootId,
    _level: u32,
) -> Result<(), i32> {
    let family = boot_id.arch_family().ok_or(-95)?;
    let fw_family = GspFirmwareChipFamily::from_boot_id(&boot_id);
    if fw_family != GspFirmwareChipFamily::Ga10x {
        return Err(-95);
    }
    let pci = lease.pci_token();
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let suspend_gen = unsafe { crate::pci::nv_rs_pci_suspend_dma_gen(pci) };

    let (loaded_fw, loaded_uc, resolved_abi, fw_release) =
        match unsafe { LoadedFirmware::request_gsp(pci, fw_family) } {
            Ok(v) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, v.0.size as u32) };
                v
            }
            Err(err) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, err as u32) };
                return Err(err);
            }
        };
    let loaded_pack = unsafe { LoadedFirmware::request_boot_pack(pci, fw_family) }?;
    let pack = GspBootPack::parse(loaded_pack.bytes()).map_err(status_errno)?;

    let elf = GspFirmware::parse(loaded_fw.bytes()).map_err(|_| -22)?;
    let fwimage = elf.fwimage().ok_or(-22)?;
    let profile = boot_id.profile().ok_or(-95)?;
    let signature = elf.signature_for(&profile, false).ok_or(-22)?;

    let reservation = GA102_DMA_RETIREMENTS
        .iter()
        .find_map(|slot| slot.reserve(gpu_id))
        .ok_or(-28)?;

    let radix3 = Radix3Owned::allocate(pci, fwimage)?;
    let radix3_lvl0_dma = radix3.lvl0_dma;
    let (ucodes_radix3, ucodes_lvl0_dma, ucodes_len) = if let Some(ref uc) = loaded_uc {
        let r = Radix3Owned::allocate(pci, uc.bytes())?;
        let lvl0 = r.lvl0_dma;
        (Some(r), lvl0, uc.bytes().len() as u64)
    } else {
        (None, 0, 0)
    };
    let shared = SharedQueueOwned::allocate(pci, resolved_abi)?;

    let mut ws = HeapGa102Workspace::allocate()?;
    if unsafe { nv_rs_gsp_pci_info(pci, &mut ws.as_mut().pci_info) } != 0 {
        return Err(-5);
    }
    let mut session = HeapGa102Session::allocate(
        pci,
        gpu_id,
        family,
        resolved_abi,
        fw_release,
        shared,
        radix3,
        ucodes_radix3,
    )?;

    let mut dma = acquire_dma_with_fallback(|bits| {
        unsafe { LinuxDma::from_owned_pci(pci, bits) }.map_err(|e| e.0)
    })?;
    let mut bus_master = crate::pci::BootBusMaster::default();
    let boot_res: Result<(), i32> = (|| {
        unsafe { bus_master.enable(pci) }?;
        run_ga102_boot_sequence(
            lease,
            pci,
            suspend_gen,
            &mut dma,
            session.as_mut(),
            ws.as_mut(),
            &pack,
            signature,
            radix3_lvl0_dma,
            fwimage.len() as u64,
            ucodes_lvl0_dma,
            ucodes_len,
        )?;
        Ok(())
    })();
    let succeeded = boot_res.is_ok();
    if succeeded {
        let fb_topology = probe_gsp_fb_topology(session.as_mut(), ws.as_mut());
        if let Some(topo) = fb_topology {
            unsafe {
                nv_rs_gsp_log(pci, 84, topo.bus_width, topo.fbp_count);
                nv_rs_gsp_log(pci, 85, topo.ltc_count, topo.l2_size);
            }
        }
    }

    let invalidated = unsafe { crate::pci::boot_dma_invalidated_for(pci, suspend_gen) };
    let dma_exposed =
        session.as_mut().firmware_dma_exposed || session.as_mut().sysmem_flush_programmed;
    let engines_stopped = session.as_mut().teardown_engines_and_verify_quiesced(
        &mut dma,
        ws.as_mut(),
        succeeded,
        invalidated,
    );
    let disabled = unsafe { bus_master.confirm_disabled_for_gen(pci, suspend_gen) };
    let mastering_disabled =
        disabled.is_ok() || (!dma_exposed && disabled == Err(crate::pci::ESTALE));
    let flush_cleared = if !session.as_mut().sysmem_flush_programmed {
        true
    } else if engines_stopped && mastering_disabled && !invalidated && disabled.is_ok() {
        let mut host = GspPciHost::new(pci);
        clear_sysmem_flush_regs(&mut host)
    } else {
        false
    };
    let post_invalidated = unsafe { crate::pci::boot_dma_invalidated_for(pci, suspend_gen) };
    if can_release_diagnostic_dma(
        dma_exposed,
        engines_stopped,
        mastering_disabled,
        flush_cleared,
        post_invalidated,
    ) {
        session.as_mut().release_all_dma(&mut dma);
        match dma.close_in_place() {
            Ok(()) => super::diagnostic_boot_result(boot_res, !post_invalidated),
            Err(close_err) => {
                retire_ga102_dma(gpu_id, reservation, dma, session.as_mut());
                boot_res.and(Err(close_err.0))
            }
        }
    } else {
        retire_ga102_dma(gpu_id, reservation, dma, session.as_mut());
        super::diagnostic_boot_result(boot_res, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::{
        gsp_msgq::{GSP_STATQ_OFFSET, MSGQ_ENTRY_OFF},
        gsp_rpc::{
            mctp_create_nvdm_header, mctp_create_transport_header, pack_message_620, MCTP_MAGIC,
            NV_PGSP_MSGQ_TAIL_0,
        },
        nvkv::{sc_key, NvkvWriter},
    };
    use std::collections::BTreeMap;

    struct MockGspHost {
        regs: BTreeMap<u32, u32>,
    }

    impl MockGspHost {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
            }
        }

        fn set_reg(&mut self, offset: u32, val: u32) {
            self.regs.insert(offset, val);
        }
    }

    impl RegisterIo for MockGspHost {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(self.regs.get(&offset).copied().unwrap_or(0))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs.insert(offset, value);
            Ok(())
        }
    }

    impl SequencerHost for MockGspHost {
        fn delay_us(&mut self, _us: u32) {}
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    impl GspCallHost for MockGspHost {}

    fn init_sysmem_statq_620(
        shared: &mut [u8],
        queue: &mut SysmemGspQueue,
        host: &mut MockGspHost,
    ) {
        queue.init_cmdq_620(shared, host).unwrap();
        idx::put_u16(shared, GSP_STATQ_OFFSET, 2);
        idx::put_u16(shared, GSP_STATQ_OFFSET + 2, 0);
        idx::put_u32(shared, GSP_STATQ_OFFSET + 4, GSP_STATQ_BYTES_620 as u32);
        idx::put_u32(shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(shared, GSP_STATQ_OFFSET + 12, 127);
        idx::put_u32(shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert!(queue.try_link_statq_620(shared, host).unwrap());
    }

    fn push_sysmem_statq_packet_620(
        shared: &mut [u8],
        host: &mut MockGspHost,
        statq_head: &mut u32,
        hdr: &RpcHeader,
        payload: &[u8],
    ) {
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let (len, _) =
            pack_message_620(&mut frame, NVDM_TYPE_RM_RPC, hdr, payload, false, None).unwrap();
        let slot = (*statq_head % 127) as usize;
        let dst = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + slot * MSG_PAGE_BYTES;
        shared[dst..dst + len].copy_from_slice(&frame[..len]);
        *statq_head = statq_head.wrapping_add(1);
        host.set_reg(NV_PGSP_MSGQ_HEAD_0, *statq_head);
    }

    fn push_sysmem_statq_gmcapi_620(
        shared: &mut [u8],
        host: &mut MockGspHost,
        statq_head: &mut u32,
        hdr: &GmcApiHeader,
        payload: &[u8],
    ) {
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let gmc_len = GMCAPI_HEADER_BYTES + payload.len();
        let total = MSG_ELEM_HDR_620_NO_ENC + gmc_len;
        idx::put_u32(&mut frame, 0x00, MCTP_MAGIC);
        idx::put_u32(&mut frame, 0x04, total as u32);
        idx::put_u32(&mut frame, 0x08, mctp_create_transport_header(1, 1, 0, 0, 0));
        idx::put_u32(&mut frame, 0x0c, mctp_create_nvdm_header(NVDM_TYPE_GMCAPI));
        idx::put_u32(&mut frame, 0x10, gmc_len as u32);
        hdr.encode(&mut frame[MSG_ELEM_HDR_620_NO_ENC..MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES])
            .unwrap();
        frame[MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES..total].copy_from_slice(payload);
        let slot = (*statq_head % 127) as usize;
        let dst = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + slot * MSG_PAGE_BYTES;
        shared[dst..dst + total].copy_from_slice(&frame[..total]);
        *statq_head = statq_head.wrapping_add(1);
        host.set_reg(NV_PGSP_MSGQ_HEAD_0, *statq_head);
    }

    #[test]
    fn boot_pack_candidates_match_chip_families() {
        assert_eq!(
            boot_pack_candidates(GspFirmwareChipFamily::Tu10x)[0],
            b"nvidia/nvdriver/tu102_boot.fw\0"
        );
        assert_eq!(
            boot_pack_candidates(GspFirmwareChipFamily::Tu11x)[0],
            b"nvidia/nvdriver/tu116_boot.fw\0"
        );
        assert_eq!(
            boot_pack_candidates(GspFirmwareChipFamily::Ga100)[0],
            b"nvidia/nvdriver/ga100_boot.fw\0"
        );
        assert_eq!(
            boot_pack_candidates(GspFirmwareChipFamily::Ga10x)[0],
            b"nvidia/nvdriver/ga102_boot.fw\0"
        );
        assert_eq!(
            boot_pack_candidates(GspFirmwareChipFamily::Ad10x)[0],
            b"nvidia/nvdriver/ad102_boot.fw\0"
        );
    }

    #[test]
    fn r620_fw_heap_size_matches_ga10x_clamp() {
        // 12 GiB GA106/GA102: 7 + 8 + 55 + 96 + ceil(12*96 KiB -> 2 MiB) = 168 MiB
        assert_eq!(compute_r620_fw_heap_size_ga10x(12u64 << 30), 168u64 << 20);
        // 24 GiB GA102: 166 + ceil(24*96 KiB = 2304 KiB -> 3 MiB) = 169 MiB
        assert_eq!(compute_r620_fw_heap_size_ga10x(24u64 << 30), 169u64 << 20);
        // Huge FB clamps at 220 MiB
        assert_eq!(
            compute_r620_fw_heap_size_ga10x(1024u64 << 30),
            220u64 << 20
        );
    }

    #[test]
    fn hs_falcon_exec_quiesce_policy_distinguishes_error_variants() {
        let ok: Result<HsFalconOutcome, HsFalconExecError> = Ok(HsFalconOutcome {
            mailbox0: 0,
            mailbox1: 0,
        });
        assert!(hs_falcon_exec_is_quiesced(&ok));

        let q: Result<HsFalconOutcome, HsFalconExecError> =
            Err(HsFalconExecError::Quiesced(NvStatus(0x65)));
        assert!(hs_falcon_exec_is_quiesced(&q));

        let inv: Result<HsFalconOutcome, HsFalconExecError> =
            Err(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT));
        assert!(!hs_falcon_exec_is_quiesced(&inv));

        let unq: Result<HsFalconOutcome, HsFalconExecError> = Err(HsFalconExecError::Unquiesced {
            exec_err: NvStatus(0x65),
            cleanup_err: NvStatus(0x40),
            engine_quiesced: false,
            transcfg_restored: false,
        });
        assert!(!hs_falcon_exec_is_quiesced(&unq));
    }

    #[test]
    fn sysmem_rpc_call_tracked_discards_late_multipart_reply_and_rejects_malformed_cont() {
        let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = std::vec![0u8; GA102_SCRATCH_BYTES];
        let mut nvdm_buf = std::vec![0u8; GA102_SCRATCH_BYTES];
        let mut rx_out = std::vec![0u8; 4096];
        let mut host = MockGspHost::new();
        let mut queue = SysmemGspQueue::new();
        init_sysmem_statq_620(&mut shared_buf, &mut queue, &mut host);
        let mut statq_head = 0u32;

        // Advance tx_seq to 2, then time out an RPC at start_seq = 2.
        queue.tx_seq = 2;
        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let timeout_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::GSP_RM_CONTROL,
            &[0u8; 16],
            &mut rx_out,
            64,
            1,
        );
        assert_eq!(timeout_res, Err((NvStatus(0x65), true)));
        assert_eq!(queue.tx_seq, 3);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, queue.tx_write_ptr);

        // Enqueue late primary seq 2 + late continuation seq 3 for the timed-out RPC,
        // followed by current reply primary seq 3 + current continuation seq 4.
        let mut late_p = RpcHeader::request(func::GSP_RM_CONTROL, 32, 2, 0);
        late_p.rpc_result = 0;
        let mut late_c = RpcHeader::request(func::CONTINUATION_RECORD, 32, 3, 0);
        late_c.rpc_result = 0;
        let mut cur_p = RpcHeader::request(func::FREE, 16, 3, 0);
        cur_p.rpc_result = 0;
        let mut cur_c = RpcHeader::request(func::CONTINUATION_RECORD, 16, 4, 0);
        cur_c.rpc_result = 0;
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &late_p, &[0xaa; 32]);
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &late_c, &[0xbb; 32]);
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &cur_p, &[0x11; 16]);
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &cur_c, &[0x22; 16]);

        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let ok_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::FREE,
            &[0u8; 16],
            &mut rx_out,
            32,
            16,
        );
        assert_eq!(ok_res, Ok((NvStatus::OK, 32)));
        assert_eq!(&rx_out[..16], &[0x11; 16]);
        assert_eq!(&rx_out[16..32], &[0x22; 16]);

        // Malformed continuation for the current reply (after primary at seq 4, bad continuation seq 6)
        // must still return Err((NvStatus(0x25), true)).
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, queue.tx_write_ptr);
        let mut cur_p2 = RpcHeader::request(func::FREE, 16, 4, 0);
        cur_p2.rpc_result = 0;
        let mut bad_c = RpcHeader::request(func::CONTINUATION_RECORD, 16, 6, 0);
        bad_c.rpc_result = 0;
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &cur_p2, &[0x33; 16]);
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &bad_c, &[0x44; 16]);

        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let bad_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::FREE,
            &[0u8; 16],
            &mut rx_out,
            32,
            16,
        );
        assert_eq!(bad_res, Err((NvStatus(0x25), true)));

        // Stray continuation before primary with no preceding late primary must also fail with 0x25.
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, queue.tx_write_ptr);
        let mut stray_c = RpcHeader::request(func::CONTINUATION_RECORD, 16, 5, 0);
        stray_c.rpc_result = 0;
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &stray_c, &[0x55; 16]);
        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let stray_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::FREE,
            &[0u8; 16],
            &mut rx_out,
            32,
            16,
        );
        assert_eq!(stray_res, Err((NvStatus(0x25), true)));
    }

    #[test]
    fn r620_gsp_init_gmcapi_handshake_and_fb_topology_probe() {
        let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut host = MockGspHost::new();
        let mut queue = SysmemGspQueue::new();
        init_sysmem_statq_620(&mut shared_buf, &mut queue, &mut host);
        let mut statq_head = 0u32;

        // Pre-populate GSP_INIT response (sequence 0, param = 0) with NVKV static config.
        let mut sc_buf = [0u8; 512];
        let sc_len = {
            let mut w = NvkvWriter::new(&mut sc_buf);
            let uuid = [0x12u8; 16];
            w.set_array8(0, sc_key::GPU_GID_SHA1, &uuid).unwrap();
            w.set_string8(0, sc_key::GPU_NAME_STRING, b"NVIDIA GeForce RTX 3060")
                .unwrap();
            w.set_imm32(0, sc_key::INTERNAL_CLIENT_HANDLE, 0xc1d0_0001)
                .unwrap();
            w.set_imm32(0, sc_key::INTERNAL_SUBDEVICE_HANDLE, 0x50b0_0001)
                .unwrap();
            w.bytes_written()
        };
        let init_resp_hdr = GmcApiHeader::response(gmcapi_cmd::GSP_INIT, sc_len as u32, 0, 0);
        push_sysmem_statq_gmcapi_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &init_resp_hdr,
            &sc_buf[..sc_len],
        );

        let mut ws = HeapGa102Workspace::allocate().unwrap();
        let pci_info = GspPciInfo {
            bar0_phys: 0xf600_0000,
            bar1_phys: 0x40_0000_0000,
            bar2_phys: 0x44_0000_0000,
            max_user_va: 0x7fff_ffff_f000,
            host_page_size: 4096,
            domain: 0,
            vendor_id: 0x10de,
            device_id: 0x2504,
            subvendor_id: 0x1462,
            subdevice_id: 0x397d,
            bus: 1,
            device: 0,
            function: 0,
            revision_id: 0xa1,
            is_primary: 1,
            pad: [0; 3],
        };
        let si = build_r620_system_info(
            ArchFamily::Ampere,
            GspFwRelease::V620_73_04,
            &pci_info,
            0x1_0000_0000,
            true,
            true,
            false,
        );
        let mut static_info = GspStaticInfo::empty();
        let mut static_info_620 = R620GspStaticConfig::empty();
        let mut has_static_info = false;
        {
            let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
            let seq_cmds = run_gsp_init_620_with_host(
                ptr::null_mut(),
                &mut queue,
                &mut shared,
                &mut static_info,
                &mut static_info_620,
                &mut has_static_info,
                ws.as_mut(),
                &mut host,
                &si,
                0x2000_0000,
                0,
                16,
                || {},
                || {},
                |_| {},
            )
            .expect("R620 GSP_INIT handshake must succeed");
            assert_eq!(seq_cmds, 0);
        }
        assert!(has_static_info);
        assert_eq!(static_info.gpu_uuid, [0x12u8; 16]);
        assert_eq!(static_info_620.internal_client, 0xc1d0_0001);
        assert_eq!(static_info_620.internal_subdevice, 0x50b0_0001);

        // Now queue two synthetic 0x2080_1303 RM_CONTROL replies for `probe_gsp_fb_topology_with_host`:
        // 1) main 7-entry FB info reply (seq = queue.tx_seq)
        // 2) bank swizzle alignment reply (seq = queue.tx_seq + 1)
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, queue.tx_write_ptr);
        let base = RM_CONTROL_HEADER_BYTES;
        let v2_bytes = 1028usize;
        let mut reply1 = std::vec![0u8; base + v2_bytes];
        idx::put_u32(&mut reply1, base, 7);
        idx::put_u32(&mut reply1, base + 8, 3); // fbp_count
        idx::put_u32(&mut reply1, base + 16, 192); // bus_width
        idx::put_u32(&mut reply1, base + 24, 17); // ram_type (GDDR6)
        idx::put_u32(&mut reply1, base + 32, 0x7); // fbp_mask
        idx::put_u32(&mut reply1, base + 40, 3072); // l2_size (KiB)
        idx::put_u32(&mut reply1, base + 48, 6); // ltc_count
        idx::put_u32(&mut reply1, base + 56, 0x3f); // ltc_mask
        let mut hdr1 = RpcHeader::request(func::GSP_RM_CONTROL, reply1.len() as u32, queue.tx_seq, 0);
        hdr1.rpc_result = 0;

        let mut reply2 = std::vec![0u8; base + v2_bytes];
        idx::put_u32(&mut reply2, base, 1);
        idx::put_u32(&mut reply2, base + 8, 0x1000); // bank_swizzle_alignment
        let mut hdr2 =
            RpcHeader::request(func::GSP_RM_CONTROL, reply2.len() as u32, queue.tx_seq + 1, 0);
        hdr2.rpc_result = 0;

        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &hdr1, &reply1);
        push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &hdr2, &reply2);
        let _ = host.read32(NV_PGSP_MSGQ_TAIL_0);

        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let topo = probe_gsp_fb_topology_with_host(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            ws.as_mut(),
            static_info_620.internal_client,
            static_info_620.internal_subdevice,
            16,
        )
        .expect("probe_gsp_fb_topology must parse synthetic reply");
        assert_eq!(topo.fbp_count, 3);
        assert_eq!(topo.bus_width, 192);
        assert_eq!(topo.ram_type, 17);
        assert_eq!(topo.fbp_mask, 0x7);
        assert_eq!(topo.l2_size, 3072);
        assert_eq!(topo.ltc_count, 6);
        assert_eq!(topo.ltc_mask, 0x3f);
        assert_eq!(topo.bank_swizzle_alignment, Some(0x1000));
    }

    #[test]
    fn verify_gsp_sec2_stopped_requires_both_resets_and_dma_idle() {
        let mut host = MockGspHost::new();
        host.set_reg(0, 0x1720_00a1);
        host.set_reg(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD,
            flcn_off::DMATRFCMD_IDLE,
        );
        host.set_reg(
            FalconRegs::GA102_GSP.reg_base + flcn_off::DMATRFCMD,
            flcn_off::DMATRFCMD_IDLE,
        );
        assert!(verify_gsp_sec2_stopped(&mut host, |_| {}));

        // GSP DMA engine still busy -> must NOT confirm stopped.
        host.set_reg(FalconRegs::GA102_GSP.reg_base + flcn_off::DMATRFCMD, 0);
        assert!(!verify_gsp_sec2_stopped(&mut host, |_| {}));

        // Restore GSP idle, clear SEC2 idle -> must NOT confirm stopped.
        host.set_reg(
            FalconRegs::GA102_GSP.reg_base + flcn_off::DMATRFCMD,
            flcn_off::DMATRFCMD_IDLE,
        );
        host.set_reg(FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD, 0);
        assert!(!verify_gsp_sec2_stopped(&mut host, |_| {}));

        // Lost GPU (all-ones read) -> must NOT confirm stopped.
        host.set_reg(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD,
            u32::MAX,
        );
        assert!(!verify_gsp_sec2_stopped(&mut host, |_| {}));
    }

    #[test]
    fn clear_sysmem_flush_regs_clears_both_niso_regs_and_rejects_lost_bar0() {
        let mut host = MockGspHost::new();
        host.set_reg(0, 0x1720_00a1);
        host.set_reg(REG_PFB_NISO_FLUSH_SYSMEM_ADDR, 0xdead_beef);
        host.set_reg(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, 0x12);
        assert!(clear_sysmem_flush_regs(&mut host));
        assert_eq!(host.read32(REG_PFB_NISO_FLUSH_SYSMEM_ADDR), Ok(0));
        assert_eq!(host.read32(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI), Ok(0));

        // Lost GPU (BAR0[0] == u32::MAX) must fail closed without reporting cleared.
        host.set_reg(0, u32::MAX);
        host.set_reg(REG_PFB_NISO_FLUSH_SYSMEM_ADDR, 0x1234_5678);
        assert!(!clear_sysmem_flush_regs(&mut host));
        assert_eq!(
            host.read32(REG_PFB_NISO_FLUSH_SYSMEM_ADDR),
            Ok(0x1234_5678)
        );
    }

    #[test]
    fn can_release_diagnostic_dma_fails_closed_on_any_unconfirmed_containment() {
        assert!(can_release_diagnostic_dma(true, true, true, true, false));
        // Unconfirmed engine stop (e.g. unquiesced Booter error or failed reset/unload).
        assert!(!can_release_diagnostic_dma(true, false, true, true, false));
        // Unconfirmed PCI Bus Master disable.
        assert!(!can_release_diagnostic_dma(true, true, false, true, false));
        // NISO flush registers not cleared before freeing flush page.
        assert!(!can_release_diagnostic_dma(true, true, true, false, false));
        // Suspend invalidated DMA after firmware/flush exposure.
        assert!(!can_release_diagnostic_dma(true, true, true, true, true));
        // Before any DMA exposure, suspend invalidation does not block release once mastering is off.
        assert!(can_release_diagnostic_dma(false, true, true, true, true));
    }

    #[test]
    fn clear_sysmem_flush_regs_requires_zero_readback() {
        struct StickyFlushHost {
            regs: BTreeMap<u32, u32>,
            ignore_writes_to: Option<u32>,
            fail_reads_of: Option<u32>,
        }
        impl RegisterIo for StickyFlushHost {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.fail_reads_of == Some(offset) {
                    return Err(NvStatus(0x40));
                }
                Ok(self.regs.get(&offset).copied().unwrap_or(0))
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if self.ignore_writes_to != Some(offset) {
                    self.regs.insert(offset, value);
                }
                Ok(())
            }
        }

        // Write to LO succeeds but register still reads back nonzero -> must return false.
        let mut sticky_lo = StickyFlushHost {
            regs: BTreeMap::from([
                (0, 0x1720_00a1),
                (REG_PFB_NISO_FLUSH_SYSMEM_ADDR, 0xdead_beef),
                (REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, 0x12),
            ]),
            ignore_writes_to: Some(REG_PFB_NISO_FLUSH_SYSMEM_ADDR),
            fail_reads_of: None,
        };
        assert!(!clear_sysmem_flush_regs(&mut sticky_lo));

        // Write to HI succeeds but register still reads back nonzero -> must return false.
        let mut sticky_hi = StickyFlushHost {
            regs: BTreeMap::from([
                (0, 0x1720_00a1),
                (REG_PFB_NISO_FLUSH_SYSMEM_ADDR, 0xdead_beef),
                (REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, 0x12),
            ]),
            ignore_writes_to: Some(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI),
            fail_reads_of: None,
        };
        assert!(!clear_sysmem_flush_regs(&mut sticky_hi));

        // Readback error on HI -> must return false.
        let mut fail_read = StickyFlushHost {
            regs: BTreeMap::from([
                (0, 0x1720_00a1),
                (REG_PFB_NISO_FLUSH_SYSMEM_ADDR, 0xdead_beef),
                (REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, 0x12),
            ]),
            ignore_writes_to: None,
            fail_reads_of: Some(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI),
        };
        assert!(!clear_sysmem_flush_regs(&mut fail_read));
    }

    #[test]
    fn booter_unload_confirmed_requires_wpr2_cleared_and_clean_reads() {
        let mut host = MockGspHost::new();
        let ok_res = Ok(HsFalconOutcome {
            mailbox0: 0,
            mailbox1: 0,
        });
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO, 0);
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI, 0);
        assert!(booter_unload_confirmed(true, &ok_res, &mut host));
        assert!(!booter_unload_confirmed(false, &ok_res, &mut host));

        // Mailbox 0 == 0 but WPR2 still active -> unconfirmed.
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO, 0x3f3_5000);
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI, 0x3ff_ee00);
        assert!(!booter_unload_confirmed(true, &ok_res, &mut host));

        // All-ones sentinel on WPR2_LO or WPR2_HI -> unconfirmed.
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO, u32::MAX);
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI, 0);
        assert!(!booter_unload_confirmed(true, &ok_res, &mut host));

        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO, 0);
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI, u32::MAX);
        assert!(!booter_unload_confirmed(true, &ok_res, &mut host));

        // Nonzero mailbox0 -> unconfirmed even when WPR2 is cleared.
        host.set_reg(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI, 0);
        let err_mbox = Ok(HsFalconOutcome {
            mailbox0: 0x88,
            mailbox1: 0,
        });
        assert!(!booter_unload_confirmed(true, &err_mbox, &mut host));
    }

    #[test]
    fn sysmem_rpc_call_tracked_times_out_under_continuous_async_events() {
        let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = std::vec![0u8; GA102_SCRATCH_BYTES];
        let mut nvdm_buf = std::vec![0u8; GA102_SCRATCH_BYTES];
        let mut rx_out = std::vec![0u8; 256];
        let mut host = MockGspHost::new();
        let mut queue = SysmemGspQueue::new();
        init_sysmem_statq_620(&mut shared_buf, &mut queue, &mut host);
        let mut statq_head = 0u32;

        // Pre-fill statq with 64 async events and no UNLOADING_GUEST_DRIVER reply.
        for seq in 0..64u32 {
            let mut ev = RpcHeader::request(event::FIRST_EVENT + 1, 0, seq, 0);
            ev.rpc_result = 0;
            push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &ev, &[]);
        }

        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::UNLOADING_GUEST_DRIVER,
            &[0u8; UNLOADING_GUEST_DRIVER_V1_BYTES],
            &mut rx_out,
            0,
            1,
        );
        assert_eq!(res, Err((NvStatus(0x65), true)));
        assert_eq!(queue.rx_read_ptr, 32);
    }

    #[test]
    fn acquire_dma_with_fallback_uses_32bit_on_ebusy_only() {
        let mut seen = std::vec::Vec::new();
        let ok47 = acquire_dma_with_fallback(|bits| {
            seen.push(bits);
            Ok(bits)
        });
        assert_eq!(ok47, Ok(47));
        assert_eq!(seen, std::vec![47]);

        seen.clear();
        let fallback32 = acquire_dma_with_fallback(|bits| {
            seen.push(bits);
            if bits == 47 {
                Err(EBUSY)
            } else {
                Ok(bits)
            }
        });
        assert_eq!(fallback32, Ok(32));
        assert_eq!(seen, std::vec![47, 32]);

        seen.clear();
        let non_ebusy = acquire_dma_with_fallback(|bits| {
            seen.push(bits);
            Err::<u32, i32>(-19)
        });
        assert_eq!(non_ebusy, Err(-19));
        assert_eq!(seen, std::vec![47]);
    }

    #[test]
    fn request_gsp_with_does_not_fall_back_from_r620_to_r580() {
        // Only R580 images exist -> R620 request must fail rather than silently selecting R580.
        let mut requested = std::vec::Vec::new();
        let err = LoadedFirmware::request_gsp_with(
            GspAbiVersion::R620,
            GspFirmwareChipFamily::Ga10x,
            b"",
            |name| {
                requested.push(name.to_vec());
                if name.windows(3).any(|w| w == b"580") {
                    Ok(name.to_vec())
                } else {
                    Err(-2)
                }
            },
        );
        assert_eq!(err, Err(-2));
        assert!(
            requested.iter().all(|n| !n.windows(3).any(|w| w == b"580")),
            "R620 loader must not probe R580 candidates"
        );

        // R620 GSP image present without matching ucodes -> must still fail with R620 error.
        let err_missing_uc = LoadedFirmware::request_gsp_with(
            GspAbiVersion::R620,
            GspFirmwareChipFamily::Ga10x,
            b"",
            |name| {
                if name.windows(6).any(|w| w == b"ucodes") {
                    Err(-2)
                } else {
                    Ok(name.to_vec())
                }
            },
        );
        assert_eq!(err_missing_uc, Err(-2));

        // R620 GSP image + matching ucodes both present -> succeeds with R620 ABI.
        let ok = LoadedFirmware::request_gsp_with(
            GspAbiVersion::R620,
            GspFirmwareChipFamily::Ga10x,
            b"",
            |name| Ok(name.to_vec()),
        )
        .expect("R620 pair must succeed");
        assert_eq!(ok.2, GspAbiVersion::R620);
        assert!(ok.1.is_some());
    }

    #[test]
    fn hs_falcon_exec_quiescence_distinguishes_unquiesced_and_invalid_input() {
        assert!(hs_falcon_exec_is_quiesced(&Ok(HsFalconOutcome {
            mailbox0: 0,
            mailbox1: 0,
        })));
        assert!(hs_falcon_exec_is_quiesced(&Err(
            HsFalconExecError::Quiesced(NvStatus(0x57))
        )));
        assert!(!hs_falcon_exec_is_quiesced(&Err(
            HsFalconExecError::InvalidInput(NvStatus(0x33))
        )));
        assert!(!hs_falcon_exec_is_quiesced(&Err(
            HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x65),
                engine_quiesced: false,
                transcfg_restored: true,
            }
        )));
    }
}
