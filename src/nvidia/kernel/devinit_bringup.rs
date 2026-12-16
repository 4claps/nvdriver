//! GV100 Cold-POST / VBIOS Devinit on PMU (`_nv031121rm`, `_nv037435rm`,
//! `_nv000287rm`, `_nv000288rm`, `_nv000286rm` → `_nv052043rm`).
//!
//! If `read32(0x2240c) & 2 != 0` (already POSTed, e.g., warm bare-metal boot),
//! this is a strict no-op. If bit 1 is clear (cold PCIe FLR on VFIO attach),
//! reads 256 KiB of PROM (`0x300000`), extracts the signed Devinit HS IMEM +
//! DMEM/tables/scripts, packs them into two 32 KiB coherent DMA buffers, and
//! executes them on the PMU Falcon via `acr_unload::launch_hs` (`_nv052043rm`).
use core::{ffi::c_void, mem, ptr::NonNull, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, BackendError, Backing, DeviceMapping},
    gpu::{
        acr_load::{self, DescriptorRequest},
        acr_unload, acr_wpr_region, bus_stage, clock_gating, clock_gating_providers as providers,
        firmware_unpack::Workspace,
        nvdec_hs_inputs as constructed,
        nvdec_hs_run::{self as flcn, GpuFlags},
        registers::RegisterIo,
        rom,
        vbios_devinit::{self, GV100_DEVINIT_PROM_BYTES},
    },
};

use crate::gpu::DevinitProgress;
use crate::{dma::LinuxDma, firmware_pack::LoadedPack, gpu::LockedGpuRegisters};

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
}

const NOTE_STAGE: u32 = 0x4449_0001;
const NOTE_POST_REG: u32 = 0x4449_0002;
const NOTE_FB_RANGE: u32 = 0x4449_0003;
const NOTE_STATUS: u32 = 0x4449_0004;

const DMA_BUF_BYTES: usize = 0x8000;
const SCRATCH_BYTES: usize = 0x2000;
const MAX_IMEM_WORDS: u32 = 0x4000;
const TIMEOUT_POLLS: u64 = 1_000_000;
const PCI_COMMAND: u32 = 0x8_8004;

pub(crate) struct HeapBuf {
    ptr: NonNull<u8>,
    len: usize,
}

impl HeapBuf {
    pub(crate) fn alloc(len: usize) -> Option<Self> {
        let p = unsafe { nv_rs_clock_store_alloc(len) } as *mut u8;
        let ptr = NonNull::new(p)?;
        let mut buf = Self { ptr, len };
        for b in buf.as_mut_slice().iter_mut() {
            *b = core::hint::black_box(0);
        }
        Some(buf)
    }
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for HeapBuf {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.ptr.as_ptr() as *mut c_void) };
    }
}

struct DevinitIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    monotonic_timeout: bool,
}

impl RegisterIo for DevinitIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

impl clock_gating::Services for DevinitIo<'_> {
    fn feature_state(&mut self, _feature: u32, _descriptor: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn record_feature(
        &mut self,
        _feature: u32,
        _descriptor: u32,
        _flag: bool,
    ) -> Result<(), NvStatus> {
        Ok(())
    }
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_118(&mut self, _: bool) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_178(&mut self, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl flcn::Io for DevinitIo<'_> {
    type Timeout = u64;
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    fn timeout_reset(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn timeout_start(&mut self, microseconds: u32, _flags: u32) -> Result<u64, NvStatus> {
        if !self.monotonic_timeout {
            return Ok(0);
        }
        let mut clock = crate::clock::LinuxClock;
        // Default pre-compute Linux timeout from _nv049687.
        let duration = if microseconds == 0 {
            4_000_000_000
        } else {
            u64::from(microseconds) * 1000 + clock.tick_resolution_ns()
        };
        Ok(clock.monotonic_ns().saturating_add(duration))
    }
    fn timeout_check(&mut self, token: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        if self.monotonic_timeout {
            return Ok(if crate::clock::LinuxClock.monotonic_ns() >= *token {
                flcn::TIMEOUT
            } else {
                NvStatus::OK
            });
        }
        *token = token.saturating_add(1);
        unsafe { nv_rs_os_busy_us(1) };
        if *token >= TIMEOUT_POLLS {
            Ok(flcn::TIMEOUT)
        } else {
            Ok(NvStatus::OK)
        }
    }
    fn fifo_lookup(&mut self, _: u32, _: u32, _: u32) -> Result<Result<u32, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_section(&mut self, _: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    fn lsfm_manages_falcon(&mut self) -> Result<bool, NvStatus> {
        Ok(false)
    }
    fn vbios_slot_270(&mut self) -> Result<bool, NvStatus> {
        Ok(constructed::GV100_VBIOS_SLOT_270)
    }
    fn fuse_register_67c(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_slot_3b8(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl acr_wpr_region::Services for DevinitIo<'_> {
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn log_region(&mut self, _: u32, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl acr_load::Services for DevinitIo<'_> {
    type Descriptor = usize;
    fn descriptor_create(
        &mut self,
        _: DescriptorRequest,
    ) -> Result<Result<usize, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn descriptor_allocate(&mut self, _: usize, _: u32) -> Result<Result<u64, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn descriptor_free(&mut self, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn descriptor_destroy(&mut self, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn map(&mut self, _: usize, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn unmap(&mut self, _: usize, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn transfer_begin(&mut self, _: usize, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn transfer_end(&mut self, _: usize, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_to(&mut self, _: usize, _: u64, _: &[u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn store_words(&mut self, _: usize, _: u64, _: &[u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_from(&mut self, _: usize, _: u64, _: &mut [u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn fill(&mut self, _: usize, _: u8) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn os_flush(&mut self, _: usize, _: u64) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_buffer(&mut self, _: u64) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_create(&mut self, _: u64, _: u64, _: u64) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_pin(&mut self) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn instance_block_init(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn page_size(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_map(&mut self, _: usize, _: u64) -> Result<Result<u64, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_unmap(&mut self, _: u64, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_unpin(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_destroy(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        Ok(false)
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn vbios_slot_238(&mut self, _: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn vbios_slot_240(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn pmu_slot_2f8_status(&mut self, _: NvStatus) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

impl acr_unload::Services for DevinitIo<'_> {
    fn power_slot_160(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn interrupt_service(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn memory_slot_f10(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn vbios_slot_1b8(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

fn gp104_devinit_inputs() -> acr_unload::Inputs {
    acr_unload::Inputs {
        acr: acr_unload::AcrBytes::GV100,
        gpu: GpuFlags {
            byte_915: true,
            byte_917: false,
            byte_918: false,
            byte_919: false,
            byte_926: false,
        },
        gpu_91d: false,
        gpu_69e4: 0,
        gpu_22c0_1eb: false,
        gpu_914: false,
        gpu_252c: 0,
        // _nv028520rm skips ICD halt when byte_3b6 is set and Devinit is not
        // yet complete (0x2240c bit 1 == 0), which is always true here.
        gpu_97c: false,
        gpu_4de4: false,
        gpu_e00: 0,
        gpu_997: false,
        mc_present: true,
        pmu_9a2: false,
        pmu_state: 0,
        gpu_1e70_108: false,
        lpwr_234: true,
        memory_8ccf: false,
        vbios_2d8: false,
        clock: clock_gating::Inputs {
            gpu_22c8: Some(clock_gating::Object22c8 {
                ptr_11c0: false,
                byte_269: false,
                byte_280: false,
                child_11d8: None,
            }),
            gpu_6d41: false,
        },
        stale: [0; 5],
        max_imem_words: MAX_IMEM_WORDS,
    }
}

#[inline(never)]
pub(crate) fn cold_post_if_needed(
    guard: &mut LockedGpuRegisters,
    firmware: Option<&Result<LoadedPack, crate::firmware_pack::Error>>,
) {
    let pci = guard.pci_token();
    let Ok(post_reg) = guard.read(vbios_devinit::REG_DEVINIT_COMPLETED) else {
        return;
    };
    // Only launch cold-POST Devinit when `0x2240c` is a valid non-PRI-error word with bit 1 clear.
    if vbios_devinit::decode_devinit_posted_word(post_reg) != Some(false) {
        return;
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 1) };
    let Some(Ok(loaded)) = firmware else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0001) };
        return;
    };
    let Ok(pack) = loaded.pack() else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0001) };
        return;
    };

    let Some(mut rom_buf) = HeapBuf::alloc(GV100_DEVINIT_PROM_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0002) };
        return;
    };
    let Some(mut code_stage) = HeapBuf::alloc(DMA_BUF_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0003) };
        return;
    };
    let Some(mut data_stage) = HeapBuf::alloc(DMA_BUF_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0004) };
        return;
    };
    let Some(mut scratch) = HeapBuf::alloc(SCRATCH_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0005) };
        return;
    };
    let Some(ws_buf) = HeapBuf::alloc(mem::size_of::<Workspace>()) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0006) };
        return;
    };

    // Read 256 KiB of PROM (0x300000..0x340000)
    let rom_slice = rom_buf.as_mut_slice();
    for (idx, chunk) in rom_slice.chunks_exact_mut(4).enumerate() {
        let Ok(w) = guard.read(rom::PROM_BASE + (idx as u32) * 4) else {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0007) };
            return;
        };
        chunk.copy_from_slice(&w.to_le_bytes());
    }

    let img = match vbios_devinit::parse_devinit_from_rom(rom_buf.as_slice()) {
        Ok(v) => v,
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0008) };
            return;
        }
    };
    let packed = match vbios_devinit::pack_devinit_buffers(
        rom_buf.as_slice(),
        &img,
        code_stage.as_mut_slice(),
        data_stage.as_mut_slice(),
    ) {
        Ok(v) => v,
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0009) };
            return;
        }
    };
    let code_size = packed.code_buf_size as usize;
    let data_size = packed.data_buf_size as usize;
    if code_size == 0 || code_size > DMA_BUF_BYTES || data_size == 0 || data_size > DMA_BUF_BYTES {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0009) };
        return;
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 2) };

    let Ok(mut dma) = (unsafe { LinuxDma::from_owned_pci(pci, 32) }) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000a) };
        return;
    };
    let Ok(code_backing) = dma.allocate(packed.code_buf_size as u64, 0x1000) else {
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000b) };
        return;
    };
    let Ok(code_map) = dma.map(&code_backing) else {
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000c) };
        return;
    };
    let Ok(data_backing) = dma.allocate(packed.data_buf_size as u64, 0x1000) else {
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000d) };
        return;
    };
    let Ok(data_map) = dma.map(&data_backing) else {
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000e) };
        return;
    };

    let dma_ready = unsafe {
        dma.write_backing(&code_backing, 0, &code_stage.as_slice()[..code_size])
            .is_ok()
    } && dma
        .sync_for_device(&code_backing, &code_map, 0, packed.code_buf_size as u64)
        .is_ok()
        && unsafe {
            dma.write_backing(&data_backing, 0, &data_stage.as_slice()[..data_size])
                .is_ok()
        }
        && dma
            .sync_for_device(&data_backing, &data_map, 0, packed.data_buf_size as u64)
            .is_ok();
    if !dma_ready {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000f) };
        return;
    }

    let desc = vbios_devinit::build_pmu_bl_desc(&packed, code_map.address, data_map.address);

    // Stock nv_pci_probe enables PCI bus mastering before any Falcon DMA.
    // On a cold-reset VFIO device, PCI_COMMAND_MASTER is still 0 here.
    let pci_cmd = guard.read(PCI_COMMAND).unwrap_or(u32::MAX);
    if pci_cmd == u32::MAX {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0010) };
        return;
    }
    let master_was_on = pci_cmd & 4 != 0;
    if !master_was_on && unsafe { nv_rs_pci_bus_master(pci, true) } != 0 {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0011) };
        return;
    }
    // _nv031068rm (GPU+0x780, called in _nv000283rm right before _nv000286rm).
    let _ = guard.write(0x1100, 0xe);
    let _ = guard.write(0x9084, 0);

    // _nv051954rm (PMU+0x310) -> _nv052402rm (PMU+0x2f0): on a cold-reset GV100,
    // PREOS runs in Level-3 HS mode on PMU until NV_PBUS_VBIOS_SCRATCH(1) (0x1584)
    // bit 9 (0x200) is set and PMU halts (CPUCTL 0x10a100 bit 4).
    let s5 = (guard.read(0x1594).unwrap_or(0) >> 12) & 0xf;
    let s6 = (guard.read(0x1598).unwrap_or(0) >> 12) & 0xf;
    let pmu_cpuctl = guard.read(0x10_a100).unwrap_or(u32::MAX);
    if (s5 == 5 || s5 == 8) && s6 == 1 && pmu_cpuctl != u32::MAX && (pmu_cpuctl & 0x10) == 0 {
        let s1 = guard.read(0x1584).unwrap_or(u32::MAX);
        if s1 != u32::MAX {
            let _ = guard.write(0x1584, s1 | 0x200);
            for _ in 0..50_000u32 {
                let ctl = guard.read(0x10_a100).unwrap_or(u32::MAX);
                if ctl == u32::MAX || (ctl & 0x10) != 0 {
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
        }
    }

    let inputs = acr_unload::Inputs {
        acr: acr_unload::AcrBytes::GV100,
        gpu: GpuFlags {
            byte_915: true,
            byte_917: false,
            byte_918: false,
            byte_919: false,
            byte_926: false,
        },
        gpu_91d: false,
        gpu_69e4: 0,
        gpu_22c0_1eb: false,
        gpu_914: false,
        gpu_252c: 0,
        // _nv028520rm skips ICD halt when byte_3b6 is set and Devinit is not
        // yet complete (0x2240c bit 1 == 0), which is always true here.
        gpu_97c: true,
        gpu_4de4: false,
        gpu_e00: 0,
        gpu_997: false,
        mc_present: true,
        pmu_9a2: false,
        pmu_state: 0,
        gpu_1e70_108: false,
        lpwr_234: false,
        memory_8ccf: false,
        vbios_2d8: false,
        clock: clock_gating::Inputs {
            gpu_22c8: Some(providers::GV100_OBJECT_22C8),
            gpu_6d41: false,
        },
        stale: [0; 5],
        max_imem_words: MAX_IMEM_WORDS,
    };
    let mut flcn_state = acr_unload::PmuFalcon {
        byte_3a7: false,
        byte_3aa: false,
        byte_3af: false,
        byte_3b6: false,
        byte_3bb: false,
        byte_3be: false,
        byte_28c4: false,
    };
    let mut pmu_state = acr_unload::PmuState {
        saved_mailbox: None,
        byte_42f: false,
        word_f60: acr_unload::NO_IMAGE,
    };
    let ws = unsafe { &mut *(ws_buf.ptr.as_ptr() as *mut Workspace) };
    let mut io = DevinitIo {
        guard,
        monotonic_timeout: false,
    };
    let res = acr_unload::launch_hs(
        &mut io,
        &pack,
        ws,
        scratch.as_mut_slice(),
        &mut flcn_state,
        &mut pmu_state,
        &inputs,
        &desc,
    );
    let st = match res {
        Ok(s) => s.0,
        Err(_) => 0x8000_00ff,
    };
    let post_after = io
        .guard
        .read(vbios_devinit::REG_DEVINIT_COMPLETED)
        .unwrap_or(0);
    let fb_after = io.guard.read(0x10_0ce0).unwrap_or(0);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_STATUS, st);
        nv_rs_bringup_note(pci, NOTE_POST_REG, post_after);
        nv_rs_bringup_note(pci, NOTE_FB_RANGE, fb_after);
    }

    let _ = dma.unmap(&data_backing, &data_map);
    let _ = dma.release(&data_backing);
    let _ = dma.unmap(&code_backing, &code_map);
    let _ = dma.release(&code_backing);
    let _ = dma.close();
}

fn stage_devinit_dma(
    dma: &mut LinuxDma,
    bytes: &[u8],
) -> Result<(Backing, DeviceMapping), BackendError> {
    let length = bytes.len() as u64;
    let backing = dma.allocate(length, 0x1000)?;
    let mapping = match dma.map(&backing) {
        Ok(mapping) => mapping,
        Err(error) => {
            dma.release(&backing)?;
            return Err(error);
        }
    };
    let result = unsafe { dma.write_backing(&backing, 0, bytes) }
        .and_then(|()| dma.sync_for_device(&backing, &mapping, 0, length));
    if let Err(error) = result {
        dma.unmap(&backing, &mapping)?;
        dma.release(&backing)?;
        return Err(error);
    }
    Ok((backing, mapping))
}

#[inline(never)]
fn run_gp104_devinit(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    descriptor: &[u8; 0x54],
    chip: PascalDevinitChip,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut io = DevinitIo {
        guard,
        monotonic_timeout: true,
    };
    io.guard.devinit_progress().set(DevinitProgress::LaunchIncomplete);
    // The chip was validated against PMC_BOOT_0 by gp104_runtime_vram before any
    // chip-specific register is programmed; GP107 takes its own pre-Devinit sequence.
    let prepared = match chip {
        PascalDevinitChip::Gp107 => vbios_devinit::gp107_prepare_devinit(&mut io),
        PascalDevinitChip::Gp104 => vbios_devinit::gp104_prepare_devinit(&mut io, false),
    };
    if prepared.is_err() {
        return Err(-5);
    }
    let mut falcon = acr_unload::PmuFalcon {
        byte_3b6: true,
        byte_3bb: true,
        ..acr_unload::PmuFalcon::default()
    };
    let mut pmu = acr_unload::PmuState {
        word_f60: acr_unload::NO_IMAGE,
        ..acr_unload::PmuState::default()
    };
    let inputs = gp104_devinit_inputs();
    let result = acr_unload::gp104_devinit_on_pmu(
        &mut io,
        pack,
        workspace,
        scratch,
        &mut falcon,
        &mut pmu,
        &inputs,
        descriptor,
    );
    let halted = io
        .guard
        .read(acr_load::PMU_BASE + flcn::CPUCTL)
        .is_ok_and(|word| {
            word != u32::MAX && word >> 20 != 0xbad && word & flcn::CPUCTL_HALTED != 0
        });
    let status = result.as_ref().map_or(0x8000_00ff, |status| status.0);
    unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, status) };
    if !halted {
        io.guard.devinit_progress().set(DevinitProgress::DmaRetained);
        return Err(-5);
    }

    if status == 0 {
        io.guard.devinit_progress().set(DevinitProgress::BusPending);
    }
    let bus = finish_gp104_bus(io.guard);
    if status == 0 && bus.is_ok() {
        io.guard.devinit_progress().set(DevinitProgress::Idle);
        Ok(())
    } else {
        Err(-5)
    }
}

fn finish_gp104_bus(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut mask = bus_stage::INTERRUPT_MASK_AT_CONSTRUCT;
    bus_stage::gp104_finish_devinit(
        &mut crate::adapter_start::McReset(guard),
        &mut mask,
        |location, address, detail| unsafe {
            for value in [location, address, detail] {
                nv_rs_bringup_note(pci, 0x4449_00d0, value);
            }
        },
    )
    .map_err(|_| -5)
}

fn reconcile_gp104_bus(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    match guard.devinit_progress().get() {
        DevinitProgress::Fresh => {
            if !bus_stage::gp104_devinit_bus_ready(guard).map_err(|_| -5)? {
                finish_gp104_bus(guard)?;
            }
        }
        DevinitProgress::BusPending => finish_gp104_bus(guard)?,
        DevinitProgress::Idle => return Ok(()),
        _ => return Err(-5),
    }
    guard.devinit_progress().set(DevinitProgress::Idle);
    Ok(())
}

#[inline(never)]
fn capture_gp104_prom(guard: &mut LockedGpuRegisters) -> Result<HeapBuf, i32> {
    let mut prom = HeapBuf::alloc(GV100_DEVINIT_PROM_BYTES).ok_or(-12)?;
    for (index, word) in prom.as_mut_slice().chunks_exact_mut(4).enumerate() {
        let value = guard.read(rom::PROM_BASE + index as u32 * 4)?;
        word.copy_from_slice(&value.to_le_bytes());
    }
    Ok(prom)
}

/// The discrete GP104 first-open Devinit path verified on Tesla P4.
#[inline(never)]
fn gp104_cold_post(
    guard: &mut LockedGpuRegisters,
    firmware: &LoadedPack,
    prom: &[u8],
    chip: PascalDevinitChip,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    // The Pascal startup path has already enabled bus mastering.
    let command = guard.read(PCI_COMMAND)?;
    if command == u32::MAX || command >> 20 == 0xbad || command & 4 == 0 {
        return Err(-5);
    }
    let pack = firmware.pack().map_err(|_| -22)?;
    let image = vbios_devinit::parse_devinit_from_rom(prom).map_err(|_| -22)?;
    let mut code = HeapBuf::alloc(vbios_devinit::MAX_DEVINIT_DMA_BYTES).ok_or(-12)?;
    let mut data = HeapBuf::alloc(vbios_devinit::MAX_DEVINIT_DMA_BYTES).ok_or(-12)?;
    let packed =
        vbios_devinit::pack_devinit_buffers(prom, &image, code.as_mut_slice(), data.as_mut_slice())
            .map_err(|_| -22)?;
    let scratch_bytes = acr_unload::loader_scratch_bytes(&pack).map_err(|_| -22)?;
    let mut scratch = HeapBuf::alloc(scratch_bytes).ok_or(-12)?;
    let workspace = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(-12)?;
    let workspace = unsafe { &mut *workspace.ptr.as_ptr().cast::<Workspace>() };
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 2) };

    let code_bytes = code
        .as_slice()
        .get(..packed.code_buf_size as usize)
        .ok_or(-22)?;
    let data_bytes = data
        .as_slice()
        .get(..packed.data_buf_size as usize)
        .ok_or(-22)?;
    let mut dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|error| error.0)?;
    let mut code_dma = None;
    let mut data_dma = None;
    let result = (|| {
        code_dma = Some(stage_devinit_dma(&mut dma, code_bytes).map_err(|error| error.0)?);
        data_dma = Some(stage_devinit_dma(&mut dma, data_bytes).map_err(|error| error.0)?);
        let descriptor = vbios_devinit::build_pmu_bl_desc(
            &packed,
            code_dma.as_ref().ok_or(-5)?.1.address,
            data_dma.as_ref().ok_or(-5)?.1.address,
        );
        run_gp104_devinit(guard, &pack, workspace, scratch.as_mut_slice(), &descriptor, chip)
    })();
    if guard.devinit_progress().get() != DevinitProgress::DmaRetained {
        for (backing, mapping) in [data_dma, code_dma].into_iter().flatten() {
            if dma.unmap(&backing, &mapping).is_ok() {
                let _ = dma.release(&backing);
            }
        }
        if dma.close_in_place().is_ok() {
            return result;
        }
    }
    guard.retain_devinit_dma(dma);
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 0x8000_0003) };
    Err(-5)
}

/// Pre-Devinit sequence selected for a cold-POST board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PascalDevinitChip {
    Gp104,
    Gp107,
}

/// Expected chip for an admitted cold-POST device, cross-checked with `PMC_BOOT_0`
/// (arch 0x134 GP104, 0x137 GP107). `None` for an unreadable, faulting or conflicting
/// identity, so no chip-specific register is written on a guess.
fn pascal_devinit_chip(device: u16, boot0: Option<u32>) -> Option<PascalDevinitChip> {
    let boot0 = boot0.filter(|&v| v != u32::MAX && v >> 20 != 0xbad)?;
    let (chip, arch) = match device {
        0x1cb3 => (PascalDevinitChip::Gp107, 0x137),
        0x1bb3 | 0x1b81 => (PascalDevinitChip::Gp104, 0x134),
        _ => return None,
    };
    ((boot0 >> 20) & 0x1ff == arch).then_some(chip)
}

#[cfg(test)]
mod pascal_devinit_chip_tests {
    use super::{pascal_devinit_chip, PascalDevinitChip};

    #[test]
    fn chip_follows_the_admitted_device_and_boot0() {
        // Quadro P400 PMC_BOOT_0 0x137000a1, GTX 1070 0x134000a1.
        assert_eq!(pascal_devinit_chip(0x1cb3, Some(0x1370_00a1)), Some(PascalDevinitChip::Gp107));
        assert_eq!(pascal_devinit_chip(0x1b81, Some(0x1340_00a1)), Some(PascalDevinitChip::Gp104));
        assert_eq!(pascal_devinit_chip(0x1bb3, Some(0x1340_00a1)), Some(PascalDevinitChip::Gp104));
    }

    #[test]
    fn unreadable_or_conflicting_identity_is_refused() {
        assert_eq!(pascal_devinit_chip(0x1cb3, None), None);
        assert_eq!(pascal_devinit_chip(0x1cb3, Some(u32::MAX)), None);
        assert_eq!(pascal_devinit_chip(0x1cb3, Some(0xbadf_1002)), None);
        assert_eq!(pascal_devinit_chip(0x1cb3, Some(0x1340_00a1)), None);
        assert_eq!(pascal_devinit_chip(0x1b81, Some(0x1370_00a1)), None);
        assert_eq!(pascal_devinit_chip(0x1234, Some(0x1370_00a1)), None);
    }
}

/// Run GP104 Devinit before Pascal runtime or framebuffer discovery.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn gp104_runtime_vram(
    guard: &mut LockedGpuRegisters,
    device: u16,
    firmware: &Result<LoadedPack, crate::firmware_pack::Error>,
) -> Result<Option<u64>, i32> {
    const TESLA_P4: u16 = 0x1bb3;
    const GTX_1070: u16 = 0x1b81;
    // Quadro P400 (GP107GL): never POSTed by the system BIOS when it is not the boot display.
    const QUADRO_P400: u16 = 0x1cb3;
    if !matches!(device, TESLA_P4 | GTX_1070 | QUADRO_P400) {
        return Ok(None);
    }
    // Bind the chip-specific Devinit preparation to the device that admitted this path:
    // refuse before programming anything when PMC_BOOT_0 cannot be read or disagrees.
    let chip = pascal_devinit_chip(device, guard.read(0x0).ok()).ok_or(-5)?;
    let progress = guard.devinit_progress().get();
    if progress == DevinitProgress::DmaRetained {
        return Err(-5);
    }
    if matches!(progress, DevinitProgress::Fresh | DevinitProgress::Idle) && device == GTX_1070 {
        // A firmware-initialized 1070 can already report usable memory.
        let raw = guard.read(nv_rs_core::mmu::vram::LOCAL_MEMORY_RANGE)?;
        if raw == u32::MAX || raw >> 20 == 0xbad {
            return Err(-5);
        }
        if let Some(bytes) = nv_rs_core::mmu::vram::read_vram_bytes_for_family(
            nv_rs_core::gpu::chip_arch::ArchFamily::Pascal,
            |_| Some(raw),
        ) {
            reconcile_gp104_bus(guard)?;
            return Ok(Some(bytes));
        }
    }
    let posted = match vbios_devinit::gp104_posted(guard) {
        Some(posted) => posted,
        // An unreadable completion marker is not evidence of a cold board: on a P400 that this
        // driver has not touched yet, fall back to the plain geometry probe (the pre-cold-POST
        // behaviour). Only a readable "not posted" marker starts the cold POST.
        None if device == QUADRO_P400
            && matches!(progress, DevinitProgress::Fresh | DevinitProgress::Idle) =>
        {
            return Ok(None);
        }
        None => return Err(-5),
    };
    if !posted || progress == DevinitProgress::LaunchIncomplete {
        let firmware = firmware.as_ref().map_err(|e| match e {
            crate::firmware_pack::Error::Request(status) => *status,
            crate::firmware_pack::Error::Format(_) => -22,
        })?;
        let prom = capture_gp104_prom(guard)?;
        gp104_cold_post(guard, firmware, prom.as_slice(), chip)?;
    } else {
        reconcile_gp104_bus(guard)?;
    }
    vbios_devinit::gp104_posted_vram_bytes(guard).map(Some).ok_or(-5)
}
