//! Live-ready Turing–Blackwell GSP-RM firmware loader, boot handshake driver,
//! and persistent RPC forwarding bridge (`GspRpcSession`).
//!
//! Pre-GSP architectures (Maxwell, Pascal, Volta) remain on the pre-GSP first-open
//! path in `adapter_start.rs`. Turing (`TU10x`/`TU11x`), Ampere (`GA10x`),
//! Ada (`AD10x`), Hopper (`GH100`), and Blackwell (`GB10x`/`GB20x`) route here via
//! `BootId::from_pmc_boot(pmc_boot_0, pmc_boot_42)`.
//!
//! REA symbols wired from `nv-kernel.o_binary` (580.178.04):
//! - `_nv054965rm` / `_nv054967rm`: `rpc_message_header_v` init
//! - `_nv000343rm` / `_nv000342rm`: `GspMsgQueueSendCommand` / `ReceiveStatusMessage`
//! - `_nv013893rm`: `CONTINUATION_RECORD` (`0x47`) fragmentation (send side only, #60)
//! - `_nv041450rm`: `kgspWaitForRmInitDone` (`GSP_INIT_DONE` `0x1001`, `GSP_RUN_CPU_SEQUENCER` `0x1002`, `GSP_POST_NOCAT_RECORD` `0x1020`)
//! - `_nv054434rm`: `ALLOC_ROOT` (`0x02`)
//! - `_nv054866rm`: `rpcRmApiAlloc` (`GSP_RM_ALLOC` `0x67`)
//! - `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`)
//! - `_nv054889rm`: `rpcRmApiFree` (`FREE` `0x0a`)
//! - `_nv054887rm`: `rpcRmApiDupObject` (`DUP_OBJECT` `0x15`)
//! - `_nv054844rm`: `rpcMapMemoryDma` (`MAP_MEMORY_DMA` `0x0e`)
//! - `_nv054924rm`: `UNLOADING_GUEST_DRIVER` v1 (`0x2f`)
#[cfg_attr(nv_rs_edu_guest, path = "gsp_bringup/ce_scrub.rs")]
mod ce_scrub;
#[cfg(not(nv_rs_edu_guest))]
pub(crate) use ce_scrub::{
    async_scrub_video_memory_locked, bar1_identity_window_locked, has_async_scrub_ready_locked,
    has_scrub_provider_locked, scrub_video_memory_for_kind_locked,
};

use crate::{
    dma::LinuxDma,
    firmware_pack::{self, RequestError, Requested},
    gpu::{GpuLease, LockedGpuRegisters},
};
use core::{
    cell::UnsafeCell,
    ffi::c_void,
    mem,
    ops::{Deref, DerefMut},
    ptr,
    ptr::NonNull,
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        chip_arch::{ArchFamily, BootId},
        gsp_boot::{
            reset_gsp_falcon_applies_to, GspFirmwareChipFamily, GspFwWprMeta, GspRadix3Layout,
            PageRun,
        },
        gsp_image,
        gsp_rpc::{
            event, func, ContinuationAssembler, DupObjectPayload, FreePayload, GspAbiVersion,
            GspPostNocatRecord, MapMemoryDmaPayload, RmAllocHeader, RmControlHeader,
            UnloadingGuestDriverPayload, ALLOC_ROOT_PAYLOAD_BYTES, DEFAULT_GSP_ABI,
            DUP_OBJECT_PAYLOAD_BYTES, FREE_PAYLOAD_BYTES, MAP_MEMORY_DMA_PAYLOAD_BYTES,
            MSG_ELEM_HDR_620_NO_ENC, MSG_ELEM_HEADER_BYTES, MSG_PAGE_BYTES, RM_ALLOC_HEADER_BYTES,
            RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES, UNLOADING_GUEST_DRIVER_V1_BYTES,
        },
        gsp_sequencer::SequencerHost,
        gsp_transport::{self, GspBootConfig, RingIndices, PRIMARY_QUEUE_ID},
        registers::RegisterIo,
    },
};
use nv_rs_core::le::idx;

#[cfg(not(nv_rs_edu_guest))]
#[path = "gsp_bringup/ga102_boot.rs"]
pub(crate) mod ga102_boot;

const GSP_RING_PAGES: u32 = 4;
const GSP_RING_BYTES: usize = (GSP_RING_PAGES as usize) * MSG_PAGE_BYTES;
const GSP_SCRATCH_BYTES: usize = 2 * MSG_PAGE_BYTES;
/// Maximum payload bytes buffered in the heap-allocated `GspWorkspace` per RPC call
/// (64 KiB covers up to the 54,352-byte `0x2080a612` R620 control via `CONTINUATION_RECORD`).
pub const GSP_MAX_RPC_PAYLOAD: usize = 16 * MSG_PAGE_BYTES;
/// Per-packet RPC chunk cap (`MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES = 0xfd0`) so
/// every packet fits in one 4 KiB ring slot and larger payloads exercise `CONTINUATION_RECORD`.
pub const GSP_PACKET_MAX_RPC_BYTES: usize = MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES;
const GSP_WPR_META_DMA_BYTES: u64 = 0x1000;
/// Size of one radix3 firmware-data run. 580.178.04 asks `memdescCreate` for
/// `NV_MEMORY_NONCONTIGUOUS` and fills the level-2 entries from `memdescGetPhysAddrs`, so the
/// run size is only an allocator choice: this keeps the ~30 MB `.fwimage` from ever needing a
/// single contiguous allocation while staying far below the per-context DMA slot count.
const GSP_RADIX3_CHUNK_BYTES: u64 = 0x20_0000;
/// Runs needed to cover 128 MiB of firmware data at [`GSP_RADIX3_CHUNK_BYTES`].
/// The GB20x bundle is ~72 MiB (`0x478d7f0` observed on GB203), so 32 runs capped
/// the allocation at 64 MiB and `boot_gsp_rm` returned `-ENOMEM` before the
/// bootloader was even requested.
const GSP_RADIX3_MAX_CHUNKS: usize = 64;
const GSP_DEFAULT_FB_SIZE: u64 = 16u64 << 30;
const GSP_BOOT_POLL_ITERS: u32 = 100_000;
const GSP_RPC_POLL_ITERS: u32 = 100_000;
const MAX_GSP_SESSIONS: usize = 8;
#[cfg(not(nv_rs_edu_guest))]
const ACCESS_BITS_OWNER_SLOTS: usize = u32::BITS as usize;
#[cfg(not(nv_rs_edu_guest))]
const ACCESS_BITS_RETRY_ATTEMPTS: usize = 1;
const MAX_QUARANTINED_GPUS: usize = 16;

/// PM/AER DMA quarantine levels shared with `kernel-open/nvidia/pci_driver.c`.
pub(crate) const PM_QUARANTINE_NONE: u32 = 0;
pub(crate) const PM_QUARANTINE_PERMANENT: u32 = 2;
#[cfg(not(nv_rs_edu_guest))]
pub(crate) const PM_QUARANTINE_BOOT_IN_PROGRESS: u32 = 3;

const NOTE_GSP_STAGE: u32 = 0x4753_0001;
const NOTE_GSP_FAMILY: u32 = 0x4753_0002;
const NOTE_GSP_FW_STATUS: u32 = 0x4753_0003;
const NOTE_GSP_SEQ_CMDS: u32 = 0x4753_0004;
const NOTE_GSP_UNLOAD: u32 = 0x4753_0005;
const NOTE_GSP_GPU_NICE_ERR: u32 = 0x4753_0006;

static mut GSP_ABI: GspAbiVersion = DEFAULT_GSP_ABI;

/// Sets the active GSP-RM wire protocol ABI (`620` -> `R620` MCTP+NVDM, `580` -> `R580` legacy).
pub fn set_gsp_abi(abi: GspAbiVersion) {
    unsafe {
        *ptr::addr_of_mut!(GSP_ABI) = abi;
    }
}

/// Returns the active GSP-RM wire protocol ABI (default: `GspAbiVersion::R620` = `620.70.06`).
pub fn gsp_abi() -> GspAbiVersion {
    unsafe { *ptr::addr_of!(GSP_ABI) }
}

unsafe extern "C" {
    fn nv_rs_firmware_release(handle: *mut c_void);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_gsp_falcon_stop_error(pci: *mut c_void, status: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_unlock_ada_tensor() -> bool;
    fn nv_rs_ada_tensor_unlock_log(gpu_id: u32, status: u8, plm: u32, ss0: u32, ss1: u32);
    fn nv_rs_rmapi_set_tensor_fp32_rate(gpu_id: u32, rate: u8);
    fn nv_rs_dyn_bar1_p2p() -> bool;
    fn nv_rs_unpriv_profiling() -> bool;
    fn nv_rs_disable_ecc() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_os_capable_admin() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_os_capable_nice() -> bool;
}

struct LoadedGspFirmware {
    handle: NonNull<c_void>,
    data: NonNull<u8>,
    size: usize,
}

impl LoadedGspFirmware {
    unsafe fn request(pci: *mut c_void, family: GspFirmwareChipFamily) -> Result<Self, i32> {
        unsafe {
            // Preserve the diagnostic loader's retry policy. NoData stops,
            // while loader errors advance only within the selected ABI.
            let (_, Requested { handle, data, size }) = gsp_image::probe_firmware(
                family,
                gsp_image::releases_for_abi(gsp_abi()).iter().copied(),
                gsp_image::FirmwareRetryPolicy::AnyLoaderError,
                |name| firmware_pack::request_cstr(pci, name.as_ptr()),
            )
            .map_err(|err| match err {
                gsp_image::FirmwareProbeError::NoImage => -95,
                gsp_image::FirmwareProbeError::Request(error) => error.errno(),
            })?;
            Ok(Self { handle, data, size })
        }
    }

    unsafe fn request_path(pci: *mut c_void, path: &str) -> Result<Self, i32> {
        let Requested { handle, data, size } =
            unsafe { firmware_pack::request_bytes(pci, path.as_bytes()) }
                .map_err(RequestError::errno)?;
        Ok(Self { handle, data, size })
    }

    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }
}

impl Drop for LoadedGspFirmware {
    fn drop(&mut self) {
        unsafe { nv_rs_firmware_release(self.handle.as_ptr()) };
    }
}

#[cfg(any(not(nv_rs_edu_guest), test))]
const LEGACY_OBJECT_EMPTY: u8 = 0;
#[cfg(any(not(nv_rs_edu_guest), test))]
const LEGACY_OBJECT_LIVE: u8 = 1;
#[cfg(any(not(nv_rs_edu_guest), test))]
const LEGACY_OBJECT_REMOVING: u8 = 2;
#[cfg(any(not(nv_rs_edu_guest), test))]
const MAX_LEGACY_OBJECTS: usize = 2048;

#[cfg(any(not(nv_rs_edu_guest), test))]
#[derive(Clone, Copy)]
struct LegacyObjectEntry {
    state: u8,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
}

#[cfg(any(not(nv_rs_edu_guest), test))]
impl LegacyObjectEntry {
    #[cfg(test)]
    const fn empty() -> Self {
        Self {
            state: LEGACY_OBJECT_EMPTY,
            client: 0,
            parent: 0,
            object: 0,
            class: 0,
        }
    }
}

#[cfg(any(not(nv_rs_edu_guest), test))]
struct LegacyObjectTable<const N: usize> {
    entries: [LegacyObjectEntry; N],
    remove_queue: [u32; N],
}

#[cfg(any(not(nv_rs_edu_guest), test))]
impl<const N: usize> LegacyObjectTable<N> {
    #[cfg(test)]
    const fn new() -> Self {
        Self {
            entries: [const { LegacyObjectEntry::empty() }; N],
            remove_queue: [0u32; N],
        }
    }

    fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
            e.client = 0;
            e.parent = 0;
            e.object = 0;
            e.class = 0;
        }
        for q in self.remove_queue.iter_mut() {
            *q = core::hint::black_box(0);
        }
    }

    fn has_slot_for(&self, client: u32, object: u32) -> bool {
        if client == 0 || object == 0 || object == client {
            return true;
        }
        for e in self.entries.iter() {
            if (e.state == LEGACY_OBJECT_LIVE && e.client == client && e.object == object)
                || e.state == LEGACY_OBJECT_EMPTY
            {
                return true;
            }
        }
        false
    }

    fn record(&mut self, client: u32, parent: u32, object: u32, class: u32) -> bool {
        if client == 0 || object == 0 || object == client {
            return true;
        }
        let mut free_slot = None;
        for (idx, e) in self.entries.iter_mut().enumerate() {
            if e.state == LEGACY_OBJECT_LIVE && e.client == client && e.object == object {
                e.parent = parent;
                e.class = class;
                return true;
            }
            if e.state == LEGACY_OBJECT_EMPTY && free_slot.is_none() {
                free_slot = Some(idx);
            }
        }
        if let Some(slot) = free_slot {
            self.entries[slot] = LegacyObjectEntry {
                state: LEGACY_OBJECT_LIVE,
                client,
                parent,
                object,
                class,
            };
            true
        } else {
            false
        }
    }

    fn remove_client(&mut self, client: u32) {
        if client == 0 {
            return;
        }
        for e in self.entries.iter_mut() {
            if e.state != LEGACY_OBJECT_EMPTY && e.client == client {
                e.state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
                e.client = 0;
                e.parent = 0;
                e.object = 0;
                e.class = 0;
            }
        }
    }

    #[inline(never)]
    fn mark_subtree_bfs(&mut self, client: u32, root_obj: u32) -> (bool, Option<usize>, usize) {
        let mut root_found = false;
        let mut root_slot = None;
        let mut q_head = 0usize;
        let mut q_tail = 0usize;
        for (idx, e) in self.entries.iter_mut().enumerate() {
            if e.state == LEGACY_OBJECT_LIVE && e.client == client {
                if e.object == root_obj {
                    e.state = LEGACY_OBJECT_REMOVING;
                    root_found = true;
                    root_slot = Some(idx);
                } else if e.parent == root_obj {
                    e.state = LEGACY_OBJECT_REMOVING;
                    if q_tail < N {
                        self.remove_queue[q_tail] = e.object;
                        q_tail += 1;
                    }
                }
            }
        }
        while q_head < q_tail {
            let parent = self.remove_queue[q_head];
            q_head += 1;
            for e in self.entries.iter_mut() {
                if e.state == LEGACY_OBJECT_LIVE && e.client == client && e.parent == parent {
                    e.state = LEGACY_OBJECT_REMOVING;
                    if q_tail < N {
                        self.remove_queue[q_tail] = e.object;
                        q_tail += 1;
                    }
                }
            }
        }
        (root_found, root_slot, q_tail)
    }

    #[inline(never)]
    fn remove_subtree(&mut self, client: u32, root_obj: u32, mut on_remove: impl FnMut(u32, u32)) {
        if client == 0 || root_obj == 0 {
            return;
        }
        let (root_found, root_slot, child_count) = self.mark_subtree_bfs(client, root_obj);
        if child_count == 0 {
            if let Some(idx) = root_slot {
                let obj = self.entries[idx].object;
                let cls = self.entries[idx].class;
                self.entries[idx].state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
                self.entries[idx].client = 0;
                self.entries[idx].parent = 0;
                self.entries[idx].object = 0;
                self.entries[idx].class = 0;
                on_remove(obj, cls);
            } else {
                on_remove(root_obj, 0);
            }
            return;
        }
        for e in self.entries.iter_mut() {
            if e.state == LEGACY_OBJECT_REMOVING && e.client == client {
                let obj = e.object;
                let cls = e.class;
                e.state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
                e.client = 0;
                e.parent = 0;
                e.object = 0;
                e.class = 0;
                on_remove(obj, cls);
            }
        }
        if !root_found {
            on_remove(root_obj, 0);
        }
    }

    #[inline(never)]
    fn for_each_subtree(&mut self, client: u32, root_obj: u32, mut on_visit: impl FnMut(u32, u32)) {
        if client == 0 || root_obj == 0 {
            return;
        }
        let (root_found, root_slot, child_count) = self.mark_subtree_bfs(client, root_obj);
        if child_count == 0 {
            if let Some(idx) = root_slot {
                self.entries[idx].state = LEGACY_OBJECT_LIVE;
                on_visit(self.entries[idx].object, self.entries[idx].class);
            } else {
                on_visit(root_obj, 0);
            }
            return;
        }
        for e in self.entries.iter_mut() {
            if e.state == LEGACY_OBJECT_REMOVING && e.client == client {
                e.state = LEGACY_OBJECT_LIVE;
                on_visit(e.object, e.class);
            }
        }
        if !root_found {
            on_visit(root_obj, 0);
        }
    }
}

/// Heap-allocated workspace keeping kernel stack frames well below 1,024 bytes.
pub(crate) struct GspWorkspace {
    wpr_meta: GspFwWprMeta,
    wpr_bytes: [u8; 256],
    cmdq: [u8; GSP_RING_BYTES],
    msgq: [u8; GSP_RING_BYTES],
    scratch: [u8; GSP_SCRATCH_BYTES],
    payload_page: [u8; 0x1000],
    // Boot payload buffers live on the heap so `boot_gsp_rm`'s frame stays under 1 KiB.
    /// Page tables only; the firmware data pages are the chunks below.
    radix3_dma: Option<DmaBuffer>,
    /// `.fwimage` data pages, allocated as [`GSP_RADIX3_CHUNK_BYTES`] runs.
    radix3_data: [Option<DmaBuffer>; GSP_RADIX3_MAX_CHUNKS],
    /// Device address and length of each `radix3_data` run, for the level-2 PTEs.
    radix3_runs: [PageRun; GSP_RADIX3_MAX_CHUNKS],
    signature_dma: Option<DmaBuffer>,
    crash_report_dma: Option<DmaBuffer>,
    bootloader_dma: Option<DmaBuffer>,
    /// `sizeOfBootloader`: the raw ucode image length, not the padded allocation.
    bootloader_bytes: u64,
    tx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    rx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    /// Parent-child object tracking for legacy `forward_escape` allocations so freeing a
    /// parent removes descendant TSG and subdevice tracking entries.
    #[cfg(not(nv_rs_edu_guest))]
    legacy_objects: LegacyObjectTable<MAX_LEGACY_OBJECTS>,
    /// Scratch pushbuffer and async-scrub extent tracker for the GSP CE VRAM scrubber.
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    ce_scrub: ce_scrub::GspCeScrubWorkspace,
}

struct HeapWorkspace(NonNull<GspWorkspace>);

impl HeapWorkspace {
    fn allocate() -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<GspWorkspace>()) }
            .cast::<GspWorkspace>();
        NonNull::new(raw).map(Self).ok_or(-12)
    }

    fn as_mut(&mut self) -> &mut GspWorkspace {
        unsafe { self.0.as_mut() }
    }

    fn into_raw(self) -> *mut GspWorkspace {
        let ptr = self.0.as_ptr();
        mem::forget(self);
        ptr
    }
}

impl Drop for HeapWorkspace {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.0.as_ptr().cast()) };
    }
}

struct DmaBuffer {
    backing: Backing,
    mapping: DeviceMapping,
}

impl DmaBuffer {
    fn allocate(dma: &mut LinuxDma, bytes: u64) -> Result<Self, i32> {
        let backing = dma.allocate(bytes, 0x1000).map_err(|e| e.0)?;
        let mapping = match dma.map(&backing) {
            Ok(m) => m,
            Err(e) => {
                let _ = dma.release(&backing);
                return Err(e.0);
            }
        };
        Ok(Self { backing, mapping })
    }

    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    fn read_u32(&self, dma: &LinuxDma, offset: u64) -> Option<u32> {
        unsafe { dma.read_shared_word(&self.backing, &self.mapping, offset) }.ok()
    }

    fn release(self, dma: &mut LinuxDma) {
        let _ = dma.unmap(&self.backing, &self.mapping);
        let _ = dma.release(&self.backing);
    }
}

/// Releases the scattered firmware-data pages.
#[inline(never)]
fn release_radix3_data(chunks: &mut [Option<DmaBuffer>], dma: &mut LinuxDma) {
    for chunk in chunks.iter_mut() {
        if let Some(b) = chunk.take() {
            b.release(dma);
        }
    }
}

/// Allocates the radix3, signature, crash-report and bootloader buffers into the heap
/// workspace and fills them (`kgspCreateRadix3`, `_kgspCreateSignatureMemdesc`, CrashCat
/// queue, `kgspPrepareBootBinaryImage`).
#[inline(never)]
fn prepare_boot_payload_dma(
    ws: &mut GspWorkspace,
    dma: &mut LinuxDma,
    fw_bytes: &[u8],
    boot_id: nv_rs_core::gpu::chip_arch::BootId,
    ext_bootloader: Option<&[u8]>,
) -> Result<(), i32> {
    let fw_family = nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily::from_boot_id(&boot_id);
    let bundled_ucode = nv_rs_core::gpu::gsp_ucode::bootloader_for(fw_family);
    let bootloader_len = match (bundled_ucode, ext_bootloader) {
        (Some(u), _) => u.image.len(),
        (None, Some(bytes)) if !bytes.is_empty() => bytes.len(),
        _ => return Err(-2), // -ENOENT: bootloader firmware file missing
    };
    let sizes = gsp_transport::boot_payload_sizes(fw_bytes, boot_id, false, gsp_abi())
        .map_err(status_errno)?;
    let layout = GspRadix3Layout::compute(sizes.fwimage_bytes).ok_or(-22)?;
    // Page tables stay one small contiguous allocation; only the firmware data pages are
    // scattered, and the level-2 entries carry each page's real address.
    let radix3 = DmaBuffer::allocate(dma, layout.pt_bytes)?;
    // The run list lives in the heap workspace: 32 entries on this frame would blow the
    // 1 KiB budget, and moving an array of them lowers to `memcpy`, which the module gate
    // rejects.
    for chunk in ws.radix3_data.iter_mut() {
        *chunk = None;
    }
    let mut run_count = 0usize;
    let mut remaining = layout.num_pages * 0x1000;
    while remaining != 0 {
        if run_count == GSP_RADIX3_MAX_CHUNKS {
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(-12);
        }
        let bytes = remaining.min(GSP_RADIX3_CHUNK_BYTES);
        let chunk = match DmaBuffer::allocate(dma, bytes) {
            Ok(b) => b,
            Err(e) => {
                release_radix3_data(&mut ws.radix3_data, dma);
                radix3.release(dma);
                return Err(e);
            }
        };
        ws.radix3_runs[run_count] = PageRun::new(chunk.mapping.address, bytes);
        ws.radix3_data[run_count] = Some(chunk);
        run_count += 1;
        remaining -= bytes;
    }
    let signature = match DmaBuffer::allocate(dma, sizes.signature_alloc_bytes) {
        Ok(b) => b,
        Err(e) => {
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(e);
        }
    };
    let crash_report = match DmaBuffer::allocate(dma, gsp_transport::GSP_CRASH_REPORT_BYTES) {
        Ok(b) => b,
        Err(e) => {
            signature.release(dma);
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(e);
        }
    };

    // The bootloader is never a section of the firmware container and never a queue alias.
    let bootloader_alloc_bytes = (bootloader_len as u64 + 0xfff) & !0xfff;
    let bootloader = match DmaBuffer::allocate(dma, bootloader_alloc_bytes) {
        Ok(b) => b,
        Err(e) => {
            crash_report.release(dma);
            signature.release(dma);
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(e);
        }
    };

    let radix3_addr = radix3.mapping.address;
    let res = gsp_transport::write_boot_payloads(
        fw_bytes,
        boot_id,
        false,
        gsp_abi(),
        radix3_addr,
        &ws.radix3_runs[..run_count],
        &mut ws.payload_page,
        &mut KernelPayloadSink {
            dma,
            radix3: &radix3,
            radix3_chunks: &ws.radix3_data,
            radix3_runs: &ws.radix3_runs[..run_count],
            signature: &signature,
            crash_report: &crash_report,
            bootloader: &bootloader,
        },
        bundled_ucode,
    )
    .map_err(status_errno)
    .and_then(|_| {
        if bundled_ucode.is_none() {
            if let Some(bytes) = ext_bootloader {
                unsafe { dma.write_backing(&bootloader.backing, 0, bytes) }.map_err(|e| e.0)?;
            }
        }
        Ok(())
    })
    .and_then(|_| dma.flush_backing(&radix3.backing).map_err(|e| e.0))
    .and_then(|_| dma.flush_backing(&signature.backing).map_err(|e| e.0))
    .and_then(|_| dma.flush_backing(&crash_report.backing).map_err(|e| e.0));

    // Every data chunk received part of the image, so each one needs its own write-back.
    let res = if res.is_ok() {
        let mut flushed: Result<(), i32> = Ok(());
        for chunk in ws.radix3_data.iter().flatten() {
            if let Err(e) = dma.flush_backing(&chunk.backing) {
                flushed = Err(e.0);
                break;
            }
        }
        flushed
    } else {
        res
    };

    let res = match res {
        Ok(()) => dma.flush_backing(&bootloader.backing).map_err(|e| e.0),
        Err(e) => Err(e),
    };

    if let Err(e) = res {
        bootloader.release(dma);
        crash_report.release(dma);
        signature.release(dma);
        release_radix3_data(&mut ws.radix3_data, dma);
        radix3.release(dma);
        return Err(e);
    }

    ws.radix3_dma = Some(radix3);
    ws.signature_dma = Some(signature);
    ws.crash_report_dma = Some(crash_report);
    ws.bootloader_dma = Some(bootloader);
    // `sizeOfBootloader` is `pKernelGsp->gspRmBootUcodeSize`: the image length, not the
    // page-aligned allocation `kgspPrepareBootBinaryImage_IMPL` maps it into.
    ws.bootloader_bytes = bootloader_len as u64;
    Ok(())
}

/// Addresses of the four boot payload buffers: radix3 page tables, signature, crash-report
/// queue, and the bootloader image with its `sizeOfBootloader`. Every one is mandatory once
/// `prepare_boot_payload_dma` succeeds, and a zero device address is a valid mapping, so
/// absence is reported by the `Option` itself rather than by an address test.
#[inline(never)]
fn payload_boot_dma(ws: &mut GspWorkspace) -> Result<(u64, u64, u64, (u64, u64)), i32> {
    match (
        ws.radix3_dma.as_ref(),
        ws.signature_dma.as_ref(),
        ws.crash_report_dma.as_ref(),
        ws.bootloader_dma.as_ref(),
    ) {
        (Some(r), Some(s), Some(c), Some(b)) => Ok((
            r.mapping.address,
            s.mapping.address,
            c.mapping.address,
            (b.mapping.address, ws.bootloader_bytes),
        )),
        _ => Err(-12),
    }
}

/// Stops the GSP RISC-V core before its boot payload DMA goes back to the allocator.
///
/// `reset_gsp_falcon` is `kflcnReset_TU102`, the sequence `kgspTeardown_TU102` reaches
/// through `kflcnReset_HAL` (`kflcnPreResetWait_GA102`, `kgspResetHw_TU102` then
/// `kflcnWaitForResetToFinish_TU102`), so `true` means the pre-reset handshake, the
/// `ENGINE.RESET` toggle and the IMEM/DMEM scrubbers all completed before the caller
/// frees these buffers. Keeping the register lease and its `Result` out of line leaves
/// `boot_gsp_rm`'s frame under its 1,024-byte budget.
///
/// Families whose `kflcnResetHw` we have not implemented (`kgspResetHw_GH100`,
/// `kgspResetHw_GB100` wait on `ENGINE.RESET_STATUS` instead of just the propagation
/// reads) report `false`, so their buffers stay allocated rather than being freed on a
/// reset that does not prove the engine stopped.
#[inline(never)]
fn run_sec2_booter_load(
    guard: &mut crate::gpu::LockedGpuRegisters,
    dma: &mut LinuxDma,
    blob: &[u8],
    wpr_meta_dma: u64,
) {
    let Ok(parsed) = nv_rs_core::gpu::ga10x_gsp::parse_booter(blob) else {
        return;
    };
    let start = parsed.data_off as usize;
    let end = start.saturating_add(parsed.ucode.image_len as usize);
    if end > blob.len() || parsed.ucode.image_len == 0 {
        return;
    }
    let img_bytes = &blob[start..end];
    let alloc_len = (img_bytes.len() as u64 + 0xfff) & !0xfff;
    let Ok(booter_dma) = DmaBuffer::allocate(dma, alloc_len) else {
        return;
    };
    let write_ok = unsafe { dma.write_backing(&booter_dma.backing, 0, img_bytes) }
        .and_then(|_| dma.flush_backing(&booter_dma.backing))
        .is_ok();
    if write_ok {
        let desc = nv_rs_core::gpu::gsp_boot::Sec2BooterLoadDesc {
            image_dma: booter_dma.mapping.address,
            imem_size: parsed.ucode.imem_size,
            imem_offset: parsed.ucode.imem_base_img,
            sec_imem_offset: parsed.ucode.imem_base,
            dmem_size: parsed.ucode.dmem_size,
            dmem_offset: parsed.ucode.dmem_base_img,
            wpr_meta_dma,
            max_poll_iters: GSP_BOOT_POLL_ITERS,
        };
        let _ = nv_rs_core::gpu::gsp_boot::execute_sec2_booter_load(guard, &desc);
    }
    booter_dma.release(dma);
}

#[inline(never)]
fn stop_gsp_engine(lease: &GpuLease, family: ArchFamily) -> bool {
    unsafe { lease.lock_register_io() }
        .map(|mut guard| {
            nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_for_family(&mut guard, family).is_ok()
        })
        .unwrap_or(false)
}

/// Streams the GSP boot payloads into their own DMA buffers, one page at a time.
struct KernelPayloadSink<'a> {
    dma: &'a mut LinuxDma,
    radix3: &'a DmaBuffer,
    radix3_chunks: &'a [Option<DmaBuffer>],
    radix3_runs: &'a [PageRun],
    signature: &'a DmaBuffer,
    crash_report: &'a DmaBuffer,
    bootloader: &'a DmaBuffer,
}

impl gsp_transport::GspPayloadSink for KernelPayloadSink<'_> {
    fn write(
        &mut self,
        buffer: gsp_transport::GspPayloadBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), NvStatus> {
        let target = match buffer {
            gsp_transport::GspPayloadBuffer::Radix3 => self.radix3,
            gsp_transport::GspPayloadBuffer::Radix3Data => {
                return self.write_radix3_data(offset, bytes)
            }
            gsp_transport::GspPayloadBuffer::Signature => self.signature,
            gsp_transport::GspPayloadBuffer::CrashReport => self.crash_report,
            gsp_transport::GspPayloadBuffer::Bootloader => self.bootloader,
        };
        unsafe {
            self.dma
                .write_backing(&target.backing, offset, bytes)
                .map_err(|_| NvStatus(0x40))
        }
    }
}

impl KernelPayloadSink<'_> {
    /// Scatters one contiguous payload slice across the firmware data runs, so a 30 MB
    /// `.fwimage` can land in several physically separate chunks.
    fn write_radix3_data(&mut self, offset: u64, bytes: &[u8]) -> Result<(), NvStatus> {
        let dma = &mut *self.dma;
        let runs = self.radix3_runs;
        let chunks = self.radix3_chunks;
        let mut written = 0usize;
        let mut base = 0u64;
        for (index, run) in runs.iter().enumerate() {
            if written == bytes.len() {
                return Ok(());
            }
            let end = base.checked_add(run.bytes).ok_or(NvStatus(0x40))?;
            let at = offset.checked_add(written as u64).ok_or(NvStatus(0x40))?;
            if at >= end {
                base = end;
                continue;
            }
            let start = at - base;
            let take = ((run.bytes - start) as usize).min(bytes.len() - written);
            let chunk = chunks
                .get(index)
                .and_then(Option::as_ref)
                .ok_or(NvStatus(0x40))?;
            unsafe {
                dma.write_backing(&chunk.backing, start, &bytes[written..written + take])
                    .map_err(|_| NvStatus(0x40))?;
            }
            written += take;
            base = end;
        }
        if written == bytes.len() {
            Ok(())
        } else {
            Err(NvStatus(0x40))
        }
    }
}

struct KernelSequencerHost<'a> {
    regs: &'a mut LockedGpuRegisters,
    reg_save_area: [u32; 8],
    dma: &'a mut LinuxDma,
    cmdq_dma: &'a DmaBuffer,
    msgq_dma: &'a DmaBuffer,
}

impl RegisterIo for KernelSequencerHost<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.regs.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.regs.write32(offset, value)
    }
    fn publish_cmdq(&mut self, ring: &[u8]) -> Result<(), NvStatus> {
        // Publish the payload before the caller rings the producer index.
        unsafe {
            self.dma
                .write_backing(&self.cmdq_dma.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))?;
        }
        self.dma
            .flush_backing(&self.cmdq_dma.backing)
            .map_err(|_| NvStatus(0x40))
    }
    fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
        // Copy device-written messages into the CPU ring before decoding.
        unsafe {
            self.dma
                .read_backing(&self.msgq_dma.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))
        }
    }
}

impl SequencerHost for KernelSequencerHost<'_> {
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
    fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// DMA-backed queue sync shared by the live and boot hosts.
struct GspQueueDma<'a> {
    dma: &'a mut LinuxDma,
    cmdq: &'a DmaBuffer,
    msgq: &'a DmaBuffer,
}

impl GspQueueDma<'_> {
    fn publish_cmdq(&mut self, ring: &[u8]) -> Result<(), NvStatus> {
        unsafe {
            self.dma
                .write_backing(&self.cmdq.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))?;
        }
        self.dma
            .flush_backing(&self.cmdq.backing)
            .map_err(|_| NvStatus(0x40))
    }

    fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
        unsafe {
            self.dma
                .read_backing(&self.msgq.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))
        }
    }
}

/// Live PCI BAR0 + sequencer host used by `GspRpcSession` under `nv_rs_rmapi_lock`.
struct GspPciHost<'a> {
    pci: *mut c_void,
    reg_save_area: [u32; 8],
    queue: Option<GspQueueDma<'a>>,
}

impl RegisterIo for GspPciHost<'_> {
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
    fn publish_cmdq(&mut self, ring: &[u8]) -> Result<(), NvStatus> {
        self.queue
            .as_mut()
            .map_or(Ok(()), |queue| queue.publish_cmdq(ring))
    }
    fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
        self.queue
            .as_mut()
            .map_or(Ok(()), |queue| queue.refresh_msgq(ring))
    }
}

impl SequencerHost for GspPciHost<'_> {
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

    fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

const MAX_STALE_REQUESTS: usize = 8;

#[derive(Clone, Copy)]
struct StaleRequest {
    active: bool,
    function: u32,
    start_seq: u32,
    next_cont_seq: u32,
    awaiting_cont: bool,
}

impl StaleRequest {
    const fn empty() -> Self {
        Self {
            active: false,
            function: 0,
            start_seq: 0,
            next_cont_seq: 0,
            awaiting_cont: false,
        }
    }
}

/// Pure, transport-agnostic GSP-RM RPC client engine operating on any `SequencerHost`
/// (`GspPciHost` in live kernel mode, or a synthetic GSP-RM responder in unit tests).
///
/// Mirrors the exact 580.178.04 RPC dispatch sequence (`_nv013008rm` / `_nv013890rm` /
/// `_nv013893rm` `CONTINUATION_RECORD` fragmentation, send side only) and handles async
/// `GSP_RUN_CPU_SEQUENCER` (`0x1002`) and `GSP_POST_NOCAT_RECORD` (`0x1020`) events
/// arriving on the status queue while waiting for a synchronous RPC reply.
pub struct GspRpcEngine {
    pub indices: RingIndices,
    pub max_poll_iters: u32,
    pub sequencer_cmds_executed: u32,
    pub nocat_records_seen: u32,
    pub last_nocat: Option<GspPostNocatRecord>,
    stale_requests: [StaleRequest; MAX_STALE_REQUESTS],
    stale_next: usize,
    evicted_cont_seq: Option<u32>,
}

/// Writes a `GSP_RM_CONTROL` request (`rpcRmApiControl`: RM control header with status 0, then `params`) into
/// `tx_buf` and returns its length; the reply must fit `rx_len` bytes too.
fn put_rm_control(
    tx_buf: &mut [u8],
    rx_len: usize,
    client: u32,
    object: u32,
    cmd: u32,
    params: &[u8],
) -> Result<usize, NvStatus> {
    let total = RM_CONTROL_HEADER_BYTES
        .checked_add(params.len())
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if total > rx_len {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    RmControlHeader {
        client,
        object,
        cmd,
        status: 0,
        params_size: params.len() as u32,
    }
    .encode(params, tx_buf)
    .map_err(|_| NvStatus::INVALID_ARGUMENT)
}

/// Writes a `GSP_RM_ALLOC` request (`rpcRmApiAlloc`: RM alloc header with status 0, then `params`) into `tx_buf` and
/// returns its length; the reply must fit `rx_len` bytes too.
fn put_rm_alloc(
    tx_buf: &mut [u8],
    rx_len: usize,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &[u8],
) -> Result<usize, NvStatus> {
    let total = RM_ALLOC_HEADER_BYTES
        .checked_add(params.len())
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if total > rx_len {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    RmAllocHeader {
        client,
        parent,
        object,
        class,
        status: 0,
        params_size: params.len() as u32,
    }
    .encode(params, tx_buf)
    .map_err(|_| NvStatus::INVALID_ARGUMENT)
}

/// Copies the parameters of a `GSP_RM_CONTROL` reply (`rx_buf[..rx_len]`) back into `params`, as far as both reach;
/// returns how many bytes (0 for a reply too short or not decodable).
fn copy_back_rm_control(rx_buf: &[u8], rx_len: usize, params: &mut [u8]) -> usize {
    if rx_len < RM_CONTROL_HEADER_BYTES {
        return 0;
    }
    match RmControlHeader::decode(&rx_buf[..rx_len]) {
        Ok((_out_hdr, out_params)) => {
            let n = out_params.len().min(params.len());
            idx::copy(&mut params[..n], &out_params[..n]);
            n
        }
        Err(_) => 0,
    }
}

/// [`copy_back_rm_control`] for a `GSP_RM_ALLOC` reply.
fn copy_back_rm_alloc(rx_buf: &[u8], rx_len: usize, params: &mut [u8]) -> usize {
    if rx_len < RM_ALLOC_HEADER_BYTES {
        return 0;
    }
    match RmAllocHeader::decode(&rx_buf[..rx_len]) {
        Ok((_out_hdr, out_params)) => {
            let n = out_params.len().min(params.len());
            idx::copy(&mut params[..n], &out_params[..n]);
            n
        }
        Err(_) => 0,
    }
}

impl GspRpcEngine {
    pub const fn new(indices: RingIndices, max_poll_iters: u32) -> Self {
        Self {
            indices,
            max_poll_iters,
            sequencer_cmds_executed: 0,
            nocat_records_seen: 0,
            last_nocat: None,
            stale_requests: [const { StaleRequest::empty() }; MAX_STALE_REQUESTS],
            stale_next: 0,
            evicted_cont_seq: None,
        }
    }

    fn reset(&mut self, indices: RingIndices, max_poll_iters: u32) {
        self.indices = indices;
        self.max_poll_iters = max_poll_iters;
        self.sequencer_cmds_executed = 0;
        self.nocat_records_seen = 0;
        self.last_nocat = None;
        self.stale_next = 0;
        self.evicted_cont_seq = None;
        let mut i = 0usize;
        while i < MAX_STALE_REQUESTS {
            self.stale_requests[i].active = core::hint::black_box(false);
            self.stale_requests[i].function = 0;
            self.stale_requests[i].start_seq = 0;
            self.stale_requests[i].next_cont_seq = 0;
            self.stale_requests[i].awaiting_cont = false;
            i += 1;
        }
    }

    fn record_stale_request(
        &mut self,
        function: u32,
        start_seq: u32,
        next_cont_seq: u32,
        awaiting_cont: bool,
    ) {
        let mut chosen = None;
        for step in 0..MAX_STALE_REQUESTS {
            let idx = (self.stale_next.wrapping_add(step)) % MAX_STALE_REQUESTS;
            if !self.stale_requests[idx].active {
                chosen = Some(idx);
                break;
            }
        }
        if chosen.is_none() {
            for step in 0..MAX_STALE_REQUESTS {
                let idx = (self.stale_next.wrapping_add(step)) % MAX_STALE_REQUESTS;
                if !self.stale_requests[idx].awaiting_cont {
                    chosen = Some(idx);
                    break;
                }
            }
        }
        let idx = chosen.unwrap_or(self.stale_next % MAX_STALE_REQUESTS);
        let prev = self.stale_requests[idx];
        if prev.active && prev.awaiting_cont {
            self.evicted_cont_seq = Some(prev.next_cont_seq);
        }
        self.stale_requests[idx] = StaleRequest {
            active: true,
            function,
            start_seq,
            next_cont_seq,
            awaiting_cont,
        };
        self.stale_next = idx.wrapping_add(1) % MAX_STALE_REQUESTS;
    }

    fn consume_stale_reply(&mut self, rpc: &nv_rs_core::gpu::gsp_rpc::RpcHeader) -> bool {
        if rpc.function == func::CONTINUATION_RECORD {
            for s in self.stale_requests.iter_mut() {
                if s.active && s.awaiting_cont && rpc.sequence == s.next_cont_seq {
                    s.next_cont_seq = s.next_cont_seq.wrapping_add(1);
                    return true;
                }
            }
            return false;
        }
        for s in self.stale_requests.iter_mut() {
            if s.active && s.awaiting_cont {
                s.active = false;
            }
        }
        for s in self.stale_requests.iter_mut() {
            if s.active
                && !s.awaiting_cont
                && s.function == rpc.function
                && s.start_seq == rpc.sequence
            {
                s.awaiting_cont = true;
                s.next_cont_seq = s.start_seq.wrapping_add(1);
                self.evicted_cont_seq = None;
                return true;
            }
        }
        false
    }

    /// Sends `(function, tx_payload)` with automatic `CONTINUATION_RECORD` (`0x47`)
    /// fragmentation and waits for the matching response (reassembling any response
    /// `CONTINUATION_RECORD`s into `rx_out`), while servicing intervening async events
    /// (`GSP_RUN_CPU_SEQUENCER`, `GSP_POST_NOCAT_RECORD`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
    ) -> Result<(NvStatus, usize), NvStatus> {
        self.rpc_call_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            function,
            tx_payload,
            rx_out,
            expected_rx_len,
            gsp_abi(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
        abi: GspAbiVersion,
    ) -> Result<(NvStatus, usize), NvStatus> {
        self.rpc_call_with_abi_staged(
            host,
            cmdq,
            msgq,
            scratch,
            function,
            tx_payload,
            rx_out,
            expected_rx_len,
            abi,
        )
        .map_err(|(st, _)| st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call_with_abi_staged<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
        abi: GspAbiVersion,
    ) -> Result<(NvStatus, usize), (NvStatus, bool)> {
        let initial_seq = self.indices.next_seq;
        let send_res = match abi {
            GspAbiVersion::R620 => gsp_transport::send_rpc_fragmented_620(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                MSG_PAGE_BYTES - MSG_ELEM_HDR_620_NO_ENC,
            ),
            GspAbiVersion::R580 => gsp_transport::send_rpc_fragmented(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                GSP_PACKET_MAX_RPC_BYTES,
            ),
        };
        let (start_seq, _packets) = match send_res {
            Ok(v) => v,
            Err(st) => return Err((st, self.indices.next_seq != initial_seq)),
        };
        let cap = expected_rx_len.min(rx_out.len());
        let mut asm = ContinuationAssembler::new(function, start_seq, cap);
        let polls = self.max_poll_iters.max(1);
        let pstart = match abi {
            GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES,
            GspAbiVersion::R580 => MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES,
        };
        let mut empty_polls = 0u32;
        let mut msg_reads = 0u32;
        let max_msgs = polls.saturating_add(64);
        while empty_polls < polls && msg_reads < max_msgs {
            let received = match abi {
                GspAbiVersion::R620 => gsp_transport::recv_rpc_620(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )
                .map_err(|st| (st, true))?
                .map(|(_, rpc, plen)| (rpc, plen)),
                GspAbiVersion::R580 => gsp_transport::recv_rpc(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )
                .map_err(|st| (st, true))?
                .map(|(_, rpc, plen)| (rpc, plen)),
            };
            match received {
                Some((rpc, plen)) => {
                    msg_reads += 1;
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let ran = gsp_transport::dispatch_sequencer_event(
                            host,
                            &rpc,
                            &scratch[pstart..pstart + plen],
                        )
                        .map_err(|st| (st, true))?;
                        self.sequencer_cmds_executed =
                            self.sequencer_cmds_executed.saturating_add(ran);
                        continue;
                    }
                    if rpc.function == event::GSP_POST_NOCAT_RECORD {
                        if let Ok(rec) = GspPostNocatRecord::decode(&scratch[pstart..pstart + plen])
                        {
                            self.last_nocat = Some(rec);
                        }
                        self.nocat_records_seen = self.nocat_records_seen.saturating_add(1);
                        continue;
                    }
                    if rpc.function >= event::FIRST_EVENT {
                        // Other async GSP notification events (e.g. POST_EVENT, UCODE_LIBOS_PRINT)
                        continue;
                    }
                    if !asm.received_primary() && self.consume_stale_reply(&rpc) {
                        continue;
                    }
                    if !asm.received_primary() {
                        if rpc.function == func::CONTINUATION_RECORD
                            && self.evicted_cont_seq == Some(rpc.sequence)
                        {
                            self.evicted_cont_seq = Some(rpc.sequence.wrapping_add(1));
                            continue;
                        }
                        if rpc.function != func::CONTINUATION_RECORD
                            && (start_seq.wrapping_sub(rpc.sequence) as i32) > 0
                        {
                            self.evicted_cont_seq = Some(rpc.sequence.wrapping_add(1));
                            continue;
                        }
                        if rpc.function != func::CONTINUATION_RECORD {
                            self.evicted_cont_seq = None;
                        }
                    }
                    let done = asm
                        .push(&rpc, &scratch[pstart..pstart + plen], &mut rx_out[..cap])
                        .map_err(|_| (NvStatus(0x25), true))?;
                    if done {
                        return Ok((asm.primary_status(), asm.received_bytes()));
                    }
                }
                None => {
                    empty_polls += 1;
                    host.delay_us(10);
                }
            }
        }
        self.record_stale_request(
            function,
            start_seq,
            asm.expected_seq(),
            asm.received_primary(),
        );
        Err((NvStatus(0x65), true)) // NV_ERR_TIMEOUT after publish
    }

    /// `_nv054434rm`: `ALLOC_ROOT` (`0x02`, 108-byte payload).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_root<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        process_id: u32,
        name: &[u8],
    ) -> Result<NvStatus, NvStatus> {
        if tx_buf.len() < ALLOC_ROOT_PAYLOAD_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        idx::zero(&mut tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES]);
        idx::put_u32(tx_buf, 0x00, client);
        idx::put_u32(tx_buf, 0x04, process_id);
        let copy_len = name.len().min(99);
        idx::copy(&mut tx_buf[0x08..0x08 + copy_len], &name[..copy_len]);
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::ALLOC_ROOT,
            &tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES],
            rx_buf,
            ALLOC_ROOT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`), returning `Err((status, published))`
    /// so callers can distinguish pre-publication validation/ring-full errors from post-publication
    /// receive/reply failures.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control_staged<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, (NvStatus, bool)> {
        let total = put_rm_control(tx_buf, rx_buf.len(), client, object, cmd, params).map_err(|st| (st, false))?;
        let (st, rx_len) = self.rpc_call_with_abi_staged(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_CONTROL,
            &tx_buf[..total],
            rx_buf,
            total,
            gsp_abi(),
        )?;
        copy_back_rm_control(rx_buf, rx_len, params);
        Ok(st)
    }

    /// `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`) returning `(rm_status, copied_back)`
    /// so callers can verify that GSP-RM returned the full parameter block before reading output words.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[cfg(all(not(test), not(nv_rs_edu_guest)))]
    pub fn rm_control_with_copyback<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<(NvStatus, usize), NvStatus> {
        let total = put_rm_control(tx_buf, rx_buf.len(), client, object, cmd, params)?;
        let (st, rx_len) = self
            .rpc_call_with_abi_staged(
                host,
                cmdq,
                msgq,
                scratch,
                func::GSP_RM_CONTROL,
                &tx_buf[..total],
                rx_buf,
                total,
                gsp_abi(),
            )
            .map_err(|(s, _)| s)?;
        let copied_back = if st == NvStatus::OK {
            copy_back_rm_control(rx_buf, rx_len, params)
        } else {
            0
        };
        Ok((st, copied_back))
    }

    /// `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        self.rm_control_staged(
            host, cmdq, msgq, scratch, tx_buf, rx_buf, client, object, cmd, params,
        )
        .map_err(|(st, _)| st)
    }

    /// `_nv054866rm`: `rpcRmApiAlloc` (`GSP_RM_ALLOC` `0x67`) returning `(rm_status, copied_back)`
    /// so callers can verify the reply parameter length before reading output metadata.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[cfg(all(not(test), not(nv_rs_edu_guest)))]
    pub fn rm_alloc_with_copyback<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<(NvStatus, usize), NvStatus> {
        let total = put_rm_alloc(tx_buf, rx_buf.len(), client, parent, object, class, params)?;
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_ALLOC,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        let copied_back = if st == NvStatus::OK {
            copy_back_rm_alloc(rx_buf, rx_len, params)
        } else {
            0
        };
        Ok((st, copied_back))
    }

    /// `_nv054866rm`: `rpcRmApiAlloc` (`GSP_RM_ALLOC` `0x67`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_alloc<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        let total = put_rm_alloc(tx_buf, rx_buf.len(), client, parent, object, class, params)?;
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_ALLOC,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        copy_back_rm_alloc(rx_buf, rx_len, params);
        Ok(st)
    }

    /// `_nv054889rm`: `rpcRmApiFree` (`FREE` `0x0a`), returning `Err((status, published))`
    /// so callers can distinguish pre-publication errors from unknown post-publication timeouts.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_free_staged<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
    ) -> Result<NvStatus, (NvStatus, bool)> {
        let payload = FreePayload {
            client,
            parent: 0,
            object,
            status: 0,
        };
        let n = payload
            .encode(tx_buf)
            .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        let (st, _) = self.rpc_call_with_abi_staged(
            host,
            cmdq,
            msgq,
            scratch,
            func::FREE,
            &tx_buf[..n],
            rx_buf,
            FREE_PAYLOAD_BYTES,
            gsp_abi(),
        )?;
        Ok(st)
    }

    /// `_nv054889rm`: `rpcRmApiFree` (`FREE` `0x0a`).
    #[cfg(test)]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn rm_free<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
    ) -> Result<NvStatus, NvStatus> {
        self.rm_free_staged(host, cmdq, msgq, scratch, tx_buf, rx_buf, client, object)
            .map_err(|(st, _)| st)
    }

    /// `_nv054887rm`: `rpcRmApiDupObject` (`DUP_OBJECT` `0x15`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_dup_object<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: DupObjectPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::DUP_OBJECT,
            &tx_buf[..n],
            rx_buf,
            DUP_OBJECT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054844rm`: `rpcMapMemoryDma` (`MAP_MEMORY_DMA` `0x0e`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_memory_dma<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: &mut MapMemoryDmaPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::MAP_MEMORY_DMA,
            &tx_buf[..n],
            rx_buf,
            MAP_MEMORY_DMA_PAYLOAD_BYTES,
        )?;
        if st == NvStatus::OK && rx_len >= MAP_MEMORY_DMA_PAYLOAD_BYTES {
            if let Ok(decoded) = MapMemoryDmaPayload::decode(&rx_buf[..rx_len]) {
                payload.dma_offset = decoded.dma_offset;
            }
        }
        Ok(st)
    }

    /// `_nv054924rm`: `UNLOADING_GUEST_DRIVER` v1 (`0x2f`, 8-byte payload).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn unloading_guest_driver<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        in_pm_transition: bool,
        gc6_entering: bool,
        new_level: u32,
    ) -> Result<NvStatus, NvStatus> {
        let payload = UnloadingGuestDriverPayload {
            in_pm_transition,
            gc6_entering,
            new_level,
        };
        let n = payload
            .encode_v1(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::UNLOADING_GUEST_DRIVER,
            &tx_buf[..n],
            rx_buf,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        )?;
        Ok(st)
    }
}

/// Persistent live GSP-RM RPC session for one Turing–Blackwell GPU.
struct LiveGspSession {
    active: AtomicU32,
    gpu_id: u32,
    pci: *mut c_void,
    family: ArchFamily,
    engine: GspRpcEngine,
    workspace: *mut GspWorkspace,
    dma: Option<NativeDma>,
    wpr_dma: Option<DmaBuffer>,
    cmdq_dma: Option<DmaBuffer>,
    msgq_dma: Option<DmaBuffer>,
    /// `kgspCreateRadix3` page tables; the `.fwimage` data pages are the chunks below.
    radix3_dma: Option<DmaBuffer>,
    /// `.fwimage` data pages, allocated as [`GSP_RADIX3_CHUNK_BYTES`] runs.
    radix3_data: [Option<DmaBuffer>; GSP_RADIX3_MAX_CHUNKS],
    /// `_kgspCreateSignatureMemdesc` buffer (`.fwsignature_<chip>`, 256-byte aligned).
    signature_dma: Option<DmaBuffer>,
    /// CrashCat sysmem queue handed to GSP-RM as `sysmemAddrOfCrashReportQueue`.
    crash_report_dma: Option<DmaBuffer>,
    bootloader_dma: Option<DmaBuffer>,
    /// Tracked `(client, 0x2080 subdevice)` allocations forwarded through `forward_escape`.
    #[cfg(not(nv_rs_edu_guest))]
    subdevices: [(u32, u32); 32],
    /// Monotonic non-zero session generation assigned on `GspSessionPool::install`.
    session_gen: u64,
    /// Tracked `(handle, client)` owners for GSP-RM `0xc763`/`0xc863` access-bit buffers so
    /// `access_bits_buf_dump` and `access_bits_buf_free` always use the exact allocating client.
    #[cfg(not(nv_rs_edu_guest))]
    access_bits_owners: [(u32, u32); ACCESS_BITS_OWNER_SLOTS],
    #[cfg(not(nv_rs_edu_guest))]
    access_bits_pending_free: u32,
    /// BAR1 identity window, page-table VRAM allocator, and GSP CE VRAM scrubber state.
    ///
    /// Session install leaves both BAR1 windows empty and `scrub_ce.active == false` until
    /// the follow-up GSP channel/VRAM bring-up stage provisions the BAR1 mapping and
    /// `SCRUB_CE_CLIENT`; readiness predicates gate dispatch so uninitialized sessions are
    /// never treated as active scrubbers.
    ce_scrub: ce_scrub::GspBar1CeScrubState,
}

impl LiveGspSession {
    fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire) != 0
    }

    const fn empty() -> Self {
        Self {
            active: AtomicU32::new(0),
            gpu_id: 0,
            pci: ptr::null_mut(),
            family: ArchFamily::Turing,
            engine: GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), GSP_RPC_POLL_ITERS),
            workspace: ptr::null_mut(),
            dma: None,
            wpr_dma: None,
            cmdq_dma: None,
            msgq_dma: None,
            radix3_dma: None,
            radix3_data: [const { None }; GSP_RADIX3_MAX_CHUNKS],
            signature_dma: None,
            crash_report_dma: None,
            bootloader_dma: None,
            #[cfg(not(nv_rs_edu_guest))]
            subdevices: [(0, 0); 32],
            session_gen: 0,
            #[cfg(not(nv_rs_edu_guest))]
            access_bits_owners: [(0, 0); ACCESS_BITS_OWNER_SLOTS],
            #[cfg(not(nv_rs_edu_guest))]
            access_bits_pending_free: 0,
            ce_scrub: ce_scrub::GspBar1CeScrubState::empty(),
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn clear_subdevices(&mut self) {
        for slot in self.subdevices.iter_mut() {
            slot.0 = core::hint::black_box(0);
            slot.1 = core::hint::black_box(0);
        }
        for owner in self.access_bits_owners.iter_mut() {
            owner.0 = core::hint::black_box(0);
            owner.1 = core::hint::black_box(0);
        }
        self.access_bits_pending_free = 0;
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn free_access_bits(
        &mut self,
        generation: u64,
        handle: u32,
        retiring: bool,
        send: impl FnMut(&mut Self, u32, u32) -> NvStatus,
    ) -> NvStatus {
        if generation == 0 || self.session_gen != generation {
            return NvStatus::OK;
        }
        let Some(index) = self.access_bits_owners.iter().position(|&(h, c)| h == handle && c != 0) else {
            return NvStatus::OK;
        };
        if retiring {
            self.access_bits_pending_free |= 1 << index;
        }
        self.free_access_bits_owner(index, send)
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn free_access_bits_owner(
        &mut self,
        index: usize,
        mut send: impl FnMut(&mut Self, u32, u32) -> NvStatus,
    ) -> NvStatus {
        let (handle, client) = self.access_bits_owners[index];
        let status = send(self, client, handle);
        if status == NvStatus::OK {
            self.access_bits_owners[index] = (0, 0);
            self.access_bits_pending_free &= !(1 << index);
        }
        status
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn record_subdevice(&mut self, client: u32, handle: u32) {
        if client == 0 || handle == 0 {
            return;
        }
        let mut free_slot = None;
        for (i, &(c, h)) in self.subdevices.iter().enumerate() {
            if c == client && h == handle {
                return;
            }
            if c == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
        }
        if let Some(i) = free_slot {
            self.subdevices[i] = (client, handle);
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn remove_subdevice(&mut self, client: u32, handle: u32) {
        if client == 0 || handle == 0 {
            return;
        }
        for slot in self.subdevices.iter_mut() {
            if *slot == (client, handle) {
                *slot = (0, 0);
            }
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn remove_client_subdevices(&mut self, client: u32) {
        if client == 0 {
            return;
        }
        for slot in self.subdevices.iter_mut() {
            if slot.0 == client {
                *slot = (0, 0);
            }
        }
        for (index, owner) in self.access_bits_owners.iter_mut().enumerate() {
            if owner.1 == client {
                *owner = (0, 0);
                self.access_bits_pending_free &= !(1 << index);
            }
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn subdevice_of(&self, client: u32) -> Option<u32> {
        if client == 0 {
            return None;
        }
        self.subdevices
            .iter()
            .find(|&&(c, h)| c == client && h != 0)
            .map(|&(_, h)| h)
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn has_subdevice(&self, client: u32, handle: u32) -> bool {
        client != 0
            && handle != 0
            && self
                .subdevices
                .iter()
                .any(|&(c, h)| c == client && h == handle)
    }

    fn clear_dma_descriptors(&mut self) {
        self.ce_scrub.scrub_ce.ctrl_dma = None;
        self.bootloader_dma = None;
        self.crash_report_dma = None;
        self.signature_dma = None;
        self.radix3_dma = None;
        for chunk in self.radix3_data.iter_mut() {
            *chunk = None;
        }
        self.msgq_dma = None;
        self.cmdq_dma = None;
        self.wpr_dma = None;
    }

    #[inline(never)]
    fn teardown(&mut self) -> bool {
        let was_active = self.is_active();
        if was_active && !self.pci.is_null() && !self.workspace.is_null() {
            let queue = match (
                self.dma.as_mut(),
                self.cmdq_dma.as_ref(),
                self.msgq_dma.as_ref(),
            ) {
                (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
                _ => None,
            };
            let mut host = GspPciHost {
                pci: self.pci,
                reg_save_area: [0; 8],
                queue,
            };
            let ws = unsafe { &mut *self.workspace };
            if self.ce_scrub.scrub_ce.client != 0 {
                let sc_client = self.ce_scrub.scrub_ce.client;
                self.ce_scrub.scrub_ce.active = false;
                self.ce_scrub.scrub_ce.client = 0;
                let _ = self.engine.rm_free_staged(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    sc_client,
                    sc_client,
                );
            }
            let st = self.engine.unloading_guest_driver(
                &mut host,
                &mut ws.cmdq,
                &mut ws.msgq,
                &mut ws.scratch,
                &mut ws.tx_payload,
                &mut ws.rx_payload,
                false,
                false,
                0,
            );
            let note_val = match st {
                Ok(s) => s.0,
                Err(s) => 0x8000_0000 | s.0,
            };
            unsafe { nv_rs_bringup_note(self.pci, NOTE_GSP_UNLOAD, note_val) };
        }
        // `kgspTeardown_TU102` resets the GSP before FWSEC-SB and Booter Unload, so the
        // engine can no longer write through the addresses it was handed before anything
        // it addressed is torn down. A failed `UNLOADING_GUEST_DRIVER` leaves GSP-RM
        // running, which is exactly when that ordering matters.
        let engine_stopped = if !was_active {
            true
        } else if self.pci.is_null() || !reset_gsp_falcon_applies_to(self.family) {
            false
        } else {
            let mut host = GspPciHost {
                pci: self.pci,
                reg_save_area: [0; 8],
                queue: None,
            };
            nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_for_family(&mut host, self.family)
                .inspect_err(|status| unsafe {
                    nv_rs_gsp_falcon_stop_error(self.pci, status.0);
                })
                .is_ok()
        };
        let mut dma_closed = true;
        if let Some(mut dma) = self.dma.take() {
            if engine_stopped {
                if let Some(b) = self.ce_scrub.scrub_ce.ctrl_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.bootloader_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.crash_report_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.signature_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.radix3_dma.take() {
                    b.release(&mut dma);
                }
                release_radix3_data(&mut self.radix3_data, &mut dma);
                if let Some(b) = self.msgq_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.cmdq_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.wpr_dma.take() {
                    b.release(&mut dma);
                }
                dma_closed = dma.close_in_place().is_ok();
            } else {
                dma_closed = false;
            }
            if !dma_closed {
                dma.retire();
            }
        }
        self.clear_dma_descriptors();
        self.ce_scrub.reset();
        if !self.workspace.is_null() {
            let raw = self.workspace;
            self.workspace = ptr::null_mut();
            let _ = unsafe { nv_rs_clock_store_free(raw.cast()) };
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if was_active {
                unsafe { crate::rmapi_node::on_gsp_gpu_teardown(self.gpu_id) };
            }
            self.clear_subdevices();
        }
        self.active.store(0, Ordering::Release);
        self.session_gen = 0;
        self.gpu_id = 0;
        self.pci = ptr::null_mut();
        engine_stopped && dma_closed
    }

    /// Retires an active native GSP session when lost-device PM suspend skips hardware teardown.
    /// Does not issue BAR0 accesses or GSP RPCs; retains DMA allocations while abandoning the PCI
    /// lease reference, frees host-only workspace, and marks the session inactive so subsequent
    /// native opens cannot reuse an unvalidated firmware session.
    #[inline(never)]
    fn quarantine_skipped(&mut self) {
        let was_active = self.is_active();
        if let Some(dma) = self.dma.take() {
            dma.retire();
        }
        self.clear_dma_descriptors();
        self.ce_scrub.reset();
        if !self.workspace.is_null() {
            let raw = self.workspace;
            self.workspace = ptr::null_mut();
            let _ = unsafe { nv_rs_clock_store_free(raw.cast()) };
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if was_active {
                unsafe { crate::rmapi_node::on_gsp_gpu_teardown(self.gpu_id) };
            }
            self.clear_subdevices();
        }
        self.active.store(0, Ordering::Release);
        self.session_gen = 0;
        self.gpu_id = 0;
        self.pci = ptr::null_mut();
    }
}

#[inline(never)]
fn release_boot_dma(
    state: &mut GspWorkspace,
    dma: &mut LinuxDma,
    wpr_dma: DmaBuffer,
    cmdq_dma: DmaBuffer,
    msgq_dma: DmaBuffer,
) -> Result<(), i32> {
    if let Some(b) = state.bootloader_dma.take() {
        b.release(dma);
    }
    if let Some(b) = state.crash_report_dma.take() {
        b.release(dma);
    }
    if let Some(b) = state.signature_dma.take() {
        b.release(dma);
    }
    if let Some(b) = state.radix3_dma.take() {
        b.release(dma);
    }
    release_radix3_data(&mut state.radix3_data, dma);
    msgq_dma.release(dma);
    cmdq_dma.release(dma);
    wpr_dma.release(dma);
    dma.close_in_place().map_err(|e| e.0)
}

struct GspSessionPool {
    sessions: [LiveGspSession; MAX_GSP_SESSIONS],
    #[cfg(not(nv_rs_edu_guest))]
    access_bits_retry_cursor: usize,
}

impl GspSessionPool {
    const fn new() -> Self {
        Self {
            sessions: [const { LiveGspSession::empty() }; MAX_GSP_SESSIONS],
            #[cfg(not(nv_rs_edu_guest))]
            access_bits_retry_cursor: 0,
        }
    }

    fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveGspSession> {
        self.sessions
            .iter_mut()
            .find(|s| s.is_active() && s.gpu_id == gpu_id)
    }

    fn any_active(&self) -> bool {
        self.sessions.iter().any(|s| s.is_active())
    }

    fn has_active(&self, gpu_id: u32) -> bool {
        self.sessions
            .iter()
            .any(|s| s.is_active() && (gpu_id == 0 || s.gpu_id == gpu_id))
    }

    /// Exact lookup: unlike [`Self::has_active`], `0` is a real GPU id and not a wildcard.
    fn has_session(&self, gpu_id: u32) -> bool {
        self.sessions.iter().any(|s| s.is_active() && s.gpu_id == gpu_id)
    }

    /// Caller must hold `nv_rs_rmapi_node_lock`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn install(
        &mut self,
        pci: *mut c_void,
        family: ArchFamily,
        indices: RingIndices,
        mut dma: NativeDma,
        mut bus_master: crate::pci::BootBusMaster,
        suspend_gen: u64,
        wpr_dma: DmaBuffer,
        cmdq_dma: DmaBuffer,
        msgq_dma: DmaBuffer,
        mut workspace: HeapWorkspace,
    ) -> Result<(), i32> {
        let gpu_id = dma.gpu_id();
        if let Some(existing) = self
            .sessions
            .iter_mut()
            .find(|s| s.is_active() && s.gpu_id == gpu_id)
        {
            if !existing.teardown() {
                NATIVE_DMA_QUARANTINE.record(gpu_id);
            }
        }
        let quarantined = NATIVE_DMA_QUARANTINE.is_quarantined(gpu_id);
        let slot_opt = if quarantined {
            None
        } else {
            self.sessions.iter_mut().find(|s| !s.is_active())
        };
        let Some(slot) = slot_opt else {
            // Either `gpu_id` is already DMA-quarantined or no slot will take these buffers.
            // The GPU has already booted, so its GSP is running with these addresses: stop it
            // first, exactly as the non-install path does. `DmaBuffer` has no `Drop`, so
            // whatever cannot be released safely is leaked deliberately and quarantined.
            let engine_stopped = if pci.is_null()
                || !reset_gsp_falcon_applies_to(family)
                || unsafe { crate::pci::boot_dma_invalidated_for(pci, suspend_gen) }
            {
                false
            } else {
                let mut host = GspPciHost {
                    pci,
                    reg_save_area: [0; 8],
                    queue: None,
                };
                nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_for_family(&mut host, family).is_ok()
            };
            let mastering_disabled = unsafe { bus_master.confirm_disabled_for_gen(pci, suspend_gen) }.is_ok();
            if engine_stopped && mastering_disabled {
                if let Err(error) =
                    release_boot_dma(workspace.as_mut(), &mut dma, wpr_dma, cmdq_dma, msgq_dma)
                {
                    dma.retire();
                    return Err(error);
                }
            } else {
                dma.retire();
            }
            return Err(if quarantined { -16 } else { -12 });
        };
        slot.gpu_id = gpu_id;
        slot.pci = pci;
        slot.family = family;
        slot.session_gen = next_gsp_session_gen();
        slot.engine.reset(indices, GSP_RPC_POLL_ITERS);
        #[cfg(not(nv_rs_edu_guest))]
        slot.clear_subdevices();
        {
            let state = workspace.as_mut();
            #[cfg(not(nv_rs_edu_guest))]
            state.legacy_objects.clear();
            slot.radix3_dma = state.radix3_dma.take();
            for (dst, src) in slot
                .radix3_data
                .iter_mut()
                .zip(state.radix3_data.iter_mut())
            {
                *dst = src.take();
            }
            slot.signature_dma = state.signature_dma.take();
            slot.crash_report_dma = state.crash_report_dma.take();
            slot.bootloader_dma = state.bootloader_dma.take();
        }
        slot.workspace = workspace.into_raw();
        slot.dma = Some(dma);
        slot.wpr_dma = Some(wpr_dma);
        slot.cmdq_dma = Some(cmdq_dma);
        slot.msgq_dma = Some(msgq_dma);
        let error = unsafe {
            crate::pci::nv_rs_pci_store_u32_release_for_gen(pci, slot.active.as_ptr(), 1, suspend_gen)
        };
        if error != 0 {
            slot.quarantine_skipped();
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(not(test))]
pub(crate) struct NodeLockGuard;

#[cfg(not(test))]
impl NodeLockGuard {
    #[inline]
    pub(crate) fn acquire() -> Self {
        unsafe extern "C" {
            fn nv_rs_rmapi_node_lock();
        }
        unsafe { nv_rs_rmapi_node_lock() };
        Self
    }
}

#[cfg(not(test))]
impl Drop for NodeLockGuard {
    #[inline]
    fn drop(&mut self) {
        unsafe extern "C" {
            fn nv_rs_rmapi_node_unlock();
        }
        unsafe { nv_rs_rmapi_node_unlock() };
    }
}

/// Lock-free, fail-closed per-GPU unresolved DMA quarantine set.
///
/// Each occupied slot stores `u64::from(gpu_id) + 1` (`0` = empty) so `gpu_id == 0` is a
/// valid tracked GPU. If more than [`MAX_QUARANTINED_GPUS`] distinct GPUs ever enter
/// unresolved quarantine simultaneously, `overflow` latches `true` so queries fail closed
/// rather than silently dropping a quarantined GPU.
struct DmaQuarantineSet {
    entries: [AtomicU64; MAX_QUARANTINED_GPUS],
    overflow: AtomicBool,
}

impl DmaQuarantineSet {
    const fn new() -> Self {
        Self {
            entries: [const { AtomicU64::new(0) }; MAX_QUARANTINED_GPUS],
            overflow: AtomicBool::new(false),
        }
    }

    #[inline(never)]
    fn record(&self, gpu_id: u32) {
        let key = u64::from(gpu_id) + 1;
        for e in self.entries.iter() {
            let cur = e.load(Ordering::Acquire);
            if cur == key {
                return;
            }
            if cur == 0 {
                match e.compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(actual) if actual == key => return,
                    Err(_) => {}
                }
            }
        }
        self.overflow.store(true, Ordering::Release);
    }

    #[inline(never)]
    fn is_quarantined(&self, gpu_id: u32) -> bool {
        if self.overflow.load(Ordering::Acquire) {
            return true;
        }
        let key = u64::from(gpu_id) + 1;
        self.entries
            .iter()
            .any(|e| e.load(Ordering::Acquire) == key)
    }

    #[cfg(test)]
    fn reset_for_test(&self) {
        self.overflow.store(false, Ordering::Release);
        for e in self.entries.iter() {
            e.store(0, Ordering::Release);
        }
    }
}

const DMA_RETIRED: u64 = 1 << 63;

struct DmaRetirementSlot<T> {
    key: AtomicU64,
    dma: UnsafeCell<Option<T>>,
}

// Only the holder of a reservation or a successful retry CAS accesses the payload.
unsafe impl<T: Send> Sync for DmaRetirementSlot<T> {}

impl<T> DmaRetirementSlot<T> {
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            dma: UnsafeCell::new(None),
        }
    }

    fn reserve(&self, gpu_id: u32) -> Option<DmaReservation<'_, T>> {
        let key = u64::from(gpu_id) + 1;
        self.key
            .compare_exchange(0, key, Ordering::AcqRel, Ordering::Relaxed)
            .ok()?;
        Some(DmaReservation { slot: self, key })
    }

    fn retry(&self, gpu_id: u32, abandon: impl FnOnce(&mut T) -> bool) -> bool {
        let key = u64::from(gpu_id) + 1;
        if self
            .key
            .compare_exchange(DMA_RETIRED | key, key, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return true;
        }
        let dma = unsafe { &mut *self.dma.get() };
        if dma.as_mut().is_some_and(abandon) {
            *dma = None;
            self.key.store(0, Ordering::Release);
            true
        } else {
            self.key.store(DMA_RETIRED | key, Ordering::Release);
            false
        }
    }
}

struct DmaReservation<'a, T> {
    slot: &'a DmaRetirementSlot<T>,
    key: u64,
}

impl<T> DmaReservation<'_, T> {
    fn abandon_or_retain(self, mut dma: T, abandon: impl FnOnce(&mut T) -> bool) {
        if abandon(&mut dma) {
            return;
        }
        let slot = self.slot;
        let key = self.key;
        unsafe { *slot.dma.get() = Some(dma) };
        mem::forget(self);
        slot.key.store(DMA_RETIRED | key, Ordering::Release);
    }
}

impl<T> Drop for DmaReservation<'_, T> {
    fn drop(&mut self) {
        self.slot.key.store(0, Ordering::Release);
    }
}

static NATIVE_DMA_RETIREMENTS: [DmaRetirementSlot<LinuxDma>; MAX_QUARANTINED_GPUS] =
    [const { DmaRetirementSlot::new() }; MAX_QUARANTINED_GPUS];

struct NativeDma {
    dma: LinuxDma,
    retirement: DmaReservation<'static, LinuxDma>,
}

impl NativeDma {
    fn open(pci: *mut c_void, gpu_id: u32) -> Result<Self, i32> {
        let retirement = NATIVE_DMA_RETIREMENTS
            .iter()
            .find_map(|slot| slot.reserve(gpu_id))
            .ok_or(-28)?;
        let dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|e| e.0)?;
        Ok(Self { dma, retirement })
    }

    fn gpu_id(&self) -> u32 {
        (self.retirement.key - 1) as u32
    }

    #[inline(never)]
    fn retire(self) {
        NATIVE_DMA_QUARANTINE.record(self.gpu_id());
        self.retirement
            .abandon_or_retain(self.dma, |dma| dma.abandon_pci().is_ok());
    }

    #[inline(never)]
    fn close_after_error(mut self, error: i32) -> i32 {
        match self.dma.close_in_place() {
            Ok(()) => error,
            Err(close_error) => {
                self.retire();
                close_error.0
            }
        }
    }
}

impl Deref for NativeDma {
    type Target = LinuxDma;

    fn deref(&self) -> &LinuxDma {
        &self.dma
    }
}

impl DerefMut for NativeDma {
    fn deref_mut(&mut self) -> &mut LinuxDma {
        &mut self.dma
    }
}

fn retry_dma_leases(gpu_id: u32) -> bool {
    let mut drained = true;
    for slot in &NATIVE_DMA_RETIREMENTS {
        drained &= slot.retry(gpu_id, |dma| dma.abandon_pci().is_ok());
    }
    #[cfg(not(nv_rs_edu_guest))]
    let rmapi_drained = {
        drained &= ga102_boot::retry_retained_dma(gpu_id);
        drained &= crate::ga10x::retry_retained_dma(gpu_id);
        crate::rmapi_node::retire_removed_pci_engine(gpu_id)
    };
    #[cfg(nv_rs_edu_guest)]
    let rmapi_drained = true;
    rmapi_drained && drained
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_pm_retry_dma_leases(gpu_id: u32) -> bool {
    #[cfg(not(test))]
    let _node_guard = NodeLockGuard::acquire();
    retry_dma_leases(gpu_id)
}

static mut GSP_SESSIONS: GspSessionPool = GspSessionPool::new();
static NEXT_GSP_SESSION_GEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
static NATIVE_DMA_QUARANTINE: DmaQuarantineSet = DmaQuarantineSet::new();

fn next_gsp_session_gen() -> u64 {
    loop {
        let g = NEXT_GSP_SESSION_GEN.fetch_add(1, Ordering::Relaxed);
        if g != 0 {
            return g;
        }
    }
}

/// Returns `true` if `gpu_id` (or the fail-closed overflow latch) has unresolved native/skipped
/// GSP DMA quarantine.
#[inline(never)]
pub(crate) fn native_dma_quarantined(gpu_id: u32) -> bool {
    NATIVE_DMA_QUARANTINE.is_quarantined(gpu_id)
}

/// Returns `true` if `gpu_id` (or any GPU when `gpu_id == 0`) has an active live GSP-RM RPC session.
pub fn has_active_session(gpu_id: u32) -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).has_active(gpu_id) }
}

/// Returns `true` if `gpu_id` (exact match, `0` included) has an active live GSP-RM
/// session. `nv_rs_gpu_first_open` uses it to reuse a session instead of booting GSP a
/// second time for a GPU that already owns one.
pub fn has_session_for(gpu_id: u32) -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).has_session(gpu_id) }
}

/// R620 `MMU_VIDMEM_ACCESS_BIT_BUFFER` class ID for Ampere/Ada (`0xc763`) and
/// Hopper/Blackwell/Rubin (`0xc863`). Returns `None` on pre-Ampere architectures.
#[inline]
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const fn access_bits_buf_class(family: ArchFamily) -> Option<u32> {
    match family {
        ArchFamily::Ampere | ArchFamily::Ada => Some(0xc763),
        ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => Some(0xc863),
        _ => None,
    }
}

/// `NV_ERR_INVALID_STATE` (`0x40`).
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const NV_ERR_INVALID_STATE: NvStatus = NvStatus(0x40);

/// `NVC763_CTRL_CMD_VIDMEM_ACCESS_BIT_DUMP` (`ctrlc763.h`): 536-byte parameter block.
/// Layout: `+0x00 bMetadata (u8 + 3 pad)`, `+0x04 op_enum (u32)`, `+0x08 accessBits[64] (512 B)`,
/// `+0x208 gpcDisable (u64)`, `+0x210 hubDisable (u32)`, `+0x214 hsceDisable (u16)`, `+0x216 linkDisable (u8)`.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const CMD_NVC763_ACCESS_BIT_DUMP: u32 = 0xc763_0103;
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const NVC763_ACCESS_BIT_DUMP_BYTES: usize = 536;
/// `NV_VIDMEM_ACCESS_BIT_ALLOCATION_PARAMS` (`nvos.h:3312-3325`): 528-byte parameter block.
/// Layout: `+0x00 bDirtyTracking (u8 + 3 pad)`, `+0x04 granularity (u32)`,
/// `+0x08 accessBitMask[64] (512 B)`, `+0x208 noOfEntries (u32)`, `+0x20c addrSpace (u32)`.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const NV_VIDMEM_ACCESS_BIT_ALLOC_BYTES: usize = 528;

/// Lock-guarded scratch buffer for `NVC763` alloc/dump so the kernel call frame stays
/// well under the 1,024-byte stack gate.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
static mut ACCESS_BITS_DUMP_SCRATCH: [u8; NVC763_ACCESS_BIT_DUMP_BYTES] =
    [0u8; NVC763_ACCESS_BIT_DUMP_BYTES];

/// Allocates a real GSP-RM `0xc763`/`0xc863` `MMU_VIDMEM_ACCESS_BIT_BUFFER` object under
/// the live GSP session for `gpu_id`, passing `NV_VIDMEM_ACCESS_BIT_ALLOCATION_PARAMS` (528 B)
/// and returning its `(dirty_tracking, granularity, access_bit_mask)` metadata.
/// Preserves the allocating `(handle, client)` pair on `LiveGspSession` so subsequent
/// dumps and frees always use the exact same RM client.
/// Caller must NOT hold `nv_rs_uvm_lock`.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) fn access_bits_buf_alloc(
    gpu_id: u32,
    handle: u32,
    dirty_out: Option<&mut bool>,
    granularity_out: Option<&mut u32>,
    mask_out: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<u64, NvStatus> {
    let _guard = NodeLockGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return Err(NvStatus::NOT_SUPPORTED);
    };
    let session_gen = session.session_gen;
    let Some(class_id) = access_bits_buf_class(session.family) else {
        return Err(NvStatus::NOT_SUPPORTED);
    };
    if session.pci.is_null() || session.workspace.is_null() {
        return Err(NV_ERR_INVALID_STATE);
    }
    let Some(&(client, subdev)) = session.subdevices.iter().find(|&&(c, h)| c != 0 && h != 0)
    else {
        return Err(NvStatus::NOT_SUPPORTED);
    };
    let Some(owner_slot) = session.access_bits_owners.iter().position(|&(h, _)| h == 0) else {
        return Err(NvStatus(0x1a));
    };
    let queue = match (
        session.dma.as_mut(),
        session.cmdq_dma.as_ref(),
        session.msgq_dma.as_ref(),
    ) {
        (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
        _ => None,
    };
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue,
    };
    let ws = unsafe { &mut *session.workspace };
    let alloc_params =
        unsafe { &mut (&mut *ptr::addr_of_mut!(ACCESS_BITS_DUMP_SCRATCH))[..NV_VIDMEM_ACCESS_BIT_ALLOC_BYTES] };
    idx::zero(alloc_params);
    session.access_bits_owners[owner_slot] = (handle, client);
    let (st, copied_back) = match session.engine.rm_alloc_with_copyback(
        &mut host,
        &mut ws.cmdq,
        &mut ws.msgq,
        &mut ws.scratch,
        &mut ws.tx_payload,
        &mut ws.rx_payload,
        client,
        subdev,
        handle,
        class_id,
        alloc_params,
    ) {
        Ok(res) => res,
        Err(st) => {
            if st == NvStatus(0x65) {
                // Best-effort cleanup of a timed-out post-publication allocation so the
                // GSP-RM object and owner slot are not leaked.
                let _ = session.engine.rm_free_staged(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    client,
                    handle,
                );
            }
            session.access_bits_owners[owner_slot] = (0, 0);
            return Err(st);
        }
    };
    if st != NvStatus::OK {
        session.access_bits_owners[owner_slot] = (0, 0);
        return Err(st);
    }
    if copied_back < NV_VIDMEM_ACCESS_BIT_ALLOC_BYTES {
        let _ = session.engine.rm_free_staged(
            &mut host,
            &mut ws.cmdq,
            &mut ws.msgq,
            &mut ws.scratch,
            &mut ws.tx_payload,
            &mut ws.rx_payload,
            client,
            handle,
        );
        session.access_bits_owners[owner_slot] = (0, 0);
        return Err(NV_ERR_INVALID_STATE);
    }
    if let Some(d) = dirty_out {
        *d = alloc_params[0] != 0;
    }
    if let Some(g) = granularity_out {
        *g = u32::from_le_bytes([
            alloc_params[4],
            alloc_params[5],
            alloc_params[6],
            alloc_params[7],
        ]);
    }
    if let Some(mask) = mask_out {
        for i in 0..nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS {
            let off = 8 + i * 8;
            let lo = u32::from_le_bytes([
                alloc_params[off],
                alloc_params[off + 1],
                alloc_params[off + 2],
                alloc_params[off + 3],
            ]);
            let hi = u32::from_le_bytes([
                alloc_params[off + 4],
                alloc_params[off + 5],
                alloc_params[off + 6],
                alloc_params[off + 7],
            ]);
            mask[i] = core::hint::black_box(u64::from(lo) | (u64::from(hi) << 32));
        }
    }
    Ok(session_gen)
}

#[cfg(any(test, nv_rs_edu_guest))]
pub(crate) fn access_bits_buf_alloc(
    _gpu_id: u32,
    _handle: u32,
    _dirty_out: Option<&mut bool>,
    _granularity_out: Option<&mut u32>,
    _mask_out: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<u64, NvStatus> {
    Err(NvStatus::NOT_SUPPORTED)
}

/// Frees a GSP-RM `0xc763`/`0xc863` object previously allocated by [`access_bits_buf_alloc`]
/// under the exact `session_gen`, using the exact RM client recorded at allocation time.
/// Returns `NvStatus::OK` (no-op) if the owning session has already retired or been replaced.
/// Caller must NOT hold `nv_rs_uvm_lock`.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) fn access_bits_buf_free_for_session(
    gpu_id: u32,
    session_gen: u64,
    handle: u32,
    retiring: bool,
) -> NvStatus {
    let _guard = NodeLockGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return NvStatus::OK;
    };
    session.free_access_bits(session_gen, handle, retiring, send_access_bits_free)
}

#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
fn send_access_bits_free(session: &mut LiveGspSession, client: u32, handle: u32) -> NvStatus {
    if session.pci.is_null() || session.workspace.is_null() {
        return NV_ERR_INVALID_STATE;
    }
    let queue = match (
        session.dma.as_mut(),
        session.cmdq_dma.as_ref(),
        session.msgq_dma.as_ref(),
    ) {
        (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
        _ => None,
    };
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue,
    };
    let ws = unsafe { &mut *session.workspace };
    match session.engine.rm_free_staged(
        &mut host,
        &mut ws.cmdq,
        &mut ws.msgq,
        &mut ws.scratch,
        &mut ws.tx_payload,
        &mut ws.rx_payload,
        client,
        handle,
    ) {
        Ok(st) => st,
        Err((st, _)) => st,
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn retry_access_bits_frees(
    sessions: &mut [LiveGspSession],
    cursor: &mut usize,
    mut send: impl FnMut(&mut LiveGspSession, u32, u32) -> NvStatus,
) -> bool {
    let slots = sessions.len() * ACCESS_BITS_OWNER_SLOTS;
    let mut attempts = 0;
    for slot in (*cursor..slots).chain(0..*cursor) {
        let session = &mut sessions[slot / ACCESS_BITS_OWNER_SLOTS];
        let owner = slot % ACCESS_BITS_OWNER_SLOTS;
        if !session.is_active() || session.access_bits_pending_free & (1 << owner) == 0 {
            continue;
        }
        session.free_access_bits_owner(owner, &mut send);
        *cursor = (slot + 1) % slots;
        attempts += 1;
        if attempts == ACCESS_BITS_RETRY_ATTEMPTS {
            break;
        }
    }
    sessions.iter().any(|session| session.is_active() && session.access_bits_pending_free != 0)
}

#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) fn retry_access_bits_buf_frees() -> bool {
    let _guard = NodeLockGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    retry_access_bits_frees(&mut pool.sessions, &mut pool.access_bits_retry_cursor, send_access_bits_free)
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn retry_access_bits_buf_frees() -> bool {
    false
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn access_bits_buf_free_for_session(
    _gpu_id: u32,
    _session_gen: u64,
    _handle: u32,
    _retiring: bool,
) -> NvStatus {
    NvStatus::OK
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
std::thread_local! {
    static TEST_ACCESS_BITS_SESSION: core::cell::RefCell<Option<(LiveGspSession, TestAccessBitsSessionState, usize)>> =
        const { core::cell::RefCell::new(None) };
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) struct TestAccessBitsSessionState {
    pub gpu_id: u32,
    pub session_gen: u64,
    pub handle: u32,
    pub free_status: NvStatus,
    pub calls: std::vec::Vec<(u32, u64, u32)>,
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
impl TestAccessBitsSessionState {
    fn send_free(&mut self, session: &mut LiveGspSession, client: u32, handle: u32) -> NvStatus {
        assert_eq!(client, 1);
        self.calls.push((session.gpu_id, session.session_gen, handle));
        self.free_status
    }
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn set_test_access_bits_session(state: Option<TestAccessBitsSessionState>) {
    TEST_ACCESS_BITS_SESSION.with_borrow_mut(|previous| {
        *previous = state.map(|state| {
            let retained = previous.take().map(|(session, _, cursor)| (session, cursor)).filter(|(s, _)| {
                s.gpu_id == state.gpu_id && s.session_gen == state.session_gen
            });
            let (session, cursor) = retained.unwrap_or_else(|| {
                let mut session = LiveGspSession::empty();
                session.active.store(1, Ordering::Relaxed);
                session.gpu_id = state.gpu_id;
                session.session_gen = state.session_gen;
                session.access_bits_owners[0] = (state.handle, 1);
                (session, 0)
            });
            (session, state, cursor)
        });
    });
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn take_test_access_bits_calls() -> std::vec::Vec<(u32, u64, u32)> {
    TEST_ACCESS_BITS_SESSION.with_borrow_mut(|slot| {
        slot.as_mut().map(|(_, state, _)| core::mem::take(&mut state.calls)).unwrap_or_default()
    })
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn access_bits_buf_free_for_session(
    gpu_id: u32,
    session_gen: u64,
    handle: u32,
    retiring: bool,
) -> NvStatus {
    TEST_ACCESS_BITS_SESSION.with_borrow_mut(|slot| {
        let Some((session, state, _)) = slot.as_mut().filter(|(session, _, _)| session.gpu_id == gpu_id) else {
            return NvStatus::OK;
        };
        session.free_access_bits(session_gen, handle, retiring, |s, c, h| state.send_free(s, c, h))
    })
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn retry_access_bits_buf_frees() -> bool {
    TEST_ACCESS_BITS_SESSION.with_borrow_mut(|slot| {
        slot.as_mut().is_some_and(|(session, state, cursor)| {
            retry_access_bits_frees(core::slice::from_mut(session), cursor, |s, c, h| state.send_free(s, c, h))
        })
    })
}

/// Executes `NVC763_CTRL_CMD_VIDMEM_ACCESS_BIT_DUMP` (`0xc7630103`) against the live GSP-RM
/// `0xc763`/`0xc863` object for `gpu_id`, writing `mode` to `op_enum` at `+0x04` (leaving
/// `+0x00 bMetadata = 0`), verifying full 536-byte copyback, and propagating GSP-RM errors
/// without double-applying `mode`. Caller must NOT hold `nv_rs_uvm_lock`.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) fn access_bits_buf_dump(
    gpu_id: u32,
    handle: u32,
    mode: u32,
    mut out_bits: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<u32, NvStatus> {
    let _guard = NodeLockGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return Err(NvStatus::NOT_SUPPORTED);
    };
    if access_bits_buf_class(session.family).is_none() {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    if session.pci.is_null() || session.workspace.is_null() {
        return Err(NV_ERR_INVALID_STATE);
    }
    let Some(&(_, client)) = session
        .access_bits_owners
        .iter()
        .find(|&&(h, c)| h == handle && c != 0)
    else {
        return Err(NvStatus(0x3a)); // NV_ERR_INVALID_OBJECT_HANDLE
    };
    let queue = match (
        session.dma.as_mut(),
        session.cmdq_dma.as_ref(),
        session.msgq_dma.as_ref(),
    ) {
        (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
        _ => None,
    };
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue,
    };
    let ws = unsafe { &mut *session.workspace };
    let params = unsafe { &mut *ptr::addr_of_mut!(ACCESS_BITS_DUMP_SCRATCH) };
    idx::zero(params);
    // `ctrlc763.h`: +0x00 bMetadata (0), +0x04 op_enum (mode).
    idx::put_u32(params, 0x04, mode);
    let (st, copied_back) = session.engine.rm_control_with_copyback(
        &mut host,
        &mut ws.cmdq,
        &mut ws.msgq,
        &mut ws.scratch,
        &mut ws.tx_payload,
        &mut ws.rx_payload,
        client,
        handle,
        CMD_NVC763_ACCESS_BIT_DUMP,
        params,
    )?;
    if st != NvStatus::OK {
        return Err(st);
    }
    if copied_back < NVC763_ACCESS_BIT_DUMP_BYTES {
        return Err(NV_ERR_INVALID_STATE);
    }
    let mut total_set_bits: u32 = 0;
    for i in 0..nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS {
        let off = 8 + i * 8;
        let lo = u32::from_le_bytes([
            params[off],
            params[off + 1],
            params[off + 2],
            params[off + 3],
        ]);
        let hi = u32::from_le_bytes([
            params[off + 4],
            params[off + 5],
            params[off + 6],
            params[off + 7],
        ]);
        let word = u64::from(lo) | (u64::from(hi) << 32);
        if let Some(ref mut out) = out_bits {
            out[i] = core::hint::black_box(word);
        }
        total_set_bits = total_set_bits.saturating_add(word.count_ones());
    }
    Ok(total_set_bits)
}

#[cfg(any(test, nv_rs_edu_guest))]
pub(crate) fn access_bits_buf_dump(
    _gpu_id: u32,
    _handle: u32,
    _mode: u32,
    _out_bits: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<u32, NvStatus> {
    Err(NvStatus::NOT_SUPPORTED)
}

/// Returns the first `0x2080` subdevice handle tracked on an active legacy GSP session for
/// `(client, gpu_id)`, if any.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn subdevice_of_for_gpu(client: u32, gpu_id: u32) -> Option<u32> {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    pool.sessions
        .iter()
        .find(|s| s.is_active() && s.gpu_id == gpu_id)
        .and_then(|s| s.subdevice_of(client))
}

/// Returns `true` when `handle` is still a live `0x2080` subdevice tracked on an active legacy
/// GSP session for `(client, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn is_live_subdevice(client: u32, gpu_id: u32, handle: u32) -> bool {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    pool.sessions
        .iter()
        .any(|s| s.is_active() && s.gpu_id == gpu_id && s.has_subdevice(client, handle))
}

/// Removes all legacy subdevice and object tracking entries owned by `client` across active
/// GSP sessions when the owning RMAPI file closes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn remove_client_tracking(client: u32) {
    if client == 0 {
        return;
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for session in pool.sessions.iter_mut() {
        if !session.is_active() {
            continue;
        }
        session.remove_client_subdevices(client);
        if !session.workspace.is_null() {
            let ws = unsafe { &mut *session.workspace };
            ws.legacy_objects.remove_client(client);
        }
    }
}

/// Legacy GSP-RM channel (GPFIFO) class check for `forward_escape`.
///
/// Intentional superset of `gsp_route::is_gsp_channel_class`: includes Turing–Blackwell
/// (`0xc46f..=0xcb6f`) as well as Volta/pre-Turing GPFIFO classes (`0xb06f..=0xc36f`) so any
/// legacy escape-forwarded channel is registered with `gpu_nice`.
#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn is_legacy_gsp_channel_class(class: u32) -> bool {
    matches!(
        class,
        0xb06f | 0xc06f | 0xc36f | 0xc46f | 0xc56f | 0xc76f | 0xc86f | 0xc96f | 0xca6f | 0xcb6f
    )
}

/// Legacy GSP-RM GR compute / 3D / 2D / I2M class check for `forward_escape`.
///
/// Covers all classes in `gsp_route::is_gsp_gr_class` plus Volta/Turing `0xc3c0`, `0xc4c0`,
/// `0xc397`, `0xc497` so both graphics and compute channels receive `0x2080_1210` preemption
/// policy updates on the legacy `forward_escape` path.
#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn is_legacy_gsp_gr_class(class: u32) -> bool {
    matches!(
        class,
        0x902d
            | 0xa140
            | 0xcd40
            | 0xc3c0
            | 0xc4c0
            | 0xc5c0
            | 0xc6c0
            | 0xc7c0
            | 0xc9c0
            | 0xcbc0
            | 0xcdc0
            | 0xcec0
            | 0xc397
            | 0xc497
            | 0xc597
            | 0xc697
            | 0xc797
            | 0xc997
            | 0xcb97
            | 0xcd97
            | 0xce97
    )
}

/// Returns `true` if any Turing–Blackwell GPU has an active live GSP-RM RPC session.
pub fn any_active_session() -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).any_active() }
}

/// Sends `UNLOADING_GUEST_DRIVER` (`0x2f`) and tears down the live GSP-RM session for `gpu_id`.
/// Returns `true` when GSP Falcon reset/stop was confirmed (or no session/quarantine exists),
/// and `false` (recording permanent unresolved DMA quarantine) if teardown failed to confirm stop.
#[inline(never)]
pub fn teardown_gsp_rm(gpu_id: u32) -> bool {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    if let Some(session) = pool.by_gpu_mut(gpu_id) {
        if !session.teardown() {
            NATIVE_DMA_QUARANTINE.record(gpu_id);
            return false;
        }
    }
    !NATIVE_DMA_QUARANTINE.is_quarantined(gpu_id)
}

/// Tears down all live GSP-RM sessions (sending `UNLOADING_GUEST_DRIVER` on each) during shutdown.
#[inline(never)]
pub fn teardown_all_gsp_sessions() {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for session in pool.sessions.iter_mut() {
        if session.is_active() {
            let gpu_id = session.gpu_id;
            if !session.teardown() {
                NATIVE_DMA_QUARANTINE.record(gpu_id);
            }
        }
    }
}

/// Reports the PM/AER DMA-quarantine state for `gpu_id`:
/// - `PM_QUARANTINE_PERMANENT` (`2`) when either native GSP-RM or GA10x split-RM has unresolved
///   DMA quarantine (failed teardown, skipped lost-GPU suspend teardown, or tracker overflow).
/// - `PM_QUARANTINE_NONE` (`0`) only when neither subsystem has unresolved DMA quarantine.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_quarantine_state(gpu_id: u32) -> u32 {
    if NATIVE_DMA_QUARANTINE.is_quarantined(gpu_id) {
        return PM_QUARANTINE_PERMANENT;
    }
    #[cfg(not(nv_rs_edu_guest))]
    {
        let ga10x_state = crate::ga10x::quarantine_state(gpu_id);
        if ga10x_state != PM_QUARANTINE_NONE {
            return ga10x_state;
        }
    }
    PM_QUARANTINE_NONE
}

/// Hook invoked on lost-GPU PM suspend after PCI Bus Master revocation when hardware teardown is
/// skipped. Quarantines active GSP sessions and freezes in-progress GA10x boots until
/// the boot owner reports whether it exposed DMA.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id: u32) {
    #[cfg(not(test))]
    let _node_guard = NodeLockGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    if let Some(session) = pool.by_gpu_mut(gpu_id) {
        session.quarantine_skipped();
        NATIVE_DMA_QUARANTINE.record(gpu_id);
    }
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::ga10x::mark_suspend_teardown_skipped(gpu_id);
        // Lost-GPU suspend skips `nv_rs_gpu_pm_suspend_cleanup`; forget this load's
        // heap-zero record here under the node lock so a later boot zeros VRAM again.
        unsafe { crate::rmapi_node::ga10x_forget_heap_zeroed(gpu_id) };
    }
}

/// Retries releasing PCI leases from retained DMA contexts without freeing backing pages.
/// A quarantined GPU still returns `-EIO` and must keep Bus Master disabled.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_retry_retained_cleanup(gpu_id: u32) -> i32 {
    nv_rs_gpu_pm_retry_dma_leases(gpu_id);
    if nv_rs_gpu_pm_quarantine_state(gpu_id) == PM_QUARANTINE_NONE {
        0
    } else {
        -5
    }
}

/// Forgets this load's heap zero under the node lock, for a Nested suspend that skips
/// `nv_rs_gpu_pm_suspend_cleanup`. The next boot zeros the heap again.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_forget_heap_zero(gpu_id: u32) {
    #[cfg(not(test))]
    let _node_guard = NodeLockGuard::acquire();
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        crate::rmapi_node::ga10x_forget_heap_zeroed(gpu_id)
    };
    #[cfg(nv_rs_edu_guest)]
    let _ = gpu_id;
}

/// Tears down any remaining GA10x or native GSP-RM session for `gpu_id` under
/// `nv_rs_rmapi_node_lock` during PM suspend / runtime suspend / PCI remove.
/// Returns `0` when all sessions stopped cleanly, or `-5` (`-EIO`) when either GA10x or native
/// GSP teardown failed to confirm stop (leaving `gpu_id` quarantined for PM/AER resume).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_suspend_cleanup(gpu_id: u32, removing: bool) -> i32 {
    #[cfg(not(test))]
    let _node_guard = NodeLockGuard::acquire();
    #[cfg(not(nv_rs_edu_guest))]
    let ga10x_err = {
        let r = crate::ga10x::end(gpu_id, removing);
        // A hibernated card may come back from another OS, a D3cold one with VRAM lost.
        unsafe { crate::rmapi_node::ga10x_forget_heap_zeroed(gpu_id) };
        crate::gsp_route::forget_gpu(gpu_id, None);
        r.err().unwrap_or(0)
    };
    #[cfg(nv_rs_edu_guest)]
    let ga10x_err = 0i32;
    let native_ok = teardown_gsp_rm(gpu_id);
    if removing {
        retry_dma_leases(gpu_id);
    }
    if ga10x_err != 0 {
        ga10x_err
    } else if !native_ok {
        -5
    } else {
        0
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn is_ambiguous_rm_control_result(res: &Result<NvStatus, (NvStatus, bool)>) -> bool {
    matches!(res, Ok(st) if *st == NvStatus(0x65)) || matches!(res, Err((_, true)))
}

#[cfg(not(nv_rs_edu_guest))]
#[allow(clippy::too_many_arguments)]
fn apply_tsg_policy_with_host<H: SequencerHost>(
    engine: &mut GspRpcEngine,
    host: &mut H,
    cmdq: &mut [u8],
    msgq: &mut [u8],
    scratch: &mut [u8],
    tx_payload: &mut [u8],
    rx_payload: &mut [u8],
    client: u32,
    tsg_handle: u32,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
    sched_now: bool,
    preempt_now: bool,
    preempt_wait: bool,
    mut note_err: impl FnMut(u32),
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let mut sched_outcome = SchedSyncOutcome::Applied;
    if sched_now {
        let mut il = (policy.interleave as u32).to_le_bytes();
        let r_il = engine.rm_control_staged(
            host,
            cmdq,
            msgq,
            scratch,
            tx_payload,
            rx_payload,
            client,
            tsg_handle,
            nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            &mut il,
        );
        match r_il {
            Ok(NvStatus::OK) => {}
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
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
                sched_outcome = SchedSyncOutcome::UnchangedFailed;
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                if st == NvStatus(0x65) {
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
                // Only pre-publication errors guarantee the RPC was not published.
                sched_outcome = if !published {
                    SchedSyncOutcome::UnchangedFailed
                } else {
                    SchedSyncOutcome::PartialUnknown
                };
            }
        }

        if sched_outcome == SchedSyncOutcome::Applied {
            let mut ts = policy.timeslice_us.to_le_bytes();
            let r_ts = engine.rm_control(
                host,
                cmdq,
                msgq,
                scratch,
                tx_payload,
                rx_payload,
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
                &mut ts,
            );
            match r_ts {
                Ok(NvStatus::OK) => {}
                Ok(st) => {
                    note_err(st.0);
                    if st == NvStatus(0x65) {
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
                Err(st) => {
                    note_err(0x8000_0000 | st.0);
                    if st == NvStatus(0x65) {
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
                idx::put_u32(&mut pr, 4, 5_000);
            }
            let r_pr = engine.rm_control_staged(
                host,
                cmdq,
                msgq,
                scratch,
                tx_payload,
                rx_payload,
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_PREEMPT,
                &mut pr,
            );
            match r_pr {
                Ok(NvStatus::OK) => {}
                Ok(st) => {
                    note_err(st.0);
                    if st == NvStatus(0x65) {
                        return (sched_outcome, PreemptSyncOutcome::AmbiguousTimeout, true);
                    }
                    preempt_outcome = PreemptSyncOutcome::Rejected;
                }
                Err((st, published)) => {
                    note_err(0x8000_0000 | st.0);
                    if st == NvStatus(0x65) || published {
                        return (sched_outcome, PreemptSyncOutcome::AmbiguousTimeout, true);
                    }
                    preempt_outcome = PreemptSyncOutcome::Rejected;
                }
            }
        }
    }
    (sched_outcome, preempt_outcome, false)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn apply_tsg_policy_gsp_session(
    engine: &mut GspRpcEngine,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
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
    let pci = host.pci;
    apply_tsg_policy_with_host(
        engine,
        host,
        &mut ws.cmdq,
        &mut ws.msgq,
        &mut ws.scratch,
        &mut ws.tx_payload,
        &mut ws.rx_payload,
        client,
        tsg_handle,
        policy,
        sched_now,
        preempt_now,
        preempt_wait,
        |code| unsafe { nv_rs_bringup_note(pci, NOTE_GSP_GPU_NICE_ERR, code) },
    )
}

#[cfg(not(nv_rs_edu_guest))]
#[allow(clippy::too_many_arguments)]
fn apply_channel_preempt_mode_with_host<H: SequencerHost>(
    engine: &mut GspRpcEngine,
    host: &mut H,
    cmdq: &mut [u8],
    msgq: &mut [u8],
    scratch: &mut [u8],
    tx_payload: &mut [u8],
    rx_payload: &mut [u8],
    client: u32,
    subdevice_handle: u32,
    channel_handle: u32,
    applied_gfx: Option<nv_rs_core::gpu_nice::GfxPreemptMode>,
    applied_compute: Option<nv_rs_core::gpu_nice::ComputePreemptMode>,
    applied_gfx_unknown: bool,
    applied_compute_unknown: bool,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
    mut note_err: impl FnMut(u32),
) -> (
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::GfxPreemptMode>>,
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::ComputePreemptMode>>,
    bool,
) {
    use nv_rs_core::gpu_nice::ChannelModeWriteResult;
    if subdevice_handle == 0 || channel_handle == 0 {
        return (None, None, false);
    }
    let mut compute_res = None;
    if applied_compute_unknown
        || nv_rs_core::gpu_nice::needs_compute_preempt_write(
            applied_compute,
            policy.compute_preempt_mode,
        )
    {
        let mut p = [0u8; 32];
        idx::put_u32(&mut p, 0, 1); // CILP_SET
        idx::put_u32(&mut p, 4, channel_handle);
        idx::put_u32(&mut p, 12, policy.compute_preempt_mode as u32);
        let r = engine.rm_control_staged(
            host,
            cmdq,
            msgq,
            scratch,
            tx_payload,
            rx_payload,
            client,
            subdevice_handle,
            nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            &mut p,
        );
        match r {
            Ok(NvStatus::OK) => {
                compute_res = Some(ChannelModeWriteResult::Applied(policy.compute_preempt_mode));
            }
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
                    compute_res = Some(ChannelModeWriteResult::Unknown);
                    return (None, compute_res, true);
                }
                compute_res = Some(ChannelModeWriteResult::Rejected);
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                compute_res = Some(if !published {
                    ChannelModeWriteResult::Rejected
                } else {
                    ChannelModeWriteResult::Unknown
                });
                if st == NvStatus(0x65) {
                    return (None, compute_res, true);
                }
            }
        }
    } else if applied_compute.is_none() {
        compute_res = Some(ChannelModeWriteResult::Applied(
            nv_rs_core::gpu_nice::ComputePreemptMode::Wfi,
        ));
    }

    let mut gfx_res = None;
    if applied_gfx_unknown
        || nv_rs_core::gpu_nice::needs_gfx_preempt_write(applied_gfx, policy.gfx_preempt_mode)
    {
        let mut p = [0u8; 32];
        idx::put_u32(&mut p, 0, 2); // GFXP_SET
        idx::put_u32(&mut p, 4, channel_handle);
        idx::put_u32(&mut p, 8, policy.gfx_preempt_mode as u32);
        let r = engine.rm_control_staged(
            host,
            cmdq,
            msgq,
            scratch,
            tx_payload,
            rx_payload,
            client,
            subdevice_handle,
            nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            &mut p,
        );
        match r {
            Ok(NvStatus::OK) => {
                gfx_res = Some(ChannelModeWriteResult::Applied(policy.gfx_preempt_mode));
            }
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
                    gfx_res = Some(ChannelModeWriteResult::Unknown);
                    return (gfx_res, compute_res, true);
                }
                gfx_res = Some(ChannelModeWriteResult::Rejected);
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                gfx_res = Some(if !published {
                    ChannelModeWriteResult::Rejected
                } else {
                    ChannelModeWriteResult::Unknown
                });
                if st == NvStatus(0x65) {
                    return (gfx_res, compute_res, true);
                }
            }
        }
    } else if applied_gfx.is_none() {
        gfx_res = Some(ChannelModeWriteResult::Applied(
            nv_rs_core::gpu_nice::GfxPreemptMode::Wfi,
        ));
    }

    (gfx_res, compute_res, false)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn apply_channel_preempt_mode_gsp_session(
    engine: &mut GspRpcEngine,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    subdevice_handle: u32,
    channel_handle: u32,
    applied_gfx: Option<nv_rs_core::gpu_nice::GfxPreemptMode>,
    applied_compute: Option<nv_rs_core::gpu_nice::ComputePreemptMode>,
    applied_gfx_unknown: bool,
    applied_compute_unknown: bool,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
) -> (
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::GfxPreemptMode>>,
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::ComputePreemptMode>>,
    bool,
) {
    let pci = host.pci;
    apply_channel_preempt_mode_with_host(
        engine,
        host,
        &mut ws.cmdq,
        &mut ws.msgq,
        &mut ws.scratch,
        &mut ws.tx_payload,
        &mut ws.rx_payload,
        client,
        subdevice_handle,
        channel_handle,
        applied_gfx,
        applied_compute,
        applied_gfx_unknown,
        applied_compute_unknown,
        policy,
        |code| unsafe { nv_rs_bringup_note(pci, NOTE_GSP_GPU_NICE_ERR, code) },
    )
}

/// Applies a pending `gpu_nice` TSG scheduling update onto an active legacy `GspRpcSession`.
/// Caller holds `nv_rs_rmapi_lock`. Returns `(sched_outcome, preempt_outcome, channels_ok, timed_out)`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn apply_gpu_nice_sync(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    action: &nv_rs_core::gpu_nice::TsgSyncAction,
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(action.gpu_id) else {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    };
    if !session.is_active() || session.pci.is_null() || session.workspace.is_null() {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    }
    let queue = match (
        session.dma.as_mut(),
        session.cmdq_dma.as_ref(),
        session.msgq_dma.as_ref(),
    ) {
        (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
        _ => None,
    };
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue,
    };
    let ws = unsafe { &mut *session.workspace };
    if action.free_pending {
        let mut probe = [0u8; 8];
        let probe_res = session.engine.rm_control_staged(
            &mut host,
            &mut ws.cmdq,
            &mut ws.msgq,
            &mut ws.scratch,
            &mut ws.tx_payload,
            &mut ws.rx_payload,
            action.client,
            action.handle,
            nv_rs_core::gpu_nice::CMD_TSG_GET_TIMESLICE,
            &mut probe,
        );
        match probe_res {
            Ok(NvStatus::OK) => {
                gpu_nice.clear_tsg_free_pending(action.client, action.handle);
            }
            Ok(st) if st != NvStatus(0x65) => {
                ws.legacy_objects
                    .remove_subtree(action.client, action.handle, |obj, _| {
                        session.remove_subdevice(action.client, obj);
                        gpu_nice.remove_object(action.client, obj);
                        unsafe { crate::rmapi_node::on_gsp_object_free(action.client, obj) };
                    });
                return (
                    SchedSyncOutcome::Applied,
                    PreemptSyncOutcome::Applied,
                    true,
                    false,
                );
            }
            Ok(_) => {
                return (
                    SchedSyncOutcome::UnchangedFailed,
                    PreemptSyncOutcome::Rejected,
                    true,
                    true,
                );
            }
            Err((st, published)) => {
                return (
                    SchedSyncOutcome::UnchangedFailed,
                    PreemptSyncOutcome::Rejected,
                    true,
                    st == NvStatus(0x65) || published,
                );
            }
        }
    }
    let (sched_outcome, preempt_outcome, timed_out) = if action.sched_now || action.preempt_now {
        apply_tsg_policy_gsp_session(
            &mut session.engine,
            &mut host,
            ws,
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
    if timed_out {
        return (
            sched_outcome,
            preempt_outcome,
            !action.channel_preempt_now,
            true,
        );
    }
    let mut channels_ok = true;
    if action.channel_preempt_now {
        if action.subdevice_handle == 0 {
            channels_ok = false;
        } else {
            let mut chans = [nv_rs_core::gpu_nice::ChannelPreemptState::empty(); 16];
            let mut ch_cursor = 0usize;
            loop {
                let (n, next_cursor) = gpu_nice.tsg_channel_states_from(
                    action.client,
                    action.handle,
                    ch_cursor,
                    &mut chans,
                );
                if n == 0 {
                    break;
                }
                ch_cursor = next_cursor;
                for ch in &chans[..n] {
                    let needs_ch = ch.preempt_needs_sync
                        || ch.gfx_unknown
                        || ch.compute_unknown
                        || ((action.engine_kind == nv_rs_core::gpu_nice::EngineKind::Graphics
                            || ch.has_gr_object)
                            && (nv_rs_core::gpu_nice::needs_gfx_preempt_write(
                                ch.applied_gfx,
                                action.policy.gfx_preempt_mode,
                            ) || nv_rs_core::gpu_nice::needs_compute_preempt_write(
                                ch.applied_compute,
                                action.policy.compute_preempt_mode,
                            )));
                    if needs_ch {
                        let (gfx_res, compute_res, ch_timed_out) =
                            apply_channel_preempt_mode_gsp_session(
                                &mut session.engine,
                                &mut host,
                                ws,
                                action.client,
                                action.subdevice_handle,
                                ch.channel_handle,
                                ch.applied_gfx,
                                ch.applied_compute,
                                ch.gfx_unknown,
                                ch.compute_unknown,
                                &action.policy,
                            );
                        gpu_nice.record_channel_preempt_result(
                            action.client,
                            ch.channel_handle,
                            gfx_res,
                            compute_res,
                        );
                        if gfx_res.is_some_and(|r| r.is_failed())
                            || compute_res.is_some_and(|r| r.is_failed())
                        {
                            channels_ok = false;
                        }
                        if ch_timed_out {
                            return (sched_outcome, preempt_outcome, false, true);
                        }
                    }
                }
            }
        }
    }
    (sched_outcome, preempt_outcome, channels_ok, false)
}

/// Forwards an RM ioctl escape (`ALLOC` `0x2b`, `CONTROL` `0x2a`, `FREE` `0x29`,
/// `DUP_OBJECT` `0x34`, `MAP_MEMORY_DMA` `0x57`) over the live GSP-RM RPC command queue
/// for `gpu_id`.
///
/// Returns `Some(status)` when forwarded to GSP-RM (with `top` status word and `params`
/// updated in-place), or `None` when no GSP-RM session owns `gpu_id` or the escape is
/// handled locally.
#[inline(never)]
pub fn forward_escape(
    gpu_id: u32,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    // A control whose parameters hold a user pointer does not go to GSP-RM as a flat block, on
    // either ABI: stock copies the buffer in and serializes it, sends a dedicated RPC or answers it
    // on the CPU side, and nvdriver's own server answers it (`gsp_pointer_controls`). The three
    // ROUTE_TO_PHYSICAL controls FINN does not serialize (DEFERRED_API, DEFERRED_API_INTERNAL,
    // MIGRATE_ENGINE_CTX_DATA) still go flat, as they do in stock.
    if !nv_rs_core::gpu::gsp_pointer_controls::escape_forwards_flat(gsp_abi(), escape, top) {
        return None;
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.is_active() || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let queue = match (
        session.dma.as_mut(),
        session.cmdq_dma.as_ref(),
        session.msgq_dma.as_ref(),
    ) {
        (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
        _ => None,
    };
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue,
    };
    let ws = unsafe { &mut *session.workspace };
    #[cfg_attr(nv_rs_edu_guest, allow(unused_mut))]
    let mut needs_nice_drain = false;
    let status = match escape {
        // NV_ESC_RM_FREE (0x29, 0x10 bytes: hRoot, hObjectParent, hObjectOld, status)
        0x29 if top.len() >= 0x10 => {
            let client = idx::u32(top, 0);
            let object = idx::u32(top, 8);
            let rpc_res = session.engine.rm_free_staged(
                &mut host,
                &mut ws.cmdq,
                &mut ws.msgq,
                &mut ws.scratch,
                &mut ws.tx_payload,
                &mut ws.rx_payload,
                client,
                object,
            );
            #[cfg(not(nv_rs_edu_guest))]
            match &rpc_res {
                Ok(NvStatus::OK) => {
                    if object == client {
                        session.remove_client_subdevices(client);
                        ws.legacy_objects.remove_client(client);
                        unsafe { crate::rmapi_node::on_gsp_client_free(client) };
                    } else {
                        ws.legacy_objects
                            .remove_subtree(client, object, |obj, _cls| {
                                session.remove_subdevice(client, obj);
                                unsafe { crate::rmapi_node::on_gsp_object_free(client, obj) };
                            });
                        // Also drop local RM/modeset registrations that were not tracked in `legacy_objects`.
                        unsafe { crate::rmapi_node::on_gsp_object_free(client, object) };
                    }
                }
                res if is_ambiguous_rm_control_result(res) => {
                    if object == client {
                        unsafe { crate::rmapi_node::on_gsp_client_free_pending(client) };
                    } else {
                        ws.legacy_objects
                            .for_each_subtree(client, object, |obj, _cls| {
                                unsafe {
                                    crate::rmapi_node::on_gsp_object_free_pending(client, obj)
                                };
                            });
                    }
                }
                _ => {}
            }
            let st = rpc_res.unwrap_or_else(|(e, _)| e);
            idx::put_u32(top, 12, st.0);
            Some(st)
        }
        // NV_ESC_RM_CONTROL (0x2a, 0x20 bytes: hClient, hObject, cmd, flags, params_ptr, params_size, status)
        0x2a if top.len() >= 0x20 => {
            let client = idx::u32(top, 0);
            let object = idx::u32(top, 4);
            let cmd = idx::u32(top, 8);
            // SET_INTERLEAVE_LEVEL: under 580/615 (`table_nice == true`) stock CPU-RM answers NOT_SUPPORTED for any
            // GSP-RM RPC failure (including `level > 2`); under 620.73.04+ (`table_nice == false`)
            // `kfifoValidateInterleaveLevelAccess_IMPL` returns INVALID_ARGUMENT for `level > 2` and propagates
            // RPC errors via `NV_CHECK_OK_OR_RETURN`. See `gsp_route::pre`.
            let st = if matches!(cmd, 0xa06c_0107 | 0xa06f_0109) && params.len() >= 4 {
                let req_level = idx::u32(params, 0);
                let table_nice = nv_rs_core::gpu_nice::interleave_table_requires_nice(cmd);
                if req_level > 2 {
                    nv_rs_core::gpu_nice::interleave_invalid_level_status(table_nice)
                } else {
                    #[cfg(not(nv_rs_edu_guest))]
                    let (has_nice_cap, can_unpriv_high, eff_level) = unsafe {
                        let cap = nv_rs_os_capable_admin() || nv_rs_os_capable_nice();
                        let unpriv_ok = crate::rmapi_node::on_gsp_can_unpriv_high_interleave();
                        let eff = crate::rmapi_node::on_gsp_interleave_request(
                            client, object, req_level, cap,
                        )
                        .unwrap_or(req_level);
                        (cap, unpriv_ok, eff)
                    };
                    #[cfg(nv_rs_edu_guest)]
                    let (has_nice_cap, can_unpriv_high, eff_level) = (true, true, req_level);
                    if !nv_rs_core::gpu_nice::interleave_level_permitted(
                        table_nice,
                        req_level,
                        eff_level,
                        has_nice_cap,
                        can_unpriv_high,
                    ) {
                        nv_rs_core::rmapi::status::INSUFFICIENT_PERMISSIONS
                    } else {
                        let mut p = eff_level.to_le_bytes();
                        #[cfg(not(nv_rs_edu_guest))]
                        let st = {
                            let rpc_res = session.engine.rm_control_staged(
                                &mut host,
                                &mut ws.cmdq,
                                &mut ws.msgq,
                                &mut ws.scratch,
                                &mut ws.tx_payload,
                                &mut ws.rx_payload,
                                client,
                                object,
                                cmd,
                                &mut p,
                            );
                            match &rpc_res {
                                Ok(NvStatus::OK) => {
                                    unsafe {
                                        crate::rmapi_node::on_gsp_direct_interleave_write(
                                            client, object, eff_level,
                                        );
                                    }
                                    needs_nice_drain = true;
                                }
                                res if is_ambiguous_rm_control_result(res) => unsafe {
                                    crate::rmapi_node::on_gsp_direct_interleave_unknown(
                                        client, object, eff_level,
                                    );
                                },
                                _ => {}
                            }
                            match rpc_res {
                                Ok(NvStatus::OK) => NvStatus::OK,
                                Ok(st) | Err((st, _)) => {
                                    nv_rs_core::gpu_nice::interleave_rpc_error_status(
                                        table_nice, st,
                                    )
                                }
                            }
                        };
                        #[cfg(nv_rs_edu_guest)]
                        let st = session
                            .engine
                            .rm_control(
                                &mut host,
                                &mut ws.cmdq,
                                &mut ws.msgq,
                                &mut ws.scratch,
                                &mut ws.tx_payload,
                                &mut ws.rx_payload,
                                client,
                                object,
                                cmd,
                                &mut p,
                            )
                            .unwrap_or_else(|e| e);
                        st
                    }
                }
            } else if cmd == 0xa06c_0103 && params.len() >= 8 {
                let written_us =
                    u64::from(idx::u32(params, 0)) | (u64::from(idx::u32(params, 4)) << 32);
                #[cfg(not(nv_rs_edu_guest))]
                let st = {
                    let rpc_res = session.engine.rm_control_staged(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        object,
                        cmd,
                        params,
                    );
                    match &rpc_res {
                        Ok(NvStatus::OK) => {
                            unsafe {
                                crate::rmapi_node::on_gsp_direct_timeslice_write(
                                    client, object, written_us,
                                );
                            }
                            needs_nice_drain = true;
                        }
                        res if is_ambiguous_rm_control_result(res) => unsafe {
                            crate::rmapi_node::on_gsp_direct_timeslice_unknown(
                                client, object, written_us,
                            );
                        },
                        _ => {}
                    }
                    rpc_res.unwrap_or_else(|(e, _)| e)
                };
                #[cfg(nv_rs_edu_guest)]
                let st = session
                    .engine
                    .rm_control(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        object,
                        cmd,
                        params,
                    )
                    .unwrap_or_else(|e| e);
                st
            } else if cmd == 0x2080_1210 && params.len() >= 32 {
                #[cfg(not(nv_rs_edu_guest))]
                let st = {
                    let flags = idx::u32(params, 0);
                    let h_channel = idx::u32(params, 4);
                    let gfxp_mode = idx::u32(params, 8);
                    let cilp_mode = idx::u32(params, 12);
                    let rpc_res = session.engine.rm_control_staged(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        object,
                        cmd,
                        params,
                    );
                    if matches!(rpc_res, Ok(NvStatus::OK)) {
                        let (obs_gfx, obs_compute) =
                            nv_rs_core::gpu_nice::direct_ctxsw_preempt_observation(
                                flags, gfxp_mode, cilp_mode,
                            );
                        unsafe {
                            crate::rmapi_node::on_gsp_observe_channel_preempt_ioctl(
                                client,
                                h_channel,
                                obs_gfx,
                                obs_compute,
                            );
                        }
                    } else if is_ambiguous_rm_control_result(&rpc_res) {
                        use nv_rs_core::gpu_nice::ChannelModeWriteResult;
                        let gfx_res = ((flags & 2) != 0).then_some(ChannelModeWriteResult::Unknown);
                        let compute_res =
                            ((flags & 1) != 0).then_some(ChannelModeWriteResult::Unknown);
                        unsafe {
                            crate::rmapi_node::on_gsp_channel_preempt_result(
                                client,
                                h_channel,
                                gfx_res,
                                compute_res,
                            );
                        }
                    }
                    rpc_res.unwrap_or_else(|(e, _)| e)
                };
                #[cfg(nv_rs_edu_guest)]
                let st = session
                    .engine
                    .rm_control(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        object,
                        cmd,
                        params,
                    )
                    .unwrap_or_else(|e| e);
                st
            } else {
                session
                    .engine
                    .rm_control(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        object,
                        cmd,
                        params,
                    )
                    .unwrap_or_else(|e| e)
            };
            idx::put_u32(top, 28, st.0);
            Some(st)
        }
        // NV_ESC_RM_ALLOC (0x2b, 0x20 or 0x30 bytes: hRoot, hObjectParent, hObjectNew, hClass, ...)
        0x2b if top.len() >= 0x20 => {
            let client = idx::u32(top, 0);
            let parent = idx::u32(top, 4);
            let object = idx::u32(top, 8);
            let class = idx::u32(top, 12);
            let status_off = if top.len() >= 0x30 { 40 } else { 28 };
            let st = if class == 0x0000 || class == 0x0041 {
                session
                    .engine
                    .alloc_root(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        0,
                        b"nvidia-rs",
                    )
                    .unwrap_or_else(|e| e)
            } else {
                #[cfg(not(nv_rs_edu_guest))]
                if !ws.legacy_objects.has_slot_for(client, object) {
                    let st = nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES;
                    idx::put_u32(top, status_off, st.0);
                    return Some(st);
                }
                #[cfg(not(nv_rs_edu_guest))]
                let device_mirror_inserted = if class == 0x0080 {
                    let h_client_share = if params.len() >= 8 {
                        idx::u32(params, 4)
                    } else {
                        0
                    };
                    match unsafe {
                        crate::rmapi_node::on_gsp_legacy_object_alloc(
                            session.gpu_id,
                            client,
                            parent,
                            object,
                            class,
                            h_client_share,
                        )
                    } {
                        Ok(inserted) => inserted,
                        Err(st) => {
                            idx::put_u32(top, status_off, st.0);
                            return Some(st);
                        }
                    }
                } else {
                    false
                };
                // When an R580 GSP-RM session receives a 376-byte R620 `NV_CHANNEL_ALLOC_PARAMS`,
                // translate it into the 368-byte R580 layout in `ws.payload_page` (unused after
                // boot) and map the returned `cid` back to R620 +0x8c. R620 GSP-RM sessions and
                // R580 callers forward `params` unchanged.
                let translate_r620_channel = gsp_abi() == GspAbiVersion::R580
                    && nv_rs_core::rmapi::r620_translate::is_channel_alloc_class(class)
                    && params.len() == nv_rs_core::rmapi::r620_translate::SIZE_620_CHANNEL_ALLOC;
                let st = if translate_r620_channel {
                    let v580 = &mut ws.payload_page
                        [..nv_rs_core::rmapi::r620_translate::SIZE_580_CHANNEL_ALLOC];
                    match nv_rs_core::rmapi::r620_translate::channel_alloc_r620_to_580(params, v580)
                    {
                        Err(code) => NvStatus(code),
                        Ok(()) => {
                            let st = session
                                .engine
                                .rm_alloc(
                                    &mut host,
                                    &mut ws.cmdq,
                                    &mut ws.msgq,
                                    &mut ws.scratch,
                                    &mut ws.tx_payload,
                                    &mut ws.rx_payload,
                                    client,
                                    parent,
                                    object,
                                    class,
                                    v580,
                                )
                                .unwrap_or_else(|e| e);
                            if st == NvStatus::OK {
                                let _ =
                                    nv_rs_core::rmapi::r620_translate::channel_alloc_580_cid_to_r620(
                                        v580, params,
                                    );
                            }
                            st
                        }
                    }
                } else {
                    session
                        .engine
                        .rm_alloc(
                            &mut host,
                            &mut ws.cmdq,
                            &mut ws.msgq,
                            &mut ws.scratch,
                            &mut ws.tx_payload,
                            &mut ws.rx_payload,
                            client,
                            parent,
                            object,
                            class,
                            params,
                        )
                        .unwrap_or_else(|e| e)
                };
                #[cfg(not(nv_rs_edu_guest))]
                if st != NvStatus::OK && device_mirror_inserted {
                    unsafe { crate::rmapi_node::rollback_gsp_device_mirror(client, object) };
                }
                #[cfg(not(nv_rs_edu_guest))]
                if st == NvStatus::OK {
                    let _ = ws.legacy_objects.record(client, parent, object, class);
                    if class != 0x0080 {
                        let _ = unsafe {
                            crate::rmapi_node::on_gsp_legacy_object_alloc(
                                session.gpu_id,
                                client,
                                parent,
                                object,
                                class,
                                0,
                            )
                        };
                    }
                    if class == 0x2080 {
                        session.record_subdevice(client, object);
                    } else if class == 0xa06c {
                        let eng_type = if params.len() >= 16 {
                            idx::u32(params, 12)
                        } else {
                            1
                        };
                        if let Some(policy) = unsafe {
                            crate::rmapi_node::on_gsp_tsg_alloc(
                                session.gpu_id,
                                client,
                                object,
                                eng_type,
                                Some(&session.subdevices),
                            )
                        } {
                            let (sched_outcome, _, _) = apply_tsg_policy_gsp_session(
                                &mut session.engine,
                                &mut host,
                                ws,
                                client,
                                object,
                                &policy,
                                true,
                                false,
                                false,
                            );
                            unsafe {
                                if sched_outcome == nv_rs_core::gpu_nice::SchedSyncOutcome::Applied
                                {
                                    crate::rmapi_node::on_gsp_tsg_confirmed(client, object, policy);
                                } else if sched_outcome
                                    == nv_rs_core::gpu_nice::SchedSyncOutcome::PartialUnknown
                                {
                                    crate::rmapi_node::on_gsp_sync_partial_unknown(
                                        client, object, policy,
                                    );
                                } else {
                                    crate::rmapi_node::on_gsp_sync_failed(client, object);
                                }
                            }
                        }
                    } else if is_legacy_gsp_channel_class(class) {
                        let _ = unsafe {
                            crate::rmapi_node::on_gsp_channel_alloc(client, parent, object, false)
                        };
                    } else if is_legacy_gsp_gr_class(class) {
                        let is_compute = (class & 0xff) == 0xc0;
                        if let Some((subdev, chan, pol)) = unsafe {
                            crate::rmapi_node::on_gsp_gr_object_alloc(
                                client,
                                parent,
                                is_compute,
                                Some(&session.subdevices),
                            )
                        } {
                            if subdev != 0 && chan == parent {
                                let cur = unsafe {
                                    crate::rmapi_node::on_gsp_channel_preempt_state(client, chan)
                                };
                                let (gfx_res, compute_res, _) =
                                    apply_channel_preempt_mode_gsp_session(
                                        &mut session.engine,
                                        &mut host,
                                        ws,
                                        client,
                                        subdev,
                                        chan,
                                        cur.and_then(|c| c.applied_gfx),
                                        cur.and_then(|c| c.applied_compute),
                                        cur.is_some_and(|c| c.gfx_unknown),
                                        cur.is_some_and(|c| c.compute_unknown),
                                        &pol,
                                    );
                                unsafe {
                                    crate::rmapi_node::on_gsp_channel_preempt_result(
                                        client,
                                        chan,
                                        gfx_res,
                                        compute_res,
                                    );
                                }
                            }
                        }
                    }
                }
                st
            };
            idx::put_u32(top, status_off, st.0);
            Some(st)
        }
        // NV_ESC_RM_DUP_OBJECT (0x34, 0x1c bytes)
        0x34 if top.len() >= 0x1c => {
            let payload = DupObjectPayload {
                client: idx::u32(top, 0),
                parent: idx::u32(top, 4),
                object: idx::u32(top, 8),
                client_src: idx::u32(top, 12),
                object_src: idx::u32(top, 16),
                flags: idx::u32(top, 20),
                status: 0,
            };
            #[cfg(not(nv_rs_edu_guest))]
            if !ws
                .legacy_objects
                .has_slot_for(payload.client, payload.object)
            {
                let st = nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES;
                idx::put_u32(top, 24, st.0);
                return Some(st);
            }
            let st = session
                .engine
                .rm_dup_object(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    payload,
                )
                .unwrap_or_else(|e| e);
            #[cfg(not(nv_rs_edu_guest))]
            if st == NvStatus::OK {
                let _ = ws
                    .legacy_objects
                    .record(payload.client, payload.parent, payload.object, 0);
                let _ = unsafe {
                    crate::rmapi_node::on_gsp_legacy_object_alloc(
                        session.gpu_id,
                        payload.client,
                        payload.parent,
                        payload.object,
                        0,
                        0,
                    )
                };
            }
            idx::put_u32(top, 24, st.0);
            Some(st)
        }
        // NV_ESC_RM_MAP_MEMORY_DMA (0x57, 0x40 bytes: hClient, hDevice, hDma, hMemory, offset, length, flags, dmaOffset, status)
        0x57 if top.len() >= 0x40 => {
            let mut payload = MapMemoryDmaPayload {
                client: idx::u32(top, 0x00),
                device: idx::u32(top, 0x04),
                dma: idx::u32(top, 0x08),
                memory: idx::u32(top, 0x0c),
                offset: idx::u64(top, 0x10),
                length: idx::u64(top, 0x18),
                flags: idx::u32(top, 0x20),
                dma_offset: idx::u64(top, 0x28),
            };
            let st = session
                .engine
                .map_memory_dma(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    &mut payload,
                )
                .unwrap_or_else(|e| e);
            if st == NvStatus::OK {
                idx::put_u64(top, 0x28, payload.dma_offset);
            }
            idx::put_u32(top, 0x38, st.0);
            Some(st)
        }
        _ => None,
    };
    #[cfg(not(nv_rs_edu_guest))]
    if needs_nice_drain {
        unsafe { crate::rmapi_node::drain_pending_gpu_nice_sync() };
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = needs_nice_drain;
    status
}

fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus::OK => 0,
        NvStatus::NOT_SUPPORTED => -95,
        NvStatus::INVALID_ARGUMENT => -22,
        NvStatus(0x65) => -110, // ETIMEDOUT
        _ => -5,
    }
}

/// Returns `true` when `boot_id` identifies a Turing–Blackwell GSP-RM architecture.
pub const fn is_gsp_rm_arch(boot_id: &BootId) -> bool {
    match boot_id.arch_family() {
        Some(family) => family.uses_gsp_rm(),
        None => false,
    }
}

fn diagnostic_boot_result(result: Result<(), i32>, dma_released: bool) -> Result<(), i32> {
    result.and(if dma_released { Ok(()) } else { Err(-5) })
}

#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ga102R620Route {
    /// Run the GA102/GA106 R620 diagnostic bring-up & teardown path (`level < 9`).
    Diagnostic,
    /// Reject runtime mode (`level >= 9`) because the diagnostic path tears down its
    /// session and does not install a persistent live `GspRpcSession`.
    RejectRuntime,
    /// Use the native `boot_gsp_rm` path.
    Native,
}

#[cfg(not(nv_rs_edu_guest))]
const fn ga102_r620_route(
    fw_family: GspFirmwareChipFamily,
    abi: GspAbiVersion,
    level: u32,
) -> Ga102R620Route {
    if matches!(fw_family, GspFirmwareChipFamily::Ga10x) && matches!(abi, GspAbiVersion::R620) {
        if level >= 9 {
            Ga102R620Route::RejectRuntime
        } else {
            Ga102R620Route::Diagnostic
        }
    } else {
        Ga102R620Route::Native
    }
}

#[derive(Debug, PartialEq, Eq)]
enum OpenPrecheck {
    Done(Result<(), i32>),
    ContinueNative,
}

fn check_quarantine_and_dispatch_ga102_r620(
    gpu_id: u32,
    fw_family: GspFirmwareChipFamily,
    abi: GspAbiVersion,
    level: u32,
    diagnostic_boot: impl FnOnce() -> Result<(), i32>,
) -> OpenPrecheck {
    if nv_rs_gpu_pm_quarantine_state(gpu_id) != PM_QUARANTINE_NONE {
        return OpenPrecheck::Done(Err(-16)); // -EBUSY
    }
    #[cfg(not(test))]
    let already_live = {
        let _node_guard = NodeLockGuard::acquire();
        if nv_rs_gpu_pm_quarantine_state(gpu_id) != PM_QUARANTINE_NONE {
            return OpenPrecheck::Done(Err(-16));
        }
        level >= 9 && has_session_for(gpu_id)
    };
    #[cfg(test)]
    let already_live = level >= 9 && has_session_for(gpu_id);
    if already_live {
        return OpenPrecheck::Done(Ok(()));
    }

    #[cfg(not(nv_rs_edu_guest))]
    match ga102_r620_route(fw_family, abi, level) {
        Ga102R620Route::Diagnostic => return OpenPrecheck::Done(diagnostic_boot()),
        Ga102R620Route::RejectRuntime => return OpenPrecheck::Done(Err(-95)),
        Ga102R620Route::Native => {}
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = (fw_family, abi, diagnostic_boot);

    OpenPrecheck::ContinueNative
}

/// Executes the Turing–Blackwell GSP-RM firmware loader and boot handshake pipeline:
/// 1. Resolves architecture family & firmware filename (`gsp_tu10x.bin` / `gsp_ga10x.bin`).
/// 2. Requests firmware via the Linux `request_firmware` C bridge (outside the register lock).
/// 3. Validates ELF64 sections & `"580.178.04"` `.fwversion`, computes `GspRadix3Layout`,
///    and builds architecture-exact 256-byte `GspFwWprMeta`.
/// 4. Allocates DMA-coherent WPR2 metadata and `cmdq`/`msgq` page rings.
/// 5. Writes `NV_PGSP_QUEUE_HEAD/TAIL` + `NV_PGSP_FALCON_MAILBOX0/1` and runs the
///    `GSP_RUN_CPU_SEQUENCER` (`0x1002`) + `GSP_INIT_DONE` (`0x1001`) RPC handshake loop.
/// 6. When `level >= 9` (runtime mode), installs a persistent live `GspRpcSession` so
///    RM ioctls forward over the GSP command queue until teardown sends `UNLOADING_GUEST_DRIVER`.
#[inline(never)]
pub fn boot_gsp_rm(lease: &GpuLease, boot_id: BootId, level: u32) -> Result<(), i32> {
    let family = boot_id.arch_family().ok_or(-95)?;
    if !family.uses_gsp_rm() {
        return Err(-95);
    }
    let fw_family = GspFirmwareChipFamily::from_boot_id(&boot_id);
    if fw_family == GspFirmwareChipFamily::Null {
        return Err(-95);
    }
    let pci = lease.pci_token();
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_FAMILY, fw_family as u32);
        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 1);
    }
    // Preserve software-only no-write gate when bringup=0.
    if level == 0 {
        return Err(-95);
    }
    // Every GSP-RM family (Turing through Blackwell) boots through the unified split-RM
    // runtime (`ga10x*.rs` + `gsp_route.rs`), selecting FWSEC+SEC2 Booter or Hopper/Blackwell
    // FMC directly from `fw_family.boot_mode()`.
    #[cfg(not(nv_rs_edu_guest))]
    if fw_family.boot_mode().is_some() && crate::ga10x::gsp_enabled() {
        return crate::ga10x::open(pci, level);
    }

    // A live session already owns this GPU's GSP, so a second open of the node must reuse
    // it. Booting again would hand GSP a second set of payload addresses, and
    // `GspSessionPool::install` would then tear down (reset included) the session it had
    // just created, publishing a session whose engine is stopped. Never reuse or re-boot a
    // GPU whose prior session is DMA-quarantined.
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    if let OpenPrecheck::Done(result) =
        check_quarantine_and_dispatch_ga102_r620(gpu_id, fw_family, gsp_abi(), level, || {
            #[cfg(all(not(nv_rs_edu_guest), not(test)))]
            {
                ga102_boot::boot_ga102_r620_diagnostic(lease, boot_id, level)
            }
            #[cfg(any(nv_rs_edu_guest, test))]
            {
                Err(-95)
            }
        })
    {
        return result;
    }

    let suspend_gen = unsafe { crate::pci::nv_rs_pci_suspend_dma_gen(pci) };

    // Request firmware in sleepable process context before locking registers.
    let loaded = match unsafe { LoadedGspFirmware::request(pci, fw_family) } {
        Ok(fw) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, fw.size as u32) };
            fw
        }
        Err(err) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, err as u32) };
            return Err(err);
        }
    };

    // Request external bootloader firmware when this family doesn't carry a bundled image
    // (GA100, AD10x, GH100, GB10x, GB20x) — never refuse a supported family at boot.
    let loaded_bl = if nv_rs_core::gpu::gsp_ucode::bootloader_for(fw_family).is_none() {
        let bl_name = nv_rs_core::gpu::gsp_ucode::bootloader_firmware_name(fw_family);
        if !bl_name.is_empty() {
            unsafe { LoadedGspFirmware::request_path(pci, bl_name) }.ok()
        } else {
            None
        }
    } else {
        None
    };
    // Request SEC2 HS Booter Load firmware on Turing (TU10x/TU11x), GA100, GA10x, and AD10x.
    let loaded_booter = nv_rs_core::gpu::gsp_ucode::booter_firmware_names(fw_family)
        .and_then(|(load_name, _)| unsafe { LoadedGspFirmware::request_path(pci, load_name) }.ok());

    let mut ws = HeapWorkspace::allocate()?;
    let mut dma = NativeDma::open(pci, gpu_id)?;
    let wpr_dma = match DmaBuffer::allocate(&mut dma, GSP_WPR_META_DMA_BYTES) {
        Ok(b) => b,
        Err(e) => return Err(dma.close_after_error(e)),
    };
    let cmdq_dma = match DmaBuffer::allocate(&mut dma, GSP_RING_BYTES as u64) {
        Ok(b) => b,
        Err(e) => {
            wpr_dma.release(&mut dma);
            return Err(dma.close_after_error(e));
        }
    };
    let msgq_dma = match DmaBuffer::allocate(&mut dma, GSP_RING_BYTES as u64) {
        Ok(b) => b,
        Err(e) => {
            cmdq_dma.release(&mut dma);
            wpr_dma.release(&mut dma);
            return Err(dma.close_after_error(e));
        }
    };

    // `kgspCreateRadix3` / `_kgspCreateSignatureMemdesc` / CrashCat each get their own
    // sysmem buffer; none of them may alias the command or message queue. The buffers are
    // owned by the heap workspace, which also keeps this frame small.
    if let Err(e) = prepare_boot_payload_dma(
        ws.as_mut(),
        &mut dma,
        loaded.bytes(),
        boot_id,
        loaded_bl.as_ref().map(|b| b.bytes()),
    ) {
        msgq_dma.release(&mut dma);
        cmdq_dma.release(&mut dma);
        wpr_dma.release(&mut dma);
        return Err(dma.close_after_error(e));
    }

    // Set once Bus Master is enabled and firmware launch begins: from that point the boot
    // may have handed GSP a payload address, so the buffers can only be released after a
    // confirmed reset.
    let mut bootstrap_begun = false;
    let mut bus_master = crate::pci::BootBusMaster::default();
    let outcome_res = (|| {
        let mut guard = unsafe { lease.lock_register_io() }?;
        if unsafe { crate::pci::boot_dma_invalidated_for(pci, suspend_gen) } {
            return Err(-5);
        }
        {
            use nv_rs_core::gpu::ada_tensor_unlock::{
                probe_tensor_speed_select, try_unlock_tensor_fp32_acc, AdaUnlockStatus,
                TensorFp32Rate,
            };
            let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
            let probe = probe_tensor_speed_select(&mut guard);
            let mut final_rate = probe.rate;
            if unsafe { nv_rs_unlock_ada_tensor() } {
                match try_unlock_tensor_fp32_acc(&mut guard) {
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
        unsafe { bus_master.enable(pci) }?;
        // Firmware WPR2/FRTS/VGA workspace layout must always use the physical VRAM
        // size; `vram_limit_mb` / `vram_limit_mb_map` clamps only the client heap
        // ceiling in `ga10x_mem.rs` (#174).
        let fb_size = boot_id
            .arch_family()
            .and_then(|fam| {
                nv_rs_core::mmu::vram::read_vram_bytes_for_family(fam, |reg| guard.read(reg).ok())
            })
            .unwrap_or(GSP_DEFAULT_FB_SIZE);
        let state = ws.as_mut();
        let payload = payload_boot_dma(state)?;
        let cfg = GspBootConfig {
            boot_id,
            fb_size,
            wpr_meta_dma: wpr_dma.mapping.address,
            radix3_elf_dma: payload.0,
            // Always the bundled ucode image: `prepare_boot_payload_dma` refuses a family
            // that has none, so this never aliases the command or message queue.
            bootloader_dma: payload.3 .0,
            bootloader_size: payload.3 .1,
            signature_dma: payload.1,
            crash_report_dma: payload.2,
            crash_report_size: gsp_transport::GSP_CRASH_REPORT_BYTES as u32,
            ring_pages: GSP_RING_PAGES,
            max_poll_iters: GSP_BOOT_POLL_ITERS,
            confidential_compute: false,
        };
        let state = ws.as_mut();
        let plan =
            gsp_transport::prepare_gsp_boot(loaded.bytes(), &cfg, &mut state.wpr_meta, gsp_abi())
                .map_err(status_errno)?;
        state
            .wpr_meta
            .write_le_bytes(&mut state.wpr_bytes)
            .ok_or(-22)?;
        unsafe {
            dma.write_backing(&wpr_dma.backing, 0, &state.wpr_bytes)
                .map_err(|e| e.0)?;
        }
        dma.flush_backing(&wpr_dma.backing).map_err(|e| e.0)?;
        bootstrap_begun = true;
        // Run SEC2 HS Booter Load on Turing (TU10x/TU11x), GA100, GA10x, and AD10x when
        // booter_load firmware is present so SEC2 establishes WPR2 before GSP boots (#74).
        if let Some(ref booter_fw) = loaded_booter {
            run_sec2_booter_load(
                &mut guard,
                &mut dma,
                booter_fw.bytes(),
                wpr_dma.mapping.address,
            );
        }
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 2) };

        let mut host = KernelSequencerHost {
            regs: &mut guard,
            reg_save_area: [0; 8],
            dma: &mut dma,
            cmdq_dma: &cmdq_dma,
            msgq_dma: &msgq_dma,
        };
        let outcome = gsp_transport::execute_gsp_boot_with_abi(
            &mut host,
            plan,
            &cfg,
            &mut state.cmdq,
            &mut state.msgq,
            &mut state.scratch,
            gsp_abi(),
        )
        .map_err(status_errno)?;
        drop(host);
        unsafe {
            nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, outcome.sequencer_cmds_executed);
            nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
        }
        Ok(outcome)
    })();

    #[cfg(not(test))]
    let _node_guard = NodeLockGuard::acquire();
    let invalidated = unsafe { crate::pci::boot_dma_invalidated_for(pci, suspend_gen) };
    match outcome_res {
        Ok(outcome)
            if level >= 9
                && !invalidated
                && nv_rs_gpu_pm_quarantine_state(gpu_id) == PM_QUARANTINE_NONE =>
        {
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            if let Err(e) = pool.install(
                pci,
                family,
                outcome.indices,
                dma,
                bus_master,
                suspend_gen,
                wpr_dma,
                cmdq_dma,
                msgq_dma,
                ws,
            ) {
                return Err(e);
            }
            // Push Dynamic BAR1 P2P + unprivileged profiling + optional ECC disable registry table.
            if let Some(session) = pool
                .sessions
                .iter_mut()
                .find(|s| s.is_active() && s.gpu_id == gpu_id)
            {
                if !session.workspace.is_null() {
                    let ws = unsafe { &mut *session.workspace };
                    let reg_cfg = nv_rs_core::gpu::gsp_rpc::GspUnlockRegistryConfig {
                        enable_resizable_bar: true,
                        enable_dyn_bar1_p2p: unsafe { nv_rs_dyn_bar1_p2p() },
                        unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
                        disable_ecc: unsafe { nv_rs_disable_ecc() },
                    };
                    if let Ok(reg_len) =
                        nv_rs_core::gpu::gsp_rpc::pack_unlock_registry(reg_cfg, &mut ws.tx_payload)
                    {
                        let queue = match (
                            session.dma.as_mut(),
                            session.cmdq_dma.as_ref(),
                            session.msgq_dma.as_ref(),
                        ) {
                            (Some(dma), Some(cmdq), Some(msgq)) => {
                                Some(GspQueueDma { dma, cmdq, msgq })
                            }
                            _ => None,
                        };
                        let mut host = GspPciHost {
                            pci: session.pci,
                            reg_save_area: [0; 8],
                            queue,
                        };
                        let _ = session.engine.rpc_call(
                            &mut host,
                            &mut ws.cmdq,
                            &mut ws.msgq,
                            &mut ws.scratch,
                            func::SET_REGISTRY,
                            &ws.tx_payload[..reg_len],
                            &mut ws.rx_payload,
                            0,
                        );
                    }
                }
            }
            Ok(())
        }
        res => {
            let stopped = !bootstrap_begun || (!invalidated && stop_gsp_engine(lease, family));
            let disabled = unsafe { bus_master.confirm_disabled_for_gen(pci, suspend_gen) };
            let mastering_disabled = disabled.is_ok()
                || (!bootstrap_begun && disabled == Err(crate::pci::ESTALE));
            let res = res.map(|_| ()).and(if level >= 9 { Err(-5) } else { Ok(()) });
            if stopped && mastering_disabled {
                if let Err(error) =
                    release_boot_dma(ws.as_mut(), &mut dma, wpr_dma, cmdq_dma, msgq_dma)
                {
                    dma.retire();
                    return res.and(Err(error));
                }
                return diagnostic_boot_result(res, !invalidated);
            }
            dma.retire();
            diagnostic_boot_result(res, false)
        }
    }
}

#[cfg(test)]
pub(crate) fn test_quarantine_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn mark_native_quarantine_for_test(gpu_id: u32) {
    NATIVE_DMA_QUARANTINE.record(gpu_id);
}

#[cfg(test)]
pub(crate) fn reset_native_quarantine_for_test() {
    NATIVE_DMA_QUARANTINE.reset_for_test();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for s in pool.sessions.iter_mut() {
        s.active.store(0, Ordering::Relaxed);
        s.session_gen = 0;
        s.gpu_id = 0;
        s.pci = ptr::null_mut();
        s.workspace = ptr::null_mut();
        s.dma = None;
        s.clear_dma_descriptors();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::gsp_rpc::{
        cmdq_head_reg, msgq_head_reg, pack_message, pack_message_620, unpack_message,
        unpack_message_620, AllocRootPayload, ContinuationSplitter, NVDM_TYPE_RM_RPC,
        NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
    };

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_retry_budget_rotates_across_sessions_and_keeps_failed_owners() {
        let mut sessions = [const { LiveGspSession::empty() }; 2];
        for (index, session) in sessions.iter_mut().enumerate() {
            session.active.store(1, Ordering::Relaxed);
            session.gpu_id = index as u32;
            for owner in [0, ACCESS_BITS_OWNER_SLOTS - 1] {
                session.access_bits_owners[owner] = (owner as u32 + 1, index as u32 + 1);
                session.access_bits_pending_free |= 1 << owner;
            }
        }

        let mut cursor = 0;
        for (index, (gpu, handle)) in [(0, 1), (0, 32), (1, 1), (1, 32), (0, 1)].into_iter().enumerate() {
            let mut calls = 0;
            let pending = retry_access_bits_frees(&mut sessions, &mut cursor, |session, client, actual| {
                assert_eq!((session.gpu_id, client, actual), (gpu, gpu + 1, handle));
                calls += 1;
                if index == 0 { nv_rs_core::rmapi::status::TIMEOUT } else { NvStatus::OK }
            });
            assert_eq!(calls, 1);
            assert_eq!(pending, index < 4);
        }
        assert!(sessions.iter().all(|session| session.access_bits_owners.iter().all(|&owner| owner == (0, 0))));
    }

    /// Pure mock BAR0 + sequencer host for unit-testing `GspRpcEngine` round-trips.
    struct MockGspHost {
        regs: [u32; 64],
    }

    impl MockGspHost {
        fn new() -> Self {
            Self { regs: [0; 64] }
        }

        fn idx(offset: u32) -> usize {
            ((offset >> 2) & 63) as usize
        }

        fn set_reg(&mut self, offset: u32, val: u32) {
            self.regs[Self::idx(offset)] = val;
        }
    }

    impl RegisterIo for MockGspHost {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(self.regs[Self::idx(offset)])
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs[Self::idx(offset)] = value;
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

    fn push_gsp_reply(
        host: &mut MockGspHost,
        msgq: &mut [u8],
        msgq_head: &mut u32,
        func_id: u32,
        start_seq: u32,
        status: u32,
        payload: &[u8],
    ) {
        let abi = gsp_abi();
        let max_body = match abi {
            GspAbiVersion::R620 => MSG_PAGE_BYTES - MSG_ELEM_HDR_620_NO_ENC,
            GspAbiVersion::R580 => GSP_PACKET_MAX_RPC_BYTES,
        };
        let mut split =
            ContinuationSplitter::new(func_id, payload, start_seq, 0, max_body).unwrap();
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let mut first = true;
        while let Some((mut hdr, chunk)) = split.next_chunk() {
            hdr.rpc_result = if first { status } else { 0 };
            hdr.rpc_result_private = 0;
            first = false;
            let (len, _) = match abi {
                GspAbiVersion::R620 => {
                    pack_message_620(&mut frame, NVDM_TYPE_RM_RPC, &hdr, chunk, false, None)
                        .unwrap()
                }
                GspAbiVersion::R580 => pack_message(&mut frame, hdr.sequence, &hdr, chunk).unwrap(),
            };
            *msgq_head =
                gsp_transport::write_ring_pages(msgq, GSP_RING_PAGES, *msgq_head, &frame[..len])
                    .unwrap();
            host.set_reg(msgq_head_reg(0).unwrap(), *msgq_head);
        }
    }

    #[test]
    fn native_boot_rejects_a_completed_suspend_resume_cycle() {
        use crate::pci::boot_dma_invalidated;

        let initial = 12;
        assert!(!boot_dma_invalidated(initial, initial, false));
        assert!(boot_dma_invalidated(initial, initial + 1, false));
        assert!(boot_dma_invalidated(initial, initial + 1, true));
        assert!(boot_dma_invalidated(initial, initial + 2, false));
    }

    #[test]
    fn diagnostic_boot_reports_quarantine_and_preserves_boot_error() {
        assert_eq!(diagnostic_boot_result(Ok(()), true), Ok(()));
        assert_eq!(diagnostic_boot_result(Ok(()), false), Err(-5));
        assert_eq!(diagnostic_boot_result(Err(-13), false), Err(-13));
    }

    #[test]
    fn retired_native_dma_keeps_its_context_until_abandonment_succeeds() {
        let slot = DmaRetirementSlot::new();
        let gpu_id = 7;
        let context = 42;
        slot.reserve(gpu_id)
            .unwrap()
            .abandon_or_retain(context, |dma| {
                assert_eq!(*dma, context);
                false
            });

        slot.retry(gpu_id + 1, |_| unreachable!());
        slot.retry(gpu_id, |dma| {
            assert_eq!(*dma, context);
            false
        });
        assert!(slot.reserve(gpu_id + 1).is_none());

        slot.retry(gpu_id, |dma| {
            assert_eq!(*dma, context);
            true
        });
        assert!(slot.reserve(gpu_id + 1).is_some());
    }

    #[test]
    fn gsp_rpc_engine_end_to_end_and_continuation_roundtrip() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 16);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        // 1. ALLOC_ROOT (0x02): pre-queue synthetic GSP reply at seq 0
        let root_reply = [0u8; ALLOC_ROOT_PAYLOAD_BYTES];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::ALLOC_ROOT,
            0,
            0,
            &root_reply,
        );
        let st = eng
            .alloc_root(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                4242,
                b"cuda",
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(host.regs[MockGspHost::idx(cmdq_head_reg(0).unwrap())], 1);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 1);

        // Verify TX frame in cmdq[0..MSG_PAGE_BYTES]
        let (tx_rpc, tx_body) = match gsp_abi() {
            GspAbiVersion::R620 => {
                let (_, rpc, body) = unpack_message_620(&cmdq[..MSG_PAGE_BYTES], false).unwrap();
                (rpc, body)
            }
            GspAbiVersion::R580 => {
                let (_, rpc, body) = unpack_message(&cmdq[..MSG_PAGE_BYTES]).unwrap();
                (rpc, body)
            }
        };
        assert_eq!(tx_rpc.function, func::ALLOC_ROOT);
        assert_eq!(
            AllocRootPayload::decode(tx_body).unwrap().client,
            0xc1d0_0001
        );

        // 2. MAP_MEMORY_DMA (0x0e): synthetic GSP assigns GPU VA 0x7f00_1000_0000
        let mut mdma = MapMemoryDmaPayload {
            client: 0xc1d0_0001,
            device: 0x0001_0001,
            dma: 0x0002_0001,
            memory: 0x0003_0001,
            offset: 0,
            length: 0x10000,
            flags: 0,
            dma_offset: 0,
        };
        let mut mdma_reply = [0u8; MAP_MEMORY_DMA_PAYLOAD_BYTES];
        let mut mdma_out = mdma;
        mdma_out.dma_offset = 0x0000_7f00_1000_0000;
        mdma_out.encode(&mut mdma_reply).unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::MAP_MEMORY_DMA,
            1,
            0,
            &mdma_reply,
        );
        let st = eng
            .map_memory_dma(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                &mut mdma,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(mdma.dma_offset, 0x0000_7f00_1000_0000);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 2);

        // 3. Multi-page CONTINUATION_RECORD (0x47) GSP_RM_CONTROL (0x4c) round-trip (6000B payload)
        let mut big_params = [0u8; 6000];
        for (i, b) in big_params.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(5);
        }
        let mut reply_params = big_params;
        reply_params[0] ^= 0xff;
        let hdr = RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x0002_0001,
            cmd: 0x2080_0102,
            status: 0,
            params_size: big_params.len() as u32,
        };
        let mut ctrl_reply = [0u8; RM_CONTROL_HEADER_BYTES + 6000];
        let total = hdr.encode(&reply_params, &mut ctrl_reply).unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            2,
            0,
            &ctrl_reply[..total],
        );
        let st = eng
            .rm_control(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                0x0002_0001,
                0x2080_0102,
                &mut big_params,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(big_params, reply_params);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 4. UNLOADING_GUEST_DRIVER v1 (0x2f)
        let unload_reply = [0u8; UNLOADING_GUEST_DRIVER_V1_BYTES];
        let unload_seq = eng.indices.next_seq;
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::UNLOADING_GUEST_DRIVER,
            unload_seq,
            0,
            &unload_reply,
        );
        let st = eng
            .unloading_guest_driver(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                false,
                false,
                0,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        let _ = NV_PGSP_MSGQ_TAIL_0;
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn gpu_nice_first_control_timeout_is_partial_unknown_and_channel_fw_timeout_stops() {
        use nv_rs_core::gpu_nice::{
            ChannelModeWriteResult, ComputePreemptMode, GfxPreemptMode, SchedSyncOutcome,
            TsgSchedulePolicy,
        };

        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let pol = TsgSchedulePolicy::default_normal();

        // 1. Reply timeout on SET_INTERLEAVE_LEVEL -> PartialUnknown + timed_out = true.
        let mut errs = [0u32; 4];
        let mut err_n = 0usize;
        let (outcome, preempt_outcome, timed_out) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            true,
            false,
            |c| {
                errs[err_n] = c;
                err_n += 1;
            },
        );
        assert_eq!(outcome, SchedSyncOutcome::PartialUnknown);
        assert_eq!(
            preempt_outcome,
            nv_rs_core::gpu_nice::PreemptSyncOutcome::Rejected
        );
        assert!(timed_out);
        assert_eq!(errs[0], 0x8000_0065);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 2. Confirmed firmware rejection on SET_INTERLEAVE_LEVEL -> UnchangedFailed + timed_out = false.
        let mut msgq_head = 0u32;
        let seq_rej = eng.indices.next_seq;
        let mut rej_reply = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            status: NvStatus::NOT_SUPPORTED.0,
            params_size: 4,
        }
        .encode(&[0u8; 4], &mut rej_reply)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            seq_rej,
            NvStatus::NOT_SUPPORTED.0,
            &rej_reply,
        );
        let (outcome_rej, _, timed_out_rej) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            false,
            false,
            |_| {},
        );
        assert_eq!(outcome_rej, SchedSyncOutcome::UnchangedFailed);
        assert!(!timed_out_rej);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 3. Firmware timeout status Ok(NvStatus(0x65)) on compute mode write -> Unknown + stops before gfx!
        let seq_ch = eng.indices.next_seq;
        let mut to_reply = [0u8; RM_CONTROL_HEADER_BYTES + 32];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x20,
            cmd: nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            status: 0x65,
            params_size: 32,
        }
        .encode(&[0u8; 32], &mut to_reply)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            seq_ch,
            0x65,
            &to_reply,
        );
        let tx_before = eng.indices.next_seq;
        let (gfx_res, compute_res, ch_timed_out) = apply_channel_preempt_mode_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x20,
            0x30,
            None,
            None,
            false,
            false,
            &pol,
            |_| {},
        );
        assert!(ch_timed_out);
        assert_eq!(gfx_res, None);
        assert_eq!(compute_res, Some(ChannelModeWriteResult::Unknown));
        // Only 1 RPC sent (CILP_SET), GFXP_SET was not sent after firmware timeout.
        assert_eq!(eng.indices.next_seq, tx_before + 1);
        let _ = (GfxPreemptMode::Wfi, ComputePreemptMode::Wfi);

        // 4. Pre-publication ring-full (0x1a) -> UnchangedFailed / Rejected (not PartialUnknown).
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        // Make ring appear full by setting cmdq_tail ahead of tx_head by 1 page.
        let full_tail = (eng.indices.tx_head + 1) % eng.indices.ring_pages;
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, full_tail);
        let (outcome_full, _, timed_out_full) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            false,
            false,
            |_| {},
        );
        assert_eq!(outcome_full, SchedSyncOutcome::UnchangedFailed);
        assert!(!timed_out_full);
        let (gfx_full, comp_full, _) = apply_channel_preempt_mode_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x20,
            0x30,
            None,
            None,
            false,
            false,
            &pol,
            |_| {},
        );
        assert_eq!(gfx_full, Some(ChannelModeWriteResult::Rejected));
        assert_eq!(comp_full, Some(ChannelModeWriteResult::Rejected));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 5. Post-publication reply-side INVALID_ARGUMENT (e.g. corrupt/out-of-range msgq frame
        // read after cmdq publish) must map to PartialUnknown / Unknown, NOT UnchangedFailed.
        msgq_head = (eng.indices.rx_tail + 1) % eng.indices.ring_pages;
        // Write elem_count = 0x1000 (> ring_pages) in the next msgq page so recv_rpc_620/recv_rpc
        // fails after command publication with INVALID_ARGUMENT or 0x2f.
        let bad_base = (eng.indices.rx_tail as usize) * MSG_PAGE_BYTES;
        msgq[bad_base + 4..bad_base + 8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        msgq[bad_base + 0x28..bad_base + 0x2c].copy_from_slice(&0x1000u32.to_le_bytes());
        host.set_reg(msgq_head_reg(0).unwrap(), msgq_head);
        let (outcome_rx, _, _) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            false,
            false,
            |_| {},
        );
        assert_eq!(outcome_rx, SchedSyncOutcome::PartialUnknown);
        let (gfx_rx, comp_rx, _) = apply_channel_preempt_mode_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x20,
            0x30,
            None,
            None,
            false,
            false,
            &pol,
            |_| {},
        );
        assert_eq!(gfx_rx, Some(ChannelModeWriteResult::Unknown));
        assert_eq!(comp_rx, Some(ChannelModeWriteResult::Unknown));
    }

    #[test]
    fn late_reply_from_timed_out_rpc_is_skipped_while_malformed_current_reply_fails() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        // 1. Call 1 (SET_INTERLEAVE_LEVEL, seq 0) times out with no reply yet.
        let mut p1 = [0u8; 4];
        let r1 = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            &mut p1,
        );
        assert_eq!(r1, Err((NvStatus(0x65), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // Firmware later posts Call 1's late reply (seq 0) followed by Call 2's reply (seq 1).
        let mut late_params = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            status: 0,
            params_size: 4,
        }
        .encode(&[0u8; 4], &mut late_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            0,
            0,
            &late_params,
        );
        let mut cur_params = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            status: 0,
            params_size: 8,
        }
        .encode(&1024u64.to_le_bytes(), &mut cur_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            1,
            0,
            &cur_params,
        );

        let mut p2 = [0u8; 8];
        let r2 = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p2,
        );
        assert_eq!(r2, Ok(NvStatus::OK));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 2. Call 3 (seq 2) times out, and its multi-page late reply (primary @ seq 2 +
        // CONTINUATION_RECORD @ seq 3) arrives before Call 4's valid reply (seq 3).
        let mut p3 = [0u8; 4];
        let r3 = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_PREEMPT,
            &mut p3,
        );
        assert_eq!(r3, Err((NvStatus(0x65), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let big_late = [0x5au8; 4500];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            2,
            0,
            &big_late,
        );
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            3,
            0,
            &cur_params,
        );
        let mut p4 = [0u8; 8];
        let r4 = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p4,
        );
        assert_eq!(r4, Ok(NvStatus::OK));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 3. A malformed reply / continuation belonging to the current request (wrong function
        // or wrong sequence with no prior timeout) must still be rejected with 0x25.
        let bad_seq = eng.indices.next_seq;
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::ALLOC_ROOT,
            bad_seq,
            0,
            &[0u8; ALLOC_ROOT_PAYLOAD_BYTES],
        );
        let mut p5 = [0u8; 8];
        let r5 = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p5,
        );
        assert_eq!(r5, Err((NvStatus(0x25), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 4. Multi-packet current reply: primary matches, malformed continuation (wrong func) fails.
        let seq6 = eng.indices.next_seq;
        let big_hdr = RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: 0x2080_0102,
            status: 0,
            params_size: 4500,
        };
        let mut big_reply = [0u8; RM_CONTROL_HEADER_BYTES + 4500];
        let _ = big_hdr.encode(&[0x11u8; 4500], &mut big_reply).unwrap();
        // Push only primary packet at seq6, then wrong-function packet at seq6 + 1.
        let chunk_len = GSP_PACKET_MAX_RPC_BYTES - RPC_HEADER_BYTES;
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let mut first_hdr = nv_rs_core::gpu::gsp_rpc::RpcHeader::request(
            func::GSP_RM_CONTROL,
            chunk_len as u32,
            seq6,
            0,
        );
        first_hdr.rpc_result = 0;
        first_hdr.rpc_result_private = 0;
        let (flen, _) = match gsp_abi() {
            GspAbiVersion::R620 => pack_message_620(
                &mut frame,
                NVDM_TYPE_RM_RPC,
                &first_hdr,
                &big_reply[..chunk_len],
                false,
                None,
            )
            .unwrap(),
            GspAbiVersion::R580 => {
                pack_message(&mut frame, seq6, &first_hdr, &big_reply[..chunk_len]).unwrap()
            }
        };
        msgq_head =
            gsp_transport::write_ring_pages(&mut msgq, GSP_RING_PAGES, msgq_head, &frame[..flen])
                .unwrap();
        host.set_reg(msgq_head_reg(0).unwrap(), msgq_head);
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            seq6 + 1,
            0,
            &cur_params,
        );
        let mut p6 = [0u8; 4500];
        let r6 = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            0x2080_0102,
            &mut p6,
        );
        assert_eq!(r6, Err((NvStatus(0x25), true)));
    }

    #[test]
    fn late_reply_evicted_from_stale_ring_is_skipped_by_older_sequence() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        // 9 consecutive timeouts (seq 0..=8) evict seq 0 from the 8-slot stale_requests ring.
        for _ in 0..9 {
            let mut p = [0u8; 4];
            let r = eng.rm_control_staged(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                0x10,
                nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
                &mut p,
            );
            assert_eq!(r, Err((NvStatus(0x65), true)));
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        }

        let mut late_params = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            status: 0,
            params_size: 4,
        }
        .encode(&[0u8; 4], &mut late_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            0,
            0,
            &late_params,
        );

        let mut cur_params = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            status: 0,
            params_size: 8,
        }
        .encode(&1024u64.to_le_bytes(), &mut cur_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            9,
            0,
            &cur_params,
        );

        let mut p_cur = [0u8; 8];
        let r_cur = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p_cur,
        );
        assert_eq!(r_cur, Ok(NvStatus::OK));
    }

    #[test]
    fn awaiting_continuation_survives_eight_subsequent_timeouts() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        // Request 0 expects 64 bytes, receives only a 32-byte primary reply (so it times out
        // awaiting CONTINUATION_RECORD at seq 1).
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            0,
            0,
            &[0x11u8; 32],
        );
        let r0 = eng.rpc_call_with_abi_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &[0u8; 16],
            &mut rx_buf,
            64,
            gsp_abi(),
        );
        assert_eq!(r0, Err((NvStatus(0x65), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 8 later timeouts with no non-continuation replies must not drop seq 0's pending
        // continuation expectation (seq 1).
        for _ in 0..8 {
            let r = eng.rpc_call_with_abi_staged(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                func::GSP_RM_CONTROL,
                &[0u8; 16],
                &mut rx_buf,
                16,
                gsp_abi(),
            );
            assert_eq!(r, Err((NvStatus(0x65), true)));
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        }

        // Now late CONTINUATION_RECORD (seq 1) arrives ahead of request 9's real reply (seq 9).
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::CONTINUATION_RECORD,
            1,
            0,
            &[0x22u8; 32],
        );
        let expected_reply = [0x99u8; 16];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            9,
            0,
            &expected_reply,
        );
        let r9 = eng.rpc_call_with_abi_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &[0u8; 16],
            &mut rx_buf,
            16,
            gsp_abi(),
        );
        assert_eq!(r9, Ok((NvStatus::OK, 16)));
        assert_eq!(&rx_buf[..16], &expected_reply);
    }

    #[test]
    fn legacy_object_table_removes_descendant_tsg_and_subdevice_on_parent_free() {
        let mut tbl = LegacyObjectTable::<32>::new();
        let client_a = 0xc1d0_0001;
        let client_b = 0xc1d0_0002;

        // Client A: device 0x8001 -> subdevice 0x2080, TSG 0xa001 -> channel 0xc501 -> GR 0xc5c1.
        tbl.record(client_a, client_a, 0x8001, 0x0080);
        tbl.record(client_a, 0x8001, 0x2080, 0x2080);
        tbl.record(client_a, 0x8001, 0xa001, 0xa06c);
        tbl.record(client_a, 0xa001, 0xc501, 0xc56f);
        tbl.record(client_a, 0xc501, 0xc5c1, 0xc5c0);

        // Client A sibling device 0x8002 -> TSG 0xa002; Client B same handle 0x2080.
        tbl.record(client_a, client_a, 0x8002, 0x0080);
        tbl.record(client_a, 0x8002, 0xa002, 0xa06c);
        tbl.record(client_b, client_b, 0x8001, 0x0080);
        tbl.record(client_b, 0x8001, 0x2080, 0x2080);

        let mut removed = [0u32; 8];
        let mut n = 0usize;
        tbl.remove_subtree(client_a, 0x8001, |obj, _| {
            removed[n] = obj;
            n += 1;
        });
        assert_eq!(n, 5);
        for expected in [0x8001, 0x2080, 0xa001, 0xc501, 0xc5c1] {
            assert!(removed[..n].contains(&expected));
        }

        // Sibling device's TSG and Client B's subdevice remain tracked.
        let mut sib_removed = [0u32; 4];
        let mut sn = 0usize;
        tbl.remove_subtree(client_a, 0x8002, |obj, _| {
            sib_removed[sn] = obj;
            sn += 1;
        });
        assert_eq!(&sib_removed[..sn], &[0x8002, 0xa002]);

        let mut b_removed = [0u32; 4];
        let mut bn = 0usize;
        tbl.remove_subtree(client_b, 0x2080, |obj, _| {
            b_removed[bn] = obj;
            bn += 1;
        });
        assert_eq!(&b_removed[..bn], &[0x2080]);
    }

    #[test]
    fn evicted_multipart_late_reply_and_continuations_are_discarded() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        // 9 consecutive timeouts (seq 0..=8) evict seq 0 from the 8-slot stale_requests ring.
        for _ in 0..9 {
            let mut p = [0u8; 4];
            let r = eng.rm_control_staged(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                0x10,
                nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
                &mut p,
            );
            assert_eq!(r, Err((NvStatus(0x65), true)));
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        }

        // Request 0's late reply arrives as a 2-packet multipart reply (primary @ seq 0 +
        // CONTINUATION_RECORD @ seq 1), followed by Request 9's valid reply @ seq 9.
        let big_late = [0x5au8; 4500];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            0,
            0,
            &big_late,
        );
        let mut cur_params = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            status: 0,
            params_size: 8,
        }
        .encode(&1024u64.to_le_bytes(), &mut cur_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            9,
            0,
            &cur_params,
        );

        let mut p_cur = [0u8; 8];
        let r_cur = eng.rm_control_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p_cur,
        );
        assert_eq!(r_cur, Ok(NvStatus::OK));
        assert_eq!(u64::from_le_bytes(p_cur), 1024);
    }

    #[test]
    fn legacy_object_table_capacity_and_for_each_subtree() {
        let mut tbl = LegacyObjectTable::<4>::new();
        let client = 0xc1d0_0010;
        assert!(tbl.has_slot_for(client, 0x8001));
        assert!(tbl.record(client, client, 0x8001, 0x0080));
        assert!(tbl.record(client, 0x8001, 0xa001, 0xa06c));
        assert!(tbl.record(client, 0xa001, 0xc501, 0xc56f));
        assert!(tbl.record(client, 0xc501, 0xc5c1, 0xc5c0));
        // Table is now full: new object has no slot, existing object update still allowed.
        assert!(!tbl.has_slot_for(client, 0x9999));
        assert!(!tbl.record(client, 0x8001, 0x9999, 0xa06c));
        assert!(tbl.has_slot_for(client, 0xa001));
        assert!(tbl.record(client, 0x8001, 0xa001, 0xa06c));

        // Non-destructive subtree traversal visits all 4 objects while keeping them live.
        let mut visited = [0u32; 4];
        let mut vn = 0usize;
        tbl.for_each_subtree(client, 0x8001, |obj, _| {
            visited[vn] = obj;
            vn += 1;
        });
        assert_eq!(vn, 4);
        for expected in [0x8001, 0xa001, 0xc501, 0xc5c1] {
            assert!(visited[..vn].contains(&expected));
        }

        // Leaf removal frees one slot without touching ancestors.
        let mut leaf_removed = [0u32; 4];
        let mut ln = 0usize;
        tbl.remove_subtree(client, 0xc5c1, |obj, _| {
            leaf_removed[ln] = obj;
            ln += 1;
        });
        assert_eq!(&leaf_removed[..ln], &[0xc5c1]);
        assert!(tbl.has_slot_for(client, 0x9999));
    }

    #[test]
    fn rm_free_staged_distinguishes_unpublished_vs_published_timeout() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];

        // Ring full -> pre-publication failure (published == false).
        let full_tail = (eng.indices.tx_head + 1) % eng.indices.ring_pages;
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, full_tail);
        let res_unpub = eng.rm_free_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x8001,
        );
        assert_eq!(res_unpub, Err((NvStatus(0x1a), false)));

        // Ring open, no reply -> post-publication timeout (published == true, 0x65).
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        let res_pub_to = eng.rm_free_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x8001,
        );
        assert_eq!(res_pub_to, Err((NvStatus(0x65), true)));
    }

    #[test]
    fn dma_quarantine_set_tracks_gpu_zero_and_fails_closed_on_overflow() {
        let set = DmaQuarantineSet::new();
        assert!(!set.is_quarantined(0));
        assert!(!set.is_quarantined(0x100));

        set.record(0);
        set.record(0); // duplicate must not consume a second slot
        assert!(set.is_quarantined(0));
        assert!(!set.is_quarantined(1));

        for i in 1..MAX_QUARANTINED_GPUS as u32 {
            set.record(i);
            assert!(set.is_quarantined(i));
        }
        // Full without overflow: untracked GPU is still clean.
        assert!(!set.is_quarantined(0xdead_beef));

        // Recording a (MAX_QUARANTINED_GPUS + 1)-th distinct GPU latches fail-closed overflow.
        set.record(0x1234_5678);
        assert!(set.is_quarantined(0x1234_5678));
        assert!(set.is_quarantined(0xdead_beef));
    }

    #[test]
    fn native_teardown_failure_records_permanent_quarantine_and_reports_error() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::reset_slots_for_test();

        let gpu_a = 0x0001_0203u32;
        let gpu_b = 0x0001_0204u32;
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[0].active.store(1, Ordering::Relaxed);
            pool.sessions[0].gpu_id = gpu_a;
            pool.sessions[0].pci = ptr::null_mut(); // forces Falcon reset to fail
            pool.sessions[0].family = ArchFamily::Turing;
        }
        assert!(has_session_for(gpu_a));
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_a), PM_QUARANTINE_NONE);

        // Suspend cleanup must report failure (-EIO) and record permanent quarantine for gpu_a.
        assert_eq!(nv_rs_gpu_pm_suspend_cleanup(gpu_a, false), -5);
        assert!(!has_session_for(gpu_a));
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(gpu_a),
            PM_QUARANTINE_PERMANENT
        );
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(gpu_a), -5);

        // Unaffected GPU stays clean.
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_b), PM_QUARANTINE_NONE);
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(gpu_b), 0);
        assert_eq!(nv_rs_gpu_pm_suspend_cleanup(gpu_b, false), 0);

        reset_native_quarantine_for_test();
    }

    #[test]
    fn skipped_suspend_teardown_invalidates_native_session_and_quarantines_only_active_gpu() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::reset_slots_for_test();

        let idle_gpu = 0x0002_0001u32;
        let active_gpu = 0x0002_0002u32;

        // Lost-GPU suspend on an idle GPU with no GSP session must not falsely quarantine it.
        nv_rs_gpu_pm_mark_suspend_teardown_skipped(idle_gpu);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(idle_gpu), PM_QUARANTINE_NONE);

        // Active native session with skipped teardown must be invalidated and quarantined.
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[0].active.store(1, Ordering::Relaxed);
            pool.sessions[0].gpu_id = active_gpu;
            pool.sessions[0].pci = ptr::null_mut();
            pool.sessions[0].family = ArchFamily::Ampere;
        }
        assert!(has_session_for(active_gpu));

        nv_rs_gpu_pm_mark_suspend_teardown_skipped(active_gpu);
        assert!(!has_session_for(active_gpu));
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(active_gpu),
            PM_QUARANTINE_PERMANENT
        );
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(active_gpu), -5);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(idle_gpu), PM_QUARANTINE_NONE);

        reset_native_quarantine_for_test();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn ga102_r620_route_distinguishes_diagnostic_and_runtime_levels() {
        for level in 1..=8 {
            assert_eq!(
                ga102_r620_route(GspFirmwareChipFamily::Ga10x, GspAbiVersion::R620, level),
                Ga102R620Route::Diagnostic
            );
        }
        assert_eq!(
            ga102_r620_route(GspFirmwareChipFamily::Ga10x, GspAbiVersion::R620, 9),
            Ga102R620Route::RejectRuntime
        );
        assert_eq!(
            ga102_r620_route(GspFirmwareChipFamily::Ga10x, GspAbiVersion::R620, 10),
            Ga102R620Route::RejectRuntime
        );
        assert_eq!(
            ga102_r620_route(GspFirmwareChipFamily::Ga10x, GspAbiVersion::R580, 8),
            Ga102R620Route::Native
        );
        assert_eq!(
            ga102_r620_route(GspFirmwareChipFamily::Ga10x, GspAbiVersion::R580, 9),
            Ga102R620Route::Native
        );
        assert_eq!(
            ga102_r620_route(GspFirmwareChipFamily::Tu10x, GspAbiVersion::R620, 8),
            Ga102R620Route::Native
        );
        assert_eq!(
            ga102_r620_route(GspFirmwareChipFamily::Ad10x, GspAbiVersion::R620, 8),
            Ga102R620Route::Native
        );
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn quarantined_gpu_blocks_subsequent_open_for_ga10x_r620() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        let gpu_id = 0x0003_0001u32;

        // Clean GPU at diagnostic level invokes the GA10x/R620 diagnostic callback.
        let mut called = false;
        let clean_res = check_quarantine_and_dispatch_ga102_r620(
            gpu_id,
            GspFirmwareChipFamily::Ga10x,
            GspAbiVersion::R620,
            8,
            || {
                called = true;
                Ok(())
            },
        );
        assert_eq!(clean_res, OpenPrecheck::Done(Ok(())));
        assert!(called);

        // Quarantined GPU at the same diagnostic level returns -EBUSY without calling it.
        mark_native_quarantine_for_test(gpu_id);
        let mut quarantined_called = false;
        let blocked_res = check_quarantine_and_dispatch_ga102_r620(
            gpu_id,
            GspFirmwareChipFamily::Ga10x,
            GspAbiVersion::R620,
            8,
            || {
                quarantined_called = true;
                Ok(())
            },
        );
        assert_eq!(blocked_res, OpenPrecheck::Done(Err(-16)));
        assert!(!quarantined_called);

        reset_native_quarantine_for_test();
    }
}
