//! RM-side `nvUvmInterface*` dispatch state machine for stock `nvidia-uvm.ko` (580.178.04).
//!
//! Implements the exact lifecycle, ref-counting, error codes, and C-ABI struct filling of
//! `/usr/src/nvidia-srv-580.178.04/nvidia/nv_uvm_interface.c` across all supported NVIDIA
//! architectures (Maxwell through Blackwell).

use super::device::{ARCH_VOLTA, ARCH_VOLTA2};
use super::va_space::GpuProperties;
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::gv11b_gr::{GV11B_GPC_COUNT, GV11B_TPC_PER_GPC};
use crate::gpu::multi_gpu::PeerLink;
use crate::rmapi::gpu::{gv100_ce_caps, CeState, GpuFacts};
use crate::rmapi::{memory::heapsort_by_key, status};
use crate::uvm::interface_abi::{
    arch_uvm_classes_for_chip, ce_cap_bits, UvmGpuAccessCntrConfig, UvmGpuAccessCntrInfo,
    UvmGpuAddressSpaceInfo, UvmGpuAllocInfo, UvmGpuCaps, UvmGpuChannelAllocParams,
    UvmGpuClientInfo, UvmGpuConfComputeCaps, UvmGpuCopyEngineCaps, UvmGpuCopyEnginesCaps,
    UvmGpuEccInfo, UvmGpuFbInfo, UvmGpuInfo, UvmGpuNvlinkInfo, UvmGpuP2PCapsParams,
    UvmGpuPagingChannelAllocParams, UvmGpuTsgAllocParams, UvmLinkType, UvmPlatformInfo,
    UVM_GPU_NAME_LENGTH,
};
use core::num::NonZeroU64;
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};
use nv_rs_abi::NvStatus;

pub const NV_ERR_IN_USE: NvStatus = NvStatus(0x17);
pub const NV_ERR_GPU_UUID_NOT_FOUND: NvStatus = NvStatus(0x12);
pub const NV_ERR_INVALID_OBJECT_HANDLE: NvStatus = NvStatus(0x33);
pub const NV_ERR_INSUFFICIENT_RESOURCES: NvStatus = NvStatus(0x1a);
pub const NV_ERR_NOT_SUPPORTED: NvStatus = NvStatus(0x56);

pub const MAX_UVM_GPUS: usize = 16;
pub const MAX_UVM_SESSIONS: usize = 32;
pub const MAX_UVM_SESSION_COMPLETIONS: usize = 32;
pub const MAX_UVM_DEVICES: usize = 64;
pub const MAX_UVM_ADDRESS_SPACES: usize = 64;
pub const MAX_UVM_P2P_OBJECTS: usize = 64;
pub const MAX_UVM_TSGS: usize = 128;
pub const MAX_UVM_CHANNELS: usize = 256;
pub const UVM_HW_PDE0_WINDOW_BASE: u64 = 0x1_0000_0000;
pub const UVM_HW_PDE0_WINDOW_END: u64 = 0x1_2000_0000;
pub const MAX_UVM_PAGING_CHANNELS: usize = 32;
pub const MAX_UVM_ALLOCS: usize = 1024;
const SYSMEM_RETIRE_ATTEMPTS_PER_PASS: usize = 2;
pub const MAX_UVM_ACCESS_CNTRS: usize = 32;
pub const MAX_UVM_ACCESS_BITS_BUFS: usize = 32;
pub const UVM_ACCESS_BITS_WORDS: usize = 64;
pub const UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE: u32 = 0;
pub const UVM_ACCESS_BITS_DUMP_MODE_DIFF: u32 = 1;
pub const UVM_ACCESS_BITS_DUMP_MODE_CURRENT: u32 = 2;
pub const MAX_UVM_DUPED_HANDLES: usize = 2048;
pub const MAX_UVM_RETAINED_CHANNELS: usize = 512;
pub const MAX_UVM_FAULT_INFOS: usize = 32;
pub const MAX_UVM_CSL_CONTEXTS: usize = 32;
/// PMA frame size: `UVM_CHUNK_SIZE_MAX` (2 MiB, `uvm_pmm_gpu.h:90`), the only size the stock
/// root-chunk path sends (`uvm_pmm_gpu.c:2009`, `:2099`).
pub const PMA_CHUNK: u64 = 0x20_0000;

/// Static hardware description of a GPU exposed to `nvidia-uvm.ko`.
#[derive(Clone, Copy, Debug)]
pub struct UvmGpuDescriptor {
    pub uuid: [u8; 16],
    pub name: [u8; UVM_GPU_NAME_LENGTH],
    pub family: ArchFamily,
    pub gpu_arch: u32,
    pub gpu_implementation: u32,
    pub gpc_count: u32,
    pub max_gpc_count: u32,
    pub tpc_count: u32,
    pub max_tpc_per_gpc_count: u32,
    pub fb_size_bytes: u64,
    pub reserved_fb_bytes: u64,
    pub ecc_enabled: bool,
    pub nvlink_recovery_enabled: bool,
    pub numa_enabled: bool,
    pub numa_node_id: u32,
    pub pci_dev_cookie: usize,
    pub dma_addressable_start: u64,
    pub dma_addressable_limit: u64,
    pub bar0_vaddr: usize,
    pub fault_ring_cpu: usize,
    pub fault_ring_size: u32,
    pub gpu_id: u32,
}

static ECC_ERROR_ZERO: u8 = 0;

const fn copy_gpu_name(src: &[u8]) -> [u8; UVM_GPU_NAME_LENGTH] {
    let mut name = [0u8; UVM_GPU_NAME_LENGTH];
    let mut i = 0;
    while i < src.len() && i < UVM_GPU_NAME_LENGTH - 1 {
        name[i] = src[i];
        i += 1;
    }
    name
}

impl UvmGpuDescriptor {
    /// Helper for Tesla V100-SXM2-32GB (GV100).
    pub const fn tesla_v100_32gb(uuid: [u8; 16]) -> Self {
        Self::tesla_v100(uuid, 0x1db5 << 16, 32 * 1024 * 1024 * 1024)
    }

    /// Helper for any GV100 Tesla V100 SKU (16 GiB or 32 GiB, SXM2/PCIe/SXM3).
    pub const fn tesla_v100(uuid: [u8; 16], pci_device_id: u32, fb_size_bytes: u64) -> Self {
        // Keep every branch 20 bytes (NUL-padded) so LLVM constant-folds the copy length
        // and never emits memcpy/memset calls in the kernel staticlib.
        let src: &[u8; 20] = match pci_device_id >> 16 {
            0x1d81 => b"NVIDIA TITAN V\0\0\0\0\0\0",
            0x1db1 => b"Tesla V100-SXM2-16GB",
            0x1db4 => b"Tesla V100-PCIE-16GB",
            0x1db5 => b"Tesla V100-SXM2-32GB",
            0x1db6 => b"Tesla V100-PCIE-32GB",
            0x1db8 => b"Tesla V100-SXM3-32GB",
            0x1dba => b"Quadro GV100\0\0\0\0\0\0\0\0",
            _ if fb_size_bytes <= 16 * 1024 * 1024 * 1024 => b"Tesla V100-SXM2-16GB",
            _ => b"Tesla V100-SXM2-32GB",
        };
        let name = copy_gpu_name(src);
        let fb_size = if fb_size_bytes > 0 {
            fb_size_bytes
        } else {
            32 * 1024 * 1024 * 1024
        };
        let reserved_fb_bytes = if fb_size / 8 < 256 * 1024 * 1024 {
            fb_size / 8
        } else {
            256 * 1024 * 1024
        };
        Self {
            uuid,
            name,
            family: ArchFamily::Volta,
            gpu_arch: ARCH_VOLTA,
            gpu_implementation: 0x0,
            gpc_count: 6,
            max_gpc_count: 6,
            tpc_count: 40,
            max_tpc_per_gpc_count: 7,
            fb_size_bytes: fb_size,
            reserved_fb_bytes,
            ecc_enabled: true,
            nvlink_recovery_enabled: false,
            numa_enabled: false,
            numa_node_id: 0,
            pci_dev_cookie: 0,
            dma_addressable_start: 0,
            dma_addressable_limit: (1u64 << 47) - 1,
            bar0_vaddr: 0,
            fault_ring_cpu: 0,
            fault_ring_size: 0,
            gpu_id: 0,
        }
    }

    /// Helper for the Tegra194 Jetson AGX Xavier integrated GPU (`GV11B`, architecture
    /// `0x150`, implementation `0xb`): unified system memory only (`fb_size_bytes == 0`,
    /// `PDB_PROP_GPU_ZERO_FB`), a streaming DMA limit from
    /// [`GpuProperties::dma_bits_for_arch`], no NVLink, and the `gv11b_gr` GPC/TPC count.
    pub const fn gv11b(uuid: [u8; 16]) -> Self {
        let dma_bits = GpuProperties::dma_bits_for_arch(ARCH_VOLTA2);
        Self {
            uuid,
            name: copy_gpu_name(b"NVIDIA Jetson AGX Xavier (GV11B)"),
            family: ArchFamily::Volta,
            gpu_arch: ARCH_VOLTA2,
            gpu_implementation: 0xb,
            gpc_count: GV11B_GPC_COUNT,
            max_gpc_count: GV11B_GPC_COUNT,
            tpc_count: GV11B_GPC_COUNT * GV11B_TPC_PER_GPC,
            max_tpc_per_gpc_count: GV11B_TPC_PER_GPC,
            fb_size_bytes: 0,
            reserved_fb_bytes: 0,
            ecc_enabled: false,
            nvlink_recovery_enabled: false,
            numa_enabled: false,
            numa_node_id: 0,
            pci_dev_cookie: 0,
            dma_addressable_start: 0,
            dma_addressable_limit: (1u64 << dma_bits) - 1,
            bar0_vaddr: 0,
            fault_ring_cpu: 0,
            fault_ring_size: 0,
            gpu_id: 0,
        }
    }

    /// Whether this is an integrated GPU without vidmem (`PDB_PROP_GPU_ZERO_FB`).
    pub const fn is_zero_fb(&self) -> bool {
        self.fb_size_bytes == 0
    }
}

/// Mirrors `UvmGpuPlatformInfo` from `nv_uvm_interface.h:54-61`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuPlatformInfo {
    pub pci_dev_cookie: usize,
    pub dma_addressable_start: u64,
    pub dma_addressable_limit: u64,
}

#[derive(Clone, Copy, Default)]
pub struct PmaRange {
    start: u64,
    end: u64,
    page_size: u64,
    next: usize,
}

pub trait PmaStorage {
    fn entries(&self) -> &[PmaRange];
    fn entries_mut(&mut self) -> &mut [PmaRange];
    fn free_batch(&self) -> &[u64];
    fn free_batch_mut(&mut self) -> &mut [u64];
    fn grow_to(&mut self, len: usize) -> bool;
    fn clear(&mut self);
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
#[derive(Default)]
struct TestPmaStorage {
    entries: std::vec::Vec<PmaRange>,
    free_batch: std::vec::Vec<u64>,
}

#[cfg(test)]
impl PmaStorage for TestPmaStorage {
    fn entries(&self) -> &[PmaRange] {
        &self.entries
    }

    fn entries_mut(&mut self) -> &mut [PmaRange] {
        &mut self.entries
    }

    fn free_batch(&self) -> &[u64] {
        &self.free_batch
    }

    fn free_batch_mut(&mut self) -> &mut [u64] {
        &mut self.free_batch
    }

    fn grow_to(&mut self, len: usize) -> bool {
        if len > self.entries.len() {
            let additional = len - self.entries.len();
            if self.entries.try_reserve(additional).is_err()
                || self.free_batch.try_reserve(additional).is_err()
            {
                return false;
            }
            self.entries.resize(len, PmaRange::default());
            self.free_batch.resize(len, 0);
        }
        true
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.free_batch.clear();
    }
}

#[derive(Clone, Copy)]
struct PmaSearchSpan {
    start: u64,
    end: u64,
    prev: usize,
    fb_next: usize,
}

impl PmaSearchSpan {
    fn new(start: u64, end: u64) -> Self {
        Self {
            start,
            end,
            prev: 0,
            fb_next: 0,
        }
    }
}

struct PmaRanges<S> {
    storage: S,
    heads: [usize; MAX_UVM_GPUS],
    vacant: usize,
    live_pages: usize,
    #[cfg(test)]
    range_reads: core::cell::Cell<usize>,
}

impl<S: PmaStorage> PmaRanges<S> {
    const fn new(storage: S) -> Self {
        Self {
            storage,
            heads: [0; MAX_UVM_GPUS],
            vacant: 0,
            live_pages: 0,
            #[cfg(test)]
            range_reads: core::cell::Cell::new(0),
        }
    }

    fn entry(&self, slot: usize) -> PmaRange {
        #[cfg(test)]
        self.range_reads.set(self.range_reads.get() + 1);
        self.storage.entries()[slot - 1]
    }

    fn entry_mut(&mut self, slot: usize) -> &mut PmaRange {
        &mut self.storage.entries_mut()[slot - 1]
    }

    fn link(&mut self, gpu: usize, prev: usize) -> &mut usize {
        if prev == 0 {
            &mut self.heads[gpu]
        } else {
            &mut self.entry_mut(prev).next
        }
    }

    fn first_ending_after(&self, gpu: usize, prev: &mut usize, start: u64) -> usize {
        let mut slot = if *prev == 0 {
            self.heads[gpu]
        } else {
            self.entry(*prev).next
        };
        while slot != 0 {
            let range = self.entry(slot);
            if range.end > start {
                break;
            }
            *prev = slot;
            slot = range.next;
        }
        slot
    }

    fn next_pma_run(
        &self,
        gpu_index: usize,
        bounds: &mut [PmaSearchSpan; 2],
        fb_extents: &[(u64, u64)],
        page_size: u64,
        pages: usize,
    ) -> Option<(u64, usize, usize)> {
        for span in bounds {
            while span.start < span.end {
                let Some(start) = span.start.checked_next_multiple_of(page_size) else {
                    break;
                };
                let Some(first_end) = start.checked_add(page_size).filter(|&end| end <= span.end)
                else {
                    break;
                };
                let mut count = pages.min(((span.end - start) / page_size) as usize);
                let mut conflict_end = start;
                let next_pma = self.first_ending_after(gpu_index, &mut span.prev, start);
                let pma_extent = (next_pma != 0).then(|| {
                    let range = self.entry(next_pma);
                    (range.start, range.end)
                });
                while fb_extents
                    .get(span.fb_next)
                    .is_some_and(|&(_, end)| end <= start)
                {
                    span.fb_next += 1;
                }
                let fb_extent = fb_extents.get(span.fb_next).copied();
                for (begin, end) in fb_extent.into_iter().chain(pma_extent) {
                    if begin < first_end {
                        conflict_end = conflict_end.max(end);
                    } else {
                        count = count.min(((begin - start) / page_size) as usize);
                    }
                }
                if conflict_end == start {
                    span.start = start + count as u64 * page_size;
                    return Some((start, count, span.prev));
                }
                span.start = conflict_end;
            }
            span.start = span.end;
        }
        None
    }

    fn extents(&self, gpu: usize) -> impl Iterator<Item = (u64, u64)> + '_ {
        let mut slot = self.heads[gpu];
        core::iter::from_fn(move || {
            if slot == 0 {
                return None;
            }
            let range = self.entry(slot);
            slot = range.next;
            Some((range.start, range.end))
        })
    }

    fn reserve_split_slots(&mut self, pages: usize) -> bool {
        let Some(required) = self.live_pages.checked_add(pages) else {
            return false;
        };
        let old_len = self.storage.entries().len();
        if !self.storage.grow_to(required) {
            return false;
        }
        for slot in old_len + 1..=required {
            self.entry_mut(slot).next = self.vacant;
            self.vacant = slot;
        }
        true
    }

    fn insert_after(&mut self, gpu: usize, prev: usize, mut range: PmaRange) {
        let slot = self.vacant;
        self.vacant = self.entry(slot).next;
        range.next = *self.link(gpu, prev);
        *self.entry_mut(slot) = range;
        *self.link(gpu, prev) = slot;
    }

    fn allocate_run(&mut self, gpu: usize, prev: usize, start: u64, end: u64, page_size: u64) {
        if prev != 0 && self.entry(prev).end == start && self.entry(prev).page_size == page_size {
            self.entry_mut(prev).end = end;
        } else {
            self.insert_after(
                gpu,
                prev,
                PmaRange {
                    start,
                    end,
                    page_size,
                    next: 0,
                },
            );
        }
        self.live_pages += ((end - start) / page_size) as usize;
    }

    fn free_pages(&mut self, gpu: usize, pages: &[u64], page_size: u64) {
        if self.live_pages == 0 {
            return;
        }
        let capacity = self.storage.free_batch().len();
        for batch in pages.chunks(capacity) {
            let ordered = &mut self.storage.free_batch_mut()[..batch.len()];
            for (dst, &src) in ordered.iter_mut().zip(batch) {
                *dst = src;
            }
            if !ordered.is_sorted() {
                heapsort_by_key(ordered, |&page| page);
            }

            let mut prev = 0;
            for index in 0..batch.len() {
                let start = self.storage.free_batch()[index];
                self.free_page(gpu, &mut prev, start, page_size);
            }
        }
        if self.live_pages == 0 {
            self.clear();
        }
    }

    fn free_page(&mut self, gpu: usize, prev: &mut usize, start: u64, page_size: u64) {
        if start & (page_size - 1) != 0 {
            return;
        }
        let slot = self.first_ending_after(gpu, prev, start);
        if slot == 0 {
            return;
        }
        let range = self.entry(slot);
        if range.start > start || range.page_size != page_size {
            return;
        }
        let end = start + page_size;
        match (start == range.start, end == range.end) {
            (true, true) => {
                *self.link(gpu, *prev) = range.next;
                self.entry_mut(slot).next = self.vacant;
                self.vacant = slot;
            }
            (true, false) => self.entry_mut(slot).start = end,
            (false, _) => {
                self.entry_mut(slot).end = start;
                if end != range.end {
                    self.insert_after(
                        gpu,
                        slot,
                        PmaRange {
                            start: end,
                            ..range
                        },
                    );
                }
                *prev = slot;
            }
        }
        self.live_pages -= 1;
    }

    fn clear(&mut self) {
        self.storage.clear();
        for head in &mut self.heads {
            *head = core::hint::black_box(0);
        }
        self.vacant = 0;
        self.live_pages = 0;
    }
}

#[derive(Clone, Copy)]
struct RegisteredGpu {
    desc: UvmGpuDescriptor,
    refcount: u32,
    pma_floor: u64,
    pma_next_phys: u64,
    /// End of the PMA frame window (`set_gpu_pma_window`): `pma_alloc_pages` hands out no frame
    /// at or past it. `u64::MAX`: the frame buffer bounds it; 0: no window, every frame refused.
    pma_limit: u64,
}

impl RegisteredGpu {
    fn raise_pma_floor(&mut self, base: u64) {
        self.pma_floor = self.pma_floor.max(base);
        self.pma_next_phys = self.pma_next_phys.max(self.pma_floor);
    }
}

#[derive(Clone, Copy)]
struct SessionSlot {
    handle: u64,
    state: SessionState,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionState {
    Active,
    Retiring { acknowledge: bool },
}

struct SessionCompletions {
    handles: [u64; MAX_UVM_SESSION_COMPLETIONS],
    len: usize,
}

impl SessionCompletions {
    const fn new() -> Self {
        Self {
            handles: [0; MAX_UVM_SESSION_COMPLETIONS],
            len: 0,
        }
    }

    fn is_full(&self) -> bool {
        self.len == MAX_UVM_SESSION_COMPLETIONS
    }

    fn record(&mut self, session: u64) -> bool {
        if self.is_full() {
            return false;
        }
        self.handles[self.len] = session;
        self.len += 1;
        true
    }

    fn take(&mut self, session: u64) -> bool {
        let Some(index) = self.handles[..self.len]
            .iter()
            .position(|&handle| handle == session)
        else {
            return false;
        };
        self.remove_at(index);
        true
    }

    fn remove_at(&mut self, index: usize) {
        self.len -= 1;
        for i in index..self.len {
            self.handles[i] = self.handles[i + 1];
        }
    }

    fn clear(&mut self) {
        self.len = 0;
    }
}

#[derive(Clone, Copy)]
pub enum UvmDestroyParent {
    Device(u64),
    Session(u64),
}

impl UvmDestroyParent {
    fn owns_device(self, device: &DeviceSlot) -> bool {
        match self {
            Self::Device(handle) => device.handle == handle,
            Self::Session(handle) => device.session_handle == handle,
        }
    }
}

#[derive(Clone, Copy)]
pub enum UvmChannelScope {
    Tsg(u64),
    AddressSpace(u64),
    Parent(UvmDestroyParent),
}

#[repr(u8)]
pub enum UvmChannelState {
    Missing,
    Active,
    Retiring,
}

/// The identity that passed the share check when the UVM bridge stored a user RM handle: the
/// caller's tgid and admin bit, and the creator pid of the user's client. A user can free its client and
/// re-create the same client and object handles, so each later use re-checks the stored handle as this owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BridgeOwner {
    pub pid: u32,
    pub admin: bool,
    pub client_pid: u32,
    /// Monotonic RM resource `instance_id` captured at dup time so handle reuse
    /// (even by the same creator process) cannot match a replacement object.
    pub object_id: u64,
}

/// The stored handles when `check` (run with the dup-time owner) gives OK, else its status.
fn bridge_checked<T>(st: NvStatus, handles: T) -> Result<Option<T>, NvStatus> {
    if st == NvStatus::OK {
        Ok(Some(handles))
    } else {
        Err(st)
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct DeviceSlot {
    handle: u64,
    session_handle: u64,
    gpu_index: usize,
    retiring: bool,
    owns_page_fault_intr: bool,
    prefetch_faults_enabled: bool,
}

/// Handle-only view for fault queries that can run with interrupts disabled.
pub struct FaultDeviceHandles {
    slots: [AtomicU64; MAX_UVM_DEVICES],
}

impl Default for FaultDeviceHandles {
    fn default() -> Self {
        Self::new()
    }
}

impl FaultDeviceHandles {
    pub const fn new() -> Self {
        Self {
            slots: [const { AtomicU64::new(0) }; MAX_UVM_DEVICES],
        }
    }

    /// The caller serializes refreshes with device creation and destruction.
    pub fn refresh<S: PmaStorage>(&self, registry: &UvmInterfaceRegistry<S>) {
        for (slot, device) in self.slots.iter().zip(&registry.devices) {
            slot.store(device.map_or(0, |d| d.handle), Ordering::Release);
        }
    }

    pub fn contains(&self, device: u64) -> bool {
        device != 0
            && self
                .slots
                .iter()
                .any(|slot| slot.load(Ordering::Acquire) == device)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmPageDirectoryRoot {
    pub phys: u64,
    pub vidmem: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AddressSpaceSlot {
    handle: u64,
    device_handle: u64,
    va_base: u64,
    va_size: u64,
    ats_enabled: bool,
    retiring: bool,
    page_dir: Option<UvmPageDirectoryRoot>,
    page_dir_entries: u32,
    page_dir_pasid: u32,
    default_hw_pde3: u64,
    last_vidmem_pde3: u64,
    hw_pde0: u64,
    hw_engine_lifetime: u64,
    user_client: u32,
    user_va_space: u32,
    owner: BridgeOwner,
}

impl AddressSpaceSlot {
    fn default_root(&self) -> UvmPageDirectoryRoot {
        UvmPageDirectoryRoot {
            phys: self.default_hw_pde3,
            vidmem: true,
        }
    }

    fn active_root(&self) -> UvmPageDirectoryRoot {
        self.page_dir.unwrap_or_else(|| self.default_root())
    }

    fn active_vidmem_pde3(&self) -> u64 {
        let root = self.active_root();
        if root.vidmem {
            root.phys
        } else {
            0
        }
    }

    fn vidmem_recovery_pde3(&self) -> u64 {
        let root = self.active_root();
        if root.vidmem {
            root.phys
        } else {
            self.last_vidmem_pde3
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct P2pObjectSlot {
    handle: u32,
    session_handle: u64,
    dev1: u64,
    dev2: u64,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct TsgSlot {
    handle: u64,
    va_space_handle: u64,
    engine_type: u32,
    engine_index: u32,
    retiring: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct ChannelSlot {
    handle: u64,
    tsg_handle: u64,
    num_gp_fifo_entries: u32,
    hw_gpu_id: u32,
    hw_runlist: u32,
    hw_tsg_id: u16,
    hw_chid: u16,
    hw_retiring: bool,
    hw_inst_phys: u64,
    hw_userd_phys: u64,
    hw_lifetime: u64,
    hw_gpfifo_pde3: u64,
    hw_gpfifo_pde0: u64,
    hw_gpfifo_va: u64,
    hw_gpfifo_bytes: u64,
}

impl ChannelSlot {
    fn has_hw_resources(&self) -> bool {
        self.hw_inst_phys != 0 || self.hw_gpfifo_bytes != 0
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct PagingChannelSlot {
    handle: u64,
    device_handle: u64,
    engine_index: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct MemoryAllocSlot {
    va_space_handle: u64,
    gpu_va: u64,
    length: u64,
    is_vidmem: bool,
    pending_free: bool,
    sysmem: Option<UvmSysmemBacking>,
    sysmem_unmap_pde3: u64,
    fb_backing: Option<(u32, u64)>,
    phys_handle: u32,
}

#[derive(Clone, Copy)]
pub struct UvmSysmemBacking {
    pub cpu_ptr: usize,
    pub gpu_id: u32,
    pub pde3: u64,
    pub pde0: u64,
    pub lifetime: u64,
}

#[derive(Clone, Copy)]
pub enum UvmSysmemReclaim {
    Released,
    Retained,
    Retried(bool),
    Deferred,
}

impl UvmSysmemReclaim {
    pub fn released(self) -> bool {
        matches!(self, Self::Released | Self::Retried(true))
    }
}

impl MemoryAllocSlot {
    fn matches_handle(&self, va_space: u64, gpu_va: u64) -> bool {
        !self.pending_free && self.va_space_handle == va_space && self.gpu_va == gpu_va
    }

    fn sysmem_unmap_root(&self, spaces: &[Option<AddressSpaceSlot>]) -> u64 {
        spaces
            .iter()
            .flatten()
            .find(|vas| vas.handle == self.va_space_handle)
            .and_then(|vas| NonZeroU64::new(vas.active_vidmem_pde3()))
            .map_or(self.sysmem_unmap_pde3, NonZeroU64::get)
    }

    fn fb_memory_backing(&self) -> Option<(u32, core::ops::Range<u64>)> {
        let (gpu_id, phys) = self.fb_backing?;
        Some((gpu_id, phys..phys + self.length.next_multiple_of(0x1000)))
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AccessCntrSlot {
    handle: u32,
    device_handle: u64,
    enabled: bool,
    granularity: u32,
    threshold: u32,
}

#[derive(Clone, Copy)]
struct AccessBitsBufSlot {
    in_use: bool,
    hw_populated: bool,
    gsp_backed: bool,
    gsp_session_gen: u64,
    handle: u64,
    device_handle: u64,
    dirty_bits: bool,
    granularity: u32,
    enabled_mask: [u64; UVM_ACCESS_BITS_WORDS],
    live_bits: [u64; UVM_ACCESS_BITS_WORDS],
    accumulated_bits: [u64; UVM_ACCESS_BITS_WORDS],
    prev_bits: [u64; UVM_ACCESS_BITS_WORDS],
}

impl AccessBitsBufSlot {
    const EMPTY: Self = Self {
        in_use: false,
        hw_populated: false,
        gsp_backed: false,
        gsp_session_gen: 0,
        handle: 0,
        device_handle: 0,
        dirty_bits: false,
        granularity: 0,
        enabled_mask: [0u64; UVM_ACCESS_BITS_WORDS],
        live_bits: [0u64; UVM_ACCESS_BITS_WORDS],
        accumulated_bits: [0u64; UVM_ACCESS_BITS_WORDS],
        prev_bits: [0u64; UVM_ACCESS_BITS_WORDS],
    };
}

pub trait TeardownLocks {
    fn api_lock(&mut self);
    fn api_unlock(&mut self);
    fn node_lock(&mut self);
    fn node_unlock(&mut self);
}

/// Teardown never holds rm_api and the node mutex together. The node mutex covers only the RM step.
pub fn run_teardown<L: TeardownLocks, S, R>(
    l: &mut L,
    snapshot: impl FnOnce() -> Option<S>,
    rm: impl FnOnce(S),
    bridge: impl FnOnce() -> R,
) -> R {
    l.api_lock();
    let handles = snapshot();
    l.api_unlock();
    if let Some(handles) = handles {
        l.node_lock();
        rm(handles);
        l.node_unlock();
    }
    l.api_lock();
    let result = bridge();
    l.api_unlock();
    result
}

/// Pins awaiting a successful node trylock. Only the first `len` entries are live.
pub struct PendingUnpins<T = u32, const N: usize = MAX_UVM_DUPED_HANDLES> {
    pins: [T; N],
    len: usize,
}

impl PendingUnpins {
    pub const fn new() -> Self {
        Self::empty(0)
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PendingUnpins<T, N> {
    pub const fn empty(zero: T) -> Self {
        Self {
            pins: [zero; N],
            len: 0,
        }
    }

    /// Defer a nonzero pin from a just-freed registry slot. Creating any new slot
    /// requires a successful node trylock, which drains the entire table first.
    pub fn push(&mut self, pin: T) -> bool {
        if pin == T::default() {
            return false;
        }
        let Some(entry) = self.pins.get_mut(self.len) else {
            return false;
        };
        *entry = pin;
        self.len += 1;
        true
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn drain(&mut self, mut unpin: impl FnMut(T)) {
        for &pin in &self.pins[..self.len] {
            unpin(pin);
        }
        self.len = 0;
    }
}

impl Default for PendingUnpins {
    fn default() -> Self {
        Self::new()
    }
}

/// Never drops a nonzero pin silently: `defer` queues it; if the queue refuses it (a full
/// table, which the capacity invariant forbids), `release` tries to unpin it now; if that
/// fails too, `leak` records it.
pub fn defer_or_release<T: Copy + Default + PartialEq>(
    pin: T,
    defer: impl FnOnce(T) -> bool,
    release: impl FnOnce(T) -> bool,
    leak: impl FnOnce(T),
) {
    if pin == T::default() || defer(pin) || release(pin) {
        return;
    }
    leak(pin);
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct DupedHandleSlot {
    handle: u32,
    device_handle: u64,
    user_client: u32,
    user_object: u32,
    owner: BridgeOwner,
    /// Kernel memory pin, or zero in the educational guest.
    pin: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct RetainedChannelSlot {
    handle: u64,
    va_space_handle: u64,
    user_client: u32,
    user_channel: u32,
    owner: BridgeOwner,
    stopped: bool,
    bound_resources: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct FaultInfoSlot {
    device_handle: u64,
    replayable_buffer_size: u32,
    non_replayable_buffer_size: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CslContextSlot {
    handle: u64,
    channel_handle: u64,
    key_rotation_id: u32,
    iv_counter: u64,
    message_pool_remaining: u64,
    bytes_encrypted: u64,
}

/// RM-side state backing all `nvUvmInterface*` exports.
pub struct UvmInterfaceRegistry<S: PmaStorage> {
    gpus: [Option<RegisteredGpu>; MAX_UVM_GPUS],
    sessions: [Option<SessionSlot>; MAX_UVM_SESSIONS],
    session_completions: SessionCompletions,
    devices: [Option<DeviceSlot>; MAX_UVM_DEVICES],
    address_spaces: [Option<AddressSpaceSlot>; MAX_UVM_ADDRESS_SPACES],
    p2p_objects: [Option<P2pObjectSlot>; MAX_UVM_P2P_OBJECTS],
    tsgs: [Option<TsgSlot>; MAX_UVM_TSGS],
    channels: [Option<ChannelSlot>; MAX_UVM_CHANNELS],
    channel_reclaim_cursor: usize,
    paging_channels: [Option<PagingChannelSlot>; MAX_UVM_PAGING_CHANNELS],
    allocs: [Option<MemoryAllocSlot>; MAX_UVM_ALLOCS],
    pma_fb_scratch: [(u64, u64); MAX_UVM_ALLOCS],
    sysmem_reclaim_cursor: usize,
    access_cntrs: [Option<AccessCntrSlot>; MAX_UVM_ACCESS_CNTRS],
    access_bits_bufs: [AccessBitsBufSlot; MAX_UVM_ACCESS_BITS_BUFS],
    duped_handles: [Option<DupedHandleSlot>; MAX_UVM_DUPED_HANDLES],
    retained_channels: [Option<RetainedChannelSlot>; MAX_UVM_RETAINED_CHANNELS],
    fault_infos: [Option<FaultInfoSlot>; MAX_UVM_FAULT_INFOS],
    csl_contexts: [Option<CslContextSlot>; MAX_UVM_CSL_CONTEXTS],
    uvm_events_cookie: usize,
    pma_eviction_cookie: usize,
    pma: PmaRanges<S>,
    pma_floor: u64,
    ats_supported: bool,
    conf_computing_enabled: bool,
    fatal_error: NvStatus,
    next_handle: u64,
    next_gpu_va: u64,
}

impl<S: PmaStorage> UvmInterfaceRegistry<S> {
    pub const fn with_storage(ats_supported: bool, conf_computing_enabled: bool, pma: S) -> Self {
        Self {
            gpus: [None; MAX_UVM_GPUS],
            sessions: [None; MAX_UVM_SESSIONS],
            session_completions: SessionCompletions::new(),
            devices: [None; MAX_UVM_DEVICES],
            address_spaces: [None; MAX_UVM_ADDRESS_SPACES],
            p2p_objects: [None; MAX_UVM_P2P_OBJECTS],
            tsgs: [None; MAX_UVM_TSGS],
            channels: [None; MAX_UVM_CHANNELS],
            channel_reclaim_cursor: 0,
            paging_channels: [None; MAX_UVM_PAGING_CHANNELS],
            allocs: [None; MAX_UVM_ALLOCS],
            pma_fb_scratch: [(0, 0); MAX_UVM_ALLOCS],
            sysmem_reclaim_cursor: 0,
            access_cntrs: [None; MAX_UVM_ACCESS_CNTRS],
            access_bits_bufs: [AccessBitsBufSlot::EMPTY; MAX_UVM_ACCESS_BITS_BUFS],
            duped_handles: [None; MAX_UVM_DUPED_HANDLES],
            retained_channels: [None; MAX_UVM_RETAINED_CHANNELS],
            fault_infos: [None; MAX_UVM_FAULT_INFOS],
            csl_contexts: [None; MAX_UVM_CSL_CONTEXTS],
            uvm_events_cookie: 0,
            pma_eviction_cookie: 0,
            pma: PmaRanges::new(pma),
            pma_floor: 0x100_0000,
            ats_supported,
            conf_computing_enabled,
            fatal_error: NvStatus::OK,
            next_handle: 0x1000,
            next_gpu_va: 0x2_0000_0000,
        }
    }

    fn alloc_handle(&mut self) -> u64 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(0x1000);
        h
    }

    /// Registers a probed GPU in the RM table so UVM can discover it by UUID.
    pub fn add_probed_gpu(&mut self, desc: UvmGpuDescriptor) -> Result<usize, NvStatus> {
        if let Some(idx) = self.find_gpu_index(&desc.uuid) {
            if let Some(slot) = self.gpus[idx].as_mut() {
                slot.desc = desc;
                return Ok(idx);
            }
        }
        for (idx, slot) in self.gpus.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(RegisteredGpu {
                    desc,
                    refcount: 0,
                    pma_floor: self.pma_floor,
                    pma_next_phys: self.pma_floor,
                    pma_limit: u64::MAX,
                });
                return Ok(idx);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    fn find_gpu_index(&self, uuid: &[u8; 16]) -> Option<usize> {
        for (idx, slot) in self.gpus.iter().enumerate() {
            if let Some(g) = slot {
                if &g.desc.uuid == uuid {
                    return Some(idx);
                }
            }
        }
        None
    }

    /// `nvUvmInterfaceRegisterUvmCallbacks` (`nv_uvm_interface.c:1050-1075`).
    pub fn register_uvm_callbacks(&mut self, ops_cookie: usize) -> NvStatus {
        if ops_cookie == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self.uvm_events_cookie != 0 {
            return NV_ERR_IN_USE;
        }
        self.uvm_events_cookie = ops_cookie;
        NvStatus::OK
    }

    /// `nvUvmInterfaceDeRegisterUvmOps` (`nv_uvm_interface.c:1084-1106`).
    pub fn deregister_uvm_ops(&mut self) {
        self.uvm_events_cookie = 0;
    }

    pub const fn uvm_callbacks_registered(&self) -> bool {
        self.uvm_events_cookie != 0
    }

    /// `nvUvmInterfaceRegisterGpu` (`nv_uvm_interface.c:149-187`).
    pub fn register_gpu(&mut self, uuid: &[u8; 16]) -> Result<UvmGpuPlatformInfo, NvStatus> {
        let idx = self.find_gpu_index(uuid).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        let gpu = self.gpus[idx].as_mut().ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        gpu.refcount = gpu.refcount.saturating_add(1);
        Ok(UvmGpuPlatformInfo {
            pci_dev_cookie: gpu.desc.pci_dev_cookie,
            dma_addressable_start: gpu.desc.dma_addressable_start,
            dma_addressable_limit: gpu.desc.dma_addressable_limit,
        })
    }

    /// `nvUvmInterfaceUnregisterGpu` (`nv_uvm_interface.c:189-196`).
    pub fn unregister_gpu(&mut self, uuid: &[u8; 16]) {
        if let Some(idx) = self.find_gpu_index(uuid) {
            if let Some(gpu) = self.gpus[idx].as_mut() {
                gpu.refcount = gpu.refcount.saturating_sub(1);
            }
        }
    }

    pub fn gpu_refcount(&self, uuid: &[u8; 16]) -> u32 {
        self.find_gpu_index(uuid)
            .and_then(|i| self.gpus[i].as_ref())
            .map_or(0, |g| g.refcount)
    }

    /// `nvUvmInterfaceSessionCreate` (`nv_uvm_interface.c:198-218`).
    pub fn session_create(&mut self) -> Result<(u64, UvmPlatformInfo), NvStatus> {
        let index = self
            .sessions
            .iter()
            .position(Option::is_none)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?;
        let handle = self.alloc_handle();
        self.sessions[index] = Some(SessionSlot {
            handle,
            state: SessionState::Active,
        });
        Ok((
            handle,
            UvmPlatformInfo {
                ats_supported: u8::from(self.ats_supported),
                conf_computing_enabled: u8::from(self.conf_computing_enabled),
            },
        ))
    }

    pub fn has_session(&self, session: u64) -> bool {
        self.sessions
            .iter()
            .flatten()
            .any(|slot| slot.handle == session)
    }

    pub fn session_is_retiring(&self, session: u64) -> bool {
        self.sessions.iter().flatten().any(|slot| {
            slot.handle == session && matches!(slot.state, SessionState::Retiring { .. })
        })
    }

    pub fn take_completed_retiring_session(&mut self, session: u64) -> bool {
        self.session_completions.take(session)
    }

    pub fn release_session_completions(&mut self) {
        for slot in self.sessions.iter_mut().flatten() {
            if let SessionState::Retiring { acknowledge } = &mut slot.state {
                *acknowledge = false;
            }
        }
        self.session_completions.clear();
    }

    /// `nvUvmInterfaceSessionDestroy` (`nv_uvm_interface.c:220-230`).
    /// `unpin` gets the kernel pin of every duped memory handle the session's devices held.
    pub fn session_destroy(&mut self, session: u64, unpin: impl FnMut(u32)) -> NvStatus {
        self.finish_session_destroy(session, false, unpin)
    }

    pub fn complete_retiring_session(&mut self, session: u64, unpin: impl FnMut(u32)) -> NvStatus {
        self.finish_session_destroy(session, true, unpin)
    }

    fn finish_session_destroy(
        &mut self,
        session: u64,
        await_acknowledgment: bool,
        mut unpin: impl FnMut(u32),
    ) -> NvStatus {
        let Some(slot) = find_first_slot(&mut self.sessions, |slot| slot.handle == session) else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        if await_acknowledgment
            && slot.is_some_and(|retired| {
                matches!(retired.state, SessionState::Retiring { acknowledge: true })
            })
            && !self.session_completions.record(session)
        {
            return status::BUSY_RETRY;
        }
        *slot = None;
        for idx in 0..MAX_UVM_DEVICES {
            if let Some(d) = self.devices[idx] {
                if d.session_handle == session {
                    self.device_destroy(d.handle, &mut unpin);
                }
            }
        }
        for p2p in self.p2p_objects.iter_mut() {
            if p2p.is_some_and(|p| p.session_handle == session) {
                *p2p = None;
            }
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceDeviceCreate` (`nv_uvm_interface.c:232-256`).
    pub fn device_create(&mut self, session: u64, uuid: &[u8; 16]) -> Result<u64, NvStatus> {
        let session_slot = self
            .sessions
            .iter()
            .flatten()
            .find(|slot| slot.handle == session)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if matches!(session_slot.state, SessionState::Retiring { .. }) {
            return Err(status::INVALID_STATE);
        }
        let gpu_index = self.find_gpu_index(uuid).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        let handle = self.alloc_handle();
        for slot in &mut self.devices {
            if slot.is_none() {
                *slot = Some(DeviceSlot {
                    handle,
                    session_handle: session,
                    gpu_index,
                    retiring: false,
                    owns_page_fault_intr: false,
                    prefetch_faults_enabled: false,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceDeviceDestroy` (`nv_uvm_interface.c:258-266`).
    pub fn device_destroy(&mut self, device: u64, mut unpin: impl FnMut(u32)) {
        let mut found = false;
        for slot in &mut self.devices {
            if slot.is_some_and(|d| d.handle == device) {
                *slot = None;
                found = true;
                break;
            }
        }
        if !found {
            return;
        }
        for pch in self.paging_channels.iter_mut() {
            if pch.is_some_and(|c| c.device_handle == device) {
                *pch = None;
            }
        }
        for idx in 0..MAX_UVM_ADDRESS_SPACES {
            if let Some(vas) = self.address_spaces[idx] {
                if vas.device_handle == device {
                    let _ = self.address_space_destroy(vas.handle);
                }
            }
        }
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.device_handle == device {
                slot.in_use = false;
                slot.gsp_backed = false;
                slot.gsp_session_gen = 0;
                slot.handle = 0;
                slot.device_handle = 0;
            }
        }
        for slot in self.access_cntrs.iter_mut() {
            if slot.is_some_and(|s| s.device_handle == device) {
                *slot = None;
            }
        }
        for slot in self.duped_handles.iter_mut() {
            if let Some(h) = slot.take_if(|h| h.device_handle == device) {
                if h.pin != 0 {
                    unpin(h.pin);
                }
            }
        }
        for slot in self.fault_infos.iter_mut() {
            if slot.is_some_and(|s| s.device_handle == device) {
                *slot = None;
            }
        }
        for slot in self.p2p_objects.iter_mut() {
            if slot.is_some_and(|p| p.dev1 == device || p.dev2 == device) {
                *slot = None;
            }
        }
    }

    fn device_slot(&self, device: u64) -> Result<&DeviceSlot, NvStatus> {
        self.devices
            .iter()
            .flatten()
            .find(|slot| slot.handle == device)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    fn device_registered_gpu(&self, device: u64) -> Result<&RegisteredGpu, NvStatus> {
        self.gpus[self.device_slot(device)?.gpu_index]
            .as_ref()
            .ok_or(NV_ERR_GPU_UUID_NOT_FOUND)
    }

    fn device_gpu(&self, device: u64) -> Result<&UvmGpuDescriptor, NvStatus> {
        Ok(&self.device_registered_gpu(device)?.desc)
    }

    /// `nvUvmInterfaceGetGpuInfo` (`nv_uvm_interface.c:655-672`).
    pub fn get_gpu_info(
        &self,
        uuid: &[u8; 16],
        client_info: UvmGpuClientInfo,
    ) -> Result<UvmGpuInfo, NvStatus> {
        let idx = self.find_gpu_index(uuid).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        let g = &self.gpus[idx]
            .as_ref()
            .ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?
            .desc;
        let (host_class, ce_class, compute_class, access_cntr_buffer_count) =
            arch_uvm_classes_for_chip(g.family, g.gpu_arch, g.gpu_implementation);
        Ok(UvmGpuInfo {
            name: g.name,
            uuid: g.uuid,
            gpu_arch: g.gpu_arch,
            gpu_implementation: g.gpu_implementation,
            host_class,
            ce_class,
            compute_class,
            gpu_in_tcc: 0,
            subdevice_count: 1,
            virt_mode: 0,
            is_simulated: 0,
            gpc_count: g.gpc_count,
            max_gpc_count: g.max_gpc_count,
            tpc_count: g.tpc_count,
            max_tpc_per_gpc_count: g.max_tpc_per_gpc_count,
            access_cntr_buffer_count,
            smc_enabled: 0,
            smc_swizz_id: 0,
            smc_user_client_info: client_info,
            gpu_conf_compute_caps: UvmGpuConfComputeCaps {
                b_conf_computing_enabled: u8::from(self.conf_computing_enabled),
                b_key_rotation_enabled: 0,
            },
            sysmem_link: UvmLinkType::Pcie as u32,
            sysmem_link_rate_mbps: 16_000,
            system_memory_window_start: 0,
            system_memory_window_size: 0,
            connected_to_switch: 0,
            nvswitch_memory_window_start: 0,
            egm_enabled: 0,
            egm_peer_id: 0,
            egm_base_addr: 0,
            nvswitch_egm_memory_window_start: 0,
            ats_support: u8::from(self.ats_supported),
            non_pasid_ats_support: 0,
            cdmm_enabled: 0,
            nvl_direct_connect: 0,
            nvl_direct_connect_memory_window_start: 0,
        })
    }

    /// `nvUvmInterfaceQueryCaps` (`nv_uvm_interface.c:621-635`).
    pub fn query_caps(&self, device: u64) -> Result<UvmGpuCaps, NvStatus> {
        let g = self.device_gpu(device)?;
        Ok(UvmGpuCaps {
            numa_enabled: u8::from(g.numa_enabled),
            numa_node_id: g.numa_node_id,
        })
    }

    /// `nvUvmInterfaceGetFbInfo` (`nv_uvm_interface.c:794-811`).
    pub fn get_fb_info(&self, device: u64) -> Result<UvmGpuFbInfo, NvStatus> {
        let g = self.device_gpu(device)?;
        // queryFbInfo (`uvm::device`, replayed against the original by
        // `gpu_ops2_tests`): on a zero-FB integrated GPU the device's fbInfo stays zeroed
        // and none of the FB controls are issued, so every field reads back as 0.
        if g.is_zero_fb() {
            return Ok(UvmGpuFbInfo {
                max_allocatable_address: 0,
                heap_size: 0,
                reserved_heap_size: 0,
                b_zero_fb: 0,
                max_vidmem_page_size: 0,
                b_static_bar1_enabled: 0,
                b_static_bar1_write_combined: 0,
                static_bar1_start_offset: 0,
                static_bar1_size: 0,
                heap_start: 0,
            });
        }
        let max_vidmem_page_size = match g.family {
            ArchFamily::Hopper
            | ArchFamily::Blackwell1
            | ArchFamily::Blackwell2
            | ArchFamily::Rubin => 512 * 1024 * 1024,
            _ => 2 * 1024 * 1024,
        };
        Ok(UvmGpuFbInfo {
            max_allocatable_address: g.fb_size_bytes.saturating_sub(1),
            heap_size: (g.fb_size_bytes / 1024) as u32,
            reserved_heap_size: (g.reserved_fb_bytes / 1024) as u32,
            b_zero_fb: 0,
            max_vidmem_page_size,
            b_static_bar1_enabled: 0,
            b_static_bar1_write_combined: 0,
            static_bar1_start_offset: 0,
            static_bar1_size: 0,
            heap_start: 0,
        })
    }

    /// `nvUvmInterfaceGetEccInfo` (`nv_uvm_interface.c:813-830`).
    pub fn get_ecc_info(&self, device: u64) -> Result<UvmGpuEccInfo, NvStatus> {
        let g = self.device_gpu(device)?;
        if g.bar0_vaddr != 0 && g.ecc_enabled {
            return Ok(UvmGpuEccInfo {
                ecc_mask: 0x0200_3000,
                ecc_offset: 0x100,
                ecc_read_location: g.bar0_vaddr as *mut u8,
                ecc_error_notifier: ptr::addr_of!(ECC_ERROR_ZERO).cast_mut(),
                b_ecc_enabled: 1,
            });
        }
        Ok(UvmGpuEccInfo {
            ecc_mask: 0,
            ecc_offset: 0,
            ecc_read_location: ptr::null_mut(),
            ecc_error_notifier: ptr::null_mut(),
            b_ecc_enabled: u8::from(g.ecc_enabled),
        })
    }

    /// `nvUvmInterfaceGetNvlinkInfo` (`nv_uvm_interface.c:1220-1241`).
    pub fn get_nvlink_info(&self, device: u64) -> Result<UvmGpuNvlinkInfo, NvStatus> {
        let g = self.device_gpu(device)?;
        Ok(UvmGpuNvlinkInfo {
            nvlink_mask: 0,
            nvlink_offset: 0,
            nvlink_read_location: ptr::null_mut(),
            nvlink_error_notifier: ptr::null_mut(),
            b_nvlink_recovery_enabled: u8::from(g.nvlink_recovery_enabled),
        })
    }

    /// `nvUvmInterfaceOwnPageFaultIntr` (`nv_uvm_interface.c:832-846`).
    pub fn own_page_fault_intr(&mut self, device: u64, own: bool) -> NvStatus {
        for d in self.devices.iter_mut().flatten() {
            if d.handle == device {
                d.owns_page_fault_intr = own;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceGetP2PCaps` (`nv_uvm_interface.c:379-398`).
    pub fn get_p2p_caps(
        &self,
        dev_a: u64,
        dev_b: u64,
        link: PeerLink,
    ) -> Result<UvmGpuP2PCapsParams, NvStatus> {
        let _ = self.device_gpu(dev_a)?;
        let _ = self.device_gpu(dev_b)?;
        Ok(link.to_uvm_p2p_caps())
    }

    /// `nvUvmInterfaceAddressSpaceCreate` (`nv_uvm_interface.c:294-320`).
    pub fn address_space_create(
        &mut self,
        device: u64,
        va_base: u64,
        va_size: u64,
        enable_ats: bool,
    ) -> Result<(u64, UvmGpuAddressSpaceInfo), NvStatus> {
        if self.device_slot(device)?.retiring {
            return Err(status::INVALID_STATE);
        }
        let g = *self.device_gpu(device)?;
        if va_size == 0 || va_base.checked_add(va_size).is_none() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if enable_ats && !self.ats_supported {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        let handle = self.alloc_handle();
        for slot in self.address_spaces.iter_mut() {
            if slot.is_none() {
                *slot = Some(AddressSpaceSlot {
                    handle,
                    device_handle: device,
                    va_base,
                    va_size,
                    ats_enabled: enable_ats,
                    retiring: false,
                    page_dir: None,
                    page_dir_entries: 0,
                    page_dir_pasid: 0,
                    default_hw_pde3: 0,
                    last_vidmem_pde3: 0,
                    hw_pde0: 0,
                    hw_engine_lifetime: 0,
                    user_client: 0,
                    user_va_space: 0,
                    owner: BridgeOwner::default(),
                });
                let (time0_offset, time1_offset) = if g.bar0_vaddr != 0 {
                    // Exact per-family NV_USERMODE_TIME_0 / TIME_1 offsets:
                    // 470 Kepler _nv021754rm; 580 Maxwell–Blackwell _nv029315rm.
                    let (t0, t1) = usermode_time_bar0_offsets(g.family);
                    (
                        (g.bar0_vaddr + t0 as usize) as *mut u32,
                        (g.bar0_vaddr + t1 as usize) as *mut u32,
                    )
                } else {
                    (ptr::null_mut(), ptr::null_mut())
                };
                let info = UvmGpuAddressSpaceInfo {
                    big_page_size: 64 * 1024,
                    ats_enabled: u8::from(enable_ats),
                    time0_offset,
                    time1_offset,
                    max_subctx_count: match g.family {
                        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => 1,
                        _ => 64,
                    },
                    smc_enabled: 0,
                    smc_swizz_id: 0,
                    smc_gpc_count: g.gpc_count,
                };
                return Ok((handle, info));
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    fn begin_parent_destroy(&mut self, parent: UvmDestroyParent) -> Result<(), NvStatus> {
        match parent {
            UvmDestroyParent::Device(device) => {
                self.device_slot(device)?;
            }
            UvmDestroyParent::Session(session) => {
                let slot = self
                    .sessions
                    .iter_mut()
                    .flatten()
                    .find(|slot| slot.handle == session)
                    .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
                if slot.state == SessionState::Active {
                    slot.state = SessionState::Retiring { acknowledge: true };
                }
            }
        }
        for device in self.devices.iter_mut().flatten() {
            if parent.owns_device(device) {
                device.retiring = true;
            }
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            if self
                .devices
                .iter()
                .flatten()
                .any(|device| device.handle == vas.device_handle && parent.owns_device(device))
            {
                vas.retiring = true;
            }
        }
        Ok(())
    }

    pub fn begin_channel_scope_destroy(&mut self, scope: UvmChannelScope) -> Result<(), NvStatus> {
        match scope {
            UvmChannelScope::Parent(parent) => self.begin_parent_destroy(parent)?,
            UvmChannelScope::AddressSpace(va_space) => {
                let slot = self
                    .address_spaces
                    .iter_mut()
                    .flatten()
                    .find(|vas| vas.handle == va_space)
                    .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
                slot.retiring = true;
            }
            UvmChannelScope::Tsg(tsg) => {
                let slot = self
                    .tsgs
                    .iter_mut()
                    .flatten()
                    .find(|slot| slot.handle == tsg)
                    .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
                slot.retiring = true;
            }
        }
        for index in 0..self.channels.len() {
            if self.channels[index]
                .as_ref()
                .is_some_and(|c| self.tsg_in_scope(c.tsg_handle, scope))
                && let Some(channel) = &mut self.channels[index]
            {
                channel.hw_retiring = true;
            }
        }
        Ok(())
    }

    fn tsg_in_scope(&self, tsg: u64, scope: UvmChannelScope) -> bool {
        let va_space = || self.tsg_slot(tsg).map(|(_, slot)| slot.va_space_handle);
        match scope {
            UvmChannelScope::Tsg(handle) => tsg == handle,
            UvmChannelScope::AddressSpace(handle) => va_space() == Some(handle),
            UvmChannelScope::Parent(parent) => va_space()
                .and_then(|handle| self.address_space_slot(handle))
                .and_then(|vas| self.device_slot(vas.device_handle).ok())
                .is_some_and(|device| parent.owns_device(device)),
        }
    }

    pub fn next_parent_ready_to_destroy(&self) -> Option<UvmDestroyParent> {
        let mut parents = self
            .sessions
            .iter()
            .flatten()
            .filter(|slot| match slot.state {
                SessionState::Active => false,
                SessionState::Retiring { acknowledge } => {
                    !acknowledge || !self.session_completions.is_full()
                }
            })
            .map(|slot| UvmDestroyParent::Session(slot.handle))
            .chain(
                self.devices
                    .iter()
                    .flatten()
                    .filter(|slot| slot.retiring)
                    .map(|slot| UvmDestroyParent::Device(slot.handle)),
            );
        parents.find(|&parent| self.parent_ready_to_destroy(parent))
    }

    pub fn parent_ready_to_destroy(&self, parent: UvmDestroyParent) -> bool {
        !self.devices.iter().flatten().any(|device| {
            parent.owns_device(device)
                && self
                    .address_spaces
                    .iter()
                    .flatten()
                    .any(|vas| vas.device_handle == device.handle)
        })
    }

    pub fn next_address_space_ready_to_destroy(&self) -> Option<u64> {
        self.address_spaces
            .iter()
            .flatten()
            .find(|vas| vas.retiring && self.next_channel_in_va_space(vas.handle).is_none())
            .map(|vas| vas.handle)
    }

    /// `nvUvmInterfaceAddressSpaceDestroy` (`nv_uvm_interface.c:322-331`).
    pub fn address_space_destroy(&mut self, va_space: u64) -> NvStatus {
        let mut found = false;
        for slot in self.address_spaces.iter_mut() {
            if slot.is_some_and(|s| s.handle == va_space) {
                *slot = None;
                found = true;
                break;
            }
        }
        if !found {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        // Cascade-destroy TSGs and channels belonging to this VA space.
        for tsg in self.tsgs.iter_mut() {
            if let Some(t) = *tsg {
                if t.va_space_handle == va_space {
                    for ch in self.channels.iter_mut() {
                        if ch.is_some_and(|c| c.tsg_handle == t.handle && !c.has_hw_resources()) {
                            *ch = None;
                        }
                    }
                    *tsg = None;
                }
            }
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceSetPageDirectory` (`nv_uvm_interface.c:692-712`).
    pub fn set_page_directory(
        &mut self,
        va_space: u64,
        phys_address: u64,
        num_entries: u32,
        vidmem_aperture: bool,
        pasid: u32,
    ) -> Result<u64, NvStatus> {
        if num_entries == 0 || (phys_address & 0xfff) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.check_address_space_active(va_space)?;
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.last_vidmem_pde3 = slot.vidmem_recovery_pde3();
                slot.page_dir = Some(UvmPageDirectoryRoot {
                    phys: phys_address,
                    vidmem: vidmem_aperture,
                });
                slot.page_dir_entries = num_entries;
                slot.page_dir_pasid = pasid;
                return Ok(phys_address);
            }
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    /// `nvUvmInterfaceUnsetPageDirectory` (`nv_uvm_interface.c:714-724`).
    pub fn unset_page_directory(&mut self, va_space: u64) -> NvStatus {
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.page_dir = None;
                slot.last_vidmem_pde3 = 0;
                slot.page_dir_entries = 0;
                slot.page_dir_pasid = 0;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceP2pObjectCreate` (`nv_uvm_interface.c:1291-1310`).
    pub fn p2p_object_create(&mut self, dev1: u64, dev2: u64) -> Result<u32, NvStatus> {
        if dev1 == dev2 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut session = None;
        let mut dev2_ok = false;
        for d in self.devices.iter().flatten() {
            if d.handle == dev1 {
                session = Some(d.session_handle);
            }
            if d.handle == dev2 {
                dev2_ok = true;
            }
        }
        let Some(session_handle) = session else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        if !dev2_ok {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let handle = self.alloc_handle() as u32;
        for slot in self.p2p_objects.iter_mut() {
            if slot.is_none() {
                *slot = Some(P2pObjectSlot {
                    handle,
                    session_handle,
                    dev1,
                    dev2,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// Returns `(dev1, dev2)` for a P2P object handle before destruction.
    pub fn p2p_object_devices(&self, session: u64, p2p_handle: u32) -> Option<(u64, u64)> {
        self.p2p_objects
            .iter()
            .flatten()
            .find(|p| p.session_handle == session && p.handle == p2p_handle)
            .map(|p| (p.dev1, p.dev2))
    }

    fn device_in_session(&self, device: u64, session: u64) -> bool {
        self.devices
            .iter()
            .flatten()
            .any(|d| d.handle == device && d.session_handle == session)
    }

    /// Removes and returns `(dev1, dev2)` for the next P2P object referencing `device`,
    /// so callers can release one hardware mailbox reference per object while device IDs
    /// remain live before `device_destroy`.
    pub fn take_p2p_object_for_device(&mut self, device: u64) -> Option<(u64, u64)> {
        for slot in self.p2p_objects.iter_mut() {
            if let Some(p) = *slot {
                if p.dev1 == device || p.dev2 == device {
                    *slot = None;
                    return Some((p.dev1, p.dev2));
                }
            }
        }
        None
    }

    /// Removes and returns `(dev1, dev2)` for the next P2P object belonging to `session`
    /// (either owned by `session` or referencing any device owned by `session`), so callers
    /// can release one hardware mailbox reference per object while device IDs remain live
    /// before `session_destroy`.
    pub fn take_p2p_object_for_session(&mut self, session: u64) -> Option<(u64, u64)> {
        for idx in 0..MAX_UVM_P2P_OBJECTS {
            if let Some(p) = self.p2p_objects[idx] {
                if p.session_handle == session
                    || self.device_in_session(p.dev1, session)
                    || self.device_in_session(p.dev2, session)
                {
                    self.p2p_objects[idx] = None;
                    return Some((p.dev1, p.dev2));
                }
            }
        }
        None
    }

    /// `nvUvmInterfaceP2pObjectDestroy` (`nv_uvm_interface.c:1312-1321`).
    pub fn p2p_object_destroy(&mut self, session: u64, p2p_handle: u32) -> NvStatus {
        free_first(&mut self.p2p_objects, |p| {
            p.session_handle == session && p.handle == p2p_handle
        })
    }

    /// `nvUvmInterfaceTsgAllocate` (`nv_uvm_interface.c:554-575`).
    pub fn tsg_allocate(
        &mut self,
        va_space: u64,
        params: UvmGpuTsgAllocParams,
    ) -> Result<u64, NvStatus> {
        self.active_address_space_slot(va_space)?;
        let handle = self.alloc_handle();
        for slot in self.tsgs.iter_mut() {
            if slot.is_none() {
                *slot = Some(TsgSlot {
                    handle,
                    va_space_handle: va_space,
                    engine_type: params.engine_type,
                    engine_index: params.engine_index,
                    retiring: false,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceTsgDestroy` (`nv_uvm_interface.c:577-583`).
    pub fn tsg_destroy(&mut self, tsg: u64) -> NvStatus {
        let st = free_first(&mut self.tsgs, |t| t.handle == tsg);
        if st != NvStatus::OK {
            return st;
        }
        for ch in self.channels.iter_mut() {
            if ch.is_some_and(|c| c.tsg_handle == tsg && !c.has_hw_resources()) {
                *ch = None;
            }
        }
        NvStatus::OK
    }

    pub fn finish_retiring_tsgs(&mut self) {
        for slot in &mut self.tsgs {
            if slot.as_ref().is_some_and(|tsg| {
                tsg.retiring
                    && !self
                        .channels
                        .iter()
                        .flatten()
                        .any(|c| c.tsg_handle == tsg.handle)
            }) {
                *slot = None;
            }
        }
    }

    /// `nvUvmInterfaceChannelAllocate` (`nv_uvm_interface.c:586-609`).
    pub fn channel_allocate(
        &mut self,
        tsg: u64,
        params: UvmGpuChannelAllocParams,
    ) -> Result<u64, NvStatus> {
        params.validate_gpfifo_entries()?;
        self.active_tsg_slot(tsg)?;
        let handle = self.alloc_handle();
        for slot in self.channels.iter_mut() {
            if slot.is_none() {
                *slot = Some(ChannelSlot {
                    handle,
                    tsg_handle: tsg,
                    num_gp_fifo_entries: params.num_gp_fifo_entries,
                    hw_gpu_id: 0,
                    hw_runlist: 0,
                    hw_tsg_id: 0,
                    hw_chid: 0,
                    hw_retiring: false,
                    hw_inst_phys: 0,
                    hw_userd_phys: 0,
                    hw_lifetime: 0,
                    hw_gpfifo_pde3: 0,
                    hw_gpfifo_pde0: 0,
                    hw_gpfifo_va: 0,
                    hw_gpfifo_bytes: 0,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    pub fn has_channel(&self, channel: u64) -> bool {
        self.channel_slot_index(channel).is_some()
    }

    pub fn channel_state(&self, channel: u64) -> UvmChannelState {
        match self
            .channel_slot_index(channel)
            .and_then(|index| self.channels[index])
        {
            Some(slot) if slot.hw_retiring => UvmChannelState::Retiring,
            Some(_) => UvmChannelState::Active,
            None => UvmChannelState::Missing,
        }
    }

    pub fn retiring_channel_pass(&self, scope: Option<UvmChannelScope>) -> core::ops::Range<usize> {
        let start = if scope.is_some() {
            0
        } else {
            self.channel_reclaim_cursor
        };
        start..start + self.channels.len()
    }

    pub fn resume_retiring_channels_at(&mut self, index: usize) {
        self.channel_reclaim_cursor = index;
    }

    pub fn next_retiring_channel_from(
        &self,
        cursor: &mut core::ops::Range<usize>,
        scope: Option<UvmChannelScope>,
    ) -> Option<(usize, u64, Option<(u32, u64)>)> {
        cursor.find_map(|index| {
            let index = index % self.channels.len();
            let channel = self.channels[index].as_ref()?;
            (channel.hw_retiring
                && scope.is_none_or(|scope| self.tsg_in_scope(channel.tsg_handle, scope)))
            .then(|| {
                (
                    index,
                    channel.handle,
                    channel
                        .has_hw_resources()
                        .then_some((channel.hw_gpu_id, channel.hw_lifetime)),
                )
            })
        })
    }

    pub fn retire_engine_channels(&mut self, mut is_retired: impl FnMut(u64) -> bool) {
        for slot in &mut self.channels {
            if slot
                .is_some_and(|channel| channel.hw_lifetime != 0 && is_retired(channel.hw_lifetime))
            {
                *slot = None;
            }
        }
    }

    pub fn channel_slot_index(&self, channel: u64) -> Option<usize> {
        self.channels
            .iter()
            .position(|slot| slot.is_some_and(|c| c.handle == channel))
    }

    /// `nvUvmInterfaceChannelDestroy` (`nv_uvm_interface.c:611-617`).
    pub fn channel_destroy(&mut self, channel: u64) -> NvStatus {
        let Some(slot) = find_first_slot(&mut self.channels, |c| c.handle == channel) else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        if slot.is_some_and(|c| c.hw_gpfifo_bytes != 0) {
            return NvStatus::STATE_IN_USE;
        }
        *slot = None;
        NvStatus::OK
    }

    /// `nvUvmInterfacePagingChannelAllocate` (`nv_uvm_interface.c:1480-1513`).
    pub fn paging_channel_allocate(
        &mut self,
        device: u64,
        params: UvmGpuPagingChannelAllocParams,
    ) -> Result<u64, NvStatus> {
        let _ = self.device_gpu(device)?;
        let handle = self.alloc_handle();
        for slot in self.paging_channels.iter_mut() {
            if slot.is_none() {
                *slot = Some(PagingChannelSlot {
                    handle,
                    device_handle: device,
                    engine_index: params.engine_index,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfacePagingChannelDestroy` (`nv_uvm_interface.c:1515-1527`).
    pub fn paging_channel_destroy(&mut self, channel: u64) -> NvStatus {
        free_first(&mut self.paging_channels, |c| c.handle == channel)
    }

    /// `nvUvmInterfaceTogglePrefetchFaults` (`nv_uvm_interface.c:1005-1018`).
    pub fn toggle_prefetch_faults(&mut self, device: u64, enable: bool) -> NvStatus {
        for d in self.devices.iter_mut().flatten() {
            if d.handle == device {
                d.prefetch_faults_enabled = enable;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceReportFatalError` (`nv_uvm_interface.c:1576-1582`).
    pub fn report_fatal_error(&mut self, error: NvStatus) {
        if self.fatal_error == NvStatus::OK && error != NvStatus::OK {
            self.fatal_error = error;
        }
    }

    pub fn fatal_error(&self) -> NvStatus {
        self.fatal_error
    }

    /// `nvUvmInterfaceQueryCopyEnginesCaps` (`nv_uvm_interface.c:637-652`) in-place
    /// so kernel FFI avoids a 512-byte by-value stack return and `memcpy` GOT relocation.
    pub fn query_copy_engines_caps_into(
        &self,
        device: u64,
        caps: &mut UvmGpuCopyEnginesCaps,
    ) -> NvStatus {
        let g = match self.device_gpu(device) {
            Ok(g) => *g,
            Err(st) => return st,
        };
        // GV11B has four LCEs (`rmapi::gpu::ce_all_caps_for_arch`, architecture 0x150) and
        // no NVLink, so none of them is an NVLink P2P engine.
        let integrated_volta = g.gpu_arch == ARCH_VOLTA2;
        let num_ces = match g.family {
            // A Kepler GK104 has one DMA copy engine.
            ArchFamily::Kepler => 1,
            ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => 3,
            ArchFamily::Pascal => 6,
            ArchFamily::Volta if integrated_volta => 4,
            ArchFamily::Volta => 9,
            ArchFamily::Turing => 5,
            ArchFamily::Ampere | ArchFamily::Ada => 10,
            ArchFamily::Hopper
            | ArchFamily::Blackwell1
            | ArchFamily::Blackwell2
            | ArchFamily::Rubin => 10,
        };
        let mut idx = 0usize;
        while idx < caps.copy_engine_caps.len() {
            if idx < num_ces {
                let mut flags = ce_cap_bits::SUPPORTED | ce_cap_bits::SYSMEM | ce_cap_bits::P2P;
                if idx < 2 {
                    flags |= ce_cap_bits::GRCE;
                }
                if idx == 2 {
                    flags |= ce_cap_bits::SYSMEM_READ | ce_cap_bits::SYSMEM_WRITE;
                }
                if idx >= 3
                    && !integrated_volta
                    && matches!(
                        g.family,
                        ArchFamily::Pascal
                            | ArchFamily::Volta
                            | ArchFamily::Ampere
                            | ArchFamily::Hopper
                            | ArchFamily::Blackwell1
                            | ArchFamily::Blackwell2
                            | ArchFamily::Rubin
                    )
                {
                    flags |= ce_cap_bits::NVLINK_P2P;
                }
                caps.copy_engine_caps[idx] = UvmGpuCopyEngineCaps {
                    flags,
                    ce_pce_mask: 1u32 << (idx & 31),
                };
            } else {
                caps.copy_engine_caps[idx] = UvmGpuCopyEngineCaps {
                    flags: 0,
                    ce_pce_mask: 0,
                };
            }
            idx += 1;
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceQueryCopyEnginesCaps` answered from the copy-engine facts the RM holds
    /// for the device's GPU, `rm` (`None` when the RM has no facts for it).
    ///
    /// `[A]` 580.178.04 `rm_gpu_ops_query_ces_caps` -> `_nv046851rm` builds the reply from the
    /// RM, not from a family table: the engine list (`0x20800123`), then per copy engine in it
    /// `NV2080_CTRL_CMD_CE_GET_CAPS` (`0x20802a01`) and `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK`
    /// (`0x20802a02`). It copies cap byte 0 bits 0..6 to `GRCE`, `SHARED`, `SYSMEM_READ`,
    /// `SYSMEM_WRITE`, `NVLINK_P2P`, `SYSMEM`, `P2P` and byte 1 bit 2 to `SECURE`, stores the
    /// PCE mask and sets `SUPPORTED`. An engine the map stubs is not in the list and stays zero.
    ///
    /// For a GV100 whose CE map the RM read, the cap words and present mask come from
    /// [`gv100_ce_caps`] (what `CE_GET_ALL_CAPS` answers) and the PCE masks from [`pce_mask_for_lce`](crate::rmapi::providers::kernel_ce::CeMapping::pce_mask_for_lce), the
    /// functions behind those RM controls, so UVM is offered exactly the engines the
    /// installed map backs (record 0 backs LCE 0..3 only, #500). While the map is
    /// invalidated the RM controls answer `INVALID_STATE`, and so does this; a map the load
    /// could not read gets `NOT_SUPPORTED`, as `CE_GET_ALL_CAPS` gives for it. Any other
    /// chip, or a GV100 whose load has not run, keeps [`Self::query_copy_engines_caps_into`].
    pub fn query_copy_engines_caps_with_rm_into(
        &self,
        device: u64,
        rm: Option<&GpuFacts>,
        caps: &mut UvmGpuCopyEnginesCaps,
    ) -> NvStatus {
        let (gpu, mapping) = match rm {
            Some(gpu) if gpu.is_gv100() => match gpu.ce {
                CeState::Loaded(mapping) => (gpu, mapping),
                // Refused with the status the RM's CE_GET_ALL_CAPS gives for the same state:
                // INVALID_STATE for a map a refresh could not confirm, NOT_SUPPORTED for one
                // the load could not read (GV100 has no `CeMapping::default_for_arch`).
                CeState::Invalidated | CeState::Unknown => {
                    if let Err(st) = self.device_gpu(device) {
                        return st;
                    }
                    return if gpu.ce == CeState::Invalidated {
                        status::INVALID_STATE
                    } else {
                        NV_ERR_NOT_SUPPORTED
                    };
                }
                CeState::NotLoaded => {
                    return self.query_copy_engines_caps_into(device, caps);
                }
            },
            _ => return self.query_copy_engines_caps_into(device, caps),
        };
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        let (present, words) = gv100_ce_caps(gpu.active_nvlink_mask, &mapping);
        const RM_TO_UVM: [(u16, u16); 8] = [
            (0x0001, ce_cap_bits::GRCE),
            (0x0002, ce_cap_bits::SHARED),
            (0x0004, ce_cap_bits::SYSMEM_READ),
            (0x0008, ce_cap_bits::SYSMEM_WRITE),
            (0x0010, ce_cap_bits::NVLINK_P2P),
            (0x0020, ce_cap_bits::SYSMEM),
            (0x0040, ce_cap_bits::P2P),
            (0x0400, ce_cap_bits::SECURE),
        ];
        for (lce, slot) in caps.copy_engine_caps.iter_mut().enumerate() {
            let pce_mask = mapping.pce_mask_for_lce(lce);
            let word = match words.get(lce) {
                Some(&word) if (present >> lce) & 1 != 0 && pce_mask != 0 => word,
                _ => 0,
            };
            if word == 0 {
                *slot = UvmGpuCopyEngineCaps {
                    flags: 0,
                    ce_pce_mask: 0,
                };
                continue;
            }
            let mut flags = ce_cap_bits::SUPPORTED;
            for (rm_bit, uvm_bit) in RM_TO_UVM {
                if word & rm_bit != 0 {
                    flags |= uvm_bit;
                }
            }
            *slot = UvmGpuCopyEngineCaps {
                flags,
                ce_pce_mask: pce_mask,
            };
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceQueryCopyEnginesCaps` (`nv_uvm_interface.c:637-652`).
    pub fn query_copy_engines_caps(&self, device: u64) -> Result<UvmGpuCopyEnginesCaps, NvStatus> {
        let mut caps = UvmGpuCopyEnginesCaps::default();
        let st = self.query_copy_engines_caps_into(device, &mut caps);
        if st == NvStatus::OK {
            Ok(caps)
        } else {
            Err(st)
        }
    }

    fn find_contiguous_fb_va(
        &self,
        gpu_index: usize,
        start: u64,
        length: u64,
        align: u64,
    ) -> Option<(u64, u64)> {
        const WINDOW: u64 = 1 << 32;
        let gpu = self.gpus[gpu_index].as_ref()?;
        let last_offset = gpu.desc.fb_size_bytes.checked_sub(length)?;
        let start_offset = start % WINDOW;
        let base = start - start_offset;
        for (cycle, first, limit) in [(0u64, start_offset, None), (1u64, 0, Some(start_offset))] {
            let mut offset = first;
            let mut pma = self.pma.extents(gpu_index).peekable();
            while offset <= last_offset && limit.is_none_or(|end| offset < end) {
                while pma.next_if(|&(_, end)| end <= offset).is_some() {}
                let candidate_end = offset + length;
                let conflict_end = pma
                    .next_if(|&(begin, _)| begin < candidate_end)
                    .map(|(_, end)| end)
                    .or_else(|| {
                        Self::fb_allocation_extents(&self.allocs, gpu.desc.gpu_id)
                            .filter(|&(begin, end)| offset < end && begin < candidate_end)
                            .map(|(_, end)| end)
                            .max()
                    });
                match conflict_end {
                    Some(conflict) => match conflict.checked_next_multiple_of(align) {
                        Some(next) => offset = next,
                        None => break,
                    },
                    None => {
                        let va = base.checked_add(cycle * WINDOW)?.checked_add(offset)?;
                        return Some((va, offset));
                    }
                }
            }
        }
        None
    }

    fn alloc_memory_common(
        &mut self,
        va_space: u64,
        length: u64,
        is_vidmem: bool,
        sysmem: Option<UvmSysmemBacking>,
        alloc_info: &mut UvmGpuAllocInfo,
    ) -> Result<u64, NvStatus> {
        if length == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let vas = self.active_address_space_slot(va_space)?;
        let align = alloc_info.alignment.max(0x1000);
        if !align.is_power_of_two() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let start = self
            .next_gpu_va
            .checked_add(align - 1)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?
            & !(align - 1);
        let aligned_len = length
            .checked_add(0xfff)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?
            & !0xfff;
        let hardware_gpu = sysmem
            .filter(|backing| backing.pde0 != 0)
            .map(|backing| backing.gpu_id);
        let (gpu_va, fb_backing) = if let Some(gpu_id) = hardware_gpu {
            (
                self.find_hardware_va(gpu_id, aligned_len, align)
                    .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?,
                None,
            )
        } else if is_vidmem && alloc_info.b_contiguous_phys_alloc != 0 {
            let gpu_index = self.device_slot(vas.device_handle)?.gpu_index;
            let gpu = self.device_gpu(vas.device_handle)?;
            let (va, phys_offset) = self
                .find_contiguous_fb_va(gpu_index, start, aligned_len, align)
                .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?;
            (va, Some((gpu.gpu_id, phys_offset)))
        } else {
            (start, None)
        };
        let next = gpu_va
            .checked_add(aligned_len)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?;
        let phys_handle = if alloc_info.h_phys_handle != 0 {
            alloc_info.h_phys_handle
        } else {
            self.alloc_handle() as u32
        };
        for slot in self.allocs.iter_mut() {
            if slot.is_none() {
                *slot = Some(MemoryAllocSlot {
                    va_space_handle: va_space,
                    gpu_va,
                    length,
                    is_vidmem,
                    pending_free: false,
                    sysmem,
                    sysmem_unmap_pde3: 0,
                    fb_backing,
                    phys_handle,
                });
                if hardware_gpu.is_none() {
                    self.next_gpu_va = next;
                }
                alloc_info.h_phys_handle = phys_handle;
                if let Some((_, phys_offset)) = fb_backing {
                    alloc_info.gpu_phys_offset = phys_offset;
                } else if alloc_info.b_contiguous_phys_alloc != 0 {
                    alloc_info.gpu_phys_offset = gpu_va & 0xffff_ffff;
                }
                return Ok(gpu_va);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceMemoryAllocFB` (`nv_uvm_interface.c:333-353`).
    pub fn memory_alloc_fb(
        &mut self,
        va_space: u64,
        length: u64,
        alloc_info: &mut UvmGpuAllocInfo,
    ) -> Result<u64, NvStatus> {
        self.alloc_memory_common(va_space, length, true, None, alloc_info)
    }

    /// `nvUvmInterfaceMemoryAllocSys` (`nv_uvm_interface.c:355-375`).
    pub fn memory_alloc_sys(
        &mut self,
        va_space: u64,
        length: u64,
        alloc_info: &mut UvmGpuAllocInfo,
    ) -> Result<u64, NvStatus> {
        self.alloc_memory_common(va_space, length, false, None, alloc_info)
    }

    pub fn allocate_owned_sysmem(
        &mut self,
        va_space: u64,
        length: u64,
        backing: UvmSysmemBacking,
        alloc_info: &mut UvmGpuAllocInfo,
    ) -> Result<u64, NvStatus> {
        self.alloc_memory_common(va_space, length, false, Some(backing), alloc_info)
    }

    pub fn retire_owned_sysmem(
        &mut self,
        va_space: u64,
        gpu_va: u64,
        retire: impl FnOnce(UvmSysmemBacking, u64, u64) -> bool,
    ) -> bool {
        let Some(slot) = self.allocs.iter_mut().find(|slot| {
            slot.is_some_and(|alloc| {
                alloc.va_space_handle == va_space
                    && alloc.gpu_va == gpu_va
                    && alloc.sysmem.is_some()
            })
        }) else {
            return false;
        };
        let alloc = slot.as_mut().unwrap();
        let unmap_pde3 = alloc.sysmem_unmap_root(&self.address_spaces);
        if retire(alloc.sysmem.unwrap(), alloc.length, unmap_pde3) {
            *slot = None;
        } else {
            alloc.pending_free = true;
            alloc.sysmem_unmap_pde3 = unmap_pde3;
        }
        true
    }

    pub fn reclaim_sysmem(
        &mut self,
        mut reclaim: impl FnMut(UvmSysmemBacking, u64, u64, u64, bool) -> UvmSysmemReclaim,
    ) -> bool {
        let start = self.sysmem_reclaim_cursor;
        let mut resume = None;
        let mut attempts = 0;
        let mut needs_retry = false;
        for index in start..start + self.allocs.len() {
            let index = index % self.allocs.len();
            let slot = &mut self.allocs[index];
            if let Some(alloc) = slot.filter(|alloc| alloc.pending_free)
                && let Some(backing) = alloc.sysmem
            {
                let unmap_pde3 = alloc.sysmem_unmap_root(&self.address_spaces);
                let can_retry = attempts < SYSMEM_RETIRE_ATTEMPTS_PER_PASS;
                let outcome = reclaim(backing, alloc.gpu_va, alloc.length, unmap_pde3, can_retry);
                match outcome {
                    UvmSysmemReclaim::Retried(released) => {
                        attempts += 1;
                        needs_retry |= !released;
                    }
                    UvmSysmemReclaim::Deferred => {
                        resume.get_or_insert(index);
                    }
                    UvmSysmemReclaim::Released | UvmSysmemReclaim::Retained => {}
                }
                if outcome.released() {
                    *slot = None;
                }
            }
        }
        self.sysmem_reclaim_cursor = resume.unwrap_or(start);
        needs_retry || resume.is_some()
    }

    /// `nvUvmInterfaceMemoryFree` (`nv_uvm_interface.c:497-506`).
    pub fn memory_free(&mut self, va_space: u64, gpu_va: u64) -> NvStatus {
        self.memory_free_with(va_space, gpu_va, |_, _| false)
    }

    pub fn memory_free_with(
        &mut self,
        va_space: u64,
        gpu_va: u64,
        in_use: impl FnOnce(u32, core::ops::Range<u64>) -> bool,
    ) -> NvStatus {
        let Some(slot) = find_first_slot(&mut self.allocs, |a| a.matches_handle(va_space, gpu_va))
        else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        let alloc = slot.as_mut().unwrap();
        if alloc
            .fb_memory_backing()
            .is_some_and(|(id, range)| in_use(id, range))
        {
            alloc.pending_free = true;
        } else {
            *slot = None;
        }
        NvStatus::OK
    }

    pub fn reclaim_pending_fb_frees(
        &mut self,
        mut in_use: impl FnMut(u32, core::ops::Range<u64>) -> bool,
    ) -> bool {
        let mut pending = false;
        for slot in &mut self.allocs {
            if let Some(alloc) =
                slot.filter(|alloc| alloc.pending_free && alloc.fb_backing.is_some())
            {
                let (id, range) = alloc.fb_memory_backing().unwrap();
                if in_use(id, range) {
                    pending = true;
                } else {
                    *slot = None;
                }
            }
        }
        pending
    }

    /// `nvUvmInterfaceInitAccessCntrInfo` (`nv_uvm_interface.c:912-932`).
    pub fn init_access_cntr_info(&mut self, device: u64) -> Result<UvmGpuAccessCntrInfo, NvStatus> {
        let g = *self.device_gpu(device)?;
        let (_, _, _, count) =
            arch_uvm_classes_for_chip(g.family, g.gpu_arch, g.gpu_implementation);
        if count == 0 {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        let handle = self.alloc_handle() as u32;
        for slot in self.access_cntrs.iter_mut() {
            if slot.is_none() {
                *slot = Some(AccessCntrSlot {
                    handle,
                    device_handle: device,
                    enabled: false,
                    granularity: 0,
                    threshold: 0,
                });
                return Ok(UvmGpuAccessCntrInfo {
                    access_cntr_buffer_get: ptr::null_mut(),
                    access_cntr_buffer_put: ptr::null_mut(),
                    access_cntr_buffer_full: ptr::null_mut(),
                    hub_intr: ptr::null_mut(),
                    hub_intr_en_set: ptr::null_mut(),
                    hub_intr_en_clear: ptr::null_mut(),
                    access_counter_mask: 1,
                    buffer_address: ptr::null_mut(),
                    buffer_size: 16 * 1024,
                    access_cntr_buffer_handle: handle,
                });
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceDestroyAccessCntrInfo` (`nv_uvm_interface.c:1020-1033`).
    pub fn destroy_access_cntr_info(&mut self, device: u64, handle: u32) -> NvStatus {
        free_first(&mut self.access_cntrs, |c| {
            c.device_handle == device && c.handle == handle
        })
    }

    /// `nvUvmInterfaceEnableAccessCntr` (`nv_uvm_interface.c:934-954`).
    pub fn enable_access_cntr(
        &mut self,
        device: u64,
        handle: u32,
        config: UvmGpuAccessCntrConfig,
    ) -> NvStatus {
        for slot in self.access_cntrs.iter_mut().flatten() {
            if slot.device_handle == device && slot.handle == handle {
                slot.enabled = true;
                slot.granularity = config.granularity;
                slot.threshold = config.threshold;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceDisableAccessCntr` (`nv_uvm_interface.c:1035-1048`).
    pub fn disable_access_cntr(&mut self, device: u64, handle: u32) -> NvStatus {
        for slot in self.access_cntrs.iter_mut().flatten() {
            if slot.device_handle == device && slot.handle == handle {
                slot.enabled = false;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceFlushReplayableFaultBuffer` (`nv_uvm_interface.c:990-1003`).
    pub fn flush_replayable_fault_buffer(&self, device: u64) -> NvStatus {
        match self.device_gpu(device) {
            Ok(_) => NvStatus::OK,
            Err(e) => e,
        }
    }

    /// `nvUvmInterfaceHasPendingNonReplayableFaults` (`nv_uvm_interface.c:970-988`).
    pub fn has_pending_non_replayable_faults(&self, device: u64) -> Result<bool, NvStatus> {
        let _ = self.device_gpu(device)?;
        Ok(false)
    }

    /// `nvUvmInterfaceServiceDeviceInterruptsRM` (`nv_uvm_interface.c:674-690`).
    pub fn service_device_interrupts_rm(&self, device: u64) -> NvStatus {
        match self.device_gpu(device) {
            Ok(_) => NvStatus::OK,
            Err(e) => e,
        }
    }

    /// `nvUvmInterfaceDupAddressSpace` (`nv_uvm_interface.c:268-292`).
    pub fn dup_address_space(
        &mut self,
        device: u64,
        user_client: u32,
        user_va_space: u32,
        owner: BridgeOwner,
    ) -> Result<(u64, UvmGpuAddressSpaceInfo), NvStatus> {
        if user_client == 0 || user_va_space == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let (handle, info) = self.address_space_create(device, 0, 1u64 << 49, false)?;
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == handle {
                slot.user_client = user_client;
                slot.user_va_space = user_va_space;
                slot.owner = owner;
                break;
            }
        }
        Ok((handle, info))
    }

    /// Raises the PMA physical VRAM allocation floor for all GPUs.
    pub fn set_pma_base(&mut self, base: u64) {
        self.pma_floor = self.pma_floor.max(base);
        for gpu in self.gpus.iter_mut().flatten() {
            gpu.raise_pma_floor(base);
        }
    }

    /// Raises the PMA physical VRAM allocation floor for one GPU (by UUID),
    /// allowing 16 GiB and 32 GiB GPUs to keep PMA allocations within their own VRAM.
    pub fn set_gpu_pma_base(&mut self, uuid: &[u8; 16], base: u64) {
        if let Some(idx) = self.find_gpu_index(uuid) {
            if let Some(gpu) = self.gpus[idx].as_mut() {
                gpu.raise_pma_floor(base);
            }
        }
    }

    /// Sets the PMA frame window `[base, limit)` of one GPU (by UUID). `limit` bounds
    /// `pma_alloc_pages` below the RM-internal VRAM pool (`mmu::vram::uvm_pma_layout`).
    pub fn set_gpu_pma_window(&mut self, uuid: &[u8; 16], base: u64, limit: u64) {
        self.set_gpu_pma_base(uuid, base);
        if let Some(idx) = self.find_gpu_index(uuid) {
            if let Some(gpu) = self.gpus[idx].as_mut() {
                gpu.pma_limit = limit;
            }
        }
    }

    /// Returns `(user_client, user_va_space)` for a duped user VA space, or `None` for
    /// UVM-internal VA spaces.
    pub fn vas_user_handles(&self, va_space: u64) -> Option<(u32, u32)> {
        let s = self.address_space_slot(va_space)?;
        if s.user_client != 0 && s.user_va_space != 0 {
            Some((s.user_client, s.user_va_space))
        } else {
            None
        }
    }

    /// [`Self::vas_user_handles`] once `check(owner, client, handle)`, run with the dup-time
    /// owner, gives OK; else its status.
    pub fn vas_user_handles_checked(
        &self,
        va_space: u64,
        check: impl FnOnce(BridgeOwner, u32, u32) -> NvStatus,
    ) -> Result<Option<(u32, u32)>, NvStatus> {
        let Some(s) = self.address_space_slot(va_space) else {
            return Ok(None);
        };
        if s.user_client == 0 || s.user_va_space == 0 {
            return Ok(None);
        }
        bridge_checked(
            check(s.owner, s.user_client, s.user_va_space),
            (s.user_client, s.user_va_space),
        )
    }

    /// The device, original user handles and kernel pin of a duped memory handle after `check` gives OK.
    pub fn duped_handle_info(
        &self,
        duped_handle: u32,
        check: impl FnOnce(BridgeOwner, u32, u32) -> NvStatus,
    ) -> Result<Option<(u64, u32, u32, u32)>, NvStatus> {
        let Some(h) = self
            .duped_handles
            .iter()
            .flatten()
            .find(|h| h.handle == duped_handle)
        else {
            return Ok(None);
        };
        bridge_checked(
            check(h.owner, h.user_client, h.user_object),
            (h.device_handle, h.user_client, h.user_object, h.pin),
        )
    }

    /// The bridge's own VA space handle of a retained channel; it gives no user handle.
    pub fn retained_channel_va_space(&self, retained_channel: u64) -> Option<u64> {
        self.retained_channels
            .iter()
            .flatten()
            .find(|c| c.handle == retained_channel)
            .map(|c| c.va_space_handle)
    }

    /// `(va_space_handle, user_client, user_channel)` of a retained user channel after `check` gives OK.
    pub fn retained_channel_info(
        &self,
        retained_channel: u64,
        check: impl FnOnce(BridgeOwner, u32, u32) -> NvStatus,
    ) -> Result<Option<(u64, u32, u32)>, NvStatus> {
        let Some(c) = self
            .retained_channels
            .iter()
            .flatten()
            .find(|c| c.handle == retained_channel)
        else {
            return Ok(None);
        };
        bridge_checked(
            check(c.owner, c.user_client, c.user_channel),
            (c.va_space_handle, c.user_client, c.user_channel),
        )
    }

    /// Returns the 16-byte GPU UUID for a UVM device handle.
    pub fn device_uuid(&self, device: u64) -> Option<[u8; 16]> {
        self.device_gpu(device).ok().map(|g| g.uuid)
    }

    /// Returns the 16-byte GPU UUID for a registered `gpu_id`.
    pub fn gpu_uuid_by_id(&self, gpu_id: u32) -> Option<[u8; 16]> {
        self.gpus
            .iter()
            .flatten()
            .find(|g| g.desc.gpu_id == gpu_id)
            .map(|g| g.desc.uuid)
    }

    /// `nvUvmInterfaceDupAllocation` (`nv_uvm_interface.c:726-750`).
    pub fn dup_allocation(
        &mut self,
        src_va_space: u64,
        src_address: u64,
        dst_va_space: u64,
        dst_va_alignment: u64,
    ) -> Result<u64, NvStatus> {
        let src = self
            .allocs
            .iter()
            .flatten()
            .find(|a| a.matches_handle(src_va_space, src_address))
            .copied()
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if src.sysmem.is_some() {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: dst_va_alignment.max(4096),
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: src.phys_handle,
            b_unprotected: 0,
        };
        self.alloc_memory_common(dst_va_space, src.length, src.is_vidmem, None, &mut info)
    }

    /// `nvUvmInterfaceDupMemory` (`nv_uvm_interface.c:752-777`).
    pub fn dup_memory(
        &mut self,
        device: u64,
        user_client: u32,
        user_memory: u32,
        owner: BridgeOwner,
        pin: u32,
    ) -> Result<u32, NvStatus> {
        let _ = self.device_gpu(device)?;
        if user_client == 0 || user_memory == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let handle = self.alloc_handle() as u32;
        for slot in self.duped_handles.iter_mut() {
            if slot.is_none() {
                *slot = Some(DupedHandleSlot {
                    handle,
                    device_handle: device,
                    user_client,
                    user_object: user_memory,
                    owner,
                    pin,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceFreeDupedHandle` (`nv_uvm_interface.c:779-792`).
    pub fn free_duped_handle(&mut self, device: u64, duped_handle: u32) -> (NvStatus, u32) {
        match take_first_matching(&mut self.duped_handles, |h| {
            h.device_handle == device && h.handle == duped_handle
        }) {
            Some(h) => (NvStatus::OK, h.pin),
            None => (NV_ERR_INVALID_OBJECT_HANDLE, 0),
        }
    }

    /// `nvUvmInterfaceMemoryCpuMap` (`nv_uvm_interface.c:524-543`).
    pub fn memory_cpu_map(&self, va_space: u64, gpu_va: u64, length: u64) -> Result<u64, NvStatus> {
        if length == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let alloc = self
            .allocs
            .iter()
            .flatten()
            .find(|a| a.matches_handle(va_space, gpu_va))
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if length > alloc.length {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(alloc
            .sysmem
            .map_or(gpu_va, |backing| backing.cpu_ptr as u64))
    }

    /// `nvUvmInterfaceMemoryCpuUnMap` (`nv_uvm_interface.c:545-552`).
    pub fn memory_cpu_unmap(&self, va_space: u64, _cpu_ptr: u64) -> NvStatus {
        if self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// `nvUvmInterfaceRetainChannel` (`nv_uvm_interface.c:1375-1399`).
    pub fn retain_channel(
        &mut self,
        va_space: u64,
        user_client: u32,
        user_channel: u32,
        owner: BridgeOwner,
    ) -> Result<u64, NvStatus> {
        if user_client == 0 || user_channel == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.active_address_space_slot(va_space)?;
        let handle = self.alloc_handle();
        for slot in self.retained_channels.iter_mut() {
            if slot.is_none() {
                *slot = Some(RetainedChannelSlot {
                    handle,
                    va_space_handle: va_space,
                    user_client,
                    user_channel,
                    owner,
                    stopped: false,
                    bound_resources: 0,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceBindChannelResources` (`nv_uvm_interface.c:1401-1419`).
    pub fn bind_channel_resources(&mut self, retained_channel: u64, count: u32) -> NvStatus {
        for slot in self.retained_channels.iter_mut().flatten() {
            if slot.handle == retained_channel {
                slot.bound_resources = count;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceStopChannel` (`nv_uvm_interface.c:1431-1439`).
    pub fn stop_channel(&mut self, retained_channel: u64, _immediate: bool) -> NvStatus {
        for slot in self.retained_channels.iter_mut().flatten() {
            if slot.handle == retained_channel {
                slot.stopped = true;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceReleaseChannel` (`nv_uvm_interface.c:1421-1429`).
    pub fn release_channel(&mut self, retained_channel: u64) -> NvStatus {
        free_first(&mut self.retained_channels, |c| {
            c.handle == retained_channel
        })
    }

    /// `nvUvmInterfacePagingChannelsMap` (`nv_uvm_interface.c:1529-1550`).
    pub fn paging_channels_map(
        &self,
        src_va_space: u64,
        src_address: u64,
        device: u64,
    ) -> Result<u64, NvStatus> {
        let _ = self.device_gpu(device)?;
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == src_va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        Ok(src_address)
    }

    /// `nvUvmInterfacePagingChannelsUnmap` (`nv_uvm_interface.c:1552-1563`).
    pub fn paging_channels_unmap(&self, src_va_space: u64, device: u64) -> NvStatus {
        if self.device_gpu(device).is_err() {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        if self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == src_va_space)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// `nvUvmInterfacePagingChannelPushStream` (`nv_uvm_interface.c:1565-1574`).
    pub fn paging_channel_push_stream(&self, channel: u64, method_stream: &[u8]) -> NvStatus {
        if method_stream.is_empty() || (method_stream.len() & 3) != 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self
            .paging_channels
            .iter()
            .flatten()
            .any(|c| c.handle == channel)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// `nvUvmInterfaceReportNonReplayableFault` (`nv_uvm_interface.c:1467-1478`).
    pub fn report_non_replayable_fault(&self, device: u64) -> NvStatus {
        match self.device_gpu(device) {
            Ok(_) => NvStatus::OK,
            Err(e) => e,
        }
    }

    /// `nvUvmInterfaceGetNonReplayableFaults` (`nv_uvm_interface.c:965-969`).
    pub fn get_non_replayable_faults(&self, device: u64) -> Result<u32, NvStatus> {
        let _ = self.device_gpu(device)?;
        Ok(0)
    }

    /// `nvUvmInterfaceGetPmaObject` (`nv_uvm_interface.c:400-418`).
    pub fn get_pma_object(&self, device: u64) -> Result<u64, NvStatus> {
        let _ = self.device_gpu(device)?;
        Ok(device)
    }

    /// `nvUvmInterfacePmaRegisterEvictionCallbacks` (`nv_uvm_interface.c:420-438`).
    pub fn pma_register_eviction_callbacks(&mut self, cookie: usize) -> NvStatus {
        if cookie == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        self.pma_eviction_cookie = cookie;
        NvStatus::OK
    }

    /// `nvUvmInterfacePmaUnregisterEvictionCallbacks` (`nv_uvm_interface.c:440-448`).
    pub fn pma_unregister_eviction_callbacks(&mut self) {
        self.pma_eviction_cookie = 0;
    }

    /// `nvUvmInterfaceInitFaultInfo` (`nv_uvm_interface.c:849-910`).
    pub fn init_fault_info(&mut self, device: u64) -> Result<(u32, u32), NvStatus> {
        let g = *self.device_gpu(device)?;
        if matches!(g.family, ArchFamily::Maxwell1 | ArchFamily::Maxwell2) {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        if self
            .fault_infos
            .iter()
            .flatten()
            .any(|f| f.device_handle == device)
        {
            return Err(NV_ERR_IN_USE);
        }
        for slot in self.fault_infos.iter_mut() {
            if slot.is_none() {
                let rep = if g.fault_ring_size != 0 {
                    g.fault_ring_size
                } else {
                    64 * 1024
                };
                let non_rep = 16 * 1024;
                *slot = Some(FaultInfoSlot {
                    device_handle: device,
                    replayable_buffer_size: rep,
                    non_replayable_buffer_size: non_rep,
                });
                return Ok((rep, non_rep));
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// Returns `(bar0_vaddr, fault_ring_cpu, fault_buffer_handle)` for a live device.
    pub fn device_live_fault_backing(&self, device: u64) -> Result<(usize, usize, u32), NvStatus> {
        let g = self.device_gpu(device)?;
        Ok((
            g.bar0_vaddr,
            g.fault_ring_cpu,
            (device as u32) | 0x4600_0000,
        ))
    }

    /// Returns `(gpu_id, bar0_vaddr)` for a live device.
    pub fn device_hw_ids(&self, device: u64) -> Option<(u32, usize)> {
        let g = self.device_gpu(device).ok()?;
        Some((g.gpu_id, g.bar0_vaddr))
    }

    /// Associates a live GV100 V2 page directory `(pde3, pde0)` with a UVM VA space.
    pub fn set_vas_hw_pdb(&mut self, va_space: u64, pde3: u64, pde0: u64, lifetime: u64) {
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.default_hw_pde3 = pde3;
                slot.hw_pde0 = pde0;
                slot.hw_engine_lifetime = lifetime;
                return;
            }
        }
    }

    fn address_space_slot(&self, va_space: u64) -> Option<&AddressSpaceSlot> {
        self.address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)
    }

    fn active_address_space_slot(&self, va_space: u64) -> Result<&AddressSpaceSlot, NvStatus> {
        let vas = self
            .address_space_slot(va_space)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if vas.retiring {
            return Err(status::INVALID_STATE);
        }
        Ok(vas)
    }

    pub fn check_address_space_active(&self, va_space: u64) -> Result<(), NvStatus> {
        self.active_address_space_slot(va_space).map(|_| ())
    }

    pub fn vas_hw_lifetime(&self, va_space: u64) -> u64 {
        self.address_space_slot(va_space)
            .map_or(0, |vas| vas.hw_engine_lifetime)
    }

    /// Returns the GPU ID, default vidmem root, and currently installed root.
    pub fn vas_hw_roots(
        &self,
        va_space: u64,
    ) -> Option<(u32, UvmPageDirectoryRoot, UvmPageDirectoryRoot)> {
        let vas = self.address_space_slot(va_space)?;
        let (gpu_id, _) = self.device_hw_ids(vas.device_handle)?;
        Some((gpu_id, vas.default_root(), vas.active_root()))
    }

    /// Returns the vidmem root that owns this VA space's pending PRAMIN recovery.
    pub fn vas_hw_recovery_pde3(&self, va_space: u64) -> u64 {
        self.address_space_slot(va_space)
            .map_or(0, AddressSpaceSlot::vidmem_recovery_pde3)
    }

    /// Returns the last vidmem root for pending PRAMIN page-table cleanup.
    pub fn vas_hw_recovery(&self, va_space: u64) -> Option<(u32, u64)> {
        let vas = self.address_space_slot(va_space)?;
        let (gpu_id, _) = self.device_hw_ids(vas.device_handle)?;
        Some((gpu_id, vas.vidmem_recovery_pde3()))
    }

    /// Returns `(gpu_id, bar0_vaddr, active_vidmem_pde3, hw_pde0)` for PRAMIN callers.
    pub fn vas_hw_info(&self, va_space: u64) -> Option<(u32, usize, u64, u64)> {
        let vas = self.address_space_slot(va_space)?;
        let (gpu_id, bar0) = self.device_hw_ids(vas.device_handle)?;
        Some((gpu_id, bar0, vas.active_vidmem_pde3(), vas.hw_pde0))
    }

    /// Allocates an aligned internal GPU VA inside `[0x1_0000_0000, 0x1_2000_0000)` for GPFIFO.
    pub fn alloc_internal_gpu_va(&self, gpu_id: u32, bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(0x1000);
        if bytes == 0 || !align.is_power_of_two() {
            return None;
        }
        self.find_hardware_va(gpu_id, bytes.checked_add(0xfff)? & !0xfff, align)
    }

    #[inline(never)]
    fn find_hardware_va(&self, gpu_id: u32, bytes: u64, align: u64) -> Option<u64> {
        const PAGE: u64 = 0x1000;
        const CHUNK_WORDS: usize = 32;
        const CHUNK_PAGES: usize = CHUNK_WORDS * 64;
        const CHUNK_BYTES: u64 = (CHUNK_PAGES as u64) * PAGE;

        let first_va = UVM_HW_PDE0_WINDOW_BASE.checked_add(align - 1)? & !(align - 1);
        if first_va.checked_add(bytes)? > UVM_HW_PDE0_WINDOW_END {
            return None;
        }

        let mut bits = [core::hint::black_box(0u64); CHUNK_WORDS];
        let mut free_from = UVM_HW_PDE0_WINDOW_BASE;
        let mut chunk_base = UVM_HW_PDE0_WINDOW_BASE;

        while chunk_base < UVM_HW_PDE0_WINDOW_END {
            let chunk_end = (chunk_base + CHUNK_BYTES).min(UVM_HW_PDE0_WINDOW_END);
            let mut idx = 0usize;
            while idx < CHUNK_WORDS {
                bits[idx] = core::hint::black_box(0);
                idx += 1;
            }
            let mut has_overlap = false;

            let channels = self
                .channels
                .iter()
                .flatten()
                .filter(|channel| channel.hw_gpu_id == gpu_id && channel.hw_gpfifo_bytes != 0)
                .map(|channel| (channel.hw_gpfifo_va, channel.hw_gpfifo_bytes));
            let sysmem = self
                .allocs
                .iter()
                .flatten()
                .filter(|alloc| {
                    alloc
                        .sysmem
                        .is_some_and(|backing| backing.gpu_id == gpu_id && backing.pde0 != 0)
                })
                .map(|alloc| (alloc.gpu_va, alloc.length));

            for (base, length) in channels.chain(sysmem) {
                let limit =
                    base.saturating_add(length.checked_next_multiple_of(PAGE).unwrap_or(u64::MAX));
                let clamped_start = base.max(chunk_base);
                let clamped_end = limit.min(chunk_end);
                if clamped_start >= clamped_end {
                    continue;
                }
                has_overlap = true;
                let start_page = ((clamped_start - chunk_base) >> 12) as usize;
                let end_page = ((clamped_end - chunk_base + 0xfff) >> 12) as usize;
                let first_word = start_page >> 6;
                let last_word = (end_page - 1) >> 6;
                let mut w = first_word;
                while w <= last_word {
                    let lo = if w == first_word { start_page & 63 } else { 0 };
                    let hi = if w == last_word {
                        ((end_page - 1) & 63) + 1
                    } else {
                        64
                    };
                    let mask = (!0u64 >> (64 - (hi - lo))) << lo;
                    bits[w] |= mask;
                    w += 1;
                }
            }

            if !has_overlap {
                let va = free_from.checked_add(align - 1)? & !(align - 1);
                if va.checked_add(bytes)? <= chunk_end {
                    return Some(va);
                }
                chunk_base = chunk_end;
                continue;
            }

            let chunk_pages = ((chunk_end - chunk_base) >> 12) as usize;
            let num_words = chunk_pages.div_ceil(64);
            let mut w = 0usize;
            while w < num_words {
                let word_base = chunk_base + (w as u64) * 64 * PAGE;
                let valid_bits = (chunk_pages - w * 64).min(64) as u32;
                let word = bits[w];
                let mut bit = 0u32;
                while bit < valid_bits {
                    let shifted = word >> bit;
                    if shifted == 0 {
                        let free_end = word_base + u64::from(valid_bits) * PAGE;
                        let va = free_from.checked_add(align - 1)? & !(align - 1);
                        if va.checked_add(bytes)? <= free_end {
                            return Some(va);
                        }
                        break;
                    }
                    let free_pages = shifted.trailing_zeros().min(valid_bits - bit);
                    if free_pages > 0 {
                        let free_end = word_base + u64::from(bit + free_pages) * PAGE;
                        let va = free_from.checked_add(align - 1)? & !(align - 1);
                        if va.checked_add(bytes)? <= free_end {
                            return Some(va);
                        }
                        bit += free_pages;
                        if bit >= valid_bits {
                            break;
                        }
                    }
                    let occ_pages = (word >> bit).trailing_ones().min(valid_bits - bit);
                    bit += occ_pages;
                    free_from = word_base + u64::from(bit) * PAGE;
                }
                w += 1;
            }
            chunk_base = chunk_end;
        }
        None
    }

    fn tsg_slot(&self, tsg: u64) -> Option<(usize, &TsgSlot)> {
        self.tsgs
            .iter()
            .enumerate()
            .find_map(|(i, slot)| slot.as_ref().filter(|t| t.handle == tsg).map(|t| (i, t)))
    }

    fn active_tsg_slot(&self, tsg: u64) -> Result<(usize, &TsgSlot), NvStatus> {
        let (index, slot) = self.tsg_slot(tsg).ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if slot.retiring {
            return Err(status::INVALID_STATE);
        }
        self.active_address_space_slot(slot.va_space_handle)?;
        Ok((index, slot))
    }

    /// Returns `(va_space_handle, gpu_id, bar0_vaddr, hw_pde3, hw_pde0, hw_runlist, hw_tsg_id)`
    /// for an allocating TSG.
    pub fn tsg_hw_info(&self, tsg: u64) -> Option<(u64, u32, usize, u64, u64, u32, u16)> {
        let (idx, t) = self.active_tsg_slot(tsg).ok()?;
        let (gpu_id, bar0, pde3, pde0) = self.vas_hw_info(t.va_space_handle)?;
        // GV100: CE2..CE8 -> runlists 6..=12; CE0/1 -> runlist 0.
        let runlist = if t.engine_index >= 2 && t.engine_index <= 8 {
            t.engine_index + 4
        } else {
            0
        };
        let hw_tsg_id = (32 + idx) as u16;
        Some((
            t.va_space_handle,
            gpu_id,
            bar0,
            pde3,
            pde0,
            runlist,
            hw_tsg_id,
        ))
    }

    /// Assigns live GV100 hardware channel metadata and returns its `(hw_chid, slot_idx)`.
    pub fn channel_set_hw(
        &mut self,
        channel: u64,
        gpu_id: u32,
        runlist: u32,
        hw_tsg_id: u16,
        hw_inst_phys: u64,
        hw_userd_phys: u64,
    ) -> Option<u16> {
        for (idx, slot) in self.channels.iter_mut().enumerate() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    let hw_chid = (64 + idx) as u16;
                    c.hw_gpu_id = gpu_id;
                    c.hw_runlist = runlist;
                    c.hw_tsg_id = hw_tsg_id;
                    c.hw_chid = hw_chid;
                    c.hw_inst_phys = hw_inst_phys;
                    c.hw_userd_phys = hw_userd_phys;
                    return Some(hw_chid);
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn channel_set_gpfifo_mapping(
        &mut self,
        channel: u64,
        gpu_id: u32,
        lifetime: u64,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        bytes: u64,
    ) {
        if let Some(c) = self
            .channels
            .iter_mut()
            .flatten()
            .find(|c| c.handle == channel)
        {
            c.hw_gpu_id = gpu_id;
            c.hw_lifetime = lifetime;
            c.hw_gpfifo_pde3 = pde3;
            c.hw_gpfifo_pde0 = pde0;
            c.hw_gpfifo_va = va_base;
            c.hw_gpfifo_bytes = bytes;
        }
    }

    pub fn mark_channel_retiring(&mut self, channel: u64) {
        if let Some(c) = self
            .channels
            .iter_mut()
            .flatten()
            .find(|c| c.handle == channel)
        {
            c.hw_retiring = true;
        }
    }

    pub fn channel_clear_hw_bind(&mut self, channel: u64) {
        if let Some(c) = self
            .channels
            .iter_mut()
            .flatten()
            .find(|c| c.handle == channel)
        {
            c.hw_inst_phys = 0;
            c.hw_userd_phys = 0;
            c.hw_runlist = 0;
            c.hw_tsg_id = 0;
            c.hw_chid = 0;
        }
    }

    pub fn channel_hw_lifetime(&self, channel: u64) -> u64 {
        self.channel_slot_index(channel)
            .and_then(|idx| self.channels[idx])
            .map_or(0, |c| c.hw_lifetime)
    }

    pub fn channel_gpfifo_mapping(&self, channel: u64) -> Option<(u32, u64, u64, u64, u64, u64)> {
        let c = self
            .channels
            .iter()
            .flatten()
            .find(|c| c.handle == channel && c.hw_gpfifo_bytes != 0)?;
        let active_pde3 = self
            .tsgs
            .iter()
            .flatten()
            .find(|t| t.handle == c.tsg_handle)
            .and_then(|t| self.address_space_slot(t.va_space_handle))
            .map_or(0, AddressSpaceSlot::active_vidmem_pde3);
        Some((
            c.hw_gpu_id,
            c.hw_gpfifo_pde3,
            active_pde3,
            c.hw_gpfifo_pde0,
            c.hw_gpfifo_va,
            c.hw_gpfifo_bytes,
        ))
    }

    pub fn channel_clear_gpfifo_mapping(&mut self, channel: u64) {
        if let Some(c) = self
            .channels
            .iter_mut()
            .flatten()
            .find(|c| c.handle == channel)
        {
            c.hw_gpfifo_pde3 = 0;
            c.hw_gpfifo_pde0 = 0;
            c.hw_gpfifo_va = 0;
            c.hw_gpfifo_bytes = 0;
        }
    }

    /// Returns the deterministic `hw_chid` (`64 + slot_idx`) for a channel handle.
    pub fn channel_hw_chid(&self, channel: u64) -> Option<u16> {
        self.channel_slot_index(channel).map(|i| (64 + i) as u16)
    }

    /// Returns `(hw_gpu_id, hw_runlist, hw_tsg_id, hw_chid)` for a channel handle if hardware-bound.
    pub fn channel_hw_info(&self, channel: u64) -> Option<(u32, u32, u16, u16)> {
        self.channels.iter().flatten().find_map(|c| {
            if c.handle == channel && c.hw_inst_phys != 0 {
                Some((c.hw_gpu_id, c.hw_runlist, c.hw_tsg_id, c.hw_chid))
            } else {
                None
            }
        })
    }

    /// Returns the next channel handle belonging to `tsg` (for FFI hardware unbind before destroy).
    pub fn next_channel_in_tsg(&self, tsg: u64) -> Option<u64> {
        self.channels
            .iter()
            .flatten()
            .find(|c| c.tsg_handle == tsg)
            .map(|c| c.handle)
    }

    pub fn next_channel_in_va_space(&self, va_space: u64) -> Option<u64> {
        self.channels
            .iter()
            .flatten()
            .find(|c| self.tsg_in_scope(c.tsg_handle, UvmChannelScope::AddressSpace(va_space)))
            .map(|c| c.handle)
    }

    /// Returns the next channel handle belonging to any VA space under `device`.
    pub fn next_channel_in_device(&self, device: u64) -> Option<u64> {
        self.address_spaces
            .iter()
            .flatten()
            .filter(|vas| vas.device_handle == device)
            .find_map(|vas| self.next_channel_in_va_space(vas.handle))
    }

    /// Returns the next channel handle belonging to any device under `session`.
    pub fn next_channel_in_session(&self, session: u64) -> Option<u64> {
        self.devices
            .iter()
            .flatten()
            .filter(|d| d.session_handle == session)
            .find_map(|d| self.next_channel_in_device(d.handle))
    }

    /// Collects all non-retiring hardware-bound channels on `(gpu_id, lifetime, runlist)` into `out`.
    pub fn collect_runlist_channels(
        &self,
        gpu_id: u32,
        lifetime: u64,
        runlist: u32,
        out: &mut [(u16, u16, u64, u64)],
    ) -> usize {
        self.collect_runlist_channels_excluding(gpu_id, lifetime, runlist, 0, out)
    }

    /// Collects all non-retiring hardware-bound channels on `(gpu_id, lifetime, runlist)` except `exclude_channel`
    /// (`0` excludes none), allowing hardware runlist removal before the channel's registry
    /// entry is dropped.
    pub fn collect_runlist_channels_excluding(
        &self,
        gpu_id: u32,
        lifetime: u64,
        runlist: u32,
        exclude_channel: u64,
        out: &mut [(u16, u16, u64, u64)],
    ) -> usize {
        let mut n = 0usize;
        for c in self.channels.iter().flatten() {
            if c.handle != exclude_channel
                && !c.hw_retiring
                && c.hw_inst_phys != 0
                && c.hw_gpu_id == gpu_id
                && c.hw_lifetime == lifetime
                && c.hw_runlist == runlist
                && n < out.len()
            {
                out[n] = (c.hw_tsg_id, c.hw_chid, c.hw_inst_phys, c.hw_userd_phys);
                n += 1;
            }
        }
        n
    }

    /// Collects all hardware instance-block VRAM physical addresses belonging to `va_space`.
    pub fn collect_vas_channel_insts(&self, va_space: u64, out: &mut [u64]) -> usize {
        let mut n = 0usize;
        for c in self.channels.iter().flatten() {
            if c.hw_inst_phys == 0 {
                continue;
            }
            let in_vas = self
                .tsgs
                .iter()
                .flatten()
                .any(|t| t.handle == c.tsg_handle && t.va_space_handle == va_space);
            if in_vas && n < out.len() {
                out[n] = c.hw_inst_phys;
                n += 1;
            }
        }
        n
    }

    /// `nvUvmInterfaceDestroyFaultInfo` (`nv_uvm_interface.c:956-968`).
    pub fn destroy_fault_info(&mut self, device: u64) -> NvStatus {
        free_first(&mut self.fault_infos, |f| f.device_handle == device)
    }

    /// `nvUvmInterfaceGetExternalAllocPtes` (`nv_uvm_interface.c:1323-1347`).
    pub fn get_external_alloc_ptes(
        &self,
        va_space: u64,
        duped_handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<u32, NvStatus> {
        if size == 0 || (offset & 0xfff) != 0 || (size & 0xfff) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        if !self
            .duped_handles
            .iter()
            .flatten()
            .any(|h| h.handle == duped_handle)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        Ok((size >> 12) as u32)
    }

    /// `nvUvmInterfaceGetExternalAllocPhysAddrs` (`nv_uvm_interface.c:1349-1373`).
    pub fn get_external_alloc_phys_addrs(
        &self,
        va_space: u64,
        duped_handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<u64, NvStatus> {
        let _ = self.get_external_alloc_ptes(va_space, duped_handle, offset, size)?;
        Ok(0x200_0000 + offset)
    }

    /// `nvUvmInterfaceGetChannelResourcePtes` (`nv_uvm_interface.c:1441-1465`).
    pub fn get_channel_resource_ptes(
        &self,
        va_space: u64,
        resource_descriptor: u64,
        offset: u64,
        size: u64,
    ) -> Result<u32, NvStatus> {
        if resource_descriptor == 0 || size == 0 || (offset & 0xfff) != 0 || (size & 0xfff) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        Ok((size >> 12) as u32)
    }

    fn fb_allocation_extents(
        allocs: &[Option<MemoryAllocSlot>],
        gpu_id: u32,
    ) -> impl Iterator<Item = (u64, u64)> + '_ {
        allocs
            .iter()
            .flatten()
            .filter_map(MemoryAllocSlot::fb_memory_backing)
            .filter(move |(id, _)| *id == gpu_id)
            .map(|(_, range)| (range.start, range.end))
    }

    /// `nvUvmInterfacePmaAllocPages` (`nv_uvm_interface.c:450-474`).
    pub fn pma_alloc_pages(&mut self, pma: u64, page_size: u64, out_pages: &mut [u64]) -> NvStatus {
        let Ok(gpu_index) = self.device_slot(pma).map(|device| device.gpu_index) else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        let Some(gpu) = self.gpus[gpu_index].as_ref() else {
            return NV_ERR_GPU_UUID_NOT_FOUND;
        };
        if !page_size.is_power_of_two() || out_pages.is_empty() {
            return NvStatus::INVALID_ARGUMENT;
        }
        // The configured PMA window ends below the RM-internal VRAM pool, or is off (0).
        let limit = NonZeroU64::new(gpu.desc.fb_size_bytes)
            .map_or(u64::MAX, NonZeroU64::get)
            .min(gpu.pma_limit);
        if limit <= gpu.pma_floor {
            return NV_ERR_INSUFFICIENT_RESOURCES;
        }
        let base = gpu
            .pma_next_phys
            .checked_next_multiple_of(page_size)
            .unwrap_or(limit)
            .min(limit);
        let search = [
            PmaSearchSpan::new(base, limit),
            PmaSearchSpan::new(gpu.pma_floor, base),
        ];
        let mut extent_count = 0;
        for extent in Self::fb_allocation_extents(&self.allocs, gpu.desc.gpu_id) {
            self.pma_fb_scratch[extent_count] = extent;
            extent_count += 1;
        }
        let fb_extents = &mut self.pma_fb_scratch[..extent_count];
        heapsort_by_key(fb_extents, |&(start, _)| start);

        let mut bounds = search;
        let mut remaining = out_pages.len();
        while remaining != 0 {
            let Some((_, count, _)) =
                self.pma
                    .next_pma_run(gpu_index, &mut bounds, fb_extents, page_size, remaining)
            else {
                return NV_ERR_INSUFFICIENT_RESOURCES;
            };
            remaining -= count;
        }
        // Each live page can become its own run after arbitrary frees. Reserve that space at allocation.
        if !self.pma.reserve_split_slots(out_pages.len()) {
            return NV_ERR_INSUFFICIENT_RESOURCES;
        }
        let mut bounds = search;
        let mut written = 0;
        let mut cursor = base;
        while written < out_pages.len() {
            let (start, count, prev) = self
                .pma
                .next_pma_run(
                    gpu_index,
                    &mut bounds,
                    fb_extents,
                    page_size,
                    out_pages.len() - written,
                )
                .unwrap();
            cursor = start + count as u64 * page_size;
            self.pma
                .allocate_run(gpu_index, prev, start, cursor, page_size);
            for (index, page) in out_pages[written..written + count].iter_mut().enumerate() {
                *page = start + index as u64 * page_size;
            }
            written += count;
        }
        self.gpus[gpu_index].as_mut().unwrap().pma_next_phys = cursor;
        NvStatus::OK
    }

    /// `nvUvmInterfacePmaPinPages` (`nv_uvm_interface.c:476-495`).
    pub fn pma_pin_pages(&self, pma: u64, pages: &[u64], page_size: u64) -> NvStatus {
        if self.device_gpu(pma).is_err() {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        if page_size == 0 || !page_size.is_power_of_two() || pages.is_empty() {
            return NvStatus::INVALID_ARGUMENT;
        }
        NvStatus::OK
    }

    /// `nvUvmInterfacePmaFreePages` (`nv_uvm_interface.c:510-522`).
    pub fn pma_free_pages(&mut self, pma: u64, pages: &[u64], page_size: u64) -> NvStatus {
        let Ok(gpu_index) = self.device_slot(pma).map(|device| device.gpu_index) else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        if self.gpus[gpu_index].is_none() {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        if !page_size.is_power_of_two() {
            return NvStatus::INVALID_ARGUMENT;
        }
        self.pma.free_pages(gpu_index, pages, page_size);
        NvStatus::OK
    }

    pub fn clear_storage(&mut self) {
        self.release_session_completions();
        self.pma.clear();
    }

    /// `nvUvmInterfaceCslInitContext` (`nv_uvm_interface.c:1584-1612`).
    pub fn csl_init_context(&mut self, channel: u64) -> Result<u64, NvStatus> {
        if !self.conf_computing_enabled {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        if !self.channels.iter().flatten().any(|c| c.handle == channel) {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let handle = self.alloc_handle();
        for slot in self.csl_contexts.iter_mut() {
            if slot.is_none() {
                *slot = Some(CslContextSlot {
                    handle,
                    channel_handle: channel,
                    key_rotation_id: 1,
                    iv_counter: 1,
                    message_pool_remaining: 1u64 << 32,
                    bytes_encrypted: 0,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceDeinitCslContext` (`nv_uvm_interface.c:1614-1620`).
    pub fn deinit_csl_context(&mut self, csl_ctx: u64) -> NvStatus {
        free_first(&mut self.csl_contexts, |c| c.handle == csl_ctx)
    }

    /// `nvUvmInterfaceCslRotateKey` (`nv_uvm_interface.c:1622-1638`).
    pub fn csl_rotate_key(&mut self, ctx_handles: &[u64]) -> NvStatus {
        if ctx_handles.is_empty() {
            return NvStatus::INVALID_ARGUMENT;
        }
        for &h in ctx_handles {
            let Some(slot) = self
                .csl_contexts
                .iter_mut()
                .flatten()
                .find(|c| c.handle == h)
            else {
                return NV_ERR_INVALID_OBJECT_HANDLE;
            };
            slot.key_rotation_id = slot.key_rotation_id.wrapping_add(1);
            slot.iv_counter = 1;
            slot.message_pool_remaining = 1u64 << 32;
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslRotateIv` (`nv_uvm_interface.c:1640-1650`).
    pub fn csl_rotate_iv(&mut self, csl_ctx: u64) -> NvStatus {
        let Some(slot) = self
            .csl_contexts
            .iter_mut()
            .flatten()
            .find(|c| c.handle == csl_ctx)
        else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        slot.iv_counter = slot.iv_counter.wrapping_add(1);
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslIncrementIv` (`nv_uvm_interface.c:1726-1738`).
    pub fn csl_increment_iv(&mut self, csl_ctx: u64, increment: u64) -> Result<u64, NvStatus> {
        let Some(slot) = self
            .csl_contexts
            .iter_mut()
            .flatten()
            .find(|c| c.handle == csl_ctx)
        else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        slot.iv_counter = slot.iv_counter.wrapping_add(increment);
        Ok(slot.iv_counter)
    }

    /// `nvUvmInterfaceCslQueryMessagePool` (`nv_uvm_interface.c:1713-1724`).
    pub fn csl_query_message_pool(&self, csl_ctx: u64) -> Result<u64, NvStatus> {
        let slot = self
            .csl_contexts
            .iter()
            .flatten()
            .find(|c| c.handle == csl_ctx)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        Ok(slot.message_pool_remaining)
    }

    /// `nvUvmInterfaceCslLogEncryption` (`nv_uvm_interface.c:1740-1751`).
    pub fn csl_log_encryption(&mut self, csl_ctx: u64, buffer_size: u32) -> NvStatus {
        let Some(slot) = self
            .csl_contexts
            .iter_mut()
            .flatten()
            .find(|c| c.handle == csl_ctx)
        else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        slot.bytes_encrypted = slot.bytes_encrypted.saturating_add(u64::from(buffer_size));
        slot.message_pool_remaining = slot.message_pool_remaining.saturating_sub(1);
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslEncrypt` (`nv_uvm_interface.c:1652-1669`).
    pub fn csl_encrypt(&mut self, csl_ctx: u64, input: &[u8], output: &mut [u8]) -> NvStatus {
        if input.len() != output.len() {
            return NvStatus::INVALID_ARGUMENT;
        }
        let status = self.csl_log_encryption(csl_ctx, input.len() as u32);
        if status != NvStatus::OK {
            return status;
        }
        for (o, &i) in output.iter_mut().zip(input.iter()) {
            *o = core::hint::black_box(i);
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslDecrypt` (`nv_uvm_interface.c:1671-1697`).
    pub fn csl_decrypt(&self, csl_ctx: u64, input: &[u8], output: &mut [u8]) -> NvStatus {
        if input.len() != output.len() {
            return NvStatus::INVALID_ARGUMENT;
        }
        if !self
            .csl_contexts
            .iter()
            .flatten()
            .any(|c| c.handle == csl_ctx)
        {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        for (o, &i) in output.iter_mut().zip(input.iter()) {
            *o = core::hint::black_box(i);
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslSign` (`nv_uvm_interface.c:1699-1711`).
    pub fn csl_sign(&self, csl_ctx: u64, _input: &[u8], auth_tag: &mut [u8; 16]) -> NvStatus {
        if !self
            .csl_contexts
            .iter()
            .flatten()
            .any(|c| c.handle == csl_ctx)
        {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        for b in auth_tag.iter_mut() {
            *b = core::hint::black_box(0);
        }
        NvStatus::OK
    }

    /// R620 `nvUvmInterfaceAccessBitsBufAlloc`: allocates a tracked per-GPU access-bits
    /// buffer slot (`NVC763` / `MMU_VIDMEM_ACCESS_BIT_BUFFER` semantics), released on
    /// `access_bits_buf_free`, `device_destroy`, or `session_destroy`.
    pub fn access_bits_buf_alloc(&mut self, device: u64) -> Result<u64, NvStatus> {
        let fb_size_bytes = self.device_gpu(device)?.fb_size_bytes;
        // R620 stores this handle in NvHandle (NvU32). Reject before consuming a
        // handle or creating a slot once the shared counter leaves that range.
        if self.next_handle > u32::MAX as u64 {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        }
        let handle = self.alloc_handle();
        let total_64k_pages = fb_size_bytes / 0x10000;
        let active_bits = if total_64k_pages == 0 {
            (UVM_ACCESS_BITS_WORDS * 64) as u64
        } else {
            total_64k_pages.min((UVM_ACCESS_BITS_WORDS * 64) as u64)
        };
        for slot in self.access_bits_bufs.iter_mut() {
            if !slot.in_use {
                slot.in_use = true;
                slot.hw_populated = false;
                slot.gsp_backed = false;
                slot.gsp_session_gen = 0;
                slot.handle = handle;
                slot.device_handle = device;
                slot.dirty_bits = false;
                slot.granularity = 0; // NVC763_CTRL_VIDMEM_ACCESS_BIT_BUFFER_GRANULARITY_64KB
                for i in 0..UVM_ACCESS_BITS_WORDS {
                    let word_start = (i as u64) * 64;
                    let mask = if active_bits <= word_start {
                        0u64
                    } else if active_bits - word_start >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << (active_bits - word_start)) - 1
                    };
                    slot.enabled_mask[i] = core::hint::black_box(mask);
                    slot.live_bits[i] = core::hint::black_box(0u64);
                    slot.accumulated_bits[i] = core::hint::black_box(0u64);
                    slot.prev_bits[i] = core::hint::black_box(0u64);
                }
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    pub fn access_bits_buf_set_gsp_backed(
        &mut self,
        device: u64,
        handle: u64,
        generation: u64,
    ) -> bool {
        if let Some(slot) = self
            .access_bits_bufs
            .iter_mut()
            .find(|slot| slot.in_use && slot.handle == handle && slot.device_handle == device)
        {
            slot.gsp_backed = true;
            slot.gsp_session_gen = generation;
            return true;
        }
        false
    }

    pub fn access_bits_buf_is_gsp_backed(&self, device: u64, handle: u64) -> bool {
        self.access_bits_buf_gsp_owner(device, handle).is_some()
    }

    pub fn access_bits_buf_gsp_owner(&self, device: u64, handle: u64) -> Option<(u32, u64)> {
        let (gpu_id, _) = self.device_hw_ids(device)?;
        self.access_bits_bufs
            .iter()
            .find(|slot| {
                slot.in_use
                    && slot.handle == handle
                    && slot.device_handle == device
                    && slot.gsp_backed
            })
            .map(|slot| (gpu_id, slot.gsp_session_gen))
    }

    /// Collects `(gpu_id, gsp_session_gen, handle_u32)` triples for all GSP-backed access-bits
    /// buffer slots owned by `device`.
    pub fn collect_access_bits_bufs_for_device(
        &self,
        device: u64,
        out: &mut [core::mem::MaybeUninit<(u32, u64, u32)>; MAX_UVM_ACCESS_BITS_BUFS],
    ) -> usize {
        let Some((gpu_id, _)) = self.device_hw_ids(device) else {
            return 0;
        };
        let mut n = 0usize;
        for slot in self.access_bits_bufs.iter() {
            if slot.in_use && slot.gsp_backed && slot.device_handle == device && n < out.len() {
                out[n].write((gpu_id, slot.gsp_session_gen, slot.handle as u32));
                n += 1;
            }
        }
        n
    }

    /// Collects `(gpu_id, gsp_session_gen, handle_u32)` triples for all GSP-backed access-bits
    /// buffer slots owned by `session`.
    pub fn collect_access_bits_bufs_for_session(
        &self,
        session: u64,
        out: &mut [core::mem::MaybeUninit<(u32, u64, u32)>; MAX_UVM_ACCESS_BITS_BUFS],
    ) -> usize {
        let mut n = 0usize;
        for slot in self.access_bits_bufs.iter() {
            if !slot.in_use || !slot.gsp_backed || n >= out.len() {
                continue;
            }
            let dev_in_session = self
                .devices
                .iter()
                .flatten()
                .any(|d| d.handle == slot.device_handle && d.session_handle == session);
            if dev_in_session {
                if let Some((gpu_id, _)) = self.device_hw_ids(slot.device_handle) {
                    out[n].write((gpu_id, slot.gsp_session_gen, slot.handle as u32));
                    n += 1;
                }
            }
        }
        n
    }

    /// Validates that `(device, handle)` refers to an active allocated access-bits buffer slot.
    pub fn access_bits_buf_has_slot(&self, device: u64, handle: u64) -> NvStatus {
        if handle == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        if self
            .access_bits_bufs
            .iter()
            .any(|slot| slot.in_use && slot.handle == handle && slot.device_handle == device)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// Reads the allocation metadata (`dirty_bits`, `granularity`, `enabled_mask`) for an
    /// allocated access-bits buffer slot, matching `nvGpuOpsAccessBitsBufAlloc` output fields.
    pub fn access_bits_buf_get_info(
        &self,
        device: u64,
        handle: u64,
        dirty_out: &mut bool,
        granularity_out: &mut u32,
        enabled_mask_out: &mut [u64; UVM_ACCESS_BITS_WORDS],
    ) -> NvStatus {
        if handle == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        for slot in self.access_bits_bufs.iter() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                *dirty_out = slot.dirty_bits;
                *granularity_out = slot.granularity;
                for i in 0..UVM_ACCESS_BITS_WORDS {
                    enabled_mask_out[i] = core::hint::black_box(slot.enabled_mask[i]);
                }
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// Updates a live 64-bit word in an allocated access-bits buffer slot (used by MMU/BAR0
    /// access-bit readers and deterministic parity tests).
    pub fn access_bits_buf_set_live_word(
        &mut self,
        device: u64,
        handle: u64,
        word_idx: usize,
        bits: u64,
    ) -> NvStatus {
        if handle == 0 || word_idx >= UVM_ACCESS_BITS_WORDS {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                slot.live_bits[word_idx] = bits;
                slot.hw_populated = true;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// R620 `nvUvmInterfaceAccessBitsBufFree`: releases a tracked access-bits buffer slot.
    pub fn access_bits_buf_free(&mut self, device: u64, handle: u64) -> NvStatus {
        if handle == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                slot.in_use = false;
                slot.gsp_backed = false;
                slot.gsp_session_gen = 0;
                slot.handle = 0;
                slot.device_handle = 0;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// R620 `nvUvmInterfaceAccessBitsDump`: executes `NVC763_CTRL_CMD_VIDMEM_ACCESS_BIT_DUMP`
    /// semantics (`AGGREGATE` = 0, `DIFF` = 1, `CURRENT` = 2) over the 64-word access-bit
    /// vector masked by `enabled_mask`, returning the total number of set bits in the snapshot.
    pub fn access_bits_buf_dump(
        &mut self,
        device: u64,
        handle: u64,
        mode: u32,
        mut out_bits: Option<&mut [u64; UVM_ACCESS_BITS_WORDS]>,
    ) -> Result<u32, NvStatus> {
        if handle == 0 || mode > UVM_ACCESS_BITS_DUMP_MODE_CURRENT {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let _ = self.device_gpu(device)?;
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                if !slot.hw_populated {
                    return Err(NV_ERR_NOT_SUPPORTED);
                }
                let mut total_set_bits: u32 = 0;
                for i in 0..UVM_ACCESS_BITS_WORDS {
                    let masked = slot.live_bits[i] & slot.enabled_mask[i];
                    let word = match mode {
                        UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE => {
                            slot.accumulated_bits[i] |= masked;
                            slot.prev_bits[i] = masked;
                            slot.accumulated_bits[i]
                        }
                        UVM_ACCESS_BITS_DUMP_MODE_DIFF => {
                            let diff = masked & !slot.prev_bits[i];
                            slot.prev_bits[i] = masked;
                            diff
                        }
                        UVM_ACCESS_BITS_DUMP_MODE_CURRENT => {
                            slot.accumulated_bits[i] = core::hint::black_box(0u64);
                            slot.prev_bits[i] = masked;
                            masked
                        }
                        _ => return Err(NvStatus::INVALID_ARGUMENT),
                    };
                    if let Some(ref mut out) = out_bits {
                        out[i] = core::hint::black_box(word);
                    }
                    total_set_bits = total_set_bits.saturating_add(word.count_ones());
                }
                return Ok(total_set_bits);
            }
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    /// R620 `nvUvmInterfaceRegisterUvmEvents`: registers UVM event callbacks (`cookie != 0`).
    pub fn register_uvm_events(&mut self, cookie: usize) -> NvStatus {
        if cookie == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self.uvm_events_cookie == 0 {
            self.uvm_events_cookie = cookie;
        }
        NvStatus::OK
    }

    /// R620 `nvUvmInterfaceDeRegisterUvmEvents`: unregisters UVM event callbacks.
    pub fn deregister_uvm_events(&mut self) {
        self.uvm_events_cookie = 0;
    }
}

/// Returns the exact bare-metal BAR0 offsets for `(TIME_0, TIME_1)`.
/// - Kepler (470 RM architectures `0xe0`, `0xf0`, `0x100`): `(0x9400, 0x9410)`.
///   The 470 `_nv021754rm` legacy branch returns that pair; its `_nv028464rm`
///   (`arch > 0x15f`) and `_nv028465rm` (`arch > 0x13f`) predicates are both
///   false for Kepler. See `analysis/closed-driver-470/evidence/Kepler470UsermodeTimeOffsets.txt`.
/// - Maxwell / Pascal (580 `arch < 0x140`): `(0x9400, 0x9410)`
///   (`NV_PTIMER_TIME_0/1`, matching 580 `_nv029315rm`).
/// - Volta (`0x140 <= arch < 0x160`): `(0x81_0080, 0x81_0084)` (`VOLTA_USERMODE_A + 0x80/0x84`)
/// - Turing / Ampere / Ada / Hopper / Blackwell (`arch >= 0x160`):
///   `(0x00bb_0080, 0x00bb_0084)` (`NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET (0xb8_0000) + 0x30080/0x30084`).
pub const fn usermode_time_bar0_offsets(family: ArchFamily) -> (u64, u64) {
    match family {
        ArchFamily::Kepler | ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => {
            (0x9400, 0x9410)
        }
        ArchFamily::Volta => (0x0081_0080, 0x0081_0084),
        ArchFamily::Turing
        | ArchFamily::Ampere
        | ArchFamily::Ada
        | ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => (0x00bb_0080, 0x00bb_0084),
    }
}

/// Clears the first slot of `slots` whose object `matches`: `OK`, or `NV_ERR_INVALID_OBJECT_HANDLE` when none does.
/// The shared body of the interface's destroy and free calls, which drop one tracked object by its handle.
fn free_first<T: Copy>(slots: &mut [Option<T>], matches: impl Fn(T) -> bool) -> NvStatus {
    take_first_matching(slots, matches).map_or(NV_ERR_INVALID_OBJECT_HANDLE, |_| NvStatus::OK)
}

fn take_first_matching<T: Copy>(slots: &mut [Option<T>], matches: impl Fn(T) -> bool) -> Option<T> {
    find_first_slot(slots, matches).and_then(Option::take)
}

fn find_first_slot<T: Copy>(
    slots: &mut [Option<T>],
    matches: impl Fn(T) -> bool,
) -> Option<&mut Option<T>> {
    slots.iter_mut().find(|slot| slot.is_some_and(&matches))
}

#[cfg(test)]
mod tests {
    extern crate std;
    type UvmInterfaceRegistry = super::UvmInterfaceRegistry<TestPmaStorage>;

    impl UvmInterfaceRegistry {
        fn new(ats: bool, confidential: bool) -> Self {
            Self::with_storage(ats, confidential, TestPmaStorage::default())
        }
    }

    use super::*;
    use crate::gpu::multi_gpu::{arch_nvlink_uvm_type, nvlink_line_rate_mbps};

    #[test]
    fn duped_memory_rechecks_user_handles_and_returns_its_pin() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x31; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (session, _) = reg.session_create().unwrap();
        let dev = reg.device_create(session, &uuid).unwrap();
        let other = reg.device_create(session, &uuid).unwrap();
        let owner = BridgeOwner {
            pid: 41,
            admin: false,
            client_pid: 27,
            object_id: 0,
        };
        let (client, object, pin) = (0x123, 0x234, 0x345);
        assert_eq!(
            reg.dup_memory(dev, 0, object, owner, pin),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            reg.dup_memory(dev, client, 0, owner, pin),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        let dup = reg.dup_memory(dev, client, object, owner, pin).unwrap();
        let refused = crate::uvm::status::OTHER_DEVICE_FOUND;
        assert_eq!(reg.duped_handle_info(dup, |_, _, _| refused), Err(refused));
        assert_eq!(
            reg.duped_handle_info(dup, |o, c, h| {
                assert_eq!((o, c, h), (owner, client, object));
                NvStatus::OK
            }),
            Ok(Some((dev, client, object, pin)))
        );
        assert_eq!(
            reg.free_duped_handle(other, dup),
            (NV_ERR_INVALID_OBJECT_HANDLE, 0)
        );
        assert_eq!(reg.free_duped_handle(dev, dup), (NvStatus::OK, pin));
        assert_eq!(
            reg.free_duped_handle(dev, dup),
            (NV_ERR_INVALID_OBJECT_HANDLE, 0)
        );
        assert_eq!(
            reg.duped_handle_info(dup, |_, _, _| panic!("freed slot")),
            Ok(None)
        );
    }

    #[test]
    fn destroying_devices_and_sessions_returns_only_their_live_pins() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x32; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (session, _) = reg.session_create().unwrap();
        let (other, _) = reg.session_create().unwrap();
        let first = reg.device_create(session, &uuid).unwrap();
        let second = reg.device_create(session, &uuid).unwrap();
        let third = reg.device_create(other, &uuid).unwrap();
        for (dev, pin) in [
            (first, 10),
            (first, 0),
            (second, 20),
            (third, 30),
            (second, 21),
        ] {
            reg.dup_memory(dev, 1, 2, BridgeOwner::default(), pin)
                .unwrap();
        }
        let mut released = std::vec::Vec::new();
        reg.device_destroy(first, |pin| released.push(pin));
        assert_eq!(released, [10]);
        reg.device_destroy(first, |_| panic!("device already destroyed"));
        assert_eq!(
            reg.session_destroy(session, |pin| released.push(pin)),
            NvStatus::OK
        );
        released.sort_unstable();
        assert_eq!(released, [10, 20, 21]);
        assert_eq!(
            reg.session_destroy(session, |_| panic!("session already destroyed")),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(
            reg.session_destroy(other, |pin| released.push(pin)),
            NvStatus::OK
        );
        assert_eq!(released, [10, 20, 21, 30]);
    }

    struct TestTeardownLocks<'a> {
        api_held: bool,
        node_held: bool,
        node_available: bool,
        waited_for_node: bool,
        events: &'a core::cell::RefCell<std::vec::Vec<&'static str>>,
    }

    impl TeardownLocks for TestTeardownLocks<'_> {
        fn api_lock(&mut self) {
            assert!(
                !self.node_held,
                "node lock held while acquiring the API lock"
            );
            assert!(!self.api_held);
            self.api_held = true;
            self.events.borrow_mut().push("api_lock");
        }

        fn api_unlock(&mut self) {
            assert!(self.api_held);
            self.api_held = false;
            self.events.borrow_mut().push("api_unlock");
        }

        fn node_lock(&mut self) {
            assert!(
                !self.api_held,
                "API lock held while acquiring the node lock"
            );
            assert!(!self.node_held);
            self.waited_for_node = !self.node_available;
            self.node_held = true;
            self.events.borrow_mut().push("node_lock");
        }

        fn node_unlock(&mut self) {
            assert!(self.node_held);
            self.node_held = false;
            self.events.borrow_mut().push("node_unlock");
        }
    }

    const USER_TEARDOWN_ORDER: &[&str] = &[
        "api_lock",
        "snapshot",
        "api_unlock",
        "node_lock",
        "rm",
        "node_unlock",
        "api_lock",
        "bridge",
        "api_unlock",
    ];

    fn assert_teardown_order(node_available: bool, handle: Option<u32>, expected: &[&str]) {
        let events = core::cell::RefCell::new(std::vec::Vec::new());
        let mut locks = TestTeardownLocks {
            api_held: false,
            node_held: false,
            node_available,
            waited_for_node: false,
            events: &events,
        };
        let result = run_teardown(
            &mut locks,
            || {
                events.borrow_mut().push("snapshot");
                handle
            },
            |saved_handle| {
                assert_eq!(Some(saved_handle), handle);
                events.borrow_mut().push("rm");
            },
            || {
                events.borrow_mut().push("bridge");
                NV_ERR_INVALID_OBJECT_HANDLE
            },
        );
        assert_eq!(result, NV_ERR_INVALID_OBJECT_HANDLE);
        assert_eq!(events.borrow().as_slice(), expected);
        assert_eq!(locks.waited_for_node, handle.is_some() && !node_available);
        assert!(!locks.api_held && !locks.node_held);
    }

    #[test]
    fn teardown_split_order_with_user_handles() {
        assert_teardown_order(false, Some(0x234), USER_TEARDOWN_ORDER);
    }

    #[test]
    fn teardown_split_order_without_snapshot() {
        assert_teardown_order(
            false,
            None,
            &[
                "api_lock",
                "snapshot",
                "api_unlock",
                "api_lock",
                "bridge",
                "api_unlock",
            ],
        );
    }

    #[test]
    fn teardown_split_order_when_node_is_free() {
        assert_teardown_order(true, Some(0x234), USER_TEARDOWN_ORDER);
    }

    #[test]
    fn pending_channel_unpins_keep_the_full_retained_handle() {
        let mut channels = PendingUnpins::<u64, MAX_UVM_RETAINED_CHANNELS>::empty(0);
        let retained = (1u64 << 32) | 12;
        assert!(channels.push(retained));
        let mut released = std::vec::Vec::new();
        channels.drain(|pin| released.push(pin));
        assert_eq!(released, [retained]);
        channels.drain(|_| panic!("channel unpinned twice"));
    }

    #[test]
    fn pending_unpins_refuse_the_zero_pin() {
        let mut pending = PendingUnpins::new();
        assert!(!pending.push(0));
        pending.drain(|pin| panic!("unexpected deferred pin {pin}"));
    }

    #[test]
    fn full_pending_table_refuses_an_extra_pin() {
        let mut pending = PendingUnpins::new();
        for pin in 1..=MAX_UVM_DUPED_HANDLES as u32 {
            pending.push(pin);
        }
        assert!(!pending.push(u32::MAX));
        let mut released = std::vec::Vec::new();
        pending.drain(|pin| released.push(pin));
        assert_eq!(
            released,
            (1..=MAX_UVM_DUPED_HANDLES as u32).collect::<std::vec::Vec<_>>()
        );
    }

    #[test]
    fn a_pin_the_full_table_refuses_is_released_or_counted() {
        let mut pending = PendingUnpins::new();
        for pin in 1..=MAX_UVM_DUPED_HANDLES as u32 {
            assert!(pending.push(pin));
        }
        let mut released = std::vec::Vec::new();
        let mut leaked = std::vec::Vec::new();
        // The table is full: the pin is released now.
        defer_or_release(
            u32::MAX,
            |pin| pending.push(pin),
            |pin| {
                released.push(pin);
                true
            },
            |pin| leaked.push(pin),
        );
        assert_eq!(released, [u32::MAX]);
        assert!(leaked.is_empty());
        // The release fails too: the pin is counted, not dropped.
        defer_or_release(
            u32::MAX - 1,
            |pin| pending.push(pin),
            |_| false,
            |pin| leaked.push(pin),
        );
        assert_eq!(leaked, [u32::MAX - 1]);
        // Room in the table: the pin is only deferred.
        pending.drain(|_| {});
        defer_or_release(
            7,
            |pin| pending.push(pin),
            |_| panic!("released"),
            |_| panic!("leaked"),
        );
        // The zero pin is no pin.
        defer_or_release(
            0u32,
            |_| panic!("deferred"),
            |_| panic!("released"),
            |_| panic!("leaked"),
        );
        let mut deferred = std::vec::Vec::new();
        pending.drain(|pin| deferred.push(pin));
        assert_eq!(deferred, [7]);
    }

    #[test]
    fn pending_unpins_drain_all_deferred_pins_once() {
        let mut pending = PendingUnpins::new();
        pending.push(12);
        pending.push(45);
        let mut released = std::vec::Vec::new();
        pending.drain(|pin| released.push(pin));
        assert_eq!(released, [12, 45]);
        pending.drain(|_| panic!("pin returned twice"));
        pending.push(67);
        pending.drain(|pin| released.push(pin));
        assert_eq!(released, [12, 45, 67]);
    }

    #[test]
    fn pending_unpins_fit_every_live_slot_between_successful_trylocks() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x33; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (session, _) = reg.session_create().unwrap();
        let dev = reg.device_create(session, &uuid).unwrap();
        let mut pending = PendingUnpins::new();
        let mut dup = std::vec::Vec::new();
        let capacity = MAX_UVM_DUPED_HANDLES as u32;
        assert_eq!(capacity, 2048);
        for pin in 1..=capacity {
            dup.push(
                reg.dup_memory(dev, 1, 2, BridgeOwner::default(), pin)
                    .unwrap(),
            );
        }
        assert_eq!(
            reg.dup_memory(dev, 1, 2, BridgeOwner::default(), capacity + 1),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );
        // A busy free and a busy bulk teardown can defer every live slot.
        for &handle in dup.iter().step_by(2) {
            let (status, pin) = reg.free_duped_handle(dev, handle);
            assert_eq!(status, NvStatus::OK);
            pending.push(pin);
        }
        reg.device_destroy(dev, |pin| {
            pending.push(pin);
        });
        let mut released = std::vec::Vec::new();
        pending.drain(|pin| released.push(pin));
        released.sort_unstable();
        assert_eq!(released, (1..=capacity).collect::<std::vec::Vec<_>>());
        // The successful trylock that permits the next dup drained every deferred pin first.
        let next = reg.device_create(session, &uuid).unwrap();
        let handle = reg
            .dup_memory(next, 1, 2, BridgeOwner::default(), capacity + 1)
            .unwrap();
        let (status, pin) = reg.free_duped_handle(next, handle);
        assert_eq!(status, NvStatus::OK);
        pending.push(pin);
        pending.drain(|pin| released.push(pin));
        assert_eq!(released.last(), Some(&(capacity + 1)));
        assert_eq!(released.len(), MAX_UVM_DUPED_HANDLES + 1);
    }

    #[test]
    fn unread_session_completions_are_bounded_and_leave_room_for_all_live_sessions() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let retire = |reg: &mut UvmInterfaceRegistry| {
            let (session, _) = reg.session_create().unwrap();
            let scope = UvmChannelScope::Parent(UvmDestroyParent::Session(session));
            reg.begin_channel_scope_destroy(scope).unwrap();
            session
        };
        let completed: [u64; MAX_UVM_SESSION_COMPLETIONS] = core::array::from_fn(|_| {
            let session = retire(&mut reg);
            assert_eq!(reg.complete_retiring_session(session, |_| {}), NvStatus::OK);
            assert!(!reg.has_session(session));
            session
        });
        let waiting: [u64; MAX_UVM_SESSIONS] = core::array::from_fn(|_| {
            let session = retire(&mut reg);
            assert_eq!(
                reg.complete_retiring_session(session, |_| {}),
                status::BUSY_RETRY
            );
            assert!(reg.has_session(session));
            assert!(!reg.take_completed_retiring_session(session));
            session
        });
        assert_eq!(
            reg.session_create().err(),
            Some(NV_ERR_INSUFFICIENT_RESOURCES)
        );
        assert!(reg.next_parent_ready_to_destroy().is_none());
        for (&session, waiting) in completed.iter().zip(waiting) {
            assert!(reg.take_completed_retiring_session(session));
            assert!(!reg.take_completed_retiring_session(session));
            assert_eq!(reg.complete_retiring_session(waiting, |_| {}), NvStatus::OK);
            assert!(!reg.has_session(waiting));
            assert!(reg.take_completed_retiring_session(waiting));
        }
    }

    #[test]
    fn active_page_directory_follows_aperture_and_unset_restores_default() {
        const GPU_ID: u32 = 1;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x42; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.gpu_id = GPU_ID;
        reg.add_probed_gpu(desc).unwrap();
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(device, 0, 1 << 49, false).unwrap();
        let default = UvmPageDirectoryRoot {
            phys: 0x1000,
            vidmem: true,
        };
        let sysmem = UvmPageDirectoryRoot {
            phys: 0x2000,
            vidmem: false,
        };
        let vidmem = UvmPageDirectoryRoot {
            phys: 0x3000,
            vidmem: true,
        };
        reg.set_vas_hw_pdb(vas, default.phys, 0x4000, 1);
        assert_eq!(reg.vas_hw_roots(vas), Some((GPU_ID, default, default)));

        assert_eq!(
            reg.set_page_directory(vas, sysmem.phys, 512, sysmem.vidmem, 0),
            Ok(sysmem.phys)
        );
        assert_eq!(reg.vas_hw_roots(vas), Some((GPU_ID, default, sysmem)));
        assert_eq!(reg.vas_hw_info(vas), Some((GPU_ID, 0, 0, 0x4000)));
        assert_eq!(
            reg.set_page_directory(vas, vidmem.phys, 0, vidmem.vidmem, 0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(reg.vas_hw_roots(vas), Some((GPU_ID, default, sysmem)));

        assert_eq!(
            reg.set_page_directory(vas, vidmem.phys, 512, vidmem.vidmem, 0),
            Ok(vidmem.phys)
        );
        assert_eq!(reg.vas_hw_roots(vas), Some((GPU_ID, default, vidmem)));
        assert_eq!(reg.vas_hw_info(vas), Some((GPU_ID, 0, vidmem.phys, 0x4000)));
        assert_eq!(
            reg.set_page_directory(vas, sysmem.phys, 512, sysmem.vidmem, 0),
            Ok(sysmem.phys)
        );
        assert_eq!(reg.vas_hw_recovery(vas), Some((GPU_ID, vidmem.phys)));
        assert_eq!(reg.unset_page_directory(vas), NvStatus::OK);
        assert_eq!(reg.vas_hw_roots(vas), Some((GPU_ID, default, default)));
    }

    #[test]
    fn uvm_interface_lifecycle_and_gv100_queries() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid0 = [0x11u8; 16];
        let uuid1 = [0x22u8; 16];

        // Callback registration rules (`nv_uvm_interface.c:1055-1070`).
        assert_eq!(reg.register_uvm_callbacks(0), NvStatus::INVALID_ARGUMENT);
        assert_eq!(reg.register_uvm_callbacks(0xdead_beef), NvStatus::OK);
        assert_eq!(reg.register_uvm_callbacks(0xfeed_face), NV_ERR_IN_USE);
        assert!(reg.uvm_callbacks_registered());

        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid0))
            .unwrap();
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid1))
            .unwrap();

        // Ref-counted GPU registration.
        assert_eq!(
            reg.register_gpu(&[0x99u8; 16]),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );
        let plat0 = reg.register_gpu(&uuid0).unwrap();
        assert_eq!(plat0.dma_addressable_limit, (1u64 << 47) - 1);
        reg.register_gpu(&uuid0).unwrap();
        assert_eq!(reg.gpu_refcount(&uuid0), 2);
        reg.unregister_gpu(&uuid0);
        assert_eq!(reg.gpu_refcount(&uuid0), 1);

        // Session + Devices.
        let (sess, pinfo) = reg.session_create().unwrap();
        assert_eq!(pinfo.ats_supported, 0);
        assert_eq!(pinfo.conf_computing_enabled, 0);
        let d0 = reg.device_create(sess, &uuid0).unwrap();
        let d1 = reg.device_create(sess, &uuid1).unwrap();

        // GPU info, FB info, ECC, NVLink, Fault Intr ownership.
        let info = reg
            .get_gpu_info(
                &uuid0,
                UvmGpuClientInfo {
                    h_client: 0xc1d0_0001,
                    h_smc_part_ref: 0,
                },
            )
            .unwrap();
        assert_eq!(info.gpu_arch, 0x140);
        assert_eq!(info.host_class, 0xc36f);
        assert_eq!(info.ce_class, 0xc3b5);
        assert_eq!(info.compute_class, 0xc3c0);
        assert_eq!(info.access_cntr_buffer_count, 1);

        let fb = reg.get_fb_info(d0).unwrap();
        assert_eq!(fb.max_vidmem_page_size, 2 * 1024 * 1024);
        assert_eq!(fb.heap_size, 32 * 1024 * 1024);
        assert_eq!(reg.get_ecc_info(d0).unwrap().b_ecc_enabled, 1);
        assert_eq!(
            reg.get_nvlink_info(d0).unwrap().b_nvlink_recovery_enabled,
            0
        );
        assert_eq!(reg.own_page_fault_intr(d0, true), NvStatus::OK);

        // P2P NVLink2 caps between two V100s.
        let link = PeerLink {
            link_type: arch_nvlink_uvm_type(ArchFamily::Volta),
            peer_id_a_to_b: 0,
            peer_id_b_to_a: 1,
            total_line_rate_mbps: nvlink_line_rate_mbps(ArchFamily::Volta, 2),
            ..PeerLink::none()
        };
        let p2p = reg.get_p2p_caps(d0, d1, link).unwrap();
        assert_eq!(p2p.p2p_link, UvmLinkType::NvLink2 as u32);
        assert_eq!(p2p.total_link_line_rate_mbps, 50_000);

        // AddressSpace + PageDirectory + P2P object + TSG + Channel + PagingChannel + Prefetch + FatalError.
        assert_eq!(
            reg.address_space_create(d0, 0, 1 << 40, true),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        let (vas, vas_info) = reg.address_space_create(d0, 0, 1 << 40, false).unwrap();
        assert_eq!(vas_info.big_page_size, 64 * 1024);
        assert_eq!(vas_info.max_subctx_count, 64);
        assert_eq!(
            reg.set_page_directory(vas, 0x10_0000, 512, true, 0),
            Ok(0x10_0000)
        );
        assert_eq!(reg.unset_page_directory(vas), NvStatus::OK);

        assert_eq!(
            reg.p2p_object_create(d0, d0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        let p2p_h = reg.p2p_object_create(d0, d1).unwrap();
        assert_eq!(reg.p2p_object_destroy(sess, p2p_h), NvStatus::OK);

        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 1024,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
        assert_eq!(reg.tsg_destroy(tsg), NvStatus::OK);

        let pch = reg
            .paging_channel_allocate(d0, UvmGpuPagingChannelAllocParams { engine_index: 0 })
            .unwrap();
        assert_eq!(reg.paging_channel_destroy(pch), NvStatus::OK);
        assert_eq!(reg.toggle_prefetch_faults(d0, true), NvStatus::OK);

        // CopyEngine caps, MemoryAllocFB/Sys/Free, AccessCntr lifecycle, Fault flush, ServiceIntr.
        let ce_caps = reg.query_copy_engines_caps(d0).unwrap();
        assert_ne!(ce_caps.copy_engine_caps[0].flags & ce_cap_bits::GRCE, 0);
        assert_ne!(
            ce_caps.copy_engine_caps[3].flags & ce_cap_bits::NVLINK_P2P,
            0
        );
        assert_eq!(ce_caps.copy_engine_caps[9].flags, 0);

        let mut fb_alloc = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 64 * 1024,
            alignment: 64 * 1024,
            b_contiguous_phys_alloc: 1,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let va_fb = reg.memory_alloc_fb(vas, 128 * 1024, &mut fb_alloc).unwrap();
        assert_ne!(fb_alloc.h_phys_handle, 0);
        let original_offset = fb_alloc.gpu_phys_offset;
        reg.next_gpu_va = va_fb + (1 << 32);
        let next_fb = reg.memory_alloc_fb(vas, 128 * 1024, &mut fb_alloc).unwrap();
        assert_eq!(next_fb, va_fb + (1 << 32) + 128 * 1024);
        assert_eq!(fb_alloc.gpu_phys_offset, original_offset + 128 * 1024);
        assert_eq!(reg.memory_free(vas, va_fb), NvStatus::OK);
        assert_eq!(reg.memory_free(vas, next_fb), NvStatus::OK);
        let va_sys = reg.memory_alloc_sys(vas, 4096, &mut fb_alloc).unwrap();
        assert_eq!(reg.memory_free(vas, va_sys), NvStatus::OK);

        let ac = reg.init_access_cntr_info(d0).unwrap();
        assert_eq!(ac.buffer_size, 16 * 1024);
        assert_eq!(
            reg.enable_access_cntr(
                d0,
                ac.access_cntr_buffer_handle,
                UvmGpuAccessCntrConfig {
                    granularity: 2,
                    threshold: 64,
                }
            ),
            NvStatus::OK
        );
        assert_eq!(
            reg.disable_access_cntr(d0, ac.access_cntr_buffer_handle),
            NvStatus::OK
        );
        assert_eq!(
            reg.destroy_access_cntr_info(d0, ac.access_cntr_buffer_handle),
            NvStatus::OK
        );
        assert_eq!(reg.flush_replayable_fault_buffer(d0), NvStatus::OK);
        assert_eq!(reg.has_pending_non_replayable_faults(d0), Ok(false));
        assert_eq!(reg.service_device_interrupts_rm(d0), NvStatus::OK);

        // DupAddressSpace, DupAllocation, DupMemory/FreeDupedHandle, CpuMap/Unmap,
        // Retain/Bind/Stop/ReleaseChannel, PagingChannelsMap/Unmap/PushStream, Faults, PMA.
        let (vas2, _) = reg
            .dup_address_space(d0, 0xc1d0_0001, 0xbeef_0001, BridgeOwner::default())
            .unwrap();
        let va2 = reg.memory_alloc_fb(vas, 4096, &mut fb_alloc).unwrap();
        let dup_va = reg.dup_allocation(vas, va2, vas2, 4096).unwrap();
        assert_eq!(reg.memory_cpu_map(vas2, dup_va, 4096), Ok(dup_va));
        assert_eq!(reg.memory_cpu_unmap(vas2, dup_va), NvStatus::OK);
        assert_eq!(reg.memory_free(vas2, dup_va), NvStatus::OK);
        assert_eq!(reg.memory_free(vas, va2), NvStatus::OK);
        let dm = reg
            .dup_memory(d0, 0xc1d0_0001, 0xfeed_0001, BridgeOwner::default(), 0)
            .unwrap();
        assert_eq!(reg.free_duped_handle(d0, dm), (NvStatus::OK, 0));
        // The slot keeps the user handles for revalidation and the kernel pin for table reads.
        let pinned = reg
            .dup_memory(
                d0,
                0xc1d0_0001,
                0xfeed_0001,
                BridgeOwner::default(),
                0xa000_0001,
            )
            .unwrap();
        assert_eq!(
            reg.duped_handle_info(pinned, |_, _, _| NvStatus::OK),
            Ok(Some((d0, 0xc1d0_0001, 0xfeed_0001, 0xa000_0001)))
        );
        assert_eq!(
            reg.free_duped_handle(d0, pinned),
            (NvStatus::OK, 0xa000_0001)
        );
        assert_eq!(
            reg.dup_memory(d0, 0, 0, BridgeOwner::default(), 0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        let rch = reg
            .retain_channel(vas, 0xc1d0_0001, 0xaaaa_0001, BridgeOwner::default())
            .unwrap();
        assert_eq!(reg.bind_channel_resources(rch, 4), NvStatus::OK);
        assert_eq!(reg.stop_channel(rch, true), NvStatus::OK);
        assert_eq!(reg.release_channel(rch), NvStatus::OK);
        let pch2 = reg
            .paging_channel_allocate(d0, UvmGpuPagingChannelAllocParams { engine_index: 1 })
            .unwrap();
        assert_eq!(reg.paging_channels_map(vas, 0x1000, d0), Ok(0x1000));
        assert_eq!(
            reg.paging_channel_push_stream(pch2, &[0u8; 8]),
            NvStatus::OK
        );
        assert_eq!(reg.paging_channels_unmap(vas, d0), NvStatus::OK);
        assert_eq!(reg.paging_channel_destroy(pch2), NvStatus::OK);
        assert_eq!(reg.report_non_replayable_fault(d0), NvStatus::OK);
        assert_eq!(reg.get_non_replayable_faults(d0), Ok(0));
        assert_eq!(reg.get_pma_object(d0), Ok(d0));
        assert_eq!(reg.pma_register_eviction_callbacks(0x1234), NvStatus::OK);
        reg.pma_unregister_eviction_callbacks();

        // FaultInfo, ExternalAllocPtes/PhysAddrs, ChannelResourcePtes, PMA pages, CSL (non-CC).
        assert_eq!(reg.init_fault_info(d0), Ok((64 * 1024, 16 * 1024)));
        assert_eq!(reg.destroy_fault_info(d0), NvStatus::OK);
        let dm2 = reg
            .dup_memory(d0, 0xc1d0_0001, 0xfeed_0002, BridgeOwner::default(), 0)
            .unwrap();
        assert_eq!(reg.get_external_alloc_ptes(vas, dm2, 0, 8192), Ok(2));
        assert_eq!(
            reg.get_external_alloc_phys_addrs(vas, dm2, 4096, 4096),
            Ok(0x200_1000)
        );
        assert_eq!(reg.free_duped_handle(d0, dm2), (NvStatus::OK, 0));
        assert_eq!(reg.get_channel_resource_ptes(vas, 1, 0, 4096), Ok(1));
        let mut pages = [0u64; 2];
        assert_eq!(reg.pma_alloc_pages(d0, 64 * 1024, &mut pages), NvStatus::OK);
        assert_eq!(reg.pma_pin_pages(d0, &pages, 64 * 1024), NvStatus::OK);
        assert_eq!(reg.pma_free_pages(d0, &pages, 64 * 1024), NvStatus::OK);
        assert_eq!(reg.csl_init_context(0x9999), Err(NV_ERR_NOT_SUPPORTED));

        // Confidential Computing CSL path (Hopper/Blackwell CC).
        let mut cc_reg = UvmInterfaceRegistry::new(false, true);
        cc_reg
            .add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid0))
            .unwrap();
        let (cc_s, _) = cc_reg.session_create().unwrap();
        let cc_d = cc_reg.device_create(cc_s, &uuid0).unwrap();
        let (cc_vas, _) = cc_reg
            .address_space_create(cc_d, 0, 1 << 40, false)
            .unwrap();
        let cc_tsg = cc_reg
            .tsg_allocate(
                cc_vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let cc_ch = cc_reg
            .channel_allocate(
                cc_tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        let csl = cc_reg.csl_init_context(cc_ch).unwrap();
        assert_eq!(cc_reg.csl_rotate_iv(csl), NvStatus::OK);
        assert_eq!(cc_reg.csl_increment_iv(csl, 3), Ok(5));
        let mut out_buf = [0u8; 4];
        assert_eq!(
            cc_reg.csl_encrypt(csl, &[1, 2, 3, 4], &mut out_buf),
            NvStatus::OK
        );
        let mut dec_buf = [0u8; 4];
        assert_eq!(
            cc_reg.csl_decrypt(csl, &out_buf, &mut dec_buf),
            NvStatus::OK
        );
        assert_eq!(dec_buf, [1, 2, 3, 4]);
        let mut tag = [0xffu8; 16];
        assert_eq!(cc_reg.csl_sign(csl, &dec_buf, &mut tag), NvStatus::OK);
        assert!(cc_reg.csl_query_message_pool(csl).unwrap() < (1u64 << 32));
        assert_eq!(cc_reg.csl_rotate_key(&[csl]), NvStatus::OK);
        assert_eq!(cc_reg.deinit_csl_context(csl), NvStatus::OK);

        assert_eq!(reg.address_space_destroy(vas2), NvStatus::OK);

        assert_eq!(reg.address_space_destroy(vas), NvStatus::OK);
        assert_eq!(reg.fatal_error(), NvStatus::OK);
        reg.report_fatal_error(NvStatus(0x60));
        assert_eq!(reg.fatal_error(), NvStatus(0x60));

        // Teardown cascades devices when session is destroyed.
        assert_eq!(reg.session_destroy(sess, |_| {}), NvStatus::OK);
        assert_eq!(reg.query_caps(d0), Err(NV_ERR_INVALID_OBJECT_HANDLE));
        reg.deregister_uvm_ops();
        assert!(!reg.uvm_callbacks_registered());
    }

    #[test]
    fn query_copy_engines_caps_into_matches_by_value_and_zeroes_tail() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x42u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let expected = reg.query_copy_engines_caps(dev).unwrap();
        let mut out = UvmGpuCopyEnginesCaps {
            copy_engine_caps: [UvmGpuCopyEngineCaps {
                flags: 0xffff,
                ce_pce_mask: 0xdead_beef,
            }; 64],
        };
        assert_eq!(
            reg.query_copy_engines_caps_into(dev, &mut out),
            NvStatus::OK
        );
        assert_eq!(out, expected);
        assert_eq!(out.copy_engine_caps[9].flags, 0);
        assert_eq!(out.copy_engine_caps[9].ce_pce_mask, 0);
        assert_eq!(
            reg.query_copy_engines_caps_into(0x9999, &mut out),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
    }

    /// A GV100 whose CE map the RM read answers from that map, through the same functions as
    /// the RM's `CE_GET_ALL_CAPS` and `CE_GET_CE_PCE_MASK`. Record 0 backs LCE 0..3 only, so
    /// LCE 4 is no longer offered as `SUPPORTED | NVLINK_P2P` (#500).
    #[test]
    fn gv100_copy_engine_caps_follow_the_installed_ce_map() {
        use crate::gpu::nvlink_gv100::{
            GV100_PCE2LCE_TOPOLOGY_TABLE, GV100_TOPO_BRINGUP_IDX, GV100_TOPO_DEFAULT_NVLINK_IDX,
        };
        use crate::rmapi::providers::kernel_ce::CeMapping;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x64u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let facts = |idx: usize, links: u32| {
            let entry = &GV100_PCE2LCE_TOPOLOGY_TABLE[idx];
            let mut f = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0xa1);
            f.active_nvlink_mask = links;
            f.ce = CeState::Loaded(CeMapping {
                pce2lce: entry.pce2lce,
                grce: entry.grce_config,
            });
            f
        };
        let query = |f: Option<&GpuFacts>| {
            let mut caps = UvmGpuCopyEnginesCaps::default();
            // Stale entries must not survive the query.
            caps.copy_engine_caps[40].flags = ce_cap_bits::SUPPORTED;
            let st = reg.query_copy_engines_caps_with_rm_into(dev, f, &mut caps);
            (st, caps)
        };
        const BASE: u16 = ce_cap_bits::SUPPORTED | ce_cap_bits::SYSMEM | ce_cap_bits::P2P;

        // Record 0, [f,2,3,0,1,f,f,f,f], no links: LCE 0..3 on PCE 3, 4, 1, 2.
        let (st, caps) = query(Some(&facts(GV100_TOPO_BRINGUP_IDX, 0)));
        assert_eq!(st, NvStatus::OK);
        let expected = [
            (BASE | ce_cap_bits::GRCE, 1 << 3),
            (BASE | ce_cap_bits::GRCE, 1 << 4),
            (BASE | ce_cap_bits::SYSMEM_READ, 1 << 1),
            (BASE | ce_cap_bits::SYSMEM_WRITE, 1 << 2),
        ];
        for (idx, ce) in caps.copy_engine_caps.iter().enumerate() {
            let (flags, ce_pce_mask) = expected.get(idx).copied().unwrap_or((0, 0));
            assert_eq!(*ce, UvmGpuCopyEngineCaps { flags, ce_pce_mask }, "CE {idx}");
        }

        // The 8-GPU cube with trained links: LCE 4..7 are NVLink P2P engines with their PCEs.
        let cube = facts(GV100_TOPO_DEFAULT_NVLINK_IDX, 0x3f);
        let CeState::Loaded(cube_map) = cube.ce else {
            unreachable!()
        };
        let (st, caps) = query(Some(&cube));
        assert_eq!(st, NvStatus::OK);
        for (lce, ce) in caps.copy_engine_caps.iter().enumerate().take(8).skip(4) {
            assert_ne!(ce.flags & ce_cap_bits::NVLINK_P2P, 0, "CE {lce}");
            assert_eq!(ce.ce_pce_mask, cube_map.pce_mask_for_lce(lce), "CE {lce}");
        }
        assert_eq!(caps.copy_engine_caps[8].flags, 0);
        assert_eq!(caps.copy_engine_caps[40].flags, 0);

        // A map the RM could not confirm: refused, as the RM controls refuse it.
        let mut invalid = facts(GV100_TOPO_BRINGUP_IDX, 0);
        invalid.ce = CeState::Invalidated;
        assert_eq!(query(Some(&invalid)).0, status::INVALID_STATE);

        // A load whose PCE-LCE words could not be read: no default map exists for GV100, so
        // the RM's CE_GET_ALL_CAPS answers NOT_SUPPORTED, and so does this. The family table
        // would offer LCE 4..8 that the installed map may not back.
        let mut unread = facts(GV100_TOPO_BRINGUP_IDX, 0);
        unread.ce = CeState::Unknown;
        assert_eq!(query(Some(&unread)).0, NV_ERR_NOT_SUPPORTED);

        // No map read yet, no facts, or another chip: the family reply as before.
        let family = reg.query_copy_engines_caps(dev).unwrap();
        let mut not_loaded = facts(GV100_TOPO_BRINGUP_IDX, 0);
        not_loaded.ce = CeState::NotLoaded;
        assert_eq!(query(Some(&not_loaded)), (NvStatus::OK, family));
        assert_eq!(query(None), (NvStatus::OK, family));
        let mut pascal = facts(GV100_TOPO_BRINGUP_IDX, 0);
        pascal.boot0 = 0x1300_00a1;
        assert_eq!(query(Some(&pascal)), (NvStatus::OK, family));

        // An unknown device handle is refused before the facts are looked at.
        let mut out = UvmGpuCopyEnginesCaps::default();
        let f = facts(GV100_TOPO_BRINGUP_IDX, 0);
        assert_eq!(
            reg.query_copy_engines_caps_with_rm_into(0x9999, Some(&f), &mut out),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
    }

    #[test]
    fn kepler_usermode_time_bar0_offsets_match_nv021754rm() {
        // 470's legacy branch, not the Maxwell value copied by assumption.
        assert_eq!(
            usermode_time_bar0_offsets(ArchFamily::Kepler),
            (0x9400, 0x9410)
        );
    }

    #[test]
    fn usermode_time_bar0_offsets_match_nv029315rm_across_families() {
        assert_eq!(
            usermode_time_bar0_offsets(ArchFamily::Maxwell1),
            (0x9400, 0x9410)
        );
        assert_eq!(
            usermode_time_bar0_offsets(ArchFamily::Pascal),
            (0x9400, 0x9410)
        );
        assert_eq!(
            usermode_time_bar0_offsets(ArchFamily::Volta),
            (0x0081_0080, 0x0081_0084)
        );
        for fam in [
            ArchFamily::Turing,
            ArchFamily::Ampere,
            ArchFamily::Ada,
            ArchFamily::Hopper,
            ArchFamily::Blackwell1,
            ArchFamily::Blackwell2,
        ] {
            assert_eq!(usermode_time_bar0_offsets(fam), (0x00bb_0080, 0x00bb_0084));
        }
    }

    #[test]
    fn address_space_create_uses_legacy_timer_offsets_and_subctx_for_pascal_maxwell() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let bar0 = 0x1000_0000usize;
        for (idx, (fam, arch, imp)) in [
            (ArchFamily::Maxwell1, 0x110u32, 0x7u32),
            (ArchFamily::Maxwell2, 0x120, 0x4),
            (ArchFamily::Pascal, 0x130, 0x4),
        ]
        .into_iter()
        .enumerate()
        {
            let uuid = [0x40 + idx as u8; 16];
            let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
            desc.family = fam;
            desc.gpu_arch = arch;
            desc.gpu_implementation = imp;
            desc.bar0_vaddr = bar0;
            reg.add_probed_gpu(desc).unwrap();
            let (sess, _) = reg.session_create().unwrap();
            let dev = reg.device_create(sess, &uuid).unwrap();
            let (_va, info) = reg.address_space_create(dev, 0, 1u64 << 40, false).unwrap();
            assert_eq!(info.time0_offset as usize, bar0 + 0x9400);
            assert_eq!(info.time1_offset as usize, bar0 + 0x9410);
            assert_eq!(info.max_subctx_count, 1);
        }
    }

    #[test]
    fn get_gpu_info_uses_per_chip_uvm_classes_for_ampere_and_pascal() {
        let mut reg = UvmInterfaceRegistry::new(false, false);

        let mut ga100 = UvmGpuDescriptor::tesla_v100_32gb([0x70u8; 16]);
        ga100.family = ArchFamily::Ampere;
        ga100.gpu_arch = 0x170;
        ga100.gpu_implementation = 0x0;
        reg.add_probed_gpu(ga100).unwrap();

        let mut ga102 = UvmGpuDescriptor::tesla_v100_32gb([0x72u8; 16]);
        ga102.family = ArchFamily::Ampere;
        ga102.gpu_arch = 0x170;
        ga102.gpu_implementation = 0x2;
        reg.add_probed_gpu(ga102).unwrap();

        let mut gp100 = UvmGpuDescriptor::tesla_v100_32gb([0x30u8; 16]);
        gp100.family = ArchFamily::Pascal;
        gp100.gpu_arch = 0x130;
        gp100.gpu_implementation = 0x0;
        reg.add_probed_gpu(gp100).unwrap();

        let mut gp102 = UvmGpuDescriptor::tesla_v100_32gb([0x32u8; 16]);
        gp102.family = ArchFamily::Pascal;
        gp102.gpu_arch = 0x130;
        gp102.gpu_implementation = 0x2;
        reg.add_probed_gpu(gp102).unwrap();

        let client = UvmGpuClientInfo {
            h_client: 0xc1d0_0001,
            h_smc_part_ref: 0,
        };

        let info_ga100 = reg.get_gpu_info(&ga100.uuid, client).unwrap();
        assert_eq!(
            (
                info_ga100.host_class,
                info_ga100.ce_class,
                info_ga100.compute_class,
                info_ga100.access_cntr_buffer_count
            ),
            (0xc56f, 0xc6b5, 0xc6c0, 1)
        );

        let info_ga102 = reg.get_gpu_info(&ga102.uuid, client).unwrap();
        assert_eq!(
            (
                info_ga102.host_class,
                info_ga102.ce_class,
                info_ga102.compute_class,
                info_ga102.access_cntr_buffer_count
            ),
            (0xc56f, 0xc7b5, 0xc7c0, 1)
        );

        let info_gp100 = reg.get_gpu_info(&gp100.uuid, client).unwrap();
        assert_eq!(
            (
                info_gp100.host_class,
                info_gp100.ce_class,
                info_gp100.compute_class,
                info_gp100.access_cntr_buffer_count
            ),
            (0xc06f, 0xc0b5, 0xc0c0, 0)
        );

        let info_gp102 = reg.get_gpu_info(&gp102.uuid, client).unwrap();
        assert_eq!(
            (
                info_gp102.host_class,
                info_gp102.ce_class,
                info_gp102.compute_class,
                info_gp102.access_cntr_buffer_count
            ),
            (0xc06f, 0xc1b5, 0xc1c0, 0)
        );
    }

    #[test]
    fn tesla_v100_16gb_and_32gb_descriptors_and_per_gpu_pma_base() {
        let uuid16 = [0x16u8; 16];
        let uuid32 = [0x32u8; 16];
        let d16 = UvmGpuDescriptor::tesla_v100(uuid16, 0x1db1 << 16, 16 * 1024 * 1024 * 1024);
        let d32 = UvmGpuDescriptor::tesla_v100(uuid32, 0x1db5 << 16, 32 * 1024 * 1024 * 1024);
        assert_eq!(d16.fb_size_bytes, 16 * 1024 * 1024 * 1024);
        assert!(d16.name.starts_with(b"Tesla V100-SXM2-16GB\0"));
        assert_eq!(d32.fb_size_bytes, 32 * 1024 * 1024 * 1024);
        assert!(d32.name.starts_with(b"Tesla V100-SXM2-32GB\0"));

        // Sub-1 GiB clamped VRAM limits must be preserved (never expanded to 32 GiB), while
        // fb_size_bytes == 0 retains the 32 GiB unknown-size fallback.
        let d_small = UvmGpuDescriptor::tesla_v100(uuid16, 0x1db1 << 16, 512 * 1024 * 1024);
        assert_eq!(d_small.fb_size_bytes, 512 * 1024 * 1024);
        assert_eq!(d_small.reserved_fb_bytes, 64 * 1024 * 1024);
        let d_unknown = UvmGpuDescriptor::tesla_v100(uuid32, 0x1db5 << 16, 0);
        assert_eq!(d_unknown.fb_size_bytes, 32 * 1024 * 1024 * 1024);
        assert_eq!(d_unknown.reserved_fb_bytes, 256 * 1024 * 1024);

        let mut reg = UvmInterfaceRegistry::new(false, false);
        reg.add_probed_gpu(d32).unwrap();
        reg.set_gpu_pma_base(&uuid32, 0x4_0000_0000);
        reg.add_probed_gpu(d16).unwrap();
        reg.set_gpu_pma_base(&uuid16, 0x2_0000_0000);

        let (sess, _) = reg.session_create().unwrap();
        let h32 = reg.device_create(sess, &uuid32).unwrap();
        let h16 = reg.device_create(sess, &uuid16).unwrap();
        assert_eq!(reg.get_fb_info(h16).unwrap().heap_size, 16 * 1024 * 1024);
        assert_eq!(reg.get_fb_info(h32).unwrap().heap_size, 32 * 1024 * 1024);

        let mut p16 = [0u64; 1];
        let mut p32 = [0u64; 1];
        assert_eq!(reg.pma_alloc_pages(h16, 0x20_0000, &mut p16), NvStatus::OK);
        assert_eq!(reg.pma_alloc_pages(h32, 0x20_0000, &mut p32), NvStatus::OK);
        assert_eq!(p16[0], 0x2_0000_0000);
        assert_eq!(p32[0], 0x4_0000_0000);

        // Re-applying the base on re-registration must not rewind past allocated pages.
        reg.set_gpu_pma_base(&uuid16, 0x2_0000_0000);
        assert_eq!(reg.pma_alloc_pages(h16, 0x20_0000, &mut p16), NvStatus::OK);
        assert_eq!(p16[0], 0x2_0020_0000);

        // R620 5 new nvUvmInterface* symbols: AccessBitsBuf* + Register/DeRegisterUvmEvents.
        let ab = reg.access_bits_buf_alloc(h32).unwrap();
        assert_ne!(ab, 0);
        // Unobserved slots fail closed with NV_ERR_NOT_SUPPORTED (never fabricate an empty snapshot).
        let mut bits = [0u64; UVM_ACCESS_BITS_WORDS];
        assert_eq!(
            reg.access_bits_buf_dump(h32, ab, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, Some(&mut bits)),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        assert_eq!(
            reg.access_bits_buf_dump(h32, ab, 3, Some(&mut bits)),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        // Wrong device cannot dump or free another device's access-bits buffer.
        assert_eq!(
            reg.access_bits_buf_dump(h16, ab, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, None),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(
            reg.access_bits_buf_free(h16, ab),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(reg.access_bits_buf_free(h32, ab), NvStatus::OK);
        // Double-free and dump-after-free are rejected.
        assert_eq!(
            reg.access_bits_buf_free(h32, ab),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(
            reg.access_bits_buf_dump(h32, ab, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, None),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(reg.register_uvm_events(0x1234), NvStatus::OK);
        reg.deregister_uvm_events();
        assert!(!reg.uvm_callbacks_registered());
    }

    #[test]
    fn access_bits_slots_released_on_device_and_session_destroy() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x99u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess1, _) = reg.session_create().unwrap();
        let dev1 = reg.device_create(sess1, &uuid).unwrap();

        // Fill every access-bits slot on dev1, verifying exhaustion returns INSUFFICIENT_RESOURCES.
        for _ in 0..MAX_UVM_ACCESS_BITS_BUFS {
            assert!(reg.access_bits_buf_alloc(dev1).is_ok());
        }
        assert_eq!(
            reg.access_bits_buf_alloc(dev1),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        // Destroying dev1 must release all of its access-bits buffer slots.
        reg.device_destroy(dev1, |_| {});
        let dev2 = reg.device_create(sess1, &uuid).unwrap();
        for _ in 0..MAX_UVM_ACCESS_BITS_BUFS {
            assert!(reg.access_bits_buf_alloc(dev2).is_ok());
        }
        assert_eq!(
            reg.access_bits_buf_alloc(dev2),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        // Destroying the owning session must cascade through device_destroy and release
        // all access-bits buffer slots (plus child resources) owned by its devices.
        assert_eq!(reg.session_destroy(sess1, |_| {}), NvStatus::OK);
        let (sess2, _) = reg.session_create().unwrap();
        let dev3 = reg.device_create(sess2, &uuid).unwrap();
        let h = reg.access_bits_buf_alloc(dev3).unwrap();
        assert_eq!(
            reg.access_bits_buf_dump(dev3, h, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, None),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        assert_eq!(reg.access_bits_buf_free(dev3, h), NvStatus::OK);
    }

    #[test]
    fn access_bits_handle_rejects_values_outside_nv_handle_width() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xa5u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();

        // NvHandle is NvU32: a handle above that range would truncate in the bridge.
        reg.next_handle = u32::MAX as u64 + 1;
        assert_eq!(
            reg.access_bits_buf_alloc(dev),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );
        assert_eq!(reg.access_bits_bufs.iter().filter(|s| s.in_use).count(), 0);

        // The rejected attempt must not consume a slot; a valid handle still works.
        reg.next_handle = 0x1000;
        let handle = reg.access_bits_buf_alloc(dev).unwrap();
        assert!(handle <= u32::MAX as u64);
        assert_eq!(reg.access_bits_buf_free(dev, handle), NvStatus::OK);
    }

    #[test]
    fn access_bits_buf_dump_matches_nvc763_aggregate_diff_current_semantics() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xb6u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let handle = reg.access_bits_buf_alloc(dev).unwrap();

        let mut dirty = true;
        let mut gran = 99;
        let mut mask = [0u64; UVM_ACCESS_BITS_WORDS];
        assert_eq!(
            reg.access_bits_buf_get_info(dev, handle, &mut dirty, &mut gran, &mut mask),
            NvStatus::OK
        );
        assert!(!dirty);
        assert_eq!(gran, 0);
        assert_eq!(mask[0], u64::MAX);

        // Unobserved slot fails closed before any hardware word is recorded.
        let mut out = [0u64; UVM_ACCESS_BITS_WORDS];
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_CURRENT,
                Some(&mut out)
            ),
            Err(NV_ERR_NOT_SUPPORTED)
        );

        // Set word 0 = 0b0101 and word 1 = 0b1000; AGGREGATE ORs across dumps and advances DIFF baseline.
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 0, 0b0101),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 1, 0b1000),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE,
                Some(&mut out)
            ),
            Ok(3)
        );
        assert_eq!(out[0], 0b0101);
        assert_eq!(out[1], 0b1000);

        // Unchanged DIFF immediately after AGGREGATE reports 0 new transitions.
        assert_eq!(
            reg.access_bits_buf_dump(dev, handle, UVM_ACCESS_BITS_DUMP_MODE_DIFF, Some(&mut out)),
            Ok(0)
        );
        assert_eq!(out[0], 0);
        assert_eq!(out[1], 0);

        // Next live state changes word 0 to 0b0010 (bits 0 and 2 cleared, bit 1 set).
        // AGGREGATE preserves prior bits via bitwise OR -> 0b0111.
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 0, 0b0010),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE,
                Some(&mut out)
            ),
            Ok(4)
        );
        assert_eq!(out[0], 0b0111);
        assert_eq!(out[1], 0b1000);

        // CURRENT returns raw live bits (0b0010, 0b1000) and clears aggregation.
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_CURRENT,
                Some(&mut out)
            ),
            Ok(2)
        );
        assert_eq!(out[0], 0b0010);
        assert_eq!(out[1], 0b1000);

        // After CURRENT, DIFF only reports 0 -> 1 transitions (word 0: 0b0010 -> 0b1010 => 0b1000;
        // word 1: 0b1000 -> 0b0000 => 0).
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 0, 0b1010),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 1, 0),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_dump(dev, handle, UVM_ACCESS_BITS_DUMP_MODE_DIFF, Some(&mut out)),
            Ok(1)
        );
        assert_eq!(out[0], 0b1000);
        assert_eq!(out[1], 0);

        // A second DIFF with unchanged live bits reports 0 transitions.
        assert_eq!(
            reg.access_bits_buf_dump(dev, handle, UVM_ACCESS_BITS_DUMP_MODE_DIFF, Some(&mut out)),
            Ok(0)
        );
        assert_eq!(out[0], 0);

        assert_eq!(reg.access_bits_buf_free(dev, handle), NvStatus::OK);
    }

    #[test]
    fn hw_bound_channel_enumeration_and_protection_on_cascade_destroy() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x88u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(dev, 0, 1u64 << 49, false).unwrap();
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 1024,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        let chid = reg
            .channel_set_hw(ch, 1, 2, 3, 0x10_0000, 0x20_0000)
            .unwrap();

        // Cascade helpers discover the channel at every parent level.
        assert_eq!(reg.next_channel_in_tsg(tsg), Some(ch));
        assert_eq!(reg.next_channel_in_va_space(vas), Some(ch));
        assert_eq!(reg.next_channel_in_device(dev), Some(ch));
        assert_eq!(reg.next_channel_in_session(sess), Some(ch));

        // Direct session_destroy without explicit hardware unbind must retain the
        // hardware-bound channel metadata so hw_chid cannot be reused before unbind.
        assert_eq!(reg.session_destroy(sess, |_| {}), NvStatus::OK);
        assert_eq!(reg.channel_hw_info(ch), Some((1, 2, 3, chid)));

        // Explicit channel_destroy removes the hardware-bound channel slot cleanly.
        assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
        assert_eq!(reg.channel_hw_info(ch), None);
    }

    #[test]
    fn runlist_excluding_and_p2p_cascade_drain_preserve_surviving_entries() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0x11u8; 16];
        let uuid_b = [0x22u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid_a))
            .unwrap();
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid_b))
            .unwrap();

        let (sess1, _) = reg.session_create().unwrap();
        let dev1a = reg.device_create(sess1, &uuid_a).unwrap();
        let dev1b = reg.device_create(sess1, &uuid_b).unwrap();
        let (sess2, _) = reg.session_create().unwrap();
        let dev2a = reg.device_create(sess2, &uuid_a).unwrap();
        let dev2b = reg.device_create(sess2, &uuid_b).unwrap();

        // Two hardware channels on the same (gpu_id=1, runlist=2): excluding ch1 omits only ch1
        // while keeping ch1 registered until explicit channel_destroy.
        let (vas, _) = reg
            .address_space_create(dev1a, 0, 1u64 << 49, false)
            .unwrap();
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 1024,
            gp_fifo_loc: 1,
            gp_put_loc: 1,
        };
        let ch1 = reg.channel_allocate(tsg, ch_params).unwrap();
        let ch2 = reg.channel_allocate(tsg, ch_params).unwrap();
        let chid1 = reg
            .channel_set_hw(ch1, 1, 2, 3, 0x10_0000, 0x20_0000)
            .unwrap();
        let chid2 = reg
            .channel_set_hw(ch2, 1, 2, 3, 0x30_0000, 0x40_0000)
            .unwrap();

        let mut scratch = [(0u16, 0u16, 0u64, 0u64); 8];
        let n_all = reg.collect_runlist_channels(1, 0, 2, &mut scratch);
        assert_eq!(n_all, 2);
        assert_eq!(reg.collect_runlist_channels(1, 1, 2, &mut scratch), 0);
        let n_excl = reg.collect_runlist_channels_excluding(1, 0, 2, ch1, &mut scratch);
        assert_eq!(n_excl, 1);
        assert_eq!(scratch[0].1, chid2);
        assert_eq!(reg.channel_hw_info(ch1), Some((1, 2, 3, chid1)));

        reg.mark_channel_retiring(ch1);
        assert_eq!(reg.collect_runlist_channels(1, 0, 2, &mut scratch), 1);
        assert_eq!(scratch[0].1, chid2);
        assert_eq!(
            reg.collect_runlist_channels_excluding(1, 0, 2, ch2, &mut scratch),
            0
        );
        assert_eq!(reg.channel_hw_info(ch1), Some((1, 2, 3, chid1)));

        // P2P objects: two in sess1 on (dev1a, dev1b) plus one surviving object in sess2.
        let p1 = reg.p2p_object_create(dev1a, dev1b).unwrap();
        let p2 = reg.p2p_object_create(dev1a, dev1b).unwrap();
        let p_other = reg.p2p_object_create(dev2a, dev2b).unwrap();

        // Draining dev1a removes p1 and p2 once each while keeping dev1a/dev1b IDs intact
        // and leaving sess2's p_other untouched.
        assert_eq!(reg.take_p2p_object_for_device(dev1a), Some((dev1a, dev1b)));
        assert_eq!(reg.take_p2p_object_for_device(dev1a), Some((dev1a, dev1b)));
        assert_eq!(reg.take_p2p_object_for_device(dev1a), None);
        assert_eq!(
            reg.p2p_object_destroy(sess1, p1),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(
            reg.p2p_object_destroy(sess1, p2),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(reg.p2p_object_devices(sess2, p_other), Some((dev2a, dev2b)));

        // Draining sess2 removes p_other once.
        assert_eq!(reg.take_p2p_object_for_session(sess2), Some((dev2a, dev2b)));
        assert_eq!(reg.take_p2p_object_for_session(sess2), None);
        assert_eq!(
            reg.p2p_object_destroy(sess2, p_other),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
    }

    #[test]
    fn gv11b_zero_fb_descriptor_gpu_fb_and_ce_info() {
        let uuid = [0x0bu8; 16];
        let desc = UvmGpuDescriptor::gv11b(uuid);
        assert!(desc.is_zero_fb());
        assert_eq!(desc.reserved_fb_bytes, 0);
        assert_eq!(desc.dma_addressable_limit, (1u64 << 40) - 1);
        assert_eq!(
            desc.dma_addressable_limit,
            (1u64 << GpuProperties::dma_bits_for_arch(ARCH_VOLTA2)) - 1
        );
        assert!(desc.name.starts_with(b"NVIDIA Jetson AGX Xavier (GV11B)\0"));

        let mut reg = UvmInterfaceRegistry::new(false, false);
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();

        let client = UvmGpuClientInfo {
            h_client: 0,
            h_smc_part_ref: 0,
        };
        let info = reg.get_gpu_info(&uuid, client).unwrap();
        assert_eq!((info.gpu_arch, info.gpu_implementation), (0x150, 0xb));
        assert_eq!(
            (info.host_class, info.ce_class, info.compute_class),
            (0xc36f, 0xc3b5, 0xc3c0)
        );
        assert_eq!((info.gpc_count, info.tpc_count), (1, 4));

        // Zero FB: queryFbInfo leaves every field zeroed, never "size - 1" wrapping.
        let fb = reg.get_fb_info(dev).unwrap();
        assert_eq!(fb.max_allocatable_address, 0);
        assert_eq!(fb.heap_size, 0);
        assert_eq!(fb.reserved_heap_size, 0);
        assert_eq!(fb.max_vidmem_page_size, 0);

        // Four LCEs, none of them an NVLink P2P engine.
        let caps = reg.query_copy_engines_caps(dev).unwrap();
        for (idx, ce) in caps.copy_engine_caps.iter().enumerate() {
            assert_eq!(ce.flags & ce_cap_bits::SUPPORTED != 0, idx < 4, "CE {idx}");
            assert_eq!(ce.flags & ce_cap_bits::NVLINK_P2P, 0, "CE {idx}");
        }

        // A discrete GV100 keeps nine CEs with NVLink P2P from CE 3.
        let v100 = [0x64u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(v100))
            .unwrap();
        let dev_v100 = reg.device_create(sess, &v100).unwrap();
        let caps = reg.query_copy_engines_caps(dev_v100).unwrap();
        assert_ne!(caps.copy_engine_caps[8].flags & ce_cap_bits::SUPPORTED, 0);
        assert_ne!(caps.copy_engine_caps[3].flags & ce_cap_bits::NVLINK_P2P, 0);
        assert_ne!(
            reg.get_fb_info(dev_v100).unwrap().max_allocatable_address,
            0
        );
    }

    #[test]
    fn pma_alloc_pages_stays_inside_the_pma_window() {
        // a 1 GiB card: internal pool floor at 512 MiB, PMA window [256 MiB, 512 MiB)
        let (base, limit) = (0x1000_0000u64, 0x2000_0000u64);
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let desc = UvmGpuDescriptor::tesla_v100([0x66; 16], 0x1db1, 1 << 30);
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_window(&[0x66; 16], base, limit);
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &[0x66; 16]).unwrap();
        let frames = (limit - base) / 0x20_0000;
        for i in 0..frames {
            let mut page = [0u64; 1];
            assert_eq!(reg.pma_alloc_pages(dev, 0x20_0000, &mut page), NvStatus::OK);
            assert_eq!(page[0], base + i * 0x20_0000);
        }
        // the next frame would be the RM-internal pool at the floor: refused
        let mut page = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(dev, 0x20_0000, &mut page),
            NV_ERR_INSUFFICIENT_RESOURCES,
            "PMA handed out {:#x}, at or past its limit {limit:#x}",
            page[0]
        );
    }

    #[test]
    fn pma_alloc_pages_refuses_every_frame_with_no_window() {
        // register_live_gv100 with the window off: (0, 0). No frame may come from the RM heap.
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let desc = UvmGpuDescriptor::tesla_v100([0x67; 16], 0x1db1, 32 << 30);
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_window(&[0x67; 16], 0, 0);
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &[0x67; 16]).unwrap();
        let mut page = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(dev, 0x20_0000, &mut page),
            NV_ERR_INSUFFICIENT_RESOURCES,
            "PMA with no window handed out {:#x}",
            page[0]
        );
    }

    #[test]
    fn internal_gpu_va_stays_inside_pde0_window() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let window_size = UVM_HW_PDE0_WINDOW_END - UVM_HW_PDE0_WINDOW_BASE;
        let desc = UvmGpuDescriptor::tesla_v100_32gb([0x55; 16]);
        reg.add_probed_gpu(desc).unwrap();
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &[0x55; 16]).unwrap();
        let (vas, _) = reg.address_space_create(device, 0, 1 << 40, false).unwrap();
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 0x1000,
            alignment: 0x1000,
            b_contiguous_phys_alloc: 1,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let fb = reg.memory_alloc_fb(vas, window_size, &mut info).unwrap();
        assert!(fb >= UVM_HW_PDE0_WINDOW_END);
        assert_eq!(reg.memory_free(vas, fb), NvStatus::OK);
        let backing = UvmSysmemBacking {
            cpu_ptr: 0x1000,
            gpu_id: 1,
            pde3: 1,
            pde0: 2,
            lifetime: 1,
        };
        let va = reg
            .allocate_owned_sysmem(vas, window_size - 0x1000, backing, &mut info)
            .unwrap();
        assert_eq!(va, UVM_HW_PDE0_WINDOW_BASE);
        assert_eq!(
            reg.alloc_internal_gpu_va(1, 1, 0x1000),
            Some(UVM_HW_PDE0_WINDOW_END - 0x1000)
        );
        assert_eq!(reg.alloc_internal_gpu_va(1, 0x2000, 0x1000), None);
        assert!(reg.retire_owned_sysmem(vas, va, |_, _, _| false));
        assert_eq!(reg.alloc_internal_gpu_va(1, 0x2000, 0x1000), None);
        reg.reclaim_sysmem(|backing, _, _, _, _| {
            assert_eq!(backing.lifetime, 1);
            UvmSysmemReclaim::Released
        });
        assert_eq!(
            reg.alloc_internal_gpu_va(1, window_size, 0x1000),
            Some(UVM_HW_PDE0_WINDOW_BASE)
        );
    }

    #[test]
    fn va_and_pma_allocators_reject_overflow_and_vram_overrun() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb([0x55; 16]);
        desc.fb_size_bytes = 0x0400_0000; // 64 MiB
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &[0x55; 16]).unwrap();

        // Overflowing internal GPU VA request returns None without mutating next_gpu_va.
        let before = reg.next_gpu_va;
        assert_eq!(reg.alloc_internal_gpu_va(0, u64::MAX, 0x1000), None);
        assert_eq!(reg.alloc_internal_gpu_va(0, 0x1000, 0x3000), None);
        assert_eq!(reg.next_gpu_va, before);

        // PMA allocation exceeding VRAM fails atomically and takes no frame.
        let mut pages = [0u64; 33]; // 33 * 2 MiB = 66 MiB > 64 MiB
        assert_eq!(
            reg.pma_alloc_pages(dev, 0x20_0000, &mut pages),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
        // Smaller allocation still succeeds cleanly starting at 0x100_0000 (initial pma_base).
        let mut ok_pages = [0u64; 2];
        assert_eq!(
            reg.pma_alloc_pages(dev, 0x20_0000, &mut ok_pages),
            NvStatus::OK
        );
        assert!(ok_pages[1] > ok_pages[0]);
    }

    /// Sinks: each accessor of a stored user RM handle (set/unset page directory: `vas_user_handles`;
    /// external PTEs and phys addrs: `duped_handle_info`; bind and stop channel: `retained_channel_info`) runs the
    /// caller's re-check with the dup-time owner, and gives no handle when the check refuses.
    #[test]
    fn bridge_accessors_recheck_the_stored_owner() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid0 = [0x11u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid0))
            .unwrap();
        reg.register_gpu(&uuid0).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let d0 = reg.device_create(sess, &uuid0).unwrap();
        let owner = BridgeOwner {
            pid: 77,
            admin: false,
            client_pid: 77,
            object_id: 0,
        };
        let refused = crate::uvm::status::OTHER_DEVICE_FOUND;
        let (client, vas_h, mem_h, ch_h) = (0xc1d0_0001, 0xbeef_0001, 0xfeed_0001, 0xaaaa_0001);
        let (vas, _) = reg.dup_address_space(d0, client, vas_h, owner).unwrap();
        let dm = reg.dup_memory(d0, client, mem_h, owner, 0).unwrap();
        let rch = reg.retain_channel(vas, client, ch_h, owner).unwrap();

        // The check sees the stored owner and handles; an OK check gives the handles.
        let mut seen = None;
        assert_eq!(
            reg.vas_user_handles_checked(vas, |o, c, h| {
                seen = Some((o, c, h));
                NvStatus::OK
            }),
            Ok(Some((client, vas_h)))
        );
        assert_eq!(seen, Some((owner, client, vas_h)));
        assert_eq!(
            reg.duped_handle_info(dm, |o, c, h| {
                seen = Some((o, c, h));
                NvStatus::OK
            }),
            Ok(Some((d0, client, mem_h, 0)))
        );
        assert_eq!(seen, Some((owner, client, mem_h)));
        assert_eq!(
            reg.retained_channel_info(rch, |o, c, h| {
                seen = Some((o, c, h));
                NvStatus::OK
            }),
            Ok(Some((vas, client, ch_h)))
        );
        assert_eq!(seen, Some((owner, client, ch_h)));

        // A refused check gives its status and no handle, at each accessor.
        assert_eq!(
            reg.vas_user_handles_checked(vas, |_, _, _| refused),
            Err(refused),
            "set/unset page directory must not reach a re-used VA space handle"
        );
        assert_eq!(
            reg.duped_handle_info(dm, |_, _, _| refused),
            Err(refused),
            "external PTEs/phys addrs must not reach a re-used memory handle"
        );
        assert_eq!(
            reg.retained_channel_info(rch, |_, _, _| refused),
            Err(refused),
            "bind/stop channel must not reach a re-used channel handle"
        );

        // No stored user handle: no check runs, and the accessor gives none.
        let (own_vas, _) = reg.address_space_create(d0, 0, 1 << 40, false).unwrap();
        assert_eq!(
            reg.vas_user_handles_checked(own_vas, |_, _, _| panic!("no user handle to check")),
            Ok(None)
        );
        assert_eq!(
            reg.duped_handle_info(0x7777, |_, _, _| panic!("no user handle to check")),
            Ok(None)
        );
        assert_eq!(
            reg.retained_channel_info(0x7777, |_, _, _| panic!("no user handle to check")),
            Ok(None)
        );
    }

    fn pma_registry(fb_size_bytes: u64, uuid: [u8; 16]) -> (UvmInterfaceRegistry, u64) {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.fb_size_bytes = fb_size_bytes;
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        (reg, dev)
    }

    #[test]
    fn pma_small_and_large_pages_are_unique_aligned_and_come_back() {
        let (mut reg, dev) = pma_registry(0x0400_0000, [0x5a; 16]);
        let mut small = [0u64; 3];
        assert_eq!(reg.pma_alloc_pages(dev, 0x1_0000, &mut small), NvStatus::OK);
        assert!(small[0] != small[1] && small[1] != small[2] && small[0] != small[2]);
        let mut large = [0u64; 2];
        assert_eq!(
            reg.pma_alloc_pages(dev, 0x40_0000, &mut large),
            NvStatus::OK
        );
        for p in large {
            assert_eq!(p & 0x3f_ffff, 0, "4 MiB page {p:#x} is aligned");
            for s in small {
                assert!(s < p || s >= p + 0x40_0000, "pages overlap");
            }
        }
        assert_eq!(reg.pma_free_pages(dev, &small, 0x1_0000), NvStatus::OK);
        assert_eq!(reg.pma_free_pages(dev, &large, 0x40_0000), NvStatus::OK);
        let mut all = [0u64; 14];
        assert_eq!(reg.pma_alloc_pages(dev, 0x20_0000, &mut all), NvStatus::OK);
        assert_eq!(reg.pma_free_pages(dev, &all, 0x20_0000), NvStatus::OK);
        // A page larger than the whole window fails cleanly (no index overflow).
        let mut huge = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(dev, 1 << 63, &mut huge),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
    }
    #[test]
    fn contiguous_fb_alloc_supports_over_4gib_and_tracks_true_phys_offset_with_pending_frees() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb([0x61; 16]);
        desc.gpu_id = 1;
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &[0x61; 16]).unwrap();
        let (vas, _) = reg.address_space_create(dev, 0, 1 << 40, false).unwrap();

        let five_gib = 5u64 << 30;
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 1,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let va1 = reg.memory_alloc_fb(vas, five_gib, &mut info).unwrap();
        assert_eq!(info.gpu_phys_offset, 0);

        // Next contiguous allocation must advance past the full 5 GiB physical extent
        // (independent of the VA's low 32 bits).
        let mut info2 = info;
        info2.h_phys_handle = 0;
        let va2 = reg.memory_alloc_fb(vas, 1u64 << 30, &mut info2).unwrap();
        assert_eq!(info2.gpu_phys_offset, five_gib);
        assert!(va2 >= va1 + five_gib);

        // Pending free retains its physical reservation above 4 GiB until reclaimed.
        assert_eq!(reg.memory_free_with(vas, va2, |_, _| true), NvStatus::OK);
        reg.next_gpu_va = va2 + (1u64 << 32);
        let mut info3 = info;
        info3.h_phys_handle = 0;
        let _va3 = reg.memory_alloc_fb(vas, 1u64 << 30, &mut info3).unwrap();
        assert_eq!(info3.gpu_phys_offset, five_gib + (1u64 << 30));

        // Reclaiming the pending free allows the 1 GiB range at 5 GiB to be reused.
        assert!(!reg.reclaim_pending_fb_frees(|_, _| false));
        let mut info4 = info;
        info4.h_phys_handle = 0;
        reg.next_gpu_va = (0x8_0000_0000) + five_gib;
        let _va4 = reg.memory_alloc_fb(vas, 1u64 << 30, &mut info4).unwrap();
        assert_eq!(info4.gpu_phys_offset, five_gib);
    }

    #[test]
    fn dup_allocation_rejects_owned_sysmem_without_creating_slot() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x62; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.gpu_id = 2;
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let (vas1, _) = reg.address_space_create(dev, 0, 1 << 40, false).unwrap();
        let (vas2, _) = reg
            .dup_address_space(dev, 0xc1d0_0001, 0xbeef_0002, BridgeOwner::default())
            .unwrap();

        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let backing = UvmSysmemBacking {
            cpu_ptr: 0xdead_0000,
            gpu_id: 2,
            pde3: 0,
            pde0: 0,
            lifetime: 0,
        };
        let owned_va = reg
            .allocate_owned_sysmem(vas1, 4096, backing, &mut info)
            .unwrap();
        let slots_before = reg.allocs.iter().flatten().count();
        let next_va_before = reg.next_gpu_va;
        assert_eq!(
            reg.dup_allocation(vas1, owned_va, vas2, 4096),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        assert_eq!(reg.allocs.iter().flatten().count(), slots_before);
        assert_eq!(reg.next_gpu_va, next_va_before);

        // Non-owned sysmem path (`memory_alloc_sys`) remains supported.
        let mut sys_info = info;
        sys_info.h_phys_handle = 0;
        let non_owned_va = reg.memory_alloc_sys(vas1, 4096, &mut sys_info).unwrap();
        let dup_va = reg.dup_allocation(vas1, non_owned_va, vas2, 4096).unwrap();
        assert_eq!(reg.memory_cpu_map(vas2, dup_va, 4096), Ok(dup_va));
    }

    #[test]
    fn hardware_va_allocations_are_scoped_per_gpu_including_pending_reservations() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0x71; 16];
        let uuid_b = [0x72; 16];
        let mut desc_a = UvmGpuDescriptor::tesla_v100_32gb(uuid_a);
        desc_a.gpu_id = 10;
        let mut desc_b = UvmGpuDescriptor::tesla_v100_32gb(uuid_b);
        desc_b.gpu_id = 11;
        reg.add_probed_gpu(desc_a).unwrap();
        reg.add_probed_gpu(desc_b).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev_a = reg.device_create(sess, &uuid_a).unwrap();
        let dev_b = reg.device_create(sess, &uuid_b).unwrap();
        let (vas_a, _) = reg.address_space_create(dev_a, 0, 1 << 40, false).unwrap();
        let (vas_b, _) = reg.address_space_create(dev_b, 0, 1 << 40, false).unwrap();

        let window_size = UVM_HW_PDE0_WINDOW_END - UVM_HW_PDE0_WINDOW_BASE;
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let backing_a = UvmSysmemBacking {
            cpu_ptr: 0x1000,
            gpu_id: 10,
            pde3: 1,
            pde0: 2,
            lifetime: 1,
        };
        let va_a = reg
            .allocate_owned_sysmem(vas_a, window_size, backing_a, &mut info)
            .unwrap();
        assert_eq!(va_a, UVM_HW_PDE0_WINDOW_BASE);
        assert_eq!(reg.alloc_internal_gpu_va(10, 8192, 0x1000), None);

        // GPU B's 512 MiB window is independent, so both GPFIFO and hardware sysmem succeed at base.
        assert_eq!(
            reg.alloc_internal_gpu_va(11, 8192, 0x1000),
            Some(UVM_HW_PDE0_WINDOW_BASE)
        );
        let mut info_b = info;
        info_b.h_phys_handle = 0;
        let backing_b = UvmSysmemBacking {
            cpu_ptr: 0x2000,
            gpu_id: 11,
            pde3: 3,
            pde0: 4,
            lifetime: 2,
        };
        let va_b = reg
            .allocate_owned_sysmem(vas_b, 8192, backing_b, &mut info_b)
            .unwrap();
        assert_eq!(va_b, UVM_HW_PDE0_WINDOW_BASE);
        assert_eq!(
            reg.alloc_internal_gpu_va(11, 8192, 0x1000),
            Some(UVM_HW_PDE0_WINDOW_BASE + 8192)
        );

        // Pending unmap on GPU A stays reserved for GPU A while leaving GPU B unaffected.
        assert!(reg.retire_owned_sysmem(vas_a, va_a, |_, _, _| false));
        assert_eq!(reg.alloc_internal_gpu_va(10, 4096, 0x1000), None);
        assert_eq!(
            reg.alloc_internal_gpu_va(11, 8192, 0x1000),
            Some(UVM_HW_PDE0_WINDOW_BASE + 8192)
        );
    }

    #[test]
    fn hardware_va_bitmap_fills_all_alloc_slots_and_skips_occupied_and_pending_runs() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x73; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.gpu_id = 12;
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(dev, 0, 1 << 40, false).unwrap();

        let backing = UvmSysmemBacking {
            cpu_ptr: 0x3000,
            gpu_id: 12,
            pde3: 1,
            pde0: 2,
            lifetime: 1,
        };
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        // Fill all 1024 slots with consecutive 4 KiB hardware sysmem allocations.
        for i in 0..MAX_UVM_ALLOCS {
            info.h_phys_handle = 0;
            let va = reg
                .allocate_owned_sysmem(vas, 0x1000, backing, &mut info)
                .unwrap();
            assert_eq!(va, UVM_HW_PDE0_WINDOW_BASE + (i as u64) * 0x1000);
        }
        assert_eq!(
            reg.alloc_internal_gpu_va(12, 0x1000, 0x1000),
            Some(UVM_HW_PDE0_WINDOW_BASE + (MAX_UVM_ALLOCS as u64) * 0x1000)
        );

        // Fail unmap on page 0 and page 2, confirm unmap on page 1 -> 1-page gap at page 1.
        // A 2-page request must skip the 1-page gap and the pending page 2, landing after slot 1023.
        let va0 = UVM_HW_PDE0_WINDOW_BASE;
        let va1 = UVM_HW_PDE0_WINDOW_BASE + 0x1000;
        let va2 = UVM_HW_PDE0_WINDOW_BASE + 0x2000;
        assert!(reg.retire_owned_sysmem(vas, va0, |_, _, _| false));
        assert!(reg.retire_owned_sysmem(vas, va1, |_, _, _| true));
        assert!(reg.retire_owned_sysmem(vas, va2, |_, _, _| false));
        assert_eq!(reg.alloc_internal_gpu_va(12, 0x1000, 0x1000), Some(va1));
        assert_eq!(
            reg.alloc_internal_gpu_va(12, 0x2000, 0x1000),
            Some(UVM_HW_PDE0_WINDOW_BASE + (MAX_UVM_ALLOCS as u64) * 0x1000)
        );
        // Once pending frees retire, page 0..=2 becomes free for a 3-page request.
        reg.reclaim_sysmem(|_, _, _, _, _| UvmSysmemReclaim::Released);
        assert_eq!(reg.alloc_internal_gpu_va(12, 0x3000, 0x1000), Some(va0));
    }

    #[test]
    fn sysmem_reclaim_bounds_hardware_retries_and_resumes_after_the_budget() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x66; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(device, 0, 1 << 40, false).unwrap();

        for (id, lifetime) in [1, 1, 1, 2, 1, 3].into_iter().enumerate() {
            let backing = UvmSysmemBacking {
                cpu_ptr: id,
                gpu_id: 0,
                pde3: 1,
                pde0: 2,
                lifetime,
            };
            let mut info = UvmGpuAllocInfo {
                gpu_phys_offset: 0,
                page_size: 0x1000,
                alignment: 0x1000,
                b_contiguous_phys_alloc: 0,
                b_mem_grows_down: 0,
                b_persistent_vidmem: 0,
                h_phys_handle: 0,
                b_unprotected: 0,
            };
            let va = reg
                .allocate_owned_sysmem(vas, 0x1000, backing, &mut info)
                .unwrap();
            assert!(reg.retire_owned_sysmem(vas, va, |_, _, _| false));
        }

        for (succeed, expected_attempts, remaining, expected_retry) in [
            (false, [0, 1], &[0, 1, 2, 4, 5][..], true),
            (true, [2, 4], &[0, 1, 5][..], true),
            (true, [0, 1], &[5][..], false),
        ] {
            let mut attempts = std::vec::Vec::new();
            let retry = reg.reclaim_sysmem(|backing, _, _, _, can_retry| match backing.lifetime {
                2 => UvmSysmemReclaim::Released,
                3 => UvmSysmemReclaim::Retained,
                _ if can_retry => {
                    attempts.push(backing.cpu_ptr);
                    UvmSysmemReclaim::Retried(succeed)
                }
                _ => UvmSysmemReclaim::Deferred,
            });
            assert_eq!(attempts, expected_attempts);
            let retained: std::vec::Vec<_> = reg
                .allocs
                .iter()
                .flatten()
                .filter_map(|alloc| alloc.sysmem.map(|backing| backing.cpu_ptr))
                .collect();
            assert_eq!(retained, remaining);
            assert_eq!(retry, expected_retry);
        }
    }

    #[test]
    fn pma_fragmentation_releases_more_than_256_gaps_without_losing_ownership() {
        const PAGE: u64 = 0x1000;
        const BASE: u64 = 0x100_0000;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x83; 16];
        let desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db1 << 16, 32 << 20);
        let gpu_index = reg.add_probed_gpu(desc).unwrap();
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &uuid).unwrap();
        let mut pages = [0; 601];
        assert_eq!(reg.pma_alloc_pages(device, PAGE, &mut pages), NvStatus::OK);

        for &page in pages.iter().skip(1).step_by(2) {
            assert_eq!(reg.pma_free_pages(device, &[page], PAGE), NvStatus::OK);
        }
        for (index, &page) in pages.iter().enumerate() {
            assert_eq!(page, BASE + index as u64 * PAGE);
            let free = reg
                .find_contiguous_fb_va(gpu_index, page, PAGE, PAGE)
                .unwrap();
            assert_eq!(free.1 == page, index % 2 == 1);
        }
        assert_eq!(reg.pma_free_pages(device, &pages, PAGE), NvStatus::OK);
        assert_eq!(reg.pma.live_pages, 0);
        assert_eq!(
            reg.find_contiguous_fb_va(gpu_index, BASE, 601 * PAGE, PAGE),
            Some((BASE, BASE))
        );
    }

    #[test]
    fn pma_free_walks_fragmented_ranges_in_descending_batches() {
        const PAGE: u64 = 64 << 10;
        const PAGES: usize = 1024;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x85; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &uuid).unwrap();
        let mut pages = [0; PAGES];
        assert_eq!(reg.pma_alloc_pages(device, PAGE, &mut pages), NvStatus::OK);
        let mut fragmented: std::vec::Vec<_> = pages.iter().copied().skip(1).step_by(2).collect();
        assert_eq!(reg.pma_free_pages(device, &fragmented, PAGE), NvStatus::OK);
        fragmented.clear();
        fragmented.extend(pages.iter().rev().copied().skip(1).step_by(2));

        reg.pma.range_reads.set(0);
        assert_eq!(reg.pma_free_pages(device, &fragmented, PAGE), NvStatus::OK);
        assert_eq!(reg.pma.live_pages, 0);
        let reads = reg.pma.range_reads.get();
        assert!(
            reads <= 8 * PAGES,
            "{reads} PMA range reads for {PAGES} pages"
        );
    }

    #[test]
    fn contiguous_fb_walks_fragmented_pma_ranges_and_skips_pending_fb_frees() {
        const GIB: u64 = 1 << 30;
        const PAGE: u64 = 64 << 10;
        const PAGES: usize = 1024;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x86; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100(uuid, 0x1db1 << 16, 16 * GIB))
            .unwrap();
        reg.set_gpu_pma_base(&uuid, 8 * GIB);
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(device, 0, 1 << 40, false).unwrap();
        let mut info = UvmGpuAllocInfo {
            page_size: PAGE,
            alignment: PAGE,
            b_contiguous_phys_alloc: 1,
            gpu_phys_offset: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let fb = reg.memory_alloc_fb(vas, 8 * GIB, &mut info).unwrap();
        assert_eq!(reg.memory_free_with(vas, fb, |_, _| true), NvStatus::OK);
        let mut pages = [0; PAGES];
        assert_eq!(reg.pma_alloc_pages(device, PAGE, &mut pages), NvStatus::OK);
        assert_eq!(pages[0], 8 * GIB);
        let holes: std::vec::Vec<_> = pages.iter().copied().skip(1).step_by(2).collect();
        assert_eq!(reg.pma_free_pages(device, &holes, PAGE), NvStatus::OK);

        reg.pma.range_reads.set(0);
        info.h_phys_handle = 0;
        reg.memory_alloc_fb(vas, 2 * PAGE, &mut info).unwrap();
        assert_eq!(info.gpu_phys_offset, pages[PAGES - 1]);
        let reads = reg.pma.range_reads.get();
        assert!(
            reads <= 2 * PAGES,
            "{reads} PMA range reads for {PAGES} pages"
        );
    }

    #[test]
    fn pma_walks_a_full_registry_of_fragmented_fb_extents() {
        const PAGE: u64 = 0x1000;
        const BASE: u64 = 0x100_0000;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x87; 16];
        let size = BASE + 2 * MAX_UVM_ALLOCS as u64 * PAGE;
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100(uuid, 0x1db1 << 16, size))
            .unwrap();
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(device, 0, 1 << 40, false).unwrap();
        reg.next_gpu_va += BASE;
        let mut info = UvmGpuAllocInfo {
            page_size: PAGE,
            alignment: 2 * PAGE,
            b_contiguous_phys_alloc: 1,
            gpu_phys_offset: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        for index in 0..MAX_UVM_ALLOCS {
            info.h_phys_handle = 0;
            let fb = reg.memory_alloc_fb(vas, PAGE, &mut info).unwrap();
            assert_eq!(info.gpu_phys_offset, BASE + 2 * index as u64 * PAGE);
            if index % 2 == 0 {
                assert_eq!(reg.memory_free_with(vas, fb, |_, _| true), NvStatus::OK);
            }
        }
        reg.allocs.reverse();

        let mut pages = [0; MAX_UVM_ALLOCS];
        assert_eq!(reg.pma_alloc_pages(device, PAGE, &mut pages), NvStatus::OK);
        for (index, page) in pages.into_iter().enumerate() {
            assert_eq!(page, BASE + (2 * index as u64 + 1) * PAGE);
        }
        let mut extra = [u64::MAX];
        assert_eq!(
            reg.pma_alloc_pages(device, PAGE, &mut extra),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
        assert_eq!(extra, [u64::MAX]);
    }

    #[test]
    fn pma_and_contiguous_fb_allocators_prevent_physical_overlap_and_preserve_over_4gib() {
        const PAGE_2M: u64 = 0x20_0000;
        const GIB: u64 = 1u64 << 30;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x81; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db1 << 16, 16 * GIB);
        desc.gpu_id = 13;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 8 * GIB);
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(dev, 0, 1 << 40, false).unwrap();

        let base_info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 1,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };

        // 1) PMA page allocated at 8 GiB blocks an overlapping 9 GiB contiguous FB allocation,
        //    while a 4 GiB contiguous FB allocation in [0, 4 GiB) still succeeds.
        let mut pma_page = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(dev, PAGE_2M, &mut pma_page),
            NvStatus::OK
        );
        assert_eq!(pma_page[0], 8 * GIB);

        let mut info_9g = base_info;
        assert_eq!(
            reg.memory_alloc_fb(vas, 9 * GIB, &mut info_9g),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        let mut info_4g = base_info;
        let va_4g = reg.memory_alloc_fb(vas, 4 * GIB, &mut info_4g).unwrap();
        assert_eq!(info_4g.gpu_phys_offset, 0);

        // Freeing the PMA page and 4 GiB FB allocation restores the full 9 GiB contiguous extent.
        assert_eq!(reg.pma_free_pages(dev, &pma_page, PAGE_2M), NvStatus::OK);
        assert_eq!(reg.memory_free(vas, va_4g), NvStatus::OK);

        let mut info_9g_ok = base_info;
        let va_9g = reg.memory_alloc_fb(vas, 9 * GIB, &mut info_9g_ok).unwrap();
        assert_eq!(info_9g_ok.gpu_phys_offset, 0);

        // 2) Reverse order: with [0, 9 GiB) occupied by contiguous FB, PMA skips past 9 GiB
        //    even though `pma_next_phys` was at 8 GiB + 2 MiB.
        let mut pma_after = [0u64; 2];
        assert_eq!(
            reg.pma_alloc_pages(dev, PAGE_2M, &mut pma_after),
            NvStatus::OK
        );
        assert_eq!(pma_after[0], 9 * GIB);
        assert_eq!(pma_after[1], 9 * GIB + PAGE_2M);
        assert_eq!(reg.pma_free_pages(dev, &pma_after, PAGE_2M), NvStatus::OK);
        assert_eq!(reg.memory_free(vas, va_9g), NvStatus::OK);
    }
    #[test]
    fn pma_wraps_to_its_gpu_floor_after_a_temporary_fb_allocation() {
        const GIB: u64 = 1 << 30;
        const PAGE_2M: u64 = 2 << 20;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x84; 16];
        reg.set_pma_base(7 * GIB);
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100(uuid, 0x1db1 << 16, 16 * GIB))
            .unwrap();
        reg.set_gpu_pma_base(&uuid, 8 * GIB);
        let (session, _) = reg.session_create().unwrap();
        let device = reg.device_create(session, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(device, 0, 1 << 40, false).unwrap();
        let mut info = UvmGpuAllocInfo {
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 1,
            gpu_phys_offset: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };

        let fb = reg.memory_alloc_fb(vas, 15 * GIB, &mut info).unwrap();
        assert_eq!(info.gpu_phys_offset, 0);
        let mut upper = [0];
        assert_eq!(
            reg.pma_alloc_pages(device, PAGE_2M, &mut upper),
            NvStatus::OK
        );
        assert_eq!(upper, [15 * GIB]);
        assert_eq!(reg.memory_free(vas, fb), NvStatus::OK);

        let mut lower = [0];
        assert_eq!(reg.pma_alloc_pages(device, GIB, &mut lower), NvStatus::OK);
        assert_eq!(lower, [8 * GIB]);
        assert_eq!(reg.pma_free_pages(device, &lower, GIB), NvStatus::OK);
        assert_eq!(reg.pma_free_pages(device, &upper, PAGE_2M), NvStatus::OK);
    }
}
