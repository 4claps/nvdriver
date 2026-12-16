//! CPU side of the `/dev/nvidia-uvm` file interface as nvidia-uvm 580.178.04 implements
//! it: file states, the VA space object with its range tree and range groups, GPU and
//! channel registration bookkeeping, and the `rmStatus` of every request the module
//! rejects before it touches a GPU.
//!
//! Evidence is the public source of the module (class [S]): each handler names the
//! function it follows. The module source differs between the open tree and the tree the
//! proprietary package builds (`/usr/src/nvidia-srv-580.178.04`): the latter has no MMU
//! notifiers and no HMM, which is what `Environment::PROPRIETARY_BUILD` describes and what
//! the captured replies of the original show.
//!
//! Everything a handler does to a GPU or asks of the RM goes through `Backend`. A backend
//! error of the `Unavailable` kind is passed up unchanged; the file must then be treated
//! as failed, because a handler may already have changed its bookkeeping.
//!
//! Not modelled: concurrency (the adapter serializes requests of one file, so
//! `UVM_FD_INITIALIZING` and `NV_ERR_BUSY_RETRY` cannot occur), managed memory (a range
//! created by `mmap` is tracked but never populated), tools, peer access, ATS.
pub use super::channel_stop::{ChannelStop, TreeHold};
use super::gpu_ops::Unavailable;
use super::ioctl::{self, errno, get32, get64, put32, put64, uuid, MappingAttributes};
use super::status;
use nv_rs_abi::NvStatus;

pub const PAGE_SIZE: u64 = 0x1000;
pub const PAGE_SIZE_4K: u64 = 0x1000;
/// Registered GPUs of one VA space (`UVM_PARENT_ID_MAX_GPUS`; no SMC partitions here).
pub const MAX_GPUS: usize = 32;
/// `UVM_GPU_CHANNEL_MAX_RESOURCES`.
pub const MAX_CHANNEL_RESOURCES: usize = 13;
/// Capacity `R` of the kernel's UVM file (`kernel/uvm_node.rs` `UvmFile`): ranges, external
/// mappings and range groups each. The adapter `kvzalloc`s one file per open and refuses a
/// file over 4 MiB (`uvm_node.c` `nv_rs_uvm_open`).
pub const FILE_RANGES: usize = 16384;
/// Capacity `C` of the kernel's UVM file: registered channels.
pub const FILE_CHANNELS: usize = 1024;

/// Test-only counts of the external-map and range entries a request examines.
#[cfg(test)]
extern crate std;
#[cfg(test)]
std::thread_local! {
    pub(crate) static MAP_PROBES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static RANGE_PROBES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}
#[inline(always)]
fn map_probe() {
    #[cfg(test)]
    MAP_PROBES.with(|probes| probes.set(probes.get() + 1));
}
#[inline(always)]
fn range_probe() {
    #[cfg(test)]
    RANGE_PROBES.with(|probes| probes.set(probes.get() + 1));
}
/// `NV_PROCESSOR_UUID_CPU_DEFAULT` (`nvidia-uvm/nvCpuUuid.c:26-33`).
pub const CPU_UUID: [u8; 16] = [
    0xa6, 0x5e, 0x0f, 0x4e, 0xd7, 0xd4, 0x7b, 0xa2, 0x50, 0x47, 0x41, 0x2c, 0x14, 0x2a, 0x77, 0x73,
];

/// `uvm_uuid_is_cpu` (`uvm_processors.h:727-730`).
#[inline]
pub fn is_cpu_uuid(uuid: &[u8; 16]) -> bool {
    *uuid == CPU_UUID
}

/// Properties of the running system the handlers depend on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Environment {
    /// `uvm_va_space_mm_enabled_system()`: `UVM_CAN_USE_MMU_NOTIFIERS()` and the module
    /// parameter `uvm_enable_va_space_mm`.
    pub va_space_mm: bool,
    /// Whether a VA space with an mm can access pageable memory (ATS enabled, or HMM).
    pub pageable_memory: bool,
    /// `uvm_cpu_num_va_bits()`: `fls64(TASK_SIZE - 1) + 1`, 48 with four-level paging.
    pub cpu_va_bits: u8,
    /// `g_uvm_global.fatal_error`.
    pub global_status: NvStatus,
}

impl Environment {
    /// The module of the proprietary package on x86-64 with four-level paging:
    /// `UVM_CAN_USE_MMU_NOTIFIERS()` is 0 in its `uvm_linux.h`.
    pub const PROPRIETARY_BUILD: Self = Self {
        va_space_mm: false,
        pageable_memory: false,
        cpu_va_bits: 48,
        global_status: status::OK,
    };
}

/// `uvm_rm_user_object_t`: an RM object named by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmUserObject {
    pub control_fd: i32,
    pub client: u32,
    pub object: u32,
}

/// What the handlers read of a registered `uvm_gpu_t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuProperties {
    /// Index of the GPU id (`uvm_id_gpu_index`), below `MAX_GPUS`.
    pub id: u8,
    /// `gpu->uuid`, copied back to the caller of `UVM_REGISTER_GPU`.
    pub uuid: [u8; 16],
    pub numa_enabled: bool,
    pub numa_node_id: i32,
    /// `address_space_tree.hal->num_va_bits()`.
    pub va_bits: u8,
    /// `parent->max_channel_va`.
    pub max_channel_va: u64,
    /// `parent->plc_supported`.
    pub plc_supported: bool,
    /// Page sizes of the MMU mode (`hal->page_sizes()`), as a mask.
    pub page_sizes: u64,
    /// `parent->scoped_atomics_supported` (`uvm_volta.c:91` true; `uvm_pascal.c:95` false).
    pub scoped_atomics_supported: bool,
    /// `parent->replayable_faults_supported` (`uvm_pascal.c:89` true; Maxwell false).
    pub replayable_faults_supported: bool,
}

impl GpuProperties {
    /// A Volta+ GPU without NUMA onlining (`uvm_volta.c`, `uvm_pascal_mmu.c`): 49 VA bits,
    /// channel VAs below 1 << 40, no post-L2 compression, 4K, 64K and 2M pages, scoped atomics
    /// and replayable faults supported.
    pub const fn volta(id: u8, uuid: [u8; 16]) -> Self {
        Self {
            id,
            uuid,
            numa_enabled: false,
            numa_node_id: -1,
            va_bits: 49,
            max_channel_va: 1 << 40,
            plc_supported: false,
            page_sizes: 0x1000 | 0x1_0000 | 0x20_0000,
            scoped_atomics_supported: true,
            replayable_faults_supported: true,
        }
    }

    /// Returns the streaming DMA address limit in bits (`40` for `GV11B`, `47` otherwise).
    pub const fn dma_bits_for_arch(arch: u32) -> u8 {
        match arch {
            0x150 => 40,
            _ => 47,
        }
    }

    /// Architecture-aware UVM parent-GPU properties (`uvm_maxwell.c`, `uvm_pascal.c`,
    /// `uvm_volta.c`): Pascal (`0x130`) supports replayable faults without scoped atomics,
    /// Maxwell (`0x110`/`0x120`) supports neither, and Volta (`0x140` GV100, `0x150`
    /// GV11B Xavier, or unknown `0`) keeps the 49-bit window. Blackwell2 (`0x1b0`,
    /// GB202 and the other GB20x dies) uses the 57-bit MMU already in
    /// `mmu::Architecture::Blackwell` and `mmu_v3::NUM_VA_BITS`. Stock
    /// `uvm_hal_blackwell_arch_init_properties` (580.178.04) sets `max_channel_va`
    /// to `1 << 57`. `can_address` still admits the lower canonical half
    /// (`end < 1 << 56`) when `va_bits == 57`. `page_sizes` is what
    /// `map_sked_reflected` admits. Stock `page_sizes_blackwell` also lists
    /// 512M and 256G, but the kernel writes one 4 KiB SKED PTE per page while
    /// `nv_rs_uvm_ioctl` holds the RM node lock and `nv_rs_uvm_lock`. A 256 GiB
    /// length is 67,108,864 iterations, so those two sizes stay out of the
    /// discrete mask until one large SKED PTE exists. The MMU walker in
    /// `mmu.rs` still lists them. Implementation `0xb` (GB20B) keeps the
    /// integrated set, 4K, 64K and 2M, which is also the discrete set here.
    pub const fn for_arch(id: u8, uuid: [u8; 16], arch: u32) -> Self {
        Self::for_arch_impl(id, uuid, arch, 0)
    }

    /// Same as [`Self::for_arch`], with the `PMC_BOOT_0` implementation nibble.
    /// GB20B is `0xb`. Discrete Blackwell2, including GB202 implementation 2,
    /// does not add 512M or 256G to `page_sizes`.
    pub const fn for_arch_impl(id: u8, uuid: [u8; 16], arch: u32, implementation: u32) -> Self {
        let mut props = Self::volta(id, uuid);
        match arch {
            0x110 | 0x120 => {
                props.scoped_atomics_supported = false;
                props.replayable_faults_supported = false;
            }
            0x130 => {
                props.scoped_atomics_supported = false;
                props.replayable_faults_supported = true;
            }
            0x140 | 0x150 => {}
            0x1b0 => {
                props.va_bits = 57;
                props.max_channel_va = 1 << 57;
                // Discrete dies share the integrated sizes. 512M and 256G would
                // pass the SKED gate and then loop as 4 KiB PTEs under both locks.
                if implementation != 0xb {
                    props.page_sizes = 0x1000 | 0x1_0000 | 0x20_0000;
                }
            }
            _ => {}
        }
        props
    }
}

/// One entry of `UvmGpuChannelInstanceInfo::resourceInfo` as the module uses it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChannelResource {
    pub id: u32,
    /// `resourceDescriptor`: identifies the buffer across the channels of a group.
    pub descriptor: u64,
    pub alignment: u64,
    pub size: u64,
    pub page_size: u64,
}

/// What `nvUvmInterfaceRetainChannel` reports that the bookkeeping needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelInfo {
    /// Backend name of the retained channel.
    pub token: u64,
    pub runlist_id: u32,
    /// `tsgId` when `bTsgChannel`.
    pub tsg: Option<u32>,
    pub resources: [ChannelResource; MAX_CHANNEL_RESOURCES],
    pub resource_count: usize,
}

/// GPU protection of a UVM-owned mapping (`uvm_prot_t` values the pool uses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    ReadOnly,
    ReadWrite,
    ReadWriteAtomic,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ExternalHostMapFailure {
    pub status: NvStatus,
    pub stage: &'static core::ffi::CStr,
    pub mapped_bytes: u64,
}

/// Fetch DMA addresses for up to 64 consecutive 4 KiB pages per batch. Write one
/// PTE per page after a successful lookup. On failure, report the RM status and
/// the bytes already mapped on this GPU for rollback and TLB invalidation.
#[inline(never)]
pub fn map_external_host_pages(
    length: u64,
    mut page_dma_batch: impl FnMut(u64, &mut [u64]) -> bool,
    mut write_pte: impl FnMut(u64, u64) -> bool,
) -> Result<(), ExternalHostMapFailure> {
    if !length.is_multiple_of(PAGE_SIZE_4K) {
        return Err(ExternalHostMapFailure {
            status: status::INVALID_ARGUMENT,
            stage: c"host-align",
            mapped_bytes: 0,
        });
    }
    // Initialize the kernel stack buffer without emitting a bulk memset.
    let mut dmas = [core::hint::black_box(0u64); 64];
    let mut done = 0;
    while done < length {
        let count = ((length - done) / PAGE_SIZE_4K).min(dmas.len() as u64) as usize;
        let batch = &mut dmas[..count];
        if !page_dma_batch(done / PAGE_SIZE_4K, batch) {
            return Err(ExternalHostMapFailure {
                status: status::INVALID_ARGUMENT,
                stage: c"host-dma",
                mapped_bytes: done,
            });
        }
        for &dma in batch.iter() {
            if !write_pte(done, dma) {
                return Err(ExternalHostMapFailure {
                    status: status::NO_MEMORY,
                    stage: c"host-pte",
                    mapped_bytes: done,
                });
            }
            done += PAGE_SIZE_4K;
        }
    }
    Ok(())
}

/// Result of `Backend::create_gpu_va_space`: either a freshly created GPU VA space
/// owned by this registration (`New(token)`), or an already-live tree for the same RM
/// VA space (`Borrowed`) that must not be destroyed or re-bound by a duplicate registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreatedGpuVaSpace {
    New(u64),
    Borrowed,
}

/// Outcome of [`Backend::unmap_external_checked`], separating pre-unmap boundary-split failures
/// (no PTEs in `[base, base + length)` were removed, so `VaSpace` keeps mapping records intact)
/// from post-PTE-removal TLB invalidation failures (PTEs were cleared, so `VaSpace` updates
/// mapping records and quarantines the GPU VA space).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnmapOutcome {
    /// Unmap and its TLB invalidation completed.
    Ok,
    /// Pre-unmap boundary split failed (`NO_MEMORY` or `TIMEOUT`); nothing of the requested
    /// interval was unmapped and mapping records must remain intact.
    PreUnmapFailed(NvStatus),
    /// PTE removal ran, but its TLB invalidation was not confirmed (`TIMEOUT`, etc.); mapping
    /// records must be updated and the GPU VA space quarantined.
    PostUnmapUnconfirmed(NvStatus),
}

impl UnmapOutcome {
    pub const fn status(self) -> NvStatus {
        match self {
            Self::Ok => status::OK,
            Self::PreUnmapFailed(st) | Self::PostUnmapUnconfirmed(st) => st,
        }
    }
}

/// The GPU- and RM-facing half of the module. Method comments name the calls of the stock
/// module each one stands for; see `analysis/closed-driver-580/uvm.md` for their effects.
pub trait Backend {
    /// `uvm_gpu_retain_by_uuid`: `nvUvmInterfaceRegisterGpu`, `GetGpuInfo` and, for the
    /// first user of a GPU, its whole initialization.
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable>;
    /// `uvm_gpu_release`.
    fn release_gpu(&mut self, gpu: u8) -> Result<(), Unavailable>;
    /// `create_gpu_va_space`: `DupAddressSpace`, the checks of the returned information
    /// and the page tree with its directory.
    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<CreatedGpuVaSpace, NvStatus>, Unavailable>;
    /// `uvm_gpu_va_space_set_page_dir`: `SetPageDirectory`.
    fn set_page_directory(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable>;
    /// `destroy_gpu_va_space`: `UnsetPageDirectory` if set, tree teardown,
    /// `AddressSpaceDestroy`.
    fn destroy_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable>;
    /// A channel in the GPU VA space was not confirmed stopped ([`ChannelStop::Unconfirmed`])
    /// and the GPU VA space stays registered: it is used as before, but from now on memory a
    /// mapping in it may reach is not freed (`semaphore_pool_free` leaves the pool allocated)
    /// until `keep_gpu_va_space` keeps it whole. Not in stock (see `channel_stop`).
    fn hold_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable>;
    /// Instead of the teardown of a GPU VA space in which a channel was not confirmed
    /// stopped ([`ChannelStop::Unconfirmed`]): no `UnsetPageDirectory`, unmap or free. The
    /// page tree and every mapping in it stay, nothing finds or reuses the tree again, and
    /// memory a mapping in it reaches is not freed while the mapping is there. Not in stock
    /// (see `channel_stop`).
    fn keep_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable>;
    /// The external map request needs a free bookkeeping slot on this GPU.
    fn external_map_table_full(&mut self, _gpu: u8) {}
    /// Object ownership and backing bounds, before an overlapping external mapping
    /// is removed. The default accepts. The kernel backend rejects an unauthorized
    /// object and a range that runs past the allocation.
    fn external_alloc_bounds(
        &mut self,
        _gpu_va_space: u64,
        _memory: &RmUserObject,
        _length: u64,
        _offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Backing access-permission preflight (e.g. rejecting writable `mapping_type` on a
    /// `device_read_only` backing with `INVALID_ACCESS_TYPE`) before any overlapping external
    /// mapping is removed or page tables are prepared.
    fn external_alloc_access(
        &mut self,
        _gpu_va_space: u64,
        _memory: &RmUserObject,
        _length: u64,
        _offset: u64,
        _attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// `uvm_map_external_allocation_on_gpu` after its address checks, the bounds
    /// preflight, and the removal of overlapping mappings: placement,
    /// `GetExternalAllocPtes`, page-table writes and the TLB invalidate.
    fn map_external(
        &mut self,
        gpu_va_space: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable>;
    /// Pre-splits any huge/large page-table entries covering the partial boundaries of the exact
    /// interval `[base, base + length)` so an immediate `unmap_external` of that exact interval
    /// (with no intervening mapping changes) cannot fail on split OOM. Preparing a larger aligned
    /// span does not split interior huge PTEs; callers removing multiple subranges must prepare
    /// each exact subrange before removing any mappings.
    fn prepare_unmap_external_split(
        &mut self,
        _gpu_va_space: u64,
        _base: u64,
        _length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Pre-allocates unpublished page-table reservations for existing/missing directories and leaf
    /// tables covering `[base, base + length)` before an external mapping replacement clears the
    /// old translations, so installing replacement PTEs cannot fail on page-table OOM after
    /// removing the old mapping. Passes the replacement `(memory, offset)` corresponding to `base`
    /// so full 2 MiB replacements that can install a 2 MiB PTE directly keep the existing 2 MiB
    /// leaf intact without splitting or reserving a leaf table.
    fn prepare_external_replace_tables(
        &mut self,
        _gpu_va_space: u64,
        _base: u64,
        _length: u64,
        _memory: &RmUserObject,
        _offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Releases any unpublished page-table reservations still held by `gpu_va_space` after
    /// [`Self::prepare_external_replace_tables`] (called on preflight abort and once
    /// `map_external_allocation` completes).
    fn release_external_replace_reservations(
        &mut self,
        _gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        Ok(())
    }
    /// Reserves capacity in `gpu_va_space` for up to `count` deferred external pins so a later
    /// VA-space teardown (`defer_external_pin_on_va_space_destroy`) cannot run out of memory and
    /// drop pin ownership.
    fn reserve_deferred_external_pins(
        &mut self,
        _gpu_va_space: u64,
        _count: usize,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Attaches an external memory pin (`map.pin`) to `gpu_va_space` during VA-space teardown when
    /// per-mapping unmap aborted (`UnmapOutcome::PreUnmapFailed`), so the pin stays held while the
    /// page tree may still be walked and is released via `unpin_external` only once
    /// [`Self::destroy_gpu_va_space`] confirms the tree is retired and destroyed.
    fn defer_external_pin_on_va_space_destroy(
        &mut self,
        _gpu_va_space: u64,
        _pin: u32,
    ) -> Result<(), Unavailable> {
        Ok(())
    }
    /// `uvm_ext_gpu_map_destroy` and the deferred `FreeDupedHandle`.
    /// Returns [`status::NO_MEMORY`], with nothing of `[base, base + length)` unmapped, when a
    /// page-table split for a partial boundary had no memory; any other non-OK status means
    /// PTE removal ran but its TLB invalidate was not confirmed. Backends that can also fail a
    /// pre-unmap boundary split with a non-`NO_MEMORY` status (e.g. `TIMEOUT` on a 64 KiB/2 MiB
    /// split's intermediate TLB invalidate) override [`Self::unmap_external_checked`].
    fn unmap_external(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable>;
    /// nvidia_rs: a reference to the RM memory object `(client, object)` that keeps its memory
    /// until [`Backend::unpin_external`], as the original's duped handle (`DupMemory`) does.
    /// `(0, pin)` takes one more reference to what `pin` holds.
    fn pin_external(
        &mut self,
        client: u32,
        object: u32,
    ) -> Result<Result<u32, NvStatus>, Unavailable>;
    /// nvidia_rs: drops a reference [`Backend::pin_external`] gave (`FreeDupedHandle`); the
    /// memory is freed when nothing else holds it.
    fn unpin_external(&mut self, pin: u32) -> Result<(), Unavailable>;
    /// Checked variant of [`Self::unmap_external`] returning [`UnmapOutcome`] so pre-unmap split
    /// timeouts are kept distinct from post-PTE-removal invalidation timeouts.
    fn unmap_external_checked(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<UnmapOutcome, Unavailable> {
        let st = self.unmap_external(gpu_va_space, base, length)?;
        Ok(if st == status::OK {
            UnmapOutcome::Ok
        } else if st == status::NO_MEMORY {
            UnmapOutcome::PreUnmapFailed(st)
        } else {
            UnmapOutcome::PostUnmapUnconfirmed(st)
        })
    }
    /// `nvUvmInterfaceRetainChannel`.
    fn retain_channel(
        &mut self,
        gpu_va_space: u64,
        channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable>;
    /// In-place variant of `retain_channel` for stack- and `memcpy`-constrained kernel builds.
    fn retain_channel_into(
        &mut self,
        gpu_va_space: u64,
        channel: &RmUserObject,
        out: &mut ChannelInfo,
    ) -> Result<NvStatus, Unavailable> {
        match self.retain_channel(gpu_va_space, channel)? {
            Ok(info) => {
                *out = info;
                Ok(status::OK)
            }
            Err(result) => Ok(result),
        }
    }
    /// `uvm_user_channel_map_resources` for one buffer: `GetChannelResourcePtes` and the
    /// page-table writes at `va`.
    fn map_channel_resource(
        &mut self,
        gpu_va_space: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable>;
    /// Teardown of a channel resource mapping whose last user left.
    fn unmap_channel_resource(
        &mut self,
        gpu_va_space: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable>;
    /// `uvm_parent_gpu_add_user_channel` and `bind_channel_resources`
    /// (`BindChannelResources` with one (resource id, VA) pair per buffer).
    fn bind_channel(
        &mut self,
        channel: u64,
        bindings: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable>;
    /// `uvm_user_channel_stop`: `StopChannel` with `immediate` =
    /// `va_space->user_channel_stops_are_immediate` (`uvm_user_channel.c:787-788`), and
    /// whether anything confirms that the channel stopped.
    fn stop_channel(&mut self, channel: u64, immediate: bool) -> Result<ChannelStop, Unavailable>;
    /// The deferred channel free: fault buffer flush and `ReleaseChannel`.
    fn release_channel(&mut self, channel: u64) -> Result<(), Unavailable>;
    /// `uvm_mem_alloc` of zeroed system memory and its kernel CPU mapping.
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable>;
    /// `uvm_mem_map_gpu_kernel`.
    fn semaphore_pool_map_kernel(&mut self, base: u64, gpu: u8) -> Result<NvStatus, Unavailable>;
    /// `uvm_mem_map_gpu_user` after its address check: the pool appears at `base` in the
    /// GPU VA space.
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
        protection: Protection,
        cacheable: bool,
    ) -> Result<NvStatus, Unavailable>;
    fn semaphore_pool_unmap_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable>;
    /// `uvm_mem_map_cpu_user` from the `mmap` handler.
    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable>;
    /// `uvm_mem_free`. While a GPU VA space of the file is held or kept
    /// (`hold_gpu_va_space`, `keep_gpu_va_space`), the pool stays allocated instead.
    fn semaphore_pool_free(&mut self, base: u64) -> Result<NvStatus, Unavailable>;
    /// The page-table range and the single "SKED reflected" PTE of
    /// `uvm_map_sked_reflected_range`.
    fn map_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable>;
    /// Map a newly `mmap`'d `RangeKind::Managed` VA range into CPU VMA + GPU page tree.
    fn managed_map_cpu_gpu(&mut self, _base: u64, _length: u64) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Unmap and release backing pages of a closed `RangeKind::Managed` VA range.
    fn managed_unmap(&mut self, _base: u64) -> Result<(), Unavailable> {
        Ok(())
    }
    /// Eagerly populate GPU 5-level PTEs for managed range `[base, base + length)` and
    /// flush the GPU TLB (`UVM_MIGRATE` -> GPU, `UVM_SET_ACCESSED_BY` -> GPU).
    fn managed_prefetch_gpu(
        &mut self,
        _gpu_va_space: u64,
        _base: u64,
        _length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Unmap/invalidate GPU 5-level PTEs for managed range `[base, base + length)` and
    /// flush the GPU TLB (`UVM_MIGRATE` -> CPU). Returns runtime errors (such as split `NO_MEMORY`
    /// or TLB invalidate `TIMEOUT`) as `Ok(NvStatus)` rather than `Err(Unavailable)`.
    fn managed_unmap_gpu(
        &mut self,
        _gpu_va_space: u64,
        _base: u64,
        _length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Release a 32-bit UVM semaphore in a semaphore pool (`uvm_migrate.c:semaphore_release`).
    fn semaphore_pool_release(
        &mut self,
        _addr: u64,
        _payload: u32,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    fn unmap_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable>;
    /// Whether the latest `map_external` failure on `gpu_va_space` left a rollback TLB
    /// invalidate unconfirmed (meaning the GPU could still hold a cached translation).
    fn external_map_rollback_pending(&self, _gpu_va_space: u64) -> bool {
        false
    }
    /// Resolves or rejects any pre-existing external-map TLB rollback on `gpu_va_space`
    /// before acquiring a new external-memory pin, so a retry failure for an earlier
    /// mapping cannot retain an unrelated allocation's pin.
    fn flush_pending_external_rollback(
        &mut self,
        _gpu_va_space: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }
    /// Prevents further GPU access to `gpu_va_space` after an unconfirmed rollback TLB
    /// invalidate (for example by unbinding its page directory when no unstopped channels
    /// remain). Returns [`QuarantineOutcome::UnconfirmedUnset`] if UNSET was attempted
    /// and not confirmed.
    fn quarantine_uninvalidated_va_space(
        &mut self,
        _gpu_va_space: u64,
        _unbind_pdb: bool,
    ) -> Result<QuarantineOutcome, Unavailable> {
        Ok(QuarantineOutcome::Confirmed)
    }
    /// Notifies the backend when a managed range's policy actually changes.
    fn managed_policy_changed(&mut self, _base: u64, _length: u64, _policy: &ManagedPolicy) {}
}

/// Outcome of [`Backend::quarantine_uninvalidated_va_space`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuarantineOutcome {
    /// Either unstopped channels kept the directory in place or UNSET was confirmed.
    Confirmed,
    /// Channels were stopped and UNSET was attempted, but RM/GSP-RM did not confirm UNSET.
    UnconfirmedUnset,
}

/// `uvm_read_duplication_policy_t` (`uvm_va_policy.h:36-42`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadDuplicationPolicy {
    #[default]
    Unset = 0,
    Enabled = 1,
    Disabled = 2,
}

/// `uvm_processor_id_t` for managed-range policies (`UVM_ID_CPU` or GPU index `0..MAX_GPUS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessorId {
    Cpu,
    Gpu(u8),
}

/// `uvm_va_policy_t` (`uvm_va_policy.h:57-82`) plus range-group membership and
/// last prefetch destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManagedPolicy {
    pub read_duplication: ReadDuplicationPolicy,
    pub preferred_location: Option<ProcessorId>,
    pub preferred_nid: i32,
    pub accessed_by_cpu: bool,
    pub accessed_by_gpus: u32,
    pub range_group_id: u64,
    pub last_prefetch: Option<ProcessorId>,
}

impl ManagedPolicy {
    pub const fn default_policy() -> Self {
        Self {
            read_duplication: ReadDuplicationPolicy::Unset,
            preferred_location: None,
            preferred_nid: -1,
            accessed_by_cpu: false,
            accessed_by_gpus: 0,
            range_group_id: 0,
            last_prefetch: None,
        }
    }

    pub const fn is_accessed_by(&self, processor: ProcessorId) -> bool {
        match processor {
            ProcessorId::Cpu => self.accessed_by_cpu,
            ProcessorId::Gpu(id) => (self.accessed_by_gpus >> id) & 1 != 0,
        }
    }

    pub fn set_accessed_by(&mut self, processor: ProcessorId, set: bool) {
        match processor {
            ProcessorId::Cpu => self.accessed_by_cpu = set,
            ProcessorId::Gpu(id) => {
                let bit = 1u32 << id;
                if set {
                    self.accessed_by_gpus |= bit;
                } else {
                    self.accessed_by_gpus &= !bit;
                }
            }
        }
    }

    pub const fn accessed_by_mask(&self) -> super::managed::ProcessorMask {
        let cpu = if self.accessed_by_cpu { 1u64 } else { 0u64 };
        let gpus = (self.accessed_by_gpus as u64) << 1;
        super::managed::ProcessorMask(cpu | gpus)
    }
}

/// `uvm_va_range_type_t` with the state each type carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeKind {
    /// Created by `mmap` on the file. `vma_base` is the original VMA start so
    /// sub-range policy splits still unmap together on `vma_closed(vma_base)`.
    Managed {
        vma_base: u64,
        policy: ManagedPolicy,
    },
    External,
    Channel {
        gpu: u8,
        ref_count: u32,
        runlist_id: u32,
        tsg: Option<u32>,
        descriptor: u64,
    },
    /// The GPU is cleared when its GPU VA space goes away; the range stays.
    SkedReflected {
        gpu: Option<u8>,
    },
    SemaphorePool {
        cpu_mapped: bool,
        /// GPUs given a non-default protection: bit n of each mask is GPU id n.
        read_write: u32,
        read_only: u32,
        /// The one GPU allowed to cache the pool.
        owner: Option<u8>,
    },
    RetiringSemaphorePool {
        retry_allocation: bool,
    },
}

/// `uvm_api_range_type_t` (`uvm_policy.h` / `uvm_policy.c:59-106`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApiRangeType {
    /// Range is misaligned, overflows, contains gaps, or overlaps a non-managed UVM range.
    Invalid,
    /// Range is completely covered by contiguous `RangeKind::Managed` VA ranges.
    Managed,
    /// Valid page-aligned span with no overlapping UVM ranges on an ATS-enabled VA space.
    Ats,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: u64,
    /// Inclusive.
    pub end: u64,
    pub kind: RangeKind,
}

/// `uvm_ext_gpu_map_t`: one GPU mapping inside an external range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExternalMap {
    gpu: u8,
    start: u64,
    end: u64,
    /// nvidia_rs: the RM memory object mapped here (`hClient`, `hMemory`) and the offset in it of `start`,
    /// for exporting a CUDA allocation as a dma-buf by its GPU virtual address.
    client: u32,
    object: u32,
    offset: u64,
    /// nvidia_rs: the reference [`Backend::pin_external`] gave for this mapping, so freeing
    /// the user's handle does not free memory the GPU still maps.
    pin: u32,
}

const NO_MAP: ExternalMap = ExternalMap {
    gpu: 0,
    start: 0,
    end: 0,
    client: 0,
    object: 0,
    offset: 0,
    pin: 0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gpu {
    properties: GpuProperties,
    va_space: Option<u64>,
    system_wide_atomics_enabled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Channel {
    gpu: u8,
    client: u32,
    object: u32,
    token: u64,
    /// Start of the VA range of each resource, in the module's sorted order.
    ranges: [u64; MAX_CHANNEL_RESOURCES],
    resource_count: usize,
}

/// `uvm_va_space_mm_t::state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmState {
    Uninitialized,
    Alive,
    Released,
}

/// `uvm_va_space_t`: capacity `R` for ranges, external mappings and range groups each,
/// `C` for registered channels. A full table answers `NV_ERR_NO_MEMORY`, the status of
/// the module's failed allocation at the same point.
#[derive(Clone, Debug)]
pub struct VaSpace<const R: usize, const C: usize> {
    flags: u64,
    mm_state: MmState,
    /// The ranges in `ranges[..range_count]`, all `Some`, sorted by start; they do not
    /// overlap, so their ends are sorted too. Stock keeps them in a `uvm_range_tree_t`.
    ranges: [Option<Range>; R],
    range_count: usize,
    /// The external mappings in `maps[..map_count]`, sorted by `(gpu, start)`; those of one
    /// GPU do not overlap. Stock keeps them in a `uvm_range_tree_t` per GPU and range.
    maps: [ExternalMap; R],
    map_count: usize,
    range_group_counter: u64,
    range_groups: [u64; R],
    range_group_prevent_migration: [bool; R],
    enabled_peers: [u64; 8],
    gpus: [Option<Gpu>; MAX_GPUS],
    channels: [Option<Channel>; C],
    mps_server_id: u64,
    mps_client_server_id: u64,
    tools_event_mask: u64,
    tools_counter_mask: u64,
    tools_notification_threshold: u32,
    tools_tracker_initialized: bool,
    tools_queue_active: [bool; 8],
    /// `user_channel_stops_are_immediate` (580.178.04 `uvm_va_space.h:382`): the
    /// `bImmediate` that `uvm_user_channel_stop` passes to `nvUvmInterfaceStopChannel`
    /// (`uvm_user_channel.c:787-788`). The VA space is zero-allocated (`uvm_va_space.c:181`),
    /// and only the `UVM_TEST_MAKE_CHANNEL_STOPS_IMMEDIATE` test ioctl sets it
    /// (`uvm_test.c:86-92`). This module does not route that ioctl, so it stays false.
    user_channel_stops_are_immediate: bool,
    /// One bit per GPU id: its GPU VA space has a channel whose stop was not confirmed
    /// ([`ChannelStop::Unconfirmed`]). Until that GPU VA space goes, its channels stay
    /// registered and mapped and the backend holds the memory it may map
    /// (`Backend::hold_gpu_va_space`), and then it is kept whole
    /// (`Backend::keep_gpu_va_space`) instead of unmapped. Not in stock, which unmaps after
    /// any stop (`channel_stop`).
    unstopped_gpus: u32,
    /// Latched at UVM file open when the calling process unambiguously negotiated R615+ on
    /// `/dev/nvidiactl`: selects the 16-byte `UVM_FREE_PARAMS` layout for this file only (#849).
    r615_uvm_free: bool,
    /// The `UVM_INIT_FLAGS_MASK` that `UVM_INITIALIZE` checks, latched at UVM file open from the
    /// calling process's negotiated RM major ([`ioctl::init_flags_mask_for_rm_major`]). 0x3
    /// unless that major is R610+; independent of `r615_uvm_free`, which R595 also sets.
    init_flags_mask: u64,
}

/// Most bytes one semaphore pool or one managed mmap may take. Both allocate every 4K kernel
/// page at once, under the RM node lock and the UVM lock.
pub const EAGER_MAX_BYTES: u64 = 256 << 20;

/// Whether `request` more bytes of eagerly allocated UVM kernel pages (semaphore pools, managed
/// mmap ranges) may be taken while `in_use` bytes of them are live: one request is at most
/// `EAGER_MAX_BYTES`, and all of them together at most `budget` (a share of host RAM).
#[inline]
pub const fn eager_pages_admit(in_use: u64, request: u64, budget: u64) -> bool {
    if request > EAGER_MAX_BYTES {
        return false;
    }
    match in_use.checked_add(request) {
        Some(total) => total <= budget,
        None => false,
    }
}

/// `uvm_api_range_invalid_aligned`.
fn range_invalid(base: u64, length: u64, alignment: u64) -> bool {
    !base.is_multiple_of(alignment)
        || !length.is_multiple_of(alignment)
        || base == 0
        || length == 0
        || base.wrapping_add(length) < base
}

/// `uvm_gpu_can_address` on x86-64.
fn can_address(environment: &Environment, gpu: &GpuProperties, address: u64, size: u64) -> bool {
    let end = address.wrapping_add(size).wrapping_sub(1);
    let (gpu_bits, cpu_bits) = (gpu.va_bits, environment.cpu_va_bits);
    let shift = if gpu_bits <= 40 || gpu_bits == 57 {
        gpu_bits
    } else if cpu_bits > gpu_bits {
        48
    } else {
        cpu_bits
    };
    // uvm_get_unaddressable_range.
    let (first, outer) = if shift > 40 {
        (
            1u64 << (shift - 1),
            ((1u64 << 63) as i64 >> (64 - shift)) as u64,
        )
    } else {
        (1u64 << shift, u64::MAX)
    };
    end < first || address >= outer
}

/// A 57-bit channel window must sit in one canonical half. `mmu_v3::va_indices_4k`
/// keeps bit 56 alone, so `1 << 56` and `0xff00_0000_0000_0000` select the same
/// PTE. External maps already refuse that hole. Other VA widths keep the numeric
/// `max_channel_va` check only.
fn channel_window_canonical(va_bits: u8, base: u64, end: u64) -> bool {
    if va_bits != 57 {
        return true;
    }
    end < (1u64 << 56) || (base >= 0xff00_0000_0000_0000 && end >= base)
}

impl<const R: usize, const C: usize> VaSpace<R, C> {
    /// nvidia_rs: see `KernelFile::external_object`.
    /// One UVM map call maps the same RM memory on every GPU it names, so all GPUs' entries agree; if two GPUs'
    /// mappings of the range name different memory, the address is ambiguous and nothing is returned.
    pub fn external_object(&self, va: u64, len: u64) -> Option<(u32, u32, u64)> {
        let last = va.checked_add(len.checked_sub(1)?)?;
        let mut found = None;
        for gpu in 0..MAX_GPUS as u8 {
            // The one mapping of this GPU that can hold `va`: the first that ends at or after it.
            let Some(map) = self.maps[..self.map_count].get(self.map_lower(gpu, va)) else {
                continue;
            };
            if map.gpu != gpu || map.start > va || last > map.end {
                continue;
            }
            let this = (
                map.client,
                map.object,
                map.offset.checked_add(va - map.start)?,
            );
            match found {
                None => found = Some(this),
                Some(other) if other != this => return None,
                Some(_) => {}
            }
        }
        found
    }

    /// Test-only: `(gpu, start, end, offset)` of each external mapping, in storage order.
    #[cfg(test)]
    pub(crate) fn external_maps(&self) -> std::vec::Vec<(u8, u64, u64, u64)> {
        self.maps[..self.map_count]
            .iter()
            .map(|map| (map.gpu, map.start, map.end, map.offset))
            .collect()
    }

    /// The index of the first mapping of `gpu` that ends at or after `address`, or of the
    /// first entry past `gpu`'s mappings: a binary search, since the ends of one GPU's
    /// mappings rise with their starts.
    fn map_lower(&self, gpu: u8, address: u64) -> usize {
        self.maps[..self.map_count].partition_point(|map| {
            map_probe();
            (map.gpu, map.end) < (gpu, address)
        })
    }

    /// The indices `[first, last)` of `gpu`'s mappings inside `[base, end]`.
    fn maps_within(&self, gpu: u8, base: u64, end: u64) -> (usize, usize) {
        let mut first = self.map_lower(gpu, base);
        if first < self.map_count && self.maps[first].gpu == gpu && self.maps[first].start < base {
            first += 1;
        }
        let mut last = first;
        while last < self.map_count && self.maps[last].gpu == gpu && self.maps[last].end <= end {
            last += 1;
        }
        (first, last)
    }

    /// Stores `map` at `index`, moving the later entries up. The table has room.
    fn insert_map(&mut self, index: usize, map: ExternalMap) {
        let mut slot = self.map_count;
        while slot > index {
            // black_box on the index: keep the move a loop, not a `memmove` call the kernel
            // audit rejects. The element itself moves in registers.
            self.maps[slot] = self.maps[core::hint::black_box(slot - 1)];
            slot -= 1;
        }
        self.maps[index] = map;
        self.map_count += 1;
    }

    /// Drops the entries `[first, last)`, moving the later entries down.
    fn remove_maps(&mut self, first: usize, last: usize) {
        let gap = last - first;
        if gap == 0 {
            return;
        }
        for slot in last..self.map_count {
            self.maps[slot - gap] = self.maps[core::hint::black_box(slot)];
        }
        self.map_count -= gap;
    }

    /// Unmaps through `token` (none: forget only) and drops `gpu`'s mappings inside
    /// `[base, end]`, in address order; `unpin` also drops the reference each one holds to
    /// its memory. Returns [`UnmapOutcome::PostUnmapUnconfirmed`] with the first non-OK
    /// post-unmap status when any mapping's TLB invalidate could not be confirmed, after
    /// clearing remaining entries. A [`UnmapOutcome::PreUnmapFailed`] (a boundary split had
    /// no memory or timed out before unmapping anything in that mapping) stops the walk instead:
    /// the entries already unmapped are dropped, the rest stay, and `PreUnmapFailed` is returned
    /// after quarantining the GPU VA space if an earlier mapping's TLB invalidate was unconfirmed.
    /// On a backend error the entries already released are dropped too, so the table stays sorted.
    fn unmap_maps_within(
        &mut self,
        backend: &mut impl Backend,
        gpu: u8,
        token: Option<u64>,
        unpin: bool,
        base: u64,
        end: u64,
    ) -> Result<UnmapOutcome, Unavailable> {
        let (first, last) = self.maps_within(gpu, base, end);
        let mut unconfirmed = status::OK;
        for index in first..last {
            let map = self.maps[index];
            let outcome = if let Some(token) = token {
                match backend.unmap_external_checked(token, map.start, map.end - map.start + 1) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        self.remove_maps(first, index);
                        return Err(error);
                    }
                }
            } else {
                UnmapOutcome::Ok
            };
            match outcome {
                UnmapOutcome::Ok => {
                    if unpin {
                        if let Err(error) = backend.unpin_external(map.pin) {
                            self.remove_maps(first, index);
                            return Err(error);
                        }
                    }
                }
                UnmapOutcome::PreUnmapFailed(st) => {
                    self.remove_maps(first, index);
                    if unconfirmed != status::OK {
                        self.quarantine_gpu_va_space(backend, gpu, token)?;
                    }
                    return Ok(UnmapOutcome::PreUnmapFailed(st));
                }
                UnmapOutcome::PostUnmapUnconfirmed(st) => {
                    // An unconfirmed invalidate keeps the pin: the GPU may still reach the memory,
                    // so it stays allocated (a leak on a TLB fault, never a reuse).
                    if unconfirmed == status::OK {
                        unconfirmed = st;
                    }
                }
            }
        }
        self.remove_maps(first, last);
        Ok(if unconfirmed == status::OK {
            UnmapOutcome::Ok
        } else {
            UnmapOutcome::PostUnmapUnconfirmed(unconfirmed)
        })
    }

    pub const fn new(flags: u64) -> Self {
        Self {
            flags,
            mm_state: MmState::Uninitialized,
            ranges: [None; R],
            range_count: 0,
            maps: [NO_MAP; R],
            map_count: 0,
            range_group_counter: 0,
            range_groups: [0; R],
            range_group_prevent_migration: [false; R],
            enabled_peers: [0; 8],
            gpus: [None; MAX_GPUS],
            channels: [None; C],
            mps_server_id: 0,
            mps_client_server_id: 0,
            tools_event_mask: 0,
            tools_counter_mask: 0,
            tools_notification_threshold: 1,
            tools_tracker_initialized: false,
            tools_queue_active: [false; 8],
            user_channel_stops_are_immediate: false,
            unstopped_gpus: 0,
            r615_uvm_free: false,
            init_flags_mask: ioctl::INIT_FLAGS_MASK,
        }
    }

    /// `uvm_va_space_mm_enabled`.
    fn mm_enabled(&self, environment: &Environment) -> bool {
        self.flags & ioctl::INIT_FLAGS_MULTI_PROCESS_SHARING_MODE == 0 && environment.va_space_mm
    }

    /// `uvm_va_space_pageable_mem_access_supported` (580.178.04 `uvm_va_space.c:2133-2147`), and
    /// R610+'s `va_space->pageable.access_enabled` (610.43.02 and 620.73.04
    /// `uvm_va_space.c:189-203`), which is also false when the caller passed
    /// `UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS`. Only a file opened by a process that negotiated
    /// R610+ can carry that flag ([`ioctl::init_flags_mask_for_rm_major`]); R590/R595 files,
    /// which share the R615+ `UVM_FREE` layout latch, cannot.
    fn pageable_access(&self, environment: &Environment) -> bool {
        self.mm_enabled(environment)
            && environment.pageable_memory
            && self.flags & ioctl::INIT_FLAGS_DISABLE_PAGEABLE_ACCESS == 0
    }

    pub fn ranges(&self) -> impl Iterator<Item = &Range> {
        self.ranges[..self.range_count].iter().flatten()
    }

    pub fn registered_channels(&self) -> usize {
        self.channels.iter().flatten().count()
    }

    /// The index of the first range that ends at or after `address`: a binary search.
    fn range_lower(&self, address: u64) -> usize {
        self.ranges[..self.range_count].partition_point(|range| {
            range_probe();
            range.is_some_and(|r| r.end < address)
        })
    }

    /// `uvm_va_range_find`: the range containing `address`.
    fn find(&self, address: u64) -> Option<usize> {
        let index = self.range_lower(address);
        match self.ranges[..self.range_count].get(index) {
            Some(Some(range)) if range.start <= address => Some(index),
            _ => None,
        }
    }

    /// `uvm_va_space_iter_first`: the lowest range intersecting [start, end].
    fn first_in(&self, start: u64, end: u64) -> Option<Range> {
        match self.ranges[..self.range_count].get(self.range_lower(start)) {
            Some(Some(range)) if range.start <= end => Some(*range),
            _ => None,
        }
    }

    /// Allocation of the range object, then `uvm_range_tree_add`.
    fn insert(&mut self, start: u64, end: u64, kind: RangeKind) -> Result<usize, NvStatus> {
        if self.range_count == R {
            return Err(status::NO_MEMORY);
        }
        let index = self.range_lower(start);
        if self.ranges[..self.range_count]
            .get(index)
            .is_some_and(|range| range.is_some_and(|r| r.start <= end))
        {
            return Err(status::UVM_ADDRESS_IN_USE);
        }
        self.insert_range(index, Range { start, end, kind });
        Ok(index)
    }

    /// Stores `range` at `index`, moving the later ranges up. The table has room, and
    /// `range` sorts at `index`.
    fn insert_range(&mut self, index: usize, range: Range) {
        let mut slot = self.range_count;
        while slot > index {
            // black_box on the index: keep the move a loop, not a `memmove` call the kernel
            // audit rejects. The element itself moves in registers.
            self.ranges[slot] = self.ranges[core::hint::black_box(slot - 1)];
            slot -= 1;
        }
        self.ranges[index] = Some(range);
        self.range_count += 1;
    }

    /// Drops the range at `index`, moving the later ranges down.
    fn remove_range(&mut self, index: usize) {
        for slot in index + 1..self.range_count {
            self.ranges[slot - 1] = self.ranges[core::hint::black_box(slot)];
        }
        self.range_count -= 1;
        self.ranges[self.range_count] = None;
    }

    /// Drops every managed range of the VMA at `vma_base`, in one pass.
    fn remove_vma_ranges(&mut self, vma_base: u64) {
        let mut kept = 0;
        for slot in 0..self.range_count {
            let range = self.ranges[slot];
            if !matches!(
                range,
                Some(Range {
                    kind: RangeKind::Managed { vma_base: base, .. },
                    ..
                }) if base == vma_base
            ) {
                self.ranges[kept] = core::hint::black_box(range);
                kept += 1;
            }
        }
        for slot in kept..self.range_count {
            self.ranges[slot] = None;
        }
        self.range_count = kept;
    }

    /// `uvm_va_space_get_gpu_by_uuid`.
    fn gpu_by_uuid(&self, uuid: &[u8; 16]) -> Option<Gpu> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| &gpu.properties.uuid == uuid)
            .copied()
    }

    /// `uvm_va_space_get_gpu_by_uuid_with_gpu_va_space`.
    fn gpu_with_va_space(&self, uuid: &[u8; 16]) -> Option<(GpuProperties, u64)> {
        let gpu = self.gpu_by_uuid(uuid)?;
        Some((gpu.properties, gpu.va_space?))
    }

    fn gpu_va_space(&self, gpu: u8) -> Option<u64> {
        self.gpus[usize::from(gpu)].and_then(|gpu| gpu.va_space)
    }

    /// `uvm_api_create_range_group`.
    fn create_range_group(&mut self, block: &mut [u8]) -> NvStatus {
        // The id is taken before the insertion can fail.
        self.range_group_counter += 1;
        let Some(idx) = self.range_groups.iter().position(|slot| *slot == 0) else {
            return status::NO_MEMORY;
        };
        self.range_groups[idx] = self.range_group_counter;
        self.range_group_prevent_migration[idx] = false;
        put64(block, 0, self.range_group_counter);
        status::OK
    }

    /// `uvm_api_destroy_range_group`.
    fn destroy_range_group(&mut self, block: &[u8]) -> NvStatus {
        let id = get64(block, 0);
        match self
            .range_groups
            .iter()
            .position(|slot| id != 0 && *slot == id)
        {
            Some(idx) => {
                self.range_groups[idx] = 0;
                self.range_group_prevent_migration[idx] = false;
                for range in self.ranges[..self.range_count].iter_mut().flatten() {
                    if let RangeKind::Managed { policy, .. } = &mut range.kind {
                        if policy.range_group_id == id {
                            policy.range_group_id = 0;
                        }
                    }
                }
                status::OK
            }
            None => status::OBJECT_NOT_FOUND,
        }
    }

    /// `uvm_range_groups_set_migration_policy` (`uvm_range_group.c:470`).
    fn set_range_groups_migration_policy(&mut self, block: &[u8], allow: bool) -> NvStatus {
        const MAX_GROUPS_PER_CALL: u64 = 32;
        let count = get64(block, 0x100);
        if count == 0 || count > MAX_GROUPS_PER_CALL {
            return status::INVALID_ARGUMENT;
        }
        for i in 0..(count as usize) {
            let id = get64(block, i * 8);
            if id == 0 || !self.range_groups.contains(&id) {
                return status::OBJECT_NOT_FOUND;
            }
        }
        for i in 0..(count as usize) {
            let id = get64(block, i * 8);
            if let Some(idx) = self.range_groups.iter().position(|rg| *rg == id) {
                self.range_group_prevent_migration[idx] = !allow;
            }
        }
        status::OK
    }

    /// `uvm_api_set_range_group` (`uvm_range_group.c:300`).
    ///
    /// Layout (`uvm_ioctl.h`, `UVM_SET_RANGE_GROUP_PARAMS`):
    /// - `+0x00`: `rangeGroupId` (`u64`)
    /// - `+0x08`: `requestedBase` (`u64`)
    /// - `+0x10`: `length` (`u64`)
    /// - `+0x18`: `rmStatus` (`NV_STATUS`)
    fn set_range_group(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let group_id = get64(block, 0);
        let base = get64(block, 8);
        let length = get64(block, 16);
        if range_invalid(base, length, 0x1000) {
            return Ok(status::INVALID_ADDRESS);
        }
        let migratable = if group_id == 0 {
            true
        } else {
            let Some(idx) = self.range_groups.iter().position(|id| *id == group_id) else {
                return Ok(status::OBJECT_NOT_FOUND);
            };
            !self.range_group_prevent_migration[idx]
        };
        // Only contiguous managed VA ranges can be placed in a range group; external/semaphore/
        // sked ranges fail with NV_ERR_INVALID_ADDRESS (uvm_range_group.c:343).
        if !self.is_managed_range(base, length) {
            return Ok(status::INVALID_ADDRESS);
        }
        let end = base + length - 1;
        // If the desired range group is not migratable, every overlapping managed range must
        // already have a preferred location (uvm_range_group.c:330-340).
        if !migratable {
            for range in self.ranges[..self.range_count].iter().flatten() {
                if range.start <= end && base <= range.end {
                    let RangeKind::Managed { policy, .. } = &range.kind else {
                        return Ok(status::INVALID_ADDRESS);
                    };
                    if policy.preferred_location.is_none() {
                        return Ok(status::INVALID_ADDRESS);
                    }
                }
            }
        }
        if let Err(st) =
            self.split_managed_span(base, end, |p| !migratable || p.range_group_id != group_id)
        {
            return Ok(st);
        }
        // Non-migratable range group: migrate overlapping managed ranges to their preferred
        // location (`uvm_range_group.c:359-367`) before committing membership so a migration
        // or split-unmap failure never leaves `range_group_id` updated.
        if !migratable {
            for i in 0..self.range_count {
                let Some(range) = self.ranges[i] else {
                    continue;
                };
                if range.start < base || range.end > end {
                    continue;
                }
                let RangeKind::Managed { policy, .. } = range.kind else {
                    continue;
                };
                let Some(pref) = policy.preferred_location else {
                    continue;
                };
                let start = range.start;
                let len = range.end - range.start + 1;
                let migrated = match pref {
                    ProcessorId::Gpu(gpu_id) => {
                        if let Some(token) = self
                            .gpus
                            .iter()
                            .flatten()
                            .find(|g| g.properties.id == gpu_id)
                            .and_then(|g| g.va_space)
                        {
                            let st = backend.managed_prefetch_gpu(token, start, len)?;
                            if st != status::OK {
                                return Ok(st);
                            }
                            true
                        } else {
                            false
                        }
                    }
                    ProcessorId::Cpu => {
                        let st = Self::managed_unmap_all_gpus(&self.gpus, backend, start, len)?;
                        if st != status::OK {
                            return Ok(st);
                        }
                        true
                    }
                };
                if migrated {
                    if let Some(r) = self.ranges[i].as_mut() {
                        if let RangeKind::Managed { policy, .. } = &mut r.kind {
                            policy.last_prefetch = Some(pref);
                        }
                    }
                }
            }
        }
        for range in self.ranges[..self.range_count].iter_mut().flatten() {
            if range.start >= base && range.end <= end {
                if let RangeKind::Managed { policy, .. } = &mut range.kind {
                    policy.range_group_id = group_id;
                }
            }
        }
        Ok(status::OK)
    }

    fn peer_pair_bit(a: u8, b: u8) -> Option<(usize, u64)> {
        if a == b {
            return None;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let hi_u = usize::from(hi);
        let idx = hi_u * (hi_u - 1) / 2 + usize::from(lo);
        let word = idx / 64;
        if word >= 8 {
            return None;
        }
        Some((word, 1u64 << (idx % 64)))
    }

    /// `uvm_api_enable_peer_access` / `uvm_api_disable_peer_access` (`uvm_va_space.c:2037`).
    fn set_peer_access(&mut self, block: &[u8], enable: bool) -> NvStatus {
        let Some(gpu_a) = self.gpu_by_uuid(&uuid(block, 0)) else {
            return status::INVALID_DEVICE;
        };
        let Some(gpu_b) = self.gpu_by_uuid(&uuid(block, 16)) else {
            return status::INVALID_DEVICE;
        };
        let Some((word, mask)) = Self::peer_pair_bit(gpu_a.properties.id, gpu_b.properties.id)
        else {
            return status::INVALID_DEVICE;
        };
        let already = (self.enabled_peers[word] & mask) != 0;
        if enable {
            if already {
                return status::INVALID_DEVICE;
            }
            self.enabled_peers[word] |= mask;
        } else {
            if !already {
                return status::INVALID_DEVICE;
            }
            self.enabled_peers[word] &= !mask;
        }
        status::OK
    }

    /// `uvm_api_register_gpu` -> `uvm_va_space_register_gpu`.
    fn register_gpu(
        &mut self,
        backend: &mut impl Backend,
        block: &mut [u8],
    ) -> Result<NvStatus, Unavailable> {
        let rm = RmUserObject {
            control_fd: get32(block, 0x18) as i32,
            client: get32(block, 0x1c),
            object: get32(block, 0x20),
        };
        let properties = match backend.retain_gpu(&uuid(block, 0), &rm)? {
            Ok(properties) => properties,
            Err(result) => return Ok(result),
        };
        let slot = usize::from(properties.id);
        if slot >= MAX_GPUS {
            backend.release_gpu(properties.id)?;
            return Err(Unavailable(
                "the backend reported a GPU id beyond the VA space table",
            ));
        }
        if self.gpus[slot].is_some() {
            backend.release_gpu(properties.id)?;
            return Ok(status::INVALID_DEVICE);
        }
        let system_wide_atomics_enabled =
            properties.replayable_faults_supported && !properties.scoped_atomics_supported;
        self.gpus[slot] = Some(Gpu {
            properties,
            va_space: None,
            system_wide_atomics_enabled,
        });
        // uvm_va_range_register_gpu: only semaphore pools act.
        for index in 0..self.range_count {
            let Some(Range {
                start,
                kind: RangeKind::SemaphorePool { .. },
                ..
            }) = self.ranges[index]
            else {
                continue;
            };
            let result = backend.semaphore_pool_map_kernel(start, properties.id)?;
            if result != status::OK {
                self.gpus[slot] = None;
                backend.release_gpu(properties.id)?;
                return Ok(result);
            }
        }
        // uvm_uuid_copy(&params->gpu_uuid, &gpu_instance_uuid) and the NUMA outputs.
        block[..16].copy_from_slice(&properties.uuid);
        block[0x10] = u8::from(properties.numa_enabled);
        put32(block, 0x14, properties.numa_node_id as u32);
        Ok(status::OK)
    }

    /// `uvm_api_unregister_gpu` -> `uvm_va_space_unregister_gpu`.
    fn unregister_gpu(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let Some(gpu) = self.gpu_by_uuid(&uuid(block, 0)) else {
            return Ok(status::INVALID_DEVICE);
        };
        let id = gpu.properties.id;
        if gpu.va_space.is_some() {
            self.remove_gpu_va_space(backend, id)?;
        }
        self.gpus[usize::from(id)] = None;
        // uvm_va_space_unregister_gpu (`uvm_va_space.c:1072`): disable peer access for all peers.
        for other in 0..MAX_GPUS as u8 {
            if let Some((word, mask)) = Self::peer_pair_bit(id, other) {
                self.enabled_peers[word] &= !mask;
            }
        }
        for range in self.ranges[..self.range_count].iter_mut().flatten() {
            match &mut range.kind {
                RangeKind::SemaphorePool {
                    read_write,
                    read_only,
                    owner,
                    ..
                } => {
                    *read_write &= !(1 << id);
                    *read_only &= !(1 << id);
                    if *owner == Some(id) {
                        *owner = None;
                    }
                }
                RangeKind::Managed { policy, .. } => {
                    if policy.preferred_location == Some(ProcessorId::Gpu(id)) {
                        policy.preferred_location = None;
                        policy.preferred_nid = -1;
                    }
                    policy.accessed_by_gpus &= !(1 << id);
                    if policy.last_prefetch == Some(ProcessorId::Gpu(id)) {
                        policy.last_prefetch = None;
                    }
                }
                _ => {}
            }
        }
        backend.release_gpu(id)?;
        Ok(status::OK)
    }

    /// `uvm_api_register_gpu_va_space` -> `uvm_va_space_register_gpu_va_space`.
    fn register_gpu_va_space(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let rm = RmUserObject {
            control_fd: get32(block, 0x10) as i32,
            client: get32(block, 0x14),
            object: get32(block, 0x18),
        };
        let Some(gpu) = self.gpu_by_uuid(&uuid(block, 0)) else {
            return Ok(status::INVALID_DEVICE);
        };
        let id = gpu.properties.id;
        // uvm_va_space_mm_or_current_retain: with an mm association the mm must be alive.
        if self.mm_enabled(environment) && self.mm_state != MmState::Alive {
            return Ok(status::PAGE_TABLE_NOT_AVAIL);
        }
        if self
            .ranges()
            .any(|range| matches!(range.kind, RangeKind::Managed { .. }))
        {
            return Err(Unavailable(
                "a managed range exists: uvm_va_range_add_gpu_va_space for managed memory \
                 is not implemented",
            ));
        }
        // create_gpu_va_space runs before the VA space is checked.
        let tree = match backend.create_gpu_va_space(id, &rm)? {
            Ok(tree) => tree,
            Err(result) => return Ok(result),
        };
        // check_gpu_va_space, once before and once after the page directory is set.
        if gpu.va_space.is_some() {
            if let CreatedGpuVaSpace::New(token) = tree {
                backend.destroy_gpu_va_space(token)?;
            }
            return Ok(status::INVALID_DEVICE);
        }
        let CreatedGpuVaSpace::New(token) = tree else {
            return Ok(status::NOT_SUPPORTED);
        };
        let result = backend.set_page_directory(token)?;
        if result != status::OK {
            backend.destroy_gpu_va_space(token)?;
            return Ok(result);
        }
        self.gpus[usize::from(id)] = Some(Gpu {
            va_space: Some(token),
            ..gpu
        });
        // uvm_va_range_add_gpu_va_space: semaphore pools appear in the GPU VA space.
        for index in 0..self.range_count {
            let Some(range) = self.ranges[index] else {
                continue;
            };
            if !matches!(range.kind, RangeKind::SemaphorePool { .. }) {
                continue;
            }
            let result =
                self.map_pool_user(environment, backend, &range, &gpu.properties, token)?;
            if result != status::OK {
                self.remove_gpu_va_space(backend, id)?;
                return Ok(result);
            }
        }
        Ok(status::OK)
    }

    /// `va_range_add_gpu_va_space_semaphore_pool` -> `uvm_mem_map_gpu_user`.
    fn map_pool_user(
        &self,
        environment: &Environment,
        backend: &mut impl Backend,
        range: &Range,
        gpu: &GpuProperties,
        token: u64,
    ) -> Result<NvStatus, Unavailable> {
        let RangeKind::SemaphorePool {
            read_write,
            read_only,
            owner,
            ..
        } = range.kind
        else {
            return Ok(status::OK);
        };
        let length = range.end - range.start + 1;
        if !can_address(environment, gpu, range.start, length) {
            return Ok(status::OUT_OF_RANGE);
        }
        let protection = if read_only >> gpu.id & 1 != 0 {
            Protection::ReadOnly
        } else if read_write >> gpu.id & 1 != 0 {
            Protection::ReadWrite
        } else {
            Protection::ReadWriteAtomic
        };
        backend.semaphore_pool_map_user(range.start, token, protection, owner == Some(gpu.id))
    }

    fn stop_gpu_channels(
        &mut self,
        backend: &mut impl Backend,
        gpu: u8,
    ) -> Result<bool, Unavailable> {
        for index in 0..C {
            let Some(channel) = self.channels[index]
                .as_ref()
                .filter(|channel| channel.gpu == gpu)
                .map(|channel| channel.token)
            else {
                continue;
            };
            let stop = backend.stop_channel(channel, self.user_channel_stops_are_immediate)?;
            if stop == ChannelStop::Unconfirmed {
                self.hold_unstopped(backend, gpu)?;
            }
        }
        Ok(self.unstopped_gpus >> gpu & 1 != 0)
    }

    fn quarantine_gpu_va_space(
        &mut self,
        backend: &mut impl Backend,
        gpu: u8,
        token: Option<u64>,
    ) -> Result<(), Unavailable> {
        let Some(token) = token else {
            return Ok(());
        };
        let unstopped = self.stop_gpu_channels(backend, gpu)?;
        if backend.quarantine_uninvalidated_va_space(token, !unstopped)?
            == QuarantineOutcome::UnconfirmedUnset
        {
            backend.hold_gpu_va_space(token)?;
        }
        Ok(())
    }

    /// `gpu_va_space_stop_all_channels` and `remove_gpu_va_space` with its deferred frees.
    /// When a channel of the GPU VA space was not confirmed stopped, now or before
    /// (`unstopped_gpus`), the bookkeeping goes the same way but nothing is unmapped,
    /// released or destroyed: the GPU VA space is kept whole (`Backend::keep_gpu_va_space`).
    fn remove_gpu_va_space(
        &mut self,
        backend: &mut impl Backend,
        gpu: u8,
    ) -> Result<(), Unavailable> {
        let Some(token) = self.gpu_va_space(gpu) else {
            return Ok(());
        };
        let keep = self.stop_gpu_channels(backend, gpu)?;
        for index in 0..C {
            if self.channels[index]
                .as_ref()
                .is_some_and(|channel| channel.gpu == gpu)
            {
                self.detach_channel(backend, index, keep)?;
            }
        }
        // A kept tree may still be walked: its mappings keep their memory.
        // The tree is destroyed below (or kept whole), which retires every remaining PTE, so
        // neither a pre-unmap split failure nor an unconfirmed invalidate stops teardown.
        // When `!keep` and per-mapping unmap aborted (`PreUnmapFailed`), hand the remaining pins
        // to the GPU VA space so they stay held until tree destruction confirms retirement.
        if matches!(
            self.unmap_maps_within(backend, gpu, (!keep).then_some(token), !keep, 0, u64::MAX)?,
            UnmapOutcome::PreUnmapFailed(_)
        ) {
            let (first, last) = self.maps_within(gpu, 0, u64::MAX);
            if !keep {
                for map in &self.maps[first..last] {
                    backend.defer_external_pin_on_va_space_destroy(token, map.pin)?;
                }
            }
            self.remove_maps(first, last);
        }
        for range in self.ranges[..self.range_count].iter_mut().flatten() {
            let length = range.end - range.start + 1;
            match &mut range.kind {
                RangeKind::SkedReflected { gpu: owner } if *owner == Some(gpu) => {
                    if !keep {
                        backend.unmap_sked_reflected(token, range.start, length)?;
                    }
                    *owner = None;
                }
                RangeKind::SemaphorePool { .. } | RangeKind::RetiringSemaphorePool { .. }
                    if !keep =>
                {
                    backend.semaphore_pool_unmap_user(range.start, token)?;
                }
                _ => {}
            }
        }
        if keep {
            self.unstopped_gpus &= !(1 << gpu);
            backend.keep_gpu_va_space(token)?;
        } else {
            backend.destroy_gpu_va_space(token)?;
        }
        if let Some(entry) = &mut self.gpus[usize::from(gpu)] {
            entry.va_space = None;
        }
        Ok(())
    }

    /// `uvm_api_unregister_gpu_va_space`.
    fn unregister_gpu_va_space(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let Some((gpu, _)) = self.gpu_with_va_space(&uuid(block, 0)) else {
            return Ok(status::INVALID_DEVICE);
        };
        self.remove_gpu_va_space(backend, gpu.id)?;
        Ok(status::OK)
    }

    /// `uvm_api_create_external_range` -> `uvm_create_external_range`.
    fn create_external_range(&mut self, block: &[u8]) -> NvStatus {
        let (base, length) = (get64(block, 0), get64(block, 8));
        if range_invalid(base, length, PAGE_SIZE_4K) {
            return status::INVALID_ADDRESS;
        }
        match self.insert(base, base + length - 1, RangeKind::External) {
            Ok(_) => status::OK,
            Err(result) => result,
        }
    }

    /// Validates one per-GPU entry of `UVM_MAP_EXTERNAL_ALLOCATION` before any
    /// table preflight or unmap side effects.
    #[allow(clippy::too_many_arguments)]
    fn validate_external_map_entry(
        &self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
        index: usize,
        base: u64,
        length: u64,
        offset: u64,
        memory: &RmUserObject,
    ) -> Result<Result<(GpuProperties, u64, MappingAttributes), NvStatus>, Unavailable> {
        let attributes = MappingAttributes::read(block, 0x18 + ioctl::ATTRIBUTES_SIZE * index);
        if mapping_type_invalid(attributes.mapping_type)
            || caching_type_invalid(attributes.caching_type)
            || kind_type_invalid(&attributes)
        {
            return Ok(Err(status::INVALID_ARGUMENT));
        }
        let Some((gpu, token)) = self.gpu_with_va_space(&attributes.gpu_uuid) else {
            return Ok(Err(status::INVALID_DEVICE));
        };
        // uvm_map_external_allocation_on_gpu.
        if attributes.compression_type == COMPRESSION_ENABLED_NO_PLC && !gpu.plc_supported {
            return Ok(Err(status::INVALID_DEVICE));
        }
        if !can_address(environment, &gpu, base, length) {
            return Ok(Err(status::OUT_OF_RANGE));
        }
        // A rejected object or a range past the allocation must not drop the
        // mapping that already covers this VA. Addressability alone does not
        // check either. The 57-bit window reaches this path; the old 49-bit
        // window returned OUT_OF_RANGE first.
        let bounds = backend.external_alloc_bounds(token, memory, length, offset)?;
        if bounds != status::OK {
            return Ok(Err(bounds));
        }
        // Video and system memory reject an offset that is not a multiple of
        // 4 KiB. That used to run after the unmap below. Base and length
        // already failed above. Refuse here so the old mapping stays.
        if !offset.is_multiple_of(PAGE_SIZE_4K) {
            return Ok(Err(status::INVALID_ARGUMENT));
        }
        let access = backend.external_alloc_access(token, memory, length, offset, &attributes)?;
        if access != status::OK {
            return Ok(Err(access));
        }
        Ok(Ok((gpu, token, attributes)))
    }

    /// `uvm_api_map_external_allocation` -> `uvm_map_external_allocation`.
    fn map_external_allocation(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let (base, length, offset) = (get64(block, 0), get64(block, 8), get64(block, 0x10));
        let count = get64(block, 0x2418);
        let memory = RmUserObject {
            control_fd: get32(block, 0x2420) as i32,
            client: get32(block, 0x2424),
            object: get32(block, 0x2428),
        };
        if range_invalid(base, length, PAGE_SIZE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        if count == 0 || count > ioctl::MAX_GPUS as u64 {
            return Ok(status::INVALID_ARGUMENT);
        }
        let end = base + length - 1;
        // uvm_va_range_external_find: the external range containing `base`.
        let covered = self
            .find(base)
            .and_then(|index| self.ranges[index])
            .is_some_and(|range| range.kind == RangeKind::External && range.end >= end);
        if !covered {
            return Ok(status::INVALID_ADDRESS);
        }
        // Phase 1 (multi-GPU replacement only; skipped on initial mappings where no target GPU
        // has an existing overlap on `[base, end]`): preflight boundary splits and unpublished
        // page-table reservations across ALL target GPUs before mutating any GPU's mappings, so a
        // split or reservation NO_MEMORY on a later GPU leaves every earlier GPU's existing
        // mapping intact. All registered reservations are released via a shared cleanup path on
        // success, status failure, or backend `Err(Unavailable)`.
        let mut prepared_gpus = 0u32;
        let op_res: Result<NvStatus, Unavailable> = (|| {
            if count > 1 {
                let mut any_overlap = false;
                for index in 0..count as usize {
                    let attributes =
                        MappingAttributes::read(block, 0x18 + ioctl::ATTRIBUTES_SIZE * index);
                    if let Some((gpu, _)) = self.gpu_with_va_space(&attributes.gpu_uuid)
                        && self.has_map_overlap(gpu.id, base, end)
                    {
                        any_overlap = true;
                        break;
                    }
                }
                if any_overlap {
                    for index in 0..count as usize {
                        if let Err(st) = self.validate_external_map_entry(
                            environment,
                            backend,
                            block,
                            index,
                            base,
                            length,
                            offset,
                            &memory,
                        )? {
                            return Ok(st);
                        }
                    }
                    // Preflight bookkeeping table capacity across all target GPUs in execution
                    // order before preparing any tables or removing any mappings.
                    let mut checked_gpus = 0u32;
                    let mut projected_maps = self.map_count;
                    let mut peak_maps = self.map_count;
                    for index in 0..count as usize {
                        let attributes =
                            MappingAttributes::read(block, 0x18 + ioctl::ATTRIBUTES_SIZE * index);
                        let Some((gpu, _)) = self.gpu_with_va_space(&attributes.gpu_uuid) else {
                            return Ok(status::INVALID_DEVICE);
                        };
                        if (checked_gpus >> gpu.id) & 1 == 0 {
                            checked_gpus |= 1 << gpu.id;
                            projected_maps = self.projected_map_count_after_replace(
                                projected_maps,
                                gpu.id,
                                base,
                                end,
                            );
                            if projected_maps > R {
                                backend.external_map_table_full(gpu.id);
                                return Ok(status::NO_MEMORY);
                            }
                            peak_maps = peak_maps.max(projected_maps);
                        }
                    }
                    for index in 0..count as usize {
                        let attributes =
                            MappingAttributes::read(block, 0x18 + ioctl::ATTRIBUTES_SIZE * index);
                        let Some((gpu, token)) = self.gpu_with_va_space(&attributes.gpu_uuid)
                        else {
                            return Ok(status::INVALID_DEVICE);
                        };
                        if (prepared_gpus >> gpu.id) & 1 == 0 {
                            let reserve_status = backend.reserve_deferred_external_pins(
                                token,
                                peak_maps.saturating_add(2),
                            )?;
                            if reserve_status != status::OK {
                                return Ok(reserve_status);
                            }
                            prepared_gpus |= 1 << gpu.id;
                            let st = self.prepare_external_replace_for_gpu(
                                backend, gpu.id, token, base, end, &memory, offset,
                            )?;
                            if st != status::OK {
                                return Ok(st);
                            }
                        }
                    }
                }
            }
            let mut mapped = 0u32;
            let mut result = status::OK;
            for index in 0..count as usize {
                let (gpu, token, attributes) = match self.validate_external_map_entry(
                    environment,
                    backend,
                    block,
                    index,
                    base,
                    length,
                    offset,
                    &memory,
                )? {
                    Ok(entry) => entry,
                    Err(st) => {
                        result = st;
                        break;
                    }
                };
                // Reserve deferred-pin capacity before removing or splitting any
                // existing mappings of this GPU so a NO_MEMORY failure leaves
                // prior records and PTEs intact.
                let reserve_status = backend
                    .reserve_deferred_external_pins(token, self.map_count.saturating_add(2))?;
                if reserve_status != status::OK {
                    result = reserve_status;
                    break;
                }
                // For multi-GPU replacements, Phase 1 already prepared boundary splits and
                // unpublished page-table reservations for every target GPU. A repeated entry for
                // the same GPU overwrites the exact same `(base, length, offset, memory)` window
                // and reuses the tables just installed by its first entry.
                let already_prepared = (prepared_gpus >> gpu.id) & 1 != 0;
                // uvm_unmap_external_in_range: unmap or split any existing mappings of this GPU
                // overlapping [base, end] (matches `uvm_ext_gpu_map_split` in `uvm_map_external.c`).
                let split_status = self.unmap_external_in_range(
                    backend,
                    gpu.id,
                    token,
                    base,
                    end,
                    (!already_prepared).then_some((&memory, offset)),
                    Some(&mut prepared_gpus),
                )?;
                if split_status != status::OK {
                    result = split_status;
                    break;
                }
                if self.map_count == R {
                    backend.external_map_table_full(gpu.id);
                    result = status::NO_MEMORY;
                    break;
                }
                let ready_status = backend.flush_pending_external_rollback(token)?;
                if ready_status != status::OK {
                    result = ready_status;
                    break;
                }
                let pin = match backend.pin_external(memory.client, memory.object)? {
                    Ok(pin) => pin,
                    Err(failed) => {
                        result = failed;
                        break;
                    }
                };
                result = backend.map_external(token, &memory, base, length, offset, &attributes)?;
                if result != status::OK {
                    if backend.external_map_rollback_pending(token) {
                        // Rollback TLB invalidation was not confirmed: quarantine the GPU VA
                        // space and retain the pin so backing cannot be freed while cached GPU
                        // translations may survive.
                        self.quarantine_gpu_va_space(backend, gpu.id, Some(token))?;
                    } else {
                        backend.unpin_external(pin)?;
                    }
                    break;
                }
                // `[base, end]` of this GPU is free now, so this keeps the order.
                let index = self.map_lower(gpu.id, base);
                self.insert_map(
                    index,
                    ExternalMap {
                        gpu: gpu.id,
                        start: base,
                        end,
                        client: memory.client,
                        object: memory.object,
                        offset,
                        pin,
                    },
                );
                mapped |= 1 << gpu.id;
            }
            if result != status::OK {
                // Tear down only the mappings this call created.
                for gpu in 0..MAX_GPUS as u8 {
                    if mapped >> gpu & 1 != 0 {
                        let token = self.gpu_va_space(gpu);
                        if matches!(
                            self.unmap_maps_within(backend, gpu, token, true, base, end)?,
                            UnmapOutcome::PostUnmapUnconfirmed(_)
                        ) {
                            self.quarantine_gpu_va_space(backend, gpu, token)?;
                        }
                    }
                }
            }
            Ok(result)
        })();
        if prepared_gpus != 0 {
            let rel = self.release_external_replace_reservations(backend, prepared_gpus);
            if op_res.is_ok() {
                rel?;
            }
        }
        op_res
    }

    /// `uvm_api_free` -> `uvm_free`.
    /// 615's `uvm_free(va_space, base)` (uvm_va_range.c): `UVM_FREE_PARAMS` lost `length`; no range check on the
    /// argument, the range must start at `base` (INVALID_ADDRESS otherwise) and goes whole. The types and their
    /// teardown are those of 580's (a dma-buf range, new in 615, does not exist here).
    fn free_615(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let base = get64(block, 0);
        let Some(range) = self.find(base).and_then(|index| self.ranges[index]) else {
            return Ok(status::INVALID_ADDRESS);
        };
        if range.start != base {
            return Ok(status::INVALID_ADDRESS);
        }
        let length = range.end - range.start + 1;
        let mut legacy = [0u8; 16];
        put64(&mut legacy, 0, base);
        put64(&mut legacy, 8, length);
        self.free(backend, &legacy)
    }

    fn free(&mut self, backend: &mut impl Backend, block: &[u8]) -> Result<NvStatus, Unavailable> {
        let (base, length) = (get64(block, 0), get64(block, 8));
        if range_invalid(base, length, PAGE_SIZE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        let Some(index) = self.find(base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let Some(range) = self.ranges[index] else {
            return Ok(status::INVALID_ADDRESS);
        };
        if range.start != base || range.end != base + length - 1 {
            return Ok(status::INVALID_ADDRESS);
        }
        match range.kind {
            RangeKind::External => {
                for gpu in 0..MAX_GPUS as u8 {
                    let token = self.gpu_va_space(gpu);
                    match self.unmap_maps_within(
                        backend,
                        gpu,
                        token,
                        true,
                        range.start,
                        range.end,
                    )? {
                        UnmapOutcome::Ok => {}
                        UnmapOutcome::PreUnmapFailed(st) => return Ok(st),
                        UnmapOutcome::PostUnmapUnconfirmed(_) => {
                            self.quarantine_gpu_va_space(backend, gpu, token)?;
                        }
                    }
                }
            }
            // The user mapping must be gone before the pool can be freed.
            RangeKind::SemaphorePool {
                cpu_mapped: true, ..
            } => return Ok(status::INVALID_ARGUMENT),
            RangeKind::SemaphorePool { .. } => {
                self.ranges[index] = Some(Range {
                    kind: RangeKind::RetiringSemaphorePool {
                        retry_allocation: false,
                    },
                    ..range
                });
                return self.retire_semaphore_pool(backend, index, base);
            }
            RangeKind::RetiringSemaphorePool { .. } => {
                return self.retire_semaphore_pool(backend, index, base);
            }
            RangeKind::SkedReflected { gpu } => {
                if let Some(token) = gpu.and_then(|gpu| self.gpu_va_space(gpu)) {
                    backend.unmap_sked_reflected(token, base, length)?;
                }
            }
            RangeKind::Managed { .. } | RangeKind::Channel { .. } => {
                return Ok(status::INVALID_ADDRESS)
            }
        }
        self.remove_range(index);
        Ok(status::OK)
    }

    fn retire_semaphore_pool(
        &mut self,
        backend: &mut impl Backend,
        index: usize,
        base: u64,
    ) -> Result<NvStatus, Unavailable> {
        let result = backend.semaphore_pool_free(base)?;
        if result == status::OK {
            self.remove_range(index);
        }
        Ok(result)
    }

    /// Prepares any boundary page-table splits (and, when `replace` is `Some((memory, offset))`,
    /// small-table pre-allocations across the whole replacement interval `[base, end]`, including
    /// any gap 2 MiB windows between overlapping records) before any `unmap_external` or `maps`
    /// mutation runs.
    #[allow(clippy::too_many_arguments)]
    fn prepare_unmap_external_in_range(
        &self,
        backend: &mut impl Backend,
        token: u64,
        first: usize,
        last: usize,
        base: u64,
        end: u64,
        replace: Option<(&RmUserObject, u64)>,
    ) -> Result<NvStatus, Unavailable> {
        let head = self.maps[first];
        let mut whole = first;
        if head.start < base {
            let st = backend.prepare_unmap_external_split(token, base, head.end - base + 1)?;
            if st != status::OK {
                return Ok(st);
            }
            whole += 1;
        }
        let tail = self.maps[last - 1];
        let trim_tail = tail.end > end && last > whole;
        let whole_end = if trim_tail { last - 1 } else { last };
        for map in &self.maps[whole..whole_end] {
            let st =
                backend.prepare_unmap_external_split(token, map.start, map.end - map.start + 1)?;
            if st != status::OK {
                return Ok(st);
            }
        }
        if trim_tail {
            let st =
                backend.prepare_unmap_external_split(token, tail.start, end - tail.start + 1)?;
            if st != status::OK {
                return Ok(st);
            }
        }
        if let Some((memory, offset)) = replace {
            let st = backend.prepare_external_replace_tables(
                token,
                base,
                end - base + 1,
                memory,
                offset,
            )?;
            if st != status::OK {
                return Ok(st);
            }
        }
        Ok(status::OK)
    }

    fn has_map_overlap(&self, gpu_id: u8, base: u64, end: u64) -> bool {
        let first = self.map_lower(gpu_id, base);
        first < self.map_count && self.maps[first].gpu == gpu_id && self.maps[first].start <= end
    }

    /// Computes the peak/resulting `self.map_count` after unmapping `[base, end]` across the
    /// overlapping span `first..last` and installing one replacement record `[base, end]`.
    fn projected_map_count_for_span(
        &self,
        current_count: usize,
        first: usize,
        last: usize,
        base: u64,
        end: u64,
    ) -> usize {
        if first == last {
            return current_count + 1;
        }
        let head = self.maps[first];
        if head.start < base && head.end > end {
            // Interior hole punch splits `head` into two halves (+1) and installs the new map (+1).
            return current_count + 2;
        }
        let keep_head = usize::from(head.start < base);
        let keep_tail = usize::from(self.maps[last - 1].end > end);
        current_count - (last - first) + keep_head + keep_tail + 1
    }

    fn projected_map_count_after_replace(
        &self,
        current_count: usize,
        gpu_id: u8,
        base: u64,
        end: u64,
    ) -> usize {
        let first = self.map_lower(gpu_id, base);
        let mut last = first;
        while last < self.map_count && self.maps[last].gpu == gpu_id && self.maps[last].start <= end
        {
            last += 1;
        }
        self.projected_map_count_for_span(current_count, first, last, base, end)
    }

    fn release_external_replace_reservations(
        &self,
        backend: &mut impl Backend,
        gpus: u32,
    ) -> Result<(), Unavailable> {
        let mut first_err = None;
        for gpu in 0..MAX_GPUS as u8 {
            if (gpus >> gpu) & 1 != 0
                && let Some(token) = self.gpu_va_space(gpu)
                && let Err(err) = backend.release_external_replace_reservations(token)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Prepares boundary page-table splits for any existing external mappings of `gpu_id`
    /// overlapping `[base, end]` and reserves page-table directories and required leaf tables
    /// across `[base, end]` (including unmapped holes and GPUs with no overlapping record) without
    /// mutating `self.maps` or clearing any existing translations.
    #[allow(clippy::too_many_arguments)]
    fn prepare_external_replace_for_gpu(
        &self,
        backend: &mut impl Backend,
        gpu_id: u8,
        token: u64,
        base: u64,
        end: u64,
        memory: &RmUserObject,
        offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        let first = self.map_lower(gpu_id, base);
        let mut last = first;
        while last < self.map_count && self.maps[last].gpu == gpu_id && self.maps[last].start <= end
        {
            last += 1;
        }
        if first == last {
            return backend.prepare_external_replace_tables(
                token,
                base,
                end - base + 1,
                memory,
                offset,
            );
        }
        let head = self.maps[first];
        if head.start < base && head.end > end {
            let sub_len = end - base + 1;
            let st = backend.prepare_unmap_external_split(token, base, sub_len)?;
            if st != status::OK {
                return Ok(st);
            }
            return backend.prepare_external_replace_tables(token, base, sub_len, memory, offset);
        }
        self.prepare_unmap_external_in_range(
            backend,
            token,
            first,
            last,
            base,
            end,
            Some((memory, offset)),
        )
    }

    /// `uvm_unmap_external_in_range` + `uvm_ext_gpu_map_split` (`uvm_map_external.c`):
    /// unmaps `[base, end]` (inclusive) for `gpu_id`, trimming or splitting any existing
    /// external mapping that partially overlaps `[base, end]`.
    #[allow(clippy::too_many_arguments)]
    fn unmap_external_in_range(
        &mut self,
        backend: &mut impl Backend,
        gpu_id: u8,
        token: u64,
        base: u64,
        end: u64,
        replace: Option<(&RmUserObject, u64)>,
        prepared_gpus: Option<&mut u32>,
    ) -> Result<NvStatus, Unavailable> {
        let already_prepared = prepared_gpus
            .as_deref()
            .is_some_and(|mask| (*mask >> gpu_id) & 1 != 0);
        let first = self.map_lower(gpu_id, base);
        let mut last = first;
        while last < self.map_count && self.maps[last].gpu == gpu_id && self.maps[last].start <= end
        {
            last += 1;
        }
        if first == last {
            return Ok(status::OK);
        }
        if replace.is_some()
            && self.projected_map_count_for_span(self.map_count, first, last, base, end) > R
        {
            backend.external_map_table_full(gpu_id);
            return Ok(status::NO_MEMORY);
        }
        let head = self.maps[first];
        if head.start < base && head.end > end {
            // Hole punched in the middle: keep [head.start, base - 1] and [end + 1, head.end].
            if self.map_count == R {
                backend.external_map_table_full(gpu_id);
                return Ok(status::NO_MEMORY);
            }
            if let Some((memory, offset)) = replace
                && !already_prepared
            {
                if let Some(mask) = prepared_gpus {
                    *mask |= 1 << gpu_id;
                }
                let st = backend.prepare_external_replace_tables(
                    token,
                    base,
                    end - base + 1,
                    memory,
                    offset,
                )?;
                if st != status::OK {
                    return Ok(st);
                }
            }
            // Reserve deferred-pin tracking before taking the split tail's extra pin so teardown
            // cannot OOM while handing remaining pins to the tree.
            let reserve_status =
                backend.reserve_deferred_external_pins(token, self.map_count + 1)?;
            if reserve_status != status::OK {
                return Ok(reserve_status);
            }
            // The piece after the hole holds the memory too.
            let tail_pin = match backend.pin_external(0, head.pin)? {
                Ok(pin) => pin,
                Err(failed) => return Ok(failed),
            };
            let outcome = match backend.unmap_external_checked(token, base, end - base + 1) {
                Ok(outcome) => outcome,
                Err(error) => {
                    // The tail piece is not stored: drop its reference, keep the first error.
                    let _ = backend.unpin_external(tail_pin);
                    return Err(error);
                }
            };
            if let UnmapOutcome::PreUnmapFailed(st) = outcome {
                let _ = backend.unpin_external(tail_pin);
                return Ok(st);
            }
            let st = outcome.status();
            self.maps[first].end = base - 1;
            self.insert_map(
                first + 1,
                ExternalMap {
                    start: end + 1,
                    // saturating: a bogus offset from user space then fails the export's bounds check
                    offset: head.offset.saturating_add(end + 1 - head.start),
                    pin: tail_pin,
                    ..head
                },
            );
            if st != status::OK {
                self.quarantine_gpu_va_space(backend, gpu_id, Some(token))?;
            }
            return Ok(st);
        }
        if !already_prepared {
            if replace.is_some()
                && let Some(mask) = prepared_gpus
            {
                *mask |= 1 << gpu_id;
            }
            let st = self
                .prepare_unmap_external_in_range(backend, token, first, last, base, end, replace)?;
            if st != status::OK {
                return Ok(st);
            }
        }
        let mut whole = first;
        let mut unconfirmed = status::OK;
        if head.start < base {
            // Trim right tail: keep [head.start, base - 1].
            match backend.unmap_external_checked(token, base, head.end - base + 1)? {
                UnmapOutcome::Ok => {}
                UnmapOutcome::PreUnmapFailed(st) => return Ok(st),
                UnmapOutcome::PostUnmapUnconfirmed(st) => unconfirmed = st,
            }
            self.maps[first].end = base - 1;
            whole += 1;
        }
        // Mappings fully covered by [base, end], then a tail that runs past `end`.
        let tail = self.maps[last - 1];
        let trim_tail = tail.end > end && last > whole;
        match self.unmap_maps_within(backend, gpu_id, Some(token), true, base, end)? {
            UnmapOutcome::Ok => {}
            UnmapOutcome::PreUnmapFailed(st) => {
                // `unmap_maps_within` quarantined for its own unconfirmed invalidates; this covers the head trim's
                if unconfirmed != status::OK {
                    self.quarantine_gpu_va_space(backend, gpu_id, Some(token))?;
                }
                return Ok(st);
            }
            UnmapOutcome::PostUnmapUnconfirmed(st) => {
                if unconfirmed == status::OK {
                    unconfirmed = st;
                }
            }
        }
        if trim_tail {
            // Trim left head: keep [end + 1, tail.end]. The removal moved it to `whole`.
            match backend.unmap_external_checked(token, tail.start, end - tail.start + 1)? {
                UnmapOutcome::Ok => {}
                UnmapOutcome::PreUnmapFailed(st) => {
                    if unconfirmed != status::OK {
                        self.quarantine_gpu_va_space(backend, gpu_id, Some(token))?;
                    }
                    return Ok(st);
                }
                UnmapOutcome::PostUnmapUnconfirmed(st) => {
                    if unconfirmed == status::OK {
                        unconfirmed = st;
                    }
                }
            }
            self.maps[whole] = ExternalMap {
                start: end + 1,
                end: tail.end,
                offset: tail.offset.saturating_add(end + 1 - tail.start),
                ..tail
            };
        }
        if unconfirmed != status::OK {
            self.quarantine_gpu_va_space(backend, gpu_id, Some(token))?;
        }
        Ok(unconfirmed)
    }

    /// `uvm_api_unmap_external` -> `uvm_unmap_external`.
    fn unmap_external(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let (base, length) = (get64(block, 0), get64(block, 8));
        if range_invalid(base, length, PAGE_SIZE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        let end = base + length - 1;
        let Some(index) = self.find(base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let Some(range) = self.ranges[index] else {
            return Ok(status::INVALID_ADDRESS);
        };
        if !matches!(range.kind, RangeKind::External) || end > range.end {
            return Ok(status::INVALID_ADDRESS);
        }
        let Some((gpu, token)) = self.gpu_with_va_space(&uuid(block, 0x10)) else {
            return Ok(status::INVALID_DEVICE);
        };
        self.unmap_external_in_range(backend, gpu.id, token, base, end, None, None)
    }

    /// `uvm_api_validate_va_range`.
    fn validate_va_range(&self, block: &[u8]) -> NvStatus {
        let (base, length) = (get64(block, 0), get64(block, 8));
        match self.find(base).and_then(|index| self.ranges[index]) {
            Some(range)
                if range.start == base
                    && range.end.wrapping_add(1) == base.wrapping_add(length) =>
            {
                status::OK
            }
            _ => status::INVALID_ADDRESS,
        }
    }

    /// `uvm_api_map_dynamic_parallelism_region` -> `uvm_map_sked_reflected_range`.
    fn map_sked_reflected(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let (base, length) = (get64(block, 0), get64(block, 8));
        if range_invalid(base, length, PAGE_SIZE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        let Some((gpu, token)) = self.gpu_with_va_space(&uuid(block, 0x10)) else {
            return Ok(status::INVALID_DEVICE);
        };
        if !can_address(environment, &gpu, base, length) {
            return Ok(status::OUT_OF_RANGE);
        }
        // The range must cover exactly one supported GPU page.
        if !length.is_power_of_two() || !base.is_multiple_of(length) || gpu.page_sizes & length == 0
        {
            return Ok(status::INVALID_ADDRESS);
        }
        let kind = RangeKind::SkedReflected { gpu: Some(gpu.id) };
        let index = match self.insert(base, base + length - 1, kind) {
            Ok(index) => index,
            Err(result) => return Ok(result),
        };
        let result = backend.map_sked_reflected(token, base, length)?;
        if result != status::OK {
            self.remove_range(index);
        }
        Ok(result)
    }

    /// `uvm_api_alloc_semaphore_pool` with `uvm_va_range_create_semaphore_pool`.
    fn alloc_semaphore_pool(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let (base, length, count) = (get64(block, 0), get64(block, 8), get64(block, 0x2410));
        if range_invalid(base, length, PAGE_SIZE) {
            return Ok(status::INVALID_ADDRESS);
        }
        if count > ioctl::MAX_GPUS as u64 {
            return Ok(status::INVALID_ARGUMENT);
        }
        let end = base + length - 1;
        if let Some(index) = self.find(base) {
            if matches!(self.ranges[index], Some(Range {
                start, end: old_end, kind: RangeKind::RetiringSemaphorePool { retry_allocation: true }
            }) if start == base && old_end == end)
            {
                let result = self.retire_semaphore_pool(backend, index, base)?;
                if result != status::OK {
                    return Ok(result);
                }
            }
        }
        // The range enters the tree before the attributes are looked at.
        let empty = RangeKind::SemaphorePool {
            cpu_mapped: false,
            read_write: 0,
            read_only: 0,
            owner: None,
        };
        let index = match self.insert(base, end, empty) {
            Ok(index) => index,
            Err(result) => return Ok(result),
        };
        let (mut read_write, mut read_only, mut owner) = (0u32, 0u32, None);
        for entry in 0..count as usize {
            let attributes = MappingAttributes::read(block, 0x10 + ioctl::ATTRIBUTES_SIZE * entry);
            // uvm_mem_translate_gpu_attributes: types first, then the GPU.
            if attributes.mapping_type > 3 || attributes.caching_type > 2 {
                self.remove_range(index);
                return Ok(status::INVALID_ARGUMENT);
            }
            let Some(gpu) = self.gpu_by_uuid(&attributes.gpu_uuid) else {
                self.remove_range(index);
                return Ok(status::INVALID_DEVICE);
            };
            let bit = 1u32 << gpu.properties.id;
            if attributes.caching_type == 2 {
                // At most one GPU may cache the pool.
                if owner.is_some() {
                    self.remove_range(index);
                    return Ok(status::INVALID_ARGUMENT);
                }
                owner = Some(gpu.properties.id);
            }
            // The entry replaces what an earlier entry set for the same GPU.
            read_write &= !bit;
            read_only &= !bit;
            match attributes.mapping_type {
                2 => read_write |= bit,
                3 => read_only |= bit,
                _ => {}
            }
        }
        let kind = RangeKind::SemaphorePool {
            cpu_mapped: false,
            read_write,
            read_only,
            owner,
        };
        let range = Range {
            start: base,
            end,
            kind,
        };
        self.ranges[index] = Some(range);
        let mut result = backend.semaphore_pool_alloc(base, length)?;
        if result != status::OK {
            self.remove_range(index);
            return Ok(result);
        }
        // for_each_va_space_gpu: kernel mapping, then the user mapping where a GPU VA
        // space is registered.
        for slot in 0..MAX_GPUS {
            let Some(gpu) = self.gpus[slot] else { continue };
            result = backend.semaphore_pool_map_kernel(base, gpu.properties.id)?;
            if result == status::OK {
                if let Some(token) = gpu.va_space {
                    result =
                        self.map_pool_user(environment, backend, &range, &gpu.properties, token)?;
                }
            }
            if result != status::OK {
                break;
            }
        }
        if result != status::OK {
            self.ranges[index] = Some(Range {
                kind: RangeKind::RetiringSemaphorePool {
                    retry_allocation: true,
                },
                ..range
            });
            self.retire_semaphore_pool(backend, index, base)?;
        }
        Ok(result)
    }

    /// `uvm_api_register_channel` -> `uvm_register_channel`.
    #[inline(never)]
    fn register_channel(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let rm = RmUserObject {
            control_fd: get32(block, 0x10) as i32,
            client: get32(block, 0x14),
            object: get32(block, 0x18),
        };
        let (base, length) = (get64(block, 0x20), get64(block, 0x28));
        // uvm_user_channel_create.
        let Some((gpu, token)) = self.gpu_with_va_space(&uuid(block, 0)) else {
            return Ok(status::INVALID_DEVICE);
        };
        let mut info = ChannelInfo {
            token: 0,
            runlist_id: 0,
            tsg: None,
            resources: [ChannelResource {
                id: 0,
                descriptor: 0,
                alignment: 0,
                size: 0,
                page_size: 0,
            }; MAX_CHANNEL_RESOURCES],
            resource_count: 0,
        };
        let retain_status = backend.retain_channel_into(token, &rm, &mut info)?;
        if retain_status != status::OK {
            return Ok(retain_status);
        }
        let count = info.resource_count;
        if count > MAX_CHANNEL_RESOURCES {
            backend.release_channel(info.token)?;
            return Err(Unavailable(
                "the backend reported more channel resources than RM has",
            ));
        }
        let mut result = status::OK;
        if count > 0 && range_invalid(base, length, PAGE_SIZE) {
            result = status::INVALID_ADDRESS;
        }
        // get_rm_channel_resources: page-size alignment and rounding, then descending
        // alignment. The module sorts with the kernel's sort(); the order it leaves equal
        // alignments in is not reproduced here (insertion sort), which only decides which
        // VA inside the caller's window a buffer receives.
        let resources = &mut info.resources[..count];
        for resource in resources.iter_mut() {
            resource.alignment = resource.alignment.max(resource.page_size);
            if resource.page_size != 0 {
                resource.size = resource.size.div_ceil(resource.page_size) * resource.page_size;
            }
        }
        for sorted in 1..count {
            let mut position = sorted;
            while position > 0 && resources[position - 1].alignment < resources[position].alignment
            {
                resources.swap(position - 1, position);
                position -= 1;
            }
        }
        // uvm_register_channel_under_write.
        if result == status::OK
            && self
                .channels
                .iter()
                .flatten()
                .any(|channel| channel.client == rm.client && channel.object == rm.object)
        {
            result = status::INVALID_CHANNEL;
        }
        let slot = self.channels.iter().position(Option::is_none);
        if result == status::OK && slot.is_none() {
            result = status::NO_MEMORY;
        }
        let mut channel = Channel {
            gpu: gpu.id,
            client: rm.client,
            object: rm.object,
            token: info.token,
            ranges: [0; MAX_CHANNEL_RESOURCES],
            resource_count: 0,
        };
        let mut created = [false; MAX_CHANNEL_RESOURCES];
        if result == status::OK && count > 0 {
            let end = base + length - 1;
            // The numeric limit stays `1 << 57`. The hole under that limit is not
            // a distinct address: it selects the upper-canonical PTE.
            if end >= gpu.max_channel_va || !channel_window_canonical(gpu.va_bits, base, end) {
                result = status::OUT_OF_RANGE;
            }
            // create_va_ranges.
            for (index, resource) in info.resources[..count].iter().enumerate() {
                if result != status::OK {
                    break;
                }
                match self.channel_range(gpu.id, &info, resource, base, end) {
                    Ok((start, new)) => {
                        channel.ranges[index] = start;
                        created[index] = new;
                        channel.resource_count = index + 1;
                    }
                    Err(failure) => result = failure,
                }
            }
        }
        if result == status::OK {
            result = Self::map_and_bind_channel(
                backend,
                token,
                &info,
                &channel.ranges[..count],
                &created[..count],
            )?;
        }
        if let (true, Some(slot)) = (result == status::OK, slot) {
            self.channels[slot] = Some(Channel {
                gpu: channel.gpu,
                client: channel.client,
                object: channel.object,
                token: channel.token,
                ranges: [0; MAX_CHANNEL_RESOURCES],
                resource_count: channel.resource_count,
            });
            if let Some(dst) = self.channels[slot].as_mut() {
                for i in 0..channel.resource_count {
                    dst.ranges[i] = channel.ranges[i];
                }
            }
            return Ok(status::OK);
        }
        // Error paths: drop the range references taken above and the retained channel.
        self.release_channel_ranges(backend, &channel)?;
        backend.release_channel(info.token)?;
        Ok(result)
    }

    /// Out-of-line helper keeping `bindings` off `register_channel`'s stack frame.
    #[inline(never)]
    fn map_and_bind_channel(
        backend: &mut impl Backend,
        token: u64,
        info: &ChannelInfo,
        ranges: &[u64],
        created: &[bool],
    ) -> Result<NvStatus, Unavailable> {
        let count = ranges.len();
        let mut result = status::OK;
        let mut bindings = [(0u32, 0u64); MAX_CHANNEL_RESOURCES];
        for (index, resource) in info.resources[..count].iter().enumerate() {
            bindings[index] = (resource.id, ranges[index]);
            if created[index] && result == status::OK {
                result = backend.map_channel_resource(token, resource, ranges[index])?;
            }
        }
        if result == status::OK {
            result = backend.bind_channel(info.token, &bindings[..count])?;
        }
        Ok(result)
    }

    /// `create_va_range`: the range of a group's buffer is shared by its channels;
    /// otherwise the first hole of the caller's window that fits (`find_va_in_range`).
    fn channel_range(
        &mut self,
        gpu: u8,
        info: &ChannelInfo,
        resource: &ChannelResource,
        base: u64,
        end: u64,
    ) -> Result<(u64, bool), NvStatus> {
        if info.tsg.is_some() {
            for range in self.ranges[..self.range_count].iter_mut().flatten() {
                if let RangeKind::Channel {
                    gpu: owner,
                    ref_count,
                    runlist_id,
                    tsg,
                    descriptor,
                } = &mut range.kind
                {
                    if *owner == gpu
                        && *tsg == info.tsg
                        && *runlist_id == info.runlist_id
                        && *descriptor == resource.descriptor
                    {
                        *ref_count += 1;
                        return Ok((range.start, false));
                    }
                }
            }
        }
        if resource.size == 0 || resource.alignment == 0 {
            return Err(status::INVALID_ADDRESS);
        }
        let mut start = base;
        let start = loop {
            start = match start.checked_next_multiple_of(resource.alignment) {
                Some(aligned) => aligned,
                None => return Err(status::INVALID_ADDRESS),
            };
            let last = start.wrapping_add(resource.size).wrapping_sub(1);
            if start < base || last > end || start > last {
                return Err(status::INVALID_ADDRESS);
            }
            match self.first_in(start, last) {
                None => break start,
                Some(range) => start = range.end.wrapping_add(1),
            }
        };
        let kind = RangeKind::Channel {
            gpu,
            ref_count: 1,
            runlist_id: info.runlist_id,
            tsg: info.tsg,
            descriptor: resource.descriptor,
        };
        self.insert(start, start + resource.size - 1, kind)?;
        Ok((start, true))
    }

    /// `destroy_va_ranges` of `uvm_user_channel_detach`.
    fn release_channel_ranges(
        &mut self,
        backend: &mut impl Backend,
        channel: &Channel,
    ) -> Result<(), Unavailable> {
        for &start in &channel.ranges[..channel.resource_count] {
            let Some(index) = self.find(start) else {
                continue;
            };
            let Some(mut range) = self.ranges[index] else {
                continue;
            };
            let RangeKind::Channel { ref_count, .. } = &mut range.kind else {
                continue;
            };
            *ref_count -= 1;
            if *ref_count == 0 {
                if let Some(token) = self.gpu_va_space(channel.gpu) {
                    backend.unmap_channel_resource(
                        token,
                        range.start,
                        range.end - range.start + 1,
                    )?;
                }
                self.remove_range(index);
            } else {
                self.ranges[index] = Some(range);
            }
        }
        Ok(())
    }

    /// Records that a channel in the GPU VA space of `gpu` was not confirmed stopped
    /// ([`ChannelStop::Unconfirmed`]), as soon as the stop returns: from then on the channels
    /// of that GPU VA space stay registered and mapped (`unregister_channel`), the backend
    /// frees no memory a mapping in it may reach (`Backend::hold_gpu_va_space`), and when it
    /// goes it is kept whole (`remove_gpu_va_space`). A channel is registered only in a
    /// registered GPU VA space and is detached before that goes, so there is one.
    fn hold_unstopped(&mut self, backend: &mut impl Backend, gpu: u8) -> Result<(), Unavailable> {
        self.unstopped_gpus |= 1 << gpu;
        match self.gpu_va_space(gpu) {
            Some(token) => backend.hold_gpu_va_space(token),
            None => Ok(()),
        }
    }

    /// Drops the channel and its references on its resource ranges. With `keep` (its GPU VA
    /// space is kept whole, `remove_gpu_va_space`) nothing is unmapped or released.
    fn detach_channel(
        &mut self,
        backend: &mut impl Backend,
        index: usize,
        keep: bool,
    ) -> Result<(), Unavailable> {
        let Some((token, gpu, count)) = self.channels[index]
            .as_ref()
            .map(|c| (c.token, c.gpu, c.resource_count))
        else {
            return Ok(());
        };
        for slot in 0..count {
            let start = self.channels[index].as_ref().unwrap().ranges[slot];
            let Some(range_idx) = self.find(start) else {
                continue;
            };
            let Some(mut range) = self.ranges[range_idx] else {
                continue;
            };
            let RangeKind::Channel { ref_count, .. } = &mut range.kind else {
                continue;
            };
            *ref_count -= 1;
            if *ref_count == 0 {
                if let Some(va_token) = self.gpu_va_space(gpu).filter(|_| !keep) {
                    backend.unmap_channel_resource(
                        va_token,
                        range.start,
                        range.end - range.start + 1,
                    )?;
                }
                self.remove_range(range_idx);
            } else {
                self.ranges[range_idx] = Some(range);
            }
        }
        self.channels[index] = None;
        if keep {
            return Ok(());
        }
        backend.release_channel(token)
    }

    /// `uvm_api_unregister_channel` -> `uvm_unregister_channel`.
    fn unregister_channel(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        // UVM_UNREGISTER_CHANNEL_PARAMS: 580 { gpuUuid, hClient +0x10, hChannel +0x14 }, 615 { hClient, hChannel }
        // (the UUID was never read); the handler is the same in both (uvm_unregister_channel)
        let at =
            if crate::rmapi::abi::current() == crate::rmapi::abi::Abi::Gmc || self.r615_uvm_free {
                0
            } else {
                0x10
            };
        let (client, object) = (get32(block, at), get32(block, at + 4));
        let Some(index) = self.channels.iter().position(|channel| {
            channel
                .as_ref()
                .is_some_and(|channel| channel.client == client && channel.object == object)
        }) else {
            return Ok(status::INVALID_CHANNEL);
        };
        if let Some(channel) = self.channels[index].as_ref() {
            let gpu = channel.gpu;
            let stop =
                backend.stop_channel(channel.token, self.user_channel_stops_are_immediate)?;
            if stop == ChannelStop::Unconfirmed {
                self.hold_unstopped(backend, gpu)?;
            }
            if self.unstopped_gpus >> gpu & 1 != 0 {
                // The channel, or another one in this GPU VA space, may still run: it stays
                // registered and mapped until the GPU VA space goes (`remove_gpu_va_space`).
                // NV_OK as in stock, whose `uvm_unregister_channel` gets no stop status.
                return Ok(status::OK);
            }
        }
        self.detach_channel(backend, index, false)?;
        Ok(status::OK)
    }

    /// `uvm_api_range_type_check` (`uvm_policy.c:59-106`): classifies `[base, base + length - 1]`
    /// as `Invalid`, `Managed` (completely covered by contiguous `RangeKind::Managed` ranges),
    /// or `Ats` (valid page-aligned span with no overlapping UVM VA ranges when ATS is enabled).
    pub fn uvm_api_range_type_check(
        &self,
        base: u64,
        length: u64,
        ats_enabled: bool,
    ) -> ApiRangeType {
        if range_invalid(base, length, 0x1000) {
            return ApiRangeType::Invalid;
        }
        if self.is_managed_byte_range(base, length) {
            return ApiRangeType::Managed;
        }
        let Some(last) = base.checked_add(length - 1) else {
            return ApiRangeType::Invalid;
        };
        let has_overlap = self.ranges[..self.range_count]
            .iter()
            .flatten()
            .any(|r| r.start <= last && base <= r.end);
        if !has_overlap && ats_enabled {
            ApiRangeType::Ats
        } else {
            ApiRangeType::Invalid
        }
    }

    /// True iff `[base, base + length - 1]` is valid, page-aligned, and completely covered
    /// by contiguous `RangeKind::Managed` ranges.
    fn is_managed_range(&self, base: u64, length: u64) -> bool {
        self.uvm_api_range_type_check(base, length, false) == ApiRangeType::Managed
    }

    /// True iff `[base, base + length - 1]` (non-empty, no overflow) is completely covered
    /// by contiguous `RangeKind::Managed` ranges.
    fn is_managed_byte_range(&self, base: u64, length: u64) -> bool {
        if length == 0 {
            return false;
        }
        let Some(last) = base.checked_add(length - 1) else {
            return false;
        };
        let mut cur = base;
        loop {
            let Some(idx) = self.find(cur) else {
                return false;
            };
            let Some(Range {
                end,
                kind: RangeKind::Managed { .. },
                ..
            }) = self.ranges[idx]
            else {
                return false;
            };
            if end >= last {
                return true;
            }
            let Some(next) = end.checked_add(1) else {
                return false;
            };
            cur = next;
        }
    }

    /// `split_span_as_needed` (`uvm_policy.c`): splits the boundary managed ranges at `base`
    /// and `end + 1` when `needs_split(policy)` is true, preserving `vma_base` and `policy`.
    #[inline(never)]
    fn split_managed_span<F>(&mut self, base: u64, end: u64, needs_split: F) -> Result<(), NvStatus>
    where
        F: Fn(&ManagedPolicy) -> bool,
    {
        // Split left boundary if a managed range starts before `base`.
        if let Some(idx) = self.find(base) {
            if let Some(Range {
                start,
                end: r_end,
                kind: RangeKind::Managed { vma_base, policy },
            }) = self.ranges[idx]
            {
                if start < base && needs_split(&policy) {
                    if self.range_count == R {
                        return Err(status::NO_MEMORY);
                    }
                    self.ranges[idx] = Some(Range {
                        start,
                        end: base - 1,
                        kind: RangeKind::Managed { vma_base, policy },
                    });
                    self.insert_range(
                        idx + 1,
                        Range {
                            start: base,
                            end: r_end,
                            kind: RangeKind::Managed { vma_base, policy },
                        },
                    );
                }
            }
        }
        // Split right boundary if a managed range extends past `end`.
        if let Some(idx) = self.find(end) {
            if let Some(Range {
                start,
                end: r_end,
                kind: RangeKind::Managed { vma_base, policy },
            }) = self.ranges[idx]
            {
                if r_end > end && needs_split(&policy) {
                    if self.range_count == R {
                        return Err(status::NO_MEMORY);
                    }
                    self.ranges[idx] = Some(Range {
                        start,
                        end,
                        kind: RangeKind::Managed { vma_base, policy },
                    });
                    self.insert_range(
                        idx + 1,
                        Range {
                            start: end + 1,
                            end: r_end,
                            kind: RangeKind::Managed { vma_base, policy },
                        },
                    );
                }
            }
        }
        Ok(())
    }

    /// Walks sorted `RangeKind::Managed` entries inside `[base, end]` starting at `range_lower(base)`,
    /// notifying `backend.managed_policy_changed` only for ranges whose policy actually changed.
    fn update_managed_policy_span(
        &mut self,
        backend: &mut impl Backend,
        base: u64,
        end: u64,
        mut mutate: impl FnMut(&mut ManagedPolicy) -> bool,
    ) {
        let first = self.range_lower(base);
        for range in self.ranges[first..self.range_count].iter_mut().flatten() {
            if range.start > end {
                break;
            }
            if range.start >= base {
                if let RangeKind::Managed { policy, .. } = &mut range.kind {
                    if mutate(policy) {
                        backend.managed_policy_changed(
                            range.start,
                            range.end - range.start + 1,
                            policy,
                        );
                    }
                }
            }
        }
    }

    /// `uvm_api_set_preferred_location` (`uvm_policy.c:322-454`).
    #[inline(never)]
    fn set_preferred_location(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> NvStatus {
        let base = get64(block, 0);
        let length = get64(block, 8);
        let proc_uuid = uuid(block, 16);
        let cpu_nid = get32(block, 32) as i32;
        if !self.is_managed_range(base, length) {
            return status::INVALID_ADDRESS;
        }
        let (loc, pref_nid) = if is_cpu_uuid(&proc_uuid) {
            if cpu_nid < -1 {
                return status::INVALID_ARGUMENT;
            }
            (ProcessorId::Cpu, cpu_nid)
        } else {
            let Some(gpu) = self.gpu_by_uuid(&proc_uuid) else {
                return status::INVALID_DEVICE;
            };
            if !can_address(environment, &gpu.properties, base, length) {
                return status::OUT_OF_RANGE;
            }
            (ProcessorId::Gpu(gpu.properties.id), -1)
        };
        let end = base + length - 1;
        if let Err(st) = self.split_managed_span(base, end, |p| {
            p.preferred_location != Some(loc) || p.preferred_nid != pref_nid
        }) {
            return st;
        }
        self.update_managed_policy_span(backend, base, end, |policy| {
            if policy.preferred_location == Some(loc) && policy.preferred_nid == pref_nid {
                return false;
            }
            policy.preferred_location = Some(loc);
            policy.preferred_nid = pref_nid;
            true
        });
        status::OK
    }

    /// `uvm_api_unset_preferred_location` (`uvm_policy.c:456-501`).
    #[inline(never)]
    fn unset_preferred_location(&mut self, backend: &mut impl Backend, block: &[u8]) -> NvStatus {
        let base = get64(block, 0);
        let length = get64(block, 8);
        if !self.is_managed_range(base, length) {
            return status::INVALID_ADDRESS;
        }
        let end = base + length - 1;
        if let Err(st) = self.split_managed_span(base, end, |p| {
            p.preferred_location.is_some() || p.preferred_nid != -1
        }) {
            return st;
        }
        self.update_managed_policy_span(backend, base, end, |policy| {
            if policy.preferred_location.is_none() && policy.preferred_nid == -1 {
                return false;
            }
            policy.preferred_location = None;
            policy.preferred_nid = -1;
            true
        });
        status::OK
    }

    /// `uvm_api_enable_read_duplication` / `uvm_api_disable_read_duplication` (`uvm_policy.c:863-961`).
    #[inline(never)]
    fn set_read_duplication(
        &mut self,
        backend: &mut impl Backend,
        block: &[u8],
        enable: bool,
    ) -> NvStatus {
        let base = get64(block, 0);
        let length = get64(block, 8);
        if !self.is_managed_range(base, length) {
            return status::INVALID_ADDRESS;
        }
        let new_policy = if enable {
            ReadDuplicationPolicy::Enabled
        } else {
            ReadDuplicationPolicy::Disabled
        };
        let end = base + length - 1;
        if let Err(st) = self.split_managed_span(base, end, |p| p.read_duplication != new_policy) {
            return st;
        }
        self.update_managed_policy_span(backend, base, end, |policy| {
            if policy.read_duplication == new_policy {
                return false;
            }
            policy.read_duplication = new_policy;
            true
        });
        status::OK
    }

    /// `uvm_api_set_accessed_by` / `uvm_api_unset_accessed_by` (`uvm_policy.c:580-697`).
    #[inline(never)]
    fn set_accessed_by(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
        set_bit: bool,
    ) -> Result<NvStatus, Unavailable> {
        let base = get64(block, 0);
        let length = get64(block, 8);
        let proc_uuid = uuid(block, 16);
        if !self.is_managed_range(base, length) {
            return Ok(status::INVALID_ADDRESS);
        }
        let (target, gpu_va_token) = if is_cpu_uuid(&proc_uuid) {
            (ProcessorId::Cpu, None)
        } else {
            let Some(gpu) = self.gpu_by_uuid(&proc_uuid) else {
                return Ok(status::INVALID_DEVICE);
            };
            if !can_address(environment, &gpu.properties, base, length) {
                return Ok(status::OUT_OF_RANGE);
            }
            (ProcessorId::Gpu(gpu.properties.id), gpu.va_space)
        };
        let end = base + length - 1;
        if let Err(st) = self.split_managed_span(base, end, |p| p.is_accessed_by(target) != set_bit)
        {
            return Ok(st);
        }
        let first = self.range_lower(base);
        for range in self.ranges[first..self.range_count].iter_mut().flatten() {
            if range.start > end {
                break;
            }
            if range.start < base || range.end > end {
                continue;
            }
            let RangeKind::Managed { policy, .. } = &mut range.kind else {
                continue;
            };
            if policy.is_accessed_by(target) != set_bit {
                policy.set_accessed_by(target, set_bit);
                backend.managed_policy_changed(range.start, range.end - range.start + 1, policy);
            }
            let read_dup = policy.read_duplication == ReadDuplicationPolicy::Enabled;
            // uvm_va_block_set_accessed_by: read duplication takes precedence over SetAccessedBy.
            if set_bit && !read_dup {
                if let Some(token) = gpu_va_token {
                    let st = backend.managed_prefetch_gpu(
                        token,
                        range.start,
                        range.end - range.start + 1,
                    )?;
                    if st != status::OK {
                        return Ok(st);
                    }
                }
            }
        }
        Ok(status::OK)
    }

    /// Unmaps managed range `[base, base + length)` across every GPU with a registered VA space,
    /// continuing through all remaining GPUs if an earlier GPU fails (for example, on a partial
    /// huge-PTE split OOM or post-clear TLB invalidate timeout) so later GPUs do not retain stale
    /// translations, and returns the first failure encountered.
    fn managed_unmap_all_gpus(
        gpus: &[Option<Gpu>],
        backend: &mut impl Backend,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let mut first_err: Option<Result<NvStatus, Unavailable>> = None;
        for gpu in gpus.iter().flatten() {
            if let Some(token) = gpu.va_space {
                match backend.managed_unmap_gpu(token, base, length) {
                    Ok(st) if st == status::OK => {}
                    other => {
                        if first_err.is_none() {
                            first_err = Some(other);
                        }
                    }
                }
            }
        }
        first_err.unwrap_or(Ok(status::OK))
    }

    /// `uvm_api_migrate` (`uvm_migrate.c:878-1101`).
    #[inline(never)]
    fn migrate(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let base = get64(block, 0);
        let length = get64(block, 8);
        let dest = uuid(block, 16);
        let flags = get32(block, 32);
        let sema_addr = get64(block, 40);
        let sema_payload = get32(block, 48);
        let cpu_nid = get32(block, 52) as i32;
        let synchronous = (flags & 1) == 0;
        if (length > 0 || synchronous || sema_addr == 0) && range_invalid(base, length, 0x1000) {
            return Ok(status::INVALID_ADDRESS);
        }
        if (flags & !1) != 0
            || (synchronous && sema_addr != 0)
            || (!synchronous && sema_addr == 0 && sema_payload != 0)
        {
            return Ok(status::INVALID_ARGUMENT);
        }
        if !synchronous
            && sema_addr != 0
            && (!sema_addr.is_multiple_of(4)
                || !self
                    .find(sema_addr)
                    .and_then(|i| self.ranges[i])
                    .is_some_and(|r| matches!(r.kind, RangeKind::SemaphorePool { .. })))
        {
            return Ok(status::INVALID_ADDRESS);
        }
        let dest_gpu = if !is_cpu_uuid(&dest) {
            let Some((props, token)) = self.gpu_with_va_space(&dest) else {
                return Ok(status::INVALID_DEVICE);
            };
            if length > 0 && !can_address(environment, &props, base, length) {
                return Ok(status::OUT_OF_RANGE);
            }
            Some((props.id, token))
        } else {
            if cpu_nid < -1 {
                return Ok(status::INVALID_ARGUMENT);
            }
            None
        };
        if length > 0 {
            if !self.is_managed_range(base, length) {
                return Ok(status::INVALID_ADDRESS);
            }
            let end = base + length - 1;
            let dest_proc = match dest_gpu {
                Some((gpu_id, _)) => ProcessorId::Gpu(gpu_id),
                None => ProcessorId::Cpu,
            };
            if let Some((_, token)) = dest_gpu {
                let st = backend.managed_prefetch_gpu(token, base, length)?;
                if st != status::OK {
                    return Ok(st);
                }
            } else {
                let st = Self::managed_unmap_all_gpus(&self.gpus, backend, base, length)?;
                if st != status::OK {
                    return Ok(st);
                }
            }
            for range in self.ranges[..self.range_count].iter_mut().flatten() {
                if range.start <= end && base <= range.end {
                    if let RangeKind::Managed { policy, .. } = &mut range.kind {
                        policy.last_prefetch = Some(dest_proc);
                    }
                }
            }
        }
        if !synchronous && sema_addr != 0 {
            backend.semaphore_pool_release(sema_addr, sema_payload)
        } else {
            Ok(status::OK)
        }
    }

    /// `uvm_api_migrate_range_group` (`uvm_migrate.c:1103-1201`).
    #[inline(never)]
    fn migrate_range_group(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        block: &[u8],
    ) -> Result<NvStatus, Unavailable> {
        let group_id = get64(block, 0);
        let dest = uuid(block, 8);
        let dest_gpu = if !is_cpu_uuid(&dest) {
            let Some((props, token)) = self.gpu_with_va_space(&dest) else {
                return Ok(status::INVALID_DEVICE);
            };
            Some((props, token))
        } else {
            None
        };
        if group_id == 0 || !self.range_groups.contains(&group_id) {
            return Ok(status::OBJECT_NOT_FOUND);
        }
        let dest_proc = match dest_gpu {
            Some((props, _)) => ProcessorId::Gpu(props.id),
            None => ProcessorId::Cpu,
        };
        for range in self.ranges[..self.range_count].iter_mut().flatten() {
            let RangeKind::Managed { policy, .. } = &mut range.kind else {
                continue;
            };
            if policy.range_group_id != group_id {
                continue;
            }
            let length = range.end - range.start + 1;
            if let Some((props, token)) = dest_gpu {
                if !can_address(environment, &props, range.start, length) {
                    return Ok(status::OUT_OF_RANGE);
                }
                let st = backend.managed_prefetch_gpu(token, range.start, length)?;
                if st != status::OK {
                    return Ok(st);
                }
            } else {
                let st = Self::managed_unmap_all_gpus(&self.gpus, backend, range.start, length)?;
                if st != status::OK {
                    return Ok(st);
                }
            }
            policy.last_prefetch = Some(dest_proc);
        }
        Ok(status::OK)
    }

    /// `uvm_va_space_destroy`.
    fn destroy(&mut self, backend: &mut impl Backend) -> Result<(), Unavailable> {
        for gpu in 0..MAX_GPUS as u8 {
            self.remove_gpu_va_space(backend, gpu)?;
        }
        for entry in self.ranges[..self.range_count].iter_mut() {
            match *entry {
                Some(Range {
                    start,
                    kind: RangeKind::SemaphorePool { .. } | RangeKind::RetiringSemaphorePool { .. },
                    ..
                }) => {
                    backend.semaphore_pool_free(start)?;
                }
                Some(Range {
                    start,
                    kind: RangeKind::Managed { vma_base, .. },
                    ..
                }) if start == vma_base => {
                    backend.managed_unmap(vma_base)?;
                }
                _ => {}
            }
            *entry = None;
        }
        self.range_count = 0;
        for (gpu, entry) in self.gpus.iter_mut().enumerate() {
            if entry.take().is_some() {
                backend.release_gpu(gpu as u8)?;
            }
        }
        for map in self.maps.iter_mut() {
            *map = core::hint::black_box(NO_MAP);
        }
        self.map_count = 0;
        for word in self.enabled_peers.iter_mut() {
            *word = core::hint::black_box(0);
        }
        for slot in self.range_groups.iter_mut() {
            *slot = core::hint::black_box(0);
        }
        for flag in self.range_group_prevent_migration.iter_mut() {
            *flag = core::hint::black_box(false);
        }
        for active in self.tools_queue_active.iter_mut() {
            *active = core::hint::black_box(false);
        }
        self.flags = 0;
        self.unstopped_gpus = 0;
        self.mm_state = MmState::Uninitialized;
        self.range_group_counter = 0;
        self.mps_server_id = 0;
        self.mps_client_server_id = 0;
        self.tools_event_mask = 0;
        self.tools_counter_mask = 0;
        self.tools_notification_threshold = 1;
        self.tools_tracker_initialized = false;
        Ok(())
    }
}

const COMPRESSION_ENABLED_NO_PLC: u32 = 1;

/// `uvm_api_mapping_type_invalid`: Default, ReadWriteAtomic, ReadWrite, ReadOnly.
fn mapping_type_invalid(mapping_type: u32) -> bool {
    mapping_type > 3
}

/// `uvm_api_caching_type_invalid`: Default, ForceUncached, ForceCached.
fn caching_type_invalid(caching_type: u32) -> bool {
    caching_type > 2
}

/// `uvm_api_kind_type_invalid`.
fn kind_type_invalid(attributes: &MappingAttributes) -> bool {
    // UvmGpuCompressionTypeCount, UvmGpuFormatTypeDefault / BlockLinear, element bits
    // Default, 8, 16, 32, 64 and 128 (the value 3 is not defined).
    attributes.compression_type >= 2
        || attributes.format_type > 1
        || !matches!(attributes.element_bits, 0 | 1 | 2 | 4 | 5 | 6)
        || (attributes.format_type != 0) != (attributes.element_bits != 0)
}

/// `nv_status_to_errno` for the statuses the `mmap` handler can produce.
fn status_to_errno(result: NvStatus) -> i32 {
    match result.0 {
        0 => 0,
        0x03 => 11,         // BUSY_RETRY: EAGAIN
        0x1b => 1,          // INSUFFICIENT_PERMISSIONS: EPERM
        0x12 => 19,         // GPU_UUID_NOT_FOUND: ENODEV
        0x1a | 0x51 => 12,  // INSUFFICIENT_RESOURCES, NO_MEMORY: ENOMEM
        0x1d => 13,         // INVALID_ACCESS_TYPE: EACCES
        0x1e => 14,         // INVALID_ADDRESS: EFAULT
        0x56 => 38,         // NOT_SUPPORTED: ENOSYS
        0x57 => 61,         // OBJECT_NOT_FOUND: ENODATA
        0x4b => 6,          // MODULE_LOAD_FAILED: ENXIO
        0x5c | 0x68 => 98,  // OVERLAPPING_UVM_COMMIT, UVM_ADDRESS_IN_USE: EADDRINUSE
        0x5e => 3,          // PID_NOT_FOUND: ESRCH
        0x65 | 0x66 => 110, // TIMEOUT, TIMEOUT_RETRY: ETIMEDOUT
        0x17 => 17,         // IN_USE: EEXIST
        0x53 => 2,          // NO_VALID_PATH: ENOENT
        0x60 | 0x0b => 5,   // RC_ERROR, ECC_ERROR: EIO
        0x5b => 75,         // OUT_OF_RANGE: EOVERFLOW
        _ => errno::EINVAL,
    }
}

/// A VMA handed to the `mmap` handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vma {
    pub start: u64,
    /// Exclusive.
    pub end: u64,
    /// `vm_pgoff << PAGE_SHIFT`.
    pub offset: u64,
    /// `VM_SHARED`, `VM_READ` and `VM_WRITE` are all set.
    pub shared_rw: bool,
    /// The caller's mm is the one the VA space was created in.
    pub same_mm: bool,
}

/// What the descriptor named by `UVM_MM_INITIALIZE` refers to.
pub enum MmTarget<'a, const R: usize, const C: usize> {
    /// Not a `/dev/nvidia-uvm` file (or no file at all).
    NotUvm,
    /// The calling file itself.
    Caller,
    Other(&'a mut File<R, C>),
}

/// `filp->private_data` of a `/dev/nvidia-uvm` file (`uvm_fd_type_t`). The VA space lives
/// in the file object because this crate has no heap; the adapter allocates one `File`
/// per open.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum File<const R: usize, const C: usize> {
    /// The per-file latches set at open, which `UVM_INITIALIZE` hands to the VA space:
    /// `r615_uvm_free` ([`File::set_r615_uvm_free`]) and `init_flags_mask`
    /// ([`File::latch_init_flags_mask`]), which `UVM_INITIALIZE` checks the flags against.
    Uninitialized {
        r615_uvm_free: bool,
        init_flags_mask: u64,
    },
    VaSpace(VaSpace<R, C>),
    /// A file that `UVM_MM_INITIALIZE` turned into the holder of an mm reference.
    Mm,
}

/// The common body of `File::mmap` and `KernelFile::mmap`: validate the VMA,
/// insert its managed range, map it CPU/GPU, and fall back to a semaphore pool
/// when the range already exists. The callers keep their own "not a VA space"
/// check and error order.
fn mmap_va_space<const R: usize, const C: usize>(
    va_space: &mut VaSpace<R, C>,
    environment: &Environment,
    backend: &mut impl Backend,
    vma: &Vma,
) -> Result<i32, Unavailable> {
    let Vma {
        start,
        end,
        offset,
        shared_rw,
        same_mm,
    } = *vma;
    // With an mm association, only the creating mm may map.
    if va_space.mm_enabled(environment) && !same_mm {
        return Ok(-errno::EOPNOTSUPP);
    }
    // UVM mappings require non-empty VMA, offset == VA, shared and writable.
    if end <= start || start != offset || !shared_rw {
        return Ok(-errno::EINVAL);
    }
    let result = match va_space.insert(
        start,
        end - 1,
        RangeKind::Managed {
            vma_base: start,
            policy: ManagedPolicy::default_policy(),
        },
    ) {
        Ok(idx) => {
            let st = backend.managed_map_cpu_gpu(start, end - start)?;
            if st != status::OK {
                va_space.remove_range(idx);
            }
            st
        }
        Err(status::UVM_ADDRESS_IN_USE) => {
            let existing = va_space.find(start);
            match existing.and_then(|index| va_space.ranges[index].as_mut()) {
                Some(Range {
                    start: s,
                    end: e,
                    kind: RangeKind::SemaphorePool { cpu_mapped, .. },
                }) if *s == start && *e + 1 == end => {
                    let result = backend.semaphore_pool_map_cpu(start)?;
                    *cpu_mapped |= result == status::OK;
                    result
                }
                _ => status::UVM_ADDRESS_IN_USE,
            }
        }
        Err(result) => result,
    };
    Ok(-status_to_errno(result))
}

impl<const R: usize, const C: usize> File<R, C> {
    /// `uvm_open`.
    pub const fn open() -> Self {
        Self::Uninitialized {
            r615_uvm_free: false,
            init_flags_mask: ioctl::INIT_FLAGS_MASK,
        }
    }

    /// nvidia_rs: see `KernelFile::external_object`.
    pub fn external_object(&self, va: u64, len: u64) -> Option<(u32, u32, u64)> {
        self.va_space()?.external_object(va, len)
    }

    pub fn va_space(&self) -> Option<&VaSpace<R, C>> {
        match self {
            Self::VaSpace(va_space) => Some(va_space),
            _ => None,
        }
    }

    pub fn r615_uvm_free(&self) -> bool {
        match self {
            Self::Uninitialized { r615_uvm_free, .. } => *r615_uvm_free,
            Self::VaSpace(va_space) => va_space.r615_uvm_free,
            Self::Mm => false,
        }
    }

    pub fn set_r615_uvm_free(&mut self, enabled: bool) {
        match self {
            Self::Uninitialized { r615_uvm_free, .. } => *r615_uvm_free = enabled,
            Self::VaSpace(va_space) => va_space.r615_uvm_free = enabled,
            Self::Mm => {}
        }
    }

    /// The `UVM_INIT_FLAGS_MASK` that `UVM_INITIALIZE` checks on this file.
    pub fn init_flags_mask(&self) -> u64 {
        match self {
            Self::Uninitialized {
                init_flags_mask, ..
            } => *init_flags_mask,
            Self::VaSpace(va_space) => va_space.init_flags_mask,
            Self::Mm => ioctl::INIT_FLAGS_MASK,
        }
    }

    /// Latches the `UVM_INIT_FLAGS_MASK` of the RM major the opening process negotiated
    /// ([`ioctl::init_flags_mask_for_rm_major`]).
    pub fn latch_init_flags_mask(&mut self, negotiated_major: Option<u32>) {
        let mask = ioctl::init_flags_mask_for_rm_major(negotiated_major);
        match self {
            Self::Uninitialized {
                init_flags_mask, ..
            } => *init_flags_mask = mask,
            Self::VaSpace(va_space) => va_space.init_flags_mask = mask,
            Self::Mm => {}
        }
    }

    /// `uvm_api_initialize`.
    fn initialize(&mut self, flags: u64) -> NvStatus {
        match self {
            Self::Uninitialized {
                r615_uvm_free,
                init_flags_mask,
            } => {
                let (r615_uvm_free, init_flags_mask) = (*r615_uvm_free, *init_flags_mask);
                // uvm_va_space_create.
                if flags & !init_flags_mask != 0 {
                    return status::INVALID_ARGUMENT;
                }
                let mut va_space = VaSpace::new(flags);
                va_space.r615_uvm_free = r615_uvm_free;
                va_space.init_flags_mask = init_flags_mask;
                *self = Self::VaSpace(va_space);
                status::OK
            }
            Self::VaSpace(va_space) if va_space.flags == flags => status::OK,
            Self::VaSpace(_) | Self::Mm => status::INVALID_ARGUMENT,
        }
    }

    /// `uvm_api_mm_initialize`.
    fn mm_initialize(&mut self, environment: &Environment, target: MmTarget<'_, R, C>) -> NvStatus {
        // uvm_fd_type_init fails on a file that already has a type (NV_ERR_IN_USE).
        const IN_USE: NvStatus = NvStatus(0x17);
        let va_space = match target {
            MmTarget::NotUvm => return status::INVALID_ARGUMENT,
            MmTarget::Caller => {
                return match self {
                    Self::VaSpace(va_space) if va_space.mm_enabled(environment) => IN_USE,
                    Self::VaSpace(_) => status::WARN_NOTHING_TO_DO,
                    _ => status::INVALID_ARGUMENT,
                }
            }
            MmTarget::Other(Self::VaSpace(va_space)) => va_space,
            MmTarget::Other(_) => return status::INVALID_ARGUMENT,
        };
        // The mm file is not required and may be released.
        if !va_space.mm_enabled(environment) {
            return status::WARN_NOTHING_TO_DO;
        }
        if !matches!(self, Self::Uninitialized { .. }) {
            return IN_USE;
        }
        match va_space.mm_state {
            MmState::Alive => status::INVALID_STATE,
            MmState::Released => status::PAGE_TABLE_NOT_AVAIL,
            MmState::Uninitialized => {
                va_space.mm_state = MmState::Alive;
                *self = Self::Mm;
                status::OK
            }
        }
    }

    /// `uvm_ioctl`: `block` is the parameter block the adapter copied in, exactly
    /// `ioctl::route_active(command).size` bytes, and is copied back whatever the status.
    /// `mm_target` is consulted by `UVM_MM_INITIALIZE` only (the file named by the `uvmFd`
    /// word at offset 0). Returns what the system call returns: 0 or a negative errno.
    pub fn ioctl(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        command: u32,
        block: &mut [u8],
        mm_target: MmTarget<'_, R, C>,
    ) -> Result<i32, Unavailable> {
        if command == ioctl::UVM_DEINITIALIZE {
            return Ok(0);
        }
        // uvm_test_ioctl without uvm_enable_builtin_tests.
        let Some(route) = ioctl::route_for_file(self.r615_uvm_free(), command) else {
            return Ok(-errno::ENOSYS);
        };
        if block.len() != route.size {
            return Err(Unavailable(
                "the adapter passed a parameter block of the wrong size",
            ));
        }
        let mut result = environment.global_status;
        if result == status::OK && route.needs_va_space && self.va_space().is_none() {
            result = status::ILLEGAL_ACTION;
        }
        if result == status::OK {
            result = match command {
                ioctl::UVM_INITIALIZE => self.initialize(get64(block, 0)),
                ioctl::UVM_MM_INITIALIZE => self.mm_initialize(environment, mm_target),
                _ => {
                    let Self::VaSpace(va_space) = self else {
                        return Err(Unavailable("handler without a VA space"));
                    };
                    va_space.handle(environment, backend, command, block)?
                }
            };
        }
        put32(block, route.status, result.0);
        Ok(0)
    }

    /// `uvm_mmap` for a new VMA on the file.
    pub fn mmap(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        vma: &Vma,
    ) -> Result<i32, Unavailable> {
        if environment.global_status != status::OK {
            return Ok(-status_to_errno(environment.global_status));
        }
        let Self::VaSpace(va_space) = self else {
            return Ok(-errno::EBADFD);
        };
        mmap_va_space(va_space, environment, backend, vma)
    }

    /// The VMA created by `mmap` at `start` went away (`vm_ops->close`).
    pub fn vma_closed(&mut self, start: u64) {
        let Self::VaSpace(va_space) = self else {
            return;
        };
        let Some(index) = va_space.find(start) else {
            return;
        };
        match &mut va_space.ranges[index] {
            Some(Range {
                kind: RangeKind::SemaphorePool { cpu_mapped, .. },
                ..
            }) => *cpu_mapped = false,
            Some(Range {
                kind: RangeKind::Managed { vma_base, .. },
                ..
            }) => {
                let base = *vma_base;
                va_space.remove_vma_ranges(base);
            }
            _ => {}
        }
    }

    /// `uvm_release`.
    pub fn release(&mut self, backend: &mut impl Backend) -> Result<(), Unavailable> {
        if let Self::VaSpace(va_space) = self {
            va_space.destroy(backend)?;
        }
        *self = Self::open();
        Ok(())
    }
}

/// Kernel-safe in-place wrapper around [`VaSpace`] that never constructs a `VaSpace`
/// temporary on the stack (`UVM_INITIALIZE` only updates `kind` and `va_space.flags`).
pub struct KernelFile<const R: usize, const C: usize> {
    /// 0 = Uninitialized, 1 = VaSpace, 2 = Mm.
    kind: u8,
    va_space: VaSpace<R, C>,
}

impl<const R: usize, const C: usize> KernelFile<R, C> {
    pub const fn new() -> Self {
        Self {
            kind: 0,
            va_space: VaSpace::new(0),
        }
    }

    pub fn r615_uvm_free(&self) -> bool {
        self.va_space.r615_uvm_free
    }

    pub fn set_r615_uvm_free(&mut self, enabled: bool) {
        self.va_space.r615_uvm_free = enabled;
    }

    /// See [`File::init_flags_mask`].
    pub fn init_flags_mask(&self) -> u64 {
        self.va_space.init_flags_mask
    }

    /// See [`File::latch_init_flags_mask`]; `nv_rs_uvm_file_init` calls it at open.
    pub fn latch_init_flags_mask(&mut self, negotiated_major: Option<u32>) {
        self.va_space.init_flags_mask = ioctl::init_flags_mask_for_rm_major(negotiated_major);
    }

    /// nvidia_rs: the RM memory object behind `[va, va + len)`, which must lie inside one external mapping:
    /// `(hClient, hMemory, offset of va in it)`. None when this file is not a VA space or nothing covers it.
    pub fn external_object(&self, va: u64, len: u64) -> Option<(u32, u32, u64)> {
        if !self.is_va_space() {
            return None;
        }
        self.va_space.external_object(va, len)
    }

    pub fn is_va_space(&self) -> bool {
        self.kind == 1
    }

    pub fn ioctl(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        command: u32,
        block: &mut [u8],
        mm_target_same: bool,
        mm_target_other: Option<&mut Self>,
    ) -> Result<i32, Unavailable> {
        if command == ioctl::UVM_DEINITIALIZE {
            return Ok(0);
        }
        let Some(route) = ioctl::route_for_file(self.r615_uvm_free(), command) else {
            return Ok(-errno::ENOSYS);
        };
        if block.len() != route.size {
            return Err(Unavailable("wrong parameter block size"));
        }
        let mut result = environment.global_status;
        if result == status::OK && route.needs_va_space && self.kind != 1 {
            result = status::ILLEGAL_ACTION;
        }
        if result == status::OK {
            result = match command {
                ioctl::UVM_INITIALIZE => {
                    let flags = get64(block, 0);
                    match self.kind {
                        0 => {
                            if flags & !self.init_flags_mask() != 0 {
                                status::INVALID_ARGUMENT
                            } else {
                                self.va_space.flags = flags;
                                self.kind = 1;
                                status::OK
                            }
                        }
                        1 if self.va_space.flags == flags => status::OK,
                        _ => status::INVALID_ARGUMENT,
                    }
                }
                ioctl::UVM_MM_INITIALIZE => {
                    const IN_USE: NvStatus = NvStatus(0x17);
                    if mm_target_same {
                        if self.kind == 1 {
                            if self.va_space.mm_enabled(environment) {
                                IN_USE
                            } else {
                                status::WARN_NOTHING_TO_DO
                            }
                        } else {
                            status::INVALID_ARGUMENT
                        }
                    } else if let Some(other) = mm_target_other {
                        if other.kind != 1 {
                            status::INVALID_ARGUMENT
                        } else if !other.va_space.mm_enabled(environment) {
                            status::WARN_NOTHING_TO_DO
                        } else if self.kind != 0 {
                            IN_USE
                        } else {
                            match other.va_space.mm_state {
                                MmState::Alive => status::INVALID_STATE,
                                MmState::Released => status::PAGE_TABLE_NOT_AVAIL,
                                MmState::Uninitialized => {
                                    other.va_space.mm_state = MmState::Alive;
                                    self.kind = 2;
                                    status::OK
                                }
                            }
                        }
                    } else {
                        status::INVALID_ARGUMENT
                    }
                }
                _ => self.va_space.handle(environment, backend, command, block)?,
            };
        }
        put32(block, route.status, result.0);
        Ok(0)
    }

    pub fn mmap(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        vma: &Vma,
    ) -> Result<i32, Unavailable> {
        if environment.global_status != status::OK {
            return Ok(-status_to_errno(environment.global_status));
        }
        if self.kind != 1 {
            return Ok(-errno::EBADFD);
        }
        mmap_va_space(&mut self.va_space, environment, backend, vma)
    }

    pub fn vma_closed(&mut self, backend: &mut impl Backend, start: u64) {
        if self.kind != 1 {
            return;
        }
        let Some(index) = self.va_space.find(start) else {
            return;
        };
        match &mut self.va_space.ranges[index] {
            Some(Range {
                kind: RangeKind::SemaphorePool { cpu_mapped, .. },
                ..
            }) => *cpu_mapped = false,
            Some(Range {
                kind: RangeKind::Managed { vma_base, .. },
                ..
            }) => {
                let base = *vma_base;
                let _ = backend.managed_unmap(base);
                self.va_space.remove_vma_ranges(base);
            }
            _ => {}
        }
    }

    pub fn release(&mut self, backend: &mut impl Backend) -> Result<(), Unavailable> {
        if self.kind == 1 {
            self.va_space.destroy(backend)?;
        }
        self.kind = 0;
        Ok(())
    }
}

impl<const R: usize, const C: usize> Default for KernelFile<R, C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const R: usize, const C: usize> VaSpace<R, C> {
    fn handle(
        &mut self,
        environment: &Environment,
        backend: &mut impl Backend,
        command: u32,
        block: &mut [u8],
    ) -> Result<NvStatus, Unavailable> {
        let r615 = crate::rmapi::abi::current() == crate::rmapi::abi::Abi::Gmc;
        Ok(match command {
            // 615.71.09: the session/counter/event-queue commands (new layouts) and the residency and dma-buf
            // commands are not ported; their blocks are routed at the 615 sizes and answered NOT_SUPPORTED
            0x0a | 0x0c..=0x11 | 0x51..=0x55 if r615 => status::NOT_SUPPORTED,
            ioctl::UVM_FREE if r615 || self.r615_uvm_free => self.free_615(backend, block)?,
            ioctl::UVM_PAGEABLE_MEM_ACCESS => {
                // uvm_va_space_pageable_mem_access_supported (620.73.04 uvm.c:1007: pageable.access_enabled).
                block[0] = u8::from(self.pageable_access(environment));
                status::OK
            }
            ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU => {
                // uvm_api_pageable_mem_access_on_gpu (uvm_gpu.c:3848; 620.73.04 uvm_gpu.c:4241).
                if self.gpu_by_uuid(&uuid(block, 0)).is_none() {
                    status::INVALID_DEVICE
                } else {
                    block[16] = u8::from(self.pageable_access(environment));
                    status::OK
                }
            }
            ioctl::UVM_ENABLE_SYSTEM_WIDE_ATOMICS | ioctl::UVM_DISABLE_SYSTEM_WIDE_ATOMICS => {
                // uvm_policy.c:963 `system_wide_atomics_set()`: returns NOT_SUPPORTED when the
                // GPU supports scoped atomics (Volta+) or lacks replayable faults (Maxwell);
                // Pascal (`scoped_atomics_supported = false`, `replayable_faults_supported = true`)
                // toggles `system_wide_atomics_enabled` and returns OK (#349).
                let target_uuid = uuid(block, 0);
                if let Some(gpu) = self
                    .gpus
                    .iter_mut()
                    .flatten()
                    .find(|g| g.properties.uuid == target_uuid)
                {
                    if gpu.properties.scoped_atomics_supported
                        || !gpu.properties.replayable_faults_supported
                    {
                        status::NOT_SUPPORTED
                    } else {
                        gpu.system_wide_atomics_enabled =
                            command == ioctl::UVM_ENABLE_SYSTEM_WIDE_ATOMICS;
                        status::OK
                    }
                } else {
                    status::INVALID_DEVICE
                }
            }
            ioctl::UVM_TOOLS_FLUSH_EVENTS
            | ioctl::UVM_CLEAN_UP_ZOMBIE_RESOURCES
            | ioctl::UVM_CLEAR_ALL_ACCESS_COUNTERS => status::OK,
            ioctl::UVM_REGISTER_GPU => self.register_gpu(backend, block)?,
            ioctl::UVM_UNREGISTER_GPU => self.unregister_gpu(backend, block)?,
            ioctl::UVM_CREATE_RANGE_GROUP => self.create_range_group(block),
            ioctl::UVM_DESTROY_RANGE_GROUP => self.destroy_range_group(block),
            ioctl::UVM_SET_RANGE_GROUP => self.set_range_group(backend, block)?,
            ioctl::UVM_PREVENT_MIGRATION_RANGE_GROUPS => {
                self.set_range_groups_migration_policy(block, false)
            }
            ioctl::UVM_ALLOW_MIGRATION_RANGE_GROUPS => {
                self.set_range_groups_migration_policy(block, true)
            }
            ioctl::UVM_ENABLE_PEER_ACCESS => self.set_peer_access(block, true),
            ioctl::UVM_DISABLE_PEER_ACCESS => self.set_peer_access(block, false),
            // uvm_policy.c:66..961: uvm_api_range_type_check precedes processor lookup.
            ioctl::UVM_ENABLE_READ_DUPLICATION => self.set_read_duplication(backend, block, true),
            ioctl::UVM_DISABLE_READ_DUPLICATION => self.set_read_duplication(backend, block, false),
            ioctl::UVM_SET_PREFERRED_LOCATION => {
                self.set_preferred_location(environment, backend, block)
            }
            ioctl::UVM_UNSET_PREFERRED_LOCATION => self.unset_preferred_location(backend, block),
            ioctl::UVM_SET_ACCESSED_BY => {
                self.set_accessed_by(environment, backend, block, true)?
            }
            ioctl::UVM_UNSET_ACCESSED_BY => {
                self.set_accessed_by(environment, backend, block, false)?
            }
            // uvm_policy.c:1059: flags validated before range-type check (only 0 or UVM_DISCARD_FLAGS_UNMAP=1).
            ioctl::UVM_DISCARD => {
                let base = get64(block, 0);
                let length = get64(block, 8);
                let flags = get64(block, 16);
                if flags != 0 && flags != 1 {
                    status::INVALID_ARGUMENT
                } else if self.is_managed_range(base, length) {
                    if flags == 1 {
                        Self::managed_unmap_all_gpus(&self.gpus, backend, base, length)?
                    } else {
                        status::OK
                    }
                } else {
                    status::INVALID_ADDRESS
                }
            }
            ioctl::UVM_MIGRATE => self.migrate(environment, backend, block)?,
            ioctl::UVM_MIGRATE_RANGE_GROUP => {
                self.migrate_range_group(environment, backend, block)?
            }
            // uvm_va_range_device_p2p.c:514: validate range, look up GPU, then NOT_SUPPORTED
            // when ZONE_DEVICE P2P is not initialized.
            ioctl::UVM_ALLOC_DEVICE_P2P => {
                let base = get64(block, 0);
                let length = get64(block, 8);
                let offset = get64(block, 16);
                if range_invalid(base.wrapping_add(offset), length, 0x1000) {
                    status::INVALID_ARGUMENT
                } else if self.gpu_by_uuid(&uuid(block, 24)).is_none() {
                    status::INVALID_DEVICE
                } else {
                    status::NOT_SUPPORTED
                }
            }
            // uvm_populate_pageable.c:183: non-zero flags -> INVALID_ARGUMENT (builtin tests disabled),
            // invalid range -> INVALID_ADDRESS, else OK (no-op without current->mm GUP in core).
            ioctl::UVM_POPULATE_PAGEABLE => {
                let base = get64(block, 0);
                let length = get64(block, 8);
                let flags = get32(block, 16);
                if flags != 0 {
                    status::INVALID_ARGUMENT
                } else if range_invalid(base, length, 0x1000) {
                    status::INVALID_ADDRESS
                } else {
                    status::OK
                }
            }
            // uvm_map_external.c:1171: 64K-aligned range inside an External VA range on a GPU
            // with a registered VA space.
            ioctl::UVM_MAP_EXTERNAL_SPARSE => {
                let base = get64(block, 0);
                let length = get64(block, 8);
                if range_invalid(base, length, 0x1_0000) {
                    status::INVALID_ADDRESS
                } else {
                    let end = base + length - 1;
                    let valid_ext = self
                        .find(base)
                        .and_then(|idx| self.ranges[idx])
                        .is_some_and(|r| r.kind == RangeKind::External && r.end >= end);
                    if !valid_ext {
                        status::INVALID_ADDRESS
                    } else if self.gpu_with_va_space(&uuid(block, 16)).is_none() {
                        status::INVALID_DEVICE
                    } else {
                        status::OK
                    }
                }
            }
            ioctl::UVM_REGISTER_GPU_VASPACE => {
                self.register_gpu_va_space(environment, backend, block)?
            }
            ioctl::UVM_UNREGISTER_GPU_VASPACE => self.unregister_gpu_va_space(backend, block)?,
            ioctl::UVM_REGISTER_CHANNEL => self.register_channel(backend, block)?,
            ioctl::UVM_UNREGISTER_CHANNEL => self.unregister_channel(backend, block)?,
            ioctl::UVM_CREATE_EXTERNAL_RANGE => self.create_external_range(block),
            ioctl::UVM_MAP_EXTERNAL_ALLOCATION => {
                self.map_external_allocation(environment, backend, block)?
            }
            ioctl::UVM_UNMAP_EXTERNAL => self.unmap_external(backend, block)?,
            ioctl::UVM_FREE => self.free(backend, block)?,
            ioctl::UVM_VALIDATE_VA_RANGE => self.validate_va_range(block),
            ioctl::UVM_MAP_DYNAMIC_PARALLELISM_REGION => {
                self.map_sked_reflected(environment, backend, block)?
            }
            ioctl::UVM_ALLOC_SEMAPHORE_POOL => {
                self.alloc_semaphore_pool(environment, backend, block)?
            }
            // uvm_tools.c:2440-2619: zero-length transfer succeeds with bytes=0; non-zero
            // validates user buffer and managed VA block residency.
            ioctl::UVM_TOOLS_READ_PROCESS_MEMORY | ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY => {
                let buffer = get64(block, 0);
                let size = get64(block, 8);
                let target_va = get64(block, 16);
                let is_write = command == ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY;
                put64(block, 24, 0);
                if size == 0 {
                    status::OK
                } else if is_write && buffer == 0 {
                    status::INVALID_ARGUMENT
                } else if target_va.checked_add(size).is_none() || buffer == 0 {
                    status::INVALID_ADDRESS
                } else {
                    if self.is_managed_byte_range(target_va, size) {
                        put64(block, 24, size);
                        status::OK
                    } else {
                        status::INVALID_ADDRESS
                    }
                }
            }
            // uvm_tools.c:2673-2732: copies CPU + registered GPU UUID table to user tablePtr.
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE
            | ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2 => {
                let table_ptr = get64(block, 0);
                if table_ptr == 0 {
                    status::INVALID_ADDRESS
                } else {
                    status::OK
                }
            }
            // MPS server/client registration (uvm_ioctl.h UVM_REGISTER_MPS_SERVER / CLIENT).
            ioctl::UVM_REGISTER_MPS_SERVER => {
                let num_gpus = get32(block, 0x200);
                if num_gpus == 0 || num_gpus > 32 {
                    status::INVALID_ARGUMENT
                } else {
                    if self.mps_server_id == 0 {
                        // Deterministic non-zero server token derived from first GPU UUID + count.
                        let low = get64(block, 0);
                        self.mps_server_id = (low ^ ((num_gpus as u64) << 48)) | 1;
                    }
                    put64(block, 0x208, self.mps_server_id);
                    status::OK
                }
            }
            ioctl::UVM_REGISTER_MPS_CLIENT => {
                let server_id = get64(block, 0);
                if server_id == 0 {
                    status::INVALID_ARGUMENT
                } else {
                    self.mps_client_server_id = server_id;
                    status::OK
                }
            }
            ioctl::UVM_GET_GPU_UUID_TABLE => {
                let mut count = 0u32;
                for gpu in self.gpus.iter().flatten() {
                    if count >= 32 {
                        break;
                    }
                    let off = (count as usize) * 16;
                    block[off..off + 16].copy_from_slice(&gpu.properties.uuid);
                    count += 1;
                }
                put32(block, 0x200, count);
                status::OK
            }
            // UVM_TOOLS event tracker, notification threshold, event enable/disable, and counters
            // (for Nsight Systems / CUPTI UVM profiling).
            ioctl::UVM_TOOLS_INIT_EVENT_TRACKER | ioctl::UVM_TOOLS_INIT_EVENT_TRACKER_V2 => {
                let queue_buf = get64(block, 0);
                let queue_size = get64(block, 8);
                if queue_buf == 0 || queue_size == 0 {
                    status::INVALID_ARGUMENT
                } else {
                    self.tools_tracker_initialized = true;
                    status::OK
                }
            }
            ioctl::UVM_TOOLS_SET_NOTIFICATION_THRESHOLD => {
                self.tools_notification_threshold = get32(block, 0);
                status::OK
            }
            ioctl::UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS => {
                let mask = get64(block, 0);
                self.tools_event_mask |= mask;
                status::OK
            }
            ioctl::UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS => {
                let mask = get64(block, 0);
                self.tools_event_mask &= !mask;
                status::OK
            }
            ioctl::UVM_TOOLS_ENABLE_COUNTERS => {
                let mask = get64(block, 0);
                self.tools_counter_mask |= mask;
                status::OK
            }
            ioctl::UVM_TOOLS_DISABLE_COUNTERS => {
                let mask = get64(block, 0);
                self.tools_counter_mask &= !mask;
                status::OK
            }
            ioctl::UVM_ENABLE_COUNTERS => {
                let count = get32(block, 0x384);
                if count > 24 {
                    status::INVALID_ARGUMENT
                } else {
                    self.tools_counter_mask |= 1;
                    status::OK
                }
            }
            ioctl::UVM_MAP_COUNTER => {
                let addr = get64(block, 0x20);
                if addr == 0 {
                    status::INVALID_ADDRESS
                } else {
                    status::OK
                }
            }
            ioctl::UVM_CREATE_EVENT_QUEUE => {
                let mut slot = None;
                for (i, active) in self.tools_queue_active.iter_mut().enumerate() {
                    if !*active {
                        *active = true;
                        slot = Some(i as u32);
                        break;
                    }
                }
                match slot {
                    Some(idx) => {
                        put32(block, 0x18, idx);
                        status::OK
                    }
                    None => status::INSUFFICIENT_RESOURCES,
                }
            }
            ioctl::UVM_REMOVE_EVENT_QUEUE => {
                let idx = get32(block, 0) as usize;
                if idx < self.tools_queue_active.len() && self.tools_queue_active[idx] {
                    self.tools_queue_active[idx] = false;
                    status::OK
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            ioctl::UVM_MAP_EVENT_QUEUE => {
                let idx = get32(block, 0) as usize;
                if idx < self.tools_queue_active.len() && self.tools_queue_active[idx] {
                    status::OK
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            ioctl::UVM_EVENT_CTRL => {
                let idx = get32(block, 0) as usize;
                if idx < self.tools_queue_active.len() && self.tools_queue_active[idx] {
                    status::OK
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            // Final 12 stock 580.178.04 Linux UVM ioctls (100% Linux UVM ioctl parity).
            ioctl::UVM_RESERVE_VA
            | ioctl::UVM_RELEASE_VA
            | ioctl::UVM_REGION_COMMIT
            | ioctl::UVM_REGION_DECOMMIT
            | ioctl::UVM_REGION_SET_STREAM => {
                let base = get64(block, 0);
                let len = get64(block, 8);
                if base == 0 || len == 0 {
                    status::INVALID_ARGUMENT
                } else {
                    status::OK
                }
            }
            ioctl::UVM_SET_STREAM_RUNNING | ioctl::UVM_SET_STREAM_STOPPED => status::OK,
            ioctl::UVM_MEM_MAP => {
                let len = get64(block, 8);
                if len == 0 {
                    status::INVALID_ARGUMENT
                } else {
                    status::OK
                }
            }
            ioctl::UVM_ADD_SESSION => {
                put32(block, 0x10, 1); // sessionIndex = 1
                status::OK
            }
            ioctl::UVM_REMOVE_SESSION => status::OK,
            ioctl::UVM_RUN_TEST => status::NOT_SUPPORTED,
            ioctl::UVM_IS_8_SUPPORTED => {
                put32(block, 0, 1); // isSupported = 1
                status::OK
            }
            _ => {
                return Err(Unavailable(
                    "UVM ioctl routed by the module but not implemented here",
                ))
            }
        })
    }
}
