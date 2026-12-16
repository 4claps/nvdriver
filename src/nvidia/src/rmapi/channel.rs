//! Channel objects of the RM API (slice 6): the time-slice group `KEPLER_CHANNEL_GROUP_A`
//! (0xa06c), the context share `FERMI_CONTEXT_SHARE_A` (0x9067), the GPFIFO channel
//! `VOLTA_CHANNEL_GPFIFO_A` (0xc36f) and the engine objects `VOLTA_COMPUTE_A` (0xc3c0) and
//! `VOLTA_DMA_COPY_A` (0xc3b5), with the controls the CUDA workload issues on them.
//!
//! This module is the CPU side: parameter validation in the original's order, identifier
//! allocation, the object relations, and the values that go to the GPU. Every hardware
//! effect is a method of [`Engine`]; no register and no GPU memory is touched here.
//!
//! Requirements, capture decode and evidence per rule:
//! `analysis/closed-driver-580/rmapi-channel-slice-requirements.md`; what is implemented and
//! at which evidence level: `rmapi-implementation-notes.md` section 11.
//!
//! | class or command | original |
//! |---|---|
//! | 0xa06c | `_nv039884rm` `kchangrpapiConstruct_IMPL`, `kchangrpInit_IMPL` |
//! | 0x9067 | `_nv040060rm` `kctxshareapiConstruct_IMPL`, `_nv040055rm` `kctxshareInitCommon_IMPL` |
//! | 0xc36f | `_nv039920rm` `kchannelConstruct_IMPL`; physical side `_nv039910rm`, `_nv019338rm`, `_nv019368rm` |
//! | 0xc3c0, 0xc3b5 | `_nv019323rm` `chandesConstruct_IMPL`, then `_nv041197rm` / `_nv039843rm` |
//! | 0xa06c0101 | `_nv039890rm` `kchangrpapiCtrlCmdGpFifoSchedule_IMPL` -> 0xa06c0201 `_nv039891rm` |
//! | 0xa06c0103 | `_nv039899rm` -> 0xa06c0202 `_nv039893rm` |
//! | 0xa06c0105 | `_nv039895rm` |
//! | 0x80170d | `_nv022183rm` `deviceCtrlCmdFifoGetChannelList_IMPL` |
//! | 0x906f0101 | `_nv039929rm` `kchannelCtrlCmdGetClassEngineid_IMPL` |
//! | 0xc36f0108 | `_nv039941rm`, notifier write `_nv040028rm` `kchannelUpdateNotifierMem_IMPL` |
//! | 0x20801218 | `_nv058163rm` `subdeviceCtrlCmdKGrGetCtxBufferSize_IMPL` |
//!
//! Storage is fixed-size; a full table answers INSUFFICIENT_RESOURCES where the original
//! would allocate.
use crate::fifo::{self, RamfcParameters, RamfcServices};
use crate::mmu::ramin::Aperture;
use crate::rmapi::channel_image::{self as image, Op, PdbWords};
use crate::rmapi::memory::{self, Backing, OsMemory, OsToken};
use crate::rmapi::slab::{DefaultAlloc, DynVec, RmAlloc, Slab};
use crate::rmapi::status;
use crate::rmapi::vaspace::VaSpace;
use core::sync::atomic::{AtomicU32, Ordering};
use nv_rs_abi::NvStatus;

pub const CLASS_GROUP: u32 = 0xa06c;
pub const CLASS_SHARE: u32 = 0x9067;
pub const CLASS_CHANNEL: u32 = 0xc36f;
pub const CLASS_CHANNEL_MAXWELL: u32 = 0xb06f;
pub const CLASS_CHANNEL_PASCAL: u32 = 0xc06f;
pub const CLASS_COMPUTE: u32 = 0xc3c0;
pub const CLASS_COMPUTE_MAXWELL_A: u32 = 0xb0c0;
pub const CLASS_COMPUTE_MAXWELL_B: u32 = 0xb1c0;
pub const CLASS_COMPUTE_PASCAL_A: u32 = 0xc0c0;
pub const CLASS_COMPUTE_PASCAL_B: u32 = 0xc1c0;
pub const CLASS_COPY: u32 = 0xc3b5;
pub const CLASS_COPY_MAXWELL: u32 = 0xb0b5;
pub const CLASS_COPY_PASCAL_A: u32 = 0xc0b5;
pub const CLASS_COPY_PASCAL_B: u32 = 0xc1b5;
pub const CLASS_FAULT_BUFFER_MAXWELL: u32 = 0xb069;
pub const CLASS_3D_VOLTA: u32 = 0xc397;
pub const CLASS_TWOD: u32 = 0x902d;
pub const CLASS_NVDEC_GM107: u32 = 0xa0b0;
pub const CLASS_NVENC_GM107: u32 = 0xc0b7;
pub const CLASS_NVDEC_GP104: u32 = 0xc2b0;
pub const CLASS_NVDEC: u32 = 0xc3b0;
pub const CLASS_NVENC_GP104: u32 = 0xc2b7;
pub const CLASS_NVENC: u32 = 0xc3b7;

#[inline]
pub const fn is_compute_class(class: u32) -> bool {
    matches!(
        class,
        CLASS_COMPUTE
            | CLASS_COMPUTE_MAXWELL_A
            | CLASS_COMPUTE_MAXWELL_B
            | CLASS_COMPUTE_PASCAL_A
            | CLASS_COMPUTE_PASCAL_B
    )
}

/// Compute classes from Pascal (`0xc0c0`/`0xc1c0`) through Blackwell (`0xc3c0..=0xcfc0`):
/// the MMU-v2 compute classes stock 580.196.07 `_nv041217rm` (`kgrobjSetComputeMmio`) ->
/// `_nv041180rm` (`kgrobjGetClassType == 3`) gives a DMA-mappable 4 KiB `SMSKED_MESSAGE`
/// MMIO page. Maxwell (`0xb0c0`/`0xb1c0`) stays excluded until `LiveEngine` supports
/// MMU-v1 VRAM mappings (`map_space_vram_with_flags`).
#[inline]
pub const fn is_compute_mmio_class(class: u32) -> bool {
    matches!(class, CLASS_COMPUTE_PASCAL_A | CLASS_COMPUTE_PASCAL_B)
        || (class & 0xff == 0xc0 && class >= 0xc3c0 && class <= 0xcfc0)
}

#[inline]
pub const fn is_gr_class(class: u32) -> bool {
    is_compute_class(class) || class == CLASS_3D_VOLTA || class == CLASS_TWOD
}

#[inline]
pub const fn is_copy_class(class: u32) -> bool {
    matches!(
        class,
        CLASS_COPY | CLASS_COPY_MAXWELL | CLASS_COPY_PASCAL_A | CLASS_COPY_PASCAL_B
    )
}
/// Internal classes the constructors allocate themselves: the two graphics context
/// objects of a group and the physical channel (`PHYSICAL_CHANNEL_GPFIFO`).
pub const CLASS_GROUP_CONTEXT: u32 = 0x93;
pub const CLASS_GRAPHICS_CONTEXT: u32 = 0x90;
pub const CLASS_PHYSICAL_CHANNEL: u32 = 0xc572;

pub const CMD_SCHEDULE: u32 = 0xa06c_0101;
pub const CMD_SET_TIMESLICE: u32 = 0xa06c_0103;
pub const CMD_PREEMPT: u32 = 0xa06c_0105;
pub const CMD_CHANNEL_LIST: u32 = 0x80_170d;
pub const CMD_CLASS_ENGINE_ID: u32 = 0x906f_0101;
pub const CMD_CHANNEL_SCHEDULE: u32 = 0xa06f_0103;
pub const CMD_CHANNEL_BIND: u32 = 0xa06f_0104;
pub const CMD_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;
pub const CMD_SET_WORK_SUBMIT_TOKEN_NOTIF: u32 = 0xc36f_010a;
pub const CMD_CTX_BUFFER_SIZE: u32 = 0x2080_1218;
pub const CMD_PROMOTE_CTX: u32 = 0x2080_012b;
pub const CMD_EVICT_CTX: u32 = 0x2080_012c;

/// `NV2080_CTRL_GPU_PROMOTE_CONTEXT_MAX_ENTRIES`.
pub const PROMOTE_MAX_ENTRIES: usize = 16;

/// One entry of `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS::promoteEntry` (32 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromoteEntry {
    pub gpu_phys_addr: u64,
    pub gpu_virt_addr: u64,
    pub size: u64,
    pub phys_attr: u32,
    pub buffer_id: u16,
    pub initialize: bool,
    pub nonmapped: bool,
}

pub const GROUP_PARAMS: usize = 20;
pub const SHARE_PARAMS: usize = 12;
pub const CHANNEL_PARAMS: usize = 368;

/// `NV0080_CTRL_FIFO_GET_CHANNELLIST_INVALID_CHANNEL`.
pub const INVALID_CHANNEL: u32 = 0xffff_ffff;
/// `NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_*`.
pub const SHARE_SYNC: u32 = 0;
pub const SHARE_ASYNC: u32 = 1;
pub const SHARE_SPECIFIED: u32 = 2;
pub const SHARE_ASYNC_PREFER_LOWER: u32 = 3;
/// Subcontexts of a GV100 group outside legacy mode (`kfifoGetMaxSubcontext_GV100`; the
/// captured ASYNC allocation returned 0x3f) and in legacy mode.
pub const MAX_SUBCONTEXTS: u32 = 64;
pub const LEGACY_SUBCONTEXTS: u32 = 2;
/// `kfifoGetMaxChannelGroupSize_GV100` = `NV_RAMRL_ENTRY_TSG_LENGTH_MAX`.
pub const MAX_GROUP_CHANNELS: usize = 128;
/// `kfifoGetNumRunqueues` of a GV100: one fault method buffer each per group.
pub const RUNQUEUES: usize = 2;
/// `kfifoChannelGroupGetDefaultTimeslice_GV100`: timeout 128 << scale 3, in microseconds.
pub const DEFAULT_TIMESLICE_US: u64 = 128 << 3;
/// TSG header fields of the default timeslice (word 0 = 0x80030001 with one channel).
pub const DEFAULT_TIMESLICE_TIMEOUT: u8 = 0x80;
pub const DEFAULT_TIMESLICE_SCALE: u8 = 3;
/// Granularity of the channel-id owner isolation: `RM_PAGE_SIZE / userdSize` = 4096 / 512.
pub const CHID_BLOCK: u32 = 8;
/// NV2080 engine types (`NV2080_ENGINE_TYPE_*`).
pub const ENGINE_GR0: u32 = 1;
pub const ENGINE_GR7: u32 = 8;
pub const ENGINE_COPY0: u32 = 9;
pub const ENGINE_NVDEC0: u32 = 0x13;
pub const ENGINE_NVENC0: u32 = 0x1b;
/// Engine descriptors (`MKENGDESC(class id, instance)`).
pub const ENGDESC_GR0: u32 = 0xd334_df00;
pub const ENGDESC_COPY: u32 = 0x793c_eb00;
pub const ENGDESC_NVDEC: u32 = 0x8f99_e100;
pub const ENGDESC_NVENC: u32 = 0xe97b_6c00;
/// `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN`: the default of
/// `KernelChannel+0x38c`.
pub const NOTIFY_WORK_SUBMIT_TOKEN: u32 = 1;
/// Bytes of one `NvNotification`.
pub const NOTIFICATION_BYTES: u64 = 16;

pub const GROUPS: usize = 128;
pub const SHARES: usize = 256;
pub const CHANNELS: usize = 640;
pub const OBJECTS: usize = 1536;
/// Context buffers one `gr_context_buffers` call can describe.
pub const CONTEXT_BUFFERS: usize = 16;

const CHANNEL_FLAG_TYPE: u32 = 3;
const CHANNEL_FLAG_RUNQUEUE_SHIFT: u32 = 4;
const CHANNEL_FLAG_3B0: u32 = 1 << 6;
const CHANNEL_FLAG_ACQUIRE_TIMEOUT: u32 = 1 << 27;
const CHANNEL_FLAG_THREAD_SHIFT: u32 = 28;

/// Channel and group ids the kernel side of the driver holds on a GPU (RM's own channels
/// and UVM's). They are owned by the HOST_KERNEL isolation id, so no client can get an id
/// in one of their blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelIds {
    /// Bit b: the ids `8 b ..= 8 b + 7` belong to kernel channels (b < 64).
    pub channel_blocks: u64,
    /// Bit g: group id g is in use by a kernel group (g < 64).
    pub groups: u64,
    /// Number of channel ids of the GPU (BAR0 0x2008; 0x1000 on a V100).
    pub channels: u32,
}

/// Whether a freed 4 KiB internal block may go on the provider's reuse list. The
/// top-down arena handed out only aligned blocks at or above its cursor `arena_low`; a
/// block that is already on the list `free` would be handed to two owners.
pub fn reusable_block(addr: u64, arena_low: u64, free: &[u64]) -> bool {
    addr != 0 && addr.is_multiple_of(0x1000) && addr >= arena_low && !free.contains(&addr)
}

/// An instance block the provider allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instance {
    /// Physical address (4 KiB aligned, below 2^40).
    pub address: u64,
    pub aperture: Aperture,
}

/// RAMFC inputs that are state of the GPU object, not of the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamfcPolicy {
    /// Physical channel +0x3f9: RAMFC CONFIG (0xf4) bit 8. Set on the three traced kernel
    /// channels; its value for a client channel is not established.
    pub flag_3f9: bool,
    /// `*(GPU+9000)+0x84c`: the value 2 adds CONFIG bit 5.
    pub engine_mode_84c: Option<u32>,
    /// GPU+0xcb0: subdevice instance, selects the RAMFC SUBDEVICE mask bit.
    pub subdevice: u8,
}

/// What the graphics side is asked for when a 0xc3c0 object is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrObject {
    pub group: u32,
    pub channel: u32,
    pub veid: u32,
    pub instance: Instance,
    /// The channel's address space is externally owned (UVM maps and promotes the context
    /// buffers at `UVM_REGISTER_CHANNEL`).
    pub external_space: bool,
    /// No other 0xc3c0 object exists in the group.
    pub first_in_group: bool,
}

/// One phase of the channel construction during which the instance block is mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// `_nv019335rm`: address limit, page directory, subcontext table.
    Directory,
    /// `_nv028300rm`: the RAMFC.
    Ramfc,
    /// `_nv027749rm`: the USERD address words.
    Userd,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextBuffer {
    pub size: u64,
    pub alignment: u64,
}

/// Every hardware effect of the channel classes. A real implementation sits on the
/// bring-up levels of the kernel adapter (level 4 = BAR2 mapped, level 6 = FIFO host
/// loaded, the BAR1 level, and FECS, which does not exist yet); [`NoEngine`] is what the
/// kernel node has today. Values are passed encoded wherever a verified encoder exists
/// (`fifo.rs`), so an implementation only performs the accesses.
///
/// Unless a method says otherwise a failure status is returned to the client as it is.
pub trait Engine {
    /// Whether the FIFO side of `gpu` exists at all. `false` makes every channel-class
    /// constructor answer NOT_SUPPORTED after its parameter checks, before any state is
    /// made. Precondition for `true`: level 6 (KernelFifo and OBJFIFO loaded: CHID
    /// manager, engine table, runlist buffers, scheduling enabled).
    fn present(&self, gpu: u32) -> bool;

    /// The ids of the kernel channels and groups alive on the GPU
    /// (`kfifoChidMgrAllocChid_IMPL` isolation domain HOST_KERNEL; group bitmap
    /// `pChidMgr->channelGrpMgr.pHwIdInUse`). No hardware access. Level 6.
    fn kernel_ids(&mut self, gpu: u32) -> KernelIds;

    /// Runlist of an engine given by its NV2080 type: column 3 of the engine table
    /// (`kfifoEngineInfoXlate_GV100` `_nv040256rm`; `mmu/engine_discovery.rs`, built from
    /// the PTOP registers). `None` when the table has no such engine. Level 6.
    fn engine_runlist(&mut self, gpu: u32, engine: u32) -> Option<u32>;

    /// GPU-object inputs of the RAMFC image (`_nv027965rm`, `_nv027989rm`,
    /// `_nv028020rm`). No hardware access.
    fn ramfc_policy(&mut self, gpu: u32) -> RamfcPolicy;

    /// `tmrGetCurrentTime` for a notification record: R 0x9410 (high word), R 0x9400 (low
    /// word), R 0x9410 again (the high word must not have changed). Returns the two words
    /// in the order the record stores them: `[high, low]`. Level 6 (the timer is running
    /// after the first-open spine).
    fn timestamp(&mut self, gpu: u32) -> [u32; 2];

    /// The dummy page of the zombie-subcontext workaround (`kfifoGetDummyPageMemDesc`,
    /// KernelFifo+0x470; one zeroed 4 KiB page of video memory made by KernelFifo
    /// PostLoad `_nv040427rm`): its physical address. Subcontext 0 of a channel in a
    /// subcontext-mode group points there while no context share holds VEID 0. Level 6.
    fn dummy_page(&mut self, gpu: u32) -> Option<u64>;

    /// `kchangrpAllocFaultMethodBuffers_GV100` + `kchangrpMapFaultMethodBuffers_GV100`:
    /// one zeroed system-memory buffer of `gpuGetCeFaultMethodBufferSize` bytes per
    /// runqueue, mapped CPU-invisible into BAR2 (`kbusMapCpuInvisibleBar2Aperture`: BAR2
    /// page-table writes). Returns the BAR2 virtual addresses; they become RAMFC words
    /// 0x220/0x224 of the group's channels (0x2041000 and 0x2049000 for the traced kernel
    /// groups). Level 4.
    fn method_buffers_alloc(&mut self, gpu: u32, group: u32) -> Result<[u64; RUNQUEUES], NvStatus>;

    /// Unmaps and frees what `method_buffers_alloc` made (`kchangrpDestroy`). Level 4.
    fn method_buffers_free(&mut self, gpu: u32, group: u32);

    /// After `method_buffers_free`: no channel can reach these buffers any more, so the
    /// provider may hand them out again. Not called while a retired channel of the
    /// GPU may still be on an in-flight runlist.
    fn method_buffers_reuse(&mut self, _gpu: u32, _buffers: [u64; RUNQUEUES]) {}

    /// `kchannelAllocMem` / `_kchannelAllocOrDescribeInstMem`: one instance block
    /// (`kfifoGetInstMemInfo`, 4 KiB) from the internal heap (top-down), video memory, and
    /// its 4 KiB zeroed through a BAR2 mapping (map with flag 0x800, fill, unmap). No
    /// register. Level 4, plus the internal heap.
    fn instance_alloc(&mut self, gpu: u32, channel: u32) -> Result<Instance, NvStatus>;

    /// Returns the instance block to its heap. Called after `unbind`.
    fn instance_free(&mut self, gpu: u32, channel: u32, instance: Instance);

    /// Called once a channel has finished retirement and cleared its page-directory root
    /// references, even when its instance block remains pinned by UVM.
    fn channel_retired(&mut self, _gpu: u32) {}

    /// Maps the instance block for one phase of the channel construction
    /// (`_nv043739rm`, a BAR2 CPU mapping) and [`Engine::instance_end`] unmaps it:
    /// the page-directory words (`_nv019335rm`; preceded by a read of BAR0 0x15f8), the
    /// RAMFC (`_nv028300rm`), or the USERD words (`_nv027749rm`). Level 4.
    fn instance_begin(&mut self, gpu: u32, instance: Instance, phase: Phase) -> NvStatus;

    /// End of a phase: the BAR2 unmap (and the flush the original ends the phase with).
    fn instance_end(&mut self, gpu: u32, instance: Instance, phase: Phase);

    /// Zeroes `bytes` bytes at `offset` of the mapped instance block (the first 0x200
    /// bytes before the RAMFC slots, `_nv028300rm`). Level 4.
    fn instance_zero(&mut self, gpu: u32, instance: Instance, offset: u32, bytes: u32) -> NvStatus;

    /// 32-bit little-endian stores `(byte offset, value)` into the mapped instance
    /// block, in this order. Level 4.
    fn instance_write(&mut self, gpu: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus;

    /// One 64-bit store into the mapped instance block (the address limit at 0x208).
    fn instance_write64(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus;

    /// The flush at the end of each `kgmmuInstBlkInit_IMPL` (`kbusFlush` of the instance
    /// block's aperture): once after the base directory words and once after each of the
    /// 64 subcontext entries. Level 4.
    fn instance_flush(&mut self, gpu: u32, instance: Instance);

    /// Read-modify-write of one word of the mapped instance block: `(word & !clear) |
    /// set`. Used for the VEID field of RAMFC word 0x218 (`_nv028017rm`), which lies
    /// beyond the range the RAMFC phase zeroes. Level 4.
    fn instance_modify(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus;

    /// A page containing eight CHIDs may still be mapped by another RM owner.
    fn userd_block_available(&self, _gpu: u32, _block: u32, _owner: u64) -> bool {
        true
    }

    /// The reserved VRAM pool and the slot's framebuffer address, if backed.
    fn pascal_userd_slot(&self, _gpu: u32, _channel: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        Ok(None)
    }

    /// Scrub every slot before a free USERD page can be assigned to a new owner.
    fn clear_pascal_userd_block(&mut self, _gpu: u32, _userd: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// `kfifoSetupUserD_GM107` `_nv040419rm`: `memmgrMemSet(userd, 0, 0x200)` on the
    /// channel's USERD inside the client's video memory, at framebuffer physical address
    /// `address`. The original takes transfer type PROCESSOR (`_nv044036rm` ->
    /// `_nv044035rm`): a temporary BAR2 CPU mapping of the USERD page (`_nv043739rm`: PTE
    /// write and BAR2 TLB invalidate), 512 zero bytes, unmap; not BAR1, PRAMIN or a copy
    /// engine (REA notes Q3.2). Never skipped for framebuffer USERD on a GV100. Level 4.
    fn userd_clear(&mut self, gpu: u32, address: u64, bytes: u32) -> NvStatus;

    /// `kfifoChannelBind` slot OBJFIFO+0x360 (`_nv027684rm`): W `0x800000 + 8 * channel`
    /// = `word` (`fifo::ccsr_binding`: `0x80000000 | target << 28 | instance >> 12`).
    /// Level 6.
    fn bind(&mut self, gpu: u32, channel: u32, word: u32) -> NvStatus;

    /// `_nv027689rm` -> KernelFifo+0x2d0 `_nv040207rm`: R `0x800004 + 8 * channel`,
    /// W the value `| 0x400` (`fifo::ccsr_enable_command(raw, true)`), then the status
    /// read of OBJFIFO+0x390 `_nv027717rm` (R the same register). The disable count of the
    /// physical channel is kept by the caller: this is only called when it is zero.
    /// Level 6.
    fn enable(&mut self, gpu: u32, channel: u32) -> NvStatus;

    /// `_nv027688rm` -> KernelFifo+0x2c8 `_nv040204rm`: R `0x800004 + 8 * channel`,
    /// W the value `| 0x800`. Every call writes, also for a channel that is already
    /// disabled. Level 6.
    fn disable(&mut self, gpu: u32, channel: u32) -> NvStatus;

    /// `chandesIsolateOnDestruct` `_nv019330rm` of a 0xc3b5 object that is being freed:
    /// the idle-channels wait on its channel (`_nv019352rm` -> `_nv000782rm`, timeout
    /// `GPU+0x1e18` seconds). The body of `_nv000782rm` was not read, so the accesses of
    /// the wait are not known; a 0xc3c0 object has no such step. Level 6.
    fn channel_idle(&mut self, gpu: u32, channel: u32);

    /// OBJFIFO+0x368 `_nv027719rm`: W `0x800000 + 8 * channel` = 0. Level 6.
    fn unbind(&mut self, gpu: u32, channel: u32) -> NvStatus;

    /// R `0x800004 + 8 * channel`: the channel's status word. The original reads it as
    /// the "loaded" test before a stop (OBJFIFO+0x600 `_nv027687rm`, bit 23), as operation
    /// 2 of the teardown table (OBJFIFO+0x5e8 `_nv028206rm`), as the release check of
    /// `_nv028129rm` (OBJFIFO+0x390), and for each member around the sibling re-enable
    /// of a group stop (OBJFIFO+0x658 `_nv027700rm`). Level 6.
    fn channel_status(&mut self, gpu: u32, channel: u32) -> u32;

    /// The KernelBus flush at the exit of `_nv028267rm` (`_nv039553rm`): W 0x70000 = 1,
    /// R 0x70000 until bit 0 clears. Level 4.
    fn bus_flush(&mut self, gpu: u32);

    /// Operation 4 of the teardown table and the end of the enable path: the runlist
    /// owners' flush (`_nv028337rm`, `_nv027747rm`) and OBJFIFO slot +0x280. With no
    /// membership change pending the original only reads 0x2100. Level 6.
    fn runlist_flush(&mut self, gpu: u32);

    /// Starts the rebuild of `runlist`: the provider selects the buffer that is not the
    /// one last submitted (two 0x20000-byte buffers per runlist) and first writes the
    /// entries of its own kernel groups. Level 6.
    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus;

    /// Number of entries already emitted into `runlist` by `runlist_begin` (e.g. scrub CE and
    /// UVM paging entries) so capacity checks account for the full runlist image.
    fn runlist_prefix_entries(&self, _gpu: u32, _runlist: u32) -> usize {
        0
    }

    /// Maximum number of runlist entries fitting in one hardware runlist buffer of `gpu`
    /// (`0x2_0000 / 8 = 16_384` on Maxwell/Pascal 8-byte runlists; `0x2_0000 / 16 = 8_192`
    /// on GV100+ 16-byte runlists).
    fn runlist_max_entries(&self, _gpu: u32) -> usize {
        Table::<DefaultAlloc>::MAX_RUNLIST_ENTRIES
    }

    /// One 16-byte TSG header: `[TYPE | SCALE << 16 | TIMEOUT << 24, length, tsgid, 0]`
    /// (0x80030001 for the default timeslice and one channel). BAR2 write. Level 6.
    fn runlist_group(&mut self, gpu: u32, header: [u32; 4]) -> NvStatus;

    /// One 16-byte channel entry: `[USERD_LO | USERD_TARGET << 6 | INST_TARGET << 4 |
    /// RUNQUEUE << 1, USERD_HI, INST_LO | channel, INST_HI]`. BAR2 write. Level 6.
    fn runlist_channel(&mut self, gpu: u32, entry: [u32; 4]) -> NvStatus;

    /// The flush of the runlist's owner (`_nv028337rm`, `_nv027747rm`), ending in
    /// `_nv028203rm` under the lock at OBJFIFO+0x7e8: W 0x2270 = buffer address
    /// (`fifo::runlist_command`), W 0x2274 = `runlist << 20 | entry count`; no read and
    /// no wait follow. The transcript shows a TLB invalidate of the BAR2 page directory
    /// (0x100cb8, 0x100cec, 0x100cbc = 0x80000005 between reads of 0x100c80) in front of
    /// the entry writes: it belongs to the mapping of the runlist buffer, inside this
    /// flush, not to the channel's address space. The runlist event (0x2100 bit 30,
    /// R/W 0x2a00, `_nv028258rm`) is serviced by the stall interrupt path afterwards.
    /// Level 6 (`fifo/context.rs`).
    fn runlist_submit(&mut self, gpu: u32, runlist: u32) -> NvStatus;

    /// TSG header fields `(TIMESLICE_TIMEOUT, TIMESLICE_SCALE)` for a timeslice in
    /// microseconds. Only the default (1,024 us = 0x80, 3) is established; the encoding of
    /// another value has to come from the original (`kfifoChannelGroupSetTimesliceSched`,
    /// requirements open question 6). No hardware access.
    fn timeslice_fields(&mut self, gpu: u32, microseconds: u64) -> Result<(u8, u8), NvStatus>;

    /// Internal control 0xa06c0202 `_nv039893rm`: re-registers the group's timeslice with
    /// the owner of its runlist (`fifo/timeslice.rs`). Whether the original resubmits the
    /// runlist here is not established. `runlist` is `None` while the group has none.
    /// Level 6.
    fn set_timeslice(
        &mut self,
        gpu: u32,
        runlist: Option<u32>,
        group: u32,
        microseconds: u64,
    ) -> NvStatus;

    /// OBJFIFO+0x370 `_nv027712rm`. With `wait` false only the trigger of
    /// KernelFifo+0x278 `_nv040364rm`; with `wait` the GV100 wait `_nv028339rm` (PBDMA
    /// status 0x3080 + 4 i and engine status 0x2640 + 8 e of the group's runlist, then the
    /// fault-buffer quiesce reads 0x100e2c, 0x100e30, 0x100e2c; timeout status 0x65) and
    /// the KernelBus flush `_nv027712rm` ends with (W 0x70000 = 1, R 0x70000).
    /// W 0x2634 = `0x01000000 | group`; with `wait` the
    /// pending bit 20 is polled (`_nv028338rm`) with the engine and PBDMA status reads
    /// of fifo.md 3.8, for at most `timeout_us` microseconds when given. Level 6
    /// (`fifo/preempt.rs` has the runlist variant; the TSG wait is not reproduced yet).
    fn preempt_group(
        &mut self,
        gpu: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus;

    /// Waits for any earlier pending `runlist_submit` on `(gpu, runlist)` to finish parsing so
    /// channel teardown never unbinds a channel still referenced by an in-flight runlist image.
    fn runlist_wait(&mut self, _gpu: u32, _runlist: u32) -> NvStatus {
        status::OK
    }

    /// Bounded engine/PFIFO/MMU RC recovery invoked during channel teardown when `preempt_group`
    /// times out (for example, after an abnormal client exit / `SIGKILL` mid-GPU-work, `#1069`,
    /// `#994`), so a stalled user channel cannot leave `TSG_PREEMPT` (`0x2634` bit 20) or a
    /// GR/CE runlist wedged across subsequent allocations. `allow_shared_gr_reset` is `true` only
    /// when the triggering group is the sole bound/on-runlist occupant of shared GR0 (`runlist == 0`),
    /// preventing an uncoordinated GR0 reset from displacing other admitted graphics groups.
    /// Returns `true` only when recovery confirms the engine/runlist fault state cleared and
    /// preemption can be retried.
    fn rc_recover_preempt_timeout(
        &mut self,
        _gpu: u32,
        _runlist: u32,
        _allow_shared_gr_reset: bool,
    ) -> bool {
        false
    }

    /// Returns `true` while an asynchronous runtime GR0 reset is prepared, queued, or in flight
    /// for `gpu`. New GR0 group admissions are fenced off (`BUSY_RETRY`) until the reset finishes
    /// so a timed-out teardown reset can never disrupt a subsequently admitted GR0 group.
    fn gr_reset_in_flight(&self, _gpu: u32) -> bool {
        false
    }

    /// `kgrobjConstruct_IMPL` `_nv041197rm` below `chandesConstruct`, in its call order
    /// (`rmapi-channel-slice-rea-notes.md` Q1.1): `kgrobjSetComputeMmio`,
    /// `kgraphicsInitializeDeferredStaticData`, the global buffers and the group's context
    /// buffers (`kgraphicsAllocKgraphicsBuffers`, `kgrctxAllocCtxBuffers`: MAIN, PATCH, PM;
    /// `kgrctxMapCtxBuffers` maps nothing in an externally owned space), the object
    /// count, `kgrobjPromoteContext` (control 0x2080012b with PATCH and the two
    /// privileged access maps, initialise-only), and the physical object (internal class
    /// 0x91, `_nv031578rm`), which runs `_nv033633rm`: FECS and GPCCS started and the size
    /// methods 0x10, 0x16, 0x25, 0x1a if that was not done yet.
    ///
    /// The golden context is not created here for a channel in an externally owned
    /// space (notes Q1.0, read at instruction level): `_nv031578rm` reaches
    /// `_nv031604rm` only when the space is not externally owned. It is created by the
    /// first GR context that is initialised: RM's own watchdog channel on the original,
    /// else a golden-image channel RM makes at UVM's first bind (notes Q1.5 path C).
    /// With `external_space` the call needs no register access once the FECS sizes are
    /// known (path A); the first object on the GPU needs a running FECS (path A').
    ///
    /// Temporary BAR2 CPU mapping for a video-memory error notifier
    /// (`kbusMapCpuInvisibleBar2Aperture`).
    fn video_notify_begin(&mut self, _gpu: u32, _address: u64, _size: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn video_notify_write(
        &mut self,
        _gpu: u32,
        _address: u64,
        _offset: u64,
        _bytes: &[u8],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn video_notify_end(&mut self, _gpu: u32, _address: u64) {}

    /// `_nv019334rm` on a remaining sibling of a graphics-runlist group during teardown
    /// of another member: clears the sibling's GR engine context words (`0x210`/`0x214`
    /// and `0xac`) under a `0x2630`/preempt bracket.
    fn gr_clear_sibling(&mut self, _gpu: u32, _group: u32, _instance: Instance) {}

    /// Precondition: FECS and GPCCS running (does not exist yet; needs levels 7 to 9).
    /// Called when allocating a video engine object (`CLASS_NVDEC` / `CLASS_NVENC`) on a channel
    /// (`_nv028382rm` -> `_nv019334rm`): allocates and commits the 4 KiB Falcon engine context
    /// buffer into the channel's instance block (`0x210`/`0x214` and `0xac` bit 16).
    fn video_object_alloc(
        &mut self,
        _gpu: u32,
        _channel: u32,
        _runlist: u32,
        _instance: Instance,
        _class: u32,
    ) -> NvStatus {
        status::OK
    }
    fn gr_object_alloc(&mut self, gpu: u32, object: &GrObject) -> NvStatus;

    /// `kgrobjDestruct`: object count and, for the last object of the group, the context
    /// buffers' release. Precondition: FECS.
    fn gr_object_free(&mut self, gpu: u32, object: &GrObject);

    /// `kgrctxGetCtxBufferInfo`: size and alignment of each context buffer of the group
    /// (group-local and global), in the order the original lists them. Fails when the
    /// buffers do not exist. No hardware access once they are allocated.
    fn gr_context_buffers(
        &mut self,
        gpu: u32,
        group: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus>;

    /// `0x2080012b` (`_nv057863rm` -> `_nv033820rm`): promote virtual context buffers
    /// (MAIN, PATCH, PM, global buffers) for a channel or channel group and, when MAIN
    /// is promoted for an externally owned VA space, commit the engine context block
    /// (`_nv019334rm`) and initialize the golden context image (`_nv031604rm`).
    fn promote_ctx(
        &mut self,
        _gpu: u32,
        _group: u32,
        _channel: u32,
        _instance: Instance,
        _entries: &[PromoteEntry],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// `0x2080012c` (`_nv057781rm` -> `_nv033786rm`): evict virtual context buffers and
    /// clear engine context words (`_nv040021rm(..., 0)` / `_nv019334rm`).
    fn evict_ctx(
        &mut self,
        _gpu: u32,
        _group: u32,
        _channel: u32,
        _instance: Instance,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Hardware-scrubs (zeroes) a newly allocated user VRAM range (`NV01_MEMORY_LOCAL_USER` `0x40`)
    /// matching stock 580.178.04 scrub-on-free/alloc guarantees (CE `0xC3B5` `LOCAL_FB` memset).
    fn scrub_video_memory(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _bytes: u64,
        _runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        status::OK
    }

    /// Kind-aware variant of [`Self::scrub_video_memory`]: on Turing+/Ampere, compressible
    /// surfaces (`0x08..=0x0e`) scrub through `GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC` (`0x09`)
    /// so both VRAM and hardware CBC compression metadata are cleared (`memmgrGetPteKindForScrubber_TU102`).
    ///
    /// Engines that do not override this hook cannot perform compression-aware scrubbing, so
    /// compressible kinds (`0x08..=0x0e`) fail closed with `NOT_SUPPORTED` instead of silently
    /// dropping `pte_kind`.
    fn scrub_video_memory_for_kind(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        pte_kind: u8,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        if matches!(pte_kind, 0x08..=0x0e) {
            return status::NOT_SUPPORTED;
        }
        self.scrub_video_memory(gpu, offset, bytes, runlists)
    }

    /// Background scrub when a VRAM extent is freed (`pmaFreePages` -> `scrubSubmitPages`).
    ///
    /// The default is a no-op. A GSP-RM GPU with an active CE scrubber does not use this:
    /// the free path calls [`Self::video_scrub_submit`] and marks the frames SCRUBBING.
    /// Pre-GSP chips stay on this no-op, and their alloc path still zeroes synchronously.
    fn async_scrub_video_memory(&mut self, _gpu: u32, _offset: u64, _bytes: u64) {}

    /// True when frees of `gpu` must be marked SCRUBBING instead of zeroed at the next alloc.
    fn video_scrub_active(&mut self, _gpu: u32) -> bool {
        false
    }

    /// Submits an async zero of `[offset, offset + bytes)` and records one chunk per push.
    /// False: nothing was submitted.
    fn video_scrub_submit(&mut self, _gpu: u32, _offset: u64, _bytes: u64) -> bool {
        false
    }

    fn video_scrub_chunks(&mut self, _gpu: u32) -> usize {
        0
    }

    fn video_scrub_chunk(&mut self, _gpu: u32, _index: usize) -> (u64, u64, u32) {
        (0, 0, 0)
    }

    /// Waits until `seq` has completed. `INSUFFICIENT_RESOURCES` when the wait fails
    /// (PMA spec 5.1 step 17, line 691). A timeout leaves the scrubber running, as stock
    /// `_waitForPayload` does; a fault is left for [`Self::video_scrub_take_fault`].
    fn video_scrub_wait(&mut self, _gpu: u32, _seq: u32) -> NvStatus {
        status::OK
    }

    /// Retires the scrubber so a later alloc cannot see a live channel and a cleared
    /// SCRUBBING map at the same time.
    fn video_scrub_retire(&mut self, _gpu: u32) {}

    /// Completed seq, or `None` when the read failed, the channel has faulted, the
    /// channel is not active, or this engine has no semaphore. `None` is not seq 0:
    /// `scrub_seq_reached(0, seq)` is true for a finished fence, so a missing read
    /// must not look like completion.
    fn video_scrub_sample(&mut self, _gpu: u32) -> Option<u32> {
        None
    }

    /// `Some(true)`: the scrub client stopped; drop SCRUBBING spans.
    /// `Some(false)`: the client may still be writing; fail every video alloc closed.
    /// `None`: no fault to consume.
    fn video_scrub_take_fault(&mut self, _gpu: u32) -> Option<bool> {
        None
    }

    /// True when the last retire stopped the scrub client.
    fn video_scrub_retired_clean(&mut self, _gpu: u32) -> bool {
        true
    }

    /// CPU-zero `[offset, offset + bytes)` without waiting on the copy engine.
    /// `NOT_SUPPORTED` when this engine cannot zero VRAM.
    fn video_scrub_sync_zero(&mut self, _gpu: u32, _offset: u64, _bytes: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Build a new scrub channel after a clean stop. False: the caller leaves the gpu
    /// on the synchronous alloc path. An engine whose client is still live returns false.
    fn video_scrub_rearm(&mut self, _gpu: u32) -> bool {
        false
    }

    /// Retries any deferred dynamic BAR1 hardware unmaps on `gpu` so recovered hardware
    /// can retire both BAR1 aperture reservations and their retained VRAM backing extents.
    fn retry_bar1_pending_unmaps(&mut self, _gpu: u32) {}

    /// True when `gpu` holds any live or unretired-quarantined dynamic BAR1 hardware
    /// translation whose VRAM backing must remain pinned against reallocation and scrubbing.
    fn has_bar1_pinned_vram(&self, _gpu: u32) -> bool {
        false
    }

    /// Visits every VRAM physical range `(base, bytes)` currently referenced by a live or
    /// unretired-quarantined dynamic BAR1 hardware translation on `gpu`. Returns `false`
    /// if `visit` stops early (callers must fail closed rather than ignore pinned ranges).
    fn visit_bar1_pinned_vram(&self, _gpu: u32, _visit: &mut dyn FnMut(u64, u64) -> bool) -> bool {
        true
    }

    /// True when any live or unretired-quarantined dynamic BAR1 translation on `gpu` overlaps
    /// the inclusive VRAM extent `[base, last]`.
    fn bar1_pins_overlap_vram(&self, gpu: u32, base: u64, last: u64) -> bool {
        if !self.has_bar1_pinned_vram(gpu) || base > last {
            return false;
        }
        let mut overlaps = false;
        let _ = self.visit_bar1_pinned_vram(gpu, &mut |pin_base, pin_bytes| {
            if pin_bytes != 0 {
                let pin_last = pin_base.saturating_add(pin_bytes - 1);
                if pin_base <= last && pin_last >= base {
                    overlaps = true;
                    return false;
                }
            }
            true
        });
        overlaps
    }

    /// Programs the GV100 hardware PCIe P2P Mailbox (`NV50_P2P` `_nv049876rm` ->
    /// `kbusCreateP2PMappingForMailbox` `_nv039348rm` -> `_nv039581rm` ->
    /// `_nv018646rm` / `_nv018649rm` / `_nv039666rm`) between `gpu_a` and `gpu_b`.
    /// Returns `Some((peer_id_a, peer_id_b))` when hardware mailbox setup succeeded.
    fn p2p_mailbox_setup(
        &mut self,
        _gpu_a: u32,
        _bar0_a: u64,
        _bar1_a: u64,
        _gpu_b: u32,
        _bar0_b: u64,
        _bar1_b: u64,
    ) -> Option<(u8, u8)> {
        None
    }

    /// Releases one reference on the GV100 hardware PCIe P2P Mailbox between `gpu_a`
    /// and `gpu_b`, clearing `0x139048..0x13905c`, `0x1392fc..0x139300`, and writing
    /// `0x139064 = 0x7ffff` (`_nv018452rm`) when the refcount reaches 0.
    fn p2p_mailbox_teardown(&mut self, _gpu_a: u32, _gpu_b: u32) {}

    /// Returns (lazily allocating) the GV100 MMU v2 root page directory (`PDE3`) for the
    /// GPU's RM-managed default VA space. Defaults to `self.dummy_page(gpu)` for offline mocks.
    fn default_page_dir(&mut self, gpu: u32) -> Option<u64> {
        self.dummy_page(gpu)
    }

    /// Maps a `0x3e` system-memory allocation (`os_token`, `page_count` 4 KiB pages) at GPU
    /// virtual address `va` in the GPU's RM-managed default VA space and flushes the MMU TLB.
    /// `read_only`: the PTEs get READ_ONLY (MMU v2 bit 6).
    fn map_default_sysmem(
        &mut self,
        _gpu: u32,
        _va: u64,
        _os_token: u64,
        _start_page: u64,
        _page_count: u64,
        _read_only: bool,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Maps a `0x40` VRAM allocation (`vram_phys`, `size` bytes) at GPU virtual address `va`
    /// in the GPU's RM-managed default VA space and flushes the MMU TLB.
    fn map_default_vram(
        &mut self,
        _gpu: u32,
        _va: u64,
        _vram_phys: u64,
        _size: u64,
        _pte_kind: u8,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Unmaps `[va, va + size)` from the GPU's RM-managed default VA space and flushes the MMU TLB
    /// (used to roll back partial scatter DMA mappings when a later segment fails).
    fn unmap_default_vram(&mut self, _gpu: u32, _va: u64, _size: u64) {}

    /// Unmaps `[va, va + size)` from the GPU's RM-managed default VA space and propagates TLB flush errors.
    /// When `restore_sparse` is true, restores `SPARSE_PTE` instead of `0` so live sparse virtual
    /// reservations do not fault on subsequent accesses.
    fn unmap_default_vram_checked(
        &mut self,
        _gpu: u32,
        _va: u64,
        _size: u64,
        _restore_sparse: bool,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Returns `true` when DMA page-table installation for `gpu` is deferred to a post-hook
    /// (GA10x GSP-RM) so core must not commit a live `DmaMapRecord` until the post-hook confirms.
    fn defers_dma_map_commit(&self, _gpu: u32) -> bool {
        false
    }

    /// Pre-allocates intermediate page tables covering `[va, va + size)` in `pdb_phys`
    /// without modifying existing leaf PTEs.
    fn prepare_space_map(&mut self, _gpu: u32, _pdb_phys: u64, _va: u64, _size: u64) -> NvStatus {
        status::OK
    }

    /// Finalizes a scatter-map preparation started by [`Self::prepare_space_map`].
    /// When `commit` is `true`, keeps prepared page tables for the committed mapping.
    /// When `commit` is `false`, reclaims (or quarantines) newly prepared tables that contain
    /// no live or sparse translations, leaving pre-existing tables and sparse branches intact.
    fn finish_space_map(&mut self, _gpu: u32, _pdb_phys: u64, _commit: bool) {}

    /// Maps a `0x3e` / `0x71` system-memory allocation into the explicit page directory `pdb_phys`.
    fn map_space_sysmem(
        &mut self,
        _gpu: u32,
        _pdb_phys: u64,
        _va: u64,
        _os_token: u64,
        _start_page: u64,
        _page_count: u64,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Maps a `0x3e` / `0x71` system-memory allocation with explicit `NV_MMU_VER2_PTE` attributes
    /// (`pte_kind`, `read_only`, `volatile`) into `pdb_phys` (or default VA space when `pdb_phys == 0`).
    /// When `restore_sparse` is true, any confirmed partial-map prefix rollback restores
    /// `SPARSE_PTE` instead of invalid `0`.
    #[allow(clippy::too_many_arguments)]
    fn map_space_sysmem_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        _restore_sparse: bool,
    ) -> NvStatus {
        let kind_ok = pte_kind == 0 || (pdb_phys == 0 && pte_kind == 0x06);
        // The default mapper can install read-only PTEs for native kind 0.
        let read_only_ok = pdb_phys == 0 && pte_kind == 0;
        if !kind_ok || (read_only && !read_only_ok) || !volatile {
            return status::NOT_SUPPORTED;
        }
        if pdb_phys == 0 {
            self.map_default_sysmem(gpu, va, os_token, start_page, page_count, read_only)
        } else {
            self.map_space_sysmem(gpu, pdb_phys, va, os_token, start_page, page_count)
        }
    }

    /// Maps a `0x40` VRAM allocation into the explicit page directory `pdb_phys`.
    fn map_space_vram(
        &mut self,
        _gpu: u32,
        _pdb_phys: u64,
        _va: u64,
        _vram_phys: u64,
        _size: u64,
        _pte_kind: u8,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Maps a `0x40` VRAM allocation with explicit `NV_MMU_VER2_PTE` attributes
    /// (`pte_kind`, `read_only`, `volatile`) into `pdb_phys` (or default VA space when `pdb_phys == 0`).
    /// When `restore_sparse` is true, any confirmed partial-map prefix rollback restores
    /// `SPARSE_PTE` instead of invalid `0`.
    #[allow(clippy::too_many_arguments)]
    fn map_space_vram_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        _restore_sparse: bool,
    ) -> NvStatus {
        if read_only || volatile {
            return status::NOT_SUPPORTED;
        }
        if pdb_phys == 0 {
            self.map_default_vram(gpu, va, vram_phys, size, pte_kind)
        } else {
            self.map_space_vram(gpu, pdb_phys, va, vram_phys, size, pte_kind)
        }
    }

    /// Unmaps `[va, va + size)` from the explicit page directory `pdb_phys` and invalidates TLB.
    fn unmap_space(&mut self, _gpu: u32, _pdb_phys: u64, _va: u64, _size: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Unmaps `[va, va + size)` from `pdb_phys` bound to monotonic `space_id` (`0` when untracked),
    /// optionally restoring sparse PTEs when `restore_sparse` is true.
    fn unmap_space_checked(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        _space_id: u64,
        va: u64,
        size: u64,
        _restore_sparse: bool,
    ) -> NvStatus {
        self.unmap_space(gpu, pdb_phys, va, size)
    }

    /// Returns `true` if the specific address space `(gpu, pdb_phys, space_id)` may still have
    /// active hardware/GSP PTEs or cached TLB entries.
    fn space_active(&self, gpu: u32, _pdb_phys: u64, _space_id: u64) -> bool {
        self.address_space_active(gpu)
    }

    /// Confirms retirement of this exact address-space instance.
    fn space_retired(&self, _gpu: u32, _pdb_phys: u64, _space_id: u64) -> bool {
        false
    }

    /// Clears any stale unconfirmed-rollback and touched-PTE markers for `gpu` before starting a
    /// new map attempt.
    fn clear_last_map_unconfirmed(&mut self, _gpu: u32) {}

    /// Consumes and returns `true` if the most recent mapping failure on `gpu` left newly written
    /// PTEs installed in an active address space because rollback TLB invalidation could not be
    /// confirmed.
    fn take_last_map_unconfirmed(&mut self, _gpu: u32) -> bool {
        self.last_map_unconfirmed()
    }

    /// Consumes and returns `true` if the most recent mapping failure on `gpu` wrote at least one
    /// PTE before failing (even when prefix rollback succeeded and cleared/sparsified those PTEs
    /// instead of restoring a prior live mapping).
    fn take_last_map_touched_ptes(&mut self, _gpu: u32) -> bool {
        false
    }

    /// Returns `true` if the most recent mapping failure left newly written PTEs installed in an
    /// active address space because rollback TLB invalidation could not be confirmed.
    fn last_map_unconfirmed(&self) -> bool {
        false
    }

    /// Updates the GPU's `RM_USER_SHARED_DATA` (`0x00de`) polled telemetry mask.
    /// Defaults to `NOT_SUPPORTED` so providers without a live RUSD poller do not silently
    /// acknowledge an unapplied poll update.
    fn request_user_shared_data_poll(&mut self, _gpu: u32, _polled_data_mask: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Returns the shared OS page-allocation token backing GSP-RM's `RM_USER_SHARED_DATA`
    /// (`0x00de`) telemetry buffer on `gpu`, if a live GSP session owns one.
    fn user_shared_data_backing(&self, _gpu: u32) -> Option<u64> {
        None
    }

    /// Returns `true` if `gpu` may still have an active hardware/GSP address space whose PTEs are
    /// live. Conservative by default (`true`) so failed unmaps keep backing pinned unless an engine
    /// explicitly confirms page tables are torn down.
    fn address_space_active(&self, _gpu: u32) -> bool {
        true
    }

    /// Returns `true` when this `Engine` implementation represents a real hardware/pool engine
    /// capable of verifying GPU address-space liveness (false for `NoEngine`).
    fn has_engine(&self) -> bool {
        true
    }

    /// Binds a display `NV01_CONTEXT_DMA` (`0x0002`) onto a display channel / NvDisplay
    /// object (`NV_ESC_RM_BIND_CONTEXT_DMA`, `0x59`) in the GPU's hardware display runtime.
    ///
    /// Defaults to `status::NOT_SUPPORTED` when no display-bind writer is active for `gpu`
    /// so RMAPI never reports `OK` without completing the hardware bind.
    fn bind_display_context_dma(
        &mut self,
        _gpu: u32,
        _client: u32,
        _channel: u32,
        _ctx_dma: u32,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

/// Complete owner of RM-scheduled runlist entries (`channel::Table`), passed into
/// internal engine paths (such as CE scrubber setup/teardown) so rebuilding a shared
/// runlist preserves all RM channels and keeps `on_runlist` / `group.in_use` consistent.
pub trait RunlistOwner {
    fn submit_runlist(&self, engine: &mut dyn Engine, gpu: u32, runlist: u32) -> NvStatus;
    /// Returns `true` when any client-owned channel is currently bound or scheduled on `runlist`
    /// for `gpu` (independent of any internal engine-private channel such as Scrub-CE).
    fn has_client_entries(&self, _gpu: u32, _runlist: u32) -> bool {
        false
    }
}

/// What a teardown does with scrub-on-free. Stock waits in `scrubberDestruct`,
/// then `scrubberConstruct` runs again on the next scheduling enable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrubRelease {
    /// The client may still be writing. Leave the spans and fail allocs closed.
    Hold,
    /// The wait finished and the client stopped. The next boot may arm.
    Rearm,
    /// A free was not confirmed scrubbed. Stay on the synchronous path this load.
    Close,
}

/// `waited` is the destruct wait, not merely "retire returned". A client that is
/// still live is a hold even when the wait itself returned.
pub fn scrub_release(waited: bool, client_stopped: bool) -> ScrubRelease {
    if !client_stopped {
        ScrubRelease::Hold
    } else if waited {
        ScrubRelease::Rearm
    } else {
        ScrubRelease::Close
    }
}

/// `failed`: the channel is already dead, so this teardown did not wait on it.
/// `can_wait`: it was active, the ring was live, and a push had been submitted.
/// `wait_ok`: that wait reached the last submit. Otherwise nothing was submitted.
#[inline]
pub fn scrub_destruct_waited(failed: bool, can_wait: bool, wait_ok: bool) -> bool {
    if failed {
        false
    } else if can_wait {
        wait_ok
    } else {
        true
    }
}

/// Applies [`scrub_release`] to the span table. `reached` is the semaphore sampled
/// before retire. `None` means the channel was not running, so no span is reached.
#[inline(never)]
pub fn apply_scrub_release_table<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    gpu: u32,
    waited: bool,
    client_stopped: bool,
    reached: Option<u32>,
    zero: &mut dyn FnMut(u64, u64) -> bool,
) {
    match scrub_release(waited, client_stopped) {
        ScrubRelease::Hold => {
            let _ = memory.hold_video(gpu);
        }
        ScrubRelease::Rearm => {
            let zeroed = memory.sync_zero_unreached(gpu, reached, zero);
            if zeroed {
                memory.drop_scrub_channel(gpu);
            } else {
                let _ = memory.hold_video(gpu);
            }
        }
        ScrubRelease::Close => {
            // Teardown: no later call on this channel would finish a partial zero.
            let zeroed = memory.sync_zero_pending(gpu, u64::MAX, zero);
            memory.disarm_scrub(gpu);
            if !zeroed {
                let _ = memory.hold_video(gpu);
            }
        }
    }
}

/// Zeros spans parked after a drop. False: the zero failed and the gpu is closed,
/// so the next boot must not arm.
#[inline(never)]
pub fn prepare_dropped_boot<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    gpu: u32,
    zero: &mut dyn FnMut(u64, u64) -> bool,
) -> bool {
    if !memory.scrub_dropped(gpu) {
        return true;
    }
    if !memory.sync_zero_parked(gpu, zero) {
        memory.disarm_scrub(gpu);
        return false;
    }
    memory.clear_scrub_dropped(gpu);
    true
}

/// Zeros every free frame of `gpu`'s client heap once per load, and again after the gpu
/// is removed and bound again or suspended and resumed, before the first Clean grant. A
/// new table has no record of what an earlier load, another driver, or a never-armed gpu
/// left in VRAM, and a rebound or resumed card may have been written while away. Stock
/// does not zero at load; this does, so a reload, a rebind or a resume cannot hand that
/// data out as Clean.
///
/// Each free gap goes to `submit`, which queues it on the copy engine and passes each
/// chunk to `note`. A noted chunk is a SCRUBBING span, so an alloc waits only for the
/// seq that zeros its frames. Live objects are skipped. False: the gpu is closed and
/// stays on the Fallback path for this load. The caller stops the copy engine.
#[inline(never)]
pub fn zero_client_heap<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    gpu: u32,
    heap: memory::VideoRegion,
    submit: &mut dyn FnMut(u64, u64, &mut dyn FnMut(u64, u64, u32) -> bool) -> bool,
) -> bool {
    if memory.heap_zeroed(gpu) {
        return true;
    }
    let mut from = heap.base;
    let queued = loop {
        let gap = match memory.free_video_gap(gpu, heap, from) {
            Ok(Some(gap)) => gap,
            Ok(None) => break true,
            Err(_) => break false,
        };
        // A frame a dynamic BAR1 translation still reaches is left for its own release.
        let run = match memory.clip_pinned(gpu, gap) {
            Some(run) => run,
            None => match gap.last.checked_add(1) {
                Some(next) if gap.last < heap.last => {
                    from = next;
                    continue;
                }
                _ => break true,
            },
        };
        let len = run.last - run.base + 1;
        if !submit(run.base, len, &mut |base, len, seq| {
            memory.mark_scrubbing(gpu, base, len, seq)
        }) {
            break false;
        }
        match run.last.checked_add(1) {
            Some(next) if run.last < heap.last => from = next,
            _ => break true,
        }
    };
    if queued && memory.note_heap_zeroed(gpu) {
        return true;
    }
    memory.disarm_scrub(gpu);
    false
}

/// What [`settle_scrub_fault`] did with a stopped scrubber.
pub(crate) enum ScrubSettle {
    /// No fault. The caller keeps the current scrub state.
    Clear,
    /// The client may still be writing, or a pending span could not be zeroed.
    Held,
    /// Pending spans were zeroed. The gpu is re-armed, or on the synchronous path.
    Ready,
}

/// Consumes one scrub fault. A clean stop is CPU-zeroed and re-armed. An unclean
/// client is held and not zeroed: the CE may still be writing those frames.
#[inline(never)]
pub(crate) fn settle_scrub_fault<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu: u32,
) -> ScrubSettle {
    match engine.video_scrub_take_fault(gpu) {
        Some(false) => {
            let _ = memory.hold_video(gpu);
            ScrubSettle::Held
        }
        Some(true) => finish_stopped_scrubber(memory, engine, gpu),
        None => release_held_or_parked(memory, engine, gpu),
    }
}

/// A failed recovery zero stays held with its spans. The next alloc or free tries
/// the zero again. When the CE channel is still active, only parked spans are
/// CPU-zeroed here so live in-flight `SCRUBBING` spans are never dropped under the CE.
#[inline(never)]
fn release_held_or_parked<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu: u32,
) -> ScrubSettle {
    let held = memory.video_held(gpu);
    if held && !engine.video_scrub_active(gpu) {
        return finish_stopped_scrubber(memory, engine, gpu);
    }
    if !held && !memory.has_parked(gpu) {
        return ScrubSettle::Clear;
    }
    let zeroed = memory.sync_zero_parked(gpu, &mut |base, len| {
        engine.video_scrub_sync_zero(gpu, base, len) == status::OK
    });
    if !zeroed {
        let _ = memory.hold_video(gpu);
        return ScrubSettle::Held;
    }
    if held {
        memory.clear_video_hold(gpu);
    }
    ScrubSettle::Clear
}

/// CPU-zero work [`finish_stopped_scrubber`] does per call, under the RM node lock.
/// Right after a load the pending spans can be the whole client heap.
// ponytail: a fixed byte budget, not a time budget. 256 MiB is about a second through
// the PRAMIN window; a dead CE then fails allocs for heap/256 MiB calls before re-arm.
// Upgrade path: re-arm first and resubmit the spans to the new channel.
pub const RECOVERY_ZERO_BYTES: u64 = 256 << 20;

/// CPU-zero the pending spans, then bring the copy channel back. Each call zeros at
/// most [`RECOVERY_ZERO_BYTES`] and holds the gpu until every span is zeroed; the next
/// alloc or free goes on. A failed zero leaves the span and holds the gpu. A failed
/// re-arm drops the gpu onto the synchronous path and does not hold a stopped client.
#[inline(never)]
fn finish_stopped_scrubber<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu: u32,
) -> ScrubSettle {
    let zeroed = memory.sync_zero_pending(gpu, RECOVERY_ZERO_BYTES, &mut |base, len| {
        engine.video_scrub_sync_zero(gpu, base, len) == status::OK
    });
    if !zeroed {
        let _ = memory.hold_video(gpu);
        return ScrubSettle::Held;
    }
    if !memory.scrub_closed(gpu) && engine.video_scrub_rearm(gpu) {
        let _ = memory.arm_scrub(gpu);
        memory.clear_video_hold(gpu);
    } else {
        memory.disarm_scrub(gpu);
        memory.clear_video_hold(gpu);
    }
    ScrubSettle::Ready
}

/// Submits one freed VRAM span. When the CE scrubber is active, `note` records each
/// chunk as SCRUBBING. False: the channel is down, or a note failed after one retire.
/// A submit the channel refused while staying up is sync-zeroed here.
#[inline(never)]
pub fn release_video_scrub(
    engine: &mut dyn Engine,
    gpu: u32,
    base: u64,
    len: u64,
    note: &mut dyn FnMut(u64, u64, u32) -> bool,
) -> bool {
    if len == 0 {
        return true;
    }
    if !engine.video_scrub_active(gpu) {
        engine.async_scrub_video_memory(gpu, base, len);
        return true;
    }
    if !engine.video_scrub_submit(gpu, base, len) {
        if engine.video_scrub_active(gpu) {
            return engine.video_scrub_sync_zero(gpu, base, len) == status::OK;
        }
        return false;
    }
    let n = engine.video_scrub_chunks(gpu);
    let mut i = 0;
    while i < n {
        let (chunk_base, chunk_len, seq) = engine.video_scrub_chunk(gpu, i);
        if chunk_len != 0 && !note(chunk_base, chunk_len, seq) {
            if engine.video_scrub_active(gpu) {
                engine.video_scrub_retire(gpu);
            }
            return false;
        }
        i += 1;
    }
    true
}

/// A free that cannot be zeroed now: the client may still be writing, or a zero
/// failed. Hold the gpu and park every piece, so recovery zeros them before the
/// next grant. A piece a dynamic BAR1 translation still reaches is pinned, not
/// parked: recovery must not zero it while the translation is live (R2 MED-2).
/// A record that does not land closes the gpu, so a later arm cannot grant those
/// frames Clean.
#[inline(never)]
fn note_blocked_free<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &dyn Engine,
    gpu: u32,
    offset: u64,
    bytes: u64,
    scatter_id: u32,
) {
    let _ = memory.hold_video(gpu);
    let Ok(n) = memory.stage_video_extents(offset, bytes, scatter_id) else {
        memory.disarm_scrub(gpu);
        return;
    };
    // The client may still be writing, so this is not zeroed now. Park every
    // piece. A live semaphore must not retire it: that seq is a push this free
    // did not submit, and a later Rearm would drop a non-parked span.
    let mut i = 0;
    while i < n {
        let ext = memory.staged_video_extent(i);
        let len = ext.last.saturating_sub(ext.base).saturating_add(1);
        let landed = if engine.bar1_pins_overlap_vram(gpu, ext.base, ext.last) {
            memory.mark_pinned(gpu, ext.base, len)
        } else {
            memory.mark_parked(gpu, ext.base, len)
        };
        if !landed {
            memory.disarm_scrub(gpu);
            return;
        }
        i += 1;
    }
}

/// Scrub-on-free for every physical piece of a freed video backing.
#[inline(never)]
pub fn scrub_freed_video<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu: u32,
    offset: u64,
    bytes: u64,
    scatter_id: u32,
) {
    if bytes == 0 {
        return;
    }
    // Settle before collect. A free during a hold is parked, not named by the
    // live semaphore. Collecting first would drop a span this free did not submit.
    if matches!(settle_scrub_fault(memory, engine, gpu), ScrubSettle::Held) {
        note_blocked_free(memory, engine, gpu, offset, bytes, scatter_id);
        return;
    }
    if let Some(done) = engine.video_scrub_sample(gpu) {
        memory.collect_scrubbed(gpu, done);
    }
    let staged = memory.stage_video_extents(offset, bytes, scatter_id);
    let Ok(n) = staged else {
        // The pieces have no names. Do not re-arm: a Clean grant would skip the zero.
        if engine.video_scrub_active(gpu) {
            engine.video_scrub_retire(gpu);
        }
        match engine.video_scrub_take_fault(gpu) {
            Some(false) => {
                // Keep scrubbing permanently closed so a later recovery cannot re-arm
                // and grant unrecorded freed frames as Clean (CWE-226).
                memory.close_scrub_permanently(gpu);
                let _ = memory.hold_video(gpu);
            }
            _ => {
                memory.disarm_scrub(gpu);
                memory.clear_video_hold(gpu);
            }
        }
        return;
    };
    let mut i = 0;
    let mut channel_down = false;
    while i < n {
        let ext = memory.staged_video_extent(i);
        let len = ext.last.saturating_sub(ext.base).saturating_add(1);
        if len != 0 && engine.bar1_pins_overlap_vram(gpu, ext.base, ext.last) {
            // A dynamic BAR1 translation still reaches this piece (#1272). It is not
            // zeroed now and not granted: the span occupies until `release_unpinned`
            // sees the pin gone. A mark that does not land closes the gpu.
            if !memory.mark_pinned(gpu, ext.base, len) {
                memory.disarm_scrub(gpu);
                return;
            }
            i += 1;
            continue;
        }
        // Closed: the CE must not be submitted, retired, and rebuilt on this free.
        // A Fallback zero may already have brought that channel up.
        if engine.video_scrub_active(gpu) && !memory.scrub_closed(gpu) {
            if !release_video_scrub(engine, gpu, ext.base, len, &mut |base, len, seq| {
                memory.mark_scrubbing(gpu, base, len, seq)
            }) {
                if engine.video_scrub_sync_zero(gpu, ext.base, len) != status::OK {
                    // One piece failed. Park the whole free. A mark that does not
                    // land closes the gpu, so a later piece cannot come back Clean.
                    note_blocked_free(memory, engine, gpu, offset, bytes, scatter_id);
                    return;
                }
                channel_down = true;
            }
        } else if memory.scrub_armed(gpu) || memory.scrub_closed(gpu) {
            // Armed and down: the inactive submit path is a no-op, so this piece
            // is CPU-zeroed. Closed: same zero, and no channel rebuild. A failed
            // zero on a closed gpu is not recorded (the gpu is not armed); the
            // alloc path still zeros that frame. A failed zero while armed parks
            // every piece. A mark that does not land closes the gpu.
            if len != 0 && engine.video_scrub_sync_zero(gpu, ext.base, len) != status::OK {
                if memory.scrub_armed(gpu) {
                    note_blocked_free(memory, engine, gpu, offset, bytes, scatter_id);
                }
                return;
            }
            channel_down = memory.scrub_armed(gpu);
        } else if memory.scrub_dropped(gpu) {
            // Dropped this load, and the GPU object is gone, so this free cannot
            // be zeroed yet. Park it for the next boot. A never-armed pre-GSP gpu
            // is not dropped and keeps the async path below.
            if len != 0 && !memory.mark_parked(gpu, ext.base, len) {
                memory.disarm_scrub(gpu);
                return;
            }
        } else {
            engine.async_scrub_video_memory(gpu, ext.base, len);
        }
        i += 1;
    }
    if channel_down {
        let _ = settle_scrub_fault(memory, engine, gpu);
    }
}

/// Retries the deferred dynamic BAR1 unmaps of `gpu`, then frees every pinned span whose
/// translation is gone through the same path as a fresh free (#1272): a CE scrub when
/// armed, a CPU zero when the channel is down, the async hook on the synchronous path.
/// A span still pinned stays. Runs before a grant, where stock retries the unmaps.
#[inline(never)]
pub fn release_unpinned<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu: u32,
) {
    engine.retry_bar1_pending_unmaps(gpu);
    let mut from = 0;
    while let Some((slot, ext)) = memory.next_pinned_span(gpu, from) {
        from = slot + 1;
        if engine.bar1_pins_overlap_vram(gpu, ext.base, ext.last) {
            continue;
        }
        memory.clear_scrub_span(slot);
        let len = ext.last.saturating_sub(ext.base).saturating_add(1);
        scrub_freed_video(memory, engine, gpu, ext.base, len, 0);
    }
}

/// Final release of a video backing: scrub, then drop its scatter chain.
/// Other backings are left to the caller.
pub fn release_video_final<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu: u32,
    backing: Backing,
) {
    let Backing::Video {
        offset,
        bytes,
        scatter_id,
        ..
    } = backing
    else {
        return;
    };
    scrub_freed_video(memory, engine, gpu, offset, bytes, scatter_id);
    memory.release_video_scatter(backing);
}

/// [`release_video_final`] once no live memory handle or export pin still holds
/// `(gpu, backing)`. True when nothing held it.
pub fn release_video_if_unreferenced<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu: u32,
    backing: Backing,
) -> bool {
    if memory.has_backing_ref(gpu, backing) {
        return false;
    }
    release_video_final(memory, engine, gpu, backing);
    true
}

/// Synchronous zero of every physical piece of a granted video range for `pte_kind`.
pub fn zero_granted_video<A: RmAlloc>(
    memory: &memory::Table<A>,
    engine: &mut dyn Engine,
    runlists: &dyn RunlistOwner,
    gpu: u32,
    video: &memory::Video,
    pte_kind: u8,
) -> Result<(), NvStatus> {
    memory.visit_video_extents(video.offset, video.size, video.scatter_id, |ext| {
        let len = ext.last.saturating_sub(ext.base).saturating_add(1);
        let st = engine.scrub_video_memory_for_kind(gpu, ext.base, len, pte_kind, runlists);
        if st == status::OK {
            Ok(())
        } else {
            Err(st)
        }
    })
}

/// No FIFO side: what the kernel node passes. Every channel-class constructor answers
/// NOT_SUPPORTED, so none of the other methods is ever reached.
pub struct NoEngine;
impl Engine for NoEngine {
    fn has_engine(&self) -> bool {
        false
    }
    fn present(&self, _: u32) -> bool {
        false
    }
    fn kernel_ids(&mut self, _: u32) -> KernelIds {
        KernelIds {
            channel_blocks: 0,
            groups: 0,
            channels: 0,
        }
    }
    fn engine_runlist(&mut self, _: u32, _: u32) -> Option<u32> {
        None
    }
    fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
        RamfcPolicy {
            flag_3f9: false,
            engine_mode_84c: None,
            subdevice: 0,
        }
    }
    fn timestamp(&mut self, _: u32) -> [u32; 2] {
        [0, 0]
    }
    fn dummy_page(&mut self, _: u32) -> Option<u64> {
        None
    }
    fn method_buffers_alloc(&mut self, _: u32, _: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn method_buffers_free(&mut self, _: u32, _: u32) {}
    fn instance_alloc(&mut self, _: u32, _: u32) -> Result<Instance, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn instance_free(&mut self, _: u32, _: u32, _: Instance) {}
    fn instance_begin(&mut self, _: u32, _: Instance, _: Phase) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_end(&mut self, _: u32, _: Instance, _: Phase) {}
    fn instance_flush(&mut self, _: u32, _: Instance) {}
    fn instance_write64(&mut self, _: u32, _: Instance, _: u32, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_zero(&mut self, _: u32, _: Instance, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_write(&mut self, _: u32, _: Instance, _: &[(u32, u32)]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_modify(&mut self, _: u32, _: Instance, _: u32, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn bind(&mut self, _: u32, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn enable(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn disable(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn channel_idle(&mut self, _: u32, _: u32) {}
    fn unbind(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn channel_status(&mut self, _: u32, _: u32) -> u32 {
        0
    }
    fn bus_flush(&mut self, _: u32) {}
    fn runlist_flush(&mut self, _: u32) {}
    fn runlist_begin(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn runlist_submit(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn preempt_group(&mut self, _: u32, _: u32, _: bool, _: Option<u32>) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn gr_object_alloc(&mut self, _: u32, _: &GrObject) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn gr_object_free(&mut self, _: u32, _: &GrObject) {}
    fn gr_context_buffers(
        &mut self,
        _: u32,
        _: u32,
        _: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn scrub_video_memory_for_kind(
        &mut self,
        _: u32,
        _: u64,
        _: u64,
        _: u8,
        _: &dyn RunlistOwner,
    ) -> NvStatus {
        status::OK
    }
    fn map_default_sysmem(&mut self, _: u32, _: u64, _: u64, _: u64, _: u64, _: bool) -> NvStatus {
        status::OK
    }
    fn map_default_vram(&mut self, _: u32, _: u64, _: u64, _: u64, _: u8) -> NvStatus {
        status::OK
    }
    fn unmap_default_vram_checked(&mut self, _: u32, _: u64, _: u64, _: bool) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn address_space_active(&self, _: u32) -> bool {
        false
    }
}

/// The page directory the owner of an externally owned address space registered
/// (`gvaspaceExternalRootDirCommit` `_nv034568rm`, reached from 0x801813 and from
/// `rm_gpu_ops_set_page_directory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageDir {
    /// Physical address of the root directory (4 KiB aligned).
    pub address: u64,
    pub entries: u32,
    /// System memory (coherent) instead of video memory.
    pub sysmem: bool,
}

/// An address space as the channel classes see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceInfo {
    /// The 0x90f1 object; 0 for the default space of the device.
    pub handle: u32,
    pub space: VaSpace,
    pub directory: Option<PageDir>,
}

/// A memory object as the channel classes see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryInfo {
    /// Resolved underlying memory handle (dereferenced past any `ContextDma` alias).
    pub handle: u32,
    pub size: u64,
    pub backing: Backing,
}

/// The other objects of the client a constructor has to look at (the class table of
/// `rmapi::gpu` answers).
pub trait Resolver {
    /// `vaspaceGetByHandleOrDeviceDefault`: the 0x90f1 object `handle` of the client, or
    /// with 0 the default space of the device. Errors as the original reports them: no
    /// such handle OBJECT_NOT_FOUND, a handle of another class INVALID_OBJECT_HANDLE, 0 on
    /// a device without a default space INVALID_STATE.
    fn space(&self, client: u32, handle: u32) -> Result<SpaceInfo, NvStatus>;
    /// A `Memory`-class object of the client.
    fn memory(&self, client: u32, handle: u32) -> Option<MemoryInfo>;
    /// Whether `handle` names any live object of `client` (used to distinguish
    /// `OBJECT_NOT_FOUND` from `INVALID_OBJECT_HANDLE` / `INVALID_CHANNEL`).
    fn exists(&self, _client: u32, _handle: u32) -> bool {
        false
    }
}

/// One channel group. Its constructor allocates two internal children with generated
/// handles (observed in the executed original: classes 0x93 and 0x90, in this order); the
/// context shares of the group are dependants of the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub client: u32,
    pub handle: u32,
    pub gpu: u32,
    /// `hVASpace` of the request, resolved: `Some` when the group has an address space.
    pub space: Option<u32>,
    /// `hObjectError`: the notifier of member channels that name none.
    pub error_notifier: u32,
    /// `engineType` of the request. Not stored by the original on a GV100
    /// (KernelChannelGroup+0x134 stays 0); kept for reference only.
    pub engine_param: u32,
    /// grpID: `kfifoChidMgrAllocChannelGroupHwID`.
    pub id: u32,
    /// `tsgUniqueId`, from the counter the channels' `cid` comes from.
    pub unique_id: u32,
    pub runlist: u32,
    pub runlist_assigned: bool,
    pub timeslice_us: u64,
    pub interleave_level: u8,
    pub legacy: bool,
    /// Bit v: VEID v is allocated (`pSubctxIdHeap`).
    pub subcontexts: u64,
    /// BAR2 addresses of the fault method buffers, by runqueue.
    pub method_buffers: [u64; RUNQUEUES],
    /// Handles of the internal children: class 0x93 (the context shares depend on it)
    /// and class 0x90 (KernelGraphicsContext).
    pub context: u32,
    pub graphics_context: u32,
    /// The two context shares `kchangrpapiSetLegacyMode_IMPL` made (SYNC, ASYNC), internal
    /// 0x9067 children of the group; 0 outside legacy mode.
    pub legacy_shares: [u32; 2],
    /// The group state word's "in use" bit (`*(group+0x1b0)[sd]` bit 1): set by the enable
    /// path of a schedule. A channel that joins such a group is scheduled at once.
    pub in_use: bool,
    /// True when a prior `schedule` submitted a runlist command whose hardware wait failed or
    /// timed out, so channel bindings remain live until a retry runlist submission succeeds.
    pub schedule_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub client: u32,
    pub handle: u32,
    pub group: u32,
    /// The address space object, 0 for the default space of the device.
    pub space: u32,
    pub veid: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Notifier {
    pub memory: u32,
    pub pages: OsToken,
    pub video: Option<u64>,
    pub size: u64,
    pub kernel_mapped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct XidNotification {
    time: [u32; 2],
    code: u32,
    engine_type: u16,
}

impl XidNotification {
    fn writes(self) -> [(u64, u32, usize); 5] {
        image::notification(0, self.time, self.code, self.engine_type, 0xffff)
    }

    fn write(self, os: &mut dyn OsMemory, gpu: u32, notifier: Notifier) -> NvStatus {
        let temp_map = !notifier.kernel_mapped;
        if temp_map {
            if let Err(st) = os.kernel_map(gpu, notifier.pages, notifier.size) {
                return st;
            }
        }
        let mut result = status::OK;
        for (offset, value, bytes) in self.writes() {
            result = os.kernel_write(gpu, notifier.pages, offset, &value.to_le_bytes()[..bytes]);
            if result != status::OK {
                break;
            }
        }
        if temp_map {
            os.kernel_unmap(gpu, notifier.pages);
        }
        result
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Channel {
    pub client: u32,
    pub handle: u32,
    pub group: u32,
    pub gpu: u32,
    /// ChID, which on a GV100 is also the work-submit token.
    pub id: u32,
    /// The system-wide unique id written back at +0x84 of the parameters.
    pub cid: u32,
    pub runlist: u32,
    /// `kchannelIsRunlistSet`: an engine object or a schedule has fixed the runlist.
    pub runlist_set: bool,
    pub runqueue: u8,
    pub veid: u32,
    /// The 0x9067 object the channel uses (in a legacy-mode group one of the group's two
    /// internal shares).
    pub share: u32,
    /// The address space object (0: default space of the device).
    pub space: u32,
    /// The page directories the channel was built with, as `(address, sysmem)` ([`Table::root_in_use`]).
    roots: Option<usize>,
    pub notifier: Option<Notifier>,
    pending_xid: Option<XidNotification>,
    /// Notifier index written by `0xc36f0108` (`GET_WORK_SUBMIT_TOKEN`), configured by
    /// `0xc36f010a` (`SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX`; default `NOTIFY_WORK_SUBMIT_TOKEN` = 1).
    pub token_notif_index: u32,
    /// Client memory object that holds USERD (0 once that object was freed: the channel
    /// keeps the frames, as the original's descriptor reference does), the framebuffer
    /// offset of that allocation, and the framebuffer address of the 512 bytes.
    pub userd_memory: u32,
    /// Driver-assigned USERD, including synthetic slots on non-hardware providers.
    pub internal_userd: bool,
    /// This channel's slot was allocated from the bound Pascal BAR1 VRAM pool.
    pub pascal_bar1_userd: bool,
    pub userd_base: u64,
    pub userd: u64,
    pub userd_aperture: Aperture,
    /// Backing OS page token for `Aperture::SystemCoherent` USERD (0 otherwise).
    pub userd_pages: OsToken,
    pub instance: Instance,
    pub gpfifo: u64,
    pub entries: u32,
    /// Handle of the physical channel (class 0xc572, an internal child of the channel), which
    /// holds the hardware state; 0 once it was destroyed.
    pub physical: u32,
    /// `bIsContextBound` (KernelChannel+0x28e): set by UVM's `bind_channel_resources`.
    pub context_bound: bool,
    /// Physical channel +0x3d8: disables that an enable has not undone yet.
    pub disables: u32,
    /// Physical channel +0x378: bound, enabled, member of the submitted runlist.
    pub bound: bool,
    pub enabled: bool,
    pub on_runlist: bool,
    /// Tracks runlist-removal confirmation separately from `on_runlist`:
    /// `0` = clean (matches `on_runlist`),
    /// `1` = a prior removal submission failed after staging/submit attempt so hardware's
    ///       active runlist image may still reference this channel until a replacement image
    ///       is confirmed submitted,
    /// `2` = temporarily cleared from `on_runlist` for the current `submit_runlist_internal`
    ///       call so pre-submission failures restore only channels that were previously on-list.
    pub runlist_removal_state: u8,
    /// True once `schedule` (or `schedule_joined`) has executed the enable/disable-ref step for
    /// this channel in the current scheduled lifetime (cleared on RC recovery or channel stop).
    pub enable_staged: bool,
    /// Physical channel +0x3b0 (allocation flags bit 6): skips schedule-at-allocation
    /// and skips the `_nv028267rm` teardown ops on channel stop.
    pub flag_3b0: bool,
    /// Handle of the RM-allocated 0xa06c group when the channel's parent was a Device
    /// (`bAllocatedByRm`); 0 when the caller supplied a group.
    pub rm_group: u32,
    /// Hardware TSG id of the owning group, preserved across `retire_pending` so
    /// method buffers stay mapped until deferred channel retirement completes.
    pub group_id: u32,
    /// Teardown could not yet confirm runlist removal because an earlier runlist submission was
    /// still pending; `unbind` and `instance_free` are deferred until recovery completes both.
    pub retire_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Object {
    pub client: u32,
    pub handle: u32,
    pub channel: u32,
    pub class: u32,
    /// `resourceDesc.engDesc` stored by `chandesConstruct`.
    pub engine_descriptor: u32,
    /// The NV2080 engine type 0x906f0101 reports.
    pub engine: u32,
}

/// What UVM's `retain_channel` and `bind_channel_resources` read of a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelInfo {
    pub gpu: u32,
    pub id: u32,
    pub runlist: u32,
    pub runlist_set: bool,
    pub group: u32,
    pub group_id: u32,
    pub share: u32,
    pub veid: u32,
    pub space: u32,
    pub instance: Instance,
    pub context_bound: bool,
}

/// Interleave mode actually submitted for a runlist build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunlistInterleaveMode {
    /// All scheduled groups on the runlist share one interleave level.
    Uniform,
    /// Mixed interleave levels emitted with weighted multiplicities.
    Weighted,
    /// Mixed interleave levels were requested, but runlist capacity forced a uniform fallback.
    UniformFallback,
}

const FALLBACK_GPU_SLOTS: usize = 32;

struct RunlistFallbackSlot {
    gpu: AtomicU32,
    mask: AtomicU32,
}

impl RunlistFallbackSlot {
    const fn empty() -> Self {
        Self {
            gpu: AtomicU32::new(u32::MAX),
            mask: AtomicU32::new(0),
        }
    }
}

#[derive(Clone, Copy)]
struct RunlistGroupScratch {
    header: [u32; 4],
    id: u32,
    interleave_level: u8,
    ch_start: u32,
    ch_len: u32,
}

#[derive(Clone, Copy)]
struct RunlistChannelScratch {
    ch_id: u32,
    entry: [u32; 4],
}

struct UserdReleaseTarget<'a, A: RmAlloc> {
    memory: &'a mut memory::Table<A>,
    os: &'a mut dyn OsMemory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RetiredUserd {
    gpu: u32,
    aperture: Aperture,
    base: u64,
    pages: OsToken,
}

/// Releases an orphaned USERD backing (video or system-coherent) when no live or retired
/// channel on the GPU still references it.
pub fn release_userd_orphan<A: RmAlloc>(
    channels: &Table<A>,
    memory: &mut memory::Table<A>,
    os: &mut dyn OsMemory,
    gpu: u32,
    userd_aperture: Aperture,
    userd_base: u64,
    userd_pages: OsToken,
) {
    match userd_aperture {
        Aperture::Video => {
            if !channels.userd_orphan(gpu, userd_base) {
                memory.drop_video_orphan(gpu, userd_base);
            }
        }
        Aperture::SystemCoherent if !channels.has_sysmem_userd(userd_pages) => {
            if let Some(orphan) = memory.take_system_orphan(userd_pages) {
                if !memory.has_backing_ref(orphan.gpu, orphan.backing) {
                    memory::release(&orphan, os);
                }
            }
        }
        _ => {}
    }
}

pub struct Table<A: RmAlloc = DefaultAlloc> {
    pub groups: Slab<Group, 0, A>,
    pub shares: Slab<Share, 0, A>,
    pub channels: Slab<Channel, 0, A>,
    pub objects: Slab<Object, 0, A>,
    /// OBJSYS+0x180 `currentChannelUniqueId`: pre-incremented for every channel (`cid`)
    /// and every group (`tsgUniqueId`).
    pub unique: u32,
    runlist_fallbacks: [RunlistFallbackSlot; FALLBACK_GPU_SLOTS],
    retired_userds: DynVec<RetiredUserd, A>,
    roots: Slab<DynVec<(u64, bool), A>, 0, A>,
    /// Instance blocks that nvidia-uvm holds through `nvUvmInterfaceRetainChannel`.
    uvm_pins: Slab<UvmPin, 0, A>,
    /// Retired channel instance blocks waiting for their last UVM retain to drop.
    deferred_instances: Slab<DeferredInstance, 0, A>,
}

/// One UVM retain of a channel: stock pins the instance memdesc for the whole retain
/// (`uvm_channel_retainer.c:75-83`), because nvidia-uvm routes faults by instance address.
/// Scoped to `(gpu, address)` so another GPU with the same numeric offset is unaffected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmPin {
    pub retained: u64,
    pub gpu: u32,
    pub address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeferredInstance {
    gpu: u32,
    id: u32,
    instance: Instance,
    retired: bool,
}

impl<A: RmAlloc> Default for Table<A> {
    fn default() -> Self {
        Self::new_in()
    }
}

fn word(params: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(params[offset..offset + 4].try_into().unwrap())
}
fn quad(params: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(params[offset..offset + 8].try_into().unwrap())
}
fn put(params: &mut [u8], offset: usize, value: u32) {
    params[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// The RAMFC services of `fifo::initialize_ramfc` for a channel that is being built: the
/// timeslice registration and the copy-engine runlist lookup belong to the provider's
/// schedule path, and the flush follows the write of the words.
struct ImageOnly;
impl RamfcServices for ImageOnly {
    fn register_timeslice(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
    fn resolve_copy_engine_runlist(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
    fn flush_system_memory(&mut self, _: &[u8]) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
}

/// A group request after the resource server.
pub struct GroupRequest<'a> {
    pub client: u32,
    pub handle: u32,
    pub gpu: u32,
    /// `vaMode` of the device above.
    pub va_mode: u32,
    pub params: &'a [u8],
    /// `server::Scope::internal`.
    pub internal: &'a dyn Fn(u32, u32) -> Option<u32>,
}

pub struct ShareRequest<'a> {
    pub client: u32,
    pub handle: u32,
    pub parent: u32,
    pub params: &'a mut [u8],
}

/// Process/client isolation key for channel-id block partitioning (`owner_of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsolationId(pub u64);

/// RM control-file owner token pinned by `rmapi_node.c` for Pascal BAR1 USERD blocks (#833).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserdFileOwner(pub u64);

pub struct ChannelRequest<'a> {
    pub class: u32,
    pub client: u32,
    pub handle: u32,
    pub parent: u32,
    /// The parent is a 0xa06c object (else a device).
    pub parent_is_group: bool,
    /// `vaMode` of the device (used when RM allocates a group for a device-parented channel).
    pub va_mode: u32,
    pub gpu: u32,
    /// Caller has admin / kernel privilege (`NVOS04_FLAGS_PRIVILEGED_CHANNEL`).
    pub admin: bool,
    /// Integrated Volta (`GV11B`) permits unified system-memory USERD (`CLASS_SYSTEM` -> `SystemCoherent`).
    pub allow_sysmem_userd: bool,
    /// Isolation id of the caller's channel ids (`pid`/process isolation key used by `owner_of`).
    pub owner: IsolationId,
    /// RM control file owner token passed to `Engine::userd_block_available` so Pascal BAR1
    /// USERD block checks compare against the same control-file key pinned by `rmapi_node.c` (#833).
    pub userd_owner: UserdFileOwner,
    pub params: &'a mut [u8],
    /// `server::Scope::internal`.
    pub internal: &'a dyn Fn(u32, u32) -> Option<u32>,
}

pub struct ObjectRequest<'a> {
    pub client: u32,
    pub handle: u32,
    pub parent: u32,
    pub class: u32,
    /// Empty when the caller passed no parameter block (both classes allow that).
    pub params: &'a [u8],
    /// Whether the class database of the GPU still has `class` for an engine descriptor.
    pub class_on: &'a dyn Fn(u32, u32) -> bool,
}

impl Table<DefaultAlloc> {
    pub const fn new() -> Self {
        Self::new_in()
    }
}

impl<A: RmAlloc> Table<A> {
    pub const fn new_in() -> Self {
        Self {
            groups: Slab::new(),
            shares: Slab::new(),
            channels: Slab::new(),
            objects: Slab::new(),
            unique: 0,
            runlist_fallbacks: [const { RunlistFallbackSlot::empty() }; FALLBACK_GPU_SLOTS],
            retired_userds: DynVec::new(),
            roots: Slab::new(),
            uvm_pins: Slab::new(),
            deferred_instances: Slab::new(),
        }
    }

    /// Pins the instance block of channel `(client, handle)` for UVM retain `retained`.
    /// An unknown channel needs no pin (UVM then gets instance 0). Reserves the deferred
    /// release record up front so retirement while pinned cannot lose the block on OOM.
    pub fn uvm_pin(&mut self, retained: u64, client: u32, handle: u32) -> NvStatus {
        let Some(ch) = self.channel(client, handle) else {
            return status::OK;
        };
        let has_deferred = self
            .deferred_instances
            .iter()
            .flatten()
            .any(|d| d.gpu == ch.gpu && d.instance.address == ch.instance.address);
        let reserved_slot = if has_deferred {
            None
        } else {
            match self.deferred_instances.insert(DeferredInstance {
                gpu: ch.gpu,
                id: ch.id,
                instance: ch.instance,
                retired: false,
            }) {
                Some(slot) => Some(slot),
                None => return status::NO_MEMORY,
            }
        };
        let pin = UvmPin {
            retained,
            gpu: ch.gpu,
            address: ch.instance.address,
        };
        match self.uvm_pins.insert(pin) {
            Some(_) => status::OK,
            None => {
                if let Some(slot) = reserved_slot {
                    self.deferred_instances.clear_slot(slot);
                }
                status::NO_MEMORY
            }
        }
    }

    /// Drops the pin of UVM retain `retained` and returns any retired instance block
    /// whose final pin just ended so the caller can return it to the engine pool.
    /// Reclaims any unused reservation when release precedes channel retirement.
    pub fn uvm_unpin(&mut self, retained: u64) -> Option<(u32, u32, Instance)> {
        let mut removed = None;
        for slot in self.uvm_pins.iter_mut() {
            if let Some(p) = *slot
                && p.retained == retained
            {
                *slot = None;
                removed = Some((p.gpu, p.address));
            }
        }
        let (gpu, address) = removed?;
        if self.uvm_pinned(gpu, address) {
            return None;
        }
        for slot in self.deferred_instances.iter_mut() {
            if let Some(d) = *slot
                && d.gpu == gpu
                && d.instance.address == address
            {
                *slot = None;
                return if d.retired {
                    Some((d.gpu, d.id, d.instance))
                } else {
                    None
                };
            }
        }
        None
    }

    /// Discards deferred channel instance records for `gpu` on runtime deactivation so
    /// blocks from an old runtime generation can never enter a reactivated engine's free list.
    pub fn clear_deferred_instances(&mut self, gpu: u32) {
        for slot in self.deferred_instances.iter_mut() {
            if slot.is_some_and(|d| d.gpu == gpu) {
                *slot = None;
            }
        }
    }

    /// Drops the pin of UVM retain `retained` and recycles any retired instance block
    /// through `engine` once the last pin on `(gpu, address)` ends.
    pub fn uvm_unpin_with_engine(&mut self, engine: &mut dyn Engine, retained: u64) {
        if let Some((gpu, ch_id, inst)) = self.uvm_unpin(retained) {
            engine.instance_free(gpu, ch_id, inst);
        }
    }

    fn uvm_pinned(&self, gpu: u32, address: u64) -> bool {
        self.uvm_pins
            .iter()
            .flatten()
            .any(|p| p.gpu == gpu && p.address == address)
    }

    pub fn group(&self, client: u32, handle: u32) -> Option<Group> {
        self.groups
            .iter()
            .flatten()
            .find(|group| group.client == client && group.handle == handle)
            .copied()
    }
    fn group_mut(&mut self, client: u32, handle: u32) -> Option<&mut Group> {
        self.groups
            .iter_mut()
            .flatten()
            .find(|group| group.client == client && group.handle == handle)
    }
    pub fn share(&self, client: u32, handle: u32) -> Option<Share> {
        self.shares
            .iter()
            .flatten()
            .find(|share| share.client == client && share.handle == handle)
            .copied()
    }
    #[inline]
    pub fn channel_userd(&self, client: u32, handle: u32) -> Option<(u32, u64, Aperture)> {
        self.channels
            .iter()
            .flatten()
            .find(|c| !c.retire_pending && c.client == client && c.handle == handle)
            .map(|c| (c.gpu, c.userd, c.userd_aperture))
    }

    /// Whether the channel at instance `inst` on `gpu` is `faulting` or a channel of
    /// the same group (FECS loads a TSG context through any member's instance block).
    pub fn same_group_instance(&self, gpu: u32, inst: u64, faulting: u64) -> bool {
        if inst == faulting {
            return true;
        }
        let find = |addr: u64| {
            self.channels
                .iter()
                .flatten()
                .find(|ch| ch.gpu == gpu && ch.instance.address == addr)
                .map(|ch| (ch.client, ch.group))
        };
        match (find(inst), find(faulting)) {
            (Some(a), Some(b)) => a == b && a.1 != 0,
            _ => false,
        }
    }

    #[inline(always)]
    pub fn channel(&self, client: u32, handle: u32) -> Option<Channel> {
        self.channels
            .iter()
            .flatten()
            .find(|channel| {
                !channel.retire_pending && channel.client == client && channel.handle == handle
            })
            .copied()
    }
    fn channel_mut(&mut self, client: u32, handle: u32) -> Option<&mut Channel> {
        self.channels.iter_mut().flatten().find(|channel| {
            !channel.retire_pending && channel.client == client && channel.handle == handle
        })
    }
    pub fn object(&self, client: u32, handle: u32) -> Option<Object> {
        self.objects
            .iter()
            .flatten()
            .find(|object| object.client == client && object.handle == handle)
            .copied()
    }
    /// Member channels of a group, in the order they joined (`pChanList`).
    fn members(&self, client: u32, group: u32) -> impl Iterator<Item = &Channel> + '_ {
        self.channels.iter().flatten().filter(move |channel| {
            !channel.retire_pending && channel.client == client && channel.group == group
        })
    }
    pub fn member_count(&self, client: u32, group: u32) -> usize {
        self.members(client, group).count()
    }

    /// `++OBJSYS.currentChannelUniqueId` (`lock xadd` at `_nv039920rm`+0x190).
    fn next_unique(&mut self) -> u32 {
        self.unique = self.unique.wrapping_add(1);
        self.unique
    }

    /// `kfifoChidMgrAllocChannelGroupHwID_IMPL`: the least unused group id.
    fn allocate_group_id(&self, gpu: u32, kernel: &KernelIds) -> Option<u32> {
        (0..kernel.channels).find(|id| {
            !(*id < 64 && kernel.groups >> id & 1 != 0)
                && !self
                    .groups
                    .iter()
                    .flatten()
                    .any(|group| group.gpu == gpu && group.id == *id)
                && !self
                    .channels
                    .iter()
                    .flatten()
                    .any(|ch| ch.gpu == gpu && ch.retire_pending && ch.group_id == *id)
        })
    }

    /// `kfifoChidMgrAllocChid_IMPL` on the global heap, GROW_UP with owner isolation: the
    /// lowest free id whose block of [`CHID_BLOCK`] ids is free or holds only channels of
    /// the same isolation id. `owner_of` gives the isolation id of a client.
    fn allocate_channel_id(
        &self,
        gpu: u32,
        owner: IsolationId,
        userd_owner: UserdFileOwner,
        kernel: &KernelIds,
        owner_of: &dyn Fn(u32) -> Option<u64>,
        engine: &dyn Engine,
    ) -> Option<u32> {
        let mut id = 0;
        while id < kernel.channels {
            let block = id / CHID_BLOCK;
            let foreign = !engine.userd_block_available(gpu, block, userd_owner.0)
                || (block < 64 && kernel.channel_blocks >> block & 1 != 0)
                || self.channels.iter().flatten().any(|channel| {
                    channel.gpu == gpu
                        && channel.id / CHID_BLOCK == block
                        && owner_of(channel.client) != Some(owner.0)
                });
            if foreign {
                id = (block + 1) * CHID_BLOCK;
                continue;
            }
            let used = self
                .channels
                .iter()
                .flatten()
                .any(|channel| channel.gpu == gpu && channel.id == id);
            if !used {
                return Some(id);
            }
            id += 1;
        }
        None
    }

    /// 0xa06c `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` (20 bytes): hObjectError,
    /// hObjectEccError, hVASpace, engineType, bIsCallingContextVgpuPlugin.
    pub fn group_alloc(
        &mut self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        request: &GroupRequest,
    ) -> NvStatus {
        let params = request.params;
        if params.len() < GROUP_PARAMS {
            return status::INVALID_ARGUMENT;
        }
        let (space_handle, engine_type) = (word(params, 8), word(params, 12));
        // Without MIG a graphics engine other than GR0 is refused. (The type is stored,
        // and an invalid one refused, only with per-runlist channel RAM, which a GV100
        // does not have: KernelFifo+0x44a is 0.)
        if (ENGINE_GR0 + 1..=ENGINE_GR7).contains(&engine_type) {
            return status::INVALID_ARGUMENT;
        }
        // The address space is looked up when the device is not in MULTIPLE_VASPACES mode
        // or a handle is given; no space is INVALID_STATE.
        let space = if request.va_mode != 2 || space_handle != 0 {
            match resolver.space(request.client, space_handle) {
                Ok(space) => Some(space.handle),
                Err(status) => return status,
            }
        } else {
            None
        };
        if !engine.present(request.gpu) {
            return status::NOT_SUPPORTED;
        }
        // kchangrpInit: group id, default timeslice, the heaps, the method buffers, the
        // unique id.
        let kernel = engine.kernel_ids(request.gpu);
        let Some(id) = self.allocate_group_id(request.gpu, &kernel) else {
            // `_nv040225rm` with a full bitmap.
            return status::NO_FREE_FIFOS;
        };
        let Some(slot_idx) = self.groups.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let method_buffers = match engine.method_buffers_alloc(request.gpu, id) {
            Ok(buffers) => buffers,
            Err(status) => return status,
        };
        // kfifoGetDefaultRunlist of a NULL engine type is the graphics runlist.
        let runlist = engine
            .engine_runlist(request.gpu, ENGINE_GR0)
            .unwrap_or(u32::MAX);
        // The internal children: class 0x93, then class 0x90 (KernelGraphicsContext).
        let (Some(context), Some(graphics_context)) = (
            (request.internal)(request.handle, CLASS_GROUP_CONTEXT),
            (request.internal)(request.handle, CLASS_GRAPHICS_CONTEXT),
        ) else {
            engine.method_buffers_free(request.gpu, id);
            engine.method_buffers_reuse(request.gpu, method_buffers);
            return status::INSUFFICIENT_RESOURCES;
        };
        let unique_id = self.next_unique();
        self.groups[slot_idx] = Some(Group {
            client: request.client,
            handle: request.handle,
            gpu: request.gpu,
            space,
            error_notifier: word(params, 0),
            engine_param: engine_type,
            id,
            unique_id,
            runlist,
            runlist_assigned: false,
            timeslice_us: DEFAULT_TIMESLICE_US,
            interleave_level: 1, // NVA06C_CTRL_INTERLEAVE_LEVEL_MEDIUM
            legacy: false,
            subcontexts: 0,
            method_buffers,
            context,
            graphics_context,
            legacy_shares: [0; 2],
            in_use: false,
            schedule_pending: false,
        });
        status::OK
    }

    /// `kchangrpapiDestruct_IMPL` after its channels are gone: `kchangrpDestroy`.
    pub fn group_free(&mut self, engine: &mut dyn Engine, client: u32, handle: u32) {
        let Some(slot) = self.groups.iter_mut().find(|slot| {
            slot.is_some_and(|group| group.client == client && group.handle == handle)
        }) else {
            return;
        };
        let group = slot.take().expect("slot is live");
        // Keep the group's fault method buffers mapped until every unretired
        // member channel has confirmed retirement so CE_SHIM cannot fault or
        // alias recycled BAR2 slots while a bound channel is still draining.
        let has_unretired_member = self
            .channels
            .iter()
            .flatten()
            .any(|ch| ch.gpu == group.gpu && ch.retire_pending && ch.group_id == group.id);
        if !has_unretired_member {
            engine.method_buffers_free(group.gpu, group.id);
            engine.method_buffers_reuse(group.gpu, group.method_buffers);
        }
    }

    /// `kctxshareInitCommon_IMPL`: the subcontext id of a share with these flags.
    fn allocate_veid(group: &mut Group, flags: u32, requested: u32) -> Result<u32, NvStatus> {
        let limit = if group.legacy {
            LEGACY_SUBCONTEXTS
        } else {
            MAX_SUBCONTEXTS
        };
        let free = |veid: u32| veid < limit && group.subcontexts >> veid & 1 == 0;
        let veid = match flags {
            SHARE_SYNC => free(0).then_some(0),
            SHARE_ASYNC => (0..limit).rev().find(|veid| free(*veid)),
            SHARE_SPECIFIED => free(requested).then_some(requested),
            // Grows up from 1; when that range is full the whole heap is tried.
            SHARE_ASYNC_PREFER_LOWER => (1..limit)
                .find(|veid| free(*veid))
                .or_else(|| free(0).then_some(0)),
            _ => return Err(status::INVALID_ARGUMENT),
        };
        // eheapAlloc's failure status.
        let veid = veid.ok_or(status::NO_MEMORY)?;
        group.subcontexts |= 1 << veid;
        Ok(veid)
    }

    /// 0x9067 `NV_CTXSHARE_ALLOCATION_PARAMETERS` (12 bytes): hVASpace, flags, subctxId
    /// (written back).
    pub fn share_alloc(
        &mut self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        request: &mut ShareRequest,
    ) -> NvStatus {
        if request.params.len() < SHARE_PARAMS {
            return status::INVALID_ARGUMENT;
        }
        // CliGetChannelGroup.
        let Some(group) = self.group(request.client, request.parent) else {
            return status::INVALID_OBJECT_HANDLE;
        };
        let (space_handle, flags, requested) = (
            word(request.params, 0),
            word(request.params, 4),
            word(request.params, 8),
        );
        // A legacy-mode group uses its own space, any other the handle or the device's
        // default; no space is INVALID_STATE.
        let space = if group.legacy {
            match group.space {
                Some(handle) => resolver.space(request.client, handle),
                None => Err(status::INVALID_STATE),
            }
        } else {
            resolver.space(request.client, space_handle)
        };
        let space = match space {
            Ok(space) => space,
            Err(status) => return status,
        };
        // kctxshareInitCommon: an externally owned space must have its page directory.
        if space.space.externally_owned && space.directory.is_none() {
            return status::INVALID_STATE;
        }
        if flags > SHARE_ASYNC_PREFER_LOWER {
            return status::INVALID_ARGUMENT;
        }
        if !engine.present(group.gpu) {
            return status::NOT_SUPPORTED;
        }
        let Some(slot_idx) = self.shares.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let veid = {
            let group = self
                .group_mut(request.client, request.parent)
                .expect("found above");
            match Self::allocate_veid(group, flags, requested) {
                Ok(veid) => veid,
                Err(status) => return status,
            }
        };
        if self.member_count(request.client, request.parent) != 0 {
            // kctxshareInit_HAL `_nv040058rm` for a group that already has channels: the
            // group is taken off the hardware and every channel's instance block gets the
            // new subcontext entry (REA notes Q4.4, step 3b; pseudocode only). Not
            // implemented; the workload makes its context share before its channels.
            if let Some(group) = self.group_mut(request.client, request.parent) {
                group.subcontexts &= !(1 << veid);
            }
            return status::NOT_SUPPORTED;
        }
        self.shares[slot_idx] = Some(Share {
            client: request.client,
            handle: request.handle,
            group: request.parent,
            space: space.handle,
            veid,
            flags,
        });
        // ASYNC_PREFER_LOWER reports in bit 31 that the id is below
        // kfifoGetMaxLowerSubcontext, which on a GV100 is the subcontext count
        // (`_nv040317rm`), so the bit is always set.
        let reply = if flags == SHARE_ASYNC_PREFER_LOWER {
            veid | 0x8000_0000
        } else {
            veid
        };
        put(request.params, 8, reply);
        status::OK
    }

    /// `kctxshareapiDestruct`: the subcontext id returns to the group's heap.
    pub fn share_free(&mut self, client: u32, handle: u32) {
        let Some(slot) = self.shares.iter_mut().find(|slot| {
            slot.is_some_and(|share| share.client == client && share.handle == handle)
        }) else {
            return;
        };
        let share = slot.take().expect("slot is live");
        if let Some(group) = self.group_mut(client, share.group) {
            group.subcontexts &= !(1 << share.veid);
        }
    }

    /// The error notifier of a new channel: `hObjectError` or the group's, looked up as
    /// a Memory object. A handle that names no usable memory leaves the channel without
    /// a notifier (the original only asserts), except non-contiguous scattered video memory
    /// which is explicitly rejected so notifications are never silently dropped.
    fn notifier(
        resolver: &dyn Resolver,
        client: u32,
        handle: u32,
    ) -> Result<Option<Notifier>, NvStatus> {
        if handle == 0 {
            return Ok(None);
        }
        let Some(memory) = resolver.memory(client, handle) else {
            return Ok(None);
        };
        match memory.backing {
            Backing::System {
                pages,
                kernel_mapped,
                ..
            } => Ok(Some(Notifier {
                memory: handle,
                pages,
                video: None,
                size: memory.size,
                kernel_mapped,
            })),
            Backing::Video {
                offset,
                scatter_id: 0,
                ..
            } => Ok(Some(Notifier {
                memory: handle,
                pages: 0,
                video: Some(offset),
                size: memory.size,
                kernel_mapped: false,
            })),
            Backing::Video { .. } => Err(status::NOT_SUPPORTED),
            // Virtual memory with a kernel-mapped DMA mapping is not established here.
            _ => Ok(None),
        }
    }

    /// 0xc36f `NV_CHANNEL_ALLOC_PARAMS` (368 bytes). `owner_of` gives the isolation id of
    /// a client (the file it was allocated through).
    // Out of line, like `object_alloc`: inlined into `construct` it breaks the 1024-byte stack bound.
    #[inline(never)]
    pub fn channel_alloc(
        &mut self,
        engine: &mut dyn Engine,
        os: &mut dyn OsMemory,
        resolver: &dyn Resolver,
        owner_of: &dyn Fn(u32) -> Option<u64>,
        request: &mut ChannelRequest,
    ) -> NvStatus {
        if request.params.len() < CHANNEL_PARAMS {
            return status::INVALID_ARGUMENT;
        }
        let flags = word(request.params, 0x14);
        // CHANNEL_TYPE must be PHYSICAL.
        if flags & CHANNEL_FLAG_TYPE != 0 {
            return status::NOT_SUPPORTED;
        }
        // The unique id is taken before anything else can fail; it is written back only
        // when construction succeeds (RM only copies out params on NV_OK).
        let cid = self.next_unique();
        let (error, share_handle, space_handle) = (
            word(request.params, 0),
            word(request.params, 0x18),
            word(request.params, 0x1c),
        );
        if share_handle != 0 && space_handle != 0 {
            return status::INVALID_ARGUMENT;
        }
        if !request.parent_is_group && share_handle != 0 {
            return status::INVALID_ARGUMENT;
        }
        if request.parent_is_group && space_handle != 0 {
            return status::INVALID_ARGUMENT;
        }
        let scg_type = flags >> CHANNEL_FLAG_THREAD_SHIFT & 3;
        let runqueue = (flags >> CHANNEL_FLAG_RUNQUEUE_SHIFT & 1) as u8;
        // kfifoValidateSCGTypeAndRunqueue_GP102: THREAD_ONE (compute) requires runqueue 1.
        if scg_type == 1 && runqueue != 1 {
            return status::INVALID_ARGUMENT;
        }
        let flag_3b0 = flags & CHANNEL_FLAG_3B0 != 0;
        let (group_handle, rm_group) = if request.parent_is_group {
            (request.parent, 0)
        } else {
            if !engine.present(request.gpu) {
                return status::NOT_SUPPORTED;
            }
            let Some(rm_group) = (request.internal)(request.parent, CLASS_GROUP) else {
                return status::INSUFFICIENT_RESOURCES;
            };
            let mut group_params = [0u8; GROUP_PARAMS];
            put(&mut group_params, 0, error);
            put(&mut group_params, 8, space_handle);
            put(&mut group_params, 12, word(request.params, 0x16c));
            let result = self.group_alloc(
                engine,
                resolver,
                &GroupRequest {
                    client: request.client,
                    handle: rm_group,
                    gpu: request.gpu,
                    va_mode: request.va_mode,
                    params: &group_params,
                    internal: request.internal,
                },
            );
            if result != status::OK {
                return result;
            }
            (rm_group, rm_group)
        };
        let cleanup_rm_group = |table: &mut Self, engine: &mut dyn Engine| {
            if rm_group != 0 {
                if let Some(g) = table.group(request.client, rm_group) {
                    for s in g.legacy_shares {
                        if s != 0 {
                            table.share_free(request.client, s);
                        }
                    }
                }
                table.group_free(engine, request.client, rm_group);
            }
        };
        let Some(group) = self.group(request.client, group_handle) else {
            cleanup_rm_group(self, engine);
            return status::INVALID_STATE;
        };
        let notifier = match Self::notifier(
            resolver,
            request.client,
            if error != 0 {
                error
            } else {
                group.error_notifier
            },
        ) {
            Ok(notifier) => notifier,
            Err(st) => {
                cleanup_rm_group(self, engine);
                return st;
            }
        };
        // A group that has channels keeps its subcontext mode.
        let members = self.member_count(request.client, group_handle);
        // Pascal's six-bit TSG length is checked before allocating a CHID
        // or modifying any channel/runlist state.
        let max_members = if request.class == CLASS_CHANNEL_PASCAL {
            63
        } else {
            MAX_GROUP_CHANNELS
        };
        if members >= max_members {
            cleanup_rm_group(self, engine);
            return status::INSUFFICIENT_RESOURCES;
        }
        if members != 0 && group.legacy != (share_handle == 0) {
            cleanup_rm_group(self, engine);
            return status::INVALID_ARGUMENT;
        }
        if !engine.present(request.gpu) {
            cleanup_rm_group(self, engine);
            return status::NOT_SUPPORTED;
        }
        let (veid, space, share_handle) = if share_handle != 0 {
            // clientGetResourceRefByType, then the parent test.
            let Some(share) = self.share(request.client, share_handle) else {
                cleanup_rm_group(self, engine);
                return if resolver.exists(request.client, share_handle) {
                    status::INVALID_OBJECT_HANDLE
                } else {
                    status::OBJECT_NOT_FOUND
                };
            };
            if share.group != group_handle {
                cleanup_rm_group(self, engine);
                return status::INVALID_OBJECT_PARENT;
            }
            (
                share.veid,
                resolver.space(request.client, share.space).ok(),
                share_handle,
            )
        } else {
            let space = group
                .space
                .and_then(|handle| resolver.space(request.client, handle).ok());
            let legacy_shares = if group.legacy {
                group.legacy_shares
            } else {
                // kchangrpapiSetLegacyMode: needs an empty subcontext heap; it allocates
                // the SYNC and the ASYNC share in the group's space as internal children
                // of the group, and the group stays in legacy mode whatever happens to
                // this channel afterwards.
                if group.subcontexts != 0 {
                    cleanup_rm_group(self, engine);
                    return status::INVALID_STATE;
                }
                let Some(space) = space else {
                    // kchangrpapiSetLegacyMode calls pRmApi->Alloc(0x9067) for the sync
                    // share before kctxshareapiConstruct discovers there is no space.
                    let _ = (request.internal)(group_handle, CLASS_SHARE);
                    cleanup_rm_group(self, engine);
                    return status::INVALID_STATE;
                };
                if space.space.externally_owned && space.directory.is_none() {
                    let _ = (request.internal)(group_handle, CLASS_SHARE);
                    cleanup_rm_group(self, engine);
                    return status::INVALID_STATE;
                }
                let (Some(sync), Some(asynchronous)) = (
                    (request.internal)(group_handle, CLASS_SHARE),
                    (request.internal)(group_handle, CLASS_SHARE),
                ) else {
                    cleanup_rm_group(self, engine);
                    return status::INSUFFICIENT_RESOURCES;
                };
                for (handle, veid) in [(sync, 0), (asynchronous, 1)] {
                    if self
                        .shares
                        .insert(Share {
                            client: request.client,
                            handle,
                            group: group_handle,
                            space: space.handle,
                            veid,
                            flags: veid,
                        })
                        .is_none()
                    {
                        self.share_free(request.client, sync);
                        cleanup_rm_group(self, engine);
                        return status::INSUFFICIENT_RESOURCES;
                    }
                }
                let group = self
                    .group_mut(request.client, group_handle)
                    .expect("found above");
                group.legacy = true;
                group.subcontexts = (1 << LEGACY_SUBCONTEXTS) - 1;
                group.legacy_shares = [sync, asynchronous];
                [sync, asynchronous]
            };
            let thread = usize::from(flags >> CHANNEL_FLAG_THREAD_SHIFT & 3 != SHARE_SYNC);
            (thread as u32, space, legacy_shares[thread])
        };
        let legacy = self
            .group(request.client, group_handle)
            .is_some_and(|group| group.legacy);
        // pVAS of the share.
        let Some(space) = space else {
            cleanup_rm_group(self, engine);
            return status::INVALID_OBJECT;
        };
        let directory = if let Some(dir) = space.directory {
            dir
        } else if !space.space.externally_owned {
            let Some(pdb) = engine.default_page_dir(request.gpu) else {
                cleanup_rm_group(self, engine);
                return status::NOT_SUPPORTED;
            };
            PageDir {
                address: pdb,
                entries: 0,
                sysmem: false,
            }
        } else {
            cleanup_rm_group(self, engine);
            return status::NOT_SUPPORTED;
        };
        // kchannelAllocHwID.
        let kernel = engine.kernel_ids(request.gpu);
        let Some(id) = self.allocate_channel_id(
            request.gpu,
            request.owner,
            request.userd_owner,
            &kernel,
            owner_of,
            engine,
        ) else {
            cleanup_rm_group(self, engine);
            return status::NO_MEMORY;
        };
        // kchannelCreateUserdMemDesc_GV100 (Volta requires client-allocated hUserdMemory;
        // Maxwell/Pascal allocate 512-byte BAR1 USERD slots internally when hUserdMemory == 0).
        let userd_memory = word(request.params, 0x20);
        let userd_offset = quad(request.params, 0x40);
        let mut pascal_bar1_userd = false;
        let (base, userd, userd_aperture, userd_memory, userd_pages, userd_sysmem) =
            if userd_memory == 0 {
                if matches!(request.class, CLASS_CHANNEL_MAXWELL | CLASS_CHANNEL_PASCAL) {
                    let slot_off = u64::from(id) * (fifo::USERD_BYTES as u64);
                    let (base, userd) = if request.class == CLASS_CHANNEL_PASCAL {
                        match engine.pascal_userd_slot(request.gpu, id) {
                            Ok(Some(slot)) => {
                                pascal_bar1_userd = true;
                                slot
                            }
                            Ok(None) => (slot_off, slot_off),
                            Err(error) => {
                                cleanup_rm_group(self, engine);
                                return error;
                            }
                        }
                    } else {
                        (slot_off, slot_off)
                    };
                    (base, userd, Aperture::Video, 0, 0, None)
                } else {
                    cleanup_rm_group(self, engine);
                    return status::NOT_SUPPORTED;
                }
            } else {
                let Some(memory) = resolver.memory(request.client, userd_memory) else {
                    cleanup_rm_group(self, engine);
                    return status::OBJECT_NOT_FOUND;
                };
                let slot_offset = userd_offset & !0x1ff;
                let in_bounds = userd_offset
                    .checked_add(fifo::USERD_BYTES as u64)
                    .is_some_and(|end| end <= memory.size);
                match memory.backing {
                    Backing::Video {
                        offset: base,
                        scatter_id: 0,
                        ..
                    } => {
                        let Some(addr) = base.checked_add(userd_offset) else {
                            cleanup_rm_group(self, engine);
                            return status::INVALID_ADDRESS;
                        };
                        if !in_bounds {
                            cleanup_rm_group(self, engine);
                            return status::INVALID_ARGUMENT;
                        }
                        (base, addr & !0x1ff, Aperture::Video, memory.handle, 0, None)
                    }
                    Backing::System {
                        pages,
                        kernel_mapped,
                        ..
                    } if request.allow_sysmem_userd => {
                        if !in_bounds {
                            cleanup_rm_group(self, engine);
                            return status::INVALID_ARGUMENT;
                        }
                        let page_dma = match os.page_dma(request.gpu, pages, slot_offset >> 12) {
                            Ok(dma) => dma,
                            Err(status) => {
                                cleanup_rm_group(self, engine);
                                return status;
                            }
                        };
                        if page_dma & 0xfff != 0 {
                            cleanup_rm_group(self, engine);
                            return status::INVALID_ADDRESS;
                        }
                        let Some(addr) = page_dma.checked_add(slot_offset & 0xfff) else {
                            cleanup_rm_group(self, engine);
                            return status::INVALID_ADDRESS;
                        };
                        (
                            0,
                            addr,
                            Aperture::SystemCoherent,
                            memory.handle,
                            pages,
                            Some(SysmemUserd {
                                pages,
                                offset: slot_offset,
                                size: memory.size,
                                kernel_mapped,
                            }),
                        )
                    }
                    _ => {
                        cleanup_rm_group(self, engine);
                        // USERD in system memory (except GV11B unified sysmem) or non-contiguous video memory is not supported.
                        return status::NOT_SUPPORTED;
                    }
                }
            };
        if pascal_bar1_userd
            && !self.channels.iter().flatten().any(|channel| {
                channel.gpu == request.gpu && channel.id / CHID_BLOCK == id / CHID_BLOCK
            })
        {
            let cleared = engine.clear_pascal_userd_block(request.gpu, userd);
            if cleared != status::OK {
                cleanup_rm_group(self, engine);
                return cleared;
            }
        }
        let Ok(userd_words) = fifo::userd_words(userd & !0x1ff, userd_aperture) else {
            cleanup_rm_group(self, engine);
            return status::INVALID_ADDRESS;
        };
        let Some(slot_idx) = self.channels.alloc_slot() else {
            cleanup_rm_group(self, engine);
            return status::INSUFFICIENT_RESOURCES;
        };
        let instance = match engine.instance_alloc(request.gpu, id) {
            Ok(instance) => instance,
            Err(status) => {
                cleanup_rm_group(self, engine);
                return status;
            }
        };
        let gpfifo = quad(request.params, 8);
        let entries = word(request.params, 0x10);
        // The physical channel (class 0xc572, `_nv019338rm` -> `_nv019368rm`): an internal
        // child of this channel with a generated handle (`_nv039910rm` allocates it with
        // hParent = the channel), so the resource server frees it with the channel, after
        // the engine objects and before the channel itself.
        let Some(physical) = (request.internal)(request.handle, CLASS_PHYSICAL_CHANNEL) else {
            engine.instance_free(request.gpu, id, instance);
            cleanup_rm_group(self, engine);
            return status::INSUFFICIENT_RESOURCES;
        };
        // subDeviceId (+0x88): single-GPU device accepts 0 (broadcast) or 1 (subdevice 0).
        if word(request.params, 0x88) > 1 {
            engine.instance_free(request.gpu, id, instance);
            cleanup_rm_group(self, engine);
            return status::INVALID_ARGUMENT;
        }
        if !entries.is_power_of_two() {
            engine.channel_status(request.gpu, id);
            engine.instance_free(request.gpu, id, instance);
            cleanup_rm_group(self, engine);
            return status::INVALID_ARGUMENT;
        }
        let subcontexts = self
            .group(request.client, group_handle)
            .map_or(0, |group| group.subcontexts);
        let built = self.build_channel(
            engine,
            os,
            resolver,
            &Physical {
                client: request.client,
                group: &group,
                gpu: request.gpu,
                id,
                veid,
                runqueue,
                gpfifo,
                entries,
                instance,
                space: &space,
                directory,
                subcontexts,
                legacy,
                userd,
                userd_aperture,
                userd_sysmem,
                userd_words,
                acquire_timeout: flags & CHANNEL_FLAG_ACQUIRE_TIMEOUT != 0,
                privileged: request.admin,
            },
        );
        let roots = match built {
            Ok(roots) => roots,
            Err(error) => {
                engine.instance_free(request.gpu, id, instance);
                cleanup_rm_group(self, engine);
                return error;
            }
        };
        // A group that already has its runlist passes it on (kfifoRunlistSetId).
        self.channels[slot_idx] = Some(Channel {
            client: request.client,
            handle: request.handle,
            group: group_handle,
            gpu: request.gpu,
            id,
            cid,
            runlist: group.runlist,
            runlist_set: group.runlist_assigned,
            runqueue,
            veid,
            share: share_handle,
            space: space.handle,
            roots,
            notifier,
            pending_xid: None,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            userd_memory,
            internal_userd: userd_memory == 0,
            pascal_bar1_userd,
            userd_base: base,
            userd,
            userd_aperture,
            userd_pages,
            instance,
            gpfifo,
            entries,
            physical,
            context_bound: false,
            disables: 0,
            bound: false,
            enabled: false,
            on_runlist: false,
            runlist_removal_state: 0,
            enable_staged: false,
            flag_3b0,
            rm_group,
            group_id: group.id,
            retire_pending: false,
        });
        if group.in_use && !flag_3b0 {
            // `_nv019338rm` step 5: a channel that joins a group in use is scheduled by
            // `_nv019368rm` itself (`_nv028267rm(.., 1, 1, 0, 0, 0)`), unless phys+0x3b0.
            let result = self.schedule_joined(engine, request.client, request.handle);
            if result != status::OK {
                self.channel_free(engine, request.client, request.handle);
                return result;
            }
        }
        if request.admin {
            // kernel_channel.c:291: NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE (bit 5).
            put(request.params, 0x14, flags | (1 << 5));
        }
        put(request.params, 0x84, cid);
        // Reserved output fields: hPhysChannelGroup, internalFlags, the two notifier
        // descriptors, ProcessID, SubProcessID and the confidential-compute words.
        for byte in request.params[0xf0..0x168].iter_mut() {
            *byte = core::hint::black_box(0);
        }
        status::OK
    }

    /// Bind, enable, runlist membership and flush for one channel that joined a
    /// scheduled group.
    fn schedule_joined(&mut self, engine: &mut dyn Engine, client: u32, handle: u32) -> NvStatus {
        let Some(channel) = self.channel(client, handle) else {
            return status::INVALID_STATE;
        };
        if Self::is_graphics(engine, &channel) != Some(false) {
            // The runlist add `_nv028159rm` refuses a channel for which `_nv040004rm` is
            // false (0x40); that predicate was not read. A graphics channel cannot be
            // context-bound at this point, so its outcome here is not established.
            return status::NOT_SUPPORTED;
        }
        if channel.runlist == 0 && engine.gr_reset_in_flight(channel.gpu) {
            return status::BUSY_RETRY;
        }
        let Ok(word) = fifo::ccsr_binding(channel.instance.address, channel.instance.aperture)
        else {
            return status::INVALID_STATE;
        };
        let result = engine.bind(channel.gpu, channel.id, word);
        if result != status::OK {
            return result;
        }
        let result = engine.enable(channel.gpu, channel.id);
        if result != status::OK {
            return result;
        }
        if let Some(channel) = self.channel_mut(client, handle) {
            channel.bound = true;
            channel.enabled = true;
            channel.on_runlist = true;
            channel.enable_staged = true;
        }
        self.submit_runlist(engine, channel.gpu, channel.runlist)
    }

    /// The memory image of a new channel, in the order of `_nv019368rm` (each step
    /// compared with the executed original): the page-directory words and the subcontext
    /// table, the RAMFC, the USERD clear, the USERD words.
    #[inline(never)]
    fn build_channel(
        &mut self,
        engine: &mut dyn Engine,
        os: &mut dyn OsMemory,
        resolver: &dyn Resolver,
        physical: &Physical,
    ) -> Result<Option<usize>, NvStatus> {
        let gpu = physical.gpu;
        let instance = physical.instance;
        let base = PdbWords::new(&physical.directory, physical.space.space.fault_capable);
        let mut roots = DynVec::new();
        if !roots.try_push((physical.directory.address, physical.directory.sysmem)) {
            return Err(status::NO_MEMORY);
        }
        // `_nv019335rm` -> `_nv040832rm`.
        let result = engine.instance_begin(gpu, instance, Phase::Directory);
        if result != status::OK {
            return Err(result);
        }
        let shares = &self.shares;
        let group = physical.group;
        let dummy = engine.dummy_page(gpu);
        let mut space_of = |veid: u32| {
            if physical.legacy {
                return Ok((veid < LEGACY_SUBCONTEXTS).then_some(base));
            }
            if veid == physical.veid {
                return Ok(Some(base));
            }
            if physical.subcontexts >> veid & 1 == 0 {
                // The zombie-subcontext workaround: VEID 0 points at the dummy page
                // while no context share holds it.
                return Ok(dummy.filter(|_| veid == 0).map(image::dummy_words));
            }
            // Another context share of the group, in its own address space. (Not in
            // the executed cases.)
            let space = shares
                .iter()
                .flatten()
                .find(|share| {
                    share.client == physical.client
                        && share.group == group.handle
                        && share.veid == veid
                })
                .and_then(|share| resolver.space(physical.client, share.space).ok());
            let Some(SpaceInfo {
                directory: Some(directory),
                space,
                ..
            }) = space
            else {
                return Ok(None);
            };
            let root = (directory.address, directory.sysmem);
            if !roots.contains(&root) && !roots.try_push(root) {
                return Err(status::NO_MEMORY);
            }
            Ok(Some(PdbWords::new(&directory, space.fault_capable)))
        };
        let mut result = image::directory_words(base, physical.space.space.limit, &mut |op| {
            apply(engine, gpu, instance, op)
        });
        if result == status::OK {
            result =
                image::subcontext_words(&mut space_of, &mut |op| apply(engine, gpu, instance, op));
        }
        engine.instance_end(gpu, instance, Phase::Directory);
        if result != status::OK {
            return Err(result);
        }
        // `_nv028300rm`.
        let policy = engine.ramfc_policy(gpu);
        let parameters = RamfcParameters {
            gpfifo_va: physical.gpfifo,
            gpfifo_entries: physical.entries,
            channel_id: physical.id as u16,
            veid: physical.veid as u8,
            device_mask: 0,
            default_device: policy.subdevice,
            acquire_timeout_ms: 0,
            acquire_timeout_enabled: physical.acquire_timeout,
            privileged: physical.privileged,
            flag_3f9: policy.flag_3f9 || physical.privileged,
            engine_mode_84c: policy.engine_mode_84c,
            method_buffer: Some(group.method_buffers[usize::from(physical.runqueue)]),
        };
        let result = engine.instance_begin(gpu, instance, Phase::Ramfc);
        if result != status::OK {
            return Err(result);
        }
        let mut result = engine.instance_zero(gpu, instance, 0, image::RAMFC_BYTES);
        if result == status::OK {
            result = ramfc(&parameters, &mut |op| apply(engine, gpu, instance, op));
        }
        engine.instance_end(gpu, instance, Phase::Ramfc);
        if result != status::OK {
            return Err(result);
        }
        // `_nv040419rm`: never skipped for USERD in video memory; integrated sysmem USERD has no
        // BAR2 window so zero its slot via the kernel mapping before scheduling.
        if physical.userd_aperture == Aperture::Video {
            let result = engine.userd_clear(gpu, physical.userd, fifo::USERD_BYTES as u32);
            if result != status::OK {
                return Err(result);
            }
        } else if let Some(sysmem) = physical.userd_sysmem {
            static ZERO_USERD: [u8; fifo::USERD_BYTES] = [0u8; fifo::USERD_BYTES];
            let temp_map = !sysmem.kernel_mapped;
            if temp_map {
                os.kernel_map(gpu, sysmem.pages, sysmem.size)?;
            }
            let result = os.kernel_write(gpu, sysmem.pages, sysmem.offset, &ZERO_USERD);
            if temp_map {
                os.kernel_unmap(gpu, sysmem.pages);
            }
            if result != status::OK {
                return Err(result);
            }
        }
        // `_nv027749rm`.
        let result = engine.instance_begin(gpu, instance, Phase::Userd);
        if result != status::OK {
            return Err(result);
        }
        let result = engine.instance_write(
            gpu,
            instance,
            &[
                (0x08, physical.userd_words[0]),
                (0x0c, physical.userd_words[1]),
            ],
        );
        engine.instance_end(gpu, instance, Phase::Userd);
        if result != status::OK {
            return Err(result);
        }
        if roots.is_empty() {
            Ok(None)
        } else {
            self.roots.insert(roots).map(Some).ok_or(status::NO_MEMORY)
        }
    }

    /// Whether a channel's runlist is the graphics one (`kchannelGetEngine_GM107`: the
    /// engine of the channel's runlist; `IS_GR`).
    fn is_graphics(engine: &mut dyn Engine, channel: &Channel) -> Option<bool> {
        engine
            .engine_runlist(channel.gpu, ENGINE_GR0)
            .map(|runlist| runlist == channel.runlist)
    }

    /// `kfifoRunlistSetId_GM107`: fixes the runlist of a channel and, for the first
    /// channel or an unassigned group, of its group.
    fn set_runlist(&mut self, client: u32, channel: u32, runlist: u32) -> NvStatus {
        let Some(current) = self.channel(client, channel) else {
            return status::INVALID_ARGUMENT;
        };
        if current.runlist_set && current.runlist != runlist {
            return status::INVALID_STATE;
        }
        let members = self.member_count(client, current.group);
        if let Some(group) = self.group_mut(client, current.group) {
            if members == 1 || !group.runlist_assigned {
                group.runlist = runlist;
                group.runlist_assigned = true;
            } else if group.runlist != runlist {
                return status::INVALID_STATE;
            }
        }
        let channel = self.channel_mut(client, channel).expect("found above");
        channel.runlist = runlist;
        channel.runlist_set = true;
        status::OK
    }

    /// 0xc3c0 and 0xc3b5: `chandesConstruct_IMPL`, then the class constructor.
    #[inline(never)]
    pub fn object_alloc(
        &mut self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        request: &ObjectRequest,
    ) -> NvStatus {
        let Some((ch_gpu, ch_group, ch_id, ch_veid, ch_instance, ch_space)) = self
            .channels
            .iter()
            .flatten()
            .find(|c| c.client == request.client && c.handle == request.parent)
            .map(|c| (c.gpu, c.group, c.id, c.veid, c.instance, c.space))
        else {
            return status::INVALID_OBJECT_PARENT;
        };
        // The class descriptor: 0xc3b5 is chosen by its parameters
        // (`kceGetEngineDescFromAllocParams`), 0xc3c0 by the class alone.
        let (descriptor, engine_type) = match request.class {
            c if is_copy_class(c) && request.params.len() >= 8 => {
                let (version, value) = (word(request.params, 0), word(request.params, 4));
                let index = match version {
                    // The field is the copy-engine index.
                    0 => value,
                    // The field is an NV2080 engine type: COPY0..COPY19 (9..=28) or
                    // COMP_DECOMP_COPY0..19 (0x40..=0x53); anything else is ENG_INVALID.
                    1 => {
                        if (ENGINE_COPY0..ENGINE_COPY0 + 20).contains(&value) {
                            value - ENGINE_COPY0
                        } else if (0x40..0x40 + 20).contains(&value) {
                            value - 0x40
                        } else {
                            return status::INVALID_CLASS;
                        }
                    }
                    _ => return status::INVALID_CLASS,
                };
                if index > 0xff {
                    return status::INVALID_CLASS;
                }
                (ENGDESC_COPY | index, ENGINE_COPY0 + index)
            }
            // Without full parameters the class is looked up by its id alone
            // (gpuGetClassByClassId), which selects CE0.
            c if is_copy_class(c) => (ENGDESC_COPY, ENGINE_COPY0),
            c if is_gr_class(c) => (ENGDESC_GR0, ENGINE_GR0),
            CLASS_NVDEC_GM107 | CLASS_NVDEC_GP104 | CLASS_NVDEC => {
                let instance = if request.params.len() >= 12 {
                    word(request.params, 8)
                } else {
                    0
                };
                if instance > 0xff {
                    return status::INVALID_CLASS;
                }
                (ENGDESC_NVDEC | instance, ENGINE_NVDEC0 + instance)
            }
            CLASS_NVENC_GM107 | CLASS_NVENC_GP104 | CLASS_NVENC => {
                let instance = if request.params.len() >= 12 {
                    word(request.params, 8)
                } else {
                    0
                };
                if instance > 0xff {
                    return status::INVALID_CLASS;
                }
                (ENGDESC_NVENC | instance, ENGINE_NVENC0 + instance)
            }
            _ => return status::INVALID_CLASS,
        };
        if !(request.class_on)(request.class, descriptor) {
            return status::INVALID_CLASS;
        }
        // GM107 and GP104 advertise these classes, but have no supported video constructor.
        if matches!(
            request.class,
            CLASS_NVDEC_GM107 | CLASS_NVENC_GM107 | CLASS_NVDEC_GP104 | CLASS_NVENC_GP104
        ) {
            return status::NOT_SUPPORTED;
        }
        // kfifoRunlistSetIdByEngine.
        let Some(runlist) = engine.engine_runlist(ch_gpu, engine_type) else {
            return status::INVALID_ARGUMENT;
        };
        // A group in subcontext mode (!legacy) only accepts engines on the graphics runlist.
        if self
            .group(request.client, ch_group)
            .is_some_and(|group| !group.legacy)
            && engine.engine_runlist(ch_gpu, ENGINE_GR0) != Some(runlist)
        {
            return status::INVALID_ARGUMENT;
        }
        let Some(slot_idx) = self.objects.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let result = self.set_runlist(request.client, request.parent, runlist);
        if result != status::OK {
            return result;
        }
        if is_gr_class(request.class) {
            let Some(group) = self.group(request.client, ch_group) else {
                return status::INVALID_STATE;
            };
            let first_in_group = !self.objects.iter().flatten().any(|object| {
                object.client == request.client
                    && is_gr_class(object.class)
                    && self
                        .channels
                        .iter()
                        .flatten()
                        .find(|other| {
                            other.client == request.client && other.handle == object.channel
                        })
                        .is_some_and(|other| other.group == ch_group)
            });
            let external_space = resolver
                .space(request.client, ch_space)
                .is_ok_and(|space| space.space.externally_owned);
            let result = engine.gr_object_alloc(
                ch_gpu,
                &GrObject {
                    group: group.id,
                    channel: ch_id,
                    veid: ch_veid,
                    instance: ch_instance,
                    external_space,
                    first_in_group,
                },
            );
            if result != status::OK {
                return result;
            }
        } else if request.class == CLASS_NVDEC || request.class == CLASS_NVENC {
            let result =
                engine.video_object_alloc(ch_gpu, ch_id, runlist, ch_instance, request.class);
            if result != status::OK {
                return result;
            }
        }
        self.objects[slot_idx] = Some(Object {
            client: request.client,
            handle: request.handle,
            channel: request.parent,
            class: request.class,
            engine_descriptor: descriptor,
            engine: engine_type,
        });
        status::OK
    }

    pub fn object_free(
        &mut self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        client: u32,
        handle: u32,
    ) {
        let Some(slot) = self.objects.iter_mut().find(|slot| {
            slot.is_some_and(|object| object.client == client && object.handle == handle)
        }) else {
            return;
        };
        let object = slot.take().expect("slot is live");
        let Some(channel) = self.channel(client, object.channel) else {
            return;
        };
        if !is_gr_class(object.class) {
            // kcectxDestruct -> chandesIsolateOnDestruct.
            engine.channel_idle(channel.gpu, channel.id);
            return;
        }
        let Some(group) = self.group(client, channel.group) else {
            return;
        };
        let last = !self.objects.iter().flatten().any(|other| {
            other.client == client
                && is_gr_class(other.class)
                && self
                    .channel(client, other.channel)
                    .is_some_and(|member| member.group == channel.group)
        });
        engine.gr_object_free(
            channel.gpu,
            &GrObject {
                group: group.id,
                channel: channel.id,
                veid: channel.veid,
                instance: channel.instance,
                external_space: resolver
                    .space(client, channel.space)
                    .is_ok_and(|space| space.space.externally_owned),
                first_in_group: last,
            },
        );
    }

    /// Encodes a TSG timeslice in microseconds into `(timeout, scale)` for the RAMRL
    /// TSG header (`kfifoChannelGroupSetTimeslice` / `_nv028183rm`).
    fn encode_timeslice(microseconds: u64) -> (u8, u8) {
        let mut timeout = microseconds;
        let mut scale = 0u8;
        while timeout > 0xff && scale < 15 {
            timeout >>= 1;
            scale += 1;
        }
        (timeout.min(0xff) as u8, scale)
    }

    /// Hardware runlist entry capacity for one 128 KiB GV100+ RAMRL buffer (`0x2_0000 / 16`).
    pub const MAX_RUNLIST_ENTRIES: usize = 0x2_0000 / 16;

    /// NVIDIA 580.178.04 (`ctrla06c.h`) per-TSG runlist repetition counts from the
    /// population of `LOW` (`L`) and `MEDIUM` (`M`) scheduled TSGs:
    /// - `LOW`: `1`
    /// - `MED`: `max(L, 1)`
    /// - `HIGH`: `(M + 1) * L` if `L > 0`, else `max(M, 1)`
    const fn interleave_multiplicities(
        low_count: usize,
        med_count: usize,
    ) -> (usize, usize, usize) {
        let low_mult = 1usize;
        let med_mult = if low_count > 0 { low_count } else { 1 };
        let high_mult = if low_count > 0 {
            med_count.saturating_add(1).saturating_mul(low_count)
        } else if med_count > 0 {
            med_count
        } else {
            1
        };
        (low_mult, med_mult, high_mult)
    }

    fn emit_runlist_group(
        &self,
        engine: &mut dyn Engine,
        gpu: u32,
        runlist: u32,
        group: &Group,
    ) -> NvStatus {
        let listed = |channel: &&Channel| channel.on_runlist && channel.runlist == runlist;
        let count = self
            .members(group.client, group.handle)
            .filter(listed)
            .count();
        let (timeout, scale) = Self::encode_timeslice(group.timeslice_us);
        let result = engine.runlist_group(
            gpu,
            image::runlist_header(timeout, scale, count as u32, group.id),
        );
        if result != status::OK {
            return result;
        }
        let mut prev_ch: Option<u32> = None;
        loop {
            let next_ch = self
                .members(group.client, group.handle)
                .filter(|ch| {
                    ch.on_runlist
                        && ch.runlist == runlist
                        && prev_ch.is_none_or(|prev| ch.id > prev)
                })
                .min_by_key(|ch| ch.id);
            let Some(channel) = next_ch else {
                break;
            };
            prev_ch = Some(channel.id);
            let Some(entry) = image::runlist_entry_with_aperture(
                channel.userd,
                channel.userd_aperture,
                channel.instance,
                channel.id,
                channel.runqueue,
            ) else {
                return status::INVALID_STATE;
            };
            let result = engine.runlist_channel(gpu, entry);
            if result != status::OK {
                return result;
            }
        }
        status::OK
    }

    fn record_runlist_interleave_mode(&self, gpu: u32, runlist: u32, mode: RunlistInterleaveMode) {
        if runlist >= 32 {
            return;
        }
        let bit = 1u32 << runlist;
        for slot in &self.runlist_fallbacks {
            let cur = slot.gpu.load(Ordering::Acquire);
            if cur == gpu
                || (cur == u32::MAX
                    && slot
                        .gpu
                        .compare_exchange(u32::MAX, gpu, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok())
            {
                if mode == RunlistInterleaveMode::UniformFallback {
                    slot.mask.fetch_or(bit, Ordering::AcqRel);
                } else {
                    slot.mask.fetch_and(!bit, Ordering::AcqRel);
                }
                return;
            }
        }
    }

    /// Returns `true` if the most recent confirmed runlist submission on `(gpu, runlist)` was
    /// forced into an unweighted uniform fallback due to runlist entry capacity.
    pub fn runlist_interleave_fallback(&self, gpu: u32, runlist: u32) -> bool {
        if runlist >= 32 {
            return false;
        }
        let bit = 1u32 << runlist;
        for slot in &self.runlist_fallbacks {
            if slot.gpu.load(Ordering::Acquire) == gpu {
                return (slot.mask.load(Ordering::Acquire) & bit) != 0;
            }
        }
        false
    }

    fn emit_runlist_from_scratch(
        engine: &mut dyn Engine,
        gpu: u32,
        group: &RunlistGroupScratch,
        channels: &[RunlistChannelScratch],
    ) -> NvStatus {
        let result = engine.runlist_group(gpu, group.header);
        if result != status::OK {
            return result;
        }
        let start = group.ch_start as usize;
        let end = start + (group.ch_len as usize);
        for ch in &channels[start..end] {
            let result = engine.runlist_channel(gpu, ch.entry);
            if result != status::OK {
                return result;
            }
        }
        status::OK
    }

    fn sort_channels_by_id(slice: &mut [RunlistChannelScratch]) {
        let mut i = 1usize;
        while i < slice.len() {
            let key = slice[i];
            let mut j = i;
            while j > 0 && slice[j - 1].ch_id > key.ch_id {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
            i += 1;
        }
    }

    fn sort_groups_uniform(slice: &mut [RunlistGroupScratch]) {
        let mut i = 1usize;
        while i < slice.len() {
            let key = slice[i];
            let mut j = i;
            while j > 0 && slice[j - 1].id > key.id {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
            i += 1;
        }
    }

    fn sort_groups_weighted(slice: &mut [RunlistGroupScratch]) {
        let mut i = 1usize;
        while i < slice.len() {
            let key = slice[i];
            let key_ord = (core::cmp::Reverse(key.interleave_level), key.id);
            let mut j = i;
            while j > 0
                && (
                    core::cmp::Reverse(slice[j - 1].interleave_level),
                    slice[j - 1].id,
                ) > key_ord
            {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
            i += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_runlist_scan(
        &self,
        engine: &mut dyn Engine,
        gpu: u32,
        runlist: u32,
        mode: RunlistInterleaveMode,
        low_count: usize,
        med_count: usize,
        high_count: usize,
        high_mult: usize,
    ) -> NvStatus {
        if mode != RunlistInterleaveMode::Weighted {
            let mut prev_id: Option<u32> = None;
            loop {
                let next_group = self
                    .groups
                    .iter()
                    .flatten()
                    .filter(|group| {
                        group.gpu == gpu
                            && prev_id.is_none_or(|prev| group.id > prev)
                            && self
                                .members(group.client, group.handle)
                                .any(|ch| ch.on_runlist && ch.runlist == runlist)
                    })
                    .min_by_key(|group| group.id);
                let Some(group) = next_group else {
                    break;
                };
                prev_id = Some(group.id);
                let result = self.emit_runlist_group(engine, gpu, runlist, group);
                if result != status::OK {
                    return result;
                }
            }
            return status::OK;
        }
        let (step, limit) = if high_count == 0 {
            if low_count == 0 {
                (1usize, 1usize)
            } else {
                (med_count + 1, high_mult)
            }
        } else {
            (1usize, high_mult)
        };
        let mut slot = 0usize;
        while slot < limit {
            let emit_med = (low_count > 0 && slot.is_multiple_of(med_count + 1))
                || (low_count == 0 && slot == 0);
            let emit_low = slot == 0;
            let mut prev_group: Option<(u8, u32)> = None;
            loop {
                let next_group = self
                    .groups
                    .iter()
                    .flatten()
                    .filter(|group| {
                        let level_active = match group.interleave_level {
                            0 => emit_low,
                            1 => emit_med,
                            _ => true,
                        };
                        group.gpu == gpu
                            && level_active
                            && prev_group.is_none_or(|(prev_il, prev_id)| {
                                (core::cmp::Reverse(group.interleave_level), group.id)
                                    > (core::cmp::Reverse(prev_il), prev_id)
                            })
                            && self
                                .members(group.client, group.handle)
                                .any(|ch| ch.on_runlist && ch.runlist == runlist)
                    })
                    .min_by_key(|group| (core::cmp::Reverse(group.interleave_level), group.id));
                let Some(group) = next_group else {
                    break;
                };
                prev_group = Some((group.interleave_level, group.id));
                let result = self.emit_runlist_group(engine, gpu, runlist, group);
                if result != status::OK {
                    return result;
                }
            }
            slot += step;
        }
        status::OK
    }

    fn submit_runlist_with_capacity_internal(
        &self,
        engine: &mut dyn Engine,
        gpu: u32,
        runlist: u32,
        max_entries: usize,
    ) -> (NvStatus, RunlistInterleaveMode, bool) {
        let max_entries = max_entries.min(engine.runlist_max_entries(gpu));
        let result = engine.runlist_begin(gpu, runlist);
        if result != status::OK {
            return (result, RunlistInterleaveMode::Uniform, false);
        }
        let prefix_entries = engine.runlist_prefix_entries(gpu, runlist);
        let mut min_il = u8::MAX;
        let mut max_il = 0u8;
        let mut low_count = 0usize;
        let mut med_count = 0usize;
        let mut high_count = 0usize;
        let mut uniform_entries = prefix_entries;
        let mut low_entries = 0usize;
        let mut med_entries = 0usize;
        let mut high_entries = 0usize;
        let mut groups_scratch: DynVec<RunlistGroupScratch, A> = DynVec::new();
        let mut channels_scratch: DynVec<RunlistChannelScratch, A> = DynVec::new();
        let mut scratch_ok = true;

        for group in self.groups.iter().flatten() {
            if group.gpu != gpu {
                continue;
            }
            let ch_start = channels_scratch.len();
            let mut ch_count = 0usize;
            for ch in self.members(group.client, group.handle) {
                if !ch.on_runlist || ch.runlist != runlist {
                    continue;
                }
                ch_count += 1;
                if scratch_ok {
                    let Some(entry) = image::runlist_entry_with_aperture(
                        ch.userd,
                        ch.userd_aperture,
                        ch.instance,
                        ch.id,
                        ch.runqueue,
                    ) else {
                        return (status::INVALID_STATE, RunlistInterleaveMode::Uniform, false);
                    };
                    if !channels_scratch.try_push(RunlistChannelScratch {
                        ch_id: ch.id,
                        entry,
                    }) {
                        scratch_ok = false;
                    }
                }
            }
            if ch_count == 0 {
                continue;
            }
            if scratch_ok {
                Self::sort_channels_by_id(
                    &mut channels_scratch.as_mut_slice()[ch_start..ch_start + ch_count],
                );
                let (timeout, scale) = Self::encode_timeslice(group.timeslice_us);
                if !groups_scratch.try_push(RunlistGroupScratch {
                    header: image::runlist_header(timeout, scale, ch_count as u32, group.id),
                    id: group.id,
                    interleave_level: group.interleave_level,
                    ch_start: ch_start as u32,
                    ch_len: ch_count as u32,
                }) {
                    scratch_ok = false;
                }
            }
            min_il = min_il.min(group.interleave_level);
            max_il = max_il.max(group.interleave_level);
            let group_entries = 1usize + ch_count;
            uniform_entries = uniform_entries.saturating_add(group_entries);
            match group.interleave_level {
                0 => {
                    low_count += 1;
                    low_entries = low_entries.saturating_add(group_entries);
                }
                1 => {
                    med_count += 1;
                    med_entries = med_entries.saturating_add(group_entries);
                }
                _ => {
                    high_count += 1;
                    high_entries = high_entries.saturating_add(group_entries);
                }
            }
        }

        if uniform_entries > max_entries {
            return (
                status::INSUFFICIENT_RESOURCES,
                RunlistInterleaveMode::Uniform,
                false,
            );
        }

        let (low_mult, med_mult, high_mult) = Self::interleave_multiplicities(low_count, med_count);
        let weighted_entries = prefix_entries
            .saturating_add(low_entries.saturating_mul(low_mult))
            .saturating_add(med_entries.saturating_mul(med_mult))
            .saturating_add(high_entries.saturating_mul(high_mult));

        let mode = if min_il >= max_il {
            RunlistInterleaveMode::Uniform
        } else if weighted_entries > max_entries {
            RunlistInterleaveMode::UniformFallback
        } else {
            RunlistInterleaveMode::Weighted
        };

        let emit_st = if scratch_ok {
            if mode != RunlistInterleaveMode::Weighted {
                Self::sort_groups_uniform(&mut groups_scratch);
                let mut st = status::OK;
                for g in groups_scratch.iter() {
                    st = Self::emit_runlist_from_scratch(engine, gpu, g, &channels_scratch);
                    if st != status::OK {
                        break;
                    }
                }
                st
            } else {
                Self::sort_groups_weighted(&mut groups_scratch);
                let (step, limit) = if high_count == 0 {
                    if low_count == 0 {
                        (1usize, 1usize)
                    } else {
                        (med_count + 1, high_mult)
                    }
                } else {
                    (1usize, high_mult)
                };
                let mut st = status::OK;
                let mut slot = 0usize;
                'slots: while slot < limit {
                    let emit_med = (low_count > 0 && slot.is_multiple_of(med_count + 1))
                        || (low_count == 0 && slot == 0);
                    let emit_low = slot == 0;
                    for g in groups_scratch.iter() {
                        let active = match g.interleave_level {
                            0 => emit_low,
                            1 => emit_med,
                            _ => true,
                        };
                        if !active {
                            continue;
                        }
                        st = Self::emit_runlist_from_scratch(engine, gpu, g, &channels_scratch);
                        if st != status::OK {
                            break 'slots;
                        }
                    }
                    slot += step;
                }
                st
            }
        } else {
            self.emit_runlist_scan(
                engine, gpu, runlist, mode, low_count, med_count, high_count, high_mult,
            )
        };

        if emit_st != status::OK {
            return (emit_st, mode, false);
        }
        let submit_st = engine.runlist_submit(gpu, runlist);
        if submit_st == status::OK {
            self.record_runlist_interleave_mode(gpu, runlist, mode);
        }
        (submit_st, mode, true)
    }

    /// Writes the entries of every scheduled group of this table on `runlist` and submits it,
    /// returning `(status, submitted_interleave_mode)`.
    pub fn submit_runlist_with_capacity_report(
        &self,
        engine: &mut dyn Engine,
        gpu: u32,
        runlist: u32,
        max_entries: usize,
    ) -> (NvStatus, RunlistInterleaveMode) {
        let (st, mode, _) =
            self.submit_runlist_with_capacity_internal(engine, gpu, runlist, max_entries);
        (st, mode)
    }

    /// Writes the entries of every scheduled group of this table on `runlist` and submits it.
    ///
    /// When all scheduled groups share the same `interleave_level` (e.g. default `MED`), each
    /// group is emitted once in ascending `group.id` order (channels in ascending ChID order).
    /// When groups have mixed interleave levels and the weighted schedule fits within
    /// `max_entries`, NVIDIA 580.178.04 (`ctrla06c.h`) multiplicities (`LOW=1`,
    /// `MED=max(L,1)`, `HIGH=(M+1)*L` if `L>0` else `max(M,1)`) are used so higher-interleave
    /// TSGs receive proportionally more runlist slots.
    pub fn submit_runlist_with_capacity(
        &self,
        engine: &mut dyn Engine,
        gpu: u32,
        runlist: u32,
        max_entries: usize,
    ) -> NvStatus {
        self.submit_runlist_with_capacity_report(engine, gpu, runlist, max_entries)
            .0
    }

    /// Writes the entries of every scheduled group of this table on `runlist` and submits it.
    fn submit_runlist(&self, engine: &mut dyn Engine, gpu: u32, runlist: u32) -> NvStatus {
        let max_entries = engine.runlist_max_entries(gpu);
        self.submit_runlist_with_capacity(engine, gpu, runlist, max_entries)
    }

    fn submit_runlist_internal(
        &self,
        engine: &mut dyn Engine,
        gpu: u32,
        runlist: u32,
    ) -> (NvStatus, RunlistInterleaveMode, bool) {
        let max_entries = engine.runlist_max_entries(gpu);
        self.submit_runlist_with_capacity_internal(engine, gpu, runlist, max_entries)
    }

    /// 0xa06c0101 `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE` (3 bytes: bEnable, bSkipSubmit,
    /// bSkipEnable).
    pub fn schedule(
        &mut self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        if params.len() < 3 {
            return status::INVALID_PARAM_STRUCT;
        }
        let Some(group) = self.group(client, handle) else {
            return status::INVALID_OBJECT;
        };
        if group.runlist == 0 && engine.gr_reset_in_flight(group.gpu) {
            return status::BUSY_RETRY;
        }
        // kchannelIsSchedulable for every member, before anything else is done: a
        // graphics channel in an externally owned space must be context-bound.
        for channel in self.members(client, handle) {
            let Some(graphics) = Self::is_graphics(engine, channel) else {
                return status::INVALID_STATE;
            };
            let external = resolver
                .space(client, channel.space)
                .is_ok_and(|space| space.space.externally_owned);
            if external && graphics && !channel.context_bound {
                return status::INVALID_STATE;
            }
        }
        // The runlist: the group's, else the first one a member has, else the default.
        let mut runlist = group.runlist_assigned.then_some(group.runlist);
        for channel in self.members(client, handle) {
            if channel.runlist_set && runlist.is_none() {
                runlist = Some(channel.runlist);
            }
        }
        let runlist = match runlist {
            Some(runlist) => runlist,
            None => match engine.engine_runlist(group.gpu, ENGINE_GR0) {
                Some(runlist) => runlist,
                None => return status::INVALID_STATE,
            },
        };
        if let Some(group) = self.group_mut(client, handle) {
            group.runlist = runlist;
        }
        for index in 0..self.channels.len() {
            let Some(channel) = self.channels[index] else {
                continue;
            };
            if !channel.retire_pending
                && channel.client == client
                && channel.group == handle
                && !channel.runlist_set
            {
                let _ = self.set_runlist(client, channel.handle, runlist);
            }
        }
        self.reap_retired_channels(engine, group.gpu, runlist);
        let (enable, skip_submit, skip_enable) = (params[0] != 0, params[1] != 0, params[2] != 0);
        // `_nv028267rm` entry: both skips with an enable are refused.
        if enable && skip_submit && skip_enable {
            return status::INVALID_ARGUMENT;
        }
        if self.member_count(client, handle) == 0 || (group.in_use && !group.schedule_pending) {
            return status::OK;
        }
        if !enable || skip_submit {
            // The disable direction of 0xa06c0201 and the effect of bSkipSubmit on the
            // flush were not read.
            return status::NOT_SUPPORTED;
        }
        let (was_in_use, was_schedule_pending) = (group.in_use, group.schedule_pending);
        let group_was_pending = was_in_use && was_schedule_pending;
        // Internal control 0xa06c0201 (`_nv039891rm` -> `_nv028266rm` -> `_nv028267rm`):
        // per channel in list order bind, enable and runlist membership; one flush for
        // the whole group. On a retry after `schedule_pending`, already-staged members keep
        // their prior bind/enable/disable-ref state while newly joined or unenabled members
        // (e.g. `flag_3b0` or prior `bSkipEnable`) are staged before submitting the runlist.
        let mut was_bound = [0u64; 2];
        let mut was_enabled = [0u64; 2];
        let mut was_on_runlist = [0u64; 2];
        let mut was_enable_staged = [0u64; 2];
        let mut did_dec_disable = [0u64; 2];
        let set_bit = |bits: &mut [u64; 2], idx: usize| {
            if idx < MAX_GROUP_CHANNELS {
                bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        };
        let mut touched = 0usize;
        let mut bind_err: Option<NvStatus> = None;
        for channel in self
            .channels
            .iter_mut()
            .flatten()
            .filter(|channel| channel.client == client && channel.group == handle)
        {
            if channel.bound {
                set_bit(&mut was_bound, touched);
            }
            if channel.enabled {
                set_bit(&mut was_enabled, touched);
            }
            if channel.on_runlist {
                set_bit(&mut was_on_runlist, touched);
            }
            if channel.enable_staged {
                set_bit(&mut was_enable_staged, touched);
            }
            let need_bind = !(group_was_pending && channel.bound && channel.on_runlist);
            let need_enable = !skip_enable && !(group_was_pending && channel.enable_staged);
            if need_bind {
                let Ok(word) =
                    fifo::ccsr_binding(channel.instance.address, channel.instance.aperture)
                else {
                    bind_err = Some(status::INVALID_STATE);
                    break;
                };
                let result = engine.bind(channel.gpu, channel.id, word);
                if result != status::OK {
                    bind_err = Some(result);
                    break;
                }
                channel.bound = true;
                channel.on_runlist = true;
            }
            if need_enable {
                // `_nv027689rm`: a pending disable only loses one count.
                if channel.disables > 0 {
                    set_bit(&mut did_dec_disable, touched);
                }
                channel.disables = channel.disables.saturating_sub(1);
                if channel.disables == 0 {
                    let result = engine.enable(channel.gpu, channel.id);
                    if result != status::OK {
                        touched += 1;
                        bind_err = Some(result);
                        break;
                    }
                    channel.enabled = true;
                }
                channel.enable_staged = true;
            }
            touched += 1;
        }
        if let Some(err) = bind_err {
            self.rollback_schedule_state(
                engine,
                client,
                handle,
                touched,
                was_in_use,
                was_schedule_pending,
                &was_bound,
                &was_enabled,
                &was_on_runlist,
                &was_enable_staged,
                &did_dec_disable,
            );
            return err;
        }
        if let Some(group) = self.group_mut(client, handle) {
            group.in_use = true;
        }
        let (st, _, submit_attempted) = self.submit_runlist_internal(engine, group.gpu, runlist);
        if st == status::OK {
            if let Some(group) = self.group_mut(client, handle) {
                group.schedule_pending = false;
            }
        } else if !submit_attempted {
            self.rollback_schedule_state(
                engine,
                client,
                handle,
                touched,
                was_in_use,
                was_schedule_pending,
                &was_bound,
                &was_enabled,
                &was_on_runlist,
                &was_enable_staged,
                &did_dec_disable,
            );
        } else if let Some(group) = self.group_mut(client, handle) {
            group.schedule_pending = true;
        }
        st
    }

    #[allow(clippy::too_many_arguments)]
    fn rollback_schedule_state(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        touched: usize,
        was_in_use: bool,
        was_schedule_pending: bool,
        was_bound: &[u64; 2],
        was_enabled: &[u64; 2],
        was_on_runlist: &[u64; 2],
        was_enable_staged: &[u64; 2],
        did_dec_disable: &[u64; 2],
    ) {
        let get_bit = |bits: &[u64; 2], idx: usize| -> bool {
            idx < MAX_GROUP_CHANNELS && ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
        };
        for (m, channel) in self
            .channels
            .iter_mut()
            .flatten()
            .filter(|channel| channel.client == client && channel.group == handle)
            .enumerate()
            .take(touched)
        {
            channel.on_runlist = get_bit(was_on_runlist, m);
            if !get_bit(was_enabled, m) && channel.enabled {
                let _ = engine.disable(channel.gpu, channel.id);
                channel.enabled = false;
            }
            if get_bit(did_dec_disable, m) {
                channel.disables = channel.disables.saturating_add(1);
            }
            channel.enable_staged = get_bit(was_enable_staged, m);
            if !get_bit(was_bound, m) && channel.bound {
                let _ = engine.unbind(channel.gpu, channel.id);
                channel.bound = false;
            }
        }
        if let Some(group) = self.group_mut(client, handle) {
            group.in_use = was_in_use;
            group.schedule_pending = was_schedule_pending;
        }
    }

    /// 0xa06c0103 `NVA06C_CTRL_CMD_SET_TIMESLICE` (8 bytes: timesliceUs).
    ///
    /// If `submit_runlist` fails on an in-use group, restores the previous `timeslice_us`
    /// so failed settings do not remain staged in the group.
    pub fn set_timeslice(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        self.set_timeslice_internal(engine, None, client, handle, params)
    }

    pub fn set_timeslice_with_memory(
        &mut self,
        engine: &mut dyn Engine,
        memory: &mut memory::Table<A>,
        os: &mut dyn OsMemory,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        let st = {
            let mut target = UserdReleaseTarget { memory, os };
            self.set_timeslice_internal(engine, Some(&mut target), client, handle, params)
        };
        self.drain_retired_userds(memory, os);
        st
    }

    fn set_timeslice_internal(
        &mut self,
        engine: &mut dyn Engine,
        memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        if params.len() < 8 {
            return status::INVALID_PARAM_STRUCT;
        }
        let Some(group) = self.group(client, handle) else {
            return status::INVALID_OBJECT;
        };
        let (prev_timeslice, in_use, gpu, runlist) =
            (group.timeslice_us, group.in_use, group.gpu, group.runlist);
        self.reap_retired_channels_internal(engine, memory_os, gpu, runlist);
        let microseconds = quad(params, 0);
        if let Some(group) = self.group_mut(client, handle) {
            group.timeslice_us = microseconds;
        }
        if !in_use {
            return status::OK;
        }
        let st = self.submit_runlist(engine, gpu, runlist);
        if st != status::OK {
            if let Some(group_mut) = self.group_mut(client, handle) {
                group_mut.timeslice_us = prev_timeslice;
            }
        }
        st
    }

    /// Updates both `timeslice_us` and `interleave_level` (0=LOW, 1=MED, 2=HIGH) for a group
    /// and resubmits the runlist if the group is currently in use, returning
    /// `(status, submitted_interleave_mode)`.
    ///
    /// If `submit_runlist` fails on an in-use group, rolls `timeslice_us` and `interleave_level`
    /// back to their previous values so failed settings do not remain staged in the group.
    pub fn set_scheduling_report(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        timeslice_us: u64,
        interleave_level: u8,
    ) -> (NvStatus, RunlistInterleaveMode) {
        self.set_scheduling_report_internal(
            engine,
            None,
            client,
            handle,
            timeslice_us,
            interleave_level,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_scheduling_report_with_memory(
        &mut self,
        engine: &mut dyn Engine,
        memory: &mut memory::Table<A>,
        os: &mut dyn OsMemory,
        client: u32,
        handle: u32,
        timeslice_us: u64,
        interleave_level: u8,
    ) -> (NvStatus, RunlistInterleaveMode) {
        let res = {
            let mut target = UserdReleaseTarget { memory, os };
            self.set_scheduling_report_internal(
                engine,
                Some(&mut target),
                client,
                handle,
                timeslice_us,
                interleave_level,
            )
        };
        self.drain_retired_userds(memory, os);
        res
    }

    fn set_scheduling_report_internal(
        &mut self,
        engine: &mut dyn Engine,
        memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        client: u32,
        handle: u32,
        timeslice_us: u64,
        interleave_level: u8,
    ) -> (NvStatus, RunlistInterleaveMode) {
        if interleave_level > 2 {
            return (status::INVALID_ARGUMENT, RunlistInterleaveMode::Uniform);
        }
        let Some(group) = self.group(client, handle) else {
            return (status::INVALID_OBJECT, RunlistInterleaveMode::Uniform);
        };
        let (prev_timeslice, prev_interleave, in_use, gpu, runlist) = (
            group.timeslice_us,
            group.interleave_level,
            group.in_use,
            group.gpu,
            group.runlist,
        );
        self.reap_retired_channels_internal(engine, memory_os, gpu, runlist);
        if let Some(group_mut) = self.group_mut(client, handle) {
            group_mut.timeslice_us = timeslice_us;
            group_mut.interleave_level = interleave_level;
        }
        if !in_use {
            return (status::OK, RunlistInterleaveMode::Uniform);
        }
        let max_entries = engine.runlist_max_entries(gpu);
        let (st, mode) =
            self.submit_runlist_with_capacity_report(engine, gpu, runlist, max_entries);
        if st != status::OK {
            if let Some(group_mut) = self.group_mut(client, handle) {
                group_mut.timeslice_us = prev_timeslice;
                group_mut.interleave_level = prev_interleave;
            }
        }
        (st, mode)
    }

    /// Updates both `timeslice_us` and `interleave_level` (0=LOW, 1=MED, 2=HIGH) for a group
    /// and resubmits the runlist if the group is currently in use.
    pub fn set_scheduling(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        timeslice_us: u64,
        interleave_level: u8,
    ) -> NvStatus {
        self.set_scheduling_report(engine, client, handle, timeslice_us, interleave_level)
            .0
    }

    /// 0xa06c0105 `NVA06C_CTRL_CMD_PREEMPT` (8 bytes: bWait, bManualTimeout, timeoutUs).
    pub fn preempt(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        if params.len() < 8 {
            return status::INVALID_PARAM_STRUCT;
        }
        let Some(group) = self.group(client, handle) else {
            return status::INVALID_OBJECT;
        };
        let (wait, manual, timeout) = (params[0] != 0, params[1] != 0, word(params, 4));
        // NVA06C_CTRL_CMD_PREEMPT_MAX_MANUAL_TIMEOUT_US.
        if manual && timeout > 1_000_000 {
            return status::INVALID_ARGUMENT;
        }
        if !wait {
            return engine.preempt_group(group.gpu, group.id, false, manual.then_some(timeout));
        }
        let count = self
            .members(client, handle)
            .take(MAX_GROUP_CHANNELS)
            .count();
        for member in self.members(client, handle).take(count) {
            let _ = engine.disable(group.gpu, member.id);
        }
        let result = engine.preempt_group(group.gpu, group.id, true, manual.then_some(timeout));
        for member in self.members(client, handle).take(count) {
            if member.enabled {
                let _ = engine.enable(group.gpu, member.id);
            }
        }
        result
    }

    /// 0xa06f0103 `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE` (`_nv039940rm`, 3 bytes) on a channel.
    pub fn channel_schedule(
        &mut self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        let Some(group) = self.channel(client, handle).map(|c| c.group) else {
            return status::OBJECT_NOT_FOUND;
        };
        self.schedule(engine, resolver, client, group, params)
    }

    /// 0xa06f0104 `NVA06F_CTRL_CMD_BIND` (`_nv039927rm`, 4 bytes) on a channel:
    /// binds the channel and its group to `engine_type`'s runlist.
    pub fn channel_bind(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        if params.len() < 4 {
            return status::INVALID_ARGUMENT;
        }
        let engine_type = word(params, 0);
        let Some(gpu) = self.channel(client, handle).map(|c| c.gpu) else {
            return status::OBJECT_NOT_FOUND;
        };
        let Some(runlist) = engine.engine_runlist(gpu, engine_type) else {
            return status::INVALID_ARGUMENT;
        };
        self.set_runlist(client, handle, runlist)
    }

    /// 0xc36f010a `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` (`_nv039942rm`, 4 bytes).
    pub fn set_work_submit_token_notif(
        &mut self,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        if params.len() < 4 {
            return status::INVALID_ARGUMENT;
        }
        let Some(channel) = self.channel_mut(client, handle) else {
            return status::OBJECT_NOT_FOUND;
        };
        channel.token_notif_index = word(params, 0);
        status::OK
    }

    /// 0x906f0101 `NV906F_CTRL_GET_CLASS_ENGINEID` (16 bytes: hObject, classEngineID,
    /// classID, engineID).
    pub fn class_engine_id(&self, client: u32, handle: u32, params: &mut [u8]) -> NvStatus {
        if params.len() < 16 {
            return status::INVALID_PARAM_STRUCT;
        }
        let object = word(params, 0);
        if object == 0 {
            return status::OBJECT_NOT_FOUND;
        }
        if object == client {
            return status::INVALID_ARGUMENT;
        }
        // kchannelFindChildByHandle.
        let Some(object) = self
            .object(client, object)
            .filter(|object| object.channel == handle)
        else {
            return status::OBJECT_NOT_FOUND;
        };
        put(params, 4, object.class);
        put(params, 8, object.class);
        put(params, 12, object.engine);
        status::OK
    }

    /// 0xc36f0108 `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN` (4 bytes). The token is
    /// also written, with a timestamp and status 0xffff, as notification record 1 of
    /// the channel's error notifier; a notifier that is too small is left alone.
    pub fn work_submit_token(
        &self,
        engine: &mut dyn Engine,
        os: &mut dyn OsMemory,
        client: u32,
        handle: u32,
        params: &mut [u8],
    ) -> NvStatus {
        if params.len() < 4 {
            return status::INVALID_PARAM_STRUCT;
        }
        let Some(channel) = self.channel(client, handle) else {
            return status::INVALID_STATE;
        };
        if self.group(client, channel.group).is_none() {
            return status::INVALID_STATE;
        }
        let Ok(token) = fifo::gv100_submit_token(channel.id) else {
            return status::INVALID_STATE;
        };
        put(params, 0, token);
        let Some(notifier) = channel.notifier else {
            return status::OK;
        };
        let index = u64::from(channel.token_notif_index);
        if (index + 1) * NOTIFICATION_BYTES > notifier.size {
            return status::OK;
        }
        if let Some(address) = notifier.video {
            if engine.video_notify_begin(channel.gpu, address, notifier.size) != status::OK {
                return status::INVALID_STATE;
            }
            let time = engine.timestamp(channel.gpu);
            let mut result = status::OK;
            for (offset, value, bytes) in
                image::notification(index * NOTIFICATION_BYTES, time, token, 0, 0xffff)
            {
                let value = value.to_le_bytes();
                if engine.video_notify_write(channel.gpu, address, offset, &value[..bytes])
                    != status::OK
                {
                    result = status::INVALID_STATE;
                    break;
                }
            }
            engine.video_notify_end(channel.gpu, address);
            return result;
        }
        let temp_map = !notifier.kernel_mapped;
        if temp_map
            && os
                .kernel_map(channel.gpu, notifier.pages, notifier.size)
                .is_err()
        {
            return status::INVALID_STATE;
        }
        let time = engine.timestamp(channel.gpu);
        let mut result = status::OK;
        for (offset, value, bytes) in
            image::notification(index * NOTIFICATION_BYTES, time, token, 0, 0xffff)
        {
            let value = value.to_le_bytes();
            if os.kernel_write(channel.gpu, notifier.pages, offset, &value[..bytes]) != status::OK {
                result = status::INVALID_STATE;
                break;
            }
        }
        if temp_map {
            os.kernel_unmap(channel.gpu, notifier.pages);
        }
        result
    }

    /// `(client, space)` of the channel whose instance block is at `address` on
    /// `gpu` (a fault packet's instance pointer), as `rc_recover_by_instance` finds it.
    pub fn space_by_instance(&self, gpu: u32, address: u64) -> Option<(u32, u32)> {
        self.channels
            .iter()
            .flatten()
            .find(|ch| ch.gpu == gpu && ch.instance.address == address)
            .map(|ch| (ch.client, ch.space))
    }

    /// Robust Channel (RC) fault recovery matching 580.178.04
    /// (`_nv028158rm` -> `_nv053789rm` -> `_nv042146rm` -> `_nv042148rm` -> `_nv046736rm`):
    ///
    /// 1. Locate the faulting channel by `(gpu, instance_address)`.
    /// 2. Disable every channel in the faulting TSG (`CCSR |= 0x800`), mark disabled and
    ///    remove from the active runlist.
    /// 3. Preempt the faulting TSG (`TSG_PREEMPT_REG`).
    /// 4. Rebuild and submit the runlist without the faulted TSG.
    /// 5. Write `NvNotification` record 0 (`NV_CHANNELGPFIFO_NOTIFICATION_TYPE_ERROR`) with
    ///    `info32 = xid_code`, `info16 = engine_type`, `status = 0xffff` into every channel
    ///    of the faulting TSG so `libcuda` observes `CUDA_ERROR_ILLEGAL_ADDRESS` (700)
    ///    without hanging.
    ///
    fn is_live_rc_channel(ch: &Channel, gpu: u32, instance_address: u64) -> bool {
        !ch.retire_pending
            && ch.client != 0
            && ch.group != 0
            && ch.gpu == gpu
            && ch.instance.address == instance_address
    }

    /// Returns `true` if a live (non-retiring) channel on `gpu` currently owns
    /// `instance_address` and resolves to an active TSG.
    pub fn has_live_instance(&self, gpu: u32, instance_address: u64) -> bool {
        self.channels.iter().flatten().any(|ch| {
            Self::is_live_rc_channel(ch, gpu, instance_address)
                && self.group(ch.client, ch.group).is_some()
        })
    }

    /// Returns `true` when GR0 (`runlist == 0`) has no other active (bound, on-runlist, or
    /// unconfirmed-removal) TSG besides the channel identified by `(gpu, instance_address)`,
    /// so destructive GR0 reset / FECS ctxsw recovery will not disrupt unrelated graphics work.
    pub fn can_reset_shared_gr0_for_instance(&self, gpu: u32, instance_address: u64) -> bool {
        for ch in self.channels.iter().flatten() {
            if Self::is_live_rc_channel(ch, gpu, instance_address) {
                return ch.runlist == 0
                    && !self.has_other_active_group_on_runlist(
                        gpu,
                        0,
                        Some((ch.client, ch.group)),
                    );
            }
        }
        !self.has_other_active_group_on_runlist(gpu, 0, None)
    }

    /// Returns `Some((fault_chid, group_id, runlist, notified_channels))`.
    pub fn rc_recover_by_instance(
        &mut self,
        engine: &mut dyn Engine,
        os: &mut dyn OsMemory,
        gpu: u32,
        instance_address: u64,
        xid_code: u32,
        engine_type: u16,
    ) -> Option<(u32, u32, u32, u32)> {
        let mut found: Option<(u32, u32, u32, u32)> = None;
        for ch in self.channels.iter().flatten() {
            if Self::is_live_rc_channel(ch, gpu, instance_address) {
                found = Some((ch.client, ch.group, ch.id, ch.runlist));
                break;
            }
        }
        let (client, group_handle, fault_chid, runlist) = found?;
        let group_id = self.group(client, group_handle)?.id;
        let allow_shared_gr_reset = runlist != 0
            || !self.has_other_active_group_on_runlist(gpu, runlist, Some((client, group_handle)));

        // 1. Disable all live channels in the faulting TSG (matching `stop_channel` order:
        //    disable -> confirm TSG preemption -> confirm runlist removal -> unbind).
        let mut needs_runlist_removal = false;
        let mut had_bound = false;
        for idx in 0..self.channels.len() {
            if let Some(ch) = self.channels[idx].as_mut() {
                if !ch.retire_pending && ch.client == client && ch.group == group_handle {
                    let chid = ch.id;
                    ch.enabled = false;
                    ch.enable_staged = false;
                    ch.disables = ch.disables.saturating_add(1);
                    if ch.on_runlist || ch.runlist_removal_state != 0 {
                        needs_runlist_removal = true;
                    }
                    if ch.bound {
                        had_bound = true;
                    }
                    let _ = engine.disable(gpu, chid);
                }
            }
        }

        // 2. Confirm TSG preemption before touching the runlist or unbinding channels.
        let mut preempt_confirmed = engine.preempt_group(gpu, group_id, true, None) == status::OK;
        if !preempt_confirmed {
            preempt_confirmed =
                engine.rc_recover_preempt_timeout(gpu, runlist, allow_shared_gr_reset)
                    && engine.preempt_group(gpu, group_id, true, None) == status::OK;
        }
        engine.bus_flush(gpu);

        // 3. Confirm runlist removal before unbinding any channel so hardware never parses
        //    a live runlist entry referencing an unbound channel. Preserve each member's
        //    prior `on_runlist` flag if staging fails before submission, and retain
        //    `runlist_removal_state = 1` if submission fails without confirmation so a
        //    subsequent close/recovery must still confirm a replacement runlist image.
        let mut removal_confirmed = preempt_confirmed;
        if removal_confirmed && needs_runlist_removal {
            if engine.runlist_wait(gpu, runlist) == status::OK {
                for idx in 0..self.channels.len() {
                    if let Some(ch) = self.channels[idx].as_mut() {
                        if !ch.retire_pending
                            && ch.client == client
                            && ch.group == group_handle
                            && ch.on_runlist
                        {
                            ch.on_runlist = false;
                            ch.runlist_removal_state = 2;
                        }
                    }
                }
                let (rm_st, _, submit_attempted) =
                    self.submit_runlist_internal(engine, gpu, runlist);
                if rm_st == status::OK {
                    for idx in 0..self.channels.len() {
                        if let Some(ch) = self.channels[idx].as_mut() {
                            if ch.gpu == gpu && ch.runlist == runlist && !ch.on_runlist {
                                ch.runlist_removal_state = 0;
                            }
                        }
                    }
                } else {
                    removal_confirmed = false;
                    for idx in 0..self.channels.len() {
                        if let Some(ch) = self.channels[idx].as_mut() {
                            if !ch.retire_pending
                                && ch.client == client
                                && ch.group == group_handle
                                && ch.runlist_removal_state == 2
                            {
                                if !submit_attempted {
                                    ch.on_runlist = true;
                                    ch.runlist_removal_state = 0;
                                } else {
                                    ch.runlist_removal_state = 1;
                                }
                            }
                        }
                    }
                }
            } else {
                removal_confirmed = false;
            }
        } else if removal_confirmed && had_bound && engine.runlist_wait(gpu, runlist) != status::OK
        {
            removal_confirmed = false;
        }

        // 4. Unbind TSG channels only after preemption and runlist removal are confirmed,
        //    and clear `ch.bound` only when `engine.unbind` returns `status::OK`.
        let mut all_unbound = removal_confirmed;
        if removal_confirmed {
            engine.runlist_flush(gpu);
            for idx in 0..self.channels.len() {
                if let Some(ch) = self.channels[idx].as_mut() {
                    if !ch.retire_pending && ch.client == client && ch.group == group_handle {
                        let chid = ch.id;
                        if !ch.bound || engine.unbind(gpu, chid) == status::OK {
                            ch.bound = false;
                        } else {
                            all_unbound = false;
                        }
                    }
                }
            }
        }
        engine.bus_flush(gpu);
        if let Some(group) = self.group_mut(client, group_handle) {
            if all_unbound {
                group.in_use = false;
            }
            group.schedule_pending = false;
        }

        // 3. Write Xid error notifier (index 0) on every channel in the faulting TSG.
        let xid = XidNotification {
            time: engine.timestamp(gpu),
            code: xid_code,
            engine_type,
        };
        let mut notified = 0u32;
        for ch in self.channels.iter_mut().flatten() {
            if ch.retire_pending || ch.client != client || ch.group != group_handle {
                continue;
            }
            let Some(notifier) = ch.notifier else {
                continue;
            };
            if NOTIFICATION_BYTES > notifier.size {
                continue;
            }
            if let Some(address) = notifier.video {
                if engine.video_notify_begin(gpu, address, notifier.size) == status::OK {
                    let ok = xid.writes().into_iter().all(|(offset, value, bytes)| {
                        engine.video_notify_write(
                            gpu,
                            address,
                            offset,
                            &value.to_le_bytes()[..bytes],
                        ) == status::OK
                    });
                    engine.video_notify_end(gpu, address);
                    if ok {
                        notified = notified.saturating_add(1);
                    }
                }
            } else {
                let st = xid.write(os, gpu, notifier);
                ch.pending_xid = (st == status::BUSY_RETRY).then_some(xid);
                if st == status::OK {
                    notified = notified.saturating_add(1);
                }
            }
        }
        Some((fault_chid, group_id, runlist, notified))
    }

    pub fn retry_xid_notifications(&mut self, os: &mut dyn OsMemory) {
        for ch in self.channels.iter_mut().flatten() {
            if let (Some(record), Some(notifier)) = (ch.pending_xid, ch.notifier) {
                if record.write(os, ch.gpu, notifier) != status::BUSY_RETRY {
                    ch.pending_xid = None;
                }
            }
        }
    }

    /// 0x80170d `NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST` (24 bytes: numChannels and two
    /// user pointers). `nested` holds the `numChannels` handles the adapter copied in
    /// from `pChannelHandleList`; on return it holds the channel ids to copy out to
    /// `pChannelList`.
    pub fn channel_list(&self, client: u32, params: &mut [u8], nested: &mut [u8]) -> NvStatus {
        if params.len() < 4 {
            return status::INVALID_PARAM_STRUCT;
        }
        let count = word(params, 0) as usize;
        if count == 0 {
            // embedded_param_copy.c: rmapiParamsAcquire on paramCopies[0]
            // (pChannelHandleList) zeroes the pointer before returning INVALID_ARGUMENT.
            if params.len() >= 16 {
                params[8..16].copy_from_slice(&[0; 8]);
            }
            return status::INVALID_ARGUMENT;
        }
        if count
            .checked_mul(4)
            .is_none_or(|bytes| nested.len() < bytes)
        {
            // The adapter did not provide the nested buffers.
            return status::NOT_SUPPORTED;
        }
        for index in 0..count {
            let id = self
                .channel(client, word(nested, 4 * index))
                .map_or(INVALID_CHANNEL, |channel| channel.id);
            put(nested, 4 * index, id);
        }
        status::OK
    }

    /// 0x20801218 `NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE` (16 bytes: hChannel,
    /// totalBufferSize).
    pub fn context_buffer_size(
        &self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        client: u32,
        params: &mut [u8],
    ) -> NvStatus {
        if params.len() < 16 {
            return status::INVALID_PARAM_STRUCT;
        }
        // CliGetKernelChannel.
        let handle = word(params, 0);
        let Some(channel) = self.channel(client, handle) else {
            return if resolver.exists(client, handle) {
                status::INVALID_CHANNEL
            } else {
                status::OBJECT_NOT_FOUND
            };
        };
        let Some(group) = self.group(client, channel.group) else {
            return status::INVALID_STATE;
        };
        // The zero goes through `black_box`: a constant array initializer becomes a
        // `memset` call, which the kernel module build refuses (GOT relocation).
        let zero = core::hint::black_box(0u64);
        let mut buffers = [ContextBuffer {
            size: zero,
            alignment: zero,
        }; CONTEXT_BUFFERS];
        let count = match engine.gr_context_buffers(channel.gpu, group.id, &mut buffers) {
            Ok(count) => count.min(CONTEXT_BUFFERS),
            Err(status) => return status,
        };
        let total = image::context_buffer_total(&buffers[..count]);
        params[8..16].copy_from_slice(&total.to_le_bytes());
        status::OK
    }

    /// 0x2080012b `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`_nv057863rm` -> `_nv033820rm`, 560 bytes).
    #[inline(never)]
    pub fn promote_ctx(&mut self, engine: &mut dyn Engine, client: u32, params: &[u8]) -> NvStatus {
        if params.len() < 560 {
            return status::INVALID_ARGUMENT;
        }
        let chan_client = word(params, 12);
        let target_client = if chan_client != 0 {
            chan_client
        } else {
            client
        };
        let handle = word(params, 16);
        let entry_count = word(params, 40) as usize;
        if entry_count == 0 || entry_count > PROMOTE_MAX_ENTRIES {
            return status::INVALID_ARGUMENT;
        }
        let zero64 = core::hint::black_box(0u64);
        let mut entries = [PromoteEntry {
            gpu_phys_addr: zero64,
            gpu_virt_addr: zero64,
            size: zero64,
            phys_attr: 0,
            buffer_id: 0,
            initialize: false,
            nonmapped: false,
        }; PROMOTE_MAX_ENTRIES];
        let mut has_main = false;
        for (i, slot) in entries.iter_mut().take(entry_count).enumerate() {
            let base = 48 + 32 * i;
            let buffer_id = u16::from_le_bytes([params[base + 28], params[base + 29]]);
            let initialize = params[base + 30] != 0;
            let nonmapped = params[base + 31] != 0;
            if nonmapped && !initialize {
                return status::INVALID_ARGUMENT;
            }
            if buffer_id == 0 {
                has_main = true;
            }
            slot.gpu_phys_addr = quad(params, base);
            slot.gpu_virt_addr = quad(params, base + 8);
            slot.size = quad(params, base + 16);
            slot.phys_attr = word(params, base + 24);
            slot.buffer_id = buffer_id;
            slot.initialize = initialize;
            slot.nonmapped = nonmapped;
        }
        let ch_index = if let Some(idx) = self
            .channels
            .iter()
            .position(|c| c.is_some_and(|ch| ch.client == target_client && ch.handle == handle))
        {
            idx
        } else if let Some(group_handle) = self
            .groups
            .iter()
            .flatten()
            .find(|g| g.client == target_client && g.handle == handle)
            .map(|g| g.handle)
        {
            let Some(idx) = self.channels.iter().position(|c| {
                c.is_some_and(|ch| ch.client == target_client && ch.group == group_handle)
            }) else {
                return status::INVALID_STATE;
            };
            idx
        } else {
            return status::OBJECT_NOT_FOUND;
        };
        let (gpu_id, group_handle, ch_id, ch_inst) = {
            let ch = self.channels[ch_index].as_ref().unwrap();
            (ch.gpu, ch.group, ch.id, ch.instance)
        };
        let group_id = self.group(target_client, group_handle).map_or(0, |g| g.id);
        let result = engine.promote_ctx(gpu_id, group_id, ch_id, ch_inst, &entries[..entry_count]);
        if result == status::OK && has_main {
            for slot in self.channels.iter_mut().flatten() {
                if slot.client == target_client && slot.gpu == gpu_id && slot.group == group_handle
                {
                    slot.bound = true;
                }
            }
        }
        result
    }

    /// 0x2080012c `NV2080_CTRL_CMD_GPU_EVICT_CTX` (`_nv057781rm` -> `_nv033786rm`, 20 bytes).
    #[inline(never)]
    pub fn evict_ctx(&mut self, engine: &mut dyn Engine, client: u32, params: &[u8]) -> NvStatus {
        if params.len() < 20 {
            return status::INVALID_ARGUMENT;
        }
        let chan_client = word(params, 12);
        let target_client = if chan_client != 0 {
            chan_client
        } else {
            client
        };
        let handle = word(params, 16);
        let ch_index = if let Some(idx) = self
            .channels
            .iter()
            .position(|c| c.is_some_and(|ch| ch.client == target_client && ch.handle == handle))
        {
            idx
        } else if let Some(group_handle) = self
            .groups
            .iter()
            .flatten()
            .find(|g| g.client == target_client && g.handle == handle)
            .map(|g| g.handle)
        {
            let Some(idx) = self.channels.iter().position(|c| {
                c.is_some_and(|ch| ch.client == target_client && ch.group == group_handle)
            }) else {
                return status::INVALID_STATE;
            };
            idx
        } else {
            return status::OBJECT_NOT_FOUND;
        };
        let (gpu_id, group_handle, ch_id, ch_inst) = {
            let ch = self.channels[ch_index].as_ref().unwrap();
            (ch.gpu, ch.group, ch.id, ch.instance)
        };
        let group_id = self.group(target_client, group_handle).map_or(0, |g| g.id);
        let result = engine.evict_ctx(gpu_id, group_id, ch_id, ch_inst);
        if result == status::OK {
            for slot in self.channels.iter_mut().flatten() {
                if slot.client == target_client && slot.gpu == gpu_id && slot.group == group_handle
                {
                    slot.bound = false;
                }
            }
        }
        result
    }

    /// The physical channel of `handle` goes (`_nv019356rm` -> `_nv019370rm`, the stop,
    /// then the destructor `_nv019343rm`): the register sequence of a channel free, as
    /// the executed original issues it for a channel that was never scheduled. For a
    /// group with more than one channel the whole group is disabled and preempted first
    /// and its members are visited again afterwards (OBJFIFO+0x650, +0x658).
    ///
    /// Not established: what the visits of the siblings write when the group is
    /// scheduled (the record has no scheduled group yet); an enabled sibling is enabled
    /// again here.
    /// Visits every member of `group` in creation order (ascending `cid`, matching
    /// `pChanGrp->pChanList` without allocating a stack buffer).
    fn for_each_member_in_order(
        &self,
        client: u32,
        group: u32,
        limit: usize,
        mut f: impl FnMut(&Channel),
    ) {
        let mut prev: Option<u32> = None;
        for _ in 0..limit {
            let next = self
                .members(client, group)
                .filter(|ch| prev.is_none_or(|p| ch.cid > p))
                .min_by_key(|ch| ch.cid);
            let Some(member) = next else {
                break;
            };
            prev = Some(member.cid);
            f(member);
        }
    }

    /// Releases any orphaned USERD backings queued by retired-channel finalization when the
    /// caller had no `&mut memory::Table` / `&mut dyn OsMemory` in scope (for instance, `schedule`).
    pub fn drain_retired_userds(&mut self, memory: &mut memory::Table<A>, os: &mut dyn OsMemory) {
        for i in 0..self.retired_userds.len() {
            let retired = self.retired_userds[i];
            release_userd_orphan(
                self,
                memory,
                os,
                retired.gpu,
                retired.aperture,
                retired.base,
                retired.pages,
            );
        }
        self.retired_userds.clear();
    }

    fn finalize_retired_on_runlist_with(
        &mut self,
        engine: &mut dyn Engine,
        mut memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        gpu: u32,
        runlist: u32,
    ) {
        for idx in 0..self.channels.len() {
            let Some(ch) = self.channels[idx] else {
                continue;
            };
            if ch.retire_pending && ch.gpu == gpu && ch.runlist == runlist {
                if ch.bound {
                    if engine.unbind(ch.gpu, ch.id) != status::OK {
                        // Keep the channel, its group_id, and its BAR2 method buffers
                        // reserved until CCSR unbind succeeds.
                        continue;
                    }
                    if let Some(slot) = self.channels[idx].as_mut() {
                        slot.bound = false;
                    }
                }
                self.free_channel_instance(engine, idx, &ch);
                let gid = ch.group_id;
                let group_still_owned = self
                    .groups
                    .iter()
                    .flatten()
                    .any(|g| g.gpu == ch.gpu && g.id == gid)
                    || self
                        .channels
                        .iter()
                        .flatten()
                        .any(|other| other.gpu == ch.gpu && other.group_id == gid);
                if !group_still_owned {
                    engine.method_buffers_free(ch.gpu, gid);
                }
                if ch.userd_aperture == Aperture::Video
                    || (ch.userd_aperture == Aperture::SystemCoherent && ch.userd_pages != 0)
                {
                    if let Some(target) = memory_os.as_deref_mut() {
                        release_userd_orphan(
                            self,
                            target.memory,
                            target.os,
                            ch.gpu,
                            ch.userd_aperture,
                            ch.userd_base,
                            ch.userd_pages,
                        );
                    } else {
                        let _ = self.retired_userds.try_push(RetiredUserd {
                            gpu: ch.gpu,
                            aperture: ch.userd_aperture,
                            base: ch.userd_base,
                            pages: ch.userd_pages,
                        });
                    }
                }
            }
        }
    }

    fn reap_retired_channels_internal(
        &mut self,
        engine: &mut dyn Engine,
        memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        gpu: u32,
        runlist: u32,
    ) {
        let has_retired = self
            .channels
            .iter()
            .flatten()
            .any(|ch| ch.retire_pending && ch.gpu == gpu && ch.runlist == runlist);
        if !has_retired {
            return;
        }
        if engine.runlist_wait(gpu, runlist) != status::OK {
            return;
        }
        let (st, _, _) = self.submit_runlist_internal(engine, gpu, runlist);
        if st == status::OK {
            engine.runlist_flush(gpu);
            self.finalize_retired_on_runlist_with(engine, memory_os, gpu, runlist);
        }
    }

    pub fn reap_retired_channels(&mut self, engine: &mut dyn Engine, gpu: u32, runlist: u32) {
        self.reap_retired_channels_internal(engine, None, gpu, runlist);
    }

    pub fn recover_retired_channels(&mut self, engine: &mut dyn Engine, gpu: u32) {
        self.recover_retired_channels_internal(engine, None, gpu);
    }

    pub fn recover_retired_channels_with_memory(
        &mut self,
        engine: &mut dyn Engine,
        memory: &mut memory::Table<A>,
        os: &mut dyn OsMemory,
        gpu: u32,
    ) {
        let mut target = UserdReleaseTarget { memory, os };
        self.recover_retired_channels_internal(engine, Some(&mut target), gpu);
        self.drain_retired_userds(target.memory, target.os);
    }

    fn recover_retired_channels_internal(
        &mut self,
        engine: &mut dyn Engine,
        mut memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        gpu: u32,
    ) {
        let mut visited_mask = 0u64;
        let mut last_high_rl: Option<u32> = None;
        loop {
            let next_rl = self
                .channels
                .iter()
                .flatten()
                .filter(|ch| ch.retire_pending && ch.gpu == gpu)
                .map(|ch| ch.runlist)
                .filter(|&rl| {
                    if rl < 64 {
                        (visited_mask & (1u64 << rl)) == 0
                    } else {
                        last_high_rl.is_none_or(|prev| rl > prev)
                    }
                })
                .min();
            let Some(rl) = next_rl else {
                break;
            };
            if rl < 64 {
                visited_mask |= 1u64 << rl;
            } else {
                last_high_rl = Some(rl);
            }
            self.reap_retired_channels_internal(engine, memory_os.as_deref_mut(), gpu, rl);
        }
    }

    fn has_other_active_group_on_runlist(
        &self,
        gpu: u32,
        runlist: u32,
        exclude: Option<(u32, u32)>,
    ) -> bool {
        self.channels.iter().flatten().any(|ch| {
            ch.gpu == gpu
                && ch.runlist == runlist
                && (ch.on_runlist || ch.bound || ch.runlist_removal_state != 0)
                && exclude != Some((ch.client, ch.group))
        })
    }

    fn stop_channel(
        &mut self,
        engine: &mut dyn Engine,
        memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        index: usize,
    ) {
        // Only scalars are taken out: a copy of the whole record made this frame larger
        // than the kernel build allows.
        let Some((
            gpu,
            id,
            client,
            group_handle,
            runlist,
            on_runlist,
            removal_unconfirmed,
            bound,
            flag_3b0,
        )) = self.channels[index].as_ref().map(|channel| {
            (
                channel.gpu,
                channel.id,
                channel.client,
                channel.group,
                channel.runlist,
                channel.on_runlist,
                channel.runlist_removal_state != 0,
                channel.bound,
                channel.flag_3b0,
            )
        })
        else {
            return;
        };
        let group_id = self.group(client, group_handle).map(|group| group.id);
        // The members are read from the table at each visit: a local copy of the list
        // needs a zeroed buffer, which the kernel build cannot have on the stack. Nothing
        // below changes another member's record, and this channel's own enabled bit is
        // not consulted.
        let count = self
            .members(client, group_handle)
            .take(MAX_GROUP_CHANNELS)
            .count();
        let several = count > 1;
        // OBJFIFO+0x600: is the channel loaded?
        engine.channel_status(gpu, id);
        let allow_shared_gr_reset = runlist != 0
            || !self.has_other_active_group_on_runlist(gpu, runlist, Some((client, group_handle)));
        let mut removal_confirmed = true;
        if !flag_3b0 {
            if several {
                self.for_each_member_in_order(client, group_handle, count, |member| {
                    let _ = engine.disable(gpu, member.id);
                });
                if let Some(group_id) = group_id {
                    if engine.preempt_group(gpu, group_id, true, None) != status::OK {
                        let _ =
                            engine.rc_recover_preempt_timeout(gpu, runlist, allow_shared_gr_reset);
                    }
                    engine.bus_flush(gpu);
                }
                engine.channel_status(gpu, id);
            }
            // The teardown table of `_nv028267rm` (`.rodata+0x4c5a930`), in its order:
            // disable, group preempt with its wait, runlist removal, the flush, the status
            // snapshot, the unbind; then the bus flush at its exit.
            let _ = engine.disable(gpu, id);
            if let Some(channel) = self.channels[index].as_mut() {
                channel.enabled = false;
                channel.enable_staged = false;
            }
            let mut preempt_confirmed = true;
            if let Some(group_id) = group_id {
                if engine.preempt_group(gpu, group_id, true, None) != status::OK {
                    preempt_confirmed =
                        engine.rc_recover_preempt_timeout(gpu, runlist, allow_shared_gr_reset)
                            && engine.preempt_group(gpu, group_id, true, None) == status::OK;
                }
                engine.bus_flush(gpu);
            }
            if !preempt_confirmed {
                removal_confirmed = false;
            } else if on_runlist || removal_unconfirmed {
                if engine.runlist_wait(gpu, runlist) == status::OK {
                    if on_runlist {
                        if let Some(channel) = self.channels[index].as_mut() {
                            channel.on_runlist = false;
                            channel.runlist_removal_state = 2;
                        }
                    }
                    let (rm_st, _, submit_attempted) =
                        self.submit_runlist_internal(engine, gpu, runlist);
                    if rm_st == status::OK {
                        for idx in 0..self.channels.len() {
                            if let Some(ch) = self.channels[idx].as_mut() {
                                if ch.gpu == gpu && ch.runlist == runlist && !ch.on_runlist {
                                    ch.runlist_removal_state = 0;
                                }
                            }
                        }
                        self.finalize_retired_on_runlist_with(engine, memory_os, gpu, runlist);
                    } else {
                        removal_confirmed = false;
                        if let Some(channel) = self.channels[index].as_mut() {
                            if channel.runlist_removal_state == 2 {
                                if !submit_attempted {
                                    channel.on_runlist = true;
                                    channel.runlist_removal_state = 0;
                                } else {
                                    channel.runlist_removal_state = 1;
                                }
                            }
                        }
                    }
                } else {
                    removal_confirmed = false;
                }
            } else if bound && engine.runlist_wait(gpu, runlist) != status::OK {
                removal_confirmed = false;
            }
            if removal_confirmed {
                engine.runlist_flush(gpu);
                engine.channel_status(gpu, id);
                if engine.unbind(gpu, id) == status::OK {
                    if let Some(channel) = self.channels[index].as_mut() {
                        channel.bound = false;
                    }
                } else {
                    removal_confirmed = false;
                }
            }
        }
        engine.bus_flush(gpu);
        if several && !flag_3b0 {
            self.for_each_member_in_order(client, group_handle, count, |member| {
                engine.channel_status(gpu, member.id);
                if member.enabled && member.id != id {
                    let _ = engine.enable(gpu, member.id);
                }
            });
            if let Some(group_id) = group_id {
                let _ = engine.preempt_group(gpu, group_id, false, None);
            }
            self.for_each_member_in_order(client, group_handle, count, |member| {
                engine.channel_status(gpu, member.id);
            });
            if removal_confirmed && engine.engine_runlist(gpu, ENGINE_GR0) == Some(runlist) {
                if let Some(group_id) = group_id {
                    self.for_each_member_in_order(client, group_handle, count, |member| {
                        if member.id != id && member.enabled {
                            engine.gr_clear_sibling(gpu, group_id, member.instance);
                        }
                    });
                }
            }
        }
        // `_nv028129rm`: the release check.
        engine.channel_status(gpu, id);
        if (flag_3b0 || removal_confirmed)
            && let Some(channel) = self.channels[index].as_mut()
        {
            channel.physical = 0;
        }
    }

    /// An internal child went (the resource server destroyed its handle): the physical
    /// channel of a channel, or a legacy context share of a group.
    pub fn internal_free(&mut self, engine: &mut dyn Engine, client: u32, handle: u32) {
        self.internal_free_internal(engine, None, client, handle);
    }

    pub fn internal_free_with_memory(
        &mut self,
        engine: &mut dyn Engine,
        memory: &mut memory::Table<A>,
        os: &mut dyn OsMemory,
        client: u32,
        handle: u32,
    ) {
        {
            let mut target = UserdReleaseTarget { memory, os };
            self.internal_free_internal(engine, Some(&mut target), client, handle);
        }
        self.drain_retired_userds(memory, os);
    }

    fn internal_free_internal(
        &mut self,
        engine: &mut dyn Engine,
        memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        client: u32,
        handle: u32,
    ) {
        if handle == 0 {
            return;
        }
        if let Some(index) = self.channels.iter().position(|slot| {
            slot.is_some_and(|channel| {
                !channel.retire_pending && channel.client == client && channel.physical == handle
            })
        }) {
            self.stop_channel(engine, memory_os, index);
            return;
        }
        if self.share(client, handle).is_some() {
            self.share_free(client, handle);
        }
        for group in self.groups.iter_mut().flatten() {
            if group.client != client {
                continue;
            }
            if group.context == handle {
                group.context = 0;
            }
            if group.graphics_context == handle {
                group.graphics_context = 0;
            }
            for share in group.legacy_shares.iter_mut() {
                if *share == handle {
                    *share = 0;
                }
            }
        }
    }

    /// Whether a channel on `gpu` was built with the page directory at `root` in that aperture.
    pub(super) fn root_in_use(&self, gpu: u32, root: u64, sysmem: bool) -> bool {
        self.channels.iter().flatten().any(|ch| {
            ch.gpu == gpu
                && ch.roots.is_some_and(|slot| {
                    self.roots[slot].as_ref().unwrap().contains(&(root, sysmem))
                })
        })
    }

    // Inlined so the callers keep reading `channel` field by field: an out-of-line call takes
    // the whole copied `Channel`, which the kernel object may only move as a `memcpy` call.
    #[inline(always)]
    fn free_channel_instance(&mut self, engine: &mut dyn Engine, index: usize, channel: &Channel) {
        if let Some(slot) = channel.roots {
            self.roots.clear_slot(slot);
        }
        self.channels.clear_slot(index);
        // A UVM retain pins the instance block: mark the pre-reserved deferred record as
        // retired so the last `uvm_unpin` returns it to the engine pool without allocating
        // during teardown, and always notify the UVM reclaimer that root refs are cleared.
        if self.uvm_pinned(channel.gpu, channel.instance.address) {
            let mut marked = false;
            for slot in self.deferred_instances.iter_mut() {
                if let Some(d) = slot.as_mut()
                    && d.gpu == channel.gpu
                    && d.instance.address == channel.instance.address
                {
                    d.retired = true;
                    marked = true;
                    break;
                }
            }
            debug_assert!(marked, "uvm_pin must pre-reserve deferred_instances slot");
        } else {
            engine.instance_free(channel.gpu, channel.id, channel.instance);
        }
        engine.channel_retired(channel.gpu);
    }

    /// `kchannelDestruct_IMPL` `_nv039971rm` once the engine objects and the physical
    /// channel are gone: the instance memory, the group membership and the channel id.
    pub fn channel_free(&mut self, engine: &mut dyn Engine, client: u32, handle: u32) {
        self.channel_free_internal(engine, None, client, handle);
    }

    pub fn channel_free_with_memory(
        &mut self,
        engine: &mut dyn Engine,
        memory: &mut memory::Table<A>,
        os: &mut dyn OsMemory,
        client: u32,
        handle: u32,
    ) {
        {
            let mut target = UserdReleaseTarget { memory, os };
            self.channel_free_internal(engine, Some(&mut target), client, handle);
        }
        self.drain_retired_userds(memory, os);
    }

    fn channel_free_internal(
        &mut self,
        engine: &mut dyn Engine,
        memory_os: Option<&mut UserdReleaseTarget<'_, A>>,
        client: u32,
        handle: u32,
    ) {
        let Some(index) = self.channels.iter().position(|slot| {
            slot.is_some_and(|channel| {
                !channel.retire_pending && channel.client == client && channel.handle == handle
            })
        }) else {
            return;
        };
        // Engine objects the resource server did not free first leave with the channel.
        for slot in self.objects.iter_mut() {
            if slot.is_some_and(|object| object.client == client && object.channel == handle) {
                *slot = None;
            }
        }
        if self.channels[index].is_some_and(|channel| channel.physical != 0) {
            self.stop_channel(engine, memory_os, index);
        }
        let channel = self.channels[index].expect("slot is live");
        let group_handle = channel.group;
        if channel.bound {
            // Removal from an in-flight runlist could not be confirmed yet; defer unbind and
            // instance release until recovery waits for the pending runlist and submits an
            // updated image without this channel.
            if let Some(ch) = self.channels[index].as_mut() {
                ch.retire_pending = true;
                ch.on_runlist = false;
                ch.client = 0;
                ch.handle = 0;
                ch.group = 0;
                ch.physical = 0;
                ch.notifier = None;
                ch.pending_xid = None;
                ch.share = 0;
                ch.space = 0;
                ch.userd_memory = 0;
            }
        } else {
            self.free_channel_instance(engine, index, &channel);
        }
        // kchangrpRemoveChannel: an empty group has no runlist.
        if self.member_count(client, group_handle) == 0 {
            if let Some(group) = self.group_mut(client, group_handle) {
                group.runlist_assigned = false;
            }
        }
    }

    /// The physical channel of a channel: a child of the channel, destroyed before it.
    pub fn physical_of(&self, client: u32, channel: u32) -> Option<u32> {
        self.channel(client, channel)
            .map(|channel| channel.physical)
            .filter(|physical| *physical != 0)
    }

    /// A context share of the group whose class 0x93 object is `handle`: the shares are
    /// dependants of that object. The one with the highest handle first (observed).
    pub fn share_of_context(&self, client: u32, handle: u32) -> Option<u32> {
        let group = self
            .groups
            .iter()
            .flatten()
            .find(|group| group.client == client && group.context == handle && handle != 0)?;
        self.shares
            .iter()
            .flatten()
            .filter(|share| share.client == client && share.group == group.handle)
            .map(|share| share.handle)
            .max()
    }

    /// A channel that names `memory` as its error notifier (the channel is a dependant of
    /// the memory object).
    pub fn notified_by(&self, client: u32, memory: u32) -> Option<u32> {
        self.channels
            .iter()
            .flatten()
            .find(|channel| {
                !channel.retire_pending
                    && channel.client == client
                    && channel
                        .notifier
                        .is_some_and(|notifier| notifier.memory == memory)
            })
            .map(|channel| channel.handle)
    }
    /// A channel that uses the context share `share`.
    pub fn sharing(&self, client: u32, share: u32) -> Option<u32> {
        self.channels
            .iter()
            .flatten()
            .find(|channel| {
                !channel.retire_pending && channel.client == client && channel.share == share
            })
            .map(|channel| channel.handle)
    }
    /// A group or context share bound to the address space object `space`.
    pub fn in_space(&self, client: u32, space: u32) -> Option<u32> {
        self.shares
            .iter()
            .flatten()
            .find(|share| share.client == client && share.space == space)
            .map(|share| share.handle)
            .or_else(|| {
                self.groups
                    .iter()
                    .flatten()
                    .find(|group| group.client == client && group.space == Some(space))
                    .map(|group| group.handle)
            })
    }
    /// The memory object `memory` is being freed: channels that keep their USERD in it
    /// hold on to its frames. Returns whether there is such a channel.
    pub fn userd_released(&mut self, client: u32, memory: u32) -> bool {
        let mut held = false;
        for channel in self.channels.iter_mut().flatten() {
            if channel.client == client && channel.userd_memory == memory && memory != 0 {
                channel.userd_memory = 0;
                held = true;
            }
        }
        held
    }
    /// Whether a channel still holds the video frames of a freed memory object at `base`.
    pub fn userd_orphan(&self, gpu: u32, base: u64) -> bool {
        self.channels.iter().flatten().any(|channel| {
            channel.gpu == gpu
                && channel.userd_aperture == Aperture::Video
                && !channel.internal_userd
                && channel.userd_memory == 0
                && channel.userd_base == base
        })
    }
    /// Whether any live channel still uses system-memory USERD pages `pages`.
    pub fn has_sysmem_userd(&self, pages: OsToken) -> bool {
        pages != 0
            && self.channels.iter().flatten().any(|channel| {
                channel.userd_aperture == Aperture::SystemCoherent && channel.userd_pages == pages
            })
    }

    /// `bIsContextBound`: `nvGpuOpsBindChannelResources` sets it, `nvGpuOpsStopChannel`
    /// clears it. Returns false when the client has no such channel.
    pub fn set_context_bound(&mut self, client: u32, channel: u32, bound: bool) -> bool {
        match self.channel_mut(client, channel) {
            Some(channel) => {
                channel.context_bound = bound;
                true
            }
            None => false,
        }
    }

    /// `nvGpuOpsStopChannel` on a channel the engine has just disabled and preempted: clears
    /// `bIsContextBound`, and the enable that a sibling's teardown restores
    /// (`channel_free_internal`), so the stopped channel stays off. `enable_staged` is left as it
    /// was: a retry of a group schedule whose submit timed out enables only the members whose
    /// enable is not yet staged, so clearing it would let that retry enable the stopped channel.
    /// Returns false when the client has no such channel.
    pub fn mark_stopped(&mut self, client: u32, channel: u32) -> bool {
        match self.channel_mut(client, channel) {
            Some(channel) => {
                channel.context_bound = false;
                channel.enabled = false;
                true
            }
            None => false,
        }
    }

    /// What `nvGpuOpsRetainChannel` reads of a user channel.
    pub fn channel_info(&self, client: u32, channel: u32) -> Option<ChannelInfo> {
        let channel = self.channel(client, channel)?;
        let group = self.group(client, channel.group)?;
        Some(ChannelInfo {
            gpu: channel.gpu,
            id: channel.id,
            runlist: channel.runlist,
            runlist_set: channel.runlist_set,
            group: channel.group,
            group_id: group.id,
            share: channel.share,
            veid: channel.veid,
            space: channel.space,
            instance: channel.instance,
            context_bound: channel.context_bound,
        })
    }
}

fn apply(engine: &mut dyn Engine, gpu: u32, instance: Instance, op: Op) -> NvStatus {
    match op {
        Op::Write(words) => engine.instance_write(gpu, instance, words),
        Op::Write64 { offset, value } => engine.instance_write64(gpu, instance, offset, value),
        Op::Flush => {
            engine.instance_flush(gpu, instance);
            status::OK
        }
        Op::Modify { offset, clear, set } => {
            engine.instance_modify(gpu, instance, offset, clear, set)
        }
    }
}

/// Inputs of the physical channel construction.
#[derive(Clone, Copy)]
struct SysmemUserd {
    pages: OsToken,
    offset: u64,
    size: u64,
    kernel_mapped: bool,
}

struct Physical<'a> {
    client: u32,
    group: &'a Group,
    gpu: u32,
    id: u32,
    veid: u32,
    runqueue: u8,
    gpfifo: u64,
    entries: u32,
    instance: Instance,
    space: &'a SpaceInfo,
    directory: PageDir,
    /// Valid subcontexts of the instance block.
    subcontexts: u64,
    legacy: bool,
    userd: u64,
    userd_aperture: Aperture,
    userd_sysmem: Option<SysmemUserd>,
    userd_words: [u32; 2],
    acquire_timeout: bool,
    privileged: bool,
}

/// The RAMFC of a new channel as the write sequence of `_nv028300rm`; the values are
/// those of `fifo::initialize_ramfc`.
#[inline(never)]
fn ramfc(parameters: &RamfcParameters, sink: &mut dyn FnMut(Op) -> NvStatus) -> NvStatus {
    let mut memory = [0u8; image::RAMFC_IMAGE_BYTES];
    if fifo::initialize_ramfc(&mut memory, *parameters, &mut ImageOnly).is_err() {
        return status::INVALID_ARGUMENT;
    }
    image::ramfc_words(&memory, parameters, sink)
}

impl<A: RmAlloc> RunlistOwner for Table<A> {
    fn submit_runlist(&self, engine: &mut dyn Engine, gpu: u32, runlist: u32) -> NvStatus {
        Table::submit_runlist(self, engine, gpu, runlist)
    }
    fn has_client_entries(&self, gpu: u32, runlist: u32) -> bool {
        self.channels
            .iter()
            .flatten()
            .any(|ch| ch.gpu == gpu && ch.runlist == runlist && (ch.on_runlist || ch.bound))
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::rmapi::memory::NoOs;

    struct DummyResolver;
    impl Resolver for DummyResolver {
        fn space(&self, _: u32, _: u32) -> Result<SpaceInfo, NvStatus> {
            Err(status::OBJECT_NOT_FOUND)
        }
        fn memory(&self, _: u32, _: u32) -> Option<MemoryInfo> {
            None
        }
    }

    struct PromoteEngine;
    impl Engine for PromoteEngine {
        fn present(&self, _: u32) -> bool {
            true
        }
        fn kernel_ids(&mut self, _: u32) -> KernelIds {
            KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 64,
            }
        }
        fn engine_runlist(&mut self, _: u32, _: u32) -> Option<u32> {
            Some(0)
        }
        fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
            RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: None,
                subdevice: 0,
            }
        }
        fn timestamp(&mut self, _: u32) -> [u32; 2] {
            [0, 0]
        }
        fn dummy_page(&mut self, _: u32) -> Option<u64> {
            Some(0x1000)
        }
        fn method_buffers_alloc(&mut self, _: u32, _: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
            Ok([0x2000, 0x3000])
        }
        fn method_buffers_free(&mut self, _: u32, _: u32) {}
        fn instance_alloc(&mut self, _: u32, _: u32) -> Result<Instance, NvStatus> {
            Ok(Instance {
                address: 0x4000,
                aperture: Aperture::Video,
            })
        }
        fn instance_free(&mut self, _: u32, _: u32, _: Instance) {}
        fn instance_begin(&mut self, _: u32, _: Instance, _: Phase) -> NvStatus {
            status::OK
        }
        fn instance_end(&mut self, _: u32, _: Instance, _: Phase) {}
        fn instance_zero(&mut self, _: u32, _: Instance, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn instance_write(&mut self, _: u32, _: Instance, _: &[(u32, u32)]) -> NvStatus {
            status::OK
        }
        fn instance_write64(&mut self, _: u32, _: Instance, _: u32, _: u64) -> NvStatus {
            status::OK
        }
        fn instance_flush(&mut self, _: u32, _: Instance) {}
        fn instance_modify(&mut self, _: u32, _: Instance, _: u32, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> NvStatus {
            status::OK
        }
        fn bind(&mut self, _: u32, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn enable(&mut self, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn disable(&mut self, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn channel_idle(&mut self, _: u32, _: u32) {}
        fn unbind(&mut self, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn channel_status(&mut self, _: u32, _: u32) -> u32 {
            0
        }
        fn bus_flush(&mut self, _: u32) {}
        fn runlist_flush(&mut self, _: u32) {}
        fn runlist_begin(&mut self, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
            status::OK
        }
        fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
            status::OK
        }
        fn runlist_submit(&mut self, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), NvStatus> {
            Ok((DEFAULT_TIMESLICE_TIMEOUT, DEFAULT_TIMESLICE_SCALE))
        }
        fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> NvStatus {
            status::OK
        }
        fn preempt_group(&mut self, _: u32, _: u32, _: bool, _: Option<u32>) -> NvStatus {
            status::OK
        }
        fn gr_object_alloc(&mut self, _: u32, _: &GrObject) -> NvStatus {
            status::OK
        }
        fn gr_object_free(&mut self, _: u32, _: &GrObject) {}
        fn gr_context_buffers(
            &mut self,
            _: u32,
            _: u32,
            _: &mut [ContextBuffer; CONTEXT_BUFFERS],
        ) -> Result<usize, NvStatus> {
            Ok(0)
        }
        fn promote_ctx(
            &mut self,
            _: u32,
            _: u32,
            _: u32,
            _: Instance,
            _: &[PromoteEntry],
        ) -> NvStatus {
            status::OK
        }
        fn evict_ctx(&mut self, _: u32, _: u32, _: u32, _: Instance) -> NvStatus {
            status::OK
        }
    }

    #[test]
    fn channel_controls_reject_short_param_buffers() {
        let mut table = Table::new();
        let mut engine = NoEngine;
        let mut os = NoOs;
        let resolver = DummyResolver;
        assert_eq!(
            table.schedule(&mut engine, &resolver, 1, 2, &[0u8; 2]),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(
            table.set_timeslice(&mut engine, 1, 2, &[0u8; 7]),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(
            table.preempt(&mut engine, 1, 2, &[0u8; 7]),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(
            table.class_engine_id(1, 2, &mut [0u8; 15]),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(
            table.work_submit_token(&mut engine, &mut os, 1, 2, &mut [0u8; 3]),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(
            table.channel_list(1, &mut [0u8; 3], &mut []),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(
            table.context_buffer_size(&mut engine, &resolver, 1, &mut [0u8; 15]),
            status::INVALID_PARAM_STRUCT
        );
    }

    #[test]
    fn promote_and_evict_ctx_do_not_clobber_other_clients_with_same_group_handle() {
        let mut table = Table::new();
        let mut engine = PromoteEngine;
        let shared_group_handle = 0xcaf0_0001u32;
        let shared_chan_handle = 0xcaf0_0002u32;
        for (idx, client) in [0xc1d0_0001u32, 0xc1d0_0002u32].into_iter().enumerate() {
            let g_slot = table.groups.alloc_slot().unwrap();
            table.groups[g_slot] = Some(Group {
                client,
                handle: shared_group_handle,
                gpu: 0,
                space: None,
                error_notifier: 0,
                engine_param: 0,
                id: idx as u32,
                unique_id: (idx + 1) as u32,
                runlist: 0,
                runlist_assigned: true,
                timeslice_us: DEFAULT_TIMESLICE_US,
                interleave_level: 1,
                legacy: false,
                subcontexts: 0,
                method_buffers: [0x2000, 0x3000],
                context: 0,
                graphics_context: 0,
                legacy_shares: [0; 2],
                in_use: false,
                schedule_pending: false,
            });
            let c_slot = table.channels.alloc_slot().unwrap();
            table.channels[c_slot] = Some(Channel {
                client,
                handle: shared_chan_handle,
                physical: 0,
                gpu: 0,
                group: shared_group_handle,
                group_id: 0,
                share: 0,
                space: 0,
                veid: 0,
                id: idx as u32,
                cid: (idx + 1) as u32,
                runlist: 0,
                runlist_set: true,
                runqueue: 0,
                flag_3b0: false,
                instance: Instance {
                    address: 0x4000 + (idx as u64) * 0x1000,
                    aperture: Aperture::Video,
                },
                userd_memory: 0,
                userd_base: 0,
                userd: 0,
                userd_aperture: Aperture::Video,
                userd_pages: 0,
                internal_userd: false,
                pascal_bar1_userd: false,
                gpfifo: 0,
                entries: 16,
                roots: None,
                notifier: None,
                pending_xid: None,
                token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
                disables: 0,
                bound: false,
                enabled: false,
                on_runlist: false,
                runlist_removal_state: 0,
                enable_staged: false,
                context_bound: false,
                rm_group: 0,
                retire_pending: false,
            });
        }

        // Client 1 promotes MAIN buffer -> only client 1's channel becomes bound.
        let mut promote = [0u8; 560];
        put(&mut promote, 12, 0xc1d0_0001);
        put(&mut promote, 16, shared_chan_handle);
        put(&mut promote, 40, 1); // entryCount = 1, buffer_id = 0 (MAIN)
        assert_eq!(
            table.promote_ctx(&mut engine, 0xc1d0_0001, &promote),
            status::OK
        );
        assert!(
            table
                .channel(0xc1d0_0001, shared_chan_handle)
                .unwrap()
                .bound
        );
        assert!(
            !table
                .channel(0xc1d0_0002, shared_chan_handle)
                .unwrap()
                .bound
        );

        // Client 2 promotes MAIN buffer, then client 1 evicts -> client 2 stays bound.
        put(&mut promote, 12, 0xc1d0_0002);
        assert_eq!(
            table.promote_ctx(&mut engine, 0xc1d0_0002, &promote),
            status::OK
        );
        assert!(
            table
                .channel(0xc1d0_0002, shared_chan_handle)
                .unwrap()
                .bound
        );

        let mut evict = [0u8; 20];
        put(&mut evict, 12, 0xc1d0_0001);
        put(&mut evict, 16, shared_chan_handle);
        assert_eq!(
            table.evict_ctx(&mut engine, 0xc1d0_0001, &evict),
            status::OK
        );
        assert!(
            !table
                .channel(0xc1d0_0001, shared_chan_handle)
                .unwrap()
                .bound
        );
        assert!(
            table
                .channel(0xc1d0_0002, shared_chan_handle)
                .unwrap()
                .bound
        );
    }

    struct ScheduleRetryEngine {
        fail_submit: Option<NvStatus>,
        fail_first_preempt: bool,
        gr_reset_busy: bool,
        fail_unbind_channel: Option<u32>,
        preempt_calls: u32,
        observed_allow_gr_reset: Option<bool>,
        binds: u32,
        enables: u32,
        submits: u32,
        emitted_channels: u32,
    }

    impl ScheduleRetryEngine {
        fn new(fail_submit: Option<NvStatus>) -> Self {
            Self {
                fail_submit,
                fail_first_preempt: false,
                gr_reset_busy: false,
                fail_unbind_channel: None,
                preempt_calls: 0,
                observed_allow_gr_reset: None,
                binds: 0,
                enables: 0,
                submits: 0,
                emitted_channels: 0,
            }
        }
    }

    impl Engine for ScheduleRetryEngine {
        fn present(&self, _: u32) -> bool {
            true
        }
        fn kernel_ids(&mut self, _: u32) -> KernelIds {
            KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 64,
            }
        }
        fn engine_runlist(&mut self, _: u32, _: u32) -> Option<u32> {
            Some(0)
        }
        fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
            RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: None,
                subdevice: 0,
            }
        }
        fn timestamp(&mut self, _: u32) -> [u32; 2] {
            [0, 0]
        }
        fn dummy_page(&mut self, _: u32) -> Option<u64> {
            Some(0x1000)
        }
        fn method_buffers_alloc(&mut self, _: u32, _: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
            Ok([0x2000, 0x3000])
        }
        fn method_buffers_free(&mut self, _: u32, _: u32) {}
        fn instance_alloc(&mut self, _: u32, _: u32) -> Result<Instance, NvStatus> {
            Ok(Instance {
                address: 0x4000,
                aperture: Aperture::Video,
            })
        }
        fn instance_free(&mut self, _: u32, _: u32, _: Instance) {}
        fn instance_begin(&mut self, _: u32, _: Instance, _: Phase) -> NvStatus {
            status::OK
        }
        fn instance_end(&mut self, _: u32, _: Instance, _: Phase) {}
        fn instance_zero(&mut self, _: u32, _: Instance, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn instance_write(&mut self, _: u32, _: Instance, _: &[(u32, u32)]) -> NvStatus {
            status::OK
        }
        fn instance_write64(&mut self, _: u32, _: Instance, _: u32, _: u64) -> NvStatus {
            status::OK
        }
        fn instance_flush(&mut self, _: u32, _: Instance) {}
        fn instance_modify(&mut self, _: u32, _: Instance, _: u32, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> NvStatus {
            status::OK
        }
        fn bind(&mut self, _: u32, _: u32, _: u32) -> NvStatus {
            self.binds += 1;
            status::OK
        }
        fn enable(&mut self, _: u32, _: u32) -> NvStatus {
            self.enables += 1;
            status::OK
        }
        fn disable(&mut self, _: u32, _: u32) -> NvStatus {
            status::OK
        }
        fn channel_idle(&mut self, _: u32, _: u32) {}
        fn unbind(&mut self, _: u32, channel: u32) -> NvStatus {
            if self.fail_unbind_channel == Some(channel) {
                status::INVALID_STATE
            } else {
                status::OK
            }
        }
        fn channel_status(&mut self, _: u32, _: u32) -> u32 {
            0
        }
        fn bus_flush(&mut self, _: u32) {}
        fn runlist_flush(&mut self, _: u32) {}
        fn runlist_begin(&mut self, _: u32, _: u32) -> NvStatus {
            self.emitted_channels = 0;
            status::OK
        }
        fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
            status::OK
        }
        fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
            self.emitted_channels += 1;
            status::OK
        }
        fn runlist_submit(&mut self, _: u32, _: u32) -> NvStatus {
            self.submits += 1;
            self.fail_submit.unwrap_or(status::OK)
        }
        fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), NvStatus> {
            Ok((DEFAULT_TIMESLICE_TIMEOUT, DEFAULT_TIMESLICE_SCALE))
        }
        fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> NvStatus {
            status::OK
        }
        fn preempt_group(&mut self, _: u32, _: u32, _: bool, _: Option<u32>) -> NvStatus {
            self.preempt_calls += 1;
            if self.fail_first_preempt && self.preempt_calls == 1 {
                NvStatus(0x65) // NV_ERR_TIMEOUT
            } else {
                status::OK
            }
        }
        fn rc_recover_preempt_timeout(
            &mut self,
            _: u32,
            _: u32,
            allow_shared_gr_reset: bool,
        ) -> bool {
            self.observed_allow_gr_reset = Some(allow_shared_gr_reset);
            allow_shared_gr_reset
        }
        fn gr_reset_in_flight(&self, _: u32) -> bool {
            self.gr_reset_busy
        }
        fn gr_object_alloc(&mut self, _: u32, _: &GrObject) -> NvStatus {
            status::OK
        }
        fn gr_object_free(&mut self, _: u32, _: &GrObject) {}
        fn gr_context_buffers(
            &mut self,
            _: u32,
            _: u32,
            _: &mut [ContextBuffer; CONTEXT_BUFFERS],
        ) -> Result<usize, NvStatus> {
            Ok(0)
        }
        fn promote_ctx(
            &mut self,
            _: u32,
            _: u32,
            _: u32,
            _: Instance,
            _: &[PromoteEntry],
        ) -> NvStatus {
            status::OK
        }
        fn evict_ctx(&mut self, _: u32, _: u32, _: u32, _: Instance) -> NvStatus {
            status::OK
        }
    }

    fn seed_group_and_channel(table: &mut Table, client: u32, group: u32, channel: u32) {
        let g_slot = table.groups.alloc_slot().unwrap();
        table.groups[g_slot] = Some(Group {
            client,
            handle: group,
            gpu: 0,
            space: None,
            error_notifier: 0,
            engine_param: 0,
            id: 1,
            unique_id: 1,
            runlist: 0,
            runlist_assigned: true,
            timeslice_us: DEFAULT_TIMESLICE_US,
            interleave_level: 1,
            legacy: false,
            subcontexts: 0,
            method_buffers: [0x2000, 0x3000],
            context: 0,
            graphics_context: 0,
            legacy_shares: [0; 2],
            in_use: false,
            schedule_pending: false,
        });
        let c_slot = table.channels.alloc_slot().unwrap();
        table.channels[c_slot] = Some(Channel {
            client,
            handle: channel,
            physical: 0,
            gpu: 0,
            group,
            group_id: 0,
            share: 0,
            space: 0,
            veid: 0,
            id: 2,
            cid: 2,
            runlist: 0,
            runlist_set: true,
            runqueue: 0,
            flag_3b0: false,
            instance: Instance {
                address: 0x4000,
                aperture: Aperture::Video,
            },
            userd_memory: 0,
            internal_userd: false,
            pascal_bar1_userd: false,
            userd_base: 0,
            userd: 0,
            userd_aperture: Aperture::Video,
            userd_pages: 0,
            gpfifo: 0,
            entries: 16,
            roots: None,
            notifier: None,
            pending_xid: None,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            disables: 0,
            bound: false,
            enabled: false,
            on_runlist: false,
            runlist_removal_state: 0,
            enable_staged: false,
            context_bound: false,
            rm_group: 0,
            retire_pending: false,
        });
    }

    #[test]
    fn rc_retry_delivers_the_pending_xid_after_dma_unmap() {
        let (client, group, handle) = (1, 2, 3);
        let mut table = Table::new();
        seed_group_and_channel(&mut table, client, group, handle);
        let mut os = crate::rmapi::channel_tests::TestOs::default();
        let pages = os.alloc_pages(0, 1, 0x1000, false, 0, -1).unwrap();
        table.channel_mut(client, handle).unwrap().notifier = Some(Notifier {
            memory: 4,
            pages,
            video: None,
            size: NOTIFICATION_BYTES,
            kernel_mapped: false,
        });
        let mut engine = ScheduleRetryEngine::new(None);
        os.busy_write = true;
        assert_eq!(
            table.rc_recover_by_instance(&mut engine, &mut os, 0, 0x4000, 31, 1),
            Some((2, 1, 0, 0))
        );
        table.retry_xid_notifications(&mut os);
        assert!(table.channel(client, handle).unwrap().pending_xid.is_some());
        assert!(os.stored.is_empty());

        os.busy_write = false;
        table.retry_xid_notifications(&mut os);
        assert!(table.channel(client, handle).unwrap().pending_xid.is_none());
        assert_eq!(os.stored[&(pages, 8)], 31u32.to_le_bytes());
        assert_eq!(os.stored[&(pages, 12)], 1u16.to_le_bytes());
        assert_eq!(os.stored[&(pages, 14)], 0xffffu16.to_le_bytes());
    }

    #[test]
    fn schedule_pending_uses_submit_only_retry_until_rc_recovery_clears_membership() {
        let (client, group, channel) = (0xc1d0_0001u32, 0xa06c_0001u32, 0xc56f_0001u32);
        let resolver = DummyResolver;
        let enable_params = [1u8, 0, 0];

        // 1. Fast submit-only retry succeeds when no recovery cleared membership.
        let mut t1 = Table::new();
        seed_group_and_channel(&mut t1, client, group, channel);
        let mut eng1 = ScheduleRetryEngine::new(Some(NvStatus(0x65)));
        assert_eq!(
            t1.schedule(&mut eng1, &resolver, client, group, &enable_params),
            NvStatus(0x65)
        );
        assert_eq!(eng1.binds, 1);
        assert_eq!(eng1.enables, 1);
        assert!(t1.group(client, group).unwrap().in_use);
        assert!(t1.group(client, group).unwrap().schedule_pending);

        eng1.fail_submit = None;
        assert_eq!(
            t1.schedule(&mut eng1, &resolver, client, group, &enable_params),
            status::OK
        );
        assert_eq!(eng1.binds, 1);
        assert_eq!(eng1.enables, 1);
        assert_eq!(eng1.emitted_channels, 1);
        assert!(!t1.group(client, group).unwrap().schedule_pending);

        // 2. If RC recovery runs after schedule_pending was set, membership and schedule_pending
        // are cleared so the next schedule takes the full bind/enable/runlist path.
        let mut t2 = Table::new();
        seed_group_and_channel(&mut t2, client, group, channel);
        let mut eng2 = ScheduleRetryEngine::new(Some(NvStatus(0x65)));
        let mut os2 = NoOs;
        assert_eq!(
            t2.schedule(&mut eng2, &resolver, client, group, &enable_params),
            NvStatus(0x65)
        );
        eng2.fail_submit = None;
        // The fault's instance pointer finds the channel's space.
        assert_eq!(t2.space_by_instance(0, 0x4000), Some((client, 0)));
        assert_eq!(t2.space_by_instance(1, 0x4000), None);
        assert_eq!(t2.space_by_instance(0, 0x5000), None);
        assert!(t2
            .rc_recover_by_instance(&mut eng2, &mut os2, 0, 0x4000, 31, 0)
            .is_some());
        assert!(!t2.group(client, group).unwrap().in_use);
        assert!(!t2.group(client, group).unwrap().schedule_pending);
        assert!(!t2.channel(client, channel).unwrap().bound);
        assert!(!t2.channel(client, channel).unwrap().enabled);
        assert!(!t2.channel(client, channel).unwrap().on_runlist);

        assert_eq!(
            t2.schedule(&mut eng2, &resolver, client, group, &enable_params),
            status::OK
        );
        assert_eq!(eng2.binds, 2);
        assert_eq!(eng2.enables, 2);
        assert_eq!(eng2.emitted_channels, 1);
        assert!(t2.channel(client, channel).unwrap().bound);
        assert!(t2.channel(client, channel).unwrap().enabled);
        assert!(t2.channel(client, channel).unwrap().on_runlist);

        // 3. Even if schedule_pending were left set with invalidated membership, schedule() must
        // fall back to the full bind/enable path rather than submitting an empty runlist image.
        let mut t3 = Table::new();
        seed_group_and_channel(&mut t3, client, group, channel);
        let mut eng3 = ScheduleRetryEngine::new(None);
        t3.group_mut(client, group).unwrap().schedule_pending = true;
        assert_eq!(
            t3.schedule(&mut eng3, &resolver, client, group, &enable_params),
            status::OK
        );
        assert_eq!(eng3.binds, 1);
        assert_eq!(eng3.enables, 1);
        assert_eq!(eng3.emitted_channels, 1);
        assert!(t3.channel(client, channel).unwrap().bound);
        assert!(t3.channel(client, channel).unwrap().enabled);
        assert!(t3.channel(client, channel).unwrap().on_runlist);
        assert!(!t3.group(client, group).unwrap().schedule_pending);
    }

    #[test]
    fn schedule_pending_honors_b_skip_enable_and_preserves_disable_refs_across_new_members() {
        let (client, group, ch_a, ch_b) = (
            0xc1d0_0001u32,
            0xa06c_0001u32,
            0xc56f_0001u32,
            0xc56f_0002u32,
        );
        let resolver = DummyResolver;

        // 1. [1, 0, 1] (bSkipEnable=1) times out -> [1, 0, 1] retry stays submit-only, then
        // [1, 0, 0] calls engine.enable before clearing schedule_pending.
        let mut t1 = Table::new();
        seed_group_and_channel(&mut t1, client, group, ch_a);
        let mut eng1 = ScheduleRetryEngine::new(Some(NvStatus(0x65)));
        assert_eq!(
            t1.schedule(&mut eng1, &resolver, client, group, &[1, 0, 1]),
            NvStatus(0x65)
        );
        assert_eq!(eng1.binds, 1);
        assert_eq!(eng1.enables, 0);
        assert!(!t1.channel(client, ch_a).unwrap().enabled);
        assert!(!t1.channel(client, ch_a).unwrap().enable_staged);
        assert!(t1.group(client, group).unwrap().schedule_pending);

        // Identical [1, 0, 1] retry stays submit-only.
        assert_eq!(
            t1.schedule(&mut eng1, &resolver, client, group, &[1, 0, 1]),
            NvStatus(0x65)
        );
        assert_eq!(eng1.binds, 1);
        assert_eq!(eng1.enables, 0);

        // [1, 0, 0] retry performs the skipped enable step and clears schedule_pending.
        eng1.fail_submit = None;
        assert_eq!(
            t1.schedule(&mut eng1, &resolver, client, group, &[1, 0, 0]),
            status::OK
        );
        assert_eq!(eng1.binds, 1);
        assert_eq!(eng1.enables, 1);
        assert!(t1.channel(client, ch_a).unwrap().enabled);
        assert!(t1.channel(client, ch_a).unwrap().enable_staged);
        assert!(!t1.group(client, group).unwrap().schedule_pending);

        // 2. Channel A with 2 disable references loses only 1 on initial schedule timeout; when
        // flag_3b0 channel B joins, retry stages B without consuming A's remaining disable ref.
        let mut t2 = Table::new();
        seed_group_and_channel(&mut t2, client, group, ch_a);
        t2.channel_mut(client, ch_a).unwrap().disables = 2;
        let mut eng2 = ScheduleRetryEngine::new(Some(NvStatus(0x65)));
        assert_eq!(
            t2.schedule(&mut eng2, &resolver, client, group, &[1, 0, 0]),
            NvStatus(0x65)
        );
        assert_eq!(eng2.binds, 1);
        assert_eq!(eng2.enables, 0);
        assert_eq!(t2.channel(client, ch_a).unwrap().disables, 1);
        assert!(!t2.channel(client, ch_a).unwrap().enabled);
        assert!(t2.channel(client, ch_a).unwrap().enable_staged);
        assert!(t2.group(client, group).unwrap().schedule_pending);

        let b_slot = t2.channels.alloc_slot().unwrap();
        t2.channels[b_slot] = Some(Channel {
            client,
            handle: ch_b,
            physical: 0,
            gpu: 0,
            group,
            group_id: 0,
            share: 0,
            space: 0,
            veid: 0,
            id: 3,
            cid: 3,
            runlist: 0,
            runlist_set: true,
            runqueue: 0,
            flag_3b0: true,
            instance: Instance {
                address: 0x5000,
                aperture: Aperture::Video,
            },
            userd_memory: 0,
            internal_userd: false,
            pascal_bar1_userd: false,
            userd_base: 0,
            userd: 0,
            userd_aperture: Aperture::Video,
            userd_pages: 0,
            gpfifo: 0,
            entries: 16,
            roots: None,
            notifier: None,
            pending_xid: None,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            disables: 0,
            bound: false,
            enabled: false,
            on_runlist: false,
            runlist_removal_state: 0,
            enable_staged: false,
            context_bound: false,
            rm_group: 0,
            retire_pending: false,
        });

        eng2.fail_submit = None;
        assert_eq!(
            t2.schedule(&mut eng2, &resolver, client, group, &[1, 0, 0]),
            status::OK
        );
        // Only B was bound and enabled; A kept its remaining disable reference and stayed disabled.
        assert_eq!(eng2.binds, 2);
        assert_eq!(eng2.enables, 1);
        assert_eq!(eng2.emitted_channels, 2);
        assert_eq!(t2.channel(client, ch_a).unwrap().disables, 1);
        assert!(!t2.channel(client, ch_a).unwrap().enabled);
        assert!(t2.channel(client, ch_b).unwrap().bound);
        assert!(t2.channel(client, ch_b).unwrap().enabled);
        assert!(t2.channel(client, ch_b).unwrap().on_runlist);
        assert!(t2.channel(client, ch_b).unwrap().enable_staged);
        assert!(!t2.group(client, group).unwrap().schedule_pending);

        // 3. RC recovery invalidates prior staging so the next schedule stages members again.
        let mut os2 = NoOs;
        assert!(t2
            .rc_recover_by_instance(&mut eng2, &mut os2, 0, 0x4000, 31, 0)
            .is_some());
        assert!(!t2.channel(client, ch_a).unwrap().enable_staged);
        assert!(!t2.channel(client, ch_b).unwrap().enable_staged);
        assert_eq!(t2.channel(client, ch_a).unwrap().disables, 2);
        assert_eq!(t2.channel(client, ch_b).unwrap().disables, 1);
    }

    #[test]
    fn backend_runlist_max_entries_allows_legacy_8b_weighted_schedule() {
        struct LegacyCapEngine {
            inner: ScheduleRetryEngine,
        }
        impl Engine for LegacyCapEngine {
            fn present(&self, g: u32) -> bool {
                self.inner.present(g)
            }
            fn kernel_ids(&mut self, g: u32) -> KernelIds {
                self.inner.kernel_ids(g)
            }
            fn engine_runlist(&mut self, g: u32, e: u32) -> Option<u32> {
                self.inner.engine_runlist(g, e)
            }
            fn ramfc_policy(&mut self, g: u32) -> RamfcPolicy {
                self.inner.ramfc_policy(g)
            }
            fn timestamp(&mut self, g: u32) -> [u32; 2] {
                self.inner.timestamp(g)
            }
            fn dummy_page(&mut self, g: u32) -> Option<u64> {
                self.inner.dummy_page(g)
            }
            fn method_buffers_alloc(
                &mut self,
                g: u32,
                grp: u32,
            ) -> Result<[u64; RUNQUEUES], NvStatus> {
                self.inner.method_buffers_alloc(g, grp)
            }
            fn method_buffers_free(&mut self, g: u32, grp: u32) {
                self.inner.method_buffers_free(g, grp);
            }
            fn instance_alloc(&mut self, g: u32, ch: u32) -> Result<Instance, NvStatus> {
                self.inner.instance_alloc(g, ch)
            }
            fn instance_free(&mut self, g: u32, ch: u32, i: Instance) {
                self.inner.instance_free(g, ch, i);
            }
            fn instance_begin(&mut self, g: u32, i: Instance, p: Phase) -> NvStatus {
                self.inner.instance_begin(g, i, p)
            }
            fn instance_end(&mut self, g: u32, i: Instance, p: Phase) {
                self.inner.instance_end(g, i, p);
            }
            fn instance_zero(&mut self, g: u32, i: Instance, o: u32, b: u32) -> NvStatus {
                self.inner.instance_zero(g, i, o, b)
            }
            fn instance_write(&mut self, g: u32, i: Instance, w: &[(u32, u32)]) -> NvStatus {
                self.inner.instance_write(g, i, w)
            }
            fn instance_write64(&mut self, g: u32, i: Instance, o: u32, v: u64) -> NvStatus {
                self.inner.instance_write64(g, i, o, v)
            }
            fn instance_flush(&mut self, g: u32, i: Instance) {
                self.inner.instance_flush(g, i);
            }
            fn instance_modify(&mut self, g: u32, i: Instance, o: u32, c: u32, s: u32) -> NvStatus {
                self.inner.instance_modify(g, i, o, c, s)
            }
            fn userd_clear(&mut self, g: u32, a: u64, b: u32) -> NvStatus {
                self.inner.userd_clear(g, a, b)
            }
            fn bind(&mut self, g: u32, c: u32, w: u32) -> NvStatus {
                self.inner.bind(g, c, w)
            }
            fn enable(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.enable(g, c)
            }
            fn disable(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.disable(g, c)
            }
            fn channel_idle(&mut self, g: u32, c: u32) {
                self.inner.channel_idle(g, c);
            }
            fn unbind(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.unbind(g, c)
            }
            fn channel_status(&mut self, g: u32, c: u32) -> u32 {
                self.inner.channel_status(g, c)
            }
            fn bus_flush(&mut self, g: u32) {
                self.inner.bus_flush(g);
            }
            fn runlist_flush(&mut self, g: u32) {
                self.inner.runlist_flush(g);
            }
            fn runlist_begin(&mut self, g: u32, rl: u32) -> NvStatus {
                self.inner.runlist_begin(g, rl)
            }
            fn runlist_max_entries(&self, _: u32) -> usize {
                0x2_0000 / 8
            }
            fn runlist_group(&mut self, g: u32, h: [u32; 4]) -> NvStatus {
                self.inner.runlist_group(g, h)
            }
            fn runlist_channel(&mut self, g: u32, e: [u32; 4]) -> NvStatus {
                self.inner.runlist_channel(g, e)
            }
            fn runlist_submit(&mut self, g: u32, rl: u32) -> NvStatus {
                self.inner.runlist_submit(g, rl)
            }
            fn timeslice_fields(&mut self, g: u32, us: u64) -> Result<(u8, u8), NvStatus> {
                self.inner.timeslice_fields(g, us)
            }
            fn set_timeslice(&mut self, g: u32, rl: Option<u32>, grp: u32, us: u64) -> NvStatus {
                self.inner.set_timeslice(g, rl, grp, us)
            }
            fn preempt_group(&mut self, g: u32, grp: u32, w: bool, t: Option<u32>) -> NvStatus {
                self.inner.preempt_group(g, grp, w, t)
            }
            fn gr_object_alloc(&mut self, g: u32, o: &GrObject) -> NvStatus {
                self.inner.gr_object_alloc(g, o)
            }
            fn gr_object_free(&mut self, g: u32, o: &GrObject) {
                self.inner.gr_object_free(g, o);
            }
            fn gr_context_buffers(
                &mut self,
                g: u32,
                grp: u32,
                b: &mut [ContextBuffer; CONTEXT_BUFFERS],
            ) -> Result<usize, NvStatus> {
                self.inner.gr_context_buffers(g, grp, b)
            }
        }

        // 64 LOW + 64 MED single-channel TSGs require 8,320 weighted entries: exceeds 8,192
        // (16-byte runlist) but fits in 16,384 (legacy 8-byte runlist).
        let mut table = Table::new();
        let client = 0xc1d0_0001u32;
        for idx in 0..128u32 {
            let group = 0xa06c_0000 + idx;
            let channel = 0xc56f_0000 + idx;
            let g_slot = table.groups.alloc_slot().unwrap();
            table.groups[g_slot] = Some(Group {
                client,
                handle: group,
                gpu: 0,
                space: None,
                error_notifier: 0,
                engine_param: 0,
                id: idx + 1,
                unique_id: idx + 1,
                runlist: 0,
                runlist_assigned: true,
                timeslice_us: DEFAULT_TIMESLICE_US,
                interleave_level: if idx < 64 { 0 } else { 1 },
                legacy: false,
                subcontexts: 0,
                method_buffers: [0x2000, 0x3000],
                context: 0,
                graphics_context: 0,
                legacy_shares: [0; 2],
                in_use: true,
                schedule_pending: false,
            });
            let c_slot = table.channels.alloc_slot().unwrap();
            table.channels[c_slot] = Some(Channel {
                client,
                handle: channel,
                physical: 0,
                gpu: 0,
                group,
                group_id: 0,
                share: 0,
                space: 0,
                veid: 0,
                id: idx + 1,
                cid: idx + 1,
                runlist: 0,
                runlist_set: true,
                runqueue: 0,
                flag_3b0: false,
                instance: Instance {
                    address: 0x4000 + u64::from(idx) * 0x1000,
                    aperture: Aperture::Video,
                },
                userd_memory: 0,
                internal_userd: false,
                pascal_bar1_userd: false,
                userd_base: 0,
                userd: 0,
                userd_aperture: Aperture::Video,
                userd_pages: 0,
                gpfifo: 0,
                entries: 16,
                roots: None,
                notifier: None,
                pending_xid: None,
                token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
                disables: 0,
                bound: true,
                enabled: true,
                on_runlist: true,
                runlist_removal_state: 0,
                enable_staged: true,
                context_bound: false,
                rm_group: 0,
                retire_pending: false,
            });
        }

        let mut eng = LegacyCapEngine {
            inner: ScheduleRetryEngine::new(None),
        };
        let (st, mode) = table.set_scheduling_report(&mut eng, client, 0xa06c_0000, 1024, 0);
        assert_eq!(st, status::OK);
        assert_eq!(mode, RunlistInterleaveMode::Weighted);

        // An explicit lower caller limit is still honored.
        let (st2, mode2) = table.submit_runlist_with_capacity_report(
            &mut eng,
            0,
            0,
            Table::<DefaultAlloc>::MAX_RUNLIST_ENTRIES,
        );
        assert_eq!(st2, status::OK);
        assert_eq!(mode2, RunlistInterleaveMode::UniformFallback);
    }

    #[test]
    fn stop_channel_defers_unbind_and_release_while_pending_runlist_blocks_removal() {
        struct PendingTeardownEngine {
            inner: ScheduleRetryEngine,
            pending_blocked: bool,
            wait_clears_pending: bool,
            unbinds: u32,
            instance_frees: u32,
        }
        impl Engine for PendingTeardownEngine {
            fn present(&self, g: u32) -> bool {
                self.inner.present(g)
            }
            fn kernel_ids(&mut self, g: u32) -> KernelIds {
                self.inner.kernel_ids(g)
            }
            fn engine_runlist(&mut self, g: u32, e: u32) -> Option<u32> {
                self.inner.engine_runlist(g, e)
            }
            fn ramfc_policy(&mut self, g: u32) -> RamfcPolicy {
                self.inner.ramfc_policy(g)
            }
            fn timestamp(&mut self, g: u32) -> [u32; 2] {
                self.inner.timestamp(g)
            }
            fn dummy_page(&mut self, g: u32) -> Option<u64> {
                self.inner.dummy_page(g)
            }
            fn method_buffers_alloc(
                &mut self,
                g: u32,
                grp: u32,
            ) -> Result<[u64; RUNQUEUES], NvStatus> {
                self.inner.method_buffers_alloc(g, grp)
            }
            fn method_buffers_free(&mut self, g: u32, grp: u32) {
                self.inner.method_buffers_free(g, grp);
            }
            fn instance_alloc(&mut self, g: u32, ch: u32) -> Result<Instance, NvStatus> {
                self.inner.instance_alloc(g, ch)
            }
            fn instance_free(&mut self, g: u32, ch: u32, inst: Instance) {
                self.instance_frees += 1;
                self.inner.instance_free(g, ch, inst);
            }
            fn instance_begin(&mut self, g: u32, inst: Instance, p: Phase) -> NvStatus {
                self.inner.instance_begin(g, inst, p)
            }
            fn instance_end(&mut self, g: u32, inst: Instance, p: Phase) {
                self.inner.instance_end(g, inst, p);
            }
            fn instance_zero(&mut self, g: u32, inst: Instance, o: u32, b: u32) -> NvStatus {
                self.inner.instance_zero(g, inst, o, b)
            }
            fn instance_write(&mut self, g: u32, inst: Instance, w: &[(u32, u32)]) -> NvStatus {
                self.inner.instance_write(g, inst, w)
            }
            fn instance_write64(&mut self, g: u32, inst: Instance, o: u32, v: u64) -> NvStatus {
                self.inner.instance_write64(g, inst, o, v)
            }
            fn instance_flush(&mut self, g: u32, inst: Instance) {
                self.inner.instance_flush(g, inst);
            }
            fn instance_modify(
                &mut self,
                g: u32,
                inst: Instance,
                o: u32,
                c: u32,
                s: u32,
            ) -> NvStatus {
                self.inner.instance_modify(g, inst, o, c, s)
            }
            fn userd_clear(&mut self, g: u32, a: u64, b: u32) -> NvStatus {
                self.inner.userd_clear(g, a, b)
            }
            fn bind(&mut self, g: u32, c: u32, w: u32) -> NvStatus {
                self.inner.bind(g, c, w)
            }
            fn enable(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.enable(g, c)
            }
            fn disable(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.disable(g, c)
            }
            fn channel_idle(&mut self, g: u32, c: u32) {
                self.inner.channel_idle(g, c);
            }
            fn unbind(&mut self, g: u32, c: u32) -> NvStatus {
                assert!(
                    !self.pending_blocked,
                    "must not unbind while runlist pending"
                );
                self.unbinds += 1;
                self.inner.unbind(g, c)
            }
            fn channel_status(&mut self, g: u32, c: u32) -> u32 {
                self.inner.channel_status(g, c)
            }
            fn bus_flush(&mut self, g: u32) {
                self.inner.bus_flush(g);
            }
            fn runlist_flush(&mut self, g: u32) {
                self.inner.runlist_flush(g);
            }
            fn runlist_wait(&mut self, _g: u32, _rl: u32) -> NvStatus {
                if self.wait_clears_pending {
                    self.pending_blocked = false;
                }
                if self.pending_blocked {
                    NvStatus(0x65)
                } else {
                    status::OK
                }
            }
            fn runlist_begin(&mut self, g: u32, rl: u32) -> NvStatus {
                if self.pending_blocked {
                    return NvStatus(0x65);
                }
                self.inner.runlist_begin(g, rl)
            }
            fn runlist_group(&mut self, g: u32, h: [u32; 4]) -> NvStatus {
                self.inner.runlist_group(g, h)
            }
            fn runlist_channel(&mut self, g: u32, e: [u32; 4]) -> NvStatus {
                self.inner.runlist_channel(g, e)
            }
            fn runlist_submit(&mut self, g: u32, rl: u32) -> NvStatus {
                self.inner.runlist_submit(g, rl)
            }
            fn timeslice_fields(&mut self, g: u32, us: u64) -> Result<(u8, u8), NvStatus> {
                self.inner.timeslice_fields(g, us)
            }
            fn set_timeslice(&mut self, g: u32, rl: Option<u32>, grp: u32, us: u64) -> NvStatus {
                self.inner.set_timeslice(g, rl, grp, us)
            }
            fn preempt_group(&mut self, g: u32, grp: u32, w: bool, t: Option<u32>) -> NvStatus {
                self.inner.preempt_group(g, grp, w, t)
            }
            fn gr_object_alloc(&mut self, g: u32, o: &GrObject) -> NvStatus {
                self.inner.gr_object_alloc(g, o)
            }
            fn gr_object_free(&mut self, g: u32, o: &GrObject) {
                self.inner.gr_object_free(g, o);
            }
            fn gr_context_buffers(
                &mut self,
                g: u32,
                grp: u32,
                b: &mut [ContextBuffer; CONTEXT_BUFFERS],
            ) -> Result<usize, NvStatus> {
                self.inner.gr_context_buffers(g, grp, b)
            }
        }

        let mut table = Table::new();
        let client = 0xc1d0_0001u32;
        let group = 0xa06c_0001u32;
        let chan = 0xc56f_0001u32;
        let g_slot = table.groups.alloc_slot().unwrap();
        table.groups[g_slot] = Some(Group {
            client,
            handle: group,
            gpu: 0,
            space: None,
            error_notifier: 0,
            engine_param: 0,
            id: 1,
            unique_id: 1,
            runlist: 0,
            runlist_assigned: true,
            timeslice_us: DEFAULT_TIMESLICE_US,
            interleave_level: 1,
            legacy: false,
            subcontexts: 0,
            method_buffers: [0x2000, 0x3000],
            context: 0,
            graphics_context: 0,
            legacy_shares: [0; 2],
            in_use: true,
            schedule_pending: false,
        });
        let c_slot = table.channels.alloc_slot().unwrap();
        table.channels[c_slot] = Some(Channel {
            client,
            handle: chan,
            physical: 0xc572_0001,
            gpu: 0,
            group,
            group_id: 0,
            share: 0,
            space: 0,
            veid: 0,
            id: 7,
            cid: 7,
            runlist: 0,
            runlist_set: true,
            runqueue: 0,
            flag_3b0: false,
            instance: Instance {
                address: 0x4000,
                aperture: Aperture::Video,
            },
            userd_memory: 0,
            internal_userd: false,
            pascal_bar1_userd: false,
            userd_base: 0,
            userd: 0,
            userd_aperture: Aperture::Video,
            userd_pages: 0,
            gpfifo: 0,
            entries: 16,
            roots: None,
            notifier: None,
            pending_xid: None,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            disables: 0,
            bound: true,
            enabled: true,
            on_runlist: true,
            runlist_removal_state: 0,
            enable_staged: true,
            context_bound: false,
            rm_group: 0,
            retire_pending: false,
        });

        // 1. Ordinary rebuild hits the pending-runlist guard (returns 0x65).
        let mut eng = PendingTeardownEngine {
            inner: ScheduleRetryEngine::new(None),
            pending_blocked: true,
            wait_clears_pending: false,
            unbinds: 0,
            instance_frees: 0,
        };
        let (st, _) = table.set_scheduling_report(&mut eng, client, group, 512, 0);
        assert_eq!(st, NvStatus(0x65));

        // 2. Teardown while runlist remains pending must NOT unbind or free instance memory yet.
        table.channel_free(&mut eng, client, chan);
        assert_eq!(eng.unbinds, 0);
        assert_eq!(eng.instance_frees, 0);
        assert!(table.channel(client, chan).is_none());
        assert_eq!(table.member_count(client, group), 0);
        assert!(table
            .channels
            .iter()
            .flatten()
            .any(|c| c.retire_pending && c.id == 7));

        // 3. Once the pending runlist clears, recovery submits the removal image (0 channels)
        //    and then completes unbind + instance_free.
        eng.pending_blocked = false;
        table.recover_retired_channels(&mut eng, 0);
        assert_eq!(eng.unbinds, 1);
        assert_eq!(eng.instance_frees, 1);
        assert_eq!(eng.inner.emitted_channels, 0);
        assert!(table.channels.iter().flatten().count() == 0);

        // 4. When runlist_wait clears an initially pending runlist during stop_channel itself,
        //    removal + unbind + instance_free complete in one pass.
        let c_slot2 = table.channels.alloc_slot().unwrap();
        table.channels[c_slot2] = Some(Channel {
            client,
            handle: chan,
            physical: 0xc572_0002,
            gpu: 0,
            group,
            group_id: 0,
            share: 0,
            space: 0,
            veid: 0,
            id: 8,
            cid: 8,
            runlist: 0,
            runlist_set: true,
            runqueue: 0,
            flag_3b0: false,
            instance: Instance {
                address: 0x5000,
                aperture: Aperture::Video,
            },
            userd_memory: 0,
            internal_userd: false,
            pascal_bar1_userd: false,
            userd_base: 0,
            userd: 0,
            userd_aperture: Aperture::Video,
            userd_pages: 0,
            gpfifo: 0,
            entries: 16,
            roots: None,
            notifier: None,
            pending_xid: None,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            disables: 0,
            bound: true,
            enabled: true,
            on_runlist: true,
            runlist_removal_state: 0,
            enable_staged: true,
            context_bound: false,
            rm_group: 0,
            retire_pending: false,
        });
        eng.pending_blocked = true;
        eng.wait_clears_pending = true;
        table.channel_free(&mut eng, client, chan);
        assert_eq!(eng.unbinds, 2);
        assert_eq!(eng.instance_frees, 2);
        assert!(table.channels.iter().flatten().count() == 0);
    }

    #[test]
    fn recovery_releases_orphaned_video_and_sysmem_userd_backing() {
        use crate::rmapi::memory::{MappingContext, NoOs, Object as MemObject, Table as MemTable};
        extern crate std;
        use std::vec::Vec;

        struct TrackingOs {
            freed: Vec<OsToken>,
        }
        impl OsMemory for TrackingOs {
            fn alloc_pages(
                &mut self,
                g: u32,
                c: u64,
                p: u64,
                contig: bool,
                cache: u32,
                node: i32,
            ) -> Result<OsToken, NvStatus> {
                NoOs.alloc_pages(g, c, p, contig, cache, node)
            }
            fn free_pages(&mut self, _: u32, pages: OsToken, _: u64, _: bool, _: u32) {
                self.freed.push(pages);
            }
            fn kernel_map(&mut self, g: u32, p: OsToken, s: u64) -> Result<(), NvStatus> {
                NoOs.kernel_map(g, p, s)
            }
            fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
            fn user_map(
                &mut self,
                p: OsToken,
                pi: u64,
                po: u32,
                s: u64,
                prot: u32,
            ) -> Result<u64, NvStatus> {
                NoOs.user_map(p, pi, po, s, prot)
            }
            fn user_unmap(&mut self, _: OsToken, _: u64) {}
            fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
                None
            }
            fn add_context(&mut self, ctx: &MappingContext) -> NvStatus {
                NoOs.add_context(ctx)
            }
            fn lock_user_pages(&mut self, a: u64, c: u64, w: bool) -> Result<OsToken, NvStatus> {
                NoOs.lock_user_pages(a, c, w)
            }
            fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
            fn lookup_user_io(&mut self, a: u64, c: u64) -> NvStatus {
                NoOs.lookup_user_io(a, c)
            }
            fn register_user_pages(
                &mut self,
                g: u32,
                l: OsToken,
                c: u64,
                u: bool,
            ) -> Result<OsToken, NvStatus> {
                NoOs.register_user_pages(g, l, c, u)
            }
            fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
            fn reserve_page_tables(&mut self, g: u32, b: u64, s: u64) -> NvStatus {
                NoOs.reserve_page_tables(g, b, s)
            }
            fn flush_gpu_cache(&mut self, _: u32) {}
            fn map_video(&mut self, g: u32, o: u64, l: u64, d: i32) -> Result<u64, NvStatus> {
                NoOs.map_video(g, o, l, d)
            }
            fn unmap_video(&mut self, _: u32, _: u64) {}
        }

        struct PendingRecoveryEngine {
            inner: ScheduleRetryEngine,
            pending_blocked: bool,
        }
        impl Engine for PendingRecoveryEngine {
            fn present(&self, g: u32) -> bool {
                self.inner.present(g)
            }
            fn kernel_ids(&mut self, g: u32) -> KernelIds {
                self.inner.kernel_ids(g)
            }
            fn engine_runlist(&mut self, g: u32, e: u32) -> Option<u32> {
                self.inner.engine_runlist(g, e)
            }
            fn ramfc_policy(&mut self, g: u32) -> RamfcPolicy {
                self.inner.ramfc_policy(g)
            }
            fn timestamp(&mut self, g: u32) -> [u32; 2] {
                self.inner.timestamp(g)
            }
            fn dummy_page(&mut self, g: u32) -> Option<u64> {
                self.inner.dummy_page(g)
            }
            fn method_buffers_alloc(
                &mut self,
                g: u32,
                grp: u32,
            ) -> Result<[u64; RUNQUEUES], NvStatus> {
                self.inner.method_buffers_alloc(g, grp)
            }
            fn method_buffers_free(&mut self, g: u32, grp: u32) {
                self.inner.method_buffers_free(g, grp);
            }
            fn instance_alloc(&mut self, g: u32, c: u32) -> Result<Instance, NvStatus> {
                self.inner.instance_alloc(g, c)
            }
            fn instance_begin(&mut self, g: u32, inst: Instance, p: Phase) -> NvStatus {
                self.inner.instance_begin(g, inst, p)
            }
            fn instance_end(&mut self, g: u32, inst: Instance, p: Phase) {
                self.inner.instance_end(g, inst, p);
            }
            fn instance_zero(&mut self, g: u32, inst: Instance, o: u32, b: u32) -> NvStatus {
                self.inner.instance_zero(g, inst, o, b)
            }
            fn instance_write(&mut self, g: u32, inst: Instance, w: &[(u32, u32)]) -> NvStatus {
                self.inner.instance_write(g, inst, w)
            }
            fn instance_write64(&mut self, g: u32, inst: Instance, o: u32, v: u64) -> NvStatus {
                self.inner.instance_write64(g, inst, o, v)
            }
            fn instance_flush(&mut self, g: u32, inst: Instance) {
                self.inner.instance_flush(g, inst);
            }
            fn instance_modify(
                &mut self,
                g: u32,
                inst: Instance,
                o: u32,
                c: u32,
                s: u32,
            ) -> NvStatus {
                self.inner.instance_modify(g, inst, o, c, s)
            }
            fn userd_clear(&mut self, g: u32, a: u64, b: u32) -> NvStatus {
                self.inner.userd_clear(g, a, b)
            }
            fn bind(&mut self, g: u32, c: u32, w: u32) -> NvStatus {
                self.inner.bind(g, c, w)
            }
            fn enable(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.enable(g, c)
            }
            fn disable(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.disable(g, c)
            }
            fn channel_idle(&mut self, g: u32, c: u32) {
                self.inner.channel_idle(g, c);
            }
            fn unbind(&mut self, g: u32, c: u32) -> NvStatus {
                self.inner.unbind(g, c)
            }
            fn channel_status(&mut self, g: u32, c: u32) -> u32 {
                self.inner.channel_status(g, c)
            }
            fn bus_flush(&mut self, g: u32) {
                self.inner.bus_flush(g);
            }
            fn runlist_flush(&mut self, g: u32) {
                self.inner.runlist_flush(g);
            }
            fn runlist_wait(&mut self, _g: u32, _rl: u32) -> NvStatus {
                if self.pending_blocked {
                    NvStatus(0x65)
                } else {
                    status::OK
                }
            }
            fn runlist_begin(&mut self, g: u32, rl: u32) -> NvStatus {
                if self.pending_blocked {
                    NvStatus(0x65)
                } else {
                    self.inner.runlist_begin(g, rl)
                }
            }
            fn runlist_group(&mut self, g: u32, h: [u32; 4]) -> NvStatus {
                self.inner.runlist_group(g, h)
            }
            fn runlist_channel(&mut self, g: u32, e: [u32; 4]) -> NvStatus {
                self.inner.runlist_channel(g, e)
            }
            fn runlist_submit(&mut self, g: u32, rl: u32) -> NvStatus {
                self.inner.runlist_submit(g, rl)
            }
            fn timeslice_fields(&mut self, g: u32, us: u64) -> Result<(u8, u8), NvStatus> {
                self.inner.timeslice_fields(g, us)
            }
            fn set_timeslice(&mut self, g: u32, rl: Option<u32>, grp: u32, us: u64) -> NvStatus {
                self.inner.set_timeslice(g, rl, grp, us)
            }
            fn preempt_group(&mut self, g: u32, grp: u32, w: bool, t: Option<u32>) -> NvStatus {
                self.inner.preempt_group(g, grp, w, t)
            }
            fn gr_object_alloc(&mut self, g: u32, o: &GrObject) -> NvStatus {
                self.inner.gr_object_alloc(g, o)
            }
            fn gr_object_free(&mut self, g: u32, o: &GrObject) {
                self.inner.gr_object_free(g, o);
            }
            fn gr_context_buffers(
                &mut self,
                g: u32,
                grp: u32,
                b: &mut [ContextBuffer; CONTEXT_BUFFERS],
            ) -> Result<usize, NvStatus> {
                self.inner.gr_context_buffers(g, grp, b)
            }
            fn instance_free(&mut self, g: u32, c: u32, inst: Instance) {
                self.inner.instance_free(g, c, inst);
            }
        }

        let mut table = Table::new();
        let mut memory = MemTable::new();
        let mut os = TrackingOs { freed: Vec::new() };
        let client = 0xc1d0_0001u32;
        let group = 0xa06c_0001u32;
        let g_slot = table.groups.alloc_slot().unwrap();
        table.groups[g_slot] = Some(Group {
            client,
            handle: group,
            gpu: 0,
            space: None,
            error_notifier: 0,
            engine_param: 0,
            id: 1,
            unique_id: 1,
            runlist: 0,
            runlist_assigned: true,
            timeslice_us: DEFAULT_TIMESLICE_US,
            interleave_level: 1,
            legacy: false,
            subcontexts: 0,
            method_buffers: [0x2000, 0x3000],
            context: 0,
            graphics_context: 0,
            legacy_shares: [0; 2],
            in_use: true,
            schedule_pending: false,
        });

        // Orphaned sysmem and video USERD records retained by memory::Table (handle == 0).
        memory
            .insert(MemObject {
                client: 0,
                handle: 0,
                gpu: 0,
                size: 0x1000,
                p2p: 0,
                device_read_only: false,
                duped: false,
                backing: Backing::System {
                    pages: 0x77,
                    contiguous: false,
                    cache: 0,
                    gpu_cacheable: false,
                    kernel_mapped: false,
                    shared: false,
                    pte_kind: 0,
                },
            })
            .unwrap();
        memory
            .insert(MemObject {
                client: 0,
                handle: 0,
                gpu: 0,
                size: 0x1000,
                p2p: 0,
                device_read_only: false,
                duped: false,
                backing: Backing::Video {
                    offset: 0x88_0000,
                    bytes: 0x1000,
                    page: 0x1000,
                    pte_kind: 0,
                    scatter_id: 0,
                },
            })
            .unwrap();

        let sys_chan = 0xc56f_0001u32;
        let vid_chan = 0xc56f_0002u32;
        let c1 = table.channels.alloc_slot().unwrap();
        table.channels[c1] = Some(Channel {
            client,
            handle: sys_chan,
            physical: 0xc572_0001,
            gpu: 0,
            group,
            group_id: 0,
            share: 0,
            space: 0,
            veid: 0,
            id: 7,
            cid: 7,
            runlist: 0,
            runlist_set: true,
            runqueue: 0,
            flag_3b0: false,
            instance: Instance {
                address: 0x4000,
                aperture: Aperture::Video,
            },
            userd_memory: 0,
            internal_userd: false,
            pascal_bar1_userd: false,
            userd_base: 0,
            userd: 0x8100_0000,
            userd_aperture: Aperture::SystemCoherent,
            userd_pages: 0x77,
            gpfifo: 0,
            entries: 16,
            roots: None,
            notifier: None,
            pending_xid: None,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            disables: 0,
            bound: true,
            enabled: true,
            on_runlist: true,
            runlist_removal_state: 0,
            enable_staged: true,
            context_bound: false,
            rm_group: 0,
            retire_pending: false,
        });
        let c2 = table.channels.alloc_slot().unwrap();
        table.channels[c2] = Some(Channel {
            client,
            handle: vid_chan,
            physical: 0xc572_0002,
            gpu: 0,
            group,
            group_id: 0,
            share: 0,
            space: 0,
            veid: 0,
            id: 8,
            cid: 8,
            runlist: 0,
            runlist_set: true,
            runqueue: 0,
            flag_3b0: false,
            instance: Instance {
                address: 0x5000,
                aperture: Aperture::Video,
            },
            userd_memory: 0,
            internal_userd: false,
            pascal_bar1_userd: false,
            userd_base: 0x88_0000,
            userd: 0x88_0000,
            userd_aperture: Aperture::Video,
            userd_pages: 0,
            gpfifo: 0,
            entries: 16,
            roots: None,
            notifier: None,
            pending_xid: None,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            disables: 0,
            bound: true,
            enabled: true,
            on_runlist: true,
            runlist_removal_state: 0,
            enable_staged: true,
            context_bound: false,
            rm_group: 0,
            retire_pending: false,
        });

        let mut eng = PendingRecoveryEngine {
            inner: ScheduleRetryEngine::new(None),
            pending_blocked: true,
        };
        table.channel_free_with_memory(&mut eng, &mut memory, &mut os, client, sys_chan);
        table.channel_free_with_memory(&mut eng, &mut memory, &mut os, client, vid_chan);
        // Both channels are retire_pending; orphans must remain retained until recovery succeeds.
        assert!(memory.has_system_orphan(0x77));
        assert!(memory.has_backing_ref(
            0,
            Backing::Video {
                offset: 0x88_0000,
                bytes: 0x1000,
                page: 0x1000,
                pte_kind: 0,
                scatter_id: 0,
            }
        ));
        assert!(os.freed.is_empty());

        eng.pending_blocked = false;
        table.recover_retired_channels_with_memory(&mut eng, &mut memory, &mut os, 0);
        assert!(table.channels.iter().flatten().count() == 0);
        assert!(!memory.has_system_orphan(0x77));
        assert_eq!(os.freed, [0x77]);
        assert!(!memory.has_backing_ref(
            0,
            Backing::Video {
                offset: 0x88_0000,
                bytes: 0x1000,
                page: 0x1000,
                pte_kind: 0,
                scatter_id: 0,
            }
        ));
    }

    #[test]
    fn uvm_stop_keeps_a_sibling_teardown_from_re_enabling_the_channel() {
        // A client killed mid-work: UVM stops its channels (`stop_channel_context`: disable,
        // preempt, `mark_stopped`) before RM frees them. Freeing one member of a group
        // re-enables the members still marked enabled, so a stopped one must not be.
        fn group_of_two() -> (Table, u32, u32, u32) {
            let mut table = Table::new();
            let client = 0xc1d0_0001u32;
            let group = 0xa06c_0001u32;
            let g_slot = table.groups.alloc_slot().unwrap();
            table.groups[g_slot] = Some(Group {
                client,
                handle: group,
                gpu: 0,
                space: None,
                error_notifier: 0,
                engine_param: 0,
                id: 1,
                unique_id: 1,
                runlist: 0,
                runlist_assigned: true,
                timeslice_us: DEFAULT_TIMESLICE_US,
                interleave_level: 1,
                legacy: false,
                subcontexts: 0,
                method_buffers: [0x2000, 0x3000],
                context: 0,
                graphics_context: 0,
                legacy_shares: [0; 2],
                in_use: true,
                schedule_pending: false,
            });
            for (handle, id) in [(0xc56f_0001u32, 7u32), (0xc56f_0002, 8)] {
                let slot = table.channels.alloc_slot().unwrap();
                table.channels[slot] = Some(Channel {
                    client,
                    handle,
                    physical: 0xc572_0000 | id,
                    gpu: 0,
                    group,
                    group_id: 0,
                    share: 0,
                    space: 0,
                    veid: 0,
                    id,
                    cid: id,
                    runlist: 0,
                    runlist_set: true,
                    runqueue: 0,
                    flag_3b0: false,
                    instance: Instance {
                        address: 0x1000 * u64::from(id),
                        aperture: Aperture::Video,
                    },
                    userd_memory: 0,
                    internal_userd: false,
                    pascal_bar1_userd: false,
                    userd_base: 0,
                    userd: 0,
                    userd_aperture: Aperture::Video,
                    userd_pages: 0,
                    gpfifo: 0,
                    entries: 16,
                    notifier: None,
                    pending_xid: None,
                    token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
                    disables: 0,
                    bound: true,
                    enabled: true,
                    on_runlist: true,
                    runlist_removal_state: 0,
                    enable_staged: true,
                    context_bound: true,
                    rm_group: 0,
                    retire_pending: false,
                    roots: None,
                });
            }
            (table, client, 0xc56f_0001, 0xc56f_0002)
        }

        // Without a stop, freeing one member re-enables the other.
        let (mut table, client, first, second) = group_of_two();
        let mut eng = ScheduleRetryEngine::new(None);
        table.channel_free(&mut eng, client, second);
        assert_eq!(eng.enables, 1);
        assert!(table.channel(client, first).is_some_and(|c| c.enabled));

        // A stopped member stays off, and its context is no longer bound.
        let (mut table, client, first, second) = group_of_two();
        assert!(table.mark_stopped(client, first));
        let stopped = table.channel(client, first).unwrap();
        assert!(!stopped.enabled && !stopped.context_bound);
        let mut eng = ScheduleRetryEngine::new(None);
        table.channel_free(&mut eng, client, second);
        assert_eq!(eng.enables, 0);
        assert!(table.channel(client, first).is_some_and(|c| !c.enabled));
        assert!(!table.mark_stopped(client, second));
    }

    #[test]
    fn uvm_stop_keeps_a_pending_schedule_retry_from_re_enabling_the_channel() {
        // A schedule whose runlist submit timed out leaves the group `schedule_pending`; its
        // retry enables only the members whose enable is not yet staged. A member UVM stops in
        // between must stay off through that retry.
        let (client, group, channel) = (0xc1d0_0001u32, 0xa06c_0001u32, 0xc56f_0001u32);
        let resolver = DummyResolver;
        let enable_params = [1u8, 0, 0];
        let mut table = Table::new();
        seed_group_and_channel(&mut table, client, group, channel);
        let mut eng = ScheduleRetryEngine::new(Some(NvStatus(0x65)));
        assert_eq!(
            table.schedule(&mut eng, &resolver, client, group, &enable_params),
            NvStatus(0x65)
        );
        assert!(table.group(client, group).unwrap().schedule_pending);
        assert_eq!(eng.enables, 1);

        assert!(table.mark_stopped(client, channel));
        eng.fail_submit = None;
        assert_eq!(
            table.schedule(&mut eng, &resolver, client, group, &enable_params),
            status::OK
        );
        assert_eq!(eng.enables, 1);
        assert!(!table.channel(client, channel).unwrap().enabled);
    }

    #[test]
    fn gr0_preempt_timeout_only_allows_shared_gr_reset_when_sole_group() {
        let resolver = DummyResolver;
        let enable_params = [1u8, 0, 0];
        // With two distinct GR0 groups bound, tearing down one must NOT authorize shared GR0 reset.
        let (client, group_a, ch_a) = (0xc1d0_0001u32, 0xa06c_0001u32, 0xc56f_0001u32);
        let (group_b, ch_b) = (0xa06c_0002u32, 0xc56f_0002u32);
        let mut table = Table::new();
        seed_group_and_channel(&mut table, client, group_a, ch_a);
        seed_group_and_channel(&mut table, client, group_b, ch_b);
        for (idx, ch) in table.channels.iter_mut().flatten().enumerate() {
            ch.physical = 0xc572_0001 + idx as u32;
        }
        let mut eng = ScheduleRetryEngine::new(None);
        assert_eq!(
            table.schedule(&mut eng, &resolver, client, group_a, &enable_params),
            status::OK
        );
        assert_eq!(
            table.schedule(&mut eng, &resolver, client, group_b, &enable_params),
            status::OK
        );
        eng.preempt_calls = 0;
        eng.fail_first_preempt = true;
        table.channel_free(&mut eng, client, ch_a);
        assert_eq!(eng.observed_allow_gr_reset, Some(false));

        // When only a single GR0 group is bound, tearing it down authorizes shared GR0 reset.
        let mut table_sole = Table::new();
        seed_group_and_channel(&mut table_sole, client, group_a, ch_a);
        for ch in table_sole.channels.iter_mut().flatten() {
            ch.physical = 0xc572_0001;
        }
        let mut eng_sole = ScheduleRetryEngine::new(None);
        assert_eq!(
            table_sole.schedule(&mut eng_sole, &resolver, client, group_a, &enable_params),
            status::OK
        );
        eng_sole.preempt_calls = 0;
        eng_sole.fail_first_preempt = true;
        table_sole.channel_free(&mut eng_sole, client, ch_a);
        assert_eq!(eng_sole.observed_allow_gr_reset, Some(true));
    }

    #[test]
    fn gr0_schedule_is_fenced_while_gr_reset_in_flight() {
        let resolver = DummyResolver;
        let enable_params = [1u8, 0, 0];
        let (client, group, ch) = (0xc1d0_0001u32, 0xa06c_0001u32, 0xc56f_0001u32);
        let mut table = Table::new();
        seed_group_and_channel(&mut table, client, group, ch);
        let mut eng = ScheduleRetryEngine::new(None);
        eng.gr_reset_busy = true;
        assert_eq!(
            table.schedule(&mut eng, &resolver, client, group, &enable_params),
            status::BUSY_RETRY
        );
        eng.gr_reset_busy = false;
        assert_eq!(
            table.schedule(&mut eng, &resolver, client, group, &enable_params),
            status::OK
        );
    }

    #[test]
    fn recover_retired_channels_advances_past_stuck_runlist() {
        let (client, g0, c0) = (0xc1d0_0001u32, 0xa06c_0001u32, 0xc56f_0001u32);
        let (g6, c6) = (0xa06c_0002u32, 0xc56f_0002u32);
        let mut table = Table::new();
        seed_group_and_channel(&mut table, client, g0, c0);
        seed_group_and_channel(&mut table, client, g6, c6);
        let mut iter = table.channels.iter_mut().flatten();
        let ch0 = iter.next().unwrap();
        ch0.id = 2;
        ch0.runlist = 0;
        ch0.bound = true;
        ch0.retire_pending = true;
        let ch6 = iter.next().unwrap();
        ch6.id = 6;
        ch6.runlist = 6;
        ch6.bound = true;
        ch6.retire_pending = true;

        let mut eng = ScheduleRetryEngine::new(None);
        eng.fail_unbind_channel = Some(2);
        table.recover_retired_channels(&mut eng, 0);
        let remaining: [bool; 2] = [
            table.channels.iter().flatten().any(|ch| ch.id == 2),
            table.channels.iter().flatten().any(|ch| ch.id == 6),
        ];
        assert_eq!(remaining, [true, false]);
    }
}
