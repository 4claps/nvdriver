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
use crate::rmapi::memory::{Backing, OsMemory, OsToken};
use crate::rmapi::slab::{DefaultAlloc, RmAlloc, Slab};
use crate::rmapi::status;
use crate::rmapi::vaspace::VaSpace;
use nv_rs_abi::NvStatus;

pub const CLASS_GROUP: u32 = 0xa06c;
pub const CLASS_SHARE: u32 = 0x9067;
pub const CLASS_CHANNEL: u32 = 0xc36f;
pub const CLASS_CHANNEL_MAXWELL: u32 = 0xb06f;
/// KEPLER_CHANNEL_GPFIFO_B: the channel class stock 580 lists on GM10x.
pub const CLASS_CHANNEL_KEPLER_B: u32 = 0xa16f;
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
pub const CLASS_NVDEC: u32 = 0xc3b0;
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

    /// `kchannelAllocMem` / `_kchannelAllocOrDescribeInstMem`: one instance block
    /// (`kfifoGetInstMemInfo`, 4 KiB) from the internal heap (top-down), video memory, and
    /// its 4 KiB zeroed through a BAR2 mapping (map with flag 0x800, fill, unmap). No
    /// register. Level 4, plus the internal heap.
    fn instance_alloc(&mut self, gpu: u32, channel: u32) -> Result<Instance, NvStatus>;

    /// Returns the instance block to its heap. Called after `unbind`.
    fn instance_free(&mut self, gpu: u32, channel: u32, instance: Instance);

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

    /// hwtest 11: emit one single-channel TSG header per channel instead of one per group.
    /// The die schedules runlist 4 (four single-channel TSGs) but never runlist 0 (one
    /// 8-channel TSG), so the legacy 8-byte arch tries the per-channel shape. Default: keep
    /// the per-group shape.
    fn single_channel_tsgs(&mut self, _gpu: u32) -> bool {
        false
    }

    /// hwtest 11: per-channel hook called by `submit_runlist` for every entry it writes.
    /// The driver notes the chid -> TSG map and the channel's GR context pointer (`inst +
    /// 0x210/0x214`), and sets the CCSR runlist field: nouveau masks `0x800004 + chid * 8`
    /// with `0x000f0000 = runl << 16` in `gk104_fifo_gpfifo_init`
    /// (`engine/fifo/gpfifogk104.c:191`) before the bind. Default: nothing.
    fn channel_scheduled(
        &mut self,
        _gpu: u32,
        _runlist: u32,
        _tsg: u32,
        _chid: u32,
        _instance: Instance,
    ) {
    }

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
    fn map_default_sysmem(
        &mut self,
        _gpu: u32,
        _va: u64,
        _os_token: u64,
        _start_page: u64,
        _page_count: u64,
    ) -> NvStatus {
        status::OK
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
        status::OK
    }
}

/// Complete owner of RM-scheduled runlist entries (`channel::Table`), passed into
/// internal engine paths (such as CE scrubber setup/teardown) so rebuilding a shared
/// runlist preserves all RM channels and keeps `on_runlist` / `group.in_use` consistent.
pub trait RunlistOwner {
    fn submit_runlist(&self, engine: &mut dyn Engine, gpu: u32, runlist: u32) -> NvStatus;
}

/// No FIFO side: what the kernel node passes. Every channel-class constructor answers
/// NOT_SUPPORTED, so none of the other methods is ever reached.
pub struct NoEngine;
impl Engine for NoEngine {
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
    pub notifier: Option<Notifier>,
    /// Notifier index written by `0xc36f0108` (`GET_WORK_SUBMIT_TOKEN`), configured by
    /// `0xc36f010a` (`SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX`; default `NOTIFY_WORK_SUBMIT_TOKEN` = 1).
    pub token_notif_index: u32,
    /// Client memory object that holds USERD (0 once that object was freed: the channel
    /// keeps the frames, as the original's descriptor reference does), the framebuffer
    /// offset of that allocation, and the framebuffer address of the 512 bytes.
    pub userd_memory: u32,
    pub userd_base: u64,
    pub userd: u64,
    pub instance: Instance,
    pub gpfifo: u64,
    pub entries: u32,
    /// Handle of the physical channel (class 0xc572), which holds the hardware state; 0
    /// once it was destroyed.
    pub physical: u32,
    /// `bIsContextBound` (KernelChannel+0x28e): set by UVM's `bind_channel_resources`.
    pub context_bound: bool,
    /// Physical channel +0x3d8: disables that an enable has not undone yet.
    pub disables: u32,
    /// Physical channel +0x378: bound, enabled, member of the submitted runlist.
    pub bound: bool,
    pub enabled: bool,
    pub on_runlist: bool,
    /// Physical channel +0x3b0 (allocation flags bit 6): skips schedule-at-allocation
    /// and skips the `_nv028267rm` teardown ops on channel stop.
    pub flag_3b0: bool,
    /// Handle of the RM-allocated 0xa06c group when the channel's parent was a Device
    /// (`bAllocatedByRm`); 0 when the caller supplied a group.
    pub rm_group: u32,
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

pub struct Table<A: RmAlloc = DefaultAlloc> {
    pub groups: Slab<Group, 0, A>,
    pub shares: Slab<Share, 0, A>,
    pub channels: Slab<Channel, 0, A>,
    pub objects: Slab<Object, 0, A>,
    /// OBJSYS+0x180 `currentChannelUniqueId`: pre-incremented for every channel (`cid`)
    /// and every group (`tsgUniqueId`).
    pub unique: u32,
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
    /// Isolation id of the caller's channel ids. The original uses (domain, process id,
    /// subprocess id) of the client; here the file the client was allocated through.
    pub owner: u64,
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
        }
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
    pub fn channel_userd(&self, client: u32, handle: u32) -> Option<(u32, u64)> {
        self.channels
            .iter()
            .flatten()
            .find(|c| c.client == client && c.handle == handle)
            .map(|c| (c.gpu, c.userd))
    }

    #[inline(always)]
    pub fn channel(&self, client: u32, handle: u32) -> Option<Channel> {
        self.channels
            .iter()
            .flatten()
            .find(|channel| channel.client == client && channel.handle == handle)
            .copied()
    }
    fn channel_mut(&mut self, client: u32, handle: u32) -> Option<&mut Channel> {
        self.channels
            .iter_mut()
            .flatten()
            .find(|channel| channel.client == client && channel.handle == handle)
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
        self.channels
            .iter()
            .flatten()
            .filter(move |channel| channel.client == client && channel.group == group)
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
        })
    }

    /// `kfifoChidMgrAllocChid_IMPL` on the global heap, GROW_UP with owner isolation: the
    /// lowest free id whose block of [`CHID_BLOCK`] ids is free or holds only channels of
    /// the same isolation id. `owner_of` gives the isolation id of a client.
    fn allocate_channel_id(
        &self,
        gpu: u32,
        owner: u64,
        kernel: &KernelIds,
        owner_of: &dyn Fn(u32) -> Option<u64>,
    ) -> Option<u32> {
        let mut id = 0;
        while id < kernel.channels {
            let block = id / CHID_BLOCK;
            let foreign = (block < 64 && kernel.channel_blocks >> block & 1 != 0)
                || self.channels.iter().flatten().any(|channel| {
                    channel.gpu == gpu
                        && channel.id / CHID_BLOCK == block
                        && owner_of(channel.client) != Some(owner)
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
            legacy: false,
            subcontexts: 0,
            method_buffers,
            context,
            graphics_context,
            legacy_shares: [0; 2],
            in_use: false,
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
        engine.method_buffers_free(group.gpu, group.id);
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
    /// a notifier (the original only asserts).
    fn notifier(resolver: &dyn Resolver, client: u32, handle: u32) -> Option<Notifier> {
        if handle == 0 {
            return None;
        }
        let memory = resolver.memory(client, handle)?;
        match memory.backing {
            Backing::System {
                pages,
                kernel_mapped,
                ..
            } => Some(Notifier {
                memory: handle,
                pages,
                video: None,
                size: memory.size,
                kernel_mapped,
            }),
            Backing::Video { offset, .. } => Some(Notifier {
                memory: handle,
                pages: 0,
                video: Some(offset),
                size: memory.size,
                kernel_mapped: false,
            }),
            // Virtual memory with a kernel-mapped DMA mapping is not established here.
            _ => None,
        }
    }

    /// 0xc36f `NV_CHANNEL_ALLOC_PARAMS` (368 bytes). `owner_of` gives the isolation id of
    /// a client (the file it was allocated through).
    pub fn channel_alloc(
        &mut self,
        engine: &mut dyn Engine,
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
        let notifier = Self::notifier(
            resolver,
            request.client,
            if error != 0 {
                error
            } else {
                group.error_notifier
            },
        );
        // A group that has channels keeps its subcontext mode.
        let members = self.member_count(request.client, group_handle);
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
        let Some(id) = self.allocate_channel_id(request.gpu, request.owner, &kernel, owner_of)
        else {
            cleanup_rm_group(self, engine);
            return status::NO_MEMORY;
        };
        // kchannelCreateUserdMemDesc_GV100 (Volta requires client-allocated hUserdMemory;
        // Maxwell/Pascal allocate 512-byte BAR1 USERD slots internally when hUserdMemory == 0).
        let userd_memory = word(request.params, 0x20);
        let userd_offset = quad(request.params, 0x40);
        let (base, userd) = if userd_memory == 0 {
            if matches!(
                request.class,
                CLASS_CHANNEL_KEPLER_B | CLASS_CHANNEL_MAXWELL | CLASS_CHANNEL_PASCAL
            ) {
                let slot_off = u64::from(id) * (fifo::USERD_BYTES as u64);
                (slot_off, slot_off)
            } else {
                cleanup_rm_group(self, engine);
                return status::NOT_SUPPORTED;
            }
        } else {
            let Some(memory) = resolver.memory(request.client, userd_memory) else {
                cleanup_rm_group(self, engine);
                return status::OBJECT_NOT_FOUND;
            };
            let Backing::Video { offset: base, .. } = memory.backing else {
                cleanup_rm_group(self, engine);
                // USERD in system memory is not established.
                return status::NOT_SUPPORTED;
            };
            let Some(addr) = base.checked_add(userd_offset).filter(|_| {
                (userd_offset & !0x1ff)
                    .checked_add(fifo::USERD_BYTES as u64)
                    .is_some_and(|end| end <= memory.size)
            }) else {
                cleanup_rm_group(self, engine);
                return status::INVALID_ADDRESS;
            };
            (base, addr)
        };
        let Ok(userd_words) = fifo::userd_words(userd & !0x1ff, Aperture::Video) else {
            cleanup_rm_group(self, engine);
            return status::INVALID_ADDRESS;
        };
        let Some(slot_idx) = self.channels.alloc_slot() else {
            cleanup_rm_group(self, engine);
            return status::INSUFFICIENT_RESOURCES;
        };
        // kchangrpAddChannel.
        if members == MAX_GROUP_CHANNELS {
            cleanup_rm_group(self, engine);
            return status::INSUFFICIENT_RESOURCES;
        }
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
        // child of the channel's parent (the group or device) with a generated handle,
        // and a dependant of this channel.
        let Some(physical) = (request.internal)(request.parent, CLASS_PHYSICAL_CHANNEL) else {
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
                userd_words,
                acquire_timeout: flags & CHANNEL_FLAG_ACQUIRE_TIMEOUT != 0,
                privileged: request.admin,
            },
        );
        if built != status::OK {
            engine.instance_free(request.gpu, id, instance);
            cleanup_rm_group(self, engine);
            return built;
        }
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
            notifier,
            token_notif_index: NOTIFY_WORK_SUBMIT_TOKEN,
            userd_memory,
            userd_base: base,
            userd,
            instance,
            gpfifo,
            entries,
            physical,
            context_bound: false,
            disables: 0,
            bound: false,
            enabled: false,
            on_runlist: false,
            flag_3b0,
            rm_group,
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
        }
        self.submit_runlist(engine, channel.gpu, channel.runlist)
    }

    /// The memory image of a new channel, in the order of `_nv019368rm` (each step
    /// compared with the executed original): the page-directory words and the subcontext
    /// table, the RAMFC, the USERD clear, the USERD words.
    #[inline(never)]
    fn build_channel(
        &self,
        engine: &mut dyn Engine,
        resolver: &dyn Resolver,
        physical: &Physical,
    ) -> NvStatus {
        let gpu = physical.gpu;
        let instance = physical.instance;
        let base = PdbWords::new(&physical.directory, physical.space.space.fault_capable);
        // `_nv019335rm` -> `_nv040832rm`.
        let result = engine.instance_begin(gpu, instance, Phase::Directory);
        if result != status::OK {
            return result;
        }
        let shares = &self.shares;
        let group = physical.group;
        let dummy = engine.dummy_page(gpu);
        let space_of = |veid: u32| -> Option<PdbWords> {
            if physical.legacy {
                return (veid < LEGACY_SUBCONTEXTS).then_some(base);
            }
            if veid == physical.veid {
                return Some(base);
            }
            if physical.subcontexts >> veid & 1 == 0 {
                // The zombie-subcontext workaround: VEID 0 points at the dummy page
                // while no context share holds it.
                return dummy.filter(|_| veid == 0).map(image::dummy_words);
            }
            // Another context share of the group, in its own address space. (Not in
            // the executed cases.)
            let share = shares.iter().flatten().find(|share| {
                share.client == physical.client && share.group == group.handle && share.veid == veid
            })?;
            let space = resolver.space(physical.client, share.space).ok()?;
            Some(PdbWords::new(&space.directory?, space.space.fault_capable))
        };
        let mut result = image::directory_words(base, physical.space.space.limit, &mut |op| {
            apply(engine, gpu, instance, op)
        });
        if result == status::OK {
            result = image::subcontext_words(&space_of, &mut |op| apply(engine, gpu, instance, op));
        }
        engine.instance_end(gpu, instance, Phase::Directory);
        if result != status::OK {
            return result;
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
            return result;
        }
        let mut result = engine.instance_zero(gpu, instance, 0, image::RAMFC_BYTES);
        if result == status::OK {
            result = ramfc(&parameters, &mut |op| apply(engine, gpu, instance, op));
        }
        engine.instance_end(gpu, instance, Phase::Ramfc);
        if result != status::OK {
            return result;
        }
        // `_nv040419rm`: never skipped for USERD in video memory.
        let result = engine.userd_clear(gpu, physical.userd, fifo::USERD_BYTES as u32);
        if result != status::OK {
            return result;
        }
        // `_nv027749rm`.
        let result = engine.instance_begin(gpu, instance, Phase::Userd);
        if result != status::OK {
            return result;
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
        result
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
            // When CE0 does not share the channel's runlist (GM107: CE0 is on runlist 4,
            // the GRCE CE2 on runlist 0 with GR), pick the CE that does; otherwise CE0.
            c if is_copy_class(c) => {
                let current = self
                    .channel(request.client, request.parent)
                    .filter(|ch| ch.runlist_set)
                    .map(|ch| ch.runlist);
                let index = current
                    .and_then(|rl| {
                        (0..20u32)
                            .find(|&i| engine.engine_runlist(ch_gpu, ENGINE_COPY0 + i) == Some(rl))
                    })
                    .unwrap_or(0);
                (ENGDESC_COPY | index, ENGINE_COPY0 + index)
            }
            c if is_compute_class(c) => (ENGDESC_GR0, ENGINE_GR0),
            CLASS_NVDEC => {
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
            CLASS_NVENC => {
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
        if is_compute_class(request.class) {
            let Some(group) = self.group(request.client, ch_group) else {
                return status::INVALID_STATE;
            };
            let first_in_group = !self.objects.iter().flatten().any(|object| {
                object.client == request.client
                    && is_compute_class(object.class)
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
        if !is_compute_class(object.class) {
            // kcectxDestruct -> chandesIsolateOnDestruct.
            engine.channel_idle(channel.gpu, channel.id);
            return;
        }
        let Some(group) = self.group(client, channel.group) else {
            return;
        };
        let last = !self.objects.iter().flatten().any(|other| {
            other.client == client
                && is_compute_class(other.class)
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

    /// Writes the entries of every scheduled group of this table on `runlist` (in
    /// ascending group id, channels in ascending ChID) and submits it.
    fn submit_runlist(&self, engine: &mut dyn Engine, gpu: u32, runlist: u32) -> NvStatus {
        let result = engine.runlist_begin(gpu, runlist);
        if result != status::OK {
            return result;
        }
        let mut prev_group: Option<u32> = None;
        loop {
            let next_group = self
                .groups
                .iter()
                .flatten()
                .filter(|group| {
                    group.gpu == gpu
                        && prev_group.is_none_or(|prev| group.id > prev)
                        && self
                            .members(group.client, group.handle)
                            .any(|ch| ch.on_runlist && ch.runlist == runlist)
                })
                .min_by_key(|group| group.id);
            let Some(group) = next_group else {
                break;
            };
            prev_group = Some(group.id);
            let listed = |channel: &&Channel| channel.on_runlist && channel.runlist == runlist;
            let count = self
                .members(group.client, group.handle)
                .filter(listed)
                .count();
            let (timeout, scale) = Self::encode_timeslice(group.timeslice_us);
            // hwtest 11: on the legacy 8-byte runlist arch the die schedules single-channel
            // TSGs (runlist 4) but never a multi-channel one (runlist 0), so emit one header
            // of length 1 per channel instead of one header of length `count` per group.
            let per_channel = engine.single_channel_tsgs(gpu);
            if !per_channel {
                let result = engine.runlist_group(
                    gpu,
                    image::runlist_header(timeout, scale, count as u32, group.id),
                );
                if result != status::OK {
                    return result;
                }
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
                if per_channel {
                    let result = engine
                        .runlist_group(gpu, image::runlist_header(timeout, scale, 1, group.id));
                    if result != status::OK {
                        return result;
                    }
                }
                let Some(entry) = image::runlist_entry(
                    channel.userd,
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
                // hwtest 11: the chid -> TSG map, the GR context pointer (`inst + 0x210/
                // 0x214`) and the CCSR runlist field, noted from the builder that actually
                // runs (this one, not `uvm_submit_ce_runlist`).
                engine.channel_scheduled(gpu, runlist, group.id, channel.id, channel.instance);
            }
        }
        engine.runlist_submit(gpu, runlist)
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
        let Some(group) = self.group(client, handle) else {
            return status::INVALID_OBJECT;
        };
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
            if channel.client == client && channel.group == handle && !channel.runlist_set {
                let _ = self.set_runlist(client, channel.handle, runlist);
            }
        }
        let (enable, skip_submit, skip_enable) = (params[0] != 0, params[1] != 0, params[2] != 0);
        // `_nv028267rm` entry: both skips with an enable are refused.
        if enable && skip_submit && skip_enable {
            return status::INVALID_ARGUMENT;
        }
        if self.member_count(client, handle) == 0 || group.in_use {
            return status::OK;
        }
        if !enable || skip_submit {
            // The disable direction of 0xa06c0201 and the effect of bSkipSubmit on the
            // flush were not read.
            return status::NOT_SUPPORTED;
        }
        // Internal control 0xa06c0201 (`_nv039891rm` -> `_nv028266rm` -> `_nv028267rm`):
        // per channel in list order bind, enable and runlist membership; one flush for
        // the whole group.
        for channel in self
            .channels
            .iter_mut()
            .flatten()
            .filter(|channel| channel.client == client && channel.group == handle)
        {
            let Ok(word) = fifo::ccsr_binding(channel.instance.address, channel.instance.aperture)
            else {
                return status::INVALID_STATE;
            };
            let result = engine.bind(channel.gpu, channel.id, word);
            if result != status::OK {
                return result;
            }
            channel.bound = true;
            if !skip_enable {
                // `_nv027689rm`: a pending disable only loses one count.
                channel.disables = channel.disables.saturating_sub(1);
                if channel.disables == 0 {
                    let result = engine.enable(channel.gpu, channel.id);
                    if result != status::OK {
                        return result;
                    }
                    channel.enabled = true;
                }
            }
            channel.on_runlist = true;
        }
        if let Some(group) = self.group_mut(client, handle) {
            group.in_use = true;
        }
        self.submit_runlist(engine, group.gpu, runlist)
    }

    /// 0xa06c0103 `NVA06C_CTRL_CMD_SET_TIMESLICE` (8 bytes: timesliceUs).
    pub fn set_timeslice(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
        let Some(group) = self.group(client, handle) else {
            return status::INVALID_OBJECT;
        };
        let microseconds = quad(params, 0);
        if let Some(group) = self.group_mut(client, handle) {
            group.timeslice_us = microseconds;
        }
        if !group.in_use {
            return status::OK;
        }
        self.submit_runlist(engine, group.gpu, group.runlist)
    }

    /// 0xa06c0105 `NVA06C_CTRL_CMD_PREEMPT` (8 bytes: bWait, bManualTimeout, timeoutUs).
    pub fn preempt(
        &mut self,
        engine: &mut dyn Engine,
        client: u32,
        handle: u32,
        params: &[u8],
    ) -> NvStatus {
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
            if ch.gpu == gpu && ch.instance.address == instance_address {
                found = Some((ch.client, ch.group, ch.id, ch.runlist));
                break;
            }
        }
        let (client, group_handle, fault_chid, runlist) = found?;
        let group_id = self.group(client, group_handle).map_or(0, |g| g.id);

        // 1. Disable all channels in the faulting TSG and remove them from the runlist.
        for idx in 0..self.channels.len() {
            if let Some(ch) = self.channels[idx].as_mut() {
                if ch.client == client && ch.group == group_handle {
                    let chid = ch.id;
                    ch.enabled = false;
                    ch.on_runlist = false;
                    ch.disables = ch.disables.saturating_add(1);
                    let _ = engine.disable(gpu, chid);
                }
            }
        }

        // 2. Preempt the faulting TSG, unbind its channels (`_nv028131rm` -> `_nv027719rm`),
        //    and rebuild the runlist excluding it.
        let _ = engine.preempt_group(gpu, group_id, true, None);
        for idx in 0..self.channels.len() {
            if let Some(ch) = self.channels[idx].as_mut() {
                if ch.client == client && ch.group == group_handle {
                    let chid = ch.id;
                    ch.bound = false;
                    let _ = engine.unbind(gpu, chid);
                }
            }
        }
        let _ = self.submit_runlist(engine, gpu, runlist);

        // 3. Write Xid error notifier (index 0) on every channel in the faulting TSG.
        let time = engine.timestamp(gpu);
        let mut notified = 0u32;
        for ch in self.channels.iter().flatten() {
            if ch.client != client || ch.group != group_handle {
                continue;
            }
            let Some(notifier) = ch.notifier else {
                continue;
            };
            if NOTIFICATION_BYTES > notifier.size {
                continue;
            }
            let writes = image::notification(0, time, xid_code, engine_type, 0xffff);
            if let Some(address) = notifier.video {
                if engine.video_notify_begin(gpu, address, notifier.size) == status::OK {
                    let mut ok = true;
                    for (offset, value, bytes) in writes {
                        let bytes_arr = value.to_le_bytes();
                        if engine.video_notify_write(gpu, address, offset, &bytes_arr[..bytes])
                            != status::OK
                        {
                            ok = false;
                            break;
                        }
                    }
                    engine.video_notify_end(gpu, address);
                    if ok {
                        notified = notified.saturating_add(1);
                    }
                }
            } else {
                let temp_map = !notifier.kernel_mapped;
                let mapped = !temp_map || os.kernel_map(gpu, notifier.pages, notifier.size).is_ok();
                if mapped {
                    let mut ok = true;
                    for (offset, value, bytes) in writes {
                        let bytes_arr = value.to_le_bytes();
                        if os.kernel_write(gpu, notifier.pages, offset, &bytes_arr[..bytes])
                            != status::OK
                        {
                            ok = false;
                            break;
                        }
                    }
                    if temp_map {
                        os.kernel_unmap(gpu, notifier.pages);
                    }
                    if ok {
                        notified = notified.saturating_add(1);
                    }
                }
            }
        }
        Some((fault_chid, group_id, runlist, notified))
    }

    /// 0x80170d `NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST` (24 bytes: numChannels and two
    /// user pointers). `nested` holds the `numChannels` handles the adapter copied in
    /// from `pChannelHandleList`; on return it holds the channel ids to copy out to
    /// `pChannelList`.
    pub fn channel_list(&self, client: u32, params: &mut [u8], nested: &mut [u8]) -> NvStatus {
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
                if slot.gpu == gpu_id && slot.group == group_handle {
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
                if slot.gpu == gpu_id && slot.group == group_handle {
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

    fn stop_channel(&mut self, engine: &mut dyn Engine, index: usize) {
        // Only scalars are taken out: a copy of the whole record made this frame larger
        // than the kernel build allows.
        let Some((gpu, id, client, group_handle, runlist, on_runlist, flag_3b0)) =
            self.channels[index].as_ref().map(|channel| {
                (
                    channel.gpu,
                    channel.id,
                    channel.client,
                    channel.group,
                    channel.runlist,
                    channel.on_runlist,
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
        if !flag_3b0 {
            if several {
                self.for_each_member_in_order(client, group_handle, count, |member| {
                    let _ = engine.disable(gpu, member.id);
                });
                if let Some(group_id) = group_id {
                    let _ = engine.preempt_group(gpu, group_id, true, None);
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
            }
            if let Some(group_id) = group_id {
                let _ = engine.preempt_group(gpu, group_id, true, None);
                engine.bus_flush(gpu);
            }
            if on_runlist {
                if let Some(channel) = self.channels[index].as_mut() {
                    channel.on_runlist = false;
                }
                let _ = self.submit_runlist(engine, gpu, runlist);
            }
            engine.runlist_flush(gpu);
            engine.channel_status(gpu, id);
            let _ = engine.unbind(gpu, id);
            if let Some(channel) = self.channels[index].as_mut() {
                channel.bound = false;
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
            if engine.engine_runlist(gpu, ENGINE_GR0) == Some(runlist) {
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
        if let Some(channel) = self.channels[index].as_mut() {
            channel.physical = 0;
        }
    }

    /// An internal child went (the resource server destroyed its handle): the physical
    /// channel of a channel, or a legacy context share of a group.
    pub fn internal_free(&mut self, engine: &mut dyn Engine, client: u32, handle: u32) {
        if handle == 0 {
            return;
        }
        if let Some(index) = self.channels.iter().position(|slot| {
            slot.is_some_and(|channel| channel.client == client && channel.physical == handle)
        }) {
            self.stop_channel(engine, index);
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

    /// `kchannelDestruct_IMPL` `_nv039971rm` once the engine objects and the physical
    /// channel are gone: the instance memory, the group membership and the channel id.
    pub fn channel_free(&mut self, engine: &mut dyn Engine, client: u32, handle: u32) {
        let Some(index) = self.channels.iter().position(|slot| {
            slot.is_some_and(|channel| channel.client == client && channel.handle == handle)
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
            self.stop_channel(engine, index);
        }
        let channel = self.channels[index].expect("slot is live");
        engine.instance_free(channel.gpu, channel.id, channel.instance);
        self.channels[index] = None;
        // kchangrpRemoveChannel: an empty group has no runlist.
        if self.member_count(client, channel.group) == 0 {
            if let Some(group) = self.group_mut(client, channel.group) {
                group.runlist_assigned = false;
            }
        }
    }

    /// The physical channel of a channel: a dependant of the channel, destroyed before
    /// it.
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
                channel.client == client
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
            .find(|channel| channel.client == client && channel.share == share)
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
    /// Whether a channel still holds the frames of a freed memory object at `base`.
    pub fn userd_orphan(&self, gpu: u32, base: u64) -> bool {
        self.channels.iter().flatten().any(|channel| {
            channel.gpu == gpu && channel.userd_memory == 0 && channel.userd_base == base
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
}
