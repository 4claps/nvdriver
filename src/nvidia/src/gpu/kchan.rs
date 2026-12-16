//! Shared kernel copy-engine channel constructor model (`#![forbid(unsafe_code)]`, `#![no_std]`):
//! the RM objects, their order and wire parameters, channel memory and VA geometry, copy-engine /
//! GRCE selection, work-submit token notification, and failure/idle release policy.
//!
//! Works across both R580 (`CHANNEL_ALLOC_580`, 368 B) and GMCAPI 615/620/621 (`DriverProfile`
//! `rm_layout::ChannelAlloc`, 376 B) and across Turing through Blackwell channel/copy classes.
//! The kernel layer (`ga10x_kchan.rs`) allocates the backing memory, maps it, and sends the RPCs.
//!
//! The object sequence follows NVIDIA's `ceutilsConstruct_IMPL` (`ce_utils.c:248-404`): client,
//! device, subdevice, kernel-managed `FERMI_VASPACE_A` and `COPY_SERVER_RESERVED_PDES`, channel
//! (`_memUtilsAllocateChannel`, `mem_utils_gm107.c:1086-1234`), optional extra child object under
//! the channel (such as stock UVM's `GP100_UVM_SW`, `nv_gpu_ops.c:6279-6290`), copy object
//! (`_memUtilsAllocCe_GM107`, `:924-961`), and `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE`
//! (`memmgrMemUtilsChannelSchedulingSetup_IMPL`, `mem_utils.c:1984-2078`).
#![forbid(unsafe_code)]

use super::ga10x_gsp::{copy, rd32, wr16, wr32, wr64, zero, Error, Result};
use super::gsp_gmc::rm_layout::ChannelAlloc;

/// `NV01_ROOT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`, `FERMI_VASPACE_A`.
pub const CLASS_ROOT: u32 = 0x0;
pub const CLASS_DEVICE: u32 = 0x80;
pub const CLASS_SUBDEVICE: u32 = 0x2080;
pub const CLASS_VASPACE: u32 = 0x90f1;
/// `AMPERE_CHANNEL_GPFIFO_A` (default channel class for Ampere/Ada).
pub const CLASS_CHANNEL_AMPERE: u32 = 0xc56f;
/// `AMPERE_DMA_COPY_B` (default copy class for GA10x/Ada).
pub const CLASS_COPY_AMPERE_B: u32 = 0xc7b5;
/// `GP100_UVM_SW` (`g_allclasses.h`, `clc076.h`): the software object stock UVM allocates on every
/// UVM channel other than SEC2 (`channelAllocate`, `nv_gpu_ops.c:6279-6290`), for its
/// `FAULT_CANCEL` and `CLEAR_FAULTED` methods.
pub const CLASS_UVM_SW: u32 = 0xc076;

/// `sizeof(NV0000_ALLOC_PARAMETERS)` (`cl0000.h:47-52`, `rpc.c:11760-11763`): `hClient` +0,
/// `processID` +4.
pub const CLIENT_PARAMS: usize = 120;
/// `KERNEL_PID` (`g_kernel_fifo_nvoc.h:119`), the `processID` a kernel client's root carries
/// (`rpc.h:69-73`).
pub const KERNEL_PID: u32 = 0xffff_ffff;
/// `sizeof(NV0080_ALLOC_PARAMETERS)` (`cl0080.h:54-64`): `deviceId` +0, `hClientShare` +4.
pub const DEVICE_PARAMS: usize = 0x38;
/// `sizeof(NV2080_ALLOC_PARAMETERS)` (`cl2080.h:43-45`): `subDeviceId` +0.
pub const SUBDEVICE_PARAMS: usize = 4;
/// `sizeof(NV_VASPACE_ALLOCATION_PARAMETERS)` (`nvos.h:3162-3172`): `index` +0, `flags` +4.
pub const VASPACE_PARAMS: usize = 0x38;
/// `NV_VASPACE_ALLOCATION_FLAGS_PTETABLE_HEAP_MANAGED` (`nvos.h:3186`).
pub const VASPACE_FLAGS: u32 = 1 << 13;
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` and its `0xb8`-byte parameter struct.
pub const SERVER_PDES_CMD: u32 = 0x90f1_0106;
pub const SERVER_PDES_PARAMS: usize = 0xb8;
/// `sizeof(NVC0B5_ALLOCATION_PARAMETERS)` (`clc0b5sw.h:50-53`): `version` +0, `engineType` +4.
/// Stock UVM's `NVB0B5_ALLOCATION_PARAMETERS` (`nv_gpu_ops.c:6365-6367`) has the same two words.
pub const COPY_PARAMS: usize = 8;
/// `NVC0B5_ALLOCATION_PARAMETERS_VERSION_1` (`clc0b5sw.h:46`): `engineType` is an `NV2080_ENGINE_TYPE`.
pub const COPY_PARAMS_VERSION_1: u32 = 1;
/// `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE` (`ctrla06fgpfifo.h:66`, identical in 580 and 620).
pub const GPFIFO_SCHEDULE_CMD: u32 = 0xa06f_0103;
/// `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS` `{ bEnable, bSkipSubmit, bSkipEnable }` (`ctrla06fgpfifo.h:69-73`),
/// as `_memmgrMemUtilsScrubInitScheduleChannel` sends it: `bEnable = TRUE` (`mem_utils.c:2014-2021`).
pub const GPFIFO_SCHEDULE_PARAMS: [u8; 3] = [1, 0, 0];
/// `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` on GSP-RM's internal subdevice
/// (`kceGetFaultMethodBufferSize_IMPL`, `kernel_ce.c:843-863`).
pub const FAULT_METHOD_BUFFER_SIZE_CMD: u32 = 0x2080_2a08;

/// `NVOS04_FLAGS` bits CPU-RM sets on a channel (`alloc_channel.h`).
pub const OS04_FLAGS_PRIVILEGED_CHANNEL: u32 = 1 << 5;
pub const OS04_FLAGS_USERD_INDEX_VALUE_SHIFT: u32 = 8;
pub const OS04_FLAGS_USERD_INDEX_FIXED: u32 = 1 << 11;
pub const OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT: u32 = 12;
pub const OS04_FLAGS_USERD_INDEX_PAGE_FIXED: u32 = 1 << 21;
/// `NVOS04_FLAGS_CHANNEL_SKIP_SCRUBBER_TRUE` (`alloc_channel.h:223-225`): the flag
/// `_memUtilsAllocateChannel` sets without a fixed ChID or CC (`mem_utils_gm107.c:1105`).
pub const OS04_FLAGS_CHANNEL_SKIP_SCRUBBER: u32 = 1 << 23;

/// `NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS` (`g_kernel_channel_nvoc.h`):
/// `PRIVILEGE` 1:0, `ERROR_NOTIFIER_TYPE` 3:2, `ECC_ERROR_NOTIFIER_TYPE` 5:4, `GSP_OWNED` 6,
/// `UVM_OWNED` 7 (580 & 615/620); `INTERNAL_TSG_ID` 23:8 and `INTERNAL_TSG_ID_VALID` 24 (615/620+).
pub const PRIVILEGE_KERNEL: u32 = 2;
pub const ERROR_NOTIFIER_NONE: u32 = 1;
pub const ERROR_NOTIFIER_CTXDMA: u32 = 2;
pub const ERROR_NOTIFIER_MEMORY: u32 = 3;
pub const INTERNAL_FLAGS_UVM_OWNED: u32 = 1 << 7;
pub const INTERNAL_TSG_ID_SHIFT: u32 = 8;
pub const INTERNAL_TSG_ID_VALID: u32 = 1 << 24;

/// `NV_MEMORY_DESC_PARAMS::addressSpace` (`ADDR_SYSMEM = 1`, `ADDR_FBMEM = 2`).
pub const ADDR_SYSMEM: u32 = 1;
pub const ADDR_FBMEM: u32 = 2;

/// `NV_MEMORY_CACHED` / `NV_MEMORY_UNCACHED` (`nv_memory_type.h:30-31`): the CPU cache attribute
/// of a memory descriptor, and the cache type of an OS page allocation.
pub const MEMORY_CACHED: u32 = 0;
pub const MEMORY_UNCACHED: u32 = 1;

/// `kfifoGetUserdSizeAlign_HAL`: 512 bytes of USERD (`_memUtilsAllocateUserD`,
/// `mem_utils_gm107.c:1038`), in a page of its own.
pub const USERD_BYTES: u64 = 0x200;
/// 4 KiB channel instance block; RAMFC is its first 512 bytes.
pub const INSTANCE_BYTES: u64 = 0x1000;
pub const RAMFC_BYTES: u64 = 0x200;

/// `NvNotification` (`nvgputypes.h`): `timeStamp.nanoseconds[2]` +0, `info32` +8, `info16` +12,
/// `status` +14; 16 bytes.
pub const NV_NOTIFICATION_BYTES: usize = 16;
/// `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN` (`nvos.h:2868`).
pub const NOTIFICATION_WORK_SUBMIT_TOKEN: u64 = 1;
/// Minimum notifier byte size required to hold slot `NOTIFICATION_WORK_SUBMIT_TOKEN` (`0x10..0x20`),
/// matching `ga10x_objects::channel_alloc` (`32` bytes).
pub const MIN_NOTIFIER_SIZE: u32 =
    ((NOTIFICATION_WORK_SUBMIT_TOKEN as u32) + 1) * NV_NOTIFICATION_BYTES as u32;

/// Decoded GPU virtual-address ceiling on MMU v2 (`Ga10xMem::dirs`: PD3 `(va >> 47) & 3`, 49 bits).
pub const VA_LIMIT_V2: u64 = 1u64 << 49;
/// Decoded GPU virtual-address ceiling on MMU v3 (`Ga10xMem::dirs`: PD4 `(va >> 56) & 1`, 57 bits).
pub const VA_LIMIT_V3: u64 = 1u64 << 57;
/// `SPLIT_VAS_SERVER_RM_MANAGED_VA_START` / `_SIZE`: GSP-RM's reserved VA window in a
/// kernel-managed VA space (matches `ga10x_mem::SPLIT_VAS_START` / `SPLIT_VAS_SIZE`).
pub const SPLIT_VAS_START: u64 = 0x1_0000_0000;
pub const SPLIT_VAS_SIZE: u64 = 0x2000_0000;
/// `kchannelNotifyWorkSubmitToken` status (`kernel_channel.c:4306-4313`): `IN_PROGRESS` (15) |
/// `VALUE` (14:0) all ones.
pub const WORK_SUBMIT_TOKEN_STATUS: u16 = 0xffff;

/// ChID 0 is GSP-RM's; ChIDs `1..8` (`KERNEL_CHID_LIMIT`) are reserved for kernel channels
/// (golden context, CE scrubber, UVM kernel CE channel) below user channels (`CHID_MIN = 8`).
pub const GSP_RESERVED_CHANNELS: u32 = 1;
pub const KERNEL_CHID_LIMIT: u32 = 8;
/// TSG id 0 is GSP-RM's.
pub const GSP_RESERVED_TSGS: u32 = 1;

/// Fixed internal client handles in `0xc1e0_f000..=0xc1e0_f0ff`, disjoint from user RM clients
/// (`0xc1d0_xxxx`) so a kernel channel's internal client never collides with a user handle.
pub mod kernel_client {
    /// The first and last handle of the reserved internal range.
    pub const FIRST: u32 = 0xc1e0_f000;
    pub const LAST: u32 = 0xc1e0_f0ff;
    /// Golden context client (`ga10x_objects::GOLD_CLIENT`).
    pub const GOLDEN: u32 = 0xc1e0_f001;
    /// VRAM scrubber client.
    pub const SCRUB: u32 = 0xc1e0_f002;
    /// UVM kernel copy-engine channel client.
    pub const UVM: u32 = 0xc1e0_f003;

    /// Whether `handle` lies in the kernel-client handle range.
    pub const fn contains(handle: u32) -> bool {
        FIRST <= handle && handle <= LAST
    }
}

/// First free kernel ChID in `GSP_RESERVED_CHANNELS..KERNEL_CHID_LIMIT` (`1..8`).
pub fn kernel_chid(in_use: impl Fn(u32) -> bool) -> Option<u32> {
    (GSP_RESERVED_CHANNELS..KERNEL_CHID_LIMIT).find(|&id| !in_use(id))
}

// ---- copy-engine / device-info table helpers ----

/// One entry of `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (`0x2080_1112`).
/// Valid all-zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceInfoEngine {
    pub rm_engine_type: u32,
    pub runlist: u32,
    pub pbdma: [u32; 2],
    pub num_pbdmas: u32,
}

/// `RM_ENGINE_TYPE_GR0..=GR7` (`0x01..=0x08`).
pub const fn is_gr_engine(rm_engine_type: u32) -> bool {
    rm_engine_type >= 0x01 && rm_engine_type <= 0x08
}

/// `RM_ENGINE_TYPE_COPY0..=COPY19` (`0x09..=0x1c`).
pub const fn is_copy_engine(rm_engine_type: u32) -> bool {
    rm_engine_type >= 0x09 && rm_engine_type <= 0x1c
}

/// `RM_ENGINE_TYPE_COPY(ce)` (`0x09 + ce` for `ce < 20`).
pub const fn copy_engine_rm_type(ce: u32) -> Option<u32> {
    if ce < 20 {
        Some(0x09 + ce)
    } else {
        None
    }
}

/// `NV2080_ENGINE_TYPE_COPY(ce)` (`cl2080_notification.h:396`): `0x09 + ce` for `ce < 10`,
/// `0x34 + (ce - 10)` for `10 <= ce < 20`.
pub const fn copy_engine_nv2080_type(ce: u32) -> Option<u32> {
    if ce < 10 {
        Some(0x09 + ce)
    } else if ce < 20 {
        Some(0x34 + (ce - 10))
    } else {
        None
    }
}

/// `ce` index from `RM_ENGINE_TYPE_COPY(ce)` (`0..20`).
pub const fn copy_engine_index_from_rm(rm_engine_type: u32) -> Option<u32> {
    if is_copy_engine(rm_engine_type) {
        Some(rm_engine_type - 0x09)
    } else {
        None
    }
}

/// `ceIsCeGrce` (`kernel_ce_shared.c:38-136`) on a GPU without a GRCE mask register: asks
/// `kfifoGetEnginePartnerList_GM107` (`kernel_fifo_gm107.c:940-1038`) for the partners of `ce`
/// (an `RM_ENGINE_TYPE_COPY*`) at runqueue 0: engines on `ce`'s runlist whose PBDMA list contains
/// `ce`'s first PBDMA, other than `ce`. `ce` is a GRCE iff a partner is a GR engine. When `ce` is
/// absent from the table or has no PBDMA, stock falls back to checking every engine other than
/// `ce` (which answers true whenever a GR engine exists). Non-copy engines return `false`.
pub fn ce_is_grce(engines: &[DeviceInfoEngine], rm_engine_type: u32) -> bool {
    if !is_copy_engine(rm_engine_type) {
        return false;
    }
    let src = engines
        .iter()
        .find(|e| e.rm_engine_type == rm_engine_type)
        .filter(|e| e.num_pbdmas >= 1);
    match src {
        Some(src) => {
            let pbdma = src.pbdma[0];
            engines.iter().any(|e| {
                e.rm_engine_type != rm_engine_type
                    && is_gr_engine(e.rm_engine_type)
                    && e.runlist == src.runlist
                    && e.pbdma[..(e.num_pbdmas.min(2) as usize)].contains(&pbdma)
            })
        }
        None => engines
            .iter()
            .any(|e| e.rm_engine_type != rm_engine_type && is_gr_engine(e.rm_engine_type)),
    }
}

/// Selects the lowest-index exposed async (non-GRCE) copy engine (`0..20`), matching stock
/// `ceutilsGetFirstCe_IMPL` (`ce_utils.c:49-88`).
pub fn select_first_async_ce(
    engines: &[DeviceInfoEngine],
    exposed: impl Fn(u32) -> bool,
) -> Option<u32> {
    (0..20u32).find(|&ce| {
        let rm_t = 0x09 + ce;
        engines.iter().any(|e| e.rm_engine_type == rm_t)
            && exposed(rm_t)
            && !ce_is_grce(engines, rm_t)
    })
}

/// Channel and copy-engine RM classes for the active GPU generation (from `ChipProfile`:
/// Turing `0xc46f`/`0xc5b5`, GA100 `0xc56f`/`0xc6b5`, GA10x/Ada `0xc56f`/`0xc7b5`,
/// Hopper `0xc86f`/`0xc8b5`, Blackwell1 `0xc96f`/`0xc9b5`, Blackwell2 `0xca6f`/`0xcab5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Classes {
    pub channel: u32,
    pub copy: u32,
}

impl Classes {
    pub const AMPERE_ADA: Self = Self {
        channel: CLASS_CHANNEL_AMPERE,
        copy: CLASS_COPY_AMPERE_B,
    };
}

/// The RM handles of one kernel copy-engine channel instance. Every instance uses its own client
/// from [`kernel_client`] and its own handle block so instances never collide with userspace or
/// with each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handles {
    pub client: u32,
    pub device: u32,
    pub subdevice: u32,
    pub vaspace: u32,
    pub channel: u32,
    pub copy: u32,
    /// `hPhysChannelGroup` of the implicit internal channel group.
    pub group: u32,
    /// `hObjectError`: notifier handle (`NV01_CONTEXT_DMA` virtual notifier).
    pub error_notifier: u32,
    /// `hUserdMemory[0]`: USERD handle.
    pub userd: u32,
}

/// An optional child object allocated directly under the channel right after channel allocation
/// (e.g. stock UVM's `GP100_UVM_SW`, `nv_gpu_ops.c:6279-6290`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extra {
    pub handle: u32,
    pub class: u32,
}

/// The channel buffer and notifier layout in the channel's VA space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Channel buffer size in 4 KiB OS pages.
    pub channel_pages: u32,
    /// CPU-writable byte span inside the channel buffer (`<= channel_pages * 4096`).
    pub channel_size: u32,
    /// Byte offset of the GPFIFO ring inside the channel buffer (`pb_va + gpfifo_offset`).
    pub gpfifo_offset: u32,
    /// Number of 8-byte GPFIFO entries.
    pub gpfifo_entries: u32,
    /// 4 KiB-aligned GPU VA of the channel buffer.
    pub pb_va: u64,
    /// 4 KiB-aligned GPU VA of the error/work-submit-token notifier (disjoint from channel buffer).
    pub notifier_va: u64,
    /// Byte size of the notifier (`MIN_NOTIFIER_SIZE..=4096`, i.e. `32..=4096`).
    pub notifier_size: u32,
    /// Optional 4-byte-aligned offset inside the channel buffer zeroed after token setup (e.g.
    /// CeUtils' initial host semaphore word, `mem_utils.c:2073-2076`).
    pub zero_word: Option<u32>,
    /// OS page cache attribute for the channel buffer ([`MEMORY_UNCACHED`] for CeUtils,
    /// `mem_utils_gm107.c:141-147`; [`MEMORY_CACHED`] for stock UVM, `nv_gpu_ops.c:5085-5090`).
    /// The GPU maps the buffer `SYS_COH` either way (`ga10x_kchan::map`).
    pub channel_cache: u32,
    /// Channel-buffer page index USERD occupies when placed in system memory
    /// (`ChannelMemory::userd_sysmem`; stock UVM `uvm_channel_gpput_loc=sys`,
    /// `nv_gpu_ops.c:6141-6157`). `None` forces USERD into kernel-side VRAM
    /// (`_memUtilsAllocateUserD`, `mem_utils_gm107.c:1017-1084`).
    pub userd_page: Option<u32>,
}

impl Geometry {
    /// Validates that the geometry fits within its own pages, stays inside the decoded VA-space
    /// ceiling `[0, va_limit)` (49-bit [`VA_LIMIT_V2`] on MMU v2, 57-bit [`VA_LIMIT_V3`] on MMU v3),
    /// avoids GSP-RM's reserved split-VAS window `[reserved_start, reserved_start + reserved_size)`,
    /// and keeps the channel buffer, GPFIFO, notifier, and optional sysmem USERD page well-aligned
    /// and non-overlapping.
    pub const fn fits_va_space(
        &self,
        va_limit: u64,
        reserved_start: u64,
        reserved_size: u64,
    ) -> bool {
        let bytes = (self.channel_pages as u64) << 12;
        let gpfifo_end = self.gpfifo_offset as u64 + self.gpfifo_entries as u64 * 8;
        let Some(pb_end) = self.pb_va.checked_add(bytes) else {
            return false;
        };
        let Some(notifier_end) = self.notifier_va.checked_add(0x1000) else {
            return false;
        };
        let Some(reserved_end) = reserved_start.checked_add(reserved_size) else {
            return false;
        };
        let avoids_reserved = reserved_size == 0
            || ((pb_end <= reserved_start || self.pb_va >= reserved_end)
                && (notifier_end <= reserved_start || self.notifier_va >= reserved_end));
        self.channel_pages != 0
            && self.channel_size as u64 <= bytes
            && gpfifo_end <= self.channel_size as u64
            && self.gpfifo_entries != 0
            && self.pb_va.is_multiple_of(0x1000)
            && self.notifier_va.is_multiple_of(0x1000)
            && pb_end <= va_limit
            && notifier_end <= va_limit
            && avoids_reserved
            && (self.notifier_va >= pb_end || notifier_end <= self.pb_va)
            && self.notifier_size >= MIN_NOTIFIER_SIZE
            && self.notifier_size <= 0x1000
            && match self.zero_word {
                Some(w) => w.is_multiple_of(4) && (w as u64) + 4 <= self.channel_size as u64,
                None => true,
            }
            && match self.userd_page {
                // USERD's page lies inside the CPU-writable part and holds no GPFIFO entry.
                Some(p) => {
                    let page_start = (p as u64) << 12;
                    let page_end = (p as u64 + 1) << 12;
                    page_end <= self.channel_size as u64
                        && (page_start >= gpfifo_end || page_end <= self.gpfifo_offset as u64)
                }
                None => true,
            }
    }

    /// Validates the geometry against the conservative MMU v2 VA ceiling ([`VA_LIMIT_V2`]) and
    /// GSP-RM split-VAS reserved window ([`SPLIT_VAS_START`], [`SPLIT_VAS_SIZE`]).
    pub const fn fits(&self) -> bool {
        self.fits_va_space(VA_LIMIT_V2, SPLIT_VAS_START, SPLIT_VAS_SIZE)
    }
}

/// Static specification of one kernel copy-engine channel instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub handles: Handles,
    /// `NVOS04_FLAGS` of the channel request (e.g. [`OS04_FLAGS_CHANNEL_SKIP_SCRUBBER`] for the
    /// scrubber, `mem_utils_gm107.c:1105`; `0` for UVM).
    pub request_flags: u32,
    /// Sets `NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS_UVM_OWNED` (bit 7): stock UVM marks its
    /// channels so (`nv_gpu_ops.c:6193-6196`); CPU-RM preserves it for kernel-privileged channels
    /// (`kernel_channel.c:316-323`, `:2802-2806`).
    pub uvm_owned: bool,
    /// Optional child object allocated immediately after the channel ([`Extra`]).
    pub extra: Option<Extra>,
    pub geometry: Geometry,
}

/// A step of the build, for diagnostics and error reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Step {
    /// Device info table and copy-engine choice.
    CopyEngine = 1,
    /// Kernel ChID and (on GMCAPI) TSG id for the internal channel group.
    Ids = 2,
    /// Instance block and USERD in kernel-side VRAM.
    KernelMemory = 3,
    MethodBuffer = 4,
    Notifier = 5,
    /// Channel buffer OS pages, kernel mapping, and DMA addresses.
    ChannelBuffer = 6,
    Client = 7,
    Device = 8,
    Subdevice = 9,
    VaSpace = 10,
    ServerPdes = 11,
    /// Page-table mapping of the channel buffer and notifier, plus TLB invalidate.
    Map = 12,
    Channel = 13,
    Copy = 14,
    Schedule = 15,
    /// Work-submit token record written into the notifier.
    Token = 16,
    /// Caller self-test step (e.g. scrubber readback self-test).
    SelfTest = 17,
    /// Optional [`Extra`] object under the channel (e.g. `GP100_UVM_SW`).
    Extra = 18,
}

/// The GSP-RM RPCs issued during channel construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rpc {
    Client,
    Device,
    Subdevice,
    VaSpace,
    ServerPdes,
    Channel,
    /// The [`Extra`] object, only emitted when `spec.extra.is_some()`.
    Extra,
    Copy,
    Schedule,
}

impl Rpc {
    /// The 8 base RPCs in stock order (without [`Rpc::Extra`]).
    pub const ORDER: [Rpc; 8] = [
        Rpc::Client,
        Rpc::Device,
        Rpc::Subdevice,
        Rpc::VaSpace,
        Rpc::ServerPdes,
        Rpc::Channel,
        Rpc::Copy,
        Rpc::Schedule,
    ];

    /// All 9 RPCs in stock order: [`Rpc::Extra`] runs immediately after [`Rpc::Channel`] and
    /// before [`Rpc::Copy`], matching stock UVM allocating `GP100_UVM_SW` inside
    /// `channelAllocate` before `engineAllocate`'s copy object (`nv_gpu_ops.c:6279-6290,6443-6447`).
    pub const ALL: [Rpc; 9] = [
        Rpc::Client,
        Rpc::Device,
        Rpc::Subdevice,
        Rpc::VaSpace,
        Rpc::ServerPdes,
        Rpc::Channel,
        Rpc::Extra,
        Rpc::Copy,
        Rpc::Schedule,
    ];

    /// The exact RPC sequence for `spec`: [`Rpc::ALL`] filtered to exclude [`Rpc::Extra`] unless
    /// `spec.extra` is `Some`.
    pub fn order(spec: &Spec) -> impl Iterator<Item = Rpc> {
        let extra = spec.extra.is_some();
        Rpc::ALL
            .into_iter()
            .filter(move |&r| r != Rpc::Extra || extra)
    }

    /// `true` for `GSP_RM_CONTROL` (`ServerPdes`, `Schedule`), `false` for `GSP_RM_ALLOC`.
    pub const fn control(self) -> bool {
        matches!(self, Rpc::ServerPdes | Rpc::Schedule)
    }

    /// `(hClient, hParent, hObject, hClass)` for an alloc RPC, or `(hClient, hObject, cmd, 0)` for
    /// a control RPC, parameterized by `spec` and the GPU's [`Classes`].
    ///
    /// Note: the root client alloc uses `hObject = h.client`, matching `ga10x_objects::golden_run`
    /// and `gsp_route` on both R580 and GMCAPI GSP-RM.
    pub const fn header_of(self, spec: &Spec, classes: Classes) -> (u32, u32, u32, u32) {
        let h = &spec.handles;
        match self {
            Rpc::Client => (h.client, 0, h.client, CLASS_ROOT),
            Rpc::Device => (h.client, h.client, h.device, CLASS_DEVICE),
            Rpc::Subdevice => (h.client, h.device, h.subdevice, CLASS_SUBDEVICE),
            Rpc::VaSpace => (h.client, h.device, h.vaspace, CLASS_VASPACE),
            Rpc::ServerPdes => (h.client, h.vaspace, SERVER_PDES_CMD, 0),
            Rpc::Channel => (h.client, h.device, h.channel, classes.channel),
            Rpc::Extra => match spec.extra {
                Some(e) => (h.client, h.channel, e.handle, e.class),
                None => (h.client, h.channel, 0, 0),
            },
            Rpc::Copy => (h.client, h.channel, h.copy, classes.copy),
            Rpc::Schedule => (h.client, h.channel, GPFIFO_SCHEDULE_CMD, 0),
        }
    }

    /// Wire parameter byte count for this RPC under `layout` (`CHANNEL_ALLOC_580` for R580 or
    /// `rm_layout::channel_alloc()` for GMCAPI 615/620/621).
    pub const fn params_len(self, layout: &ChannelAlloc) -> usize {
        match self {
            Rpc::Client => CLIENT_PARAMS,
            Rpc::Device => DEVICE_PARAMS,
            Rpc::Subdevice => SUBDEVICE_PARAMS,
            Rpc::VaSpace => VASPACE_PARAMS,
            Rpc::ServerPdes => SERVER_PDES_PARAMS,
            Rpc::Channel => layout.bytes,
            Rpc::Extra => 0,
            Rpc::Copy => COPY_PARAMS,
            Rpc::Schedule => GPFIFO_SCHEDULE_PARAMS.len(),
        }
    }

    /// Corresponding [`Step`] for diagnostics and error reporting.
    pub const fn step(self) -> Step {
        match self {
            Rpc::Client => Step::Client,
            Rpc::Device => Step::Device,
            Rpc::Subdevice => Step::Subdevice,
            Rpc::VaSpace => Step::VaSpace,
            Rpc::ServerPdes => Step::ServerPdes,
            Rpc::Channel => Step::Channel,
            Rpc::Extra => Step::Extra,
            Rpc::Copy => Step::Copy,
            Rpc::Schedule => Step::Schedule,
        }
    }
}

/// Encodes `NV0000_ALLOC_PARAMETERS`: `hClient`, `processID = KERNEL_PID` (`rpc.h:55-73`).
pub fn client_params(out: &mut [u8], spec: &Spec) -> Result<()> {
    let out = out.get_mut(..CLIENT_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 0, spec.handles.client)?;
    wr32(out, 4, KERNEL_PID)
}

/// Encodes `NV0080_ALLOC_PARAMETERS`: `deviceId = 0`, `hClientShare = hClient`
/// (`channel_utils.c:150-151`, `device_share.c:70`, `rpc.h:96-108`).
pub fn device_params(out: &mut [u8], spec: &Spec) -> Result<()> {
    let out = out.get_mut(..DEVICE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 4, spec.handles.client)
}

/// Encodes `NV2080_ALLOC_PARAMETERS`: `subDeviceId = 0`.
pub fn subdevice_params(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..SUBDEVICE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    Ok(())
}

/// Encodes `NV_VASPACE_ALLOCATION_PARAMETERS`: `index = 0` (`GPU_NEW`), `flags = VASPACE_FLAGS`.
pub fn vaspace_params(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..VASPACE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 4, VASPACE_FLAGS)
}

/// Encodes `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS` (`bEnable = 1`).
pub fn schedule_params(out: &mut [u8]) -> Result<()> {
    let out = out
        .get_mut(..GPFIFO_SCHEDULE_PARAMS.len())
        .ok_or(Error::Truncated)?;
    copy(out, &GPFIFO_SCHEDULE_PARAMS);
    Ok(())
}

/// Encodes the client-side prefix (`out[..layout.user_end]`) of `NV_CHANNEL_ALLOC_PARAMS`
/// (`_memUtilsAllocateChannel`, `mem_utils_gm107.c:1141-1149,1184,1206-1210`) for copy engine
/// `ce` under `layout` (R580 or GMCAPI 615/620/621).
pub fn channel_request(out: &mut [u8], layout: &ChannelAlloc, ce: u32, spec: &Spec) -> Result<()> {
    let eng = copy_engine_nv2080_type(ce).ok_or(Error::BadLayout)?;
    let (h, geo) = (&spec.handles, &spec.geometry);
    let out = out.get_mut(..layout.user_end).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 0x00, h.error_notifier)?;
    wr64(
        out,
        0x08,
        geo.pb_va.wrapping_add(u64::from(geo.gpfifo_offset)),
    )?;
    wr32(out, 0x10, geo.gpfifo_entries)?;
    wr32(out, 0x14, spec.request_flags)?;
    wr32(out, 0x1c, h.vaspace)?;
    wr32(out, layout.h_userd_memory, h.userd)?;
    wr64(out, layout.userd_offset, 0)?;
    wr32(out, layout.engine_type, eng)
}

/// Kernel-allocated backing memory and IDs for one kernel CE channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChannelMemory {
    pub chid: u32,
    /// Internal channel group TSG id (encoded in `internalFlags` bits 24:8 when
    /// `encode_internal_tsg_id` is true on GMCAPI 615/620/621).
    pub tsg: u32,
    /// Encode `INTERNAL_TSG_ID` / `INTERNAL_TSG_ID_VALID` in `internalFlags`: `true` for GMCAPI
    /// 615/620/621 (`kernel_channel.c:2818-2829`), `false` for R580 (which has no
    /// `INTERNAL_TSG_ID` field in `g_kernel_channel_nvoc.h:181-204`).
    pub encode_internal_tsg_id: bool,
    /// Instance block (RAMFC at its start) in kernel-side VRAM.
    pub inst: u64,
    /// USERD physical address (kernel-side VRAM, or DMA address of `Geometry::userd_page` when
    /// `userd_sysmem` is true).
    pub userd: u64,
    /// Internal group fault method buffer (cached system memory DMA address + size).
    pub mthd: u64,
    pub mthd_size: u64,
    /// Error / work-submit-token notifier (cached system memory DMA address).
    pub notifier: u64,
    pub process_id: u32,
    /// USERD resides in cached system memory (`uvm_channel_gpput_loc=sys`,
    /// `nv_gpu_ops.c:6141-6157,5081-5090`; `kernel_channel.c:2740-2750,2430-2446`) instead of
    /// kernel-side VRAM.
    pub userd_sysmem: bool,
}

/// Whether a system-memory USERD DMA address `dma` is reachable by the host: 4 KiB-aligned and
/// below `2^40` (`uvm_channel.c:3381-3390`: `max_host_va == 1ull << 40`).
pub const fn userd_sysmem_reachable(dma: u64) -> bool {
    dma.is_multiple_of(0x1000) && dma < 1 << 40
}

fn put_memdesc(
    out: &mut [u8],
    at: usize,
    base: u64,
    size: u64,
    address_space: u32,
    cache_attrib: u32,
) -> Result<()> {
    wr64(out, at, base)?;
    wr64(out, at.checked_add(8).ok_or(Error::Truncated)?, size)?;
    wr32(
        out,
        at.checked_add(16).ok_or(Error::Truncated)?,
        address_space,
    )?;
    wr32(
        out,
        at.checked_add(20).ok_or(Error::Truncated)?,
        cache_attrib,
    )
}

/// Encodes the full `NV_CHANNEL_ALLOC_PARAMS` (`layout.bytes`: 368 B on R580, 376 B on GMCAPI
/// 615/620/621) for `GSP_RM_ALLOC` (`_memUtilsAllocateChannel` + `_kchannelSendChannelAllocRpc`,
/// `kernel_channel.c:2655-2832`).
///
/// Sets:
/// - request fields (`hObjectError`, `gpFifoOffset`, `gpFifoEntries`, `flags`, `hVASpace`,
///   `hUserdMemory[0]`, `userdOffset[0]`, `engineType`)
/// - `PRIVILEGED_CHANNEL` + `USERD_INDEX_PAGE_FIXED` with `(chid / 8)` and `(chid % 8)`
/// - `instanceMem` / `ramfcMem` (FBMEM UNCACHED), `userdMem` (SYSMEM CACHED if `m.userd_sysmem`
///   else FBMEM UNCACHED), `mthdbufMem` (SYSMEM CACHED), `errorNotifierMem` (SYSMEM CACHED)
/// - `hPhysChannelGroup = spec.handles.group`
/// - `internalFlags`: `PRIVILEGE_KERNEL`, `ERROR_NOTIFIER_CTXDMA`, `ECC_ERROR_NOTIFIER_NONE`,
///   optional `UVM_OWNED`, and (when `m.encode_internal_tsg_id`) `INTERNAL_TSG_ID | VALID`
/// - `ProcessID`
pub fn channel_params(
    out: &mut [u8],
    layout: &ChannelAlloc,
    ce: u32,
    m: &ChannelMemory,
    spec: &Spec,
) -> Result<()> {
    if m.chid >= 1 << 12 {
        return Err(Error::Truncated);
    }
    if m.encode_internal_tsg_id && m.tsg > 0xffff {
        return Err(Error::BadLayout);
    }
    let out = out.get_mut(..layout.bytes).ok_or(Error::Truncated)?;
    zero(out);
    channel_request(out, layout, ce, spec)?;

    let mut flags = rd32(out, 0x14)?;
    flags |= OS04_FLAGS_PRIVILEGED_CHANNEL;
    flags &= !(OS04_FLAGS_USERD_INDEX_FIXED
        | (7 << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT)
        | (0x1ff << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT));
    flags |= OS04_FLAGS_USERD_INDEX_PAGE_FIXED
        | ((m.chid % 8) << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT)
        | ((m.chid / 8) << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT);
    wr32(out, 0x14, flags)?;

    put_memdesc(
        out,
        layout.instance_mem,
        m.inst,
        INSTANCE_BYTES,
        ADDR_FBMEM,
        MEMORY_UNCACHED,
    )?;
    if m.userd_sysmem {
        put_memdesc(
            out,
            layout.userd_mem,
            m.userd,
            USERD_BYTES,
            ADDR_SYSMEM,
            MEMORY_CACHED,
        )?;
    } else {
        put_memdesc(
            out,
            layout.userd_mem,
            m.userd,
            USERD_BYTES,
            ADDR_FBMEM,
            MEMORY_UNCACHED,
        )?;
    }
    put_memdesc(
        out,
        layout.ramfc_mem,
        m.inst,
        RAMFC_BYTES,
        ADDR_FBMEM,
        MEMORY_UNCACHED,
    )?;
    put_memdesc(
        out,
        layout.mthdbuf_mem,
        m.mthd,
        m.mthd_size,
        ADDR_SYSMEM,
        MEMORY_CACHED,
    )?;
    wr32(out, layout.h_phys_channel_group, spec.handles.group)?;

    let mut internal = PRIVILEGE_KERNEL | (ERROR_NOTIFIER_CTXDMA << 2) | (ERROR_NOTIFIER_NONE << 4);
    if spec.uvm_owned {
        internal |= INTERNAL_FLAGS_UVM_OWNED;
    }
    if m.encode_internal_tsg_id {
        internal |= (m.tsg << INTERNAL_TSG_ID_SHIFT) | INTERNAL_TSG_ID_VALID;
    }
    wr32(out, layout.internal_flags, internal)?;
    put_memdesc(
        out,
        layout.error_notifier_mem,
        m.notifier,
        u64::from(spec.geometry.notifier_size),
        ADDR_SYSMEM,
        MEMORY_CACHED,
    )?;
    wr32(out, layout.process_id, m.process_id)
}

/// Encodes `NVC0B5_ALLOCATION_PARAMETERS` of the copy object: `VERSION_1`,
/// `NV2080_ENGINE_TYPE_COPY(ce)` (`mem_utils_gm107.c:939-940`; `nv_gpu_ops.c:6365-6367`).
pub fn copy_params(out: &mut [u8], ce: u32) -> Result<()> {
    let eng = copy_engine_nv2080_type(ce).ok_or(Error::BadLayout)?;
    let out = out.get_mut(..COPY_PARAMS).ok_or(Error::Truncated)?;
    wr32(out, 0, COPY_PARAMS_VERSION_1)?;
    wr32(out, 4, eng)
}

/// Encodes one `NvNotification` record as `notifyFillNvNotification` writes it
/// (`method_notification.c:158-190`): `timeStamp.nanoseconds[0]` = high 32 bits of `time`,
/// `nanoseconds[1]` = low 32 bits, `info32`, `info16`, `status`. Callers must write the trailing
/// `status` word last with release ordering.
pub fn nv_notification(
    time: u64,
    info32: u32,
    info16: u16,
    status: u16,
) -> [u8; NV_NOTIFICATION_BYTES] {
    let mut n = [0u8; NV_NOTIFICATION_BYTES];
    let _ = wr32(&mut n, 0, (time >> 32) as u32);
    let _ = wr32(&mut n, 4, time as u32);
    let _ = wr32(&mut n, 8, info32);
    let _ = wr16(&mut n, 12, info16);
    let _ = wr16(&mut n, 14, status);
    n
}

/// Computes the channel's work-submit token (`kfifoGenerateWorkSubmitTokenHal_GA100` /
/// `GB202`: `(gb20x << 30) | ((runlist & 0x7f) << 16) | (chid & 0xfff)`) and the notifier record
/// for slot `NOTIFICATION_WORK_SUBMIT_TOKEN` (`kchannelNotifyWorkSubmitToken`,
/// `kernel_channel.c:4300-4315`). Returns `(token, notifier_byte_offset, record)`.
pub fn work_submit_token(
    runlist: u32,
    chid: u32,
    time: u64,
    gb20x: bool,
) -> (u32, u64, [u8; NV_NOTIFICATION_BYTES]) {
    let token = (u32::from(gb20x) << 30) | ((runlist & 0x7f) << 16) | (chid & 0xfff);
    let at = NOTIFICATION_WORK_SUBMIT_TOKEN * NV_NOTIFICATION_BYTES as u64;
    let rec = nv_notification(time, token, 0, WORK_SUBMIT_TOKEN_STATUS);
    (token, at, rec)
}

/// Tracks what GSP-RM may currently hold of the channel: its internal client and its channel
/// object. Each flag is set before the corresponding RPC is sent and cleared only on an explicit
/// RM refusal; a transport error leaves the flag set so backing memory is never freed while
/// GSP-RM may still touch it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Build {
    pub client: bool,
    pub channel: bool,
}

impl Build {
    /// Records that `rpc` is about to be sent to GSP-RM.
    pub fn sending(&mut self, rpc: Rpc) {
        match rpc {
            Rpc::Client => self.client = true,
            Rpc::Channel => self.channel = true,
            _ => {}
        }
    }

    /// Records GSP-RM's reply (`Ok(rm_status)` or `Err(transport_errno)`). Returns `true` iff
    /// the RPC succeeded (`Ok(0)`). An explicit RM refusal (`Ok(st)` with `st != 0`) confirms
    /// that GSP-RM does not hold the refused client or channel.
    pub fn answered(&mut self, rpc: Rpc, answer: core::result::Result<u32, i32>) -> bool {
        match (rpc, answer) {
            (_, Ok(0)) => true,
            (Rpc::Client, Ok(_)) => {
                self.client = false;
                false
            }
            (Rpc::Channel, Ok(_)) => {
                self.channel = false;
                false
            }
            _ => false,
        }
    }

    /// Release decision for a failed build or non-idle teardown, given whether GSP-RM confirmed
    /// freeing the client (`freed`).
    pub const fn release(&self, freed: bool) -> Release {
        release(self.client, self.channel, freed)
    }

    /// Release decision for an idle channel's clean destroy (`kchan::release_idle`).
    pub const fn release_idle(&self, freed: bool) -> Release {
        release_idle(self.client, freed)
    }

    /// Whether GPU teardown must send a free of the channel's internal client before unloading
    /// GSP-RM (`ceutilsDestruct_IMPL`, `ce_utils.c:487-488`).
    pub const fn teardown_free(&self) -> bool {
        self.client
    }

    /// Updates state after a teardown client-free returned `answer`: cleared only on `Ok(0)`.
    pub const fn teardown_freed(self, answer: core::result::Result<u32, i32>) -> Self {
        match answer {
            Ok(0) => Self {
                client: false,
                channel: false,
            },
            _ => self,
        }
    }
}

/// What the kernel side may safely release after a failed build or destroy ([`release`] /
/// [`release_idle`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    /// Free the internal client in GSP-RM first.
    pub free_client: bool,
    /// Release channel buffer, notifier, method buffer, USERD, and VA space page tables.
    pub buffers: bool,
    /// Release ChID, TSG id, and instance block: kept reserved for the session if GSP-RM may
    /// still deliver a late `RC_TRIGGERED` naming this channel.
    pub channel_ids: bool,
}

/// Failure / non-idle release policy (`ceutilsConstruct_IMPL`, `ce_utils.c:399-413`): without a
/// live client, everything goes; with one, nothing goes before GSP-RM confirms the client free;
/// once confirmed, buffers go, while channel IDs and instance block go only if GSP-RM never held
/// the channel.
pub const fn release(client: bool, channel: bool, freed: bool) -> Release {
    if !client {
        return Release {
            free_client: false,
            buffers: true,
            channel_ids: !channel,
        };
    }
    Release {
        free_client: true,
        buffers: freed,
        channel_ids: freed && !channel,
    }
}

/// Clean idle-channel destroy policy (`kchannelFreeHwID_HAL`, `kernel_channel.c:1353`): once all
/// submitted pushes have completed, no RC has named the channel, and GSP-RM confirmed the client
/// free (and queued events were drained), the ChID, TSG id, and instance block may be recycled.
pub const fn release_idle(client: bool, freed: bool) -> Release {
    if !client {
        return Release {
            free_client: false,
            buffers: true,
            channel_ids: true,
        };
    }
    Release {
        free_client: true,
        buffers: freed,
        channel_ids: freed,
    }
}

/// Coalesces consecutive 4 KiB pages whose DMA addresses are contiguous into `(va, pa, bytes)`
/// mapping runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageRuns {
    va: u64,
    pa: u64,
    bytes: u64,
}

impl PageRuns {
    pub const fn new(va: u64) -> Self {
        Self {
            va,
            pa: 0,
            bytes: 0,
        }
    }

    /// Feeds the next 4 KiB page's DMA address. Returns the preceding run if this page starts a
    /// new non-contiguous run.
    pub fn push(&mut self, dma: u64) -> Option<(u64, u64, u64)> {
        if self.bytes != 0 && self.pa.wrapping_add(self.bytes) == dma {
            self.bytes = self.bytes.wrapping_add(0x1000);
            return None;
        }
        let done = self.finish();
        self.pa = dma;
        self.bytes = 0x1000;
        done
    }

    /// Emits the final pending run and advances the cursor past it.
    pub fn finish(&mut self) -> Option<(u64, u64, u64)> {
        if self.bytes == 0 {
            return None;
        }
        let run = (self.va, self.pa, self.bytes);
        self.va = self.va.wrapping_add(self.bytes);
        self.bytes = 0;
        Some(run)
    }
}

#[cfg(test)]
#[path = "kchan_tests.rs"]
mod tests;
