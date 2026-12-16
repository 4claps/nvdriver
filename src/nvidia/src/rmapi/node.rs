//! The control node and the per-GPU device nodes: every escape with a body, on buffers the
//! OS adapter has copied.
//!
//! The adapter's sequence per ioctl is: copy the escape block in; [`ControlNode::prepare`];
//! copy the parameter block in if asked; [`ControlNode::execute`]; perform the user writes;
//! copy the parameter block and the escape block back. Like `nvidia_ioctl`, the ioctl result
//! is `-EINVAL` when the dispatcher refuses the request and 0 otherwise, with the NV status
//! inside the escape block; the block is copied back in both cases.
use crate::gpu_nice::GpuNiceTable;
use crate::inventory;
use crate::mmu::ramin::Aperture;
use crate::resources;
use crate::rmapi::cache::{self, ControlCache, SYSTEM_INSTANCE};
use crate::rmapi::channel::{self, Engine, NoEngine};
use crate::rmapi::client::{self, AttachedGpu, ProbedGpu, SystemView, UserWrites};
use crate::rmapi::control_table::ControlMethod;
use crate::rmapi::escape::{self, Route};
use crate::rmapi::event;
use crate::rmapi::gpu::{Bound, CeState, DmaMapRecord, GpuClasses, Kind};
use crate::rmapi::memory::{self, Backing, MappingContext, NoOs, OsDescPin, OsMemory};
use crate::rmapi::providers::class_db::{self, DisplayFuse};
use crate::rmapi::providers::kernel_ce::{self, CeMapping};
use crate::rmapi::r620_translate;
use crate::rmapi::rusd;
use crate::rmapi::server::{self, Alloc, Caller, Control, ControlPlan, NoObjects, Server};
use crate::rmapi::slab::{DefaultAlloc, RmAlloc, Slab};
use crate::rmapi::status;
use crate::rmapi::system::{self, GpuTable, EINVAL, ENOMEM};
use nv_rs_abi::NvStatus;

#[derive(Debug, PartialEq, Eq)]
#[must_use = "release the MAP pin or transfer it to pending cleanup"]
pub struct MemMapperMapPin {
    slot: usize,
    phys_size: u64,
}

/// Result for an escape that the dispatcher accepts but that has no body in this slice.
pub const EOPNOTSUPP: i32 = -95;
/// Largest parameter block the adapter is asked to copy. Every command with a table entry
/// needs its exact size (e.g., `0x2080a0a4` `PERF_VPSTATES_GET_INFO` is 67,396 bytes, and
/// `0x00fe0101` `NV00FE_CTRL_CMD_SUBMIT_OPERATIONS` is 229,392 bytes); the bound only limits
/// commands that have none, where the original would allocate what the caller asked for.
pub const MAX_PARAMS: usize = 0x4_0000;

/// BAR0 registers the kernel adapter reads, read-only, at the first open of a GV100's
/// device node, in this order: the two words of the original's attach-time display fuse
/// query (`class_db::REGISTERS`), the PCE-LCE words of the copy-engine class update
/// (`kernel_ce::REGISTERS`), the nine GV100 GPC/TPC floorsweeping registers
/// (`0x22430`, `0x22434`, `0x21c1c`, `0x21c38..=0x21c4c`), the FBPA ECC control register
/// (`0x9a050c`), the six GV100 NVLink DLPL `NV_PNVL_LINK_STATE` registers
/// (`0xa10000 + 0x8000 * i`, `i = 0..6`), and the thermal sensor `NV_THERM_I2CS_SENSOR_00`
/// (`0x20400`), and the 11 pre-GSP FB/L2/bus-width geometry registers
/// (`FbGeometry::REGISTERS`).
/// The adapter reads them through [`ControlNode::gpu_attach_register`], which puts the
/// chip's temperature sensor in place of `0x20400` ([`ATTACH_TEMPERATURE`]).
pub const ATTACH_REGISTERS: [u32; 41] = [
    class_db::REGISTERS[0],
    class_db::REGISTERS[1],
    kernel_ce::REGISTERS[0],
    kernel_ce::REGISTERS[1],
    kernel_ce::REGISTERS[2],
    kernel_ce::REGISTERS[3],
    kernel_ce::REGISTERS[4],
    kernel_ce::REGISTERS[5],
    kernel_ce::REGISTERS[6],
    kernel_ce::REGISTERS[7],
    kernel_ce::REGISTERS[8],
    kernel_ce::REGISTERS[9],
    kernel_ce::REGISTERS[10],
    0x22430,
    0x22434,
    0x21c1c,
    0x21c38,
    0x21c3c,
    0x21c40,
    0x21c44,
    0x21c48,
    0x21c4c,
    0x9a_050c,
    0xa1_0000,
    0xa1_8000,
    0xa2_0000,
    0xa2_8000,
    0xa3_0000,
    0xa3_8000,
    0x2_0400,
    super::gpu::FbGeometry::REGISTERS[0],
    super::gpu::FbGeometry::REGISTERS[1],
    super::gpu::FbGeometry::REGISTERS[2],
    super::gpu::FbGeometry::REGISTERS[3],
    super::gpu::FbGeometry::REGISTERS[4],
    super::gpu::FbGeometry::REGISTERS[5],
    super::gpu::FbGeometry::REGISTERS[6],
    super::gpu::FbGeometry::REGISTERS[7],
    super::gpu::FbGeometry::REGISTERS[8],
    super::gpu::FbGeometry::REGISTERS[9],
    super::gpu::FbGeometry::REGISTERS[10],
];

/// The temperature sensor's index in [`ATTACH_REGISTERS`]. Each chip reads one register
/// there, the sensor stock reads for it (`thermal_power::temperature_register`).
pub const ATTACH_TEMPERATURE: usize = 29;

/// Whether a failed read of attach register `index` leaves the snapshot publishable, the
/// word being passed on as all ones (no reading): only the temperature, which no other attach
/// fact uses. A failed read of any other register publishes nothing.
pub const fn attach_register_optional(index: usize) -> bool {
    index == ATTACH_TEMPERATURE
}

/// One ioctl: who issued it, the escape number and the kind of node it arrived on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub caller: Caller,
    pub escape: u32,
    pub control_node: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The request is complete; return this value after copying the escape block back.
    Finish(i32),
    /// Copy `len` bytes at user address `address` (nothing when `len` is 0), then execute.
    Copy { address: u64, len: usize },
}

/// What `NV_ESC_REGISTER_FD` needs to know about a file of one of the nodes
/// (`nv_file_private_t` +0x58 and +0x68 in the original).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileRole {
    /// A control file has been registered on this file.
    pub registered: bool,
    /// The file is the target of an fd-carrying control (type 1 of +0x68). No such control
    /// has a body yet, so the adapter always passes false.
    pub referenced: bool,
}

/// `NV_ESC_REGISTER_FD` (4 bytes: a descriptor of a control file), the 0xc9 branch of
/// `_nv000800rm`. `target` is the control file the descriptor names, `None` when it names
/// anything else; `same_file` says that it is the calling file itself. On OK the adapter
/// records the association and keeps a reference to the control file until release.
pub fn register_fd(caller: &FileRole, target: Option<&FileRole>, same_file: bool) -> NvStatus {
    if caller.registered {
        return status::INVALID_STATE;
    }
    match target {
        Some(target) if !same_file && !target.registered => {
            if caller.referenced {
                status::IN_USE
            } else {
                status::OK
            }
        }
        _ => status::INVALID_ARGUMENT,
    }
}

/// The client controls see no GPU through this view; it stands in where the request is
/// for a GPU-bound object and the server reads no system state.
struct NoSystem;
impl SystemView for NoSystem {
    fn probed(&self, _: usize) -> Option<ProbedGpu> {
        None
    }
    fn attached(&self, _: usize) -> Option<AttachedGpu> {
        None
    }
    fn imex_channel_count(&self) -> u32 {
        0
    }
}

const CMD_OS_UNIX_EXPORT_OBJECT_TO_FD: u32 = 0x0000_3d05;
const CMD_OS_UNIX_IMPORT_OBJECT_FROM_FD: u32 = 0x0000_3d06;
const CMD_OS_UNIX_GET_EXPORT_OBJECT_INFO: u32 = 0x0000_3d08;
const CMD_OS_UNIX_CREATE_EXPORT_OBJECT_FD: u32 = 0x0000_3d0a;
const CMD_OS_UNIX_EXPORT_OBJECTS_TO_FD: u32 = 0x0000_3d0b;
const CMD_OS_UNIX_IMPORT_OBJECTS_FROM_FD: u32 = 0x0000_3d0c;

#[derive(Clone, Copy)]
struct ExportFd {
    owner: u64,
    device_instance: u32,
    gpu_instance_id: u32,
    max_objects: u16,
    metadata: [u8; 64],
}

#[derive(Clone, Copy)]
struct ExportedObject {
    fd_owner: u64,
    index: u16,
    class: u32,
    internal_class: u32,
    high_priority: bool,
    entry: crate::rmapi::gpu::Entry,
    mem: Option<memory::Object>,
    /// The export's own reference to an RUSD object (`rusd::Table::add_export_ref`).
    rusd_ref: Option<(u32, u32)>,
}

/// One GPU a `/dev/nvidiactl` file attached (`NV_ESC_ATTACH_GPUS_TO_FD`), by GPU ID (not by instance, which a later
/// GPU can reuse); `gpu_id` 0 marks the file as attached (the call is accepted once per file, even with no GPU). Each
/// attached GPU counts as held by an external kernel client until the file is closed (`nvidia_dev_get` ->
/// `rm_set_external_kernel_client_count`), which `gpuIsInUse` reports.
#[derive(Clone, Copy)]
struct AttachedFd {
    owner: u64,
    gpu_id: u32,
}

impl AttachedFd {
    fn has(&self, gpu_id: u32) -> bool {
        gpu_id != 0 && self.gpu_id == gpu_id
    }
}

struct ExportFdTable<A: RmAlloc = DefaultAlloc> {
    attached_owners: Slab<AttachedFd, 0, A>,
    fds: Slab<ExportFd, 0, A>,
    slots: Slab<ExportedObject, 0, A>,
}

impl<A: RmAlloc> ExportFdTable<A> {
    const fn new() -> Self {
        Self {
            attached_owners: Slab::new(),
            fds: Slab::new(),
            slots: Slab::new(),
        }
    }

    fn find_fd(&self, owner: u64) -> Option<usize> {
        self.fds
            .iter()
            .position(|e| e.is_some_and(|f| f.owner == owner))
    }

    fn find_slot(&self, fd_owner: u64, index: u16) -> Option<usize> {
        self.slots.iter().position(|e| {
            e.as_ref()
                .is_some_and(|s| s.fd_owner == fd_owner && s.index == index)
        })
    }

    /// The file `owner` is closed: its attachments and its export state go.
    fn purge_owner(&mut self, owner: u64) {
        for slot in self.attached_owners.iter_mut() {
            if slot.is_some_and(|a| a.owner == owner) {
                *slot = None;
            }
        }
        self.purge_exports(owner);
    }

    /// The export state of `owner` (its `ExportFd` and export slots), not its attached GPUs.
    fn purge_exports(&mut self, owner: u64) {
        for fd in self.fds.iter_mut() {
            if fd.is_some_and(|f| f.owner == owner) {
                *fd = None;
            }
        }
        for obj in self.slots.iter_mut() {
            if obj.as_ref().is_some_and(|s| s.fd_owner == owner) {
                *obj = None;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct NegotiatedVersion {
    owner: u64,
    pid: u32,
    len: u8,
    hinted: bool,
    version: [u8; 64],
}

struct DmaMapExecPlan {
    client: u32,
    dma: u32,
    handle: u32,
    mem_h: u32,
    gpu: u32,
    phys_gpu: u32,
    space_pdb: u64,
    space_id: u64,
    va_aligned: u64,
    out_va: u64,
    mem_off_aligned: u64,
    map_len: u64,
    map_len_aligned: u64,
    size: u64,
    flags: u32,
    kind_override: u32,
    virt_kind: u8,
    turing_plus: bool,
    dma_sparse: bool,
    mem: memory::Object,
    dma_va_slot: Option<(usize, Option<memory::DmaMapping>)>,
}

pub struct ControlNode<const C: usize, const R: usize, A: RmAlloc = DefaultAlloc> {
    pub server: Server<C, R, A>,
    pub gpus: GpuTable,
    /// State of the GPU-bound objects (every one of them is a resource of `server`).
    pub classes: GpuClasses<R, A>,
    /// The control cache (`rmapi::cache`).
    pub cache: ControlCache,
    /// `numa_memblock_size` of the control device (`NV_ESC_SYS_PARAMS`).
    memblock_size: u64,
    /// POSIX FD export/import state (`NV_ESC_ATTACH_GPUS_TO_FD`, `0x3d05..0x3d0c`).
    exports: ExportFdTable<A>,
    /// Per-file (`owner`) negotiated driver version from `NV_ESC_CHECK_VERSION_STR` (`0xd2`).
    negotiated_versions: Slab<NegotiatedVersion, 0, A>,
    /// Optional isolated policy store for unit tests.
    #[cfg(test)]
    test_version_store: Option<client::VersionStore>,
    /// Per-PID / per-TSG GPU nice & desktop priority state.
    pub gpu_nice: GpuNiceTable,
    /// Deferred GA10x DMA-map record waiting for `post_map_memory_dma` confirmation.
    pending_post_dma_record: Option<crate::rmapi::gpu::DmaMapRecord>,
    /// Saved transactional VA-table slot for `pending_post_dma_record`.
    pending_post_dma_va_slot: Option<(usize, Option<memory::DmaMapping>)>,
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// The handle an `NVOS32_PARAMETERS` block (`NV_ESC_RM_VID_HEAP_CONTROL`) frees: FREE (3) with
/// FREE_HANDLE_PROVIDED names `hMemory` (+0x2c), HW_FREE (20) names `hResourceHandle` (+0x28).
/// Stock (`rmapi_deprecated_vidheapctrl.c` `_nvos32FunctionFree`, `_nvos32FunctionHwFree`)
/// frees it with RmFree, like NV_ESC_RM_FREE; the GA10x route runs its free hooks on it.
pub fn vid_heap_free_handle(top: &[u8]) -> Option<u32> {
    if top.len() < 0xb8 {
        return None;
    }
    match word(top, 0x08) {
        3 if word(top, 0x30) & 1 != 0 => Some(word(top, 0x2c)),
        20 => Some(word(top, 0x28)),
        _ => None,
    }
}
fn quad(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn set_word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn set_quad(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn parse_version_major(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut major = 0u32;
    let mut digits = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'.' {
            break;
        }
        if !b.is_ascii_digit() {
            return None;
        }
        major = major.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
        digits += 1;
        i += 1;
    }
    (digits > 0).then_some(major)
}

/// Offset of the NV status in the escape block, by escape and block size.
pub fn status_offset(escape: u32, size: usize) -> Option<usize> {
    match (escape, size) {
        (escape::RM_ALLOC_MEMORY, 0x38) => Some(40),
        (escape::RM_ALLOC_OBJECT, 0x14) => Some(0x10),
        (escape::RM_FREE, 0x10) => Some(12),
        (escape::RM_CONTROL, 0x20) => Some(28),
        (escape::RM_ALLOC, 0x20) => Some(28),
        (escape::RM_ALLOC, 0x30) => Some(40),
        (escape::RM_CONFIG_GET, 0x14) => Some(0x10),
        (escape::RM_CONFIG_SET, 0x18) => Some(0x14),
        (escape::RM_DUP_OBJECT, 0x1c) => Some(24),
        (escape::RM_SHARE, 0x18) => Some(20),
        (escape::RM_CONFIG_GET_EX, 0x20) => Some(0x18),
        (escape::RM_CONFIG_SET_EX, 0x20) => Some(0x18),
        (escape::RM_I2C_ACCESS, 0x20) => Some(0x18),
        (escape::RM_IDLE_CHANNELS, 0x38) => Some(0x30),
        (escape::RM_VID_HEAP_CONTROL, 0xb8) => Some(0x14),
        (escape::RM_ACCESS_REGISTRY, 0x48) => Some(0x40),
        (escape::RM_MAP_MEMORY, 0x38) => Some(40),
        (escape::RM_UNMAP_MEMORY, 0x20) => Some(24),
        (escape::RM_GET_EVENT_DATA, 0x10) => Some(0x0c),
        (escape::RM_ALLOC_CONTEXT_DMA2, 0x38) => Some(0x30),
        (0x57, 0x40) => Some(0x38),
        (0x58, 0x30) => Some(0x28),
        (escape::RM_BIND_CONTEXT_DMA, 0x10) => Some(0x0c),
        (escape::RM_UPDATE_DEVICE_MAPPING_INFO, 0x28) => Some(32),
        (escape::LOCKLESS_DIAGNOSTIC, 0x3c34) => Some(0x04),
        (escape::STATUS_CODE, 0xc) => Some(8),
        _ => None,
    }
}

/// The nested user buffers of a control: `len` bytes to copy in from `input` before the
/// request runs and to copy out to `output` after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nested {
    pub input: u64,
    pub output: u64,
    pub len: usize,
}

/// Most channel handles one 0x80170d request may carry (the original bounds the nested
/// copy by its parameter-size limit; the bound here only limits the adapter's buffer).
pub const CHANNEL_LIST_MAX: u32 = 0x1000;

fn control_request(top: &[u8]) -> Control {
    Control {
        client: word(top, 0),
        object: word(top, 4),
        cmd: word(top, 8),
        flags: word(top, 12),
        params_size: word(top, 24),
        pointer_nonnull: quad(top, 16) != 0,
    }
}

/// Extract the ABI major from the bytes of a successful build-version reply.
pub fn build_version_reply_major(cmd: u32, params: &[u8], writes: &UserWrites) -> Option<u32> {
    let version = match cmd {
        client::CMD_BUILD_VERSION if writes.count != 0 => writes.text(0),
        client::CMD_BUILD_VERSION_V2 => params.get(..256)?,
        _ => return None,
    };
    let end = version.iter().position(|&byte| byte == 0)?;
    parse_version_major(&version[..end])
}

impl<const C: usize, const R: usize, A: RmAlloc> Default for ControlNode<C, R, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const C: usize, const R: usize, A: RmAlloc> ControlNode<C, R, A> {
    pub const fn new() -> Self {
        Self {
            server: Server::new(),
            gpus: GpuTable::new(),
            classes: GpuClasses::new(),
            cache: ControlCache::new(),
            memblock_size: 0,
            exports: ExportFdTable::new(),
            negotiated_versions: Slab::new(),
            #[cfg(test)]
            test_version_store: None,
            gpu_nice: GpuNiceTable::new(),
            pending_post_dma_record: None,
            pending_post_dma_va_slot: None,
        }
    }

    /// Resolves the target `gpu_id` for a GPU-scoped RM escape (`0x29`/`0x2a`/`0x2b`/`0x34`/`0x57`)
    /// so mixed Pre-GSP (e.g. GV100) + GSP-RM (e.g. Blackwell) hosts only forward escapes
    /// belonging to a GPU with an active GSP-RM session (#127).
    pub fn escape_target_gpu_id(&self, escape: u32, top: &[u8], params: &[u8]) -> Option<u32> {
        if top.len() < 12 {
            return None;
        }
        let client = word(top, 0);
        let known_gpu = |gid: u32| (gid != 0).then_some(gid);
        match escape {
            // NV_ESC_RM_ALLOC (0x2b): [0]=hRoot, [4]=hParent, [8]=hObjectNew, [12]=hClass.
            0x2b if top.len() >= 16 => {
                let parent = word(top, 4);
                let class = word(top, 12);
                if class == 0x80 && params.len() >= 4 {
                    let instance = word(params, 0);
                    return self
                        .gpus
                        .gpu_id_of_instance(instance)
                        .or_else(|| self.gpus.gpu_id_of_minor(instance));
                }
                self.classes
                    .find(client, parent)
                    .and_then(|e| known_gpu(e.gpu_id))
            }
            // NV_ESC_RM_FREE (0x29): [0]=hRoot, [4]=hParent, [8]=hObjectOld.
            0x29 => {
                let obj = word(top, 8);
                let parent = word(top, 4);
                self.classes
                    .find(client, obj)
                    .or_else(|| self.classes.find(client, parent))
                    .and_then(|e| known_gpu(e.gpu_id))
            }
            // NV_ESC_RM_CONTROL (0x2a): [0]=hClient, [4]=hObject.
            0x2a => {
                let obj = word(top, 4);
                self.classes
                    .find(client, obj)
                    .and_then(|e| known_gpu(e.gpu_id))
            }
            // NV_ESC_RM_DUP_OBJECT (0x34): [0]=hClient, [4]=hParent, [12]=hClientSrc, [16]=hObjectSrc.
            0x34 if top.len() >= 20 => {
                let parent = word(top, 4);
                let src_client = word(top, 12);
                let src_obj = word(top, 16);
                // Keep non-copyable host-side SMC sessions (`0xc639`/`0xc640`) on the host
                // path so both userspace and kernel-client `RM_DUP_OBJECT` apply
                // `Server::validate_dup` (`NV_ERR_INVALID_ARGUMENT`) rather than GSP forwarding.
                if self.server.is_non_copyable_resource(src_client, src_obj) {
                    return None;
                }
                self.classes
                    .find(client, parent)
                    .or_else(|| self.classes.find(src_client, src_obj))
                    .and_then(|e| known_gpu(e.gpu_id))
            }
            // NV_ESC_RM_MAP_MEMORY_DMA (0x57) / UNMAP_MEMORY_DMA (0x58) / IDLE_CHANNELS (0x41):
            // [0]=hClient, [4]=hDevice.
            0x41 | 0x57 | 0x58 => {
                let dev = word(top, 4);
                self.classes
                    .find(client, dev)
                    .and_then(|e| known_gpu(e.gpu_id))
            }
            _ => None,
        }
    }

    /// Whether an escape that `escape_target_gpu_id` routes to a GSP-RM session may be
    /// forwarded for `caller`. The forwarding path sends the caller's handles to GSP-RM
    /// as-is and skips `execute_full`, so the client checks that `execute_full` makes come
    /// first: the caller must own `hClient` (word 0), and for `NV_ESC_RM_DUP_OBJECT` the
    /// source client must pass the share policy of `Server::dup_resource`. A refused escape
    /// goes through `execute_full`, which returns the status for it.
    pub fn gsp_forward_allowed(&self, caller: &Caller, escape: u32, top: &[u8]) -> bool {
        if top.len() < 4 || !self.server.client_owned_by(word(top, 0), caller) {
            return false;
        }
        match escape {
            0x2a => !(top.len() >= 12 && server::gsp_forwarder_keeps_host_side(word(top, 8))),
            0x34 => {
                top.len() >= 20
                    && self
                        .server
                        .may_dup_from(caller, word(top, 12), word(top, 16))
            }
            _ => true,
        }
    }

    /// The UVM bridge for stock `nvidia-uvm.ko` names an RM object by handle only: stock passes no control file
    /// (its "Bug 1624521" TODO). The object gets the RM dup share policy of `Server::may_share` with no control
    /// file, and it must be on the UVM device's GPU `gpu_id` (0: not known) as `nvGpuOpsDupAddressSpace` and
    /// `nvGpuOpsVerifyChannel` require (`OTHER_DEVICE_FOUND`).
    #[inline(never)]
    pub fn uvm_bridge_may_use(
        &self,
        caller: &Caller,
        client: u32,
        handle: u32,
        gpu_id: u32,
    ) -> NvStatus {
        if let Err(st) = self.server.may_share(caller, client, handle) {
            return st;
        }
        self.uvm_bridge_on_gpu(client, handle, gpu_id)
    }

    fn uvm_bridge_on_gpu(&self, client: u32, handle: u32, gpu_id: u32) -> NvStatus {
        match self.classes.find(client, handle) {
            Some(entry) if gpu_id == 0 || entry.gpu_id == gpu_id => status::OK,
            Some(_) => crate::uvm::status::OTHER_DEVICE_FOUND,
            None => status::OBJECT_NOT_FOUND,
        }
    }

    /// `uvm_bridge_may_use` at dup time, and the identity the bridge stores with the handle: the caller and
    /// the creator pid of `client`.
    #[inline(never)]
    pub fn uvm_bridge_owner(
        &self,
        caller: &Caller,
        client: u32,
        handle: u32,
        gpu_id: u32,
    ) -> Result<crate::uvm::interface_dispatch::BridgeOwner, NvStatus> {
        let st = self.uvm_bridge_may_use(caller, client, handle, gpu_id);
        if st != status::OK {
            return Err(st);
        }
        Ok(crate::uvm::interface_dispatch::BridgeOwner {
            pid: caller.pid,
            admin: caller.admin,
            client_pid: self.server.client_pid(client).unwrap_or(0),
            object_id: self
                .server
                .resource_instance_id(client, handle)
                .unwrap_or(0),
        })
    }

    /// The re-check at each later use of a stored bridge handle. The client may have been freed and
    /// its handles re-created by another user, so the client must still have the dup-time creator pid, and
    /// the dup-time caller must still pass `uvm_bridge_may_use`.
    #[inline(never)]
    pub fn uvm_bridge_recheck(
        &self,
        owner: crate::uvm::interface_dispatch::BridgeOwner,
        client: u32,
        handle: u32,
        gpu_id: u32,
    ) -> NvStatus {
        if self.server.client_pid(client) != Some(owner.client_pid) {
            return status::OBJECT_NOT_FOUND;
        }
        if owner.object_id != 0
            && self.server.resource_instance_id(client, handle) != Some(owner.object_id)
        {
            return status::OBJECT_NOT_FOUND;
        }
        let caller = Caller {
            owner: u64::MAX,
            pid: owner.pid,
            admin: owner.admin,
            gpu_access: 0,
            pinned: false,
        };
        self.uvm_bridge_may_use(&caller, client, handle, gpu_id)
    }

    /// Teardown (unset page directory, stop channel): the stored handle must still name the same
    /// object (dup-time creator pid of the client, object on `gpu_id`). The share policy is not checked: a
    /// revoked share must not stop UVM from undoing what it did to that object.
    #[inline(never)]
    pub fn uvm_bridge_same_object(
        &self,
        owner: crate::uvm::interface_dispatch::BridgeOwner,
        client: u32,
        handle: u32,
        gpu_id: u32,
    ) -> NvStatus {
        if self.server.client_pid(client) != Some(owner.client_pid) {
            return status::OBJECT_NOT_FOUND;
        }
        if owner.object_id != 0
            && self.server.resource_instance_id(client, handle) != Some(owner.object_id)
        {
            return status::OBJECT_NOT_FOUND;
        }
        self.uvm_bridge_on_gpu(client, handle, gpu_id)
    }

    /// The driver's active version store: the isolated one of a unit test, else the global one.
    #[inline]
    fn version_store(&self) -> &client::VersionStore {
        #[cfg(test)]
        if let Some(ref store) = self.test_version_store {
            return store;
        }
        client::global_version_store()
    }

    /// Configures an isolated [`client::VersionStore`] on this node for unit tests.
    #[cfg(test)]
    pub fn configure_version_for_test(&mut self, strict: bool, auto_mode: bool, fallback: &[u8]) {
        let store = client::VersionStore::new();
        store.set_strict_check(strict);
        store.set_auto_mode(auto_mode);
        store.set_override(fallback);
        self.test_version_store = Some(store);
    }

    #[cfg(test)]
    pub fn active_version_for_test(&self, out: &mut [u8; 64]) -> usize {
        self.version_store().copy_version(out)
    }

    fn copy_negotiated_version(&self, owner: u64, out: &mut [u8; 64]) -> usize {
        for entry in self.negotiated_versions.iter().flatten() {
            if entry.owner == owner {
                let len = usize::from(entry.len).min(63);
                let mut i = 0usize;
                while i < len {
                    out[i] = core::hint::black_box(entry.version[i]);
                    i += 1;
                }
                out[len] = 0;
                return len;
            }
        }
        0
    }

    /// Use the process's delivered build-version reply if its open control files have no
    /// explicit negotiation or caller hint. Explicit `0xd2` records take precedence over
    /// inferred hints; conflicting explicit records leave the ABI ambiguous.
    #[inline(never)]
    pub fn negotiated_major_for_pid(&self, pid: u32, build_major: Option<u32>) -> Option<u32> {
        if pid == 0 {
            return None;
        }
        let mut explicit: Option<u32> = None;
        let mut explicit_conflict = false;
        let mut hinted: Option<u32> = None;
        let mut hinted_conflict = false;
        for entry in self.negotiated_versions.iter().flatten() {
            if entry.pid == pid {
                let len = usize::from(entry.len).min(63);
                let Some(major) = parse_version_major(&entry.version[..len]) else {
                    continue;
                };
                if entry.hinted {
                    match hinted {
                        None => hinted = Some(major),
                        Some(prev) if prev == major => {}
                        Some(_) => hinted_conflict = true,
                    }
                } else {
                    match explicit {
                        None => explicit = Some(major),
                        Some(prev) if prev == major => {}
                        Some(_) => explicit_conflict = true,
                    }
                }
            }
        }
        if explicit.is_some() {
            return (!explicit_conflict).then_some(explicit).flatten();
        }
        if hinted.is_some() {
            return (!hinted_conflict).then_some(hinted).flatten();
        }
        build_major
    }

    #[inline(never)]
    fn set_negotiated_version_in(
        slots: &mut Slab<NegotiatedVersion, 0, A>,
        owner: u64,
        pid: u32,
        version: &[u8],
        hinted: bool,
    ) -> bool {
        let len = version.len().min(63);
        if len == 0 {
            return false;
        }
        for entry in slots.iter_mut().flatten() {
            if entry.owner == owner {
                if pid != 0 {
                    entry.pid = pid;
                }
                entry.len = len as u8;
                entry.hinted = hinted;
                let mut i = 0usize;
                while i < len {
                    entry.version[i] = core::hint::black_box(version[i]);
                    i += 1;
                }
                entry.version[len] = 0;
                return true;
            }
        }
        if let Some(slot) = slots.ensure_slot() {
            let mut entry = NegotiatedVersion {
                owner,
                pid,
                len: len as u8,
                hinted,
                version: [0; 64],
            };
            let mut i = 0usize;
            while i < len {
                entry.version[i] = core::hint::black_box(version[i]);
                i += 1;
            }
            *slot = Some(entry);
            true
        } else {
            false
        }
    }

    /// The major version the userspace behind `owner` speaks: what that file named in
    /// `NV_ESC_CHECK_VERSION_STR` (`0xd2`), else the driver's active version (the `driver_version`
    /// module parameter, which is what an unnegotiated file is served). Struct layouts that changed
    /// with R620 (the controls `server::r620_resized_control` lists, `NV_CHANNEL_ALLOC_PARAMS`) are
    /// selected by it, since the parameter sizes in [`resources`] and the control table are R580's.
    pub fn negotiated_major(&self, owner: u64) -> Option<u32> {
        let mut buf = [0u8; 64];
        let mut len = self.copy_negotiated_version(owner, &mut buf);
        if len == 0 {
            len = self.version_store().copy_version(&mut buf);
        }
        parse_version_major(&buf[..len])
    }

    /// `true` when the issuing file explicitly negotiated R620 or later (`620.x`, `630.x`, ...),
    /// the first release line whose `NV_CHANNEL_ALLOC_PARAMS` carries `hHandleVASpace`.
    ///
    /// Inspects `file_owner` (the physical issuing fd) first so a registered control file that
    /// negotiated R580 does not inherit a different version from `caller_owner`. When `file_owner`
    /// never negotiated (e.g. a device node fd `/dev/nvidia0` registered via `NV_ESC_REGISTER_FD`
    /// to a control fd, which cannot run `0xd2` itself), falls back to `caller_owner`'s explicit
    /// negotiation. Never falls back to the driver's advertised version, so an unnegotiated legacy
    /// caller keeps the 368-byte R580 layout even on a host advertising R620.
    pub fn userspace_from_r620_for_caller(
        &self,
        file_owner: u64,
        caller_owner: u64,
        pid: u32,
        build_major: Option<u32>,
    ) -> bool {
        let mut buf = [0u8; 64];
        let mut len = self.copy_negotiated_version(file_owner, &mut buf);
        if len == 0 && file_owner != caller_owner {
            len = self.copy_negotiated_version(caller_owner, &mut buf);
        }
        if len > 0 {
            return parse_version_major(&buf[..len]).is_some_and(|major| major >= 620);
        }
        pid != 0
            && self
                .negotiated_major_for_pid(pid, build_major)
                .is_some_and(|major| major >= 620)
    }

    pub fn userspace_from_r620_for(&self, file_owner: u64, caller_owner: u64) -> bool {
        self.userspace_from_r620_for_caller(file_owner, caller_owner, 0, None)
    }

    /// `true` when this file explicitly negotiated R620 or later (`620.x`, `630.x`, ...).
    pub fn userspace_from_r620(&self, owner: u64) -> bool {
        self.userspace_from_r620_for(owner, owner)
    }

    /// `true` when the `NV_ESC_RM_ALLOC` in `top` names a parent on a GPU whose objects GSP-RM builds,
    /// the only case where the kernel route sees a channel's parameters itself.
    fn alloc_parent_is_gsp(&self, top: &[u8]) -> bool {
        self.classes
            .find(word(top, 0), word(top, 4))
            .and_then(|entry| self.gpus.facts(entry.gpu_id))
            .is_some_and(|facts| facts.uses_gsp_rm())
    }

    /// Executes `NV_ESC_CHECK_VERSION_STR` (`0xd2`) for file `owner` belonging to `pid`.
    pub fn check_version_str_for_pid(&mut self, owner: u64, pid: u32, bytes: &mut [u8]) -> i32 {
        let mut cur_buf = [0u8; 64];
        let cur_len = self.copy_negotiated_version(owner, &mut cur_buf);
        let cur_slice = (cur_len > 0).then_some(&cur_buf[..cur_len]);
        #[cfg(test)]
        let store = self
            .test_version_store
            .as_ref()
            .unwrap_or_else(|| client::global_version_store());
        #[cfg(not(test))]
        let store = client::global_version_store();
        let slots = &mut self.negotiated_versions;
        store.perform_version_check(bytes, cur_slice, |negotiated| {
            Self::set_negotiated_version_in(slots, owner, pid, negotiated, false)
        })
    }

    /// Executes `NV_ESC_CHECK_VERSION_STR` (`0xd2`) for file `owner`.
    pub fn check_version_str(&mut self, owner: u64, bytes: &mut [u8]) -> i32 {
        self.check_version_str_for_pid(owner, 0, bytes)
    }

    /// Records the calling process's own library build version (for example from a
    /// mapped `libcuda.so.<ver>`) on `file_owner` when `driver_version=auto` and
    /// `strict_version_check=0`, provided `file_owner` has not already negotiated a
    /// version explicitly via `NV_ESC_CHECK_VERSION_STR` (`0xd2`).
    ///
    /// Returns `0` when the hint is recorded or safely ignored (non-auto, strict,
    /// unsupported version, or `file_owner` already has a record), and `-12`
    /// (`-ENOMEM`) when an eligible hint cannot be stored.
    ///
    /// Per-file only: never mutates the global driver version, so mixed-release
    /// non-negotiating clients (e.g. R580 and R620 `libcuda`) each receive a
    /// `0x101`/`0x13e` build-version reply and per-PID layout matching their own
    /// build without affecting any other process (#1592, keeping #1581 fixed).
    #[inline(never)]
    pub fn hint_caller_build_version(&mut self, file_owner: u64, pid: u32, version: &[u8]) -> i32 {
        if file_owner == 0 || version.is_empty() || version.len() > 63 {
            return 0;
        }
        let store = self.version_store();
        if !store.is_auto_mode() || store.is_strict_check() {
            return 0;
        }
        if !client::driver_version_major_supported(version) {
            return 0;
        }
        let mut cur_buf = [0u8; 64];
        if self.copy_negotiated_version(file_owner, &mut cur_buf) != 0 {
            return 0;
        }
        if Self::set_negotiated_version_in(
            &mut self.negotiated_versions,
            file_owner,
            pid,
            version,
            true,
        ) {
            0
        } else {
            -12 // ENOMEM
        }
    }

    /// The cache key of a request the cache may answer or keep: the command is cacheable
    /// in the current mode and the request passed what `_nv015942rm` checks before the
    /// lookup (not a NULL command, `flags & 3` clear, an existing client, the table's size
    /// and a pointer). The client need not belong to the calling file: the original answers from the
    /// cache before any ownership check (oracle case `gpu-control-cache`). `None` in the key means the
    /// object has no GPU attribute.
    fn cache_request(&self, request: &Control) -> Option<(&'static ControlMethod, Option<u8>)> {
        if request.cmd & 0x3fff == 0
            || request.flags & 3 != 0
            || request.cmd == client::CMD_BUILD_VERSION
            || self.server.client_owner(request.client).is_none()
        {
            return None;
        }
        let method = server::control_info(request.cmd)?;
        if !cache::cacheable(method, self.cache.mode)
            || request.params_size != method.param_size
            || !request.pointer_nonnull
        {
            return None;
        }
        let key = if request.cmd >> 16 == 0 {
            Some(SYSTEM_INSTANCE)
        } else {
            self.classes.cache_instance(request.client, request.object)
        };
        Some((method, key))
    }

    /// What has to be copied before [`Self::execute`]. Only a control request that ends
    /// before its parameter copy changes `top` (its status field).
    /// Stateless `prepare()` fast path for `NV_ESC_RM_ALLOC` (`0x2b`): computes the
    /// user parameter `(address, len)` to copy without needing `nv_rs_rmapi_lock`.
    /// The size is the active interface's (`abi::parameter_size`, as in [`Self::prepare`] and
    /// the server's own check): under a driver profile a class can be larger than in the 580
    /// table (615.71.09: `0xa06c` 28 vs 20 bytes, `0x503b` 88 vs 72).
    pub fn prepare_alloc_stateless(control_node: bool, top: &[u8]) -> (u64, usize) {
        let class = if top.len() >= 16 { word(top, 12) } else { 0 };
        let Route::Accept { class, .. } =
            escape::route(escape::RM_ALLOC, top.len(), control_node, class)
        else {
            return (0, 0);
        };
        let address = quad(top, 16);
        match crate::rmapi::abi::parameter_size(class, address != 0) {
            Ok(len) => (address, len as usize),
            Err(_) => (0, 0),
        }
    }

    pub fn prepare(&self, call: &Call, top: &mut [u8]) -> Step {
        self.prepare_with_file_owner(call, call.caller.owner, None, top)
    }

    /// [`Self::prepare`] using `file_owner` (the physical issuing fd) for per-file userspace ABI
    /// selection while keeping `call.caller.owner` (which may be a `NV_ESC_REGISTER_FD` target)
    /// for RM handle checks.
    pub fn prepare_with_file_owner(
        &self,
        call: &Call,
        file_owner: u64,
        build_major: Option<u32>,
        top: &mut [u8],
    ) -> Step {
        let Call {
            caller,
            escape,
            control_node,
        } = *call;
        let none = Step::Copy { address: 0, len: 0 };
        if matches!(
            escape,
            system::ESC_CARD_INFO
                | system::ESC_ATTACH_GPUS_TO_FD
                | system::ESC_SYS_PARAMS
                | system::ESC_CHECK_VERSION_STR
                | system::ESC_NUMA_INFO
                | system::ESC_WAIT_OPEN_COMPLETE
        ) {
            return none;
        }
        let class = if escape == escape::RM_ALLOC && top.len() >= 16 {
            word(top, 12)
        } else {
            0
        };
        let Route::Accept { class, .. } = escape::route(escape, top.len(), control_node, class)
        else {
            return none;
        };
        match escape {
            escape::RM_ALLOC => {
                let address = quad(top, 16);
                match crate::rmapi::abi::parameter_size(class, address != 0) {
                    Ok(len) => {
                        // R620 userspace sends a 376-byte `NV_CHANNEL_ALLOC_PARAMS` (it inserted
                        // `hHandleVASpace` at +0x20); on a GSP-RM GPU ask for the whole struct so
                        // `gsp_route` can translate it instead of reading the caller's fields at R580
                        // offsets. A user that negotiated no version, or a GPU whose objects the
                        // native server builds, keeps the table's R580 size. Under the 615 interface
                        // the table size is already 376 and nothing is translated.
                        let len = if len as usize == r620_translate::SIZE_580_CHANNEL_ALLOC
                            && r620_translate::is_channel_alloc_class(class)
                            && self.userspace_from_r620_for_caller(
                                file_owner,
                                caller.owner,
                                caller.pid,
                                build_major,
                            )
                            && self.alloc_parent_is_gsp(top)
                        {
                            r620_translate::SIZE_620_CHANNEL_ALLOC as u32
                        } else {
                            len
                        };
                        Step::Copy {
                            address,
                            len: len as usize,
                        }
                    }
                    Err(_) => none,
                }
            }
            escape::RM_CONTROL
                if self
                    .cache_request(&control_request(top))
                    .is_some_and(|(method, key)| {
                        method.param_size as usize <= MAX_PARAMS
                            && key.is_some_and(|key| self.cache.may_hit(key, method, caller.admin))
                    }) =>
            {
                // A stored reply may answer: the block is needed whatever the normal
                // path would say. (The original does not read the user block of a
                // CACHEABLE command at all; here it is copied and overwritten.)
                Step::Copy {
                    address: quad(top, 16),
                    len: word(top, 24) as usize,
                }
            }
            escape::RM_CONTROL => match self.server.control_plan(&caller, &control_request(top)) {
                ControlPlan::Done(status) => {
                    set_word(top, 28, status.0);
                    Step::Finish(0)
                }
                ControlPlan::Copy(len) if len > MAX_PARAMS => {
                    set_word(top, 28, status::INVALID_ARGUMENT.0);
                    Step::Finish(0)
                }
                ControlPlan::Copy(len) => Step::Copy {
                    address: quad(top, 16),
                    len,
                },
            },
            _ => none,
        }
    }

    /// The parameter copy the adapter was asked for faulted: the request ends with
    /// INVALID_ADDRESS in its status field (reads) or keeps an earlier error (writes).
    pub fn copy_fault(escape: u32, top: &mut [u8], output: bool) -> i32 {
        let Some(offset) = status_offset(escape, top.len()) else {
            return EINVAL;
        };
        if !output || word(top, offset) == 0 {
            set_word(top, offset, status::INVALID_ADDRESS.0);
        }
        0
    }

    /// The nested buffers of a control request, when the command has some: 0x80170d
    /// `NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST` carries `numChannels` handles at
    /// `pChannelHandleList` and receives as many channel ids at `pChannelList`
    /// (`embedded_param_copy.c`). The adapter copies `len` bytes in, passes them to
    /// [`Self::execute_full`] and copies them out when the status is OK.
    pub fn nested_plan(top: &[u8], params: &[u8]) -> Option<Nested> {
        if top.len() != 0x20 {
            return None;
        }
        let cmd = word(top, 8);
        if cmd == channel::CMD_CHANNEL_LIST && params.len() == 24 {
            let count = word(params, 0);
            return (count != 0 && count <= CHANNEL_LIST_MAX).then(|| Nested {
                input: quad(params, 8),
                output: quad(params, 16),
                len: 4 * count as usize,
            });
        }
        if cmd == crate::rmapi::gpu::CMD_GR_INFO && params.len() == 32 {
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            // 580 max is 0x3a (58); 615.71.09 and 620.73.04 raised NV0080_CTRL_GR_INFO_MAX_SIZE to 0x3f (63):
            // the 615 interface takes 63, and under the 580 one `gsp_route` answers R620 lists. The native
            // handler checks the interface's own maximum (`abi::gr_info_max_size`).
            return (count != 0 && count <= 0x3f && list_ptr != 0).then(|| Nested {
                input: list_ptr,
                output: list_ptr,
                len: 8 * count as usize,
            });
        }
        if cmd == crate::rmapi::gpu::CMD_FB_INFO_V1 && params.len() == 16 {
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            return (count != 0
                && count <= crate::rmapi::gpu::FB_INFO_MAX_LIST_SIZE as u32
                && list_ptr != 0)
                .then(|| Nested {
                    input: list_ptr,
                    output: list_ptr,
                    len: 8 * count as usize,
                });
        }
        if cmd == crate::rmapi::gpu::CMD_BUS_INFO && params.len() == 16 {
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            return (count != 0
                && count <= crate::rmapi::gpu::BUS_INFO_MAX_LIST_SIZE as u32
                && list_ptr != 0)
                .then(|| Nested {
                    input: list_ptr,
                    output: list_ptr,
                    len: 8 * count as usize,
                });
        }
        if cmd == 0x80_1104 && params.len() == 16 {
            // NV0080_CTRL_CMD_GR_GET_INFO: { u32 grInfoListSize; u32 pad; NvP64 grInfoList; }, up to the interface's
            // NV0080_CTRL_GR_INFO_MAX_SIZE (0x3a in 580, 0x3f in 615)
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            // Cap before nested copy using the interface's NV0080_CTRL_GR_INFO_MAX_SIZE (0x3a in 580,
            // 0x3f in 615) so count > max returns INVALID_ARGUMENT before faulting on an unreadable pointer.
            let max = crate::rmapi::abi::gr_info_max_size() as u32;
            return (count != 0 && count <= max && list_ptr != 0).then(|| Nested {
                input: list_ptr,
                output: list_ptr,
                len: 8 * count as usize,
            });
        }
        if matches!(cmd, 0x80_1102 | 0x80_1301 | 0x80_1401 | 0x80_1701) && params.len() == 16 {
            // NV0080_CTRL_CMD_{GR,FB,HOST,FIFO}_GET_CAPS: { u32 capsTblSize; u32 pad; NvP64 capsTbl; }
            let len = word(params, 0);
            let ptr = quad(params, 8);
            return (len != 0 && len <= 64 && ptr != 0).then_some(Nested {
                input: ptr,
                output: ptr,
                len: len as usize,
            });
        }
        if cmd == 0x2080_0101 && params.len() == 16 {
            // NV2080_CTRL_CMD_GPU_GET_INFO: { u32 gpuInfoListSize; u32 pad; NvP64 gpuInfoList; }, up to the
            // interface's NV2080_CTRL_GPU_INFO_MAX_LIST_SIZE (0x46 in 580, 0x48 in 615)
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            let max = crate::rmapi::abi::gpu_info_max_list_size() as u32;
            return (count != 0 && count <= max && list_ptr != 0).then(|| Nested {
                input: list_ptr,
                output: list_ptr,
                len: 8 * count as usize,
            });
        }
        if cmd == 0x2080_0123 && params.len() == 16 {
            // NV2080_CTRL_CMD_GPU_GET_ENGINES: { u32 engineCount; u32 pad; NvP64 engineList; }
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            return (count != 0 && count <= 256 && list_ptr != 0).then(|| Nested {
                input: list_ptr,
                output: list_ptr,
                len: 4 * count as usize,
            });
        }
        if cmd == 0x2080_0124 && params.len() == 16 {
            // NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST: { u32 engineType; u32 numClasses; NvP64 classList; }
            let count = word(params, 4);
            let list_ptr = quad(params, 8);
            return (count != 0 && count <= 200 && list_ptr != 0).then(|| Nested {
                input: list_ptr,
                output: list_ptr,
                len: 4 * count as usize,
            });
        }
        if cmd == crate::rmapi::gpu::CMD_BIOS_INFO && params.len() == 16 {
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            return (count != 0
                && count <= crate::rmapi::gpu::BIOS_INFO_MAX_SIZE as u32
                && list_ptr != 0)
                .then(|| Nested {
                    input: list_ptr,
                    output: list_ptr,
                    len: 8 * count as usize,
                });
        }
        if cmd == memory::CMD_MEM_SURFACE_INFO && params.len() == 16 {
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            return (count != 0 && count <= 64 && list_ptr != 0).then(|| Nested {
                input: list_ptr,
                output: list_ptr,
                len: 8 * count as usize,
            });
        }
        if cmd == 0x80_0201 && params.len() == 16 {
            let count = word(params, 0);
            let list_ptr = quad(params, 8);
            return (count != 0 && count <= 200 && list_ptr != 0).then(|| Nested {
                input: list_ptr,
                output: list_ptr,
                len: 4 * count as usize,
            });
        }
        if cmd == 0x80_1b01 && params.len() == 16 {
            let len = word(params, 0);
            let ptr = quad(params, 8);
            return (len != 0 && len <= 64 && ptr != 0).then_some(Nested {
                input: ptr,
                output: ptr,
                len: len as usize,
            });
        }
        // 0x0080_1c01 NV0080_CTRL_CMD_NVDEC_GET_CAPS (`_nv012973rm`, 24 B):
        // { u32 capsTblSize @ 0, u32 pad @ 4, NvP64 capsTbl @ 8, u32 instanceId @ 16 }.
        if cmd == 0x80_1c01 && params.len() == 24 {
            let len = word(params, 0);
            let ptr = quad(params, 8);
            return (len == 8 && ptr != 0).then_some(Nested {
                input: ptr,
                output: ptr,
                len: len as usize,
            });
        }
        None
    }

    /// Drops a placeholder handle that `server.alloc` inserted before a downstream
    /// GSP-RM mirror allocation failed, so retries with the same handle do not hit `IN_USE`.
    /// Uses the caller's real `OsMemory` so any unreferenced `System` backing pages and
    /// kernel mappings are freed cleanly rather than leaked.
    pub fn drop_failed_alloc(
        &mut self,
        os: &mut dyn OsMemory,
        owner: u64,
        client: u32,
        object: u32,
    ) {
        let caller = Caller {
            owner,
            admin: true,
            gpu_access: !0u32,
            pid: 0,
            pinned: false,
        };
        let mut engine = NoEngine;
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine: &mut engine,
            nested: &mut [],
        };
        let _ = self.server.free(&caller, client, object, &mut bound);
    }

    /// Mirrors a GSP-RM-allocated channel hierarchy object (`0xa06c`, `0x9067`, `0xc36f..=0xcb6f`)
    /// into `Server` and `GpuClasses` without R580 parameter-size validation so local CPU-RM
    /// controls (such as `0x00da_0002` `BIND_CHANNEL` and `0x59` `RM_BIND_CONTEXT_DMA`)
    /// recognize the channel handle and `RM_FREE` cascades cleanly.
    pub fn mirror_gsp_placeholder(
        &mut self,
        caller: &Caller,
        client: u32,
        parent: u32,
        handle: u32,
        class: u32,
    ) -> NvStatus {
        if !self.classes.has_entry_room() {
            return status::INSUFFICIENT_RESOURCES;
        }
        let st = self
            .server
            .insert_gsp_mirror(caller, client, parent, handle, class);
        if st != status::OK {
            return st;
        }
        let entry_st = self
            .classes
            .insert_gsp_placeholder(client, handle, parent, class);
        if entry_st != status::OK {
            let mut os = NoOs;
            let mut engine = NoEngine;
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os: &mut os,
                engine: &mut engine,
                nested: &mut [],
            };
            let _ = self.server.free(caller, client, handle, &mut bound);
            return entry_st;
        }
        self.record_client_object_gpus(client, handle);
        status::OK
    }

    /// Runs the escape without an operating-system side for memory objects: system
    /// memory and user pages are unavailable.
    pub fn execute(
        &mut self,
        call: &Call,
        top: &mut [u8],
        params: &mut [u8],
        writes: &mut UserWrites,
    ) -> i32 {
        self.execute_with(&mut NoOs, call, top, params, writes)
    }

    /// `NV_ESC_RM_DUP_OBJECT` (`_nv000655rm`, NVOS55_PARAMETERS): duplicates a resource
    /// (including `Kind::Memory` VRAM/sysmem objects for CUDA IPC) into another client.
    fn dup_object(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &mut [u8],
    ) -> NvStatus {
        let dst_client = word(top, 0);
        let dst_parent = word(top, 4);
        let mut dst_handle = word(top, 8);
        let src_client = word(top, 12);
        let src_handle = word(top, 16);
        // Validate destination/source authorization and `resCanCopy` (`0xc639`/`0xc640`)
        // before the class-table capacity prechecks so non-copyable classes and auth
        // failures preserve stock `serverCopyResource` status ordering even when tables
        // are full (`rs_server.c:1701-1729`).
        let dst_parent_in_classes = self.classes.find(dst_client, dst_parent).is_some();
        let validated = match self.server.validate_dup(
            caller,
            dst_client,
            dst_parent,
            dst_parent_in_classes,
            src_client,
            src_handle,
        ) {
            Ok(validated) => validated,
            Err(st) => return st,
        };
        let Some(src_entry) = self.classes.find(src_client, src_handle) else {
            return status::OBJECT_NOT_FOUND;
        };
        let src_mem = if src_entry.kind == Kind::Memory {
            self.classes.memory.find(src_client, src_handle)
        } else {
            None
        };
        let src_rusd_poll = self
            .classes
            .find_user_shared_data_poll(src_client, src_handle);
        if !self.classes.has_entry_room()
            || (src_mem.is_some() && !self.classes.memory.has_room())
            || (src_entry.kind == Kind::VaSpace && !self.classes.has_space_room())
            || (src_rusd_poll.is_some() && !self.classes.has_user_shared_data_poll_room())
        {
            return status::INSUFFICIENT_RESOURCES;
        }
        let obj = match self.server.commit_dup(validated, &mut dst_handle) {
            Ok(obj) => obj,
            Err(st) => return st,
        };
        let mut rollback = |node: &mut Self| {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os,
                engine,
                nested: &mut [],
            };
            let _ = node.server.free(caller, obj.client, obj.handle, &mut bound);
        };
        let mut dup_entry = src_entry;
        dup_entry.client = obj.client;
        dup_entry.handle = obj.handle;
        dup_entry.parent = obj.parent;
        dup_entry.resource_locks = [0; 3];
        if self.classes.insert_entry(dup_entry).is_err() {
            rollback(self);
            return status::INSUFFICIENT_RESOURCES;
        }
        if let Some(mut mem) = src_mem {
            mem.client = obj.client;
            mem.handle = obj.handle;
            mem.duped = true;
            if self.classes.memory.insert(mem).is_err() {
                rollback(self);
                return status::INSUFFICIENT_RESOURCES;
            }
        }
        if src_entry.kind == Kind::VaSpace {
            let st = self
                .classes
                .dup_space(src_client, src_handle, obj.client, obj.handle);
            if st != status::OK {
                rollback(self);
                return st;
            }
        }
        if let Some((gpu_id, polled_data_mask)) = src_rusd_poll {
            if self
                .classes
                .insert_user_shared_data_poll(obj.client, obj.handle, gpu_id, polled_data_mask)
                .is_err()
            {
                rollback(self);
                return status::INSUFFICIENT_RESOURCES;
            }
        }
        // a copy of a 0xde object is another reference to it (its controls act on the same poll state)
        let st = self
            .classes
            .rusd
            .add_alias(src_client, src_handle, obj.client, obj.handle);
        if st != status::OK {
            rollback(self);
            return st;
        }
        if src_entry.kind == Kind::SemaphoreSurface && src_entry.instance != 0 {
            self.classes.inc_semsurf_ref(src_entry.instance);
        }
        self.record_client_object_gpus(obj.client, obj.handle);
        set_word(top, 8, dst_handle);
        status::OK
    }

    /// `NV_ESC_RM_SHARE` (`_nv000663rm`, NVOS57_PARAMETERS): records/validates share policy.
    fn share_object(&mut self, caller: &Caller, top: &[u8]) -> NvStatus {
        let client = word(top, 0);
        let handle = word(top, 4);
        // RS_SHARE_POLICY at offset +8: target (u32 @ +8), accessMask (u32 @ +12),
        // type (u16 @ +16), action (u8 @ +18; +19 is padding).
        let target = word(top, 8);
        let type_action = word(top, 16);
        let share_type = (type_action & 0xffff) as u16;
        let action = ((type_action >> 16) & 0xff) as u16;
        self.server
            .share_resource(caller, client, handle, target, share_type, action)
    }

    /// `NV_ESC_RM_MAP_MEMORY` (NVOS33 and a descriptor): `_nv000661rm`, then
    /// `rm_create_mmap_context` `_nv054155rm`. The reply holds the address and the flags.
    fn map_memory(&mut self, os: &mut dyn OsMemory, caller: &Caller, top: &mut [u8]) -> NvStatus {
        let (client, device, handle) = (word(top, 0), word(top, 4), word(top, 8));
        let (mut offset, mut length) = (quad(top, 16), quad(top, 24));
        let is_kernel = caller.is_kernel();
        let descriptor = if is_kernel { 0 } else { word(top, 48) as i32 };
        let sent = word(top, 44);
        // The dispatcher forces the caching type to the default before the call.
        set_word(top, 44, memory::map_flags_sent(sent));
        if self.server.client_owner(client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        let Some(target) = self.classes.find(client, handle) else {
            return status::OBJECT_NOT_FOUND;
        };
        // The device handle names a device or a subdevice of the client.
        if device == client {
            return status::INVALID_OBJECT_PARENT;
        }
        let Some(parent) = self.classes.find(client, device) else {
            return status::OBJECT_NOT_FOUND;
        };
        if !matches!(parent.kind, Kind::Device | Kind::Subdevice) {
            return status::INVALID_OBJECT_PARENT;
        }
        let mut userd_block = None;
        let object = match target.kind {
            Kind::Memory => match self.classes.memory.find(client, handle) {
                Some(object) => object,
                None => return status::INVALID_STATE,
            },
            // Maxwell (`0xb06f`) / Pascal (`0xc06f`) pre-Volta CUDA maps the channel handle
            // directly via NV_ESC_RM_MAP_MEMORY to get its BAR1 USERD doorbell page.
            Kind::Channel => {
                let Some(channel) = self.classes.channels.channel(client, handle) else {
                    return status::NOT_SUPPORTED;
                };
                if channel.gpu != parent.gpu_id {
                    return status::INVALID_OBJECT_PARENT;
                }
                let size = if channel.pascal_bar1_userd {
                    userd_block = Some(channel.id / channel::CHID_BLOCK);
                    crate::fifo::USERD_BYTES as u64
                } else {
                    if channel.userd_aperture != Aperture::Video
                        || (!channel.internal_userd && channel.userd == 0)
                        || self
                            .gpus
                            .facts(channel.gpu)
                            .is_some_and(|gpu| matches!(gpu.arch(), [0x130, 0 | 4, _]))
                    {
                        // Only the driver-owned Pascal pool has an established BAR1 route.
                        return status::NOT_SUPPORTED;
                    }
                    if channel.internal_userd {
                        crate::fifo::USERD_BYTES as u64
                    } else {
                        // Bound the map to the client's USERD memory object. A freed
                        // object has no extent to bound it to.
                        let bytes = match self.classes.memory.find(client, channel.userd_memory) {
                            Some(memory::Object {
                                gpu,
                                size,
                                backing:
                                    Backing::Video {
                                        offset: base,
                                        scatter_id: 0,
                                        ..
                                    },
                                ..
                            }) if channel.userd_memory != 0 && gpu == channel.gpu => {
                                memory::userd_map_bytes(channel.userd & !0x1ff, base, size)
                            }
                            _ => 0,
                        };
                        if bytes == 0 {
                            return status::NOT_SUPPORTED;
                        }
                        bytes
                    }
                };
                memory::Object {
                    client,
                    handle,
                    gpu: channel.gpu,
                    size,
                    backing: Backing::Video {
                        offset: channel.userd & !0x1ff,
                        bytes: size,
                        page: 0x1000,
                        pte_kind: 0,
                        scatter_id: 0,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: false,
                }
            }
            Kind::Device | Kind::Subdevice => return status::INVALID_OBJECT_PARENT,
            // A class without a CPU mapping.
            _ => return status::NOT_SUPPORTED,
        };
        if matches!(
            object.backing,
            Backing::Virtual { .. }
                | Backing::QuarantinedVirtual { .. }
                | Backing::UserPages { .. }
        ) {
            return status::NOT_SUPPORTED;
        }
        let flags = match if is_kernel {
            memory::map_flags_kernel(sent)
        } else {
            memory::map_flags(sent)
        } {
            Ok(flags) => flags,
            Err(status) => return status,
        };
        if target.kind == Kind::Channel && (flags & (1 << 17)) != 0 {
            offset = 0;
            length = object.size;
        }
        let is_user_shared_data = self
            .server
            .object(client, handle)
            .is_some_and(|o| o.class == memory::CLASS_USER_SHARED_DATA)
            || matches!(object.backing, Backing::System { shared: true, .. });
        let flags = if is_user_shared_data {
            if (flags & 3) == 2 {
                return status::INVALID_FLAGS;
            }
            (flags & !3) | 1
        } else {
            flags
        };
        if let Err(status) = memory::map_range(object.size, offset, length) {
            return status;
        }
        if !self.classes.memory.mapping_room() {
            return status::INSUFFICIENT_RESOURCES;
        }
        match object.backing {
            Backing::System { pages, .. } => {
                let flags = match memory::map_direct(flags) {
                    Ok(flags) => flags,
                    Err(status) => return status,
                };
                if is_kernel {
                    let address = match os.kernel_map_va(object.gpu, pages, offset, length) {
                        Ok(address) => address,
                        Err(status) => return status,
                    };
                    top[32..40].copy_from_slice(&address.to_le_bytes());
                    set_word(top, 44, flags);
                    let _ = self.classes.memory.add_mapping(memory::Mapping {
                        client,
                        memory: handle,
                        gpu: object.gpu,
                        address,
                        video: false,
                        kernel: true,
                        phys_only: false,
                        kernel_io: false,
                        userd_cookie: 0,
                        bar1_cookie: 0,
                    });
                    return status::OK;
                }
                // An RUSD buffer (`MEMDESC_FLAGS_USER_READ_ONLY`) maps read-only whatever was asked
                // (osapi.c `RmGetAllocPrivate`: `if (bReadOnlyMem) *pProtection = NV_PROTECT_READABLE`).
                let protection = if self.classes.rusd.is_buffer(object.gpu, pages) {
                    1
                } else {
                    memory::map_protection(flags)
                };
                let address = match os.user_map(
                    pages,
                    offset / 0x1000,
                    (offset % 0x1000) as u32,
                    length,
                    protection,
                ) {
                    Ok(address) => address,
                    Err(status) => return status,
                };
                top[32..40].copy_from_slice(&address.to_le_bytes());
                set_word(top, 44, flags);
                // rm_create_mmap_context: the page of the allocation behind the address,
                // then the context the later mmap consumes.
                let base = address & !0xfff;
                let Some(page_index) = os.match_offset(pages, base) else {
                    os.user_unmap(pages, address);
                    return status::OBJECT_NOT_FOUND;
                };
                // rm_create_mmap_context (`_nv054155rm`): `nv_add_mapping_context_to_file` takes
                // `NV_PROTECT_READABLE` (1) when `MEMDESC_FLAGS_USER_READ_ONLY` is set (RUSD 0xde),
                // and `NV_PROTECT_READ_WRITE` (3) otherwise, independent of the caller's map flags.
                let context_protection =
                    if is_user_shared_data || self.classes.rusd.is_buffer(object.gpu, pages) {
                        1
                    } else {
                        3
                    };
                let result = os.add_context(&MappingContext {
                    descriptor,
                    protection: context_protection,
                    pages,
                    page_index,
                    address,
                    size: length,
                    offset: offset & !0xfff,
                    area_base: base,
                    area_size: ((address & 0xfff) + length).div_ceil(0x1000) * 0x1000,
                    caching: flags >> 23 & 7,
                });
                if result != status::OK {
                    os.user_unmap(pages, address);
                    return result;
                }
                let _ = self.classes.memory.add_mapping(memory::Mapping {
                    client,
                    memory: handle,
                    gpu: object.gpu,
                    address,
                    video: false,
                    kernel: false,
                    phys_only: false,
                    kernel_io: false,
                    userd_cookie: 0,
                    bar1_cookie: 0,
                });
                status::OK
            }
            Backing::Video { .. } => {
                let Some((phys, seg_avail)) = self.classes.memory.video_phys_at(&object, offset)
                else {
                    return status::INVALID_BASE;
                };
                let phys_only = is_kernel && (sent & 0x4000) != 0;
                let read_only = (flags & 3) == 1;
                // A user BAR1 map leaves a record on the device file that outlives the unmap
                // and the free; its pin slot is taken before the OS makes it.
                let pin = if is_kernel || userd_block.is_some() {
                    None
                } else {
                    match self.classes.memory.reserve_cpu_map_pin() {
                        Some(slot) => Some(slot),
                        None => return status::INSUFFICIENT_RESOURCES,
                    }
                };
                let (address, userd_cookie, bar1_cookie) = if seg_avail < length {
                    if is_kernel || userd_block.is_some() {
                        return status::NOT_SUPPORTED;
                    }
                    let extents = match self
                        .classes
                        .memory
                        .collect_video_range_extents(&object, offset, length)
                    {
                        Ok(extents) => extents,
                        Err(status) => return status,
                    };
                    match os
                        .map_video_scatter_with_cookie(object.gpu, extents, read_only, descriptor)
                    {
                        Ok((address, cookie, owner)) => {
                            if let (Some(slot), true) = (pin, owner != 0) {
                                self.classes.memory.commit_cpu_map_pin(
                                    slot,
                                    owner,
                                    object.gpu,
                                    object.backing,
                                );
                            }
                            (address, 0, cookie)
                        }
                        Err(status) => return status,
                    }
                } else if let Some(block) = userd_block {
                    match os.map_pascal_userd(
                        object.gpu,
                        phys,
                        length,
                        descriptor,
                        caller.owner,
                        block,
                    ) {
                        Ok((address, cookie)) => (address, cookie, 0),
                        Err(status) => return status,
                    }
                } else if phys_only {
                    match os.kernel_video_phys_with_cookie(object.gpu, phys, length, read_only) {
                        Ok((address, cookie)) => (address, 0, cookie),
                        Err(status) => return status,
                    }
                } else if is_kernel {
                    match os.kernel_map_video_with_cookie(object.gpu, phys, length, read_only) {
                        Ok((address, cookie)) => (address, 0, cookie),
                        Err(status) => return status,
                    }
                } else {
                    let Some(window) = memory::cpu_map_window(phys, length) else {
                        return status::INVALID_LIMIT;
                    };
                    match os.map_video_with_cookie(object.gpu, phys, length, read_only, descriptor)
                    {
                        Ok((address, cookie, owner)) => {
                            if let (Some(slot), true) = (pin, owner != 0) {
                                self.classes
                                    .memory
                                    .commit_cpu_map_pin(slot, owner, object.gpu, window);
                            }
                            (address, 0, cookie)
                        }
                        Err(status) => return status,
                    }
                };
                crate::le::idx::put_u64(top, 32, address);
                if target.kind == Kind::Channel {
                    set_word(top, 44, flags);
                } else {
                    // A BAR1 mapping is reflected and write-combined (observed on the original:
                    // the workload's request 0xc0000 comes back as 0x010d0000).
                    set_word(top, 44, flags & !(7 << 23) & !(3 << 15) | 2 << 23 | 2 << 15);
                }
                let mapping = memory::Mapping {
                    client,
                    memory: handle,
                    gpu: object.gpu,
                    address,
                    video: true,
                    kernel: is_kernel,
                    phys_only,
                    kernel_io: is_kernel && !phys_only && userd_cookie == 0,
                    userd_cookie,
                    bar1_cookie,
                };
                if let Err(error) = self.classes.memory.add_mapping(mapping) {
                    memory::release_video_mapping(os, object.gpu, &mapping);
                    return error;
                }
                status::OK
            }
            Backing::Register {
                offset: base,
                write_only,
                bar1,
                compat_window,
                ..
            } => {
                // A non-admin class-0x3f client may allocate the register object (class flags
                // 0x8103), but stock 580.178.04 (`_nv043676rm`) refuses all non-admin CPU
                // mappings of a 0x3f BAR0 register window with `NV_ERR_PROTECTION_FAULT` (0x5f).
                if compat_window && !caller.admin {
                    return status::PROTECTION_FAULT;
                }
                let address = if is_kernel {
                    match os.kernel_map_register(object.gpu, base + offset, length) {
                        Ok(address) => address,
                        Err(status) => return status,
                    }
                } else {
                    let in_bar1 = if bar1 {
                        os.map_doorbell(object.gpu, offset, length, descriptor)
                    } else {
                        Err(status::NOT_SUPPORTED)
                    };
                    match in_bar1.or_else(|_| {
                        os.map_register(object.gpu, base + offset, length, write_only, descriptor)
                    }) {
                        Ok(address) => address,
                        Err(status) => return status,
                    }
                };
                top[32..40].copy_from_slice(&address.to_le_bytes());
                // Register mappings return caching type 6 (default/uncached; observed on
                // 0xc361 and 0x90e6 in rmapi-userspace.md).
                set_word(top, 44, flags & !(7 << 23) | (6 << 23));
                let _ = self.classes.memory.add_mapping(memory::Mapping {
                    client,
                    memory: handle,
                    gpu: object.gpu,
                    address,
                    video: false,
                    kernel: is_kernel,
                    phys_only: false,
                    kernel_io: false,
                    userd_cookie: 0,
                    bar1_cookie: 0,
                });
                status::OK
            }
            _ => status::NOT_SUPPORTED,
        }
    }

    /// `NV_ESC_RM_UNMAP_MEMORY` (NVOS34): the mapping is named by the object and the
    /// address; the device handle and the flags of the request are not looked at.
    fn unmap_memory(&mut self, os: &mut dyn OsMemory, caller: &Caller, top: &[u8]) -> NvStatus {
        let (client, handle, address) = (word(top, 0), word(top, 8), quad(top, 16));
        if self.server.client_owner(client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        let Some(mapping) = self.classes.memory.take_mapping(client, handle, address) else {
            return status::OBJECT_NOT_FOUND;
        };
        if mapping.userd_cookie != 0 {
            os.unmap_pascal_userd(mapping.userd_cookie);
            return status::OK;
        }
        let is_kernel = mapping.kernel;
        match self
            .classes
            .memory
            .find(client, handle)
            .map(|object| (object.gpu, object.backing))
        {
            Some((_, Backing::System { pages, .. })) => {
                if !is_kernel {
                    os.user_unmap(pages, mapping.address);
                }
            }
            Some((gpu, Backing::Video { .. })) => {
                memory::release_video_mapping(os, gpu, &mapping);
            }
            Some((gpu, Backing::Register { .. })) => {
                if is_kernel {
                    os.kernel_unmap_io(mapping.address);
                } else {
                    os.unmap_register(gpu, mapping.address);
                }
            }
            _ => {
                // A channel USERD mapping has no memory-table object: the mapping
                // record carries `kernel_io` / `bar1_cookie` / `gpu` for teardown.
                if mapping.video || mapping.kernel_io || mapping.bar1_cookie != 0 {
                    memory::release_video_mapping(os, mapping.gpu, &mapping);
                }
            }
        }
        status::OK
    }

    /// `NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO` (`_nv054198rm`): the address a mapping is
    /// known by becomes the one the process moved it to.
    fn update_mapping(&mut self, caller: &Caller, top: &[u8]) -> NvStatus {
        let (client, handle) = (word(top, 0), word(top, 8));
        let (old, new) = (quad(top, 16), quad(top, 24));
        if self.server.client_owner(client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        // The device handle may be the device or a subdevice; the client itself is
        // refused. Other values are not established and pass.
        if word(top, 4) == client {
            return status::INVALID_OBJECT_HANDLE;
        }
        match self.classes.memory.mapping_mut(client, handle, old) {
            Some(mapping) => {
                mapping.address = new;
                status::OK
            }
            None => status::OBJECT_NOT_FOUND,
        }
    }

    /// `NV_ESC_RM_MAP_MEMORY_DMA` (`_nv000659rm`, NVOS46_PARAMETERS, 64 bytes).
    /// `flags` is at `+0x20`, `flags2` at `+0x24`, `kindOverride` at `+0x28`,
    /// `dmaOffset` at `+0x30`, `status` at `+0x38`.
    fn map_memory_dma(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &mut [u8],
    ) -> NvStatus {
        let client = word(top, 0);
        let dma = word(top, 8);
        let handle = word(top, 12);
        if self.server.client_owner(client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        if self.server.object(client, handle).is_none() {
            return status::OBJECT_NOT_FOUND;
        }
        let mem_offset = quad(top, 0x10);
        let req_len = quad(top, 0x18);
        let flags = word(top, 0x20);
        let _flags2 = word(top, 0x24);
        let kind_override = word(top, 0x28);
        let in_va = quad(top, 0x30);
        // Verified against 580.196.07 `dmaAllocMap_IMPL` (`0x242177`, `0x242192`) and
        // `virtmemMapTo_IMPL` (`0x2ffd1c`):
        // - bit 15 (`0x0000_8000`): NVOS46_FLAGS_DMA_OFFSET_FIXED (bit 29 is REUSE_ALLOC)
        // - bit 19 (`0x0008_0000`): NVOS46_FLAGS_PTE_KIND_OVERRIDE
        // - bit 3  (`0x0000_0008`): use `hDma` virtual PTE kind (mutually exclusive with bit 19)
        const FLAG_DMA_OFFSET_FIXED: u32 = 0x0000_8000;
        const FLAG_PTE_KIND_OVERRIDE: u32 = 0x0008_0000;
        const FLAG_USE_VIRTUAL_PTE_KIND: u32 = 0x0000_0008;
        if (flags & (FLAG_PTE_KIND_OVERRIDE | FLAG_USE_VIRTUAL_PTE_KIND))
            == (FLAG_PTE_KIND_OVERRIDE | FLAG_USE_VIRTUAL_PTE_KIND)
        {
            return status::INVALID_ARGUMENT;
        }
        let dev_handle = word(top, 4);
        let explicit_dma_gpu = self
            .classes
            .memory
            .find(client, dma)
            .and_then(|m| (m.gpu != 0).then_some(m.gpu))
            .or_else(|| {
                self.classes
                    .ancestor_device(client, dma)
                    .and_then(|d| (d.gpu_id != 0).then_some(d.gpu_id))
            });
        let dev_gpu = self
            .classes
            .find(client, dev_handle)
            .and_then(|e| (e.gpu_id != 0).then_some(e.gpu_id));
        if let (Some(dg), Some(hg)) = (explicit_dma_gpu, dev_gpu) {
            if dg != hg {
                return status::INVALID_ARGUMENT;
            }
        }
        let dma_gpu = explicit_dma_gpu.or(dev_gpu);
        let (va_space_handle, virt_range, virt_kind, dma_sparse) =
            match self.classes.memory.find(client, dma).map(|m| m.backing) {
                Some(Backing::Virtual {
                    space,
                    range,
                    pte_kind,
                    sparse,
                    ..
                }) => (space, range, pte_kind, sparse),
                _ => (0, None, 0, false),
            };
        let (space_dir_gpu, space_pdb) = match self.classes.resolve_space_page_dir_checked_with_gpu(
            client,
            va_space_handle,
            dev_handle,
            dma,
        ) {
            Ok(Some((_, dir))) if dir.sysmem => return status::NOT_SUPPORTED,
            Ok(Some((dir_gpu, dir))) => (dir_gpu, dir.address),
            Ok(None) => (0, 0),
            Err(st) => return st,
        };
        let space_id = self
            .classes
            .resolve_space_id(client, va_space_handle, dev_handle, dma);
        let (mem_h, ctx_off) = self.classes.resolve_memory_with_offset(client, handle);
        let Some(eff_offset) = mem_offset.checked_add(ctx_off) else {
            return status::INVALID_ARGUMENT;
        };
        let pte_adjust = eff_offset & 0xfff;
        let mem_off_aligned = eff_offset & !0xfff;
        let Some(mem) = self
            .classes
            .memory
            .find(client, mem_h)
            .or_else(|| self.compute_mmio_object(client, handle, mem_h, dma_gpu))
        else {
            return status::INVALID_OBJECT_HANDLE;
        };
        let (phys_gpu, size, backing) = (mem.gpu, mem.size, mem.backing);
        // Mapping target: the GPU of the virtual (DMA) object; backing pins remain on `phys_gpu`.
        let gpu = dma_gpu.unwrap_or(phys_gpu);
        self.server.record_client_gpu(client, gpu);
        self.server.record_client_gpu(client, phys_gpu);
        if space_dir_gpu != 0 && space_dir_gpu != gpu {
            return status::INVALID_ARGUMENT;
        }
        if matches!(backing, Backing::Video { .. }) && gpu != phys_gpu {
            return status::NOT_SUPPORTED;
        }
        let Some(avail) = size.checked_sub(eff_offset) else {
            return status::INVALID_LIMIT;
        };
        let fixed_va = if let Some(range) = virt_range {
            let candidate = if (flags & FLAG_DMA_OFFSET_FIXED) != 0
                || (in_va >= range.base && in_va <= range.last)
            {
                in_va
            } else {
                let Some(c) = range.base.checked_add(in_va) else {
                    return status::INVALID_ARGUMENT;
                };
                c
            };
            if candidate < range.base || candidate > range.last {
                return status::INVALID_ARGUMENT;
            }
            Some(candidate)
        } else if (flags & FLAG_DMA_OFFSET_FIXED) != 0 && in_va != 0 {
            Some(in_va)
        } else {
            None
        };
        if let Some(va) = fixed_va {
            if (va & 0xfff) != 0 && (va & 0xfff) != pte_adjust {
                return status::INVALID_ARGUMENT;
            }
        }
        if let Err(st) = memory::dma_map_read_only(&backing, flags) {
            return st;
        }
        let req_map = if let Some(range) = virt_range {
            let va_base = fixed_va.unwrap_or(range.base) & !0xfff;
            let Some(va_adj) = va_base.checked_add(pte_adjust) else {
                return status::INVALID_ARGUMENT;
            };
            if va_adj > range.last {
                return status::INVALID_ARGUMENT;
            }
            let range_avail = range.last.saturating_sub(va_adj).saturating_add(1);
            if req_len != 0 {
                let requested = req_len.min(avail);
                if requested > range_avail {
                    return status::INVALID_ARGUMENT;
                }
                requested
            } else {
                avail.min(range_avail)
            }
        } else if req_len != 0 {
            req_len.min(avail)
        } else {
            avail
        };
        let Some(map_len) = req_map.checked_add(pte_adjust) else {
            return status::INVALID_ARGUMENT;
        };
        let Some(map_len_aligned) = map_len.div_ceil(0x1000).checked_mul(0x1000) else {
            return status::INVALID_ARGUMENT;
        };
        if map_len_aligned != 0
            && !matches!(
                backing,
                Backing::System { .. } | Backing::UserPages { .. } | Backing::Video { .. }
            )
        {
            return status::INVALID_ARGUMENT;
        }
        // Without GSP-RM, scope cross-client overlap checks to the target hardware page
        // directory: `(gpu, 0)` is the shared default directory, while `(gpu, space_pdb)`
        // isolates independent externally-owned UVM page directories.
        let shared_gpu = match self.gpus.facts_mut(gpu) {
            Some(f) if f.uses_gsp_rm() => None,
            _ => Some((gpu, space_pdb)),
        };
        let map_len_for_va = map_len_aligned.max(0x1000);
        let (va_aligned, dma_va_slot) = if let Some(va_raw) = fixed_va {
            let aligned = va_raw & !0xfff;
            let Some(tracked) = self.classes.memory.record_dma_va_transactional(
                client,
                va_space_handle,
                dma,
                handle,
                aligned,
                map_len_for_va,
                map_len_aligned,
                virt_range.is_none(),
                shared_gpu,
            ) else {
                return status::NO_MEMORY;
            };
            (aligned, Some(tracked))
        } else {
            // Dynamic `0x70` (`NV01_MEMORY_VIRTUAL`) or un-ranged DMA handle without
            // `NVOS46_FLAGS_DMA_OFFSET_FIXED`: `dmaOffset` is output-only (may contain
            // uninitialized stack bytes), so always allocate a fresh non-overlapping VA.
            if let Some((alloc_va, slot)) = self.classes.alloc_dma_va(
                client,
                va_space_handle,
                dma,
                handle,
                gpu,
                space_pdb,
                space_id,
                map_len_for_va,
                map_len_aligned,
                shared_gpu,
            ) {
                (alloc_va, Some((slot, None)))
            } else {
                let dma_align = if map_len_for_va >= memory::PAGE_2M
                    && matches!(backing, Backing::Video { .. } | Backing::System { .. })
                {
                    memory::PAGE_2M
                } else {
                    0x1_0000
                };
                (
                    self.classes.alloc_space_dma_va(
                        gpu,
                        space_pdb,
                        space_id,
                        map_len_for_va,
                        dma_align,
                    ),
                    None,
                )
            }
        };
        let rollback_va_table = |this: &mut Self| {
            if let Some((slot, prev)) = dma_va_slot {
                this.classes.memory.rollback_dma_va(slot, prev);
            }
        };
        if let Some(range) = virt_range {
            if map_len_aligned != 0 {
                let Some(va_end) = va_aligned.checked_add(map_len_aligned - 1) else {
                    rollback_va_table(self);
                    return status::INVALID_ARGUMENT;
                };
                if va_aligned < range.base || va_end > range.last {
                    rollback_va_table(self);
                    return status::INVALID_ARGUMENT;
                }
            }
        }
        if map_len_aligned != 0 {
            let Some(va_end) = va_aligned.checked_add(map_len_aligned) else {
                rollback_va_table(self);
                return status::INVALID_ARGUMENT;
            };
            if va_end > crate::mmu::v2_map::VA_LIMIT {
                rollback_va_table(self);
                return status::INVALID_ARGUMENT;
            }
        } else if va_aligned >= crate::mmu::v2_map::VA_LIMIT {
            rollback_va_table(self);
            return status::INVALID_ARGUMENT;
        }
        let Some(out_va) = va_aligned.checked_add(pte_adjust) else {
            rollback_va_table(self);
            return status::INVALID_ARGUMENT;
        };
        if map_len_aligned != 0
            && self
                .gpus
                .facts_mut(gpu)
                .is_some_and(|f| f.is_gsp_rm() || f.uses_gsp_rm())
        {
            let va_end_incl = va_aligned.saturating_add(map_len_aligned - 1);
            if virt_range.is_none() && va_aligned <= 0x1_1fff_ffff && va_end_incl >= 0x1_0000_0000 {
                rollback_va_table(self);
                return status::INVALID_ARGUMENT;
            }
            let externally_owned = va_space_handle != 0
                && self
                    .classes
                    .space(client, va_space_handle)
                    .is_some_and(|s| s.externally_owned);
            if !externally_owned
                && va_aligned <= 0x0000_00ff_ffff_ffff
                && va_end_incl >= 0x0000_00f0_0000_0000
            {
                rollback_va_table(self);
                return status::INVALID_ARGUMENT;
            }
        }
        let turing_plus = self
            .gpus
            .facts_mut(gpu)
            .is_some_and(|f| !f.is_gv100() && f.arch()[0] >= 0x160);
        // Checked before the VA reservation and the engine call: an empty backing (a compute
        // object's MMIO page) only ever maps as its own SMSKED_MESSAGE kind.
        if let Backing::Video { pte_kind, .. } = backing
            && memory::backing_is_empty(backing)
            && !memory::empty_backing_kind_ok(
                turing_plus,
                flags,
                kind_override,
                pte_kind,
                virt_kind,
            )
        {
            rollback_va_table(self);
            return status::INVALID_ARGUMENT;
        }
        if map_len_aligned != 0 {
            self.retry_overlapping_pending_dma_cleanups(
                os,
                engine,
                client,
                dma,
                gpu,
                space_pdb,
                space_id,
                va_aligned,
                map_len_aligned,
            );
            if let Err(st) = self.classes.reserve_dma_map(
                client,
                dma,
                handle,
                gpu,
                space_pdb,
                space_id,
                va_aligned,
                map_len_aligned,
            ) {
                rollback_va_table(self);
                return st;
            }
            // A zero-byte backing (a compute object's MMIO page) holds no memory to pin.
            if !memory::backing_is_empty(backing)
                && !self.classes.memory.pin_export(phys_gpu, backing)
            {
                self.classes.cancel_dma_map(client, dma, va_aligned);
                rollback_va_table(self);
                return status::INSUFFICIENT_RESOURCES;
            }
        }
        let plan = DmaMapExecPlan {
            client,
            dma,
            handle,
            mem_h,
            gpu,
            phys_gpu,
            space_pdb,
            space_id,
            va_aligned,
            out_va,
            mem_off_aligned,
            map_len,
            map_len_aligned,
            size,
            flags,
            kind_override,
            virt_kind,
            turing_plus,
            dma_sparse,
            mem,
            dma_va_slot,
        };
        self.finish_map_memory_dma(os, engine, top, &plan)
    }

    /// The stand-in memory object that lets `NV_ESC_RM_MAP_MEMORY_DMA` map a compute object
    /// (`*_COMPUTE_A/B`, class `0xc0c0`/`0xc1c0` and `0xc3c0..=0xcfc0`), as stock 580.196.07
    /// `_nv041217rm` (`kgrobjSetComputeMmio`) -> `_nv041180rm` and `_nv041209rm`
    /// (`kgrobjGetMemInterMapParams`) allow on MMU-v2 GPUs: one 4 KiB page of kind
    /// SMSKED_MESSAGE whose address the GPU ignores. The object owns no video memory, so its
    /// backing has zero bytes and nothing is pinned, scrubbed or released for it. `None` for
    /// every other handle, which keeps `INVALID_OBJECT_HANDLE`.
    pub fn compute_mmio_object(
        &self,
        client: u32,
        handle: u32,
        mem_h: u32,
        dma_gpu: Option<u32>,
    ) -> Option<memory::Object> {
        if mem_h != handle {
            return None;
        }
        let object = self.server.object(client, handle)?;
        if !channel::is_compute_mmio_class(object.class) {
            return None;
        }
        let gpu = dma_gpu.or_else(|| {
            self.classes
                .find(client, handle)
                .and_then(|e| (e.gpu_id != 0).then_some(e.gpu_id))
        })?;
        Some(memory::Object {
            client,
            handle,
            gpu,
            size: memory::COMPUTE_MMIO_BYTES,
            backing: Backing::Video {
                offset: 0,
                bytes: 0,
                page: memory::COMPUTE_MMIO_BYTES,
                pte_kind: memory::KIND_SMSKED_MESSAGE_VOLTA,
                scatter_id: 0,
            },
            p2p: 0,
            device_read_only: false,
            duped: true,
        })
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn retry_overlapping_pending_dma_cleanups(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        client: u32,
        dma: u32,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        va: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        let mut bound = crate::rmapi::gpu::Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        bound.drain_overlapping_pending_unmap_cleanups(
            client, dma, gpu, space_pdb, space_id, va, size,
        );
    }

    #[inline(never)]
    fn rollback_dma_va_table_after_pending(
        &mut self,
        dma_va_slot: Option<(usize, Option<memory::DmaMapping>)>,
        superseded: Option<&crate::rmapi::gpu::DmaMapRecord>,
    ) {
        if let Some((slot, prev)) = dma_va_slot {
            // Discard `prev` only when it represents the live record just moved to
            // `pending_cleanup` / retired; if `prev` belongs to a different mapping (e.g. another
            // GPU at the same `(client, space=0, base)`), restore it so that GPU's VA-table entry
            // stays intact.
            let restore = prev.filter(|p| {
                !superseded.is_some_and(|old| {
                    p.client == old.client
                        && p.dma == old.dma
                        && p.memory == old.memory
                        && p.base == old.va
                        && p.mapped_size == old.size
                })
            });
            self.classes.memory.rollback_dma_va(slot, restore);
        }
    }

    /// Returns the committed `map_len_aligned` size of any deferred GA10x DMA-map commit queued
    /// by [`Self::map_memory_dma`].
    pub fn pending_post_dma_map_size(&self) -> Option<u64> {
        self.pending_post_dma_record.as_ref().map(|r| r.size)
    }

    /// Returns `(mapping_gpu, map_len_aligned)` of any deferred GA10x DMA-map commit queued by
    /// [`Self::map_memory_dma`].
    pub fn pending_post_dma_map_info(&self) -> Option<(u32, u64)> {
        self.pending_post_dma_record
            .as_ref()
            .map(|r| (r.gpu, r.size))
    }

    /// Commits a deferred GA10x DMA map as live after `post_map_memory_dma` confirms PTE writes,
    /// FB flush, and TLB invalidation. Returns `None` if no deferred map was queued.
    #[inline(never)]
    pub fn commit_pending_post_dma_map(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        space_pdb: u64,
        space_id: u64,
    ) -> Option<NvStatus> {
        let mut rec = self.pending_post_dma_record.take()?;
        let dma_va_slot = self.pending_post_dma_va_slot.take();
        if space_pdb != 0 {
            rec.space_pdb = space_pdb;
        }
        if space_id != 0 {
            rec.space_id = space_id;
        }
        if rec.size == 0 {
            return Some(status::OK);
        }
        // The reservation was made with the pre-binding `space_pdb`; once the root is applied
        // `record_dma_map` cannot replace it in place, so release it first.
        self.classes.cancel_dma_map(rec.client, rec.dma, rec.va);
        match self.classes.record_dma_map(rec) {
            Ok(Some(old)) => {
                if let Some(old_backing) = old.phys_backing {
                    self.classes.unpin_and_release_backing(
                        os,
                        engine,
                        old.phys_gpu,
                        old.phys_size,
                        old_backing,
                    );
                }
                Some(status::OK)
            }
            Ok(None) => Some(status::OK),
            Err(rec_st) => {
                let undo = if !engine.has_engine() {
                    status::OK
                } else if rec.space_pdb != 0 {
                    engine.unmap_space_checked(
                        rec.gpu,
                        rec.space_pdb,
                        rec.space_id,
                        rec.va,
                        rec.size,
                        rec.dma_sparse,
                    )
                } else {
                    engine.unmap_default_vram_checked(rec.gpu, rec.va, rec.size, rec.dma_sparse)
                };
                self.finish_abort_post_dma_map(
                    os,
                    engine,
                    rec,
                    dma_va_slot,
                    true,
                    undo == status::OK,
                );
                Some(if undo == status::OK { rec_st } else { undo })
            }
        }
    }

    /// Cleans up any deferred GA10x DMA map when `post_map_memory_dma` fails (PTE write failure,
    /// FB flush timeout, or TLB invalidation timeout), or when an escape exits without committing.
    /// Never leaves a live `DmaMapRecord` for the failed request.
    #[inline(never)]
    pub fn abort_pending_post_dma_map(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        space_pdb: u64,
        space_id: u64,
        touched_ptes: bool,
        retired_ok: bool,
    ) {
        let Some(mut rec) = self.pending_post_dma_record.take() else {
            self.pending_post_dma_va_slot = None;
            return;
        };
        let dma_va_slot = self.pending_post_dma_va_slot.take();
        if space_pdb != 0 {
            rec.space_pdb = space_pdb;
        }
        if space_id != 0 {
            rec.space_id = space_id;
        }
        self.finish_abort_post_dma_map(os, engine, rec, dma_va_slot, touched_ptes, retired_ok);
    }

    #[inline(never)]
    fn finish_abort_post_dma_map(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        rec: crate::rmapi::gpu::DmaMapRecord,
        dma_va_slot: Option<(usize, Option<memory::DmaMapping>)>,
        touched_ptes: bool,
        retired_ok: bool,
    ) {
        self.classes.cancel_dma_map(rec.client, rec.dma, rec.va);
        if !touched_ptes {
            if let Some((slot, prev)) = dma_va_slot {
                self.classes.memory.rollback_dma_va(slot, prev);
            }
            if let Some(b) = rec.phys_backing {
                self.classes
                    .unpin_and_release_backing(os, engine, rec.phys_gpu, rec.phys_size, b);
            }
            return;
        }
        let mut retired_ok = retired_ok;
        let mut full_span = rec.size;
        if retired_ok {
            if let Some(old) = self
                .classes
                .find_dma_map(rec.client, rec.dma, rec.memory, rec.va)
            {
                // The post hook rolled back only the written prefix; trailing PTEs of the
                // exact-remapped span still reference `old`'s backing, so retire the full
                // old/new span before consuming `old` and releasing its backing pin.
                full_span = old.size.max(rec.size);
                let space_pdb = if rec.space_pdb != 0 {
                    rec.space_pdb
                } else {
                    old.space_pdb
                };
                let space_id = if rec.space_id != 0 {
                    rec.space_id
                } else {
                    old.space_id
                };
                let st = if !engine.has_engine() {
                    status::OK
                } else if space_pdb != 0 {
                    engine.unmap_space_checked(
                        rec.gpu,
                        space_pdb,
                        space_id,
                        rec.va,
                        full_span,
                        rec.dma_sparse,
                    )
                } else {
                    engine.unmap_default_vram_checked(rec.gpu, rec.va, full_span, rec.dma_sparse)
                };
                retired_ok = st == status::OK;
            }
        }
        if retired_ok {
            if let Some((old, removed_full)) = self
                .classes
                .consume_dma_map(rec.client, rec.dma, rec.memory, rec.va, full_span)
            {
                self.rollback_dma_va_table_after_pending(dma_va_slot, Some(&old));
                if removed_full {
                    if let Some(old_b) = old.phys_backing {
                        self.classes.unpin_and_release_backing(
                            os,
                            engine,
                            old.phys_gpu,
                            old.phys_size,
                            old_b,
                        );
                    }
                }
            } else if let Some((slot, prev)) = dma_va_slot {
                self.classes.memory.rollback_dma_va(slot, prev);
            }
            if let Some(b) = rec.phys_backing {
                self.classes
                    .unpin_and_release_backing(os, engine, rec.phys_gpu, rec.phys_size, b);
            }
            return;
        }
        let existing_live = self
            .classes
            .find_dma_map(rec.client, rec.dma, rec.memory, rec.va);
        let pending_rec = crate::rmapi::gpu::DmaMapRecord {
            client: if rec.dma_sparse { rec.client } else { 0 },
            dma: if rec.dma_sparse { rec.dma } else { 0 },
            memory: 0,
            resolved_mem: 0,
            size: existing_live.map_or(rec.size, |o| o.size.max(rec.size)),
            pending_cleanup: true,
            ..rec
        };
        match self.classes.record_dma_map(pending_rec) {
            Ok(Some(old)) => {
                self.rollback_dma_va_table_after_pending(dma_va_slot, Some(&old));
                if let Some(old_b) = old.phys_backing {
                    self.classes.unpin_and_release_backing(
                        os,
                        engine,
                        old.phys_gpu,
                        old.phys_size,
                        old_b,
                    );
                }
            }
            Ok(None) => {
                self.rollback_dma_va_table_after_pending(dma_va_slot, existing_live.as_ref());
            }
            Err(_) => {
                self.rollback_dma_va_table_after_pending(dma_va_slot, None);
            }
        }
    }

    pub fn check_mem_mapper_dma_ownership(
        &self,
        client: u32,
        dma: u32,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        range: core::ops::Range<u64>,
    ) -> Result<(), NvStatus> {
        if !range.is_empty()
            && self.classes.has_overlapping_dma_map_in_space(
                client,
                dma,
                gpu,
                space_pdb,
                space_id,
                range.start,
                range.end,
                false,
            )
        {
            return Err(status::INVALID_ARGUMENT);
        }
        Ok(())
    }

    /// Reserves the cleanup record and pins the backing before a Memory Mapper MAP writes PTEs.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn admit_mem_mapper_dma_map(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        client: u32,
        dma: u32,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        va: u64,
        size: u64,
        phys_gpu: u32,
        phys_size: u64,
        phys_backing: Backing,
    ) -> Result<MemMapperMapPin, NvStatus> {
        let end = va.checked_add(size).ok_or(status::INVALID_ARGUMENT)?;
        if self
            .classes
            .has_overlapping_quarantined_va(gpu, space_pdb, space_id, va, end)
        {
            return Err(status::INVALID_ARGUMENT);
        }
        if size != 0
            && self.classes.has_overlapping_dma_map_in_space(
                client, dma, gpu, space_pdb, space_id, va, end, true,
            )
        {
            self.retry_overlapping_pending_dma_cleanups(
                os, engine, client, dma, gpu, space_pdb, space_id, va, size,
            );
            if self.classes.has_overlapping_dma_map_in_space(
                client, dma, gpu, space_pdb, space_id, va, end, true,
            ) {
                return Err(status::BUSY_RETRY);
            }
        }
        self.check_mem_mapper_dma_ownership(client, dma, gpu, space_pdb, space_id, va..end)?;
        let record = DmaMapRecord {
            client,
            dma,
            memory: 0,
            resolved_mem: 0,
            gpu,
            space_pdb,
            space_id,
            va,
            size,
            phys_gpu,
            phys_size,
            phys_backing: Some(phys_backing),
            pending_cleanup: true,
            hw_mapped: false,
            mem_mapper_cleanup: true,
            dma_sparse: false,
        };
        let slot = self
            .classes
            .reserve_unconfirmed_dma_map(record)
            .ok_or(status::NO_MEMORY)?;
        if !self.classes.memory.pin_export(phys_gpu, phys_backing) {
            self.classes.discard_unconfirmed_dma_map(slot);
            return Err(status::NO_MEMORY);
        }
        Ok(MemMapperMapPin { slot, phys_size })
    }

    #[inline(never)]
    pub fn release_mem_mapper_map_pin(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        pin: MemMapperMapPin,
    ) {
        let (gpu, backing) = self.classes.unconfirmed_dma_map_backing(pin.slot);
        self.classes.discard_unconfirmed_dma_map(pin.slot);
        self.classes
            .unpin_and_release_backing(os, engine, gpu, pin.phys_size, backing);
    }

    /// Completes a checked MAP and transfers the pin if rollback remains unconfirmed.
    #[inline(never)]
    pub fn complete_mem_mapper_dma_map(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        pin: MemMapperMapPin,
        dma_sparse: bool,
        outcome: Result<(), (NvStatus, u64, bool)>,
    ) -> Result<bool, u32> {
        if let Err((_, touched, false)) = outcome {
            self.record_unconfirmed_dma_map(os, engine, pin, touched, dma_sparse);
        } else {
            self.release_mem_mapper_map_pin(os, engine, pin);
        }
        super::mem_mapper::classify_mm_map_result(
            outcome.map_err(|(st, _, confirmed)| (st, confirmed)),
        )
    }

    /// Transfers the pre-acquired pin to the part of the reserved range touched by a failed MAP.
    #[inline(never)]
    pub fn record_unconfirmed_dma_map(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        pin: MemMapperMapPin,
        size: u64,
        dma_sparse: bool,
    ) {
        if size == 0 {
            self.release_mem_mapper_map_pin(os, engine, pin);
            return;
        }
        self.classes
            .commit_unconfirmed_dma_map(pin.slot, size, dma_sparse);
    }

    /// Retires pending Memory Mapper ranges and pins for a session being torn down.
    /// Set `hardware_quiesced` only once the old translations are unreachable. Otherwise,
    /// each pin stays owned by its recovery record until a checked unmap succeeds.
    #[inline(never)]
    pub fn recover_mem_mapper_map_pins(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        gpu: u32,
        hardware_quiesced: bool,
    ) {
        let mut inactive = NoEngine;
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine: if hardware_quiesced {
                &mut inactive
            } else {
                engine
            },
            nested: &mut [],
        };
        bound.recover_mem_mapper_map_pins(gpu, hardware_quiesced);
    }

    #[inline(never)]
    fn map_dma_backing_to_engine(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        plan: &DmaMapExecPlan,
    ) -> Result<NvStatus, NvStatus> {
        let backing = plan.mem.backing;
        engine.clear_last_map_unconfirmed(plan.gpu);
        let st = match backing {
            Backing::System {
                pages,
                gpu_cacheable,
                shared,
                pte_kind,
                ..
            } => {
                if let Ok((pte_kind, read_only, volatile)) = memory::resolve_mapping_pte_attrs(
                    plan.turing_plus,
                    plan.flags,
                    plan.kind_override,
                    true,
                    gpu_cacheable,
                    pte_kind,
                    plan.virt_kind,
                ) {
                    engine.map_space_sysmem_with_flags(
                        plan.gpu,
                        plan.space_pdb,
                        plan.va_aligned,
                        pages,
                        plan.mem_off_aligned / 0x1000,
                        plan.map_len.div_ceil(0x1000),
                        pte_kind,
                        // shared pages and a GPU's RUSD buffer (written by GSP-RM) map read-only
                        read_only || shared || self.classes.rusd.is_buffer(plan.mem.gpu, pages),
                        volatile,
                        plan.dma_sparse,
                    )
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            Backing::UserPages { pages, .. } => {
                if let Ok((pte_kind, read_only, volatile)) = memory::resolve_mapping_pte_attrs(
                    plan.turing_plus,
                    plan.flags,
                    plan.kind_override,
                    true,
                    false,
                    0,
                    plan.virt_kind,
                ) {
                    engine.map_space_sysmem_with_flags(
                        plan.gpu,
                        plan.space_pdb,
                        plan.va_aligned,
                        pages,
                        plan.mem_off_aligned / 0x1000,
                        plan.map_len.div_ceil(0x1000),
                        pte_kind,
                        read_only,
                        volatile,
                        plan.dma_sparse,
                    )
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            Backing::Video { pte_kind, .. } => {
                if let Ok((kind, read_only, volatile)) = memory::resolve_mapping_pte_attrs(
                    plan.turing_plus,
                    plan.flags,
                    plan.kind_override,
                    false,
                    true,
                    pte_kind,
                    plan.virt_kind,
                ) {
                    if (plan.va_aligned & 0xfff) != 0 || (plan.mem_off_aligned & 0xfff) != 0 {
                        status::INVALID_ARGUMENT
                    } else if plan.map_len_aligned != 0
                        && plan
                            .va_aligned
                            .checked_add(plan.map_len_aligned - 1)
                            .is_none()
                    {
                        status::NO_MEMORY
                    } else if let Backing::Video {
                        offset,
                        scatter_id: 0,
                        ..
                    } = backing
                    {
                        engine.map_space_vram_with_flags(
                            plan.gpu,
                            plan.space_pdb,
                            plan.va_aligned,
                            offset.saturating_add(plan.mem_off_aligned),
                            plan.map_len,
                            kind,
                            read_only,
                            volatile,
                            plan.dma_sparse,
                        )
                    } else {
                        return self
                            .map_dma_video_scatter(os, engine, plan, kind, read_only, volatile);
                    }
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            _ => status::INVALID_ARGUMENT,
        };
        Ok(st)
    }

    #[inline(never)]
    fn retire_failed_touched_exact_remap(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        plan: &DmaMapExecPlan,
        old: crate::rmapi::gpu::DmaMapRecord,
        map_status: NvStatus,
    ) -> NvStatus {
        let full_span = old.size.max(plan.map_len_aligned);
        let undo = if !engine.has_engine() {
            status::OK
        } else if plan.space_pdb != 0 {
            engine.unmap_space_checked(
                plan.gpu,
                plan.space_pdb,
                plan.space_id,
                plan.va_aligned,
                full_span,
                plan.dma_sparse,
            )
        } else {
            engine.unmap_default_vram_checked(plan.gpu, plan.va_aligned, full_span, plan.dma_sparse)
        };
        self.classes
            .cancel_dma_map(plan.client, plan.dma, plan.va_aligned);
        if undo == status::OK {
            let _ = self
                .classes
                .consume_dma_map(old.client, old.dma, old.memory, old.va, old.size);
            self.rollback_dma_va_table_after_pending(plan.dma_va_slot, Some(&old));
            if let Some(old_b) = old.phys_backing {
                self.classes.unpin_and_release_backing(
                    os,
                    engine,
                    old.phys_gpu,
                    old.phys_size,
                    old_b,
                );
            }
            self.classes.unpin_and_release_backing(
                os,
                engine,
                plan.phys_gpu,
                plan.size,
                plan.mem.backing,
            );
            return map_status;
        }
        // Full-span retirement failed. Because `!failed_unconfirmed` already confirmed the new
        // backing's partial prefix was rolled back and TLB-invalidated, demote `old` in place
        // (zero allocation) so `old`'s full span and backing pin remain quarantined until drain
        // confirms unmap, and release the new backing's temporary pin.
        let _ = self
            .classes
            .demote_dma_map_pending(&old, full_span, engine.has_engine());
        self.rollback_dma_va_table_after_pending(plan.dma_va_slot, Some(&old));
        self.classes.unpin_and_release_backing(
            os,
            engine,
            plan.phys_gpu,
            plan.size,
            plan.mem.backing,
        );
        undo
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn map_dma_video_scatter(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        plan: &DmaMapExecPlan,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<NvStatus, NvStatus> {
        if (plan.map_len_aligned & 0xfff) != 0 {
            return Ok(status::INVALID_ARGUMENT);
        }
        if let Err(st) = self.classes.memory.visit_video_range(
            &plan.mem,
            plan.mem_off_aligned,
            plan.map_len_aligned,
            |cur, phys, chunk| {
                if (cur & 0xfff) != 0 || (phys & 0xfff) != 0 || (chunk & 0xfff) != 0 {
                    Err(status::INVALID_ARGUMENT)
                } else {
                    Ok(())
                }
            },
        ) {
            return Ok(st);
        }
        let prep_st = engine.prepare_space_map(
            plan.gpu,
            plan.space_pdb,
            plan.va_aligned,
            plan.map_len_aligned,
        );
        if prep_st != status::OK {
            return Ok(prep_st);
        }
        let result = self.map_prepared_video_scatter(os, engine, plan, kind, read_only, volatile);
        engine.finish_space_map(plan.gpu, plan.space_pdb, result == Ok(status::OK));
        result
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn map_prepared_video_scatter(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        plan: &DmaMapExecPlan,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<NvStatus, NvStatus> {
        let existing_live =
            self.classes
                .find_dma_map(plan.client, plan.dma, plan.handle, plan.va_aligned);
        let mut mapped_bytes = 0u64;
        let mut failed_extent_len = 0u64;
        match self.classes.memory.visit_video_range(
            &plan.mem,
            plan.mem_off_aligned,
            plan.map_len_aligned,
            |cur, phys, chunk| {
                let dst_va = plan.va_aligned.checked_add(cur).ok_or(status::NO_MEMORY)?;
                let seg_len = chunk.min(plan.map_len.saturating_sub(cur));
                let st = engine.map_space_vram_with_flags(
                    plan.gpu,
                    plan.space_pdb,
                    dst_va,
                    phys,
                    seg_len,
                    kind,
                    read_only,
                    volatile,
                    plan.dma_sparse,
                );
                if st == status::OK {
                    mapped_bytes = mapped_bytes.saturating_add(chunk);
                    Ok(())
                } else {
                    failed_extent_len = chunk;
                    Err(st)
                }
            },
        ) {
            Ok(()) => Ok(status::OK),
            Err(st) => {
                let failed_unconfirmed = engine.take_last_map_unconfirmed(plan.gpu);
                let failed_touched = engine.take_last_map_touched_ptes(plan.gpu);
                if let Some(old) = existing_live {
                    if mapped_bytes == 0 && !failed_unconfirmed && !failed_touched {
                        return Ok(st);
                    }
                    if mapped_bytes == 0 && !failed_unconfirmed && failed_touched {
                        let err = self.retire_failed_touched_exact_remap(os, engine, plan, old, st);
                        return Err(err);
                    }
                    // Failed exact remap that already touched PTEs: retire the FULL old/new span
                    // so untouched trailing extents (e.g. extent 2 of 3) are never orphaned and
                    // both old & new backing pins are reconciled cleanly.
                    let full_span = old.size.max(plan.map_len_aligned);
                    let undo = if !engine.has_engine() {
                        status::OK
                    } else if plan.space_pdb != 0 {
                        engine.unmap_space_checked(
                            plan.gpu,
                            plan.space_pdb,
                            plan.space_id,
                            plan.va_aligned,
                            full_span,
                            plan.dma_sparse,
                        )
                    } else {
                        engine.unmap_default_vram_checked(
                            plan.gpu,
                            plan.va_aligned,
                            full_span,
                            plan.dma_sparse,
                        )
                    };
                    self.classes
                        .cancel_dma_map(plan.client, plan.dma, plan.va_aligned);
                    if undo == status::OK {
                        let _ = self
                            .classes
                            .consume_dma_map(old.client, old.dma, old.memory, old.va, old.size);
                        self.rollback_dma_va_table_after_pending(plan.dma_va_slot, Some(&old));
                        if let Some(old_b) = old.phys_backing {
                            self.classes.unpin_and_release_backing(
                                os,
                                engine,
                                old.phys_gpu,
                                old.phys_size,
                                old_b,
                            );
                        }
                        self.classes.unpin_and_release_backing(
                            os,
                            engine,
                            plan.phys_gpu,
                            plan.size,
                            plan.mem.backing,
                        );
                        return Err(st);
                    }
                    let pending_rec =
                        Self::pending_dma_record(plan, engine, plan.va_aligned, full_span);
                    match self.classes.record_dma_map(pending_rec) {
                        Ok(Some(superseded)) => {
                            self.rollback_dma_va_table_after_pending(
                                plan.dma_va_slot,
                                Some(&superseded),
                            );
                            if let Some(old_b) = superseded.phys_backing {
                                self.classes.unpin_and_release_backing(
                                    os,
                                    engine,
                                    superseded.phys_gpu,
                                    superseded.phys_size,
                                    old_b,
                                );
                            }
                        }
                        Ok(None) => {
                            self.rollback_dma_va_table_after_pending(plan.dma_va_slot, Some(&old));
                        }
                        Err(_) => {
                            self.rollback_dma_va_table_after_pending(plan.dma_va_slot, None);
                        }
                    }
                    return Err(undo);
                }
                if mapped_bytes > 0 {
                    let undo = if !engine.has_engine() {
                        status::OK
                    } else if plan.space_pdb != 0 {
                        engine.unmap_space_checked(
                            plan.gpu,
                            plan.space_pdb,
                            plan.space_id,
                            plan.va_aligned,
                            mapped_bytes,
                            plan.dma_sparse,
                        )
                    } else {
                        engine.unmap_default_vram_checked(
                            plan.gpu,
                            plan.va_aligned,
                            mapped_bytes,
                            plan.dma_sparse,
                        )
                    };
                    if undo != status::OK {
                        let pending_len = mapped_bytes.saturating_add(if failed_unconfirmed {
                            failed_extent_len
                        } else {
                            0
                        });
                        self.classes
                            .cancel_dma_map(plan.client, plan.dma, plan.va_aligned);
                        let _ = self.classes.record_dma_map(Self::pending_dma_record(
                            plan,
                            engine,
                            plan.va_aligned,
                            pending_len,
                        ));
                        if let Some((slot, prev)) = plan.dma_va_slot {
                            self.classes.memory.rollback_dma_va(slot, prev);
                        }
                        return Err(undo);
                    }
                }
                if failed_unconfirmed {
                    let unconfirmed_va = plan.va_aligned.saturating_add(mapped_bytes);
                    let unconfirmed_len = if failed_extent_len != 0 {
                        failed_extent_len
                    } else {
                        plan.map_len_aligned.saturating_sub(mapped_bytes)
                    };
                    if unconfirmed_len != 0 {
                        self.classes
                            .cancel_dma_map(plan.client, plan.dma, plan.va_aligned);
                        let _ = self.classes.record_dma_map(Self::pending_dma_record(
                            plan,
                            engine,
                            unconfirmed_va,
                            unconfirmed_len,
                        ));
                        if let Some((slot, prev)) = plan.dma_va_slot {
                            self.classes.memory.rollback_dma_va(slot, prev);
                        }
                        return Err(st);
                    }
                }
                Ok(st)
            }
        }
    }

    /// The pending-cleanup record left when a DMA map must stay visible to a
    /// deferred scrub after the engine mapping was rolled back. `va`/`size`
    /// describe the range that still needs cleaning; sparse maps retain their
    /// client/dma so the scrub can find the object.
    fn pending_dma_record(
        plan: &DmaMapExecPlan,
        engine: &dyn Engine,
        va: u64,
        size: u64,
    ) -> crate::rmapi::gpu::DmaMapRecord {
        crate::rmapi::gpu::DmaMapRecord {
            client: if plan.dma_sparse { plan.client } else { 0 },
            dma: if plan.dma_sparse { plan.dma } else { 0 },
            memory: 0,
            resolved_mem: 0,
            gpu: plan.gpu,
            space_pdb: plan.space_pdb,
            space_id: plan.space_id,
            va,
            size,
            phys_gpu: plan.phys_gpu,
            phys_size: plan.size,
            phys_backing: Some(plan.mem.backing),
            pending_cleanup: true,
            hw_mapped: engine.has_engine(),
            mem_mapper_cleanup: false,
            dma_sparse: plan.dma_sparse,
        }
    }

    #[inline(never)]
    fn record_pending_dma_cleanup(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        plan: &DmaMapExecPlan,
    ) {
        let existing_live =
            self.classes
                .find_dma_map(plan.client, plan.dma, plan.handle, plan.va_aligned);
        self.classes
            .cancel_dma_map(plan.client, plan.dma, plan.va_aligned);
        match self.classes.record_dma_map(Self::pending_dma_record(
            plan,
            engine,
            plan.va_aligned,
            plan.map_len_aligned,
        )) {
            Ok(Some(old)) => {
                self.rollback_dma_va_table_after_pending(plan.dma_va_slot, Some(&old));
                if let Some(old_backing) = old.phys_backing {
                    self.classes.unpin_and_release_backing(
                        os,
                        engine,
                        old.phys_gpu,
                        old.phys_size,
                        old_backing,
                    );
                }
            }
            Ok(None) => {
                self.rollback_dma_va_table_after_pending(plan.dma_va_slot, existing_live.as_ref());
            }
            Err(_) => {
                self.rollback_dma_va_table_after_pending(plan.dma_va_slot, None);
            }
        }
    }

    #[inline(never)]
    fn finish_map_memory_dma(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        top: &mut [u8],
        plan: &DmaMapExecPlan,
    ) -> NvStatus {
        let rollback_va_table = |this: &mut Self| {
            if let Some((slot, prev)) = plan.dma_va_slot {
                this.classes.memory.rollback_dma_va(slot, prev);
            }
        };
        let st = match self.map_dma_backing_to_engine(os, engine, plan) {
            Ok(st) => st,
            Err(early) => return early,
        };
        let backing = plan.mem.backing;
        if st == status::OK {
            top[0x30..0x38].copy_from_slice(&plan.out_va.to_le_bytes());
            if plan.map_len_aligned != 0 {
                let record = crate::rmapi::gpu::DmaMapRecord {
                    client: plan.client,
                    dma: plan.dma,
                    memory: plan.handle,
                    resolved_mem: plan.mem_h,
                    gpu: plan.gpu,
                    space_pdb: plan.space_pdb,
                    space_id: plan.space_id,
                    va: plan.va_aligned,
                    size: plan.map_len_aligned,
                    phys_gpu: plan.phys_gpu,
                    phys_size: plan.size,
                    phys_backing: Some(backing),
                    pending_cleanup: false,
                    hw_mapped: engine.has_engine(),
                    mem_mapper_cleanup: false,
                    dma_sparse: plan.dma_sparse,
                };
                if engine.defers_dma_map_commit(plan.gpu) {
                    self.pending_post_dma_record = Some(record);
                    self.pending_post_dma_va_slot = plan.dma_va_slot;
                    return status::OK;
                }
                match self.classes.record_dma_map(record) {
                    Ok(Some(old)) => {
                        if let Some(old_backing) = old.phys_backing {
                            self.classes.unpin_and_release_backing(
                                os,
                                engine,
                                old.phys_gpu,
                                old.phys_size,
                                old_backing,
                            );
                        }
                    }
                    Ok(None) => {}
                    Err(rec_st) => {
                        let undo = if !engine.has_engine() {
                            status::OK
                        } else if plan.space_pdb != 0 {
                            engine.unmap_space_checked(
                                plan.gpu,
                                plan.space_pdb,
                                plan.space_id,
                                plan.va_aligned,
                                plan.map_len_aligned,
                                plan.dma_sparse,
                            )
                        } else {
                            engine.unmap_default_vram_checked(
                                plan.gpu,
                                plan.va_aligned,
                                plan.map_len_aligned,
                                plan.dma_sparse,
                            )
                        };
                        if undo == status::OK {
                            self.classes.unpin_and_release_backing(
                                os,
                                engine,
                                plan.phys_gpu,
                                plan.size,
                                backing,
                            );
                            self.classes
                                .cancel_dma_map(plan.client, plan.dma, plan.va_aligned);
                            rollback_va_table(self);
                            return rec_st;
                        } else {
                            self.record_pending_dma_cleanup(os, engine, plan);
                            return undo;
                        }
                    }
                }
            }
        } else {
            if plan.map_len_aligned != 0 {
                let failed_unconfirmed = engine.take_last_map_unconfirmed(plan.gpu);
                let failed_touched = engine.take_last_map_touched_ptes(plan.gpu);
                if failed_unconfirmed {
                    self.record_pending_dma_cleanup(os, engine, plan);
                } else if failed_touched {
                    let existing_live = self.classes.find_dma_map(
                        plan.client,
                        plan.dma,
                        plan.handle,
                        plan.va_aligned,
                    );
                    if let Some(old) = existing_live {
                        return self.retire_failed_touched_exact_remap(os, engine, plan, old, st);
                    }
                    rollback_va_table(self);
                    self.classes.unpin_and_release_backing(
                        os,
                        engine,
                        plan.phys_gpu,
                        plan.size,
                        backing,
                    );
                } else {
                    rollback_va_table(self);
                    self.classes.unpin_and_release_backing(
                        os,
                        engine,
                        plan.phys_gpu,
                        plan.size,
                        backing,
                    );
                }
                self.classes
                    .cancel_dma_map(plan.client, plan.dma, plan.va_aligned);
            } else {
                rollback_va_table(self);
            }
        }
        st
    }

    /// `NV_ESC_RM_UNMAP_MEMORY_DMA` (`_nv000665rm`, NVOS47_PARAMETERS, 48 bytes).
    fn unmap_memory_dma(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &[u8],
    ) -> NvStatus {
        let client = word(top, 0);
        if self.server.client_owner(client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        let dma = word(top, 8);
        let memory = word(top, 12);
        let in_va = quad(top, 0x18);
        let size = quad(top, 0x20);
        let (va_space_handle, virt_range) =
            match self.classes.memory.find(client, dma).map(|m| m.backing) {
                Some(Backing::Virtual { space, range, .. }) => (space, range),
                _ => (0, None),
            };
        let raw_va = match virt_range {
            Some(range) => {
                if in_va >= range.base && in_va <= range.last {
                    in_va
                } else {
                    let Some(c) = range.base.checked_add(in_va) else {
                        return status::INVALID_ARGUMENT;
                    };
                    c
                }
            }
            None => in_va,
        };
        let va = raw_va & !0xfff;
        let intra = raw_va & 0xfff;
        let req_size_for_table = if size != 0 {
            intra.saturating_add(size)
        } else {
            0
        };
        let Some(rec) = self.classes.find_dma_map(client, dma, memory, va) else {
            return match self.classes.memory.take_dma_va(
                client,
                va_space_handle,
                dma,
                memory,
                va,
                req_size_for_table,
            ) {
                Ok(Some(_)) => status::OK,
                Ok(None) | Err(_) if memory == 0 => status::OK,
                Ok(None) => status::OBJECT_NOT_FOUND,
                Err(st) => st,
            };
        };
        let unmap_size = if size != 0 {
            let Some(span) = size.checked_add(intra) else {
                return status::INVALID_ARGUMENT;
            };
            let Some(aligned) = span.div_ceil(0x1000).checked_mul(0x1000) else {
                return status::INVALID_ARGUMENT;
            };
            aligned.min(rec.size)
        } else {
            rec.size
        };
        if unmap_size != 0 {
            if va
                .checked_add(unmap_size)
                .is_none_or(|end| end > crate::mmu::v2_map::VA_LIMIT)
            {
                return status::INVALID_ARGUMENT;
            }
            if engine.has_engine() || rec.hw_mapped {
                let st = if rec.space_pdb != 0 {
                    engine.unmap_space_checked(
                        rec.gpu,
                        rec.space_pdb,
                        rec.space_id,
                        va,
                        unmap_size,
                        rec.dma_sparse,
                    )
                } else {
                    engine.unmap_default_vram_checked(rec.gpu, va, unmap_size, rec.dma_sparse)
                };
                if st != status::OK {
                    return st;
                }
            }
        }
        let _ = self.classes.memory.take_dma_va(
            client,
            va_space_handle,
            dma,
            rec.memory,
            va,
            req_size_for_table,
        );
        if let Some((removed_rec, removed_full)) = self
            .classes
            .consume_dma_map(client, dma, rec.memory, va, unmap_size)
        {
            if removed_full {
                if let Some(b) = removed_rec.phys_backing {
                    self.classes.unpin_and_release_backing(
                        os,
                        engine,
                        removed_rec.phys_gpu,
                        removed_rec.phys_size,
                        b,
                    );
                }
            }
        }
        status::OK
    }

    /// `NV_ESC_RM_VID_HEAP_CONTROL` (`0x4a`, `NVOS32_PARAMETERS` 0xb8 bytes, status at `+0x14`):
    /// matches `RmDeprecatedVidHeapControl` (`rmapi_deprecated_vidheapctrl.c`, 580.126.09).
    #[inline(never)]
    fn vid_heap_control(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &mut [u8],
    ) -> NvStatus {
        if top.len() < 0xb8 {
            return status::INVALID_PARAM_STRUCT;
        }
        let h_root = word(top, 0x00);
        let h_parent = word(top, 0x04);
        let func = word(top, 0x08);
        let h_vaspace = word(top, 0x0c);
        let ivc_heap = i16::from_le_bytes([top[0x10], top[0x11]]);
        if self.server.client_owner(h_root) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        if ivc_heap > 0 {
            return status::NOT_SUPPORTED;
        }
        const FLAG_HANDLE_PROVIDED: u32 = 0x0000_4000;
        const FLAG_USE_BEGIN_END: u32 = 0x0002_0000;
        const FLAG_VIRTUAL: u32 = 0x0008_0000;

        match func {
            // NVOS32_FUNCTION_ALLOC_SIZE (2), ALLOC_TILED_PITCH_HEIGHT (6), ALLOC_SIZE_RANGE (14)
            2 | 6 | 14 => {
                let mut block = [0u8; memory::PARAMS];
                let flags = word(top, 0x34);
                let (
                    attr_off,
                    format_off,
                    compr_off,
                    zcull_off,
                    stride_off,
                    size_off,
                    align_off,
                    off_off,
                    lim_off,
                    addr_off,
                    rlo_off,
                    rhi_off,
                    attr2_off,
                    ctag_off,
                    numa_off,
                ) = match func {
                    // NVOS32_PARAMETERS::data.AllocSize
                    2 => {
                        set_word(&mut block, 12, word(top, 0x4c)); // width
                        set_word(&mut block, 16, word(top, 0x50)); // height
                        (
                            0x38, 0x3c, 0x40, 0x44, 0x48, 0x58, 0x60, 0x68, 0x70, 0x78, 0x80, 0x88,
                            0x90, 0x94, 0x98,
                        )
                    }
                    // NVOS32_PARAMETERS::data.AllocTiledPitchHeight (580 nvos.h):
                    // height@0x38, pitch@0x3c, attr@0x40, width@0x44, format@0x48,
                    // comprCovg@0x4c, zcullCovg@0x50, partitionStride@0x54, size@0x58...
                    6 => {
                        let height = word(top, 0x38);
                        let pitch = word(top, 0x3c);
                        set_word(&mut block, 16, height);
                        set_word(&mut block, 20, pitch);
                        set_word(&mut block, 12, word(top, 0x44)); // width
                        (
                            0x40, 0x48, 0x4c, 0x50, 0x54, 0x58, 0x60, 0x68, 0x70, 0x78, 0x80, 0x88,
                            0x90, 0x94, 0x98,
                        )
                    }
                    // NVOS32_PARAMETERS::data.AllocSizeRange
                    _ => (
                        0x38, 0x3c, 0x40, 0x44, 0x48, 0x50, 0x58, 0x60, 0x68, 0x80, 0x70, 0x78,
                        0x88, 0x8c, 0x90,
                    ),
                };
                let attr = word(top, attr_off);
                let req_size = if func == 6 {
                    let s = quad(top, size_off);
                    if s != 0 {
                        s
                    } else {
                        let height = word(top, 0x38);
                        let pitch = (word(top, 0x3c) as i32).max(0) as u32;
                        u64::from(height).saturating_mul(u64::from(pitch))
                    }
                } else {
                    quad(top, size_off)
                };
                set_word(&mut block, 0, word(top, 0x28)); // owner
                set_word(&mut block, 4, word(top, 0x30)); // type
                set_word(&mut block, 8, flags);
                set_word(&mut block, 24, attr);
                set_word(&mut block, 32, word(top, format_off)); // format
                set_word(&mut block, 36, word(top, compr_off)); // comprCovg
                set_word(&mut block, 40, word(top, zcull_off)); // zcullCovg
                set_word(&mut block, 108, h_vaspace);
                let attr2 = word(top, attr2_off);
                set_word(&mut block, 28, attr2);
                set_quad(&mut block, 64, req_size);
                set_quad(&mut block, 72, quad(top, align_off));
                set_quad(&mut block, 80, quad(top, off_off));
                set_quad(&mut block, 88, quad(top, lim_off));
                set_quad(&mut block, 96, quad(top, addr_off));
                if func == 14 || (flags & FLAG_USE_BEGIN_END) != 0 {
                    set_quad(&mut block, 48, quad(top, rlo_off));
                    set_quad(&mut block, 56, quad(top, rhi_off));
                }
                set_word(&mut block, 104, word(top, ctag_off));
                set_word(&mut block, 120, word(top, numa_off));
                set_word(top, stride_off, 256); // partitionStride = 256

                let h_mem = if (flags & FLAG_HANDLE_PROVIDED) != 0 {
                    word(top, 0x2c)
                } else {
                    0
                };
                let class = if (flags & FLAG_VIRTUAL) != 0 {
                    memory::CLASS_VIRTUAL
                } else if ((attr >> 25) & 3) == 0 {
                    memory::CLASS_VIDEO
                } else {
                    memory::CLASS_SYSTEM
                };
                let mut req = Alloc {
                    root: h_root,
                    parent: h_parent,
                    new: h_mem,
                    class,
                    flags: 0,
                };
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                let st = self
                    .server
                    .alloc(caller, &mut req, true, &mut block, &mut bound);
                let out_attr = word(&block, 24);
                let mut out_fmt = word(&block, 32);
                // On Turing+ (GSP-RM) GPUs, choose exact uncompressed VRAM PTE kind matching
                // 580.178.04 `memmgrChooseKind_TU102` / `memmgrChooseKindZ_TU102`.
                if st == status::OK
                    && matches!(class, memory::CLASS_VIDEO | memory::CLASS_VIRTUAL)
                    && (out_fmt == 0 || out_fmt == 0xfe)
                {
                    let is_turing_plus = self
                        .classes
                        .find(h_root, h_parent)
                        .and_then(|d| self.gpus.facts_mut(d.gpu_id))
                        .is_some_and(|f| f.uses_gsp_rm());
                    if is_turing_plus {
                        let chosen = u32::from(crate::rmapi::gpu::choose_turing_vram_kind(
                            word(top, 0x30),
                            out_attr,
                        ));
                        out_fmt = chosen;
                        if let Some(obj) = self.classes.memory.find_mut(h_root, req.new) {
                            match &mut obj.backing {
                                Backing::Video { pte_kind, .. }
                                | Backing::Virtual { pte_kind, .. } => {
                                    *pte_kind = chosen as u8;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                set_word(top, 0x2c, req.new);
                set_quad(top, 0x18, 0); // total
                set_quad(top, 0x20, 0); // free
                if func == 6 {
                    set_word(top, 0x3c, word(&block, 20)); // pitch
                }
                set_quad(top, size_off, quad(&block, 64));
                set_quad(top, off_off, quad(&block, 80));
                set_word(top, attr_off, out_attr); // attr
                set_word(top, attr2_off, word(&block, 28)); // attr2
                set_word(top, format_off, out_fmt); // format
                set_quad(top, lim_off, quad(&block, 88));
                set_quad(top, addr_off, quad(&block, 96));
                set_word(top, compr_off, word(&block, 36)); // comprCovg
                set_word(top, zcull_off, word(&block, 40)); // zcullCovg
                set_word(top, ctag_off, word(&block, 104));
                st
            }
            // NVOS32_FUNCTION_FREE (3): data.Free { owner(+0x28), hMemory(+0x2c), flags(+0x30) }.
            // NVOS32_FUNCTION_HW_FREE (20): data.HwFree { hResourceHandle(+0x28), flags(+0x2c) }.
            3 | 20 => {
                let Some(h_mem) = vid_heap_free_handle(top) else {
                    return status::INVALID_ARGUMENT; // FREE without FREE_HANDLE_PROVIDED
                };
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                self.server.free(caller, h_root, h_mem, &mut bound).status
            }
            // NVOS32_FUNCTION_INFO (5): total(+0x18), free(+0x20), Info { attr(+0x28), offset(+0x30), size(+0x38), base(+0x40) }.
            5 => {
                let Some(entry) = self.classes.find(h_root, h_parent) else {
                    return status::INVALID_OBJECT_PARENT;
                };
                let gpu_id = entry.gpu_id;
                let alloc_bytes = match self
                    .classes
                    .memory
                    .video_allocated_bytes_with_engine(engine, gpu_id)
                {
                    Ok(b) => b,
                    Err(st) => return st,
                };
                let Some(gpu) = self.gpus.facts_mut(gpu_id) else {
                    return status::INVALID_STATE;
                };
                let video_region = gpu.video;
                if let Some(region) = video_region {
                    let tot = if region.base <= region.last {
                        region.last.saturating_sub(region.base).saturating_add(1)
                    } else {
                        0
                    };
                    let ext = memory::Extent {
                        base: region.base,
                        last: region.last,
                    };
                    let (used, largest_sz, largest_base) = match self
                        .classes
                        .memory
                        .video_heap_stats_with_base_and_engine(engine, gpu_id, ext)
                    {
                        Ok(stats) => stats,
                        Err(st) => return st,
                    };
                    set_quad(top, 0x18, tot);
                    set_quad(top, 0x20, tot.saturating_sub(used));
                    set_quad(top, 0x30, largest_base);
                    set_quad(top, 0x38, largest_sz);
                    set_quad(top, 0x40, region.base);
                    return status::OK;
                }
                let Some(bars) = gpu.bars else {
                    return status::NOT_SUPPORTED;
                };
                let mut fb_params = [0u8; 52];
                set_word(&mut fb_params, 0, 6);
                set_word(&mut fb_params, 4, 0x16); // HEAP_FREE
                set_word(&mut fb_params, 12, 0x09); // HEAP_SIZE
                set_word(&mut fb_params, 20, 0x10); // FB_TAX_SIZE_KB
                set_word(&mut fb_params, 28, 0x11); // HEAP_BASE_KB
                set_word(&mut fb_params, 36, 0x12); // LARGEST_FREE_REGION_SIZE_KB
                set_word(&mut fb_params, 44, 0x13); // LARGEST_FREE_REGION_BASE_KB
                let usable_vram = gpu.vram_total_bytes;
                let st = crate::rmapi::gpu::fb_info_v2_for_gpu(
                    gpu,
                    &bars,
                    usable_vram,
                    alloc_bytes,
                    &mut fb_params,
                );
                if st != status::OK {
                    return st;
                }
                let free_b = u64::from(word(&fb_params, 8)) << 10;
                let size_b = u64::from(word(&fb_params, 16)) << 10;
                let tax_b = u64::from(word(&fb_params, 24)) << 10;
                let base_b = u64::from(word(&fb_params, 32)) << 10;
                let largest_sz_b = u64::from(word(&fb_params, 40)) << 10;
                let largest_base_b = u64::from(word(&fb_params, 48)) << 10;
                set_quad(top, 0x18, size_b.saturating_add(tax_b));
                set_quad(top, 0x20, free_b);
                set_quad(top, 0x30, largest_base_b);
                set_quad(top, 0x38, largest_sz_b);
                set_quad(top, 0x40, base_b);
                status::OK
            }
            // NVOS32_FUNCTION_ALLOC_OS_DESCRIPTOR (27): translates to NV01_MEMORY_SYSTEM_OS_DESCRIPTOR (0x71).
            27 => {
                let flags = word(top, 0x30);
                let h_mem = if (flags & FLAG_HANDLE_PROVIDED) != 0 {
                    word(top, 0x28)
                } else {
                    0
                };
                let mut block = [0u8; memory::OS_DESCRIPTOR_PARAMS];
                set_word(&mut block, 0, word(top, 0x2c)); // type
                set_word(&mut block, 4, flags);
                set_word(&mut block, 8, word(top, 0x34)); // attr
                set_word(&mut block, 12, word(top, 0x38)); // attr2
                set_quad(&mut block, 16, quad(top, 0x40)); // descriptor
                set_quad(&mut block, 24, quad(top, 0x48)); // limit
                set_word(&mut block, 32, word(top, 0x50)); // descriptorType
                let mut req = Alloc {
                    root: h_root,
                    parent: h_parent,
                    new: h_mem,
                    class: memory::CLASS_OS_DESCRIPTOR,
                    flags: 0,
                };
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                let st = self
                    .server
                    .alloc(caller, &mut req, true, &mut block, &mut bound);
                set_word(top, 0x28, req.new);
                st
            }
            _ => status::NOT_SUPPORTED,
        }
    }

    /// `NV_ESC_RM_ALLOC_MEMORY` (`_nv000636rm` -> `_nv000736rm` -> `_nv015905rm` +
    /// `_nv054155rm`, NVOS02_PARAMETERS_WITH_FD, 56 bytes) for `0x3e` (system) or `0x40`
    /// (video) memory: converts NVOS02 into `NV_MEMORY_ALLOCATION_PARAMS`, allocates, and
    /// when `class == 0x3e` and mapping is requested (`flags >> 30 == 0`), maps and attaches
    /// the mmap context on `fd` (`top[48..52]`).
    #[inline(never)]
    fn alloc_legacy_memory(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &mut [u8],
    ) -> NvStatus {
        let (root, parent, new, class, flags) = (
            word(top, 0),
            word(top, 4),
            word(top, 8),
            word(top, 12),
            word(top, 16),
        );
        // `_rmAllocMemoryLocalPrivileged` (`0x3f`): requires `NVOS02_FLAGS_ALLOC_NONE`
        // (`(flags >> 16) & 3 == 1`), writes `limit = 0xffff_ffff`, allocates class `0x3f`.
        if class == 0x3f {
            if ((flags >> 16) & 3) != 1 {
                return status::INVALID_FLAGS;
            }
            top[24..32].fill(0);
            top[32..40].copy_from_slice(&0xffff_ffffu64.to_le_bytes());
            let mut alloc = Alloc {
                root,
                parent,
                new,
                class: 0x3f,
                flags: 0,
            };
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os,
                engine,
                nested: &mut [],
            };
            let rc = self
                .server
                .alloc(caller, &mut alloc, false, &mut [], &mut bound);
            if rc == status::OK {
                set_word(top, 8, alloc.new);
            }
            return rc;
        }
        // `_rmAllocMemoryLocalUser` (`0x40` with `NVOS02_FLAGS_ALLOC_NONE`, REA `0x133050`):
        // tries `0xc2` (24-byte params) first; on `NV_ERR_INSUFFICIENT_PERMISSIONS` (`0x1b`,
        // non-admin caller), falls back to `_rmAllocGetHeapSize` + class `0x70`
        // (`NV01_MEMORY_VIRTUAL`, 24-byte params with `hVASpace = 0xffffffff` at `+0x10`)
        // and writes `limit = fb_length - 1`.
        if class == memory::CLASS_VIDEO && ((flags >> 16) & 3) == 1 {
            top[24..32].fill(0);
            let mut p = [0u8; 24];
            let mut alloc = Alloc {
                root,
                parent,
                new,
                class: 0xc2,
                flags: 0,
            };
            let result = {
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                self.server
                    .alloc(caller, &mut alloc, true, &mut p, &mut bound)
            };
            if result == status::OK {
                set_word(top, 8, alloc.new);
                let fb_len = quad(&p, 0);
                top[32..40].copy_from_slice(&fb_len.saturating_sub(1).to_le_bytes());
                return result;
            }
            if result == status::INSUFFICIENT_PERMISSIONS {
                return self.alloc_local_user(os, engine, caller, top);
            }
            return result;
        }
        let loc_field = (flags >> 8) & 0xf;
        let loc_ok = if class == memory::CLASS_SYSTEM {
            loc_field == 0
        } else {
            loc_field == 0 || loc_field == 2
        };
        if !loc_ok || ((flags >> 16) & 3) == 1 {
            return status::INVALID_FLAGS;
        }
        let limit = quad(top, 32);
        let size = limit.saturating_add(1);
        let mut block = [0u8; memory::PARAMS];
        set_word(&mut block, 0, 0x7368_696d);
        if (flags & 0x80000) != 0 {
            set_word(&mut block, 4, 0xd);
        }
        let location = if class == memory::CLASS_SYSTEM {
            1u32 << 25
        } else {
            0u32
        };
        let physicality = if (flags >> 4) & 0xf == 0 {
            2u32 << 27
        } else {
            1u32 << 27
        };
        let coherency = match (flags >> 12) & 0xf {
            0 => 0u32,
            1 => 1u32 << 29,
            2 => 2u32 << 29,
            3 => 3u32 << 29,
            4 => 4u32 << 29,
            5 => 5u32 << 29,
            _ => return status::INVALID_FLAGS,
        };
        set_word(&mut block, 24, location | physicality | coherency);
        let mut attr2 = if (flags & 0x40000) == 0 { 8u32 } else { 4u32 };
        if (flags & 0x100000) != 0 {
            attr2 |= 0x10000;
        }
        if (flags & 0x200000) != 0 {
            attr2 |= 0x400000;
        }
        if (flags & 0x400000) != 0 {
            attr2 |= 0x800000;
        }
        if (flags & 0x8000000) != 0 {
            attr2 |= 0x80000000;
        }
        match (flags >> 25) & 3 {
            1 => attr2 |= 0x2000000,
            2 => attr2 |= 0x4000000,
            _ => {}
        }
        set_word(&mut block, 28, attr2);
        if (flags & 0x80000) != 0 {
            set_word(&mut block, 8, 0x2000000);
        }
        block[64..72].copy_from_slice(&size.to_le_bytes());
        block[88..96].copy_from_slice(&limit.to_le_bytes());
        top[24..32].fill(0);
        let mut alloc = Alloc {
            root,
            parent,
            new,
            class,
            flags: 0,
        };
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        let result = self
            .server
            .alloc(caller, &mut alloc, true, &mut block, &mut bound);
        if result != status::OK {
            return result;
        }
        top[32..40].copy_from_slice(&block[88..96]);
        if class != memory::CLASS_SYSTEM || (flags >> 30) != 0 {
            return status::OK;
        }
        let Some(object) = self.classes.memory.find(root, new) else {
            return status::INVALID_STATE;
        };
        let Backing::System { pages, .. } = object.backing else {
            return status::OK;
        };
        if !self.classes.memory.mapping_room() {
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os,
                engine,
                nested: &mut [],
            };
            let _ = self.server.free(caller, root, alloc.new, &mut bound);
            return status::INSUFFICIENT_RESOURCES;
        }
        if caller.is_kernel() {
            let address = match os.kernel_map_va(object.gpu, pages, 0, size) {
                Ok(address) => address,
                Err(status) => {
                    let mut bound = Bound {
                        classes: &mut self.classes,
                        gpus: &mut self.gpus,
                        os,
                        engine,
                        nested: &mut [],
                    };
                    let _ = self.server.free(caller, root, alloc.new, &mut bound);
                    return status;
                }
            };
            top[24..32].copy_from_slice(&address.to_le_bytes());
            let _ = self.classes.memory.add_mapping(memory::Mapping {
                client: root,
                memory: alloc.new,
                gpu: object.gpu,
                address,
                video: false,
                kernel: true,
                phys_only: false,
                kernel_io: false,
                userd_cookie: 0,
                bar1_cookie: 0,
            });
            return status::OK;
        }
        let address = match os.user_map(pages, 0, 0, size, 3) {
            Ok(address) => address,
            Err(status) => {
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                let _ = self.server.free(caller, root, alloc.new, &mut bound);
                return status;
            }
        };
        top[24..32].copy_from_slice(&address.to_le_bytes());
        let base = address & !0xfff;
        let Some(page_index) = os.match_offset(pages, base) else {
            os.user_unmap(pages, address);
            top[24..32].fill(0);
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os,
                engine,
                nested: &mut [],
            };
            let _ = self.server.free(caller, root, alloc.new, &mut bound);
            return status::OBJECT_NOT_FOUND;
        };
        let descriptor = word(top, 48) as i32;
        let ctx_status = os.add_context(&MappingContext {
            descriptor,
            protection: 3,
            pages,
            page_index,
            address,
            size,
            offset: 0,
            area_base: base,
            area_size: ((address & 0xfff) + size).div_ceil(0x1000) * 0x1000,
            caching: 6,
        });
        if ctx_status != status::OK {
            os.user_unmap(pages, address);
            top[24..32].fill(0);
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os,
                engine,
                nested: &mut [],
            };
            let _ = self.server.free(caller, root, alloc.new, &mut bound);
            return ctx_status;
        }
        let _ = self.classes.memory.add_mapping(memory::Mapping {
            client: root,
            memory: alloc.new,
            gpu: object.gpu,
            address,
            video: false,
            kernel: false,
            phys_only: false,
            kernel_io: false,
            userd_cookie: 0,
            bar1_cookie: 0,
        });
        status::OK
    }

    /// `NV_ESC_RM_ALLOC_CONTEXT_DMA2` (`_nv000644rm` -> `RmDeprecatedAllocContextDma`,
    /// NVOS39_PARAMETERS, 56 bytes).
    fn alloc_context_dma2(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &mut [u8],
    ) -> NvStatus {
        let h_client = word(top, 0);
        if self.server.client_owner(h_client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        let h_subdev = word(top, 4);
        let h_new = word(top, 8);
        let h_class = word(top, 12);
        let flags = word(top, 16);
        let h_memory = word(top, 24);
        let offset = quad(top, 32);
        let limit = quad(top, 40);
        let Some(mem_obj) = self.server.object(h_client, h_memory) else {
            return status::OBJECT_NOT_FOUND;
        };
        let h_parent = mem_obj.parent;
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        if mem_obj.class == 0x70 {
            let mut vparams = [0u8; 24];
            set_quad(&mut vparams, 0, offset);
            set_quad(&mut vparams, 8, limit);
            let source_space = match bound
                .classes
                .memory
                .find(h_client, h_memory)
                .map(|m| m.backing)
            {
                Some(Backing::Virtual { space, .. }) => space,
                _ => 0,
            };
            vparams[16..20].copy_from_slice(&source_space.to_le_bytes());
            let mut req = Alloc {
                root: h_client,
                parent: h_parent,
                new: h_new,
                class: 0x70,
                flags: 0,
            };
            let rc = self
                .server
                .alloc(caller, &mut req, true, &mut vparams, &mut bound);
            set_word(top, 8, req.new);
            rc
        } else {
            let mut block = [0u8; 32];
            set_word(&mut block, 0, h_subdev);
            set_word(&mut block, 4, flags);
            set_word(&mut block, 8, h_memory);
            block[16..24].copy_from_slice(&offset.to_le_bytes());
            block[24..32].copy_from_slice(&limit.to_le_bytes());
            let mut alloc = Alloc {
                root: h_client,
                parent: h_parent,
                new: h_new,
                class: h_class,
                flags: 0,
            };
            let result = self
                .server
                .alloc(caller, &mut alloc, true, &mut block, &mut bound);
            set_word(top, 8, alloc.new);
            result
        }
    }

    /// `NV_ESC_RM_IDLE_CHANNELS` (`_nv000657rm` -> `RmIdleChannels`, NVOS30_PARAMETERS, 56 bytes).
    fn idle_channels(&mut self, caller: &Caller, top: &[u8]) -> NvStatus {
        let client = word(top, 0);
        if self.server.client_owner(client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        let device = word(top, 4);
        let channel = word(top, 8);
        let num_channels = word(top, 12);
        let flags = word(top, 40);
        match (flags >> 4) & 0xf {
            0 => {
                if num_channels == 0 {
                    status::OK
                } else {
                    status::NOT_SUPPORTED
                }
            }
            1 => {
                let Some(dev_entry) = self.classes.find(client, device) else {
                    return status::OBJECT_NOT_FOUND;
                };
                let Some(ch) = self.classes.channels.channel(client, channel) else {
                    return status::OBJECT_NOT_FOUND;
                };
                if ch.gpu != dev_entry.gpu_id {
                    return status::INVALID_OBJECT_PARENT;
                }
                // Single-channel idle wait with the caller timeout (`top + 0x2c`) is not yet wired
                // into `Engine`; fail closed instead of returning an immediate `TIMEOUT` after a
                // no-op `channel_idle`.
                status::NOT_SUPPORTED
            }
            _ => status::INVALID_FLAGS,
        }
    }

    /// `NV_ESC_RM_ALLOC_MEMORY` (`_rmAllocMemoryLocalPrivileged`, NVOS02_PARAMETERS_WITH_FD,
    /// 56 bytes) for `0x3f` (`NV01_MEMORY_LOCAL_PRIVILEGED`, BAR0 register window).
    fn alloc_local_privileged(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &mut [u8],
    ) -> NvStatus {
        let (root, parent, new, flags) = (word(top, 0), word(top, 4), word(top, 8), word(top, 16));
        if ((flags >> 16) & 3) != 1 {
            return status::INVALID_FLAGS;
        }
        top[24..32].fill(0);
        top[32..40].copy_from_slice(&0xffff_ffffu64.to_le_bytes());
        let mut alloc = Alloc {
            root,
            parent,
            new,
            class: memory::CLASS_LOCAL_PRIVILEGED,
            flags: 0,
        };
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        let st = self
            .server
            .alloc(caller, &mut alloc, false, &mut [], &mut bound);
        set_word(top, 8, alloc.new);
        st
    }

    /// `NV_ESC_RM_ALLOC_MEMORY` (`_rmAllocMemoryLocalUser`, NVOS02_PARAMETERS_WITH_FD, 56 bytes)
    /// for `0x40` (`NV01_MEMORY_LOCAL_USER`): returns `*pLimit = heapSize - 1` and allocates a
    /// dummy `NV01_MEMORY_SYSTEM_DYNAMIC` (`0x70`) handle under `parent`.
    fn alloc_local_user(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &mut [u8],
    ) -> NvStatus {
        let (root, parent, new) = (word(top, 0), word(top, 4), word(top, 8));
        if self.server.client_owner(root) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        let Some(entry) = self.classes.find(root, parent) else {
            return status::INVALID_OBJECT_PARENT;
        };
        let gpu_id = entry.gpu_id;
        let alloc_bytes = match self
            .classes
            .memory
            .video_allocated_bytes_with_engine(engine, gpu_id)
        {
            Ok(b) => b,
            Err(st) => return st,
        };
        let Some(gpu) = self.gpus.facts_mut(gpu_id) else {
            return status::INVALID_STATE;
        };
        let Some(bars) = gpu.bars else {
            return status::NOT_SUPPORTED;
        };
        let usable_vram = if gpu.vram_total_bytes != 0 {
            gpu.vram_total_bytes
        } else {
            gpu.video
                .map_or(0, |v| v.last.saturating_add(1).saturating_add(0x2000_0000))
        };
        let mut fb_params = [0u8; 12];
        set_word(&mut fb_params, 0, 1);
        set_word(&mut fb_params, 4, 0x09); // heap size in KiB
        let st = crate::rmapi::gpu::fb_info_v2_for_gpu(
            gpu,
            &bars,
            usable_vram,
            alloc_bytes,
            &mut fb_params,
        );
        if st != status::OK {
            return st;
        }
        let mem_size = u64::from(word(&fb_params, 8)) << 10;
        top[24..32].fill(0);
        let mut virt_params = [0u8; 24];
        set_word(&mut virt_params, 16, 0xffff_ffff);
        let mut alloc = Alloc {
            root,
            parent,
            new,
            class: 0x70,
            flags: 0,
        };
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        let st = self
            .server
            .alloc(caller, &mut alloc, true, &mut virt_params, &mut bound);
        if st == status::OK {
            set_word(top, 8, alloc.new);
            top[32..40].copy_from_slice(&mem_size.saturating_sub(1).to_le_bytes());
        }
        st
    }

    /// `NV_ESC_RM_ALLOC_MEMORY` with class 0x71 (`RmAllocOsDescriptor`): user pages are
    /// pinned and become a memory object. Only the status goes back.
    fn alloc_os_descriptor(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        top: &[u8],
        kernel: bool,
        os_desc: Option<&mut OsDescPin>,
    ) -> NvStatus {
        let (root, parent, new, flags) = (word(top, 0), word(top, 4), word(top, 8), word(top, 16));
        let (address, limit) = (quad(top, 24), quad(top, 32));
        let request = match memory::os_descriptor(flags, address, limit) {
            Ok(request) => request,
            Err(status) => return status,
        };
        if kernel {
            return status::NOT_SUPPORTED;
        }
        // The ioctl is the only user entry and must supply the slot. Only the modeset
        // kernel entry omits it, and that entry returns above.
        let pinned = match os_desc {
            Some(pin) => pin.take(address, request.pages, request.writable),
            None => Err(status::INVALID_STATE),
        };
        // A successful take transfers the token to core. The object keeps it on success
        // and core unpins it on failure. In both cases the ioctl sees taken and skips its unpin.
        let lock = match pinned {
            Ok(lock) => lock,
            Err(status::INVALID_ADDRESS) => {
                // Not pageable memory: an I/O mapping of the process, which this driver
                // does not turn into an object.
                let result = os.lookup_user_io(address, request.pages);
                return if result == status::OK {
                    status::NOT_SUPPORTED
                } else {
                    result
                };
            }
            Err(status) => return status,
        };
        // NV_OS_DESC_MEMORY_ALLOCATION_PARAMS as the original builds it, with the pinned
        // page array as the descriptor (type 1).
        let mut block = [0u8; memory::OS_DESCRIPTOR_PARAMS];
        let coherency = if flags >> 12 & 0xf == 0 { 0 } else { 5 };
        let physicality = if flags >> 4 & 0xf == 0 { 2 } else { 1 };
        set_word(&mut block, 4, 0xc000);
        set_word(
            &mut block,
            8,
            0x200_0000 | coherency << 29 | physicality << 27,
        );
        let read_only = if request.writable { 0 } else { 0xc0_0000 };
        set_word(
            &mut block,
            12,
            if request.gpu_cacheable { 4 } else { 8 }
                | read_only
                | if request.unprotected { 2 << 25 } else { 0 },
        );
        block[16..24].copy_from_slice(&lock.to_le_bytes());
        block[24..32].copy_from_slice(&limit.to_le_bytes());
        set_word(&mut block, 32, 1);
        let pinned = Caller {
            pinned: true,
            ..*caller
        };
        let mut alloc = Alloc {
            root,
            parent,
            new,
            class: memory::CLASS_OS_DESCRIPTOR,
            flags: 0,
        };
        let result = {
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os: &mut *os,
                engine,
                nested: &mut [],
            };
            self.server
                .alloc(&pinned, &mut alloc, true, &mut block, &mut bound)
        };
        if result != status::OK {
            os.unlock_user_pages(lock, request.pages, request.writable);
        }
        result
    }

    /// Runs the escape. `params` is the block [`Self::prepare`] asked for; `os` is the
    /// operating-system side of memory objects. No hardware side for channels exists
    /// ([`NoEngine`]): the channel classes answer NOT_SUPPORTED.
    pub fn execute_with(
        &mut self,
        os: &mut dyn OsMemory,
        call: &Call,
        top: &mut [u8],
        params: &mut [u8],
        writes: &mut UserWrites,
    ) -> i32 {
        self.execute_full(os, &mut NoEngine, call, top, params, &mut [], writes)
    }

    /// [`Self::execute`] with an explicit physical issuing file `file_owner` (distinct from
    /// `call.caller.owner` when `NV_ESC_REGISTER_FD` redirects RM handle checks).
    pub fn execute_with_file_owner(
        &mut self,
        call: &Call,
        file_owner: u64,
        top: &mut [u8],
        params: &mut [u8],
        writes: &mut UserWrites,
    ) -> i32 {
        self.execute_full_with_file_owner(
            &mut NoOs,
            &mut NoEngine,
            call,
            file_owner,
            top,
            params,
            &mut [],
            writes,
            None,
        )
    }

    /// [`Self::execute_with`] with the hardware side of the channel classes and the
    /// nested buffer [`Self::nested_plan`] asked for (empty when it asked for none).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_full(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        call: &Call,
        top: &mut [u8],
        params: &mut [u8],
        nested: &mut [u8],
        writes: &mut UserWrites,
    ) -> i32 {
        self.execute_full_with_file_owner(
            os,
            engine,
            call,
            call.caller.owner,
            top,
            params,
            nested,
            writes,
            None,
        )
    }

    /// [`Self::execute_full`] using `file_owner` (the physical open file) for per-file
    /// version negotiation (`0xd2`) and build-version (`0x101`/`0x13e`) lookups while keeping
    /// `call.caller.owner` (which may be a `NV_ESC_REGISTER_FD` target) for RM handle checks.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_full_with_file_owner(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        call: &Call,
        file_owner: u64,
        top: &mut [u8],
        params: &mut [u8],
        nested: &mut [u8],
        writes: &mut UserWrites,
        os_desc: Option<&mut OsDescPin>,
    ) -> i32 {
        self.execute_full_impl(
            os, engine, call, file_owner, top, params, nested, writes, false, os_desc,
        )
    }

    /// [`Self::execute_full`] for an `rm_kernel_rmapi_op` command of `nvidia-modeset.ko`
    /// (`nv-kernel.o_binary` `rm_kernel_rmapi_op`). The kernel client has no file
    /// descriptor, so `NV_ESC_RM_MAP_MEMORY` produces a kernel mapping instead of a user
    /// mapping context (`rm_create_mmap_context`), as the original's kernel thunk
    /// (`_nv014202rm`) does through its own OS mapping entry point.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_full_kernel(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        call: &Call,
        top: &mut [u8],
        params: &mut [u8],
        nested: &mut [u8],
        writes: &mut UserWrites,
    ) -> i32 {
        self.execute_full_impl(
            os,
            engine,
            call,
            call.caller.owner,
            top,
            params,
            nested,
            writes,
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_full_impl(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        call: &Call,
        file_owner: u64,
        top: &mut [u8],
        params: &mut [u8],
        nested: &mut [u8],
        writes: &mut UserWrites,
        kernel: bool,
        os_desc: Option<&mut OsDescPin>,
    ) -> i32 {
        let Call {
            caller,
            escape,
            control_node,
        } = *call;
        let caller = &caller;
        writes.count = 0;
        match escape {
            // nv.c: both are refused on a device node.
            system::ESC_CARD_INFO if control_node => {
                return inventory::card_info(top, &self.gpus);
            }
            system::ESC_ATTACH_GPUS_TO_FD if control_node => {
                // the attachment belongs to the file the escape came through (`nvlfp`), whatever file it was
                // registered to: its close releases it
                return self.attach_gpus_to_fd(file_owner, top);
            }
            system::ESC_SYS_PARAMS if control_node => {
                return system::sys_params(&mut self.memblock_size, top);
            }
            system::ESC_NUMA_INFO if !control_node => {
                return system::numa_info(self.memblock_size, top);
            }
            system::ESC_WAIT_OPEN_COMPLETE => {
                return system::wait_open_complete(top);
            }
            system::ESC_CHECK_VERSION_STR if control_node => {
                return self.check_version_str_for_pid(file_owner, caller.pid, top);
            }
            system::ESC_CARD_INFO
            | system::ESC_ATTACH_GPUS_TO_FD
            | system::ESC_SYS_PARAMS
            | system::ESC_NUMA_INFO
            | system::ESC_CHECK_VERSION_STR => {
                return EINVAL;
            }
            // rm_ioctl handles the OS event escapes itself, on either node kind; the
            // record remembers the calling file. Enforce client ownership/same-PID/admin
            // so one process cannot hijack or destroy another process's OS events.
            event::ESC_ALLOC_OS_EVENT => {
                if top.len() != event::ESCAPE_BYTES {
                    return EINVAL;
                }
                let client = word(top, 0);
                if caller.pid != 0 && !caller.admin {
                    let allowed = self.server.client_owner(client) == Some(caller.owner)
                        || self.server.client_pid(client) == Some(caller.pid);
                    if !allowed {
                        set_word(top, 12, status::INVALID_CLIENT.0);
                        return 0;
                    }
                }
                return match self.classes.events.alloc_os_event(caller.owner, top) {
                    Ok(()) => 0,
                    Err(_) => EINVAL,
                };
            }
            event::ESC_FREE_OS_EVENT => {
                if top.len() != event::ESCAPE_BYTES {
                    return EINVAL;
                }
                let client = word(top, 0);
                if caller.pid != 0 && !caller.admin {
                    let allowed = self.server.client_owner(client) == Some(caller.owner)
                        || self.server.client_pid(client) == Some(caller.pid);
                    if !allowed {
                        set_word(top, 12, status::INVALID_CLIENT.0);
                        return 0;
                    }
                }
                return match self
                    .classes
                    .events
                    .free_os_event(caller.owner, caller.admin, top)
                {
                    Ok(()) => 0,
                    Err(_) => EINVAL,
                };
            }
            _ => {}
        }
        let class = if escape == escape::RM_ALLOC && top.len() >= 16 {
            word(top, 12)
        } else {
            0
        };
        let class = match escape::route(escape, top.len(), control_node, class) {
            // rm_ioctl's non-zero result becomes -EINVAL; the block is untouched.
            Route::Fail(_) => return EINVAL,
            Route::Accept { class, .. } => class,
        };
        let result: NvStatus = match escape {
            escape::RM_ALLOC => {
                let legacy = top.len() == 0x20;
                // A memory class allocated through NV_ESC_RM_ALLOC carries
                // NV_MEMORY_ALLOCATION_PARAMS. Its constructor derives the attribute words
                // from the request's flags (`_nv015907rm` -> `_nv000741rm`) instead of
                // trusting the caller's `attr`/`attr2`. A kernel client (nvidia-modeset)
                // leaves display-engine values there, so translate them the way the
                // constructor does before `system_memory`/`video_memory` read the block.
                let derived = if kernel
                    && !legacy
                    && matches!(class, memory::CLASS_SYSTEM | memory::CLASS_VIDEO)
                {
                    // The kernel adapter may hand an empty/undersized block when
                    // the caller's parameter pointer is null. Never index it
                    // before the constructor's own size validation.
                    if params.len() < memory::PARAMS {
                        Err(status::INVALID_PARAM_STRUCT)
                    } else {
                        memory::derive_attrs(params, class, word(params, 8))
                    }
                } else {
                    Ok(())
                };
                let mut request = Alloc {
                    root: word(top, 0),
                    parent: word(top, 4),
                    new: word(top, 8),
                    class,
                    flags: if legacy { 0 } else { word(top, 36) },
                };
                // rmapiFixupAllocParams: an Event-class request gets its source handle,
                // and possibly another class and parent, before the server sees it.
                let is_event = |class: u32| {
                    resources::lookup(class).is_some_and(|descriptor| {
                        descriptor.internal_class == event::EVENT_CLASS_ID
                    })
                };
                let fixed = match derived {
                    Err(st) => st,
                    Ok(()) if is_event(class) => event::fixup(
                        request.root,
                        &mut request.parent,
                        &mut request.class,
                        params,
                        &is_event,
                    ),
                    Ok(()) => status::OK,
                };
                // a shadow RUSD buffer's 620 layout is offered to R620 userspace only (`rusd::Table::r620_caller`)
                let r620_rusd = class == rusd::CLASS
                    && self.userspace_from_r620_for_caller(
                        file_owner,
                        caller.owner,
                        caller.pid,
                        None,
                    );

                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                bound.classes.rusd.r620_caller = r620_rusd;
                let result = if fixed == status::OK {
                    self.server
                        .alloc(caller, &mut request, quad(top, 16) != 0, params, &mut bound)
                } else {
                    fixed
                };
                bound.classes.rusd.r620_caller = false;
                if result == status::OK {
                    self.record_client_object_gpus(request.root, request.new);
                }
                set_word(top, 8, request.new);
                set_word(top, 12, class);
                result
            }
            escape::RM_FREE => {
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                let client_h = word(top, 0);
                let obj_h = word(top, 8);
                let rm_group = bound
                    .classes
                    .channels
                    .channel(client_h, obj_h)
                    .map_or(0, |ch| ch.rm_group);
                let freed = self.server.free(caller, client_h, obj_h, &mut bound);
                if freed.status == status::OK {
                    self.gpu_nice.remove_object(client_h, obj_h);
                    if rm_group != 0 {
                        self.gpu_nice.remove_tsg(client_h, rm_group);
                    }
                    if !freed.client {
                        let server = &self.server;
                        self.gpu_nice
                            .prune_client_tsgs(client_h, |h| server.object(client_h, h).is_some());
                    }
                }
                // A freed client's OS events are purged (`_nv054153rm`).
                if freed.client && freed.status == status::OK {
                    self.gpu_nice.remove_client(client_h);
                    self.classes.events.purge_client(client_h);
                }
                freed.status
            }
            escape::RM_CONTROL
                if self
                    .cache_request(&control_request(top))
                    .is_some_and(|(method, key)| {
                        params.len() == method.param_size as usize
                            && key.is_some_and(|key| {
                                self.cache.get(key, method, caller.admin, params)
                            })
                    }) =>
            {
                status::OK
            }
            escape::RM_CONTROL => {
                let request = control_request(top);
                let result = self.control(
                    os, engine, caller, file_owner, &request, params, nested, writes,
                );
                if result == status::OK {
                    // The key is taken after the handler, as the original stores at
                    // copy-out; an object without a GPU attribute stores nothing.
                    if let Some((method, Some(key))) = self.cache_request(&request) {
                        self.cache.set(key, method, params);
                    }
                }
                result
            }
            // NV_ESC_STATUS_CODE (0xd1): the 12-byte block is its own request and reply
            // — domain/bus/slot at 0/4/5, the adapter state word at 8. The original
            // answers a PCI-address miss at the rm_ioctl level (`nv_get_adapter_state`
            // -> 0x1f, block untouched; oracle record), and the state word reads
            // NV_ERR_INVALID_STATE until the device node opens and NV_OK after it
            // (stock 580.159 recording: 0x40 before the open of /dev/nvidia0, 0x0
            // after — reports/vfio-guest-0000_29_00_0-stock.log).
            escape::STATUS_CODE => {
                let domain = word(top, 0);
                let Some(gpu) = self.gpus.find_by_pci(domain, top[4], top[5]) else {
                    return EINVAL;
                };
                if gpu.attached.is_some() {
                    status::OK
                } else {
                    status::INVALID_STATE
                }
            }
            escape::RM_DUP_OBJECT => self.dup_object(os, engine, caller, top),
            escape::RM_SHARE => self.share_object(caller, top),
            escape::RM_MAP_MEMORY => self.map_memory(os, caller, top),
            escape::RM_UNMAP_MEMORY => self.unmap_memory(os, caller, top),
            0x57 => self.map_memory_dma(os, engine, caller, top),
            0x58 => self.unmap_memory_dma(os, engine, caller, top),
            escape::RM_UPDATE_DEVICE_MAPPING_INFO => self.update_mapping(caller, top),
            escape::RM_ALLOC_MEMORY if word(top, 12) == memory::CLASS_OS_DESCRIPTOR => {
                self.alloc_os_descriptor(os, engine, caller, top, kernel, os_desc)
            }
            escape::RM_ALLOC_MEMORY if word(top, 12) == memory::CLASS_LOCAL_PRIVILEGED => {
                let st = self.alloc_local_privileged(os, engine, caller, top);
                if st == status::OK {
                    self.record_client_object_gpus(word(top, 0), word(top, 8));
                }
                st
            }
            escape::RM_ALLOC_MEMORY if word(top, 12) == 0x70 => {
                // NV01_MEMORY_SYSTEM_DYNAMIC (`_rmAllocMemorySystemDynamic`, 580.126.09).
                let mut dyn_params = [0u8; 24];
                set_word(&mut dyn_params, 16, 0xffff_ffff);
                let mut alloc = Alloc {
                    root: word(top, 0),
                    parent: word(top, 4),
                    new: word(top, 8),
                    class: 0x70,
                    flags: 0,
                };
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                let rc = self
                    .server
                    .alloc(caller, &mut alloc, true, &mut dyn_params, &mut bound);
                if rc == status::OK {
                    self.record_client_object_gpus(alloc.root, alloc.new);
                    set_word(top, 8, alloc.new);
                    top[32..40].copy_from_slice(&0xffff_ffff_ffff_ffffu64.to_le_bytes());
                }
                rc
            }
            escape::RM_ALLOC_MEMORY
                if matches!(
                    word(top, 12),
                    memory::CLASS_SYSTEM | 0x3f | memory::CLASS_VIDEO
                ) =>
            {
                let st = self.alloc_legacy_memory(os, engine, caller, top);
                if st == status::OK {
                    self.record_client_object_gpus(word(top, 0), word(top, 8));
                }
                st
            }
            escape::RM_ALLOC_MEMORY => status::INVALID_CLASS,
            // 0x28 NV_ESC_RM_ALLOC_OBJECT (`_nv000637rm`): NVOS05_PARAMETERS { hRoot, hParent, hNew, hClass, status }.
            escape::RM_ALLOC_OBJECT => {
                let mut req = Alloc {
                    root: word(top, 0),
                    parent: word(top, 4),
                    new: word(top, 8),
                    class: word(top, 12),
                    flags: 0,
                };
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                let rc = self
                    .server
                    .alloc(caller, &mut req, false, &mut [], &mut bound);
                if rc == status::OK {
                    self.record_client_object_gpus(req.root, req.new);
                }
                set_word(top, 8, req.new);
                rc
            }
            // 0x4a NV_ESC_RM_VID_HEAP_CONTROL (`RmDeprecatedVidHeapControl`): NVOS32_PARAMETERS (0xb8 B, status at +0x14).
            escape::RM_VID_HEAP_CONTROL => {
                let st = self.vid_heap_control(os, engine, caller, top);
                if st == status::OK {
                    let h_root = word(top, 0);
                    let h_parent = word(top, 4);
                    self.record_client_object_gpus(h_root, h_parent);
                    self.record_client_object_gpus(h_root, word(top, 40));
                    self.record_client_object_gpus(h_root, word(top, 44));
                }
                st
            }
            // 0x4d NV_ESC_RM_ACCESS_REGISTRY (`_nv054151rm`): NVOS38_PARAMETERS (0x48 B, status at +0x40).
            escape::RM_ACCESS_REGISTRY => {
                let h_client = word(top, 0);
                if self.server.client_owner(h_client) != Some(caller.owner) {
                    status::INVALID_CLIENT
                } else {
                    status::OBJECT_NOT_FOUND
                }
            }
            // 0x41 NV_ESC_RM_IDLE_CHANNELS (`_nv000657rm`): NVOS30_PARAMETERS (0x38 B, status at +0x30).
            escape::RM_IDLE_CHANNELS => self.idle_channels(caller, top),
            // 0x54 NV_ESC_RM_ALLOC_CONTEXT_DMA2 (`RmDeprecatedAllocContextDma`): NVOS39_PARAMETERS (0x38 B, status at +0x30).
            escape::RM_ALLOC_CONTEXT_DMA2 => {
                let st = self.alloc_context_dma2(os, engine, caller, top);
                if st == status::OK {
                    self.record_client_object_gpus(word(top, 0), word(top, 8));
                }
                st
            }
            // 0x59 NV_ESC_RM_BIND_CONTEXT_DMA (`RmDeprecatedBindContextDma`): NVOS49_PARAMETERS (0x10 B, status at +0x0c).
            // Matches 580 `rmapi_deprecated_misc.c:RmDeprecatedBindContextDma`: promoted
            // `NV01_MEMORY_SYSTEM_DYNAMIC` (0x70) binds silently with OK; `NV01_CONTEXT_DMA` (0x0002)
            // onto same-GPU NvDisplay channels on display-enabled GPUs delegates to
            // `engine.bind_display_context_dma` (returning NOT_SUPPORTED unless a runtime provider
            // completes the hardware bind), while compute channels or headless GPUs return
            // NOT_SUPPORTED and non-channel, cross-GPU, or inconsistent-ancestry handles return
            // INVALID_OBJECT_HANDLE.
            escape::RM_BIND_CONTEXT_DMA => {
                let h_client = word(top, 0);
                let h_channel = word(top, 4);
                let h_ctx_dma = word(top, 8);
                if self.server.client_owner(h_client) != Some(caller.owner) {
                    status::INVALID_CLIENT
                } else {
                    match self.server.object(h_client, h_ctx_dma) {
                        Some(obj) if obj.class == 0x70 => status::OK,
                        Some(obj) if obj.class == 0x0002 => {
                            let is_disp_ch =
                                self.server.object(h_client, h_channel).is_some_and(|ch| {
                                    crate::gpu::display::display_channels::DispChannelClass::from_rm_class(
                                        ch.class,
                                    )
                                    .is_ok()
                                        || matches!(
                                            ch.class,
                                            0xc370
                                                | 0xc570
                                                | 0xc670
                                                | 0xc770
                                                | 0xc970
                                                | 0xca70
                                                | 0xcb70
                                        )
                                });
                            if is_disp_ch {
                                let ctx_gpu =
                                    self.classes.find(h_client, h_ctx_dma).map(|e| e.gpu_id);
                                let ch_gpu = self.classes.find(h_client, h_channel).and_then(|e| {
                                    let anc_gpu = self
                                        .classes
                                        .ancestor_device(h_client, h_channel)
                                        .map(|d| d.gpu_id);
                                    (anc_gpu == Some(e.gpu_id)).then_some(e.gpu_id)
                                });
                                match (ctx_gpu, ch_gpu) {
                                    (Some(a), Some(b)) if a == b => {
                                        if self
                                            .gpus
                                            .facts_mut(a)
                                            .is_some_and(|f| f.allows_display_rm_objects())
                                        {
                                            engine.bind_display_context_dma(
                                                a, h_client, h_channel, h_ctx_dma,
                                            )
                                        } else {
                                            status::NOT_SUPPORTED
                                        }
                                    }
                                    _ => status::INVALID_OBJECT_HANDLE,
                                }
                            } else if self.classes.is_channel(h_client, h_channel) {
                                status::NOT_SUPPORTED
                            } else {
                                status::INVALID_OBJECT_HANDLE
                            }
                        }
                        Some(_) => status::NOT_SUPPORTED,
                        None => status::OBJECT_NOT_FOUND,
                    }
                }
            }
            // Legacy config / I2C escapes (`_nv000638rm`..`_nv000656rm`).
            escape::RM_CONFIG_GET
            | escape::RM_CONFIG_SET
            | escape::RM_CONFIG_GET_EX
            | escape::RM_CONFIG_SET_EX
            | escape::RM_I2C_ACCESS => {
                let h_client = word(top, 0);
                if self.server.client_owner(h_client) != Some(caller.owner) {
                    status::INVALID_CLIENT
                } else {
                    status::NOT_SUPPORTED
                }
            }
            // 0x5f NV_ESC_RM_LOCKLESS_DIAGNOSTIC (0x3c34 B, status at +0x04): admin-only.
            escape::LOCKLESS_DIAGNOSTIC => {
                if !caller.admin {
                    status::INSUFFICIENT_PERMISSIONS
                } else {
                    status::NOT_SUPPORTED
                }
            }
            _ => return EOPNOTSUPP,
        };
        let offset = status_offset(escape, top.len()).expect("routed escapes have a status");
        set_word(top, offset, result.0);
        0
    }

    /// `NV_ESC_RM_CONTROL` on its normal path.
    #[allow(clippy::too_many_arguments)]
    fn control(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        file_owner: u64,
        request: &Control,
        params: &mut [u8],
        nested: &mut [u8],
        writes: &mut UserWrites,
    ) -> NvStatus {
        let mut neg_buf = [0u8; 64];
        let neg_slice = if request.cmd == client::CMD_BUILD_VERSION
            || request.cmd == client::CMD_BUILD_VERSION_V2
        {
            // Select the negotiated version from `file_owner` (the physical issuing file)
            // rather than `caller.owner` (which may be a registered control file) or
            // `request.client`'s owner, while preserving `Server::control_with_version`'s
            // RM handle ownership check on `caller.owner`.
            let len = self.copy_negotiated_version(file_owner, &mut neg_buf);
            (len > 0).then_some(&neg_buf[..len])
        } else {
            None
        };
        if request.object != request.client
            && (server::gsp_host_side_control(request.cmd)
                || crate::rmapi::providers::kernel_rc::is_host_watchdog_control(request.cmd))
            && matches!(
                self.server.control_plan(caller, request),
                ControlPlan::Copy(size) if params.len() == size
            )
        {
            let st = self.ensure_server_host_target(caller, request.client, request.object);
            if st != status::OK {
                return st;
            }
        }
        #[cfg(test)]
        let store = self
            .test_version_store
            .as_ref()
            .unwrap_or(client::global_version_store());
        #[cfg(not(test))]
        let store = client::global_version_store();
        if request.object == request.client
            && request.cmd != memory::CMD_ADDR_SPACE_TYPE
            && request.cmd != 0x275
        {
            if matches!(
                request.cmd,
                CMD_OS_UNIX_EXPORT_OBJECT_TO_FD
                    | CMD_OS_UNIX_IMPORT_OBJECT_FROM_FD
                    | CMD_OS_UNIX_GET_EXPORT_OBJECT_INFO
                    | CMD_OS_UNIX_CREATE_EXPORT_OBJECT_FD
                    | CMD_OS_UNIX_EXPORT_OBJECTS_TO_FD
                    | CMD_OS_UNIX_IMPORT_OBJECTS_FROM_FD
            ) {
                return self.handle_os_unix_fd_control(os, engine, caller, request, params);
            }
            // Commands of the client object read the GPU table and no object state; the id info's IN_USE bit
            // (`gpuIsInUse`, the same in 580 and 615) of the GPU asked for (`gpuId`, +0 in both) comes from the
            // node: a device of a client that is not the kernel's (`_gpuGetUserClientCount` skips
            // `CLIENT_TYPE_KERNEL`) or a file with the GPU attached (`externalKernelClientCount`).
            if matches!(request.cmd, client::CMD_ID_INFO | client::CMD_ID_INFO_V2)
                && params.len() >= 4
            {
                let gpu_id = word(params, 0);
                let server = &self.server;
                let in_use = self.classes.any_device_on(gpu_id, |client| {
                    server.client_owner(client) != Some(server::KERNEL_MODESET_OWNER)
                }) || self
                    .exports
                    .attached_owners
                    .iter()
                    .flatten()
                    .any(|a| a.has(gpu_id));
                self.gpus.set_in_use(gpu_id, in_use);
            }
            self.server.control_with_version(
                caller,
                request,
                params,
                &self.gpus,
                &mut NoObjects,
                writes,
                store,
                neg_slice,
            )
        } else if request.cmd == 0x00da_0001 {
            self.handle_semsurf_ref_memory(caller, request, params)
        } else if matches!(request.cmd, 0x00da_0003..=0x00da_0005) {
            self.handle_semsurf_waiter_control(os, caller, request, params)
        } else if matches!(
            request.cmd,
            crate::rmapi::pid_info::CMD_GET_PIDS | crate::rmapi::pid_info::CMD_GET_PID_INFO
        ) {
            self.handle_pid_control(os, caller, request, params)
        } else {
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os,
                engine,
                nested,
            };
            self.server.control_with_version(
                caller, request, params, &NoSystem, &mut bound, writes, store, neg_slice,
            )
        }
    }

    /// `NV2080_CTRL_CMD_GPU_GET_PIDS` (`0x2080_018d`) and `NV2080_CTRL_CMD_GPU_GET_PID_INFO`
    /// (`0x2080_018e`) on Pre-GSP GPUs (`#354`): answers `nvidia-smi` / NVML process queries
    /// directly from `Server` client PIDs, `GpuClasses` entries, and `memory::Table::video_usage`.
    #[inline(never)]
    fn handle_pid_control(
        &mut self,
        os: &dyn OsMemory,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
    ) -> NvStatus {
        use crate::rmapi::pid_info as pi;
        use crate::rmapi::server::ControlPlan;

        match self.server.control_plan(caller, request) {
            ControlPlan::Done(st) => return st,
            ControlPlan::Copy(_) => {}
        }
        let Some(subdev) = self.classes.find(request.client, request.object) else {
            return status::INVALID_OBJECT_HANDLE;
        };
        if subdev.kind != Kind::Subdevice {
            return status::NOT_SUPPORTED;
        }
        let gpu = subdev.gpu_id;
        match request.cmd {
            pi::CMD_GET_PIDS => {
                let query = match pi::pid_query(params) {
                    Ok(q) => q,
                    Err(st) => return st,
                };
                let mut count = 0usize;
                for entry in self.classes.entries() {
                    if entry.gpu_id != gpu {
                        continue;
                    }
                    let holds = match query {
                        pi::PidQuery::Subdevice => entry.kind == Kind::Subdevice,
                        pi::PidQuery::ChannelObject(class) => {
                            entry.kind == Kind::EngineObject
                                && self
                                    .server
                                    .object(entry.client, entry.handle)
                                    .is_some_and(|obj| obj.class == class)
                        }
                        pi::PidQuery::MpsCompute => {
                            entry.kind == Kind::Subdevice
                                && self
                                    .classes
                                    .entries()
                                    .any(|e| e.client == entry.client && e.kind == Kind::MpsCompute)
                        }
                        pi::PidQuery::Nothing => false,
                    };
                    if holds {
                        // Stock lists a process in the caller's PID namespace only, by
                        // its PID there (`_gpuConvertPid`); 0 (not visible) is skipped.
                        let pid =
                            os.caller_ns_pid(self.server.client_pid(entry.client).unwrap_or(0));
                        count = pi::pids_add(params, count, pid);
                        if count == pi::GET_PIDS_MAX {
                            break;
                        }
                    }
                }
                pi::pids_finish(params, count);
                status::OK
            }
            pi::CMD_GET_PID_INFO => {
                let count = match pi::pid_info_begin(params) {
                    Ok(n) => n,
                    Err(st) => return st,
                };
                let server = &self.server;
                match self
                    .classes
                    .memory
                    .video_usage(gpu, |client, bytes, share| {
                        let pid = os.caller_ns_pid(server.client_pid(client).unwrap_or(0));
                        pi::pid_info_add(params, count, pid, bytes, share);
                    }) {
                    Ok(()) => status::OK,
                    Err(st) => st,
                }
            }
            _ => status::NOT_SUPPORTED,
        }
    }

    /// `NV_SEMAPHORE_SURFACE_CTRL_CMD_REF_MEMORY` (`0x00da_0001`, 8 B, `semsurfCtrlCmdRefMemory_IMPL`):
    /// duplicates the semaphore surface's backing memory object(s) into the caller's client
    /// under the caller's device and writes `(hSemaphoreMem, hMaxSubmittedMem)` to `params[0..8]`.
    #[inline(never)]
    fn handle_semsurf_ref_memory(
        &mut self,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
    ) -> NvStatus {
        if self.server.client_owner(request.client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        if params.len() != 8 {
            return status::INVALID_PARAM_STRUCT;
        }
        let Some(entry) = self.classes.find(request.client, request.object) else {
            return status::OBJECT_NOT_FOUND;
        };
        if entry.kind != Kind::SemaphoreSurface {
            return status::INVALID_OBJECT_HANDLE;
        }
        let Some(rec) = self.classes.find_semsurf(entry.instance) else {
            return status::OK;
        };
        let h_device = match self.classes.find(request.client, entry.parent) {
            Some(p) if p.kind == Kind::Subdevice => p.parent,
            Some(_) => entry.parent,
            None => return status::INVALID_OBJECT_PARENT,
        };
        let orig_sem = word(params, 0);
        let orig_max = word(params, 4);
        if !rec.same_as_sem && rec.max_pin == 0 && orig_max != 0 {
            return NvStatus(0x3b);
        }
        if rec.same_as_sem && orig_max != orig_sem {
            return NvStatus(0x3b);
        }
        let Some(sem_src) = self.classes.memory.find(0, rec.sem_pin) else {
            return status::OBJECT_NOT_FOUND;
        };
        let max_src = if rec.max_pin != 0 {
            self.classes.memory.find(0, rec.max_pin)
        } else {
            None
        };
        let class_for = |b: Backing| match b {
            Backing::System { .. } => memory::CLASS_SYSTEM,
            Backing::Video { .. } => memory::CLASS_VIDEO,
            Backing::UserPages { .. } => memory::CLASS_OS_DESCRIPTOR,
            Backing::Virtual { .. } | Backing::QuarantinedVirtual { .. } => memory::CLASS_VIRTUAL,
            Backing::Register { .. } => 0x3f,
        };
        let mut h_sem = orig_sem;
        let sem_obj = match self.server.alloc_internal_resource(
            request.client,
            h_device,
            &mut h_sem,
            class_for(sem_src.backing),
        ) {
            Ok(o) => o,
            Err(st) => return st,
        };
        let mut mem_copy = sem_src;
        mem_copy.client = sem_obj.client;
        mem_copy.handle = sem_obj.handle;
        mem_copy.duped = true;
        if self.classes.memory.insert(mem_copy).is_err() {
            self.server.remove_resource(sem_obj.client, sem_obj.handle);
            return status::INSUFFICIENT_RESOURCES;
        }
        let sem_entry = crate::rmapi::gpu::Entry {
            client: sem_obj.client,
            handle: sem_obj.handle,
            parent: sem_obj.parent,
            kind: Kind::Memory,
            gpu_id: rec.gpu,
            instance: 0,
            cache_instance: None,
            watchdog: Default::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        };
        if self.classes.insert_entry(sem_entry).is_err() {
            let _ = self.classes.memory.remove(sem_obj.client, sem_obj.handle);
            self.server.remove_resource(sem_obj.client, sem_obj.handle);
            return status::INSUFFICIENT_RESOURCES;
        }
        let h_max = if rec.same_as_sem {
            h_sem
        } else if let Some(max_src) = max_src {
            let mut hm = orig_max;
            let max_obj = match self.server.alloc_internal_resource(
                request.client,
                h_device,
                &mut hm,
                class_for(max_src.backing),
            ) {
                Ok(o) => o,
                Err(st) => {
                    let _ = self.classes.remove_entry(sem_obj.client, sem_obj.handle);
                    let _ = self.classes.memory.remove(sem_obj.client, sem_obj.handle);
                    self.server.remove_resource(sem_obj.client, sem_obj.handle);
                    return st;
                }
            };
            let mut max_copy = max_src;
            max_copy.client = max_obj.client;
            max_copy.handle = max_obj.handle;
            max_copy.duped = true;
            if self.classes.memory.insert(max_copy).is_err() {
                self.server.remove_resource(max_obj.client, max_obj.handle);
                let _ = self.classes.remove_entry(sem_obj.client, sem_obj.handle);
                let _ = self.classes.memory.remove(sem_obj.client, sem_obj.handle);
                self.server.remove_resource(sem_obj.client, sem_obj.handle);
                return status::INSUFFICIENT_RESOURCES;
            }
            let max_entry = crate::rmapi::gpu::Entry {
                client: max_obj.client,
                handle: max_obj.handle,
                parent: max_obj.parent,
                kind: Kind::Memory,
                gpu_id: rec.gpu,
                instance: 0,
                cache_instance: None,
                watchdog: Default::default(),
                resource_locks: [0; 3],
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
            };
            if self.classes.insert_entry(max_entry).is_err() {
                let _ = self.classes.memory.remove(max_obj.client, max_obj.handle);
                self.server.remove_resource(max_obj.client, max_obj.handle);
                let _ = self.classes.remove_entry(sem_obj.client, sem_obj.handle);
                let _ = self.classes.memory.remove(sem_obj.client, sem_obj.handle);
                self.server.remove_resource(sem_obj.client, sem_obj.handle);
                return status::INSUFFICIENT_RESOURCES;
            }
            self.record_client_object_gpus(max_obj.client, max_obj.handle);
            hm
        } else {
            0
        };
        self.record_client_object_gpus(sem_obj.client, sem_obj.handle);
        set_word(params, 0, h_sem);
        set_word(params, 4, h_max);
        status::OK
    }

    /// Host-side `NV_SEMAPHORE_SURFACE` (`0x00da`) waiter and value controls matching 580.178.04
    /// `semsurfCtrlCmdRegisterWaiter_IMPL` (`0x00da_0003`, 32 B),
    /// `semsurfCtrlCmdSetValue_IMPL` (`0x00da_0004`, 16 B), and
    /// `semsurfCtrlCmdUnregisterWaiter_IMPL` (`0x00da_0005`, 24 B).
    #[inline(never)]
    fn handle_semsurf_waiter_control(
        &mut self,
        os: &mut dyn OsMemory,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
    ) -> NvStatus {
        let rd64 = |b: &[u8], off: usize| -> u64 {
            u64::from_le_bytes([
                b[off],
                b[off + 1],
                b[off + 2],
                b[off + 3],
                b[off + 4],
                b[off + 5],
                b[off + 6],
                b[off + 7],
            ])
        };
        if self.server.client_owner(request.client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        let Some(entry) = self.classes.find(request.client, request.object) else {
            return status::OBJECT_NOT_FOUND;
        };
        if entry.kind != Kind::SemaphoreSurface {
            return status::INVALID_OBJECT_HANDLE;
        }
        let Some(rec) = self.classes.find_semsurf(entry.instance) else {
            return status::OBJECT_NOT_FOUND;
        };
        let Some(sem_mem) = self.classes.memory.find(0, rec.sem_pin) else {
            return status::OBJECT_NOT_FOUND;
        };
        let Backing::System { .. } = sem_mem.backing else {
            return status::NOT_SUPPORTED;
        };
        let Some(slot_count) = self.classes.semsurf_slot_count(&rec) else {
            return status::OBJECT_NOT_FOUND;
        };
        match request.cmd {
            // NV_SEMAPHORE_SURFACE_CTRL_CMD_REGISTER_WAITER (32 B):
            // +0x00 index (u64), +0x08 waitValue (u64), +0x10 newValue (u64), +0x18 notificationHandle (u64).
            0x00da_0003 => {
                if params.len() < 32 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let index = rd64(params, 0);
                let wait_val = rd64(params, 8);
                let new_val = rd64(params, 16);
                let notify_handle = rd64(params, 24);
                if index >= slot_count {
                    return NvStatus(0x2c); // NV_ERR_OUT_OF_RANGE
                }
                if new_val != 0 && new_val <= wait_val {
                    return status::INVALID_ARGUMENT;
                }
                let mut callback_fn = 0u64;
                let mut callback_arg = 0u64;
                let mut os_record = 0u64;
                if notify_handle != 0 {
                    if caller.is_kernel() {
                        let Some((f, a)) = os.read_kernel_callback_ex(notify_handle) else {
                            return status::INVALID_ARGUMENT;
                        };
                        if f == 0 {
                            return status::INVALID_ARGUMENT;
                        }
                        callback_fn = f;
                        callback_arg = a;
                    } else {
                        let fd = notify_handle as u32;
                        let Some(rec_os) = self
                            .classes
                            .events
                            .os
                            .iter()
                            .flatten()
                            .find(|o| o.client == request.client && o.fd == fd)
                        else {
                            return status::OBJECT_NOT_FOUND;
                        };
                        os_record = rec_os.serial;
                    }
                }
                let cur = match self.classes.read_semsurf_value(&rec, index, os) {
                    Ok(v) => v,
                    Err(st) => return st,
                };
                if cur >= wait_val {
                    if new_val != 0 && new_val > cur {
                        if let Err(st) = self.classes.write_semsurf_value(&rec, index, new_val, os)
                        {
                            return st;
                        }
                    }
                    // Match 580.178.04 `semsurfCtrlCmdRegisterWaiter_IMPL` (`0x26c4ca..0x26c4d9`):
                    // only return NV_ERR_ALREADY_SIGNALLED (0x7b) when a notification was requested;
                    // auto-value-update-only calls (`notify_handle == 0`) return NV_OK (0).
                    return if notify_handle == 0 {
                        status::OK
                    } else {
                        NvStatus(0x7b) // NV_ERR_ALREADY_SIGNALLED
                    };
                }
                let waiter = crate::rmapi::gpu::SemSurfWaiter {
                    semsurf_id: rec.id,
                    gpu: rec.gpu,
                    client: request.client,
                    handle: request.object,
                    index,
                    wait_val,
                    new_val,
                    notify_handle,
                    callback_fn,
                    callback_arg,
                    os_record,
                    order: 0,
                    threshold_pending: false,
                };
                self.classes.register_semsurf_waiter(&rec, waiter, os)
            }
            // NV_SEMAPHORE_SURFACE_CTRL_CMD_SET_VALUE (16 B):
            // +0x00 index (u64), +0x08 newValue (u64).
            0x00da_0004 => {
                if params.len() < 16 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let index = rd64(params, 0);
                let new_val = rd64(params, 8);
                if index >= slot_count {
                    return NvStatus(0x2c); // NV_ERR_OUT_OF_RANGE
                }
                if let Err(st) = self.classes.write_semsurf_value(&rec, index, new_val, os) {
                    return st;
                }
                status::OK
            }
            // NV_SEMAPHORE_SURFACE_CTRL_CMD_UNREGISTER_WAITER (24 B):
            // +0x00 index (u64), +0x08 waitValue (u64), +0x10 notificationHandle (u64).
            0x00da_0005 => {
                if params.len() < 24 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let index = rd64(params, 0);
                let wait_val = rd64(params, 8);
                let notify_handle = rd64(params, 16);
                if index >= slot_count {
                    return NvStatus(0x2c); // NV_ERR_OUT_OF_RANGE
                }
                if self.classes.remove_semsurf_waiter(
                    request.client,
                    rec.id,
                    index,
                    wait_val,
                    notify_handle,
                ) {
                    self.classes.update_semsurf_threshold(&rec, index, os);
                    status::OK
                } else {
                    status::OBJECT_NOT_FOUND
                }
            }
            _ => status::NOT_SUPPORTED,
        }
    }

    /// `NV_ESC_ATTACH_GPUS_TO_FD` (`nv.c:2525`): validates and attaches GPU IDs to a
    /// `/dev/nvidiactl` file descriptor (once per file).
    #[inline(never)]
    fn attach_gpus_to_fd(&mut self, owner: u64, top: &[u8]) -> i32 {
        if top.is_empty() || !top.len().is_multiple_of(4) || owner == 0 {
            return EINVAL;
        }
        if self
            .exports
            .attached_owners
            .iter()
            .flatten()
            .any(|a| a.owner == owner)
        {
            return EINVAL;
        }
        let mut offset = 0;
        while offset < top.len() {
            let gpu_id = word(top, offset);
            if gpu_id != 0 && self.gpus.instance_of(gpu_id).is_none() {
                return EINVAL;
            }
            offset += 4;
        }
        // the marker first, then one record per distinct GPU; the owner had no record before, so a failed insert
        // drops exactly this call's records
        let attached = &mut self.exports.attached_owners;
        if attached.insert(AttachedFd { owner, gpu_id: 0 }).is_none() {
            return ENOMEM;
        }
        let mut offset = 0;
        while offset < top.len() {
            let gpu_id = word(top, offset);
            if gpu_id != 0
                && !attached
                    .iter()
                    .flatten()
                    .any(|a| a.owner == owner && a.has(gpu_id))
                && attached.insert(AttachedFd { owner, gpu_id }).is_none()
            {
                for slot in attached.iter_mut() {
                    if slot.is_some_and(|a| a.owner == owner) {
                        *slot = None;
                    }
                }
                return ENOMEM;
            }
            offset += 4;
        }
        0
    }

    /// Resolves `h_device` to a GPU `device_instance` for OS_UNIX export controls
    /// (`_nv013833rm`): `h_device == 0` yields `0x20` (`NV0080_MAX_DEVICES`).
    fn export_device_instance(&self, client: u32, h_device: u32) -> Result<u32, NvStatus> {
        if h_device == 0 {
            return Ok(0x20);
        }
        let Some(entry) = self.classes.find(client, h_device) else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        if entry.kind != Kind::Device {
            return Err(status::INVALID_PARAMETER);
        }
        Ok(self
            .gpus
            .instance_of(entry.gpu_id)
            .unwrap_or(entry.instance))
    }

    /// Mirrors a forwarded GSP-RM `0x0080` device (recorded only in `self.classes` by
    /// `on_gsp_legacy_object_alloc`) into `self.server` so `import_resource` and `RM_FREE`
    /// accept `device` as a valid parent.
    fn ensure_server_device(&mut self, caller: &Caller, client: u32, device: u32) -> NvStatus {
        if self.server.resource_meta(client, device).is_none()
            && self
                .classes
                .find(client, device)
                .is_some_and(|e| e.kind == Kind::Device)
        {
            let mut dev_h = device;
            if let Err(st) = self
                .server
                .import_resource(caller, client, client, &mut dev_h, 0x0080, 0xe0ac20, false)
            {
                return st;
            }
        }
        status::OK
    }

    /// Mirrors a forwarded GSP-RM `0x0080` device or `0x2080` subdevice (recorded only in
    /// `self.classes` by `on_gsp_legacy_object_alloc`) into `self.server` so host-side controls
    /// (`server::gsp_host_side_control` and `KernelWatchdog` `0x2080_22xx`) resolve through
    /// `Server::control_plan` and `Server::control_with_version` without reconstructing hardware
    /// objects.
    ///
    /// Liveness: a confirmed forwarded free removes the `classes` entry (`on_gsp_object_free`), so the
    /// control then fails. After an ambiguous free (timeout / 0x65) the entry stays, so a host-side
    /// control still answers for that handle; it is not a liveness proof. The `gsp_host_side_control`
    /// replies are constant for this GPU and host, but `KernelWatchdog` still changes the GPU's watchdog
    /// state through such a handle.
    fn ensure_server_host_target(&mut self, caller: &Caller, client: u32, object: u32) -> NvStatus {
        if self.server.resource_meta(client, object).is_some() {
            return status::OK;
        }
        let Some(entry) = self.classes.find(client, object) else {
            return status::OBJECT_NOT_FOUND;
        };
        match entry.kind {
            Kind::Device => self.ensure_server_device(caller, client, object),
            Kind::Subdevice => {
                let parent_dev = entry.parent;
                let had_parent = self.server.resource_meta(client, parent_dev).is_some();
                if !had_parent
                    && !self
                        .classes
                        .find(client, parent_dev)
                        .is_some_and(|p| p.kind == Kind::Device)
                {
                    return status::INVALID_OBJECT_PARENT;
                }
                let st = self.ensure_server_device(caller, client, parent_dev);
                if st != status::OK {
                    return st;
                }
                let mut sub_h = object;
                if let Err(st) = self.server.import_resource(
                    caller,
                    client,
                    parent_dev,
                    &mut sub_h,
                    crate::rmapi::gpu::CLASS_SUBDEVICE,
                    0x4b01b3,
                    false,
                ) {
                    if !had_parent {
                        self.server.remove_resource(client, parent_dev);
                    }
                    return st;
                }
                status::OK
            }
            _ => status::OK,
        }
    }

    /// Recursively frees `(client, object)` and any locally registered child handles (such as
    /// imported `0x0071` `UserPages` objects) from `self.server`, `self.classes`, and
    /// `self.classes.memory`, releasing any orphaned OS backings through `os`.
    pub fn free_native_subtree(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        client: u32,
        object: u32,
    ) {
        self.gpu_nice.remove_object(client, object);
        if self.server.resource_meta(client, object).is_some() {
            if let Some(owner) = self.server.client_owner(client) {
                let caller = Caller {
                    owner,
                    pid: 0,
                    admin: true,
                    gpu_access: u32::MAX,
                    pinned: false,
                };
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os,
                    engine,
                    nested: &mut [],
                };
                let _ = self.server.free(&caller, client, object, &mut bound);
                return;
            }
        }
        let _ = self.classes.remove_entry(client, object);
        if let Some(mem) = self.classes.memory.remove(client, object) {
            self.classes.release_backing_if_unreferenced(
                os,
                engine,
                mem.gpu,
                mem.size,
                mem.backing,
            );
        }
    }

    /// Registers an externally allocated VRAM range (e.g. `nvidia_rs_modeset.ko` KMS scanout
    /// buffer) under `(client, device, handle)` as a `duped` `0x0040` (`NV01_MEMORY_LOCAL_USER`)
    /// video memory object so `0x3d05` (`EXPORT_OBJECT_TO_FD`) / `0x3d06` (`IMPORT_OBJECT_FROM_FD`)
    /// can share it with Wayland/GBM clients without double-freeing the external VRAM pool.
    #[allow(clippy::too_many_arguments)]
    pub fn register_external_video_memory(
        &mut self,
        client: u32,
        device: u32,
        handle: u32,
        gpu_id: u32,
        offset: u64,
        bytes: u64,
        pte_kind: u8,
    ) -> NvStatus {
        let backing = Backing::Video {
            offset,
            bytes,
            page: 0x1_0000,
            pte_kind,
            scatter_id: 0,
        };
        self.register_external(
            client,
            device,
            handle,
            gpu_id,
            memory::CLASS_VIDEO,
            0xed948f,
            bytes,
            backing,
            true,
        )
    }

    /// Registers externally backed system/DMA pages (e.g. an imported PRIME DMA-BUF
    /// scatterlist wrapped by `nvidia_rs_drm.ko` for `DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY`)
    /// under `(client, device, handle)` as a `0x0071` (`NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`)
    /// `Backing::UserPages` object so `0x3d05` (`EXPORT_OBJECT_TO_FD`) / `0x3d06`
    /// (`IMPORT_OBJECT_FROM_FD`) share its backing and pin its lifetime until both the export FD
    /// and all imported RM handles are released.
    pub fn register_external_user_pages(
        &mut self,
        client: u32,
        device: u32,
        handle: u32,
        gpu_id: u32,
        token: memory::OsToken,
        bytes: u64,
    ) -> NvStatus {
        if bytes == 0 || (bytes & 0xfff) != 0 {
            return status::INVALID_ARGUMENT;
        }
        let backing = Backing::UserPages {
            lock: token,
            pages: token,
            writable: true,
        };
        self.register_external(
            client,
            device,
            handle,
            gpu_id,
            memory::CLASS_OS_DESCRIPTOR,
            0xb3dacd,
            bytes,
            backing,
            false,
        )
    }

    /// The registration both [`Self::register_external_video_memory`] and [`Self::register_external_user_pages`]
    /// do: as an admin caller of the client's owner, the device on the server, the `class` resource under `device`
    /// (`import_resource`, with RM's `internal_class`), then the memory object (`bytes` of `backing`) and its class entry; a table that
    /// is full undoes what was added (`NV_ERR_INSUFFICIENT_RESOURCES`).
    #[allow(clippy::too_many_arguments)]
    fn register_external(
        &mut self,
        client: u32,
        device: u32,
        handle: u32,
        gpu_id: u32,
        class: u32,
        internal_class: u32,
        bytes: u64,
        backing: Backing,
        duped: bool,
    ) -> NvStatus {
        let Some(owner) = self.server.client_owner(client) else {
            return status::INVALID_CLIENT;
        };
        let caller = Caller {
            owner,
            pid: 0,
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let st = self.ensure_server_device(&caller, client, device);
        if st != status::OK {
            return st;
        }
        let mut h = handle;
        if let Err(st) = self.server.import_resource(
            &caller,
            client,
            device,
            &mut h,
            class,
            internal_class,
            false,
        ) {
            return st;
        }
        if self
            .classes
            .memory
            .insert(memory::Object {
                client,
                handle: h,
                gpu: gpu_id,
                size: bytes,
                backing,
                p2p: 0,
                device_read_only: false,
                duped,
            })
            .is_err()
        {
            self.server.remove_resource(client, h);
            return status::INSUFFICIENT_RESOURCES;
        }
        if self
            .classes
            .insert_entry(crate::rmapi::gpu::Entry {
                client,
                handle: h,
                parent: device,
                kind: Kind::Memory,
                gpu_id,
                instance: 0,
                cache_instance: None,
                watchdog: Default::default(),
                resource_locks: [0; 3],
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
            })
            .is_err()
        {
            let _ = self.classes.memory.remove(client, h);
            self.server.remove_resource(client, h);
            return status::INSUFFICIENT_RESOURCES;
        }
        status::OK
    }

    /// Initializes an `ExportFd` record on `fd_owner` (`_nv013833rm`).
    #[inline(never)]
    fn init_export_fd(
        &mut self,
        fd_owner: u64,
        client: u32,
        h_device: u32,
        max_objects: u16,
        metadata: Option<&[u8]>,
    ) -> NvStatus {
        if self.exports.find_fd(fd_owner).is_some() {
            return status::STATE_IN_USE;
        }
        let device_instance = match self.export_device_instance(client, h_device) {
            Ok(inst) => inst,
            Err(st) => return st,
        };
        let Some(slot_idx) = self.exports.fds.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        self.exports.fds[slot_idx] = Some(ExportFd {
            owner: fd_owner,
            device_instance,
            gpu_instance_id: u32::MAX,
            max_objects,
            metadata: [0; 64],
        });
        if let (Some(src), Some(fd_rec)) = (metadata, self.exports.fds[slot_idx].as_mut()) {
            let mut i = 0;
            while i < 64 && i < src.len() {
                fd_rec.metadata[i] = src[i];
                i += 1;
            }
        }
        status::OK
    }

    #[inline(never)]
    fn release_exported_object(
        classes: &mut GpuClasses<R, A>,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        exp: &ExportedObject,
    ) {
        if let Some((c, h)) = exp.rusd_ref {
            classes.rusd.remove_object(c, h);
        }
        if let Some(ref mem) = exp.mem {
            classes.unpin_and_release_backing(os, engine, mem.gpu, mem.size, mem.backing);
        }
    }

    /// Snapshots `(client, h_object)` into export slot `(fd_owner, index)` (`_nv000759rm`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn export_slot(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        fd_owner: u64,
        index: u16,
        client: u32,
        h_object: u32,
    ) -> NvStatus {
        let Some((class, internal_class, high_priority)) =
            self.server.resource_meta(client, h_object)
        else {
            return status::OBJECT_NOT_FOUND;
        };
        // Stock `RmExportObject` duplicates the handle via `pRmApi->DupObject`
        // (`rmobjexportimport.c:499-506`), so non-copyable classes (`0xc639`/`0xc640`,
        // `resCanCopy == NV_FALSE`) fail export with `NV_ERR_INVALID_ARGUMENT`.
        if super::server::is_non_copyable_class(class) {
            return status::INVALID_ARGUMENT;
        }
        let Some(entry) = self.classes.find(client, h_object) else {
            return status::OBJECT_NOT_FOUND;
        };
        let mem = if entry.kind == Kind::Memory {
            self.classes.memory.find(client, h_object)
        } else {
            None
        };
        let slot_idx = if let Some(existing) = self.exports.find_slot(fd_owner, index) {
            existing
        } else if let Some(free) = self.exports.slots.alloc_slot() {
            free
        } else {
            return status::INSUFFICIENT_RESOURCES;
        };
        if let Some(mem_obj) = mem {
            if !self.classes.memory.pin_export(mem_obj.gpu, mem_obj.backing) {
                return status::INSUFFICIENT_RESOURCES;
            }
        }
        let rusd_ref = match self.classes.rusd.add_export_ref(client, h_object) {
            Ok(r) => r,
            Err(st) => {
                if let Some(mem_obj) = mem {
                    self.classes
                        .memory
                        .unpin_export(mem_obj.gpu, mem_obj.backing);
                }
                return st;
            }
        };
        if let Some(ref old_exp) = self.exports.slots[slot_idx] {
            Self::release_exported_object(&mut self.classes, os, engine, old_exp);
        }
        self.exports.slots[slot_idx] = Some(ExportedObject {
            fd_owner,
            index,
            class,
            internal_class,
            high_priority,
            entry,
            mem,
            rusd_ref,
        });
        status::OK
    }

    /// Imports exported slot `(fd_owner, index)` into `(client, h_parent, h_object)` (`_nv000783rm`).
    #[inline(never)]
    fn import_slot(
        &mut self,
        caller: &Caller,
        fd_owner: u64,
        index: u16,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
    ) -> Result<u8, NvStatus> {
        let Some(slot_idx) = self.exports.find_slot(fd_owner, index) else {
            return Err(status::INVALID_PARAMETER);
        };
        if self.exports.slots[slot_idx].is_none() {
            return Err(status::INVALID_PARAMETER);
        }
        let st = self.ensure_server_device(caller, dst_client, dst_parent);
        if st != status::OK {
            return Err(st);
        }
        let Some(exp) = self.exports.slots[slot_idx].as_ref() else {
            return Err(status::INVALID_PARAMETER);
        };
        // Reject cross-GPU memory imports so a client on GPU B can never import GPU A's
        // VRAM offset into GPU B's device and scan out/map another GPU's memory.
        if let Some(mem) = exp.mem {
            if let Some(dst_dev) = self.classes.find(dst_client, dst_parent) {
                if dst_dev.gpu_id != 0 && mem.gpu != 0 && dst_dev.gpu_id != mem.gpu {
                    return Err(status::INVALID_PARAMETER);
                }
            }
        }
        let obj = self.server.import_resource(
            caller,
            dst_client,
            dst_parent,
            dst_handle,
            exp.class,
            exp.internal_class,
            exp.high_priority,
        )?;
        let mut dup_entry = exp.entry;
        dup_entry.client = obj.client;
        dup_entry.handle = obj.handle;
        dup_entry.parent = obj.parent;
        dup_entry.resource_locks = [0; 3];
        if self.classes.insert_entry(dup_entry).is_err() {
            let mut no_os = NoOs;
            let mut no_eng = NoEngine;
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os: &mut no_os,
                engine: &mut no_eng,
                nested: &mut [],
            };
            let _ = self.server.free(caller, obj.client, obj.handle, &mut bound);
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        let mut obj_type = 1u8;
        if let Some(ref mem_ref) = exp.mem {
            obj_type = match mem_ref.backing {
                Backing::Video { .. } => 1,
                Backing::System { .. } | Backing::UserPages { .. } => 2,
                _ => 1,
            };
            let mem = memory::Object {
                client: obj.client,
                handle: obj.handle,
                gpu: mem_ref.gpu,
                size: mem_ref.size,
                backing: mem_ref.backing,
                p2p: mem_ref.p2p,
                device_read_only: mem_ref.device_read_only,
                duped: true,
            };
            if self.classes.memory.insert(mem).is_err() {
                let mut no_os = NoOs;
                let mut no_eng = NoEngine;
                let mut bound = Bound {
                    classes: &mut self.classes,
                    gpus: &mut self.gpus,
                    os: &mut no_os,
                    engine: &mut no_eng,
                    nested: &mut [],
                };
                let _ = self.server.free(caller, obj.client, obj.handle, &mut bound);
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        // an imported 0xde object is another reference to the exported one, as a `NV_ESC_RM_DUP_OBJECT` copy is,
        // reached through the export's own reference (the exported handle may be gone or reused by now)
        let st = match exp.rusd_ref {
            Some((c, h)) => self.classes.rusd.add_alias(c, h, obj.client, obj.handle),
            None => status::OK,
        };
        if st != status::OK {
            let mut no_os = NoOs;
            let mut no_eng = NoEngine;
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os: &mut no_os,
                engine: &mut no_eng,
                nested: &mut [],
            };
            let _ = self.server.free(caller, obj.client, obj.handle, &mut bound);
            return Err(st);
        }
        if dup_entry.kind == Kind::SemaphoreSurface && dup_entry.instance != 0 {
            self.classes.inc_semsurf_ref(dup_entry.instance);
        }
        self.record_client_object_gpus(obj.client, obj.handle);
        Ok(obj_type)
    }

    /// `NV0000_CTRL_CMD_OS_UNIX_*_FD` controls (`0x3d05`, `0x3d06`, `0x3d08`, `0x3d0a`, `0x3d0b`, `0x3d0c`).
    #[inline(never)]
    fn handle_os_unix_fd_control(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
    ) -> NvStatus {
        if self.server.client_owner(request.client) != Some(caller.owner) {
            return status::INVALID_CLIENT;
        }
        match request.cmd {
            CMD_OS_UNIX_EXPORT_OBJECT_TO_FD => {
                if params.len() != 24 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let obj_type = word(params, 0);
                let h_device = word(params, 4);
                let h_object = word(params, 12);
                let fd = word(params, 16) as i32;
                let flags = word(params, 20);
                if (flags & 1) != 0 || obj_type != 1 || fd == -1 {
                    return status::INVALID_PARAMETER;
                }
                // Match stock `cliresCtrlCmdOsUnixExportObjectToFd_IMPL` (`os.c:2310`):
                // reject non-copyable classes (`0xc639`/`0xc640`) before FD setup so an
                // already-initialized export FD cannot mask `INVALID_ARGUMENT` with `STATE_IN_USE`.
                if self
                    .server
                    .is_non_copyable_resource(request.client, h_object)
                {
                    return status::INVALID_ARGUMENT;
                }
                let Some(fd_owner) = os.ctl_fd_owner(fd) else {
                    return status::INVALID_PARAMETER;
                };
                let st = self.init_export_fd(fd_owner, request.client, h_device, 1, None);
                if st != status::OK {
                    return st;
                }
                let st = self.export_slot(os, engine, fd_owner, 0, request.client, h_object);
                if st != status::OK {
                    // only what this call set up; the file's attached GPUs stay until it is closed
                    self.exports.purge_exports(fd_owner);
                }
                st
            }
            CMD_OS_UNIX_IMPORT_OBJECT_FROM_FD => {
                if params.len() != 20 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let fd = word(params, 0) as i32;
                let obj_type = word(params, 4);
                let h_parent = word(params, 12);
                let mut h_object = word(params, 16);
                if obj_type != 1 || fd == -1 {
                    return status::INVALID_PARAMETER;
                }
                let Some(fd_owner) = os.ctl_fd_owner(fd) else {
                    return status::INVALID_PARAMETER;
                };
                let Some(fd_idx) = self.exports.find_fd(fd_owner) else {
                    return status::INVALID_PARAMETER;
                };
                if self.exports.fds[fd_idx].is_none_or(|f| f.max_objects == 0) {
                    return status::INVALID_PARAMETER;
                }
                match self.import_slot(caller, fd_owner, 0, request.client, h_parent, &mut h_object)
                {
                    Ok(_) => {
                        set_word(params, 16, h_object);
                        status::OK
                    }
                    Err(st) => st,
                }
            }
            CMD_OS_UNIX_GET_EXPORT_OBJECT_INFO => {
                if params.len() != 80 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let fd = word(params, 0) as i32;
                if fd < 0 {
                    return status::INVALID_PARAMETER;
                }
                let Some(fd_owner) = os.ctl_fd_owner(fd) else {
                    return status::INVALID_PARAMETER;
                };
                let Some(fd_idx) = self.exports.find_fd(fd_owner) else {
                    return status::INVALID_PARAMETER;
                };
                let Some(info) = self.exports.fds[fd_idx] else {
                    return status::INVALID_PARAMETER;
                };
                set_word(params, 4, info.device_instance);
                set_word(params, 8, info.gpu_instance_id);
                let max_bytes = info.max_objects.to_le_bytes();
                params[12] = max_bytes[0];
                params[13] = max_bytes[1];
                let mut i = 0;
                while i < 64 {
                    params[14 + i] = info.metadata[i];
                    i += 1;
                }
                status::OK
            }
            CMD_OS_UNIX_CREATE_EXPORT_OBJECT_FD => {
                if params.len() != 76 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let h_device = word(params, 0);
                let max_objects = u16::from_le_bytes([params[4], params[5]]);
                let fd = word(params, 72) as i32;
                if max_objects == 0 {
                    return status::INVALID_PARAMETER;
                }
                let Some(fd_owner) = os.ctl_fd_owner(fd) else {
                    return status::INVALID_PARAMETER;
                };
                self.init_export_fd(
                    fd_owner,
                    request.client,
                    h_device,
                    max_objects,
                    Some(&params[6..70]),
                )
            }
            CMD_OS_UNIX_EXPORT_OBJECTS_TO_FD => {
                if params.len() != 2128 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let fd = word(params, 0) as i32;
                let h_device = word(params, 4);
                let max_objects = u16::from_le_bytes([params[8], params[9]]);
                let num_objects = u16::from_le_bytes([params[0x84c], params[0x84d]]);
                let index = u16::from_le_bytes([params[0x84e], params[0x84f]]);
                let Some(fd_owner) = os.ctl_fd_owner(fd) else {
                    return status::INVALID_PARAMETER;
                };
                let existing_fd = self.exports.find_fd(fd_owner);
                let fd_max = match existing_fd {
                    Some(fd_idx) => self.exports.fds[fd_idx].map_or(0, |f| f.max_objects),
                    None => {
                        if max_objects == 0 {
                            return status::INVALID_PARAMETER;
                        }
                        // Match stock `os.c:2429` (`_initializeExportObjectFd` precedes range
                        // and object checks): validate `h_device` for a fresh FD now without
                        // publishing FD state until the batch preflight succeeds.
                        if let Err(st) = self.export_device_instance(request.client, h_device) {
                            return st;
                        }
                        max_objects
                    }
                };
                if num_objects > 512 {
                    return status::INVALID_PARAMETER;
                }
                if u32::from(index) + u32::from(num_objects) > u32::from(fd_max) {
                    return status::OUT_OF_RANGE;
                }
                // Preflight every nonzero handle in batch order (matching `export_slot` and
                // stock `os.c:2463-2502` two-phase export) before `init_export_fd` or any slot
                // write so missing handles (`OBJECT_NOT_FOUND`) and non-copyable SMC sessions
                // (`INVALID_ARGUMENT`) report the first failing handle's status atomically.
                let mut i = 0u16;
                while i < num_objects {
                    let h_obj = word(params, 0x4c + 4 * usize::from(i));
                    if h_obj != 0 {
                        let Some((class, _, _)) = self.server.resource_meta(request.client, h_obj)
                        else {
                            return status::OBJECT_NOT_FOUND;
                        };
                        if super::server::is_non_copyable_class(class) {
                            return status::INVALID_ARGUMENT;
                        }
                        if self.classes.find(request.client, h_obj).is_none() {
                            return status::OBJECT_NOT_FOUND;
                        }
                    }
                    i += 1;
                }
                if existing_fd.is_none() {
                    let st = self.init_export_fd(
                        fd_owner,
                        request.client,
                        h_device,
                        max_objects,
                        Some(&params[10..74]),
                    );
                    if st != status::OK {
                        return st;
                    }
                }
                let mut i = 0u16;
                while i < num_objects {
                    let h_obj = word(params, 0x4c + 4 * usize::from(i));
                    if h_obj != 0 {
                        let st = self.export_slot(
                            os,
                            engine,
                            fd_owner,
                            index + i,
                            request.client,
                            h_obj,
                        );
                        if st != status::OK {
                            return st;
                        }
                    }
                    i += 1;
                }
                status::OK
            }
            CMD_OS_UNIX_IMPORT_OBJECTS_FROM_FD => {
                if params.len() != 652 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let fd = word(params, 0) as i32;
                let h_parent = word(params, 4);
                let num_objects = u16::from_le_bytes([params[0x288], params[0x289]]);
                let index = u16::from_le_bytes([params[0x28a], params[0x28b]]);
                let Some(fd_owner) = os.ctl_fd_owner(fd) else {
                    return status::INVALID_PARAMETER;
                };
                let Some(fd_idx) = self.exports.find_fd(fd_owner) else {
                    return status::INVALID_PARAMETER;
                };
                if num_objects > 128 {
                    return status::INVALID_PARAMETER;
                }
                let fd_max = self.exports.fds[fd_idx].map_or(0, |f| f.max_objects);
                if u32::from(index) + u32::from(num_objects) > u32::from(fd_max) {
                    return status::OUT_OF_RANGE;
                }
                // Pre-validate the target device and every slot's GPU ownership before installing
                // any handle so a mixed-GPU batch rejects atomically without partial imports.
                let st = self.ensure_server_device(caller, request.client, h_parent);
                if st != status::OK {
                    return st;
                }
                let dst_gpu_id = self
                    .classes
                    .find(request.client, h_parent)
                    .map_or(0, |d| d.gpu_id);
                let mut check_i = 0u16;
                while check_i < num_objects {
                    if let Some(exp_slot) = self.exports.find_slot(fd_owner, index + check_i) {
                        if let Some(exp) = self.exports.slots[exp_slot].as_ref() {
                            if let Some(mem) = exp.mem {
                                if dst_gpu_id != 0 && mem.gpu != 0 && dst_gpu_id != mem.gpu {
                                    return status::INVALID_PARAMETER;
                                }
                            }
                        }
                    }
                    check_i += 1;
                }
                let mut i = 0u16;
                while i < num_objects {
                    let slot_idx = index + i;
                    if self.exports.find_slot(fd_owner, slot_idx).is_none() {
                        params[0x208 + usize::from(i)] = 0;
                    } else {
                        let mut h_obj = word(params, 8 + 4 * usize::from(i));
                        match self.import_slot(
                            caller,
                            fd_owner,
                            slot_idx,
                            request.client,
                            h_parent,
                            &mut h_obj,
                        ) {
                            Ok(obj_type) => {
                                set_word(params, 8 + 4 * usize::from(i), h_obj);
                                params[0x208 + usize::from(i)] = obj_type;
                            }
                            Err(st) => return st,
                        }
                    }
                    i += 1;
                }
                status::OK
            }
            _ => status::NOT_SUPPORTED,
        }
    }

    /// The file `owner` (of either node kind) was closed: its clients are freed.
    pub fn close(&mut self, owner: u64) -> usize {
        self.close_with(&mut NoOs, owner)
    }

    /// [`Self::close`] with the operating-system side that releases the clients' memory.
    pub fn close_with(&mut self, os: &mut dyn OsMemory, owner: u64) -> usize {
        self.close_full(os, &mut NoEngine, owner)
    }

    /// [`Self::close_with`] with the hardware side of the channel classes. The OS event
    /// records made through the file and those of the clients it owned are purged
    /// (`free_os_events` of `rm_cleanup_file_private`, `rm_client_free_os_events`).
    pub fn close_full(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        owner: u64,
    ) -> usize {
        let mut purged_client_os = false;
        for index in 0..self.classes.events.os.len() {
            if self.classes.events.os[index]
                .is_some_and(|record| self.server.client_owner(record.client) == Some(owner))
            {
                let _ = self.classes.events.os.clear_slot(index);
                purged_client_os = true;
            }
        }
        if purged_client_os {
            self.classes.events.generation = self.classes.events.generation.wrapping_add(1);
        }
        self.classes.events.purge_file(owner);
        // Unpin any exported memory backings held by this closing FD owner; release any
        // orphaned backing whose source handle was already freed before import.
        let total_slots = self.exports.slots.len();
        for idx in 0..total_slots {
            if self.exports.slots[idx]
                .as_ref()
                .is_some_and(|s| s.fd_owner == owner)
            {
                if let Some(ref exp) = self.exports.slots[idx] {
                    Self::release_exported_object(&mut self.classes, os, engine, exp);
                }
                self.exports.slots[idx] = None;
            }
        }
        self.exports.purge_owner(owner);
        // The file's mmap record and its last VMA are gone: its BAR1 map frames are free.
        self.classes.memory.release_cpu_map_pins(owner);
        for slot in self.negotiated_versions.iter_mut() {
            if slot.is_some_and(|entry| entry.owner == owner) {
                *slot = None;
            }
        }
        self.server.for_each_client_of_owner(owner, |client| {
            self.gpu_nice.remove_client(client);
        });
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        self.server.close_owner(owner, &mut bound)
    }

    /// Detaches `client` from its closing file owner onto `retained_owner` while purging its
    /// OS event records so memory objects and DMA mappings stay pinned across close.
    pub fn retain_client_owner(&mut self, client: u32, retained_owner: u64) -> bool {
        self.classes.events.purge_client(client);
        self.server.set_client_owner(client, retained_owner)
    }

    /// Frees a single client (and any remaining OS event records for it) using `os` and `engine`.
    pub fn close_client_full(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        client: u32,
    ) -> bool {
        self.gpu_nice.remove_client(client);
        self.classes.events.purge_client(client);
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        self.server.free_client_by_handle(client, &mut bound)
    }

    fn record_client_object_gpus(&mut self, client: u32, handle: u32) {
        if client == 0 || handle == 0 {
            return;
        }
        if let Some(entry) = self.classes.find(client, handle) {
            if entry.gpu_id != 0 {
                self.server.record_client_gpu(client, entry.gpu_id);
            }
        }
        if let Some(dev) = self.classes.ancestor_device(client, handle) {
            if dev.gpu_id != 0 {
                self.server.record_client_gpu(client, dev.gpu_id);
            }
        }
        if let Some(mem) = self.classes.memory.find(client, handle) {
            if mem.gpu != 0 {
                self.server.record_client_gpu(client, mem.gpu);
            }
        }
        if let Some(ch) = self.classes.channels.channel(client, handle) {
            if ch.gpu != 0 {
                self.server.record_client_gpu(client, ch.gpu);
            }
        }
        if let Some(grp) = self.classes.channels.group(client, handle) {
            if grp.gpu != 0 {
                self.server.record_client_gpu(client, grp.gpu);
            }
        }
    }

    /// Returns `true` when `client` has bound objects, memory backings, DMA mappings, or prior
    /// GPU dependencies on `gpu_id` that could allow `gpu_id` to reach `client`'s backing.
    pub fn client_has_gpu_dependency(&self, client: u32, gpu_id: u32) -> bool {
        if client == 0 || gpu_id == 0 {
            return false;
        }
        self.server.client_has_gpu_dep(client, gpu_id)
            || self
                .classes
                .entries()
                .any(|entry| entry.client == client && entry.gpu_id == gpu_id)
            || self.classes.memory.client_has_gpu(client, gpu_id)
            || self.classes.has_client_gpu_backing_ref(client, gpu_id)
    }

    /// Returns `true` if `client` is a live client owned by `owner`.
    pub fn client_owned_by(&self, client: u32, owner: u64) -> bool {
        self.server.client_owner(client) == Some(owner)
    }

    /// Collects up to `out.len()` live client handles owned by `owner` into `out` and returns
    /// the number of handles written. Results are capped by `out.len()` and may be a partial
    /// list when more clients exist, with no separate truncation indicator; callers that need
    /// every matching client should use [`Self::for_each_client_of_owner`].
    pub fn clients_of_owner(&self, owner: u64, out: &mut [u32]) -> usize {
        self.server.clients_of_owner(owner, out)
    }

    /// Visits every live client root owned by `owner`.
    pub fn for_each_client_of_owner(&self, owner: u64, f: impl FnMut(u32)) {
        self.server.for_each_client_of_owner(owner, f);
    }

    /// Updates a GPU's UUID, optional name, and initialized state from live GSP-RM static info.
    pub fn set_gpu_gsp_static_info(&mut self, minor: u32, uuid: [u8; 16]) {
        if let Some(gpu_id) = self.gpus.gpu_id_of_minor(minor) {
            self.set_gpu_gsp_static_info_by_id(gpu_id, uuid, [0u8; 64]);
        }
    }

    /// Updates a GPU's UUID, optional marketing name, and initialized state by `gpu_id`.
    pub fn set_gpu_gsp_static_info_by_id(&mut self, gpu_id: u32, uuid: [u8; 16], name: [u8; 64]) {
        if let Some(facts) = self.gpus.facts_mut(gpu_id) {
            if uuid != [0u8; 16] {
                facts.uuid = uuid;
            }
            if name[0] != 0 {
                facts.gpu_name = name;
            }
            facts.gpu_initialized = true;
        }
        if let Some(instance) = self.gpus.instance_of(gpu_id) {
            self.cache.flush(instance as u8);
        }
    }

    /// Updates a GPU's short name and chip subrevision from GSP-RM static config by `gpu_id`.
    pub fn set_gpu_gsp_extended_info_by_id(
        &mut self,
        gpu_id: u32,
        short_name: [u8; 64],
        subrevision: u8,
    ) {
        if short_name[0] != 0 {
            self.gpus.set_gpu_short_name(gpu_id, &short_name);
        }
        if let Some(facts) = self.gpus.facts_mut(gpu_id) {
            if subrevision != 0 {
                facts.props.subrevision = subrevision;
            }
        }
        if let Some(instance) = self.gpus.instance_of(gpu_id) {
            self.cache.flush(instance as u8);
        }
    }

    /// A file of the device node with this minor number was opened. The first open
    /// attaches the GPU; in the original that open has run the PreInit pass before any
    /// client can see the GPU, so the class database is the swept one from then on.
    pub fn gpu_open(&mut self, minor: u32) -> Result<(), i32> {
        self.gpus.open(minor)?;
        if let Some(facts) = self
            .gpus
            .gpu_id_of_minor(minor)
            .and_then(|gpu_id| self.gpus.facts_mut(gpu_id))
        {
            facts.swept = true;
            // The original's open has also run KernelCE StateLoad by now; without the
            // registers its outcome is unknown.
            if facts.ce == CeState::NotLoaded {
                facts.ce = CeState::Unknown;
            }
        }
        Ok(())
    }

    /// Whether the GPU's attach-time registers (`class_db::REGISTERS`) are still to be
    /// read: any pre-GSP GPU (Maxwell, Pascal, Volta) whose display fuse has not been read yet
    /// or cached a PCIe bus-loss / PRI fault word.
    pub fn gpu_needs_attach_registers(&mut self, minor: u32) -> bool {
        self.gpus
            .gpu_id_of_minor(minor)
            .and_then(|gpu_id| self.gpus.facts_mut(gpu_id))
            .is_some_and(|facts| {
                facts.is_pre_gsp()
                    && facts
                        .display_fuse
                        .is_none_or(|fuse| crate::gpu::bar0_poll::is_pri_fault_word(fuse.fuse))
            })
    }

    /// The values the adapter read from [`ATTACH_REGISTERS`], in that order.
    pub fn gpu_attach_registers(
        &mut self,
        minor: u32,
        values: &[u32; ATTACH_REGISTERS.len()],
    ) -> Result<(), i32> {
        let facts = self
            .gpus
            .gpu_id_of_minor(minor)
            .and_then(|gpu_id| self.gpus.facts_mut(gpu_id))
            .ok_or(system::ENOENT)?;
        facts.display_fuse = Some(DisplayFuse {
            jtag: values[0],
            fuse: values[1],
        });
        let mut words = [0u32; kernel_ce::REGISTERS.len()];
        words.copy_from_slice(&values[2..2 + kernel_ce::REGISTERS.len()]);
        let mut fs_words = [0u32; 9];
        fs_words.copy_from_slice(&values[13..22]);
        facts.gr_fs = Some(crate::rmapi::gpu::GrFloorsweeping::from_registers(
            &fs_words,
        ));
        facts.ecc_enabled = (values[22] >> 20) != 0xbad && (values[22] & 1) != 0;
        let mut active_nvlink_mask = 0u32;
        for (link, &val) in values[23..29].iter().enumerate() {
            if (val >> 20) != 0xbad && (val & 0xff) == 3 {
                active_nvlink_mask |= 1u32 << link;
            }
        }
        facts.active_nvlink_mask = active_nvlink_mask;
        let arch = facts.arch();
        let mapping = if facts.pci_device_id == 0x15f8_10de
            && arch[..2] == [0x130, 0]
            && active_nvlink_mask == 0
            && CeMapping::gp100_topology_unreadable(&words)
        {
            // PCIe P100 on stock 580.178.04 reports async CE0/CE1 and dedicated GRCE2.
            // Publish one mapping for the CE caps and engine/class enumeration.
            Some(CeMapping::from_present_mask(0x07, 0))
        } else {
            CeMapping::from_registers_for_arch(arch, &words)
        };
        facts.ce = match mapping {
            Some(mapping) => CeState::Loaded(mapping),
            None => CeState::Unknown,
        };
        // ATTACH_REGISTERS[29] is NV_THERM_I2CS_SENSOR_00 (0x20400): integer °C in bits [8:0].
        // `gpu_attach_register` reads the chip's die sensor there instead when it is modelled
        // (`DieSensor`). No reading is unknown (0), never a stale or low value.
        let sensor = crate::gpu::thermal_power::DieSensor::for_pmc_boot0(facts.boot0);
        facts.temp_celsius = crate::gpu::thermal_power::die_temperature_celsius(sensor, |_| {
            values[ATTACH_TEMPERATURE]
        })
        .unwrap_or(0);
        // ATTACH_REGISTERS[30..41] are FbGeometry::REGISTERS.
        let mut fb_words = [0u32; super::gpu::FbGeometry::REGISTERS.len()];
        fb_words.copy_from_slice(&values[30..30 + super::gpu::FbGeometry::REGISTERS.len()]);
        if let Some(geo) = super::gpu::FbGeometry::from_registers(facts.boot0, &fb_words) {
            facts.fb_geo = Some(geo);
            facts.props.l2_cache.total_l2_bytes = geo.l2_cache_bytes;
        }
        facts.gpu_initialized = true;
        Ok(())
    }

    /// The BAR0 offset the adapter reads for attach register `index` of the GPU behind
    /// `minor`: [`ATTACH_REGISTERS`]`[index]`, except at [`ATTACH_TEMPERATURE`], where it is
    /// the temperature sensor of the chip. `None` for an unknown GPU or index.
    pub fn gpu_attach_register(&self, minor: u32, index: usize) -> Option<u32> {
        let facts = self
            .gpus
            .gpu_id_of_minor(minor)
            .and_then(|gpu_id| self.gpus.facts(gpu_id))?;
        let register = *ATTACH_REGISTERS.get(index)?;
        Some(if index == ATTACH_TEMPERATURE {
            crate::gpu::thermal_power::temperature_register(
                crate::gpu::thermal_power::DieSensor::for_pmc_boot0(facts.boot0),
            )
        } else {
            register
        })
    }

    /// A file of the device node was released. With the last one the GPU is detached and
    /// every device bound to it is freed, whichever client owns it (the public
    /// `RmShutdownAdapter` deletes the devices of all clients before detaching the GPU).
    /// Returns the number of devices freed.
    pub fn gpu_release(&mut self, minor: u32) -> usize {
        self.gpu_release_with(&mut NoOs, minor)
    }

    /// [`Self::gpu_release`] with the operating-system side of memory objects.
    pub fn gpu_release_with(&mut self, os: &mut dyn OsMemory, minor: u32) -> usize {
        self.gpu_release_full(os, &mut NoEngine, minor)
    }

    /// [`Self::gpu_release_with`] with the hardware side of the channel classes.
    pub fn gpu_release_full(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        minor: u32,
    ) -> usize {
        self.gpu_release_full_except(os, engine, minor, |_, _| false)
    }

    /// [`Self::gpu_release_full`] skipping devices whose `(client, owner)` satisfies `should_skip_client`.
    pub fn gpu_release_full_except<F: FnMut(u32, Option<u64>) -> bool>(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        minor: u32,
        should_skip_client: F,
    ) -> usize {
        let instance = self
            .gpus
            .gpu_id_of_minor(minor)
            .and_then(|gpu_id| self.gpus.instance_of(gpu_id));
        let Some(gpu_id) = self.gpus.release(minor) else {
            return 0;
        };
        // The original's shutdown ends in gpuStateDestroy, which empties the control cache
        // of the GPU instance.
        if let Some(instance) = instance {
            self.cache.flush(instance as u8);
        }
        self.detach_full_except(os, engine, gpu_id, should_skip_client)
    }

    /// The GPU `gpu_id` is removed: control files that attached it no longer hold it (their once-per-file
    /// marker stays). A GPU registered later at the same PCI address gets the same GPU ID and must not inherit
    /// them. Not on the release of the last device-node file, which leaves the attachments in place.
    pub fn forget_attachments(&mut self, gpu_id: u32) {
        for slot in self.exports.attached_owners.iter_mut() {
            if slot.is_some_and(|a| a.has(gpu_id)) {
                *slot = None;
            }
        }
    }

    /// Frees the devices bound to `gpu_id` (the GPU is going away).
    pub fn detach(&mut self, gpu_id: u32) -> usize {
        self.detach_with(&mut NoOs, gpu_id)
    }

    /// `gpuCreateRusdMemory_IMPL`'s buffer for `gpu` (`rmapi::rusd`): one zeroed system-memory range GSP-RM and
    /// userspace share without a sync (`OsMemory::alloc_shared_data`),
    /// made once and kept while the GPU is listed (GSP-RM restarts relink the same buffer). `tesla` is the GPU's
    /// `bIsTesla` branding, which sets the default poll interval; `shadow` makes it a GSP-RM 580 buffer behind a
    /// 620-layout shadow (`rusd::SHADOW_PAGES`).
    pub fn rusd_buffer(
        &mut self,
        os: &mut dyn OsMemory,
        gpu: u32,
        tesla: bool,
        shadow: bool,
    ) -> Result<rusd::Buffer, NvStatus> {
        if let Some(b) = self.classes.rusd.buffer(gpu) {
            return if b.shadow == shadow {
                Ok(b)
            } else {
                Err(status::INVALID_STATE)
            };
        }
        let count = rusd::buffer_pages(shadow);
        let pages = os.alloc_shared_data(gpu, count)?;
        if let Err(st) = self.classes.rusd.add_buffer(gpu, pages, tesla, shadow) {
            os.free_pages(gpu, pages, count, true, 0);
            return Err(st);
        }
        self.classes.rusd.buffer(gpu).ok_or(status::INVALID_STATE)
    }

    /// `gpuDestroyRusdMemory_IMPL`'s release, once the GPU goes and GSP-RM no longer writes the buffer
    /// (`dma_stopped`). Pages a memory object or an export still names are released with the last of them; pages
    /// GSP-RM may still write are retired and never released.
    pub fn rusd_release(&mut self, os: &mut dyn OsMemory, gpu: u32, dma_stopped: bool) {
        if !dma_stopped {
            // GSP-RM may still write the pages: they stay out of every release path, retired, or (without room
            // for that) as the GPU's live buffer, and the OS side never hands them back (module unload included)
            if let Some(b) = self.classes.rusd.buffer(gpu) {
                let _ = self.classes.rusd.retire_buffer(gpu);
                os.abandon_pages(gpu, b.pages);
            }
            return;
        }
        let Some(b) = self.classes.rusd.take_buffer(gpu) else {
            return;
        };
        let backing = Backing::System {
            pages: b.pages,
            contiguous: true,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
            shared: false,
            pte_kind: 0,
        };
        if !self.classes.memory.has_backing_ref(gpu, backing) {
            os.free_pages(gpu, b.pages, rusd::buffer_pages(b.shadow), true, 0);
        }
    }

    /// [`Self::detach`] with the operating-system side of memory objects.
    pub fn detach_with(&mut self, os: &mut dyn OsMemory, gpu_id: u32) -> usize {
        self.detach_full(os, &mut NoEngine, gpu_id)
    }

    /// [`Self::detach_with`] with the hardware side of the channel classes.
    pub fn detach_full(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        gpu_id: u32,
    ) -> usize {
        self.detach_full_except(os, engine, gpu_id, |_, _| false)
    }

    /// [`Self::detach_full`] skipping devices whose `(client, owner)` satisfies `should_skip_client`.
    pub fn detach_full_except<F: FnMut(u32, Option<u64>) -> bool>(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        gpu_id: u32,
        mut should_skip_client: F,
    ) -> usize {
        self.gpu_nice.remove_gpu(gpu_id);
        let mut freed = 0;
        loop {
            let server = &self.server;
            let Some(device) = self
                .classes
                .device_on_matching(gpu_id, |c| !should_skip_client(c, server.client_owner(c)))
            else {
                break;
            };
            let mut bound = Bound {
                classes: &mut self.classes,
                gpus: &mut self.gpus,
                os: &mut *os,
                engine: &mut *engine,
                nested: &mut [],
            };
            if !self
                .server
                .free_object(device.client, device.handle, &mut bound)
            {
                // Forwarded GSP-RM devices live in `self.classes` without `self.server` entries.
                let _ = self.classes.remove_entry(device.client, device.handle);
            }
            freed += 1;
        }
        let server = &self.server;
        self.classes
            .remove_gpu_except(gpu_id, |c| should_skip_client(c, server.client_owner(c)));
        self.classes.channels.recover_retired_channels_with_memory(
            engine,
            &mut self.classes.memory,
            os,
            gpu_id,
        );
        let mut bound = Bound {
            classes: &mut self.classes,
            gpus: &mut self.gpus,
            os,
            engine,
            nested: &mut [],
        };
        bound.drain_pending_unmap_cleanups();
        freed
    }
}

#[cfg(test)]
mod version_negotiation_tests {
    use super::*;
    use nv_rs_abi::{RmApiVersion, Wire};

    fn caller_for(owner: u64) -> Caller {
        Caller {
            owner,
            pid: 0,
            admin: false,
            gpu_access: 0,
            pinned: false,
        }
    }

    fn read_cstr(bytes: &[u8]) -> &[u8] {
        let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        &bytes[..len]
    }

    fn run_version_ioctl(
        node: &mut ControlNode<0, 0>,
        owner: u64,
        control_node: bool,
        cmd: u32,
        text: &[u8],
    ) -> (i32, RmApiVersion) {
        let mut version_string = [0u8; 64];
        let copy_len = text.len().min(64);
        version_string[..copy_len].copy_from_slice(&text[..copy_len]);
        let req = RmApiVersion {
            cmd,
            reply: 0,
            version_string,
        };
        let mut buf = [0u8; 72];
        req.encode(&mut buf).unwrap();
        let call = Call {
            caller: caller_for(owner),
            escape: system::ESC_CHECK_VERSION_STR,
            control_node,
        };
        let mut writes = UserWrites::default();
        let rc = node.execute(&call, &mut buf, &mut [], &mut writes);
        let decoded = RmApiVersion::decode(&buf).unwrap();
        (rc, decoded)
    }

    /// The `NV_ESC_RM_ALLOC` copy length of a channel class follows the caller's negotiated userspace
    /// version: R620+ sends a 376-byte `NV_CHANNEL_ALLOC_PARAMS` (it has `hHandleVASpace`), R580 a
    /// 368-byte one, and every other class keeps the size its table entry names.
    #[test]
    fn rm_alloc_channel_params_size_follows_negotiated_userspace_version() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, true, b"580.178.04");
        let (r620_owner, r580_owner, plain_owner) = (0x6001u64, 0x6002u64, 0x6003u64);
        // A file that opened a device node reaches the GPU's allocs (gpu_access bit 0).
        let caller_for = |owner: u64| Caller {
            owner,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        };
        assert_eq!(
            run_version_ioctl(&mut node, r620_owner, true, 0, b"620.73.04").0,
            0
        );
        assert_eq!(
            run_version_ioctl(&mut node, r580_owner, true, 0, b"580.178.04").0,
            0
        );

        assert_eq!(node.negotiated_major(r620_owner), Some(620));
        assert!(node.userspace_from_r620(r620_owner));
        assert_eq!(node.negotiated_major(r580_owner), Some(580));
        assert!(!node.userspace_from_r620(r580_owner));
        // A file that never ran `NV_ESC_CHECK_VERSION_STR` is served the driver's active version
        // (here the `driver_version` the test configured), so it is not mistaken for R620.
        assert_eq!(node.negotiated_major(plain_owner), Some(580));
        assert!(!node.userspace_from_r620(plain_owner));

        let alloc = |class: u32, owner: u64| {
            let mut top = [0u8; 48];
            set_word(&mut top, 0, 0xc100_0001);
            set_word(&mut top, 4, 0);
            set_word(&mut top, 8, 0xc56f_0001);
            set_word(&mut top, 12, class);
            top[16..24].copy_from_slice(&0x7000_0000u64.to_le_bytes());
            let call = Call {
                caller: caller_for(owner),
                escape: escape::RM_ALLOC,
                control_node: true,
            };
            match node.prepare(&call, &mut top) {
                Step::Copy { len, .. } => len,
                Step::Finish(rc) => panic!("RM_ALLOC refused: {rc}"),
            }
        };

        // Without a GPU behind the parent the length stays the table's (the native server builds
        // the object and checks the exact size).
        assert_eq!(alloc(0xc56f, r620_owner), 368);
        assert_eq!(alloc(0x80, r620_owner), 56);

        // A GA102 (GSP-RM) with a client and its device, as `nvidia-smi` and `libcuda` set it up.
        let mut ga102 = ga102_gpu();
        ga102.facts = Some(crate::rmapi::gpu::GpuFacts::new(
            0x1720_00a1,
            0x2204_10de,
            0x2204_10de,
            0xa1,
        ));
        node.gpus.add(ga102).unwrap();
        node.gpu_open(0).unwrap();
        let client = 0xc100_0001u32;
        alloc_root(&mut node, r620_owner, client);
        let device = alloc_device(&mut node, r620_owner, client);
        assert!(node
            .gpus
            .facts(0xb300)
            .is_some_and(|facts| facts.uses_gsp_rm()));

        let alloc_on_device = |class: u32, owner: u64| {
            let mut top = [0u8; 48];
            set_word(&mut top, 0, client);
            set_word(&mut top, 4, device);
            set_word(&mut top, 8, 0xc56f_0001);
            set_word(&mut top, 12, class);
            top[16..24].copy_from_slice(&0x7000_0000u64.to_le_bytes());
            let call = Call {
                caller: caller_for(owner),
                escape: escape::RM_ALLOC,
                control_node: true,
            };
            match node.prepare(&call, &mut top) {
                Step::Copy { len, .. } => len,
                Step::Finish(rc) => panic!("RM_ALLOC refused: {rc}"),
            }
        };

        // Every channel class shares `NV_CHANNEL_ALLOC_PARAMS` (368 bytes in R580).
        for class in [0x906f, 0xa06f, 0xc36f, 0xc56f, 0xca6f] {
            assert_eq!(alloc_on_device(class, r620_owner), 376, "class {class:#x}");
            assert_eq!(alloc_on_device(class, r580_owner), 368, "class {class:#x}");
            assert_eq!(alloc_on_device(class, plain_owner), 368, "class {class:#x}");
        }
        // Other classes are untouched: the subdevice's `NV2080_ALLOC_PARAMETERS` is 4 bytes.
        assert_eq!(alloc_on_device(0x2080, r620_owner), 4);
    }

    #[test]
    fn rm_alloc_channel_params_size_uses_physical_file_owner_and_requires_negotiation() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        // Configure an R620-advertising host to verify unnegotiated callers stay at 368 B.
        node.configure_version_for_test(false, true, b"620.73.04");
        let (owner_a, owner_b, unneg_reg_fd, plain_fd) =
            (0x7001u64, 0x7002u64, 0x7003u64, 0x7004u64);
        assert_eq!(
            run_version_ioctl(&mut node, owner_a, true, 0, b"620.73.04").0,
            0
        );
        assert_eq!(
            run_version_ioctl(&mut node, owner_b, true, 0, b"580.178.04").0,
            0
        );

        let mut ga102 = ga102_gpu();
        ga102.facts = Some(crate::rmapi::gpu::GpuFacts::new(
            0x1720_00a1,
            0x2204_10de,
            0x2204_10de,
            0xa1,
        ));
        node.gpus.add(ga102).unwrap();
        node.gpu_open(0).unwrap();
        let client = 0xc100_0002u32;
        alloc_root(&mut node, owner_a, client);
        let device = alloc_device(&mut node, owner_a, client);

        let prepare_channel = |caller_owner: u64, file_owner: u64, control_node: bool| {
            let mut top = [0u8; 48];
            set_word(&mut top, 0, client);
            set_word(&mut top, 4, device);
            set_word(&mut top, 8, 0xc56f_0002);
            set_word(&mut top, 12, 0xc56f);
            top[16..24].copy_from_slice(&0x7000_0000u64.to_le_bytes());
            let call = Call {
                caller: Caller {
                    owner: caller_owner,
                    pid: 0,
                    admin: false,
                    gpu_access: 1,
                    pinned: false,
                },
                escape: escape::RM_ALLOC,
                control_node,
            };
            match node.prepare_with_file_owner(&call, file_owner, None, &mut top) {
                Step::Copy { len, .. } => len,
                Step::Finish(rc) => panic!("RM_ALLOC refused: {rc}"),
            }
        };

        // Registered control file B negotiated R580 against R620 owner A: must use B's 368 B ABI.
        assert_eq!(prepare_channel(owner_a, owner_b, true), 368);
        // Reverse: R620 file A registered to R580 owner B uses A's 376 B ABI.
        assert_eq!(prepare_channel(owner_b, owner_a, true), 376);
        // Unnegotiated control fd registered to R620 control file A inherits A's explicit 376 B ABI.
        assert_eq!(prepare_channel(owner_a, unneg_reg_fd, true), 376);
        // Unnegotiated standalone file keeps 368 B even when the host advertises 620.73.04.
        assert_eq!(prepare_channel(plain_fd, plain_fd, true), 368);
        assert!(!node.userspace_from_r620(plain_fd));
    }

    #[test]
    fn second_nvidiactl_fd_same_pid_inherits_r620_channel_alloc_size() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, true, b"620.73.04");
        let (fd1, fd2, r580_fd, fd3, other_pid_fd) =
            (0x8101u64, 0x8102u64, 0x8103u64, 0x8104u64, 0x8105u64);
        let mut req620 = [0u8; 72];
        req620[8..17].copy_from_slice(b"620.73.04");
        assert_eq!(node.check_version_str_for_pid(fd1, 4242, &mut req620), 0);

        // Unambiguous R620 PID: unnegotiated second /dev/nvidiactl fd inherits R620 (#849).
        assert_eq!(node.negotiated_major_for_pid(4242, None), Some(620));
        assert!(node.userspace_from_r620_for_caller(fd2, fd2, 4242, None));
        // A different PID or zero PID does not inherit R620.
        assert!(!node.userspace_from_r620_for_caller(other_pid_fd, other_pid_fd, 9999, None));
        assert!(!node.userspace_from_r620_for_caller(other_pid_fd, other_pid_fd, 0, None));

        // If another fd on the same PID explicitly negotiates R580, conflicting records make
        // PID-level inheritance ambiguous -> unnegotiated fd3 falls back to false, while explicit
        // fds keep their own negotiated layout.
        let mut req580 = [0u8; 72];
        req580[8..18].copy_from_slice(b"580.178.04");
        assert_eq!(
            node.check_version_str_for_pid(r580_fd, 4242, &mut req580),
            0
        );
        assert_eq!(node.negotiated_major_for_pid(4242, Some(620)), None);
        assert!(node.userspace_from_r620_for_caller(fd1, fd1, 4242, None));
        assert!(!node.userspace_from_r620_for_caller(r580_fd, r580_fd, 4242, None));
        assert!(!node.userspace_from_r620_for_caller(fd3, fd3, 4242, None));
    }

    #[test]
    fn build_version_0x101_reply_selects_r620_after_probe_fd_close() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, true, b"620.73.04");
        let (smi_fd, probe_fd, main_fd, explicit_580_fd) =
            (0x8201u64, 0x8202u64, 0x8203u64, 0x8204u64);
        let cuda_pid = 4242u32;

        // 1. nvidia-smi negotiates 620.73.04 in auto mode and exits. Per #1581
        // this no longer changes what later processes see; the preset fallback
        // above (the booted default) is what carries R620 to the probe below.
        assert_eq!(
            run_version_ioctl(&mut node, smi_fd, true, 0, b"620.73.04").0,
            0
        );
        node.close(smi_fd);

        let mut ga102 = ga102_gpu();
        ga102.facts = Some(crate::rmapi::gpu::GpuFacts::new(
            0x1720_00a1,
            0x2204_10de,
            0x2204_10de,
            0xa1,
        ));
        node.gpus.add(ga102).unwrap();
        node.gpu_open(0).unwrap();

        // 2. libcuda probes 0x0000_0101 on a short-lived fd without 0xd2, then closes it.
        let probe_client = 0xc100_0020u32;
        alloc_root(&mut node, probe_fd, probe_client);
        let mut top = [0u8; 32];
        set_word(&mut top, 0, probe_client);
        set_word(&mut top, 8, client::CMD_BUILD_VERSION);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top, 24, 40);
        let probe_call = Call {
            caller: Caller {
                owner: probe_fd,
                pid: cuda_pid,
                admin: false,
                gpu_access: 1,
                pinned: false,
            },
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        let mut size_params = [0u8; 40];
        assert_eq!(
            node.execute(&probe_call, &mut top, &mut size_params, &mut writes),
            0
        );
        assert_eq!(word(&top, 28), status::OK.0);
        assert_eq!(
            build_version_reply_major(client::CMD_BUILD_VERSION, &size_params, &writes),
            None
        );

        let mut params = [0u8; 40];
        set_word(&mut params, 0, 80);
        for i in 0..3usize {
            params[8 + 8 * i..16 + 8 * i]
                .copy_from_slice(&(0x2000u64 * (i as u64 + 1)).to_le_bytes());
        }
        // Both the normal object and the legacy converter's zero-object dispatch return R620.
        for object in [probe_client, 0] {
            set_word(&mut top, 4, object);
            assert_eq!(
                node.execute(&probe_call, &mut top, &mut params, &mut writes),
                0
            );
            assert_eq!(word(&top, 28), status::OK.0);
            assert_eq!(
                build_version_reply_major(client::CMD_BUILD_VERSION, &params, &writes),
                Some(620)
            );
        }
        let build_major = build_version_reply_major(client::CMD_BUILD_VERSION, &params, &writes);
        let v2 = query_build_version_v2(&mut node, probe_fd, probe_client);
        assert_eq!(
            build_version_reply_major(client::CMD_BUILD_VERSION_V2, &v2, &writes),
            Some(620)
        );
        node.close(probe_fd);

        // 3. Subsequent fds (RM channel alloc + UVM file init) on the same PID see R620.
        assert_eq!(
            node.negotiated_major_for_pid(cuda_pid, build_major),
            Some(620)
        );
        assert_eq!(node.negotiated_major_for_pid(9999, None), None);

        let client = 0xc100_0021u32;
        alloc_root(&mut node, main_fd, client);
        let device = alloc_device(&mut node, main_fd, client);
        let mut alloc_top = [0u8; 48];
        set_word(&mut alloc_top, 0, client);
        set_word(&mut alloc_top, 4, device);
        set_word(&mut alloc_top, 8, 0xc96f_0001);
        set_word(&mut alloc_top, 12, 0xc96f);
        alloc_top[16..24].copy_from_slice(&0x7000_0000u64.to_le_bytes());
        let main_call = Call {
            caller: Caller {
                owner: main_fd,
                pid: cuda_pid,
                admin: false,
                gpu_access: 1,
                pinned: false,
            },
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        match node.prepare_with_file_owner(&main_call, main_fd, build_major, &mut alloc_top) {
            Step::Copy { len, .. } => assert_eq!(len, 376),
            Step::Finish(rc) => panic!("RM_ALLOC refused: {rc}"),
        }

        // Explicit 0xd2 R580 on an open fd in the same PID still overrides the 0x101 record.
        let mut req580 = [0u8; 72];
        req580[8..18].copy_from_slice(b"580.178.04");
        assert_eq!(
            node.check_version_str_for_pid(explicit_580_fd, cuda_pid, &mut req580),
            0
        );
        assert_eq!(
            node.negotiated_major_for_pid(cuda_pid, build_major),
            Some(580)
        );
        assert!(!node.userspace_from_r620_for_caller(
            explicit_580_fd,
            explicit_580_fd,
            cuda_pid,
            build_major
        ));
    }

    #[test]
    fn caller_build_version_hint_serves_mixed_580_and_620_libcuda_without_0xd2() {
        // Issue #1592: with R580 booted fallback in driver_version=auto (strict=0),
        // non-negotiating R620 and R580 libcuda processes probing 0x101 against the
        // same loaded driver each receive their own build version and channel layout
        // (376 vs 368 bytes), without mutating the global fallback or breaking #1581.
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, true, b"580.178.04");
        let mut ga102 = ga102_gpu();
        ga102.facts = Some(crate::rmapi::gpu::GpuFacts::new(
            0x1720_00a1,
            0x2204_10de,
            0x2204_10de,
            0xa1,
        ));
        node.gpus.add(ga102).unwrap();
        node.gpu_open(0).unwrap();

        // 1. A 620 nvidia-smi negotiates via 0xd2 and closes (#1581 sequence).
        let smi_fd = 0x9101u64;
        assert_eq!(
            run_version_ioctl(&mut node, smi_fd, true, 0, b"620.73.04").0,
            0
        );
        node.close(smi_fd);

        let probe_0x101 = |node: &mut ControlNode<0, 0>, fd: u64, pid: u32, client_h: u32| -> u32 {
            alloc_root(node, fd, client_h);
            let mut top = [0u8; 32];
            set_word(&mut top, 0, client_h);
            set_word(&mut top, 4, client_h);
            set_word(&mut top, 8, client::CMD_BUILD_VERSION);
            top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            set_word(&mut top, 24, 40);
            let call = Call {
                caller: Caller {
                    owner: fd,
                    pid,
                    admin: false,
                    gpu_access: 1,
                    pinned: false,
                },
                escape: escape::RM_CONTROL,
                control_node: true,
            };
            let mut params = [0u8; 40];
            set_word(&mut params, 0, 80);
            for i in 0..3usize {
                params[8 + 8 * i..16 + 8 * i]
                    .copy_from_slice(&(0x2000u64 * (i as u64 + 1)).to_le_bytes());
            }
            let mut writes = UserWrites::default();
            assert_eq!(node.execute(&call, &mut top, &mut params, &mut writes), 0);
            assert_eq!(word(&top, 28), status::OK.0);
            build_version_reply_major(client::CMD_BUILD_VERSION, &params, &writes)
                .expect("0x101 must return build major")
        };

        let channel_alloc_size = |node: &mut ControlNode<0, 0>,
                                  fd: u64,
                                  pid: u32,
                                  client_h: u32,
                                  build_major: Option<u32>|
         -> usize {
            alloc_root(node, fd, client_h);
            let device = alloc_device(node, fd, client_h);
            let mut alloc_top = [0u8; 48];
            set_word(&mut alloc_top, 0, client_h);
            set_word(&mut alloc_top, 4, device);
            set_word(&mut alloc_top, 8, 0xc96f_0001);
            set_word(&mut alloc_top, 12, 0xc96f);
            alloc_top[16..24].copy_from_slice(&0x7000_0000u64.to_le_bytes());
            let call = Call {
                caller: Caller {
                    owner: fd,
                    pid,
                    admin: false,
                    gpu_access: 1,
                    pinned: false,
                },
                escape: escape::RM_ALLOC,
                control_node: true,
            };
            match node.prepare_with_file_owner(&call, fd, build_major, &mut alloc_top) {
                Step::Copy { len, .. } => len,
                Step::Finish(rc) => panic!("RM_ALLOC refused: {rc}"),
            }
        };

        // 2. Non-negotiating R620 libcuda process hints 620.73.04 on its probe fd.
        let (pid_620, probe_620, main_620) = (6201u32, 0x9201u64, 0x9202u64);
        assert_eq!(
            node.hint_caller_build_version(probe_620, pid_620, b"620.73.04"),
            0
        );
        let major_620 = probe_0x101(&mut node, probe_620, pid_620, 0xc100_0620);
        assert_eq!(major_620, 620);
        node.close(probe_620);

        // 3. Non-negotiating R580 libcuda process hints 580.178.04 on its probe fd.
        let (pid_580, probe_580, main_580) = (5801u32, 0x9301u64, 0x9302u64);
        assert_eq!(
            node.hint_caller_build_version(probe_580, pid_580, b"580.178.04"),
            0
        );
        let major_580 = probe_0x101(&mut node, probe_580, pid_580, 0xc100_0580);
        assert_eq!(major_580, 580);
        node.close(probe_580);

        // 4. Unhinted process still sees the untouched R580 booted fallback.
        let (pid_fallback, probe_fb) = (5802u32, 0x9401u64);
        assert_eq!(
            probe_0x101(&mut node, probe_fb, pid_fallback, 0xc100_0582),
            580
        );
        node.close(probe_fb);

        // 5. After probe fds close, each PID keeps its own major & channel layout (376 vs 368).
        assert_eq!(
            node.negotiated_major_for_pid(pid_620, Some(major_620)),
            Some(620)
        );
        assert_eq!(
            node.negotiated_major_for_pid(pid_580, Some(major_580)),
            Some(580)
        );
        assert_eq!(
            channel_alloc_size(&mut node, main_620, pid_620, 0xc100_0621, Some(major_620)),
            376
        );
        assert_eq!(
            channel_alloc_size(&mut node, main_580, pid_580, 0xc100_0581, Some(major_580)),
            368
        );

        // 6. Explicit 0xd2 on an owner is never overwritten by a hint, and unsupported versions are ignored.
        let explicit_fd = 0x9501u64;
        assert_eq!(
            run_version_ioctl(&mut node, explicit_fd, true, 0, b"580.178.04").0,
            0
        );
        assert_eq!(
            node.hint_caller_build_version(explicit_fd, 5803, b"620.73.04"),
            0
        );
        assert_eq!(node.negotiated_major(explicit_fd), Some(580));
        assert_eq!(
            node.hint_caller_build_version(0x9502, 5804, b"999.00.00"),
            0
        );
        assert_eq!(node.negotiated_major(0x9502), Some(580));
        assert_eq!(node.hint_caller_build_version(0, 5804, b"620.73.04"), 0);

        // 7. An inferred hint on one fd never conflicts with an explicit 0xd2 negotiation
        //    on another fd in the same PID; explicit 0xd2 records take precedence.
        let mixed_pid = 7701u32;
        let (hinted_580_fd, explicit_620_fd) = (0x9510u64, 0x9511u64);
        assert_eq!(
            node.hint_caller_build_version(hinted_580_fd, mixed_pid, b"580.178.04"),
            0
        );
        let mut req620 = [0u8; 72];
        req620[8..17].copy_from_slice(b"620.73.04");
        assert_eq!(
            node.check_version_str_for_pid(explicit_620_fd, mixed_pid, &mut req620),
            0
        );
        assert_eq!(node.negotiated_major_for_pid(mixed_pid, None), Some(620));
        assert!(node.userspace_from_r620_for_caller(0x9512, 0x9512, mixed_pid, None));
        node.close(hinted_580_fd);
        node.close(explicit_620_fd);

        // 8. Pinned driver_version (non-auto) and strict_version_check=1 both ignore caller hints.
        let mut pinned: ControlNode<0, 0> = ControlNode::new();
        pinned.configure_version_for_test(false, false, b"580.178.04");
        assert_eq!(
            pinned.hint_caller_build_version(0x9601, 6202, b"620.73.04"),
            0
        );
        assert_eq!(pinned.negotiated_major(0x9601), Some(580));

        let mut strict: ControlNode<0, 0> = ControlNode::new();
        strict.configure_version_for_test(true, true, b"580.178.04");
        assert_eq!(
            strict.hint_caller_build_version(0x9602, 6203, b"620.73.04"),
            0
        );
        assert_eq!(strict.negotiated_major(0x9602), Some(580));
    }

    fn ga102_gpu() -> system::Gpu {
        system::Gpu {
            card: nv_rs_abi::CardInfo {
                valid: 0,
                pci_info: nv_rs_abi::PciInfo {
                    domain: 0,
                    bus: 0x65,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x2232,
                },
                gpu_id: 0xb300,
                interrupt_line: 0xd3,
                reg_address: 0xa900_0000,
                reg_size: 0x100_0000,
                fb_address: 0x3870_0000_0000,
                fb_size: 0x4_0000_0000,
                minor_number: 0,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: None,
            opens: 0,
        }
    }

    fn alloc_device(node: &mut ControlNode<0, 0>, owner: u64, client: u32) -> u32 {
        let mut top = [0u8; 48];
        set_word(&mut top, 0, client);
        set_word(&mut top, 4, client);
        set_word(&mut top, 8, 0);
        set_word(&mut top, 12, 0x80);
        top[16..24].copy_from_slice(&0x7000_0100u64.to_le_bytes());
        let call = Call {
            // The device node is open, so the caller reaches the GPU (`nv_rs_rmapi_gpu_access`).
            caller: Caller {
                owner,
                pid: 0,
                admin: false,
                gpu_access: 1,
                pinned: false,
            },
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        // NV0080_ALLOC_PARAMETERS: hClientShare = the client, flags 2.
        let mut params = [0u8; 56];
        params[4..8].copy_from_slice(&client.to_le_bytes());
        params[48] = 2;
        let mut writes = UserWrites::default();
        assert_eq!(node.execute(&call, &mut top, &mut params, &mut writes), 0);
        assert_eq!(word(&top, 40), 0, "device alloc status");
        word(&top, 8)
    }

    fn alloc_root(node: &mut ControlNode<0, 0>, owner: u64, client: u32) {
        let mut top = [0u8; 48];
        set_word(&mut top, 0, client);
        set_word(&mut top, 4, 0);
        set_word(&mut top, 8, client);
        set_word(&mut top, 12, 0x41);
        let call = Call {
            caller: caller_for(owner),
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(node.execute(&call, &mut top, &mut [], &mut writes), 0);
        assert_eq!(word(&top, 40), 0);
    }

    fn query_build_version_v2(node: &mut ControlNode<0, 0>, owner: u64, client: u32) -> [u8; 1032] {
        let mut top = [0u8; 32];
        set_word(&mut top, 0, client);
        set_word(&mut top, 4, client);
        set_word(&mut top, 8, client::CMD_BUILD_VERSION_V2);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top, 24, 1032);
        let mut params = [0u8; 1032];
        let call = Call {
            caller: caller_for(owner),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(node.execute(&call, &mut top, &mut params, &mut writes), 0);
        assert_eq!(word(&top, 28), 0);
        params
    }

    fn query_build_version_v1(node: &mut ControlNode<0, 0>, owner: u64, client: u32) -> [u8; 64] {
        let mut top = [0u8; 32];
        set_word(&mut top, 0, client);
        set_word(&mut top, 4, client);
        set_word(&mut top, 8, client::CMD_BUILD_VERSION);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top, 24, 40);
        let mut params = [0u8; 40];
        set_word(&mut params, 0, 0x50);
        for index in 0..3 {
            params[8 + 8 * index..16 + 8 * index]
                .copy_from_slice(&(0x2000u64 * (index as u64 + 1)).to_le_bytes());
        }
        let call = Call {
            caller: caller_for(owner),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(node.execute(&call, &mut top, &mut params, &mut writes), 0);
        assert_eq!(word(&top, 28), 0);
        assert_eq!(writes.count, 3);
        let mut out = [0u8; 64];
        let text = writes.text(0);
        let copy_len = text.len().min(64);
        out[..copy_len].copy_from_slice(&text[..copy_len]);
        out
    }

    #[test]
    fn mixed_concurrent_clients_negotiate_without_colliding() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, true, b"620.73.04");

        let owner_580 = 0x1001u64;
        let owner_620 = 0x1002u64;
        let owner_570 = 0x1003u64;

        // 580.178.04 client negotiates first, then 620.73.04 client, then 570.124.06 client.
        let (rc, dec) = run_version_ioctl(&mut node, owner_580, true, 0, b"580.178.04");
        assert_eq!(rc, 0);
        assert_eq!(dec.reply, 1);
        assert_eq!(read_cstr(&dec.version_string), b"580.178.04");

        let (rc, dec) = run_version_ioctl(&mut node, owner_620, true, 0, b"620.73.04");
        assert_eq!(rc, 0);
        assert_eq!(dec.reply, 1);
        assert_eq!(read_cstr(&dec.version_string), b"620.73.04");

        let (rc, dec) =
            run_version_ioctl(&mut node, owner_570, true, u32::from(b'1'), b"570.124.06");
        assert_eq!(rc, 0);
        assert_eq!(dec.reply, 1);
        assert_eq!(read_cstr(&dec.version_string), b"570.124.06");

        // #1581: negotiations are per-file; the global fallback stays the preset.
        let mut global_ver = [0u8; 64];
        let global_len = node.active_version_for_test(&mut global_ver);
        assert_eq!(&global_ver[..global_len], b"620.73.04");

        // Each concurrent client still sees its own negotiated version across 0xd2 cmd='2', 0x13e, and 0x101.
        alloc_root(&mut node, owner_580, 0xc100_0001);
        alloc_root(&mut node, owner_620, 0xc200_0001);
        alloc_root(&mut node, owner_570, 0xc300_0001);

        for (owner, client, expected) in [
            (owner_580, 0xc100_0001u32, &b"580.178.04"[..]),
            (owner_620, 0xc200_0001u32, &b"620.73.04"[..]),
            (owner_570, 0xc300_0001u32, &b"570.124.06"[..]),
        ] {
            let (rc, qdec) = run_version_ioctl(&mut node, owner, true, u32::from(b'2'), b"");
            assert_eq!(rc, 0);
            assert_eq!(qdec.reply, 1);
            assert_eq!(read_cstr(&qdec.version_string), expected);

            let v2 = query_build_version_v2(&mut node, owner, client);
            assert_eq!(read_cstr(&v2[..256]), expected);

            let v1 = query_build_version_v1(&mut node, owner, client);
            assert_eq!(read_cstr(&v1), expected);
        }

        // Device-node 0xd2 is still rejected with EINVAL.
        let (rc, _) = run_version_ioctl(&mut node, owner_580, false, 0, b"580.178.04");
        assert_eq!(rc, EINVAL);

        // Closing one file removes only its per-file state; the closed owner now
        // reads the global preset fallback (#1581), not another file's negotiation.
        node.close(owner_580);
        let (rc, qdec) = run_version_ioctl(&mut node, owner_580, true, u32::from(b'2'), b"");
        assert_eq!(rc, 0);
        assert_eq!(read_cstr(&qdec.version_string), b"620.73.04");
        let v2_620 = query_build_version_v2(&mut node, owner_620, 0xc200_0001);
        assert_eq!(read_cstr(&v2_620[..256]), b"620.73.04");
    }

    #[test]
    fn control_node_rejects_garbage_and_enforces_strict_mode() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, true, b"620.73.04");
        let owner = 0x2001u64;

        for bad in [&b""[..], b"XXXX", b"bad\x01"] {
            let (rc, dec) = run_version_ioctl(&mut node, owner, true, 0, bad);
            assert_eq!(rc, EINVAL);
            assert_eq!(dec.reply, 1);
            assert_eq!(read_cstr(&dec.version_string), b"620.73.04");
        }

        node.configure_version_for_test(true, false, b"580.178.04");
        let (rc, dec) = run_version_ioctl(&mut node, owner, true, 0, b"620.73.04");
        assert_eq!(rc, EINVAL);
        assert_eq!(dec.reply, 1);
        assert_eq!(read_cstr(&dec.version_string), b"580.178.04");

        let (rc, dec) = run_version_ioctl(&mut node, owner, true, 0, b"580.178.04");
        assert_eq!(rc, 0);
        assert_eq!(dec.reply, 1);
    }

    #[test]
    fn cross_file_0x101_uses_caller_owner_negotiated_version() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, false, b"550.54.14");

        let owner_a = 0x3001u64;
        let owner_b = 0x3002u64;
        let owner_c = 0x3003u64;
        let client_a = 0xc100_0001u32;

        let (rc, _) = run_version_ioctl(&mut node, owner_a, true, 0, b"580.178.04");
        assert_eq!(rc, 0);
        let (rc, _) = run_version_ioctl(&mut node, owner_b, true, 0, b"620.73.04");
        assert_eq!(rc, 0);
        alloc_root(&mut node, owner_a, client_a);

        // File B querying 0x101 with File A's live client handle receives B's negotiated version.
        let v1_b = query_build_version_v1(&mut node, owner_b, client_a);
        assert_eq!(read_cstr(&v1_b), b"620.73.04");

        // Unnegotiated File C querying 0x101 with File A's handle falls back to the store default.
        let v1_c = query_build_version_v1(&mut node, owner_c, client_a);
        assert_eq!(read_cstr(&v1_c), b"550.54.14");

        // Legacy converter's client-handle existence check still rejects unknown handles.
        let mut top = [0u8; 32];
        set_word(&mut top, 0, 0xdead_beef);
        set_word(&mut top, 4, 0xdead_beef);
        set_word(&mut top, 8, client::CMD_BUILD_VERSION);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top, 24, 40);
        let mut params = [0u8; 40];
        set_word(&mut params, 0, 0x50);
        let call = Call {
            caller: caller_for(owner_b),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(node.execute(&call, &mut top, &mut params, &mut writes), 0);
        assert_eq!(word(&top, 28), status::INVALID_CLIENT.0);
    }

    #[test]
    fn negotiated_version_slot_alloc_failure_returns_enomem() {
        extern crate std;
        use crate::rmapi::slab::{RmAlloc, SlotStorage};

        struct CappedSlots<T, const N: usize>(std::vec::Vec<Option<T>>);
        impl<T, const N: usize> SlotStorage<T> for CappedSlots<T, N> {
            const EMPTY: Self = Self(std::vec::Vec::new());
            fn as_slice(&self) -> &[Option<T>] {
                self.0.as_slice()
            }
            fn as_mut_slice(&mut self) -> &mut [Option<T>] {
                self.0.as_mut_slice()
            }
            fn push_none(&mut self) -> Option<usize> {
                if self.0.len() >= N {
                    return None;
                }
                let idx = self.0.len();
                self.0.push(None);
                Some(idx)
            }
        }
        struct CappedAlloc<const N: usize>;
        impl<const N: usize> RmAlloc for CappedAlloc<N> {
            type Slots<T> = CappedSlots<T, N>;
            type Vec<T> = std::vec::Vec<T>;
        }

        let make_req = |cmd: u32, text: &[u8]| {
            let mut version_string = [0u8; 64];
            version_string[..text.len()].copy_from_slice(text);
            let mut buf = [0u8; 72];
            RmApiVersion {
                cmd,
                reply: 0,
                version_string,
            }
            .encode(&mut buf)
            .unwrap();
            buf
        };

        let mut node: ControlNode<0, 0, CappedAlloc<2>> = ControlNode::new();
        node.configure_version_for_test(false, true, b"620.73.04");

        let mut req1 = make_req(0, b"580.178.04");
        assert_eq!(node.check_version_str(0x4001, &mut req1), 0);

        let mut req2 = make_req(0, b"620.73.04");
        assert_eq!(node.check_version_str(0x4002, &mut req2), 0);

        // Updating an existing owner when the table is full must not allocate and must succeed.
        let mut req1_upd = make_req(0, b"570.124.06");
        assert_eq!(node.check_version_str(0x4001, &mut req1_upd), 0);

        // A new owner when no slot can be allocated fails with -ENOMEM (-12) WITHOUT
        // publishing the rejected version to the global auto fallback or modifying the buffer.
        let mut req3 = make_req(0, b"550.54.14");
        let req3_before = req3;
        assert_eq!(node.check_version_str(0x4003, &mut req3), -12);
        assert_eq!(req3, req3_before);

        // Unnegotiated owner observes the preset fallback (`620.73.04`): a failed
        // negotiation publishes nothing (#1581), and successful ones are per-file.
        let mut q_unneg = make_req(u32::from(b'2'), b"");
        assert_eq!(node.check_version_str(0x4099, &mut q_unneg), 0);
        assert_eq!(
            read_cstr(&RmApiVersion::decode(&q_unneg).unwrap().version_string),
            b"620.73.04"
        );

        // Freeing one owner allows the retry to succeed; `550.54.14` is recorded
        // per-file (#1581), so the unnegotiated owner still reads the preset.
        node.close(0x4002);
        let mut req3_retry = make_req(0, b"550.54.14");
        assert_eq!(node.check_version_str(0x4003, &mut req3_retry), 0);
        let mut q_after = make_req(u32::from(b'2'), b"");
        assert_eq!(node.check_version_str(0x4099, &mut q_after), 0);
        assert_eq!(
            read_cstr(&RmApiVersion::decode(&q_after).unwrap().version_string),
            b"620.73.04"
        );
        let mut q3 = make_req(u32::from(b'2'), b"");
        assert_eq!(node.check_version_str(0x4003, &mut q3), 0);
        assert_eq!(
            read_cstr(&RmApiVersion::decode(&q3).unwrap().version_string),
            b"550.54.14"
        );

        // Existing owner retained its version.
        let mut q1 = make_req(u32::from(b'2'), b"");
        assert_eq!(node.check_version_str(0x4001, &mut q1), 0);
        assert_eq!(
            read_cstr(&RmApiVersion::decode(&q1).unwrap().version_string),
            b"570.124.06"
        );
    }

    #[test]
    fn build_version_0x101_size_query_survives_other_file_negotiation() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, true, b"580.178.04");
        let owner_a = 0x5001u64;
        let owner_b = 0x5002u64;
        let client_a = 0xc100_0001u32;
        alloc_root(&mut node, owner_a, client_a);

        // Unnegotiated owner_a queries 0x101 buffer size in auto mode -> gets 64-byte upper bound.
        let mut top = [0u8; 32];
        set_word(&mut top, 0, client_a);
        set_word(&mut top, 4, client_a);
        set_word(&mut top, 8, client::CMD_BUILD_VERSION);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top, 24, 40);
        let mut size_params = [0u8; 40];
        let call = Call {
            caller: caller_for(owner_a),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute(&call, &mut top, &mut size_params, &mut writes),
            0
        );
        assert_eq!(word(&top, 28), status::OK.0);
        let reported_size = word(&size_params, 0);
        assert_eq!(reported_size, 64);

        // Another file negotiates a maximum-length 63-byte version string.
        let long_ver = b"620.73.04.12345678901234567890123456789012345678901234567890123";
        assert_eq!(long_ver.len(), 63);
        let (rc, _) = run_version_ioctl(&mut node, owner_b, true, 0, long_ver);
        assert_eq!(rc, 0);

        // owner_a's write call using `reported_size` succeeds; another file's
        // negotiation does not change owner_a's reported version (#1581).
        let mut write_params = [0u8; 40];
        set_word(&mut write_params, 0, reported_size);
        for index in 0..3 {
            write_params[8 + 8 * index..16 + 8 * index]
                .copy_from_slice(&(0x1000u64 * (index as u64 + 1)).to_le_bytes());
        }
        assert_eq!(
            node.execute(&call, &mut top, &mut write_params, &mut writes),
            0
        );
        assert_eq!(word(&top, 28), status::OK.0);
        assert_eq!(read_cstr(writes.text(0)), b"580.178.04");
        // The negotiating file reads its own long version back.
        let (rc, dec_b) = run_version_ioctl(&mut node, owner_b, true, u32::from(b'2'), b"");
        assert_eq!(rc, 0);
        assert_eq!(read_cstr(&dec_b.version_string), long_ver);
    }

    #[test]
    fn build_version_0x101_size_query_survives_fixed_permissive_renegotiation() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, false, b"580.178.04");
        let owner = 0x5101u64;
        let client = 0xc100_0001u32;
        alloc_root(&mut node, owner, client);

        // Negotiate short version first, then query 0x101 size in fixed-permissive mode.
        let (rc, _) = run_version_ioctl(&mut node, owner, true, 0, b"580.178.04");
        assert_eq!(rc, 0);

        let mut top = [0u8; 32];
        set_word(&mut top, 0, client);
        set_word(&mut top, 4, client);
        set_word(&mut top, 8, client::CMD_BUILD_VERSION);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top, 24, 40);
        let mut size_params = [0u8; 40];
        let call = Call {
            caller: caller_for(owner),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute(&call, &mut top, &mut size_params, &mut writes),
            0
        );
        assert_eq!(word(&top, 28), status::OK.0);
        let reported_size = word(&size_params, 0);
        assert_eq!(reported_size, 64);

        // Same file renegotiates to a 63-byte version; size from earlier query must still fit.
        let long_ver = b"580.178.04.1234567890123456789012345678901234567890123456789012";
        assert_eq!(long_ver.len(), 63);
        let (rc, _) = run_version_ioctl(&mut node, owner, true, 0, long_ver);
        assert_eq!(rc, 0);

        let mut write_params = [0u8; 40];
        set_word(&mut write_params, 0, reported_size);
        for index in 0..3 {
            write_params[8 + 8 * index..16 + 8 * index]
                .copy_from_slice(&(0x1000u64 * (index as u64 + 1)).to_le_bytes());
        }
        assert_eq!(
            node.execute(&call, &mut top, &mut write_params, &mut writes),
            0
        );
        assert_eq!(word(&top, 28), status::OK.0);
        assert_eq!(read_cstr(writes.text(0)), long_ver);
    }

    #[test]
    fn registered_file_negotiation_and_close_do_not_clobber_target() {
        let mut node: ControlNode<0, 0> = ControlNode::new();
        node.configure_version_for_test(false, false, b"550.54.14");

        let owner_a = 0x6001u64;
        let owner_b = 0x6002u64;
        let client_a = 0xc100_0001u32;

        // Control file A negotiates 580.178.04 and allocates client_a.
        let (rc, _) = run_version_ioctl(&mut node, owner_a, true, 0, b"580.178.04");
        assert_eq!(rc, 0);
        alloc_root(&mut node, owner_a, client_a);

        // Control file B registered to control file A (caller.owner = owner_a, file_owner = owner_b)
        // negotiates 620.73.04 via 0xd2.
        let mut ver_req = [0u8; 72];
        let mut version_string = [0u8; 64];
        version_string[..b"620.73.04".len()].copy_from_slice(b"620.73.04");
        RmApiVersion {
            cmd: 0,
            reply: 0,
            version_string,
        }
        .encode(&mut ver_req)
        .unwrap();
        let reg_ver_call = Call {
            caller: caller_for(owner_a),
            escape: system::ESC_CHECK_VERSION_STR,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute_with_file_owner(
                &reg_ver_call,
                owner_b,
                &mut ver_req,
                &mut [],
                &mut writes
            ),
            0
        );

        // File A still retains 580.178.04 across 0xd2 query, 0x13e, and 0x101.
        let (rc, q_a) = run_version_ioctl(&mut node, owner_a, true, u32::from(b'2'), b"");
        assert_eq!(rc, 0);
        assert_eq!(read_cstr(&q_a.version_string), b"580.178.04");
        assert_eq!(
            read_cstr(&query_build_version_v2(&mut node, owner_a, client_a)[..256]),
            b"580.178.04"
        );
        assert_eq!(
            read_cstr(&query_build_version_v1(&mut node, owner_a, client_a)),
            b"580.178.04"
        );

        // File B querying 0x13e on A's client handle (using registered owner_a for handle
        // ownership and physical owner_b for version lookup) sees B's 620.73.04.
        let mut top_v2 = [0u8; 32];
        set_word(&mut top_v2, 0, client_a);
        set_word(&mut top_v2, 4, client_a);
        set_word(&mut top_v2, 8, client::CMD_BUILD_VERSION_V2);
        top_v2[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top_v2, 24, 1032);
        let mut params_v2 = [0u8; 1032];
        let reg_ctrl_call = Call {
            caller: caller_for(owner_a),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        assert_eq!(
            node.execute_with_file_owner(
                &reg_ctrl_call,
                owner_b,
                &mut top_v2,
                &mut params_v2,
                &mut writes
            ),
            0
        );
        assert_eq!(word(&top_v2, 28), status::OK.0);
        assert_eq!(read_cstr(&params_v2[..256]), b"620.73.04");

        // Closing file B (physical owner_b) leaves file A's negotiated version and client intact.
        assert_eq!(node.close(owner_b), 0);
        let (rc, q_a_after) = run_version_ioctl(&mut node, owner_a, true, u32::from(b'2'), b"");
        assert_eq!(rc, 0);
        assert_eq!(read_cstr(&q_a_after.version_string), b"580.178.04");
        assert_eq!(
            read_cstr(&query_build_version_v2(&mut node, owner_a, client_a)[..256]),
            b"580.178.04"
        );
    }

    #[test]
    fn detach_gpu_zero_preserves_other_gpu_tsg_tracking() {
        let mut node = ControlNode::<16, 16>::new();
        let _ = node
            .gpu_nice
            .register_tsg(
                1001,
                10,
                1000,
                b"app0",
                false,
                0,
                0,
                0xc1d0_0001,
                0x10,
                0,
                1,
            )
            .unwrap();
        let _ = node
            .gpu_nice
            .register_tsg(
                1002,
                20,
                1000,
                b"app1",
                false,
                0,
                1,
                0xc1d0_0002,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(node.gpu_nice.active_tsg_count(), 2);

        let _ = node.detach(0);
        assert_eq!(node.gpu_nice.active_tsg_count(), 1);
        assert_eq!(node.gpu_nice.active_pid_count(), 1);
        assert_eq!(node.gpu_nice.pid_summary(0).unwrap().pid, 1002);
    }

    #[test]
    fn legacy_forwarded_device_routes_child_tsg_and_cleans_up_on_close() {
        let mut node = ControlNode::<0, 0>::new();
        let owner = 0x1000u64;
        let client = 0xc1d0_0001u32;
        let dev = 0x0080_0001u32;
        let tsg = 0xa06c_0001u32;
        let gpu_id = 0x0000_0100u32;
        alloc_root(&mut node, owner, client);

        node.classes
            .insert_entry(crate::rmapi::gpu::Entry {
                client,
                handle: dev,
                parent: client,
                kind: crate::rmapi::gpu::Kind::Device,
                gpu_id,
                instance: 0,
                cache_instance: None,
                watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
                resource_locks: [0; 3],
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
            })
            .unwrap();

        let mut top = [0u8; 48];
        set_word(&mut top, 0, client);
        set_word(&mut top, 4, dev);
        set_word(&mut top, 8, tsg);
        set_word(&mut top, 12, 0xa06c);
        assert_eq!(node.escape_target_gpu_id(0x2b, &top, &[]), Some(gpu_id));

        assert_eq!(node.close(owner), 1);
        assert!(node.classes.find(client, dev).is_none());
    }

    #[test]
    fn prepare_alloc_stateless_matches_node_prepare() {
        let node = ControlNode::<8, 64>::new();
        let caller = Caller {
            owner: 1,
            pid: 1,
            admin: false,
            gpu_access: u32::MAX,
            pinned: false,
        };
        // Accepted RM_ALLOC (class 0x80 NV01_DEVICE_0, 32-byte params)
        let mut top = [0u8; 48];
        set_word(&mut top, 12, 0x80);
        set_quad(&mut top, 16, 0x7f00_0000_1000);
        let call = Call {
            caller,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let step = node.prepare(&call, &mut top);
        let (addr, len) = ControlNode::<8, 64>::prepare_alloc_stateless(true, &top);
        assert_eq!(step, Step::Copy { address: addr, len });
        assert_eq!(addr, 0x7f00_0000_1000);
        assert!(len > 0);

        // Under a driver profile the fast path sizes the copy as the locked path and the server do:
        // every class whose 615.71.09 size differs from the 580 table (trial 615-10: the TSG's 20
        // bytes against the server's 28 refused every CUDA context with INVALID_ARGUMENT).
        crate::rmapi::abi::set_thread_override(Some(crate::rmapi::abi::Abi::Gmc));
        for (class, size) in [
            (0xa06cu32, 28usize),
            (0x503b, 88),
            (0xc46f, 376),
            (0xc96f, 376),
        ] {
            let mut top = [0u8; 48];
            set_word(&mut top, 12, class);
            set_quad(&mut top, 16, 0x7f00_0000_2000);
            let stateless = ControlNode::<8, 64>::prepare_alloc_stateless(true, &top);
            assert_eq!(stateless, (0x7f00_0000_2000, size), "{class:#x}");
            assert_eq!(
                node.prepare(&call, &mut top),
                Step::Copy {
                    address: 0x7f00_0000_2000,
                    len: size
                },
                "{class:#x}"
            );
        }
        crate::rmapi::abi::set_thread_override(None);

        // Short/rejected buffer returns (0, 0)
        let mut short = [0u8; 8];
        assert_eq!(
            node.prepare(&call, &mut short),
            Step::Copy { address: 0, len: 0 }
        );
        assert_eq!(
            ControlNode::<8, 64>::prepare_alloc_stateless(true, &short),
            (0, 0)
        );
    }

    use crate::rmapi::memory::OsToken;

    #[derive(Default)]
    struct TrackOs {
        pin_calls: usize,
        io_lookups: usize,
        export_fd: i32,
        export_owner: u64,
        unlocked: [u64; 4],
        unlocked_len: usize,
    }
    impl OsMemory for TrackOs {
        fn alloc_pages(
            &mut self,
            gpu: u32,
            count: u64,
            page: u64,
            contiguous: bool,
            cache: u32,
            node: i32,
        ) -> Result<OsToken, NvStatus> {
            NoOs.alloc_pages(gpu, count, page, contiguous, cache, node)
        }
        fn free_pages(
            &mut self,
            gpu: u32,
            pages: OsToken,
            count: u64,
            contiguous: bool,
            cache: u32,
        ) {
            NoOs.free_pages(gpu, pages, count, contiguous, cache)
        }
        fn kernel_map(&mut self, gpu: u32, pages: OsToken, size: u64) -> Result<(), NvStatus> {
            NoOs.kernel_map(gpu, pages, size)
        }
        fn kernel_unmap(&mut self, gpu: u32, pages: OsToken) {
            NoOs.kernel_unmap(gpu, pages)
        }
        fn user_map(
            &mut self,
            pages: OsToken,
            page_index: u64,
            page_offset: u32,
            size: u64,
            protection: u32,
        ) -> Result<u64, NvStatus> {
            NoOs.user_map(pages, page_index, page_offset, size, protection)
        }
        fn user_unmap(&mut self, pages: OsToken, address: u64) {
            NoOs.user_unmap(pages, address)
        }
        fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64> {
            NoOs.match_offset(pages, address)
        }
        fn add_context(&mut self, context: &MappingContext) -> NvStatus {
            NoOs.add_context(context)
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            self.pin_calls += 1;
            Ok(MOCK_PIN_TOKEN)
        }
        fn unlock_user_pages(&mut self, lock: OsToken, _: u64, _: bool) {
            if self.unlocked_len < self.unlocked.len() {
                self.unlocked[self.unlocked_len] = lock;
                self.unlocked_len += 1;
            }
        }
        fn lookup_user_io(&mut self, address: u64, count: u64) -> NvStatus {
            self.io_lookups += 1;
            assert_eq!((address, count), (DESCRIPTOR_ADDRESS, DESCRIPTOR_PAGES));
            status::INVALID_ADDRESS
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            lock: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Ok(lock)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, gpu: u32, base: u64, size: u64) -> NvStatus {
            NoOs.reserve_page_tables(gpu, base, size)
        }
        fn flush_gpu_cache(&mut self, gpu: u32) {
            NoOs.flush_gpu_cache(gpu)
        }
        fn ctl_fd_owner(&self, fd: i32) -> Option<u64> {
            if fd == self.export_fd {
                Some(self.export_owner)
            } else {
                None
            }
        }
        fn map_video(
            &mut self,
            gpu: u32,
            offset: u64,
            length: u64,
            descriptor: i32,
        ) -> Result<u64, NvStatus> {
            NoOs.map_video(gpu, offset, length, descriptor)
        }
        fn unmap_video(&mut self, gpu: u32, address: u64) {
            NoOs.unmap_video(gpu, address)
        }
    }

    const DESCRIPTOR_ADDRESS: u64 = 0x7f00_0020_0000;
    const DESCRIPTOR_PAGES: u64 = 3;
    const DESCRIPTOR_TOKEN: u64 = 0xabcd;
    const MOCK_PIN_TOKEN: u64 = 0x1234;

    fn descriptor_top() -> [u8; 0x38] {
        let mut top = [0; 0x38];
        set_word(&mut top, 12, memory::CLASS_OS_DESCRIPTOR);
        set_word(&mut top, 16, 0x4000_1010);
        set_quad(&mut top, 24, DESCRIPTOR_ADDRESS);
        set_quad(&mut top, 32, DESCRIPTOR_PAGES * memory::PAGE_4K - 1);
        set_word(&mut top, 48, u32::MAX);
        top
    }

    fn pre_pin() -> OsDescPin {
        OsDescPin {
            address: DESCRIPTOR_ADDRESS,
            pages: DESCRIPTOR_PAGES,
            writable: true,
            status: 0,
            token: DESCRIPTOR_TOKEN,
            taken: false,
        }
    }

    fn descriptor_allocation(node: &mut ControlNode<0, 0>, owner: u64) -> (Call, [u8; 0x38]) {
        node.gpus.add(ga102_gpu()).unwrap();
        node.gpu_open(0).unwrap();
        let client = 0xc1d0_0001;
        let memory = 0x5c00_0071;
        alloc_root(node, owner, client);
        let device = alloc_device(node, owner, client);
        let mut top = descriptor_top();
        set_word(&mut top, 0, client);
        set_word(&mut top, 4, device);
        set_word(&mut top, 8, memory);
        let call = Call {
            caller: Caller {
                gpu_access: 1,
                ..caller_for(owner)
            },
            escape: escape::RM_ALLOC_MEMORY,
            control_node: false,
        };
        (call, top)
    }

    fn execute_descriptor(
        os: &mut TrackOs,
        slot: &mut OsDescPin,
        parent: Option<u32>,
    ) -> (NvStatus, Option<Backing>) {
        let mut node = ControlNode::<0, 0>::new();
        let (call, mut top) = descriptor_allocation(&mut node, 0x1001);
        if let Some(parent) = parent {
            set_word(&mut top, 4, parent);
        }
        assert_eq!(
            node.execute_full_with_file_owner(
                os,
                &mut NoEngine,
                &call,
                call.caller.owner,
                &mut top,
                &mut [],
                &mut [],
                &mut UserWrites::default(),
                Some(slot),
            ),
            0
        );
        let (client, handle) = (word(&top, 0), word(&top, 8));
        let backing = node
            .classes
            .memory
            .find(client, handle)
            .map(|obj| obj.backing);
        assert_eq!(
            node.server.object(client, handle).is_some(),
            backing.is_some()
        );
        (NvStatus(word(&top, 40)), backing)
    }

    #[test]
    fn kernel_descriptor_checks_flags_then_refuses_without_pinning() {
        let mut node = ControlNode::<0, 0>::new();
        let (call, mut top) = descriptor_allocation(&mut node, server::KERNEL_MODESET_OWNER);
        let mut os = TrackOs::default();
        for (flags, expected) in [
            (0x1010, status::INVALID_FLAGS),
            (0x4000_1010, status::NOT_SUPPORTED),
        ] {
            set_word(&mut top, 16, flags);
            assert_eq!(
                node.execute_full_kernel(
                    &mut os,
                    &mut NoEngine,
                    &call,
                    &mut top,
                    &mut [],
                    &mut [],
                    &mut UserWrites::default(),
                ),
                0
            );
            assert_eq!(NvStatus(word(&top, 40)), expected);
            assert_eq!((os.pin_calls, os.io_lookups), (0, 0));
        }
    }

    #[test]
    fn pre_pin_token_becomes_descriptor_backing() {
        let mut os = TrackOs::default();
        let mut slot = pre_pin();
        assert_eq!(
            execute_descriptor(&mut os, &mut slot, None),
            (
                status::OK,
                Some(Backing::UserPages {
                    lock: DESCRIPTOR_TOKEN,
                    pages: DESCRIPTOR_TOKEN,
                    writable: true,
                })
            )
        );
        assert!(slot.taken);
        assert_eq!(os.unlocked_len, 0);
        assert_eq!(os.pin_calls, 0);
    }

    #[test]
    fn failed_descriptor_allocation_releases_the_taken_pin() {
        let mut os = TrackOs::default();
        let mut slot = pre_pin();
        assert_eq!(
            execute_descriptor(&mut os, &mut slot, Some(0xdead)),
            (status::OBJECT_NOT_FOUND, None)
        );
        assert_eq!(&os.unlocked[..os.unlocked_len], &[DESCRIPTOR_TOKEN]);
        assert!(slot.taken);
        assert_eq!(os.pin_calls, 0);
    }

    #[test]
    fn pre_pin_mismatch_returns_invalid_state_without_pinning() {
        for mut slot in [
            OsDescPin {
                address: DESCRIPTOR_ADDRESS + memory::PAGE_4K,
                ..pre_pin()
            },
            OsDescPin {
                pages: DESCRIPTOR_PAGES + 1,
                ..pre_pin()
            },
            OsDescPin {
                writable: false,
                ..pre_pin()
            },
        ] {
            let mut os = TrackOs::default();
            assert_eq!(
                execute_descriptor(&mut os, &mut slot, None),
                (status::INVALID_STATE, None)
            );
            assert!(!slot.taken);
            assert_eq!(os.pin_calls, 0);
            assert_eq!(os.unlocked_len, 0);
            assert_eq!(os.io_lookups, 0);
        }
    }

    #[test]
    fn pre_pin_lookup_runs_only_for_invalid_address() {
        for (error, lookups) in [
            (status::INVALID_ADDRESS, 1),
            (status::INSUFFICIENT_RESOURCES, 0),
        ] {
            let mut os = TrackOs::default();
            let mut slot = OsDescPin {
                status: error.0,
                token: 0,
                ..pre_pin()
            };
            let result = execute_descriptor(&mut os, &mut slot, None);
            assert_eq!(os.io_lookups, lookups);
            assert_eq!(result, (error, None));
            assert!(!slot.taken);
            assert_eq!(os.pin_calls, 0);
            assert_eq!(os.unlocked_len, 0);
        }
    }

    #[test]
    fn pre_pin_cannot_be_taken_twice() {
        let mut os = TrackOs::default();
        let mut slot = pre_pin();
        assert_eq!(execute_descriptor(&mut os, &mut slot, None).0, status::OK);
        assert!(slot.taken);
        assert_eq!(
            slot.take(DESCRIPTOR_ADDRESS, DESCRIPTOR_PAGES, true),
            Err(status::INVALID_STATE)
        );
        assert_eq!(os.pin_calls, 0);
    }

    #[test]
    fn pre_pin_request_requires_valid_os_descriptor_allocation() {
        let mut top = descriptor_top();
        for packet in [&top[..], &top[..40]] {
            assert_eq!(
                memory::os_desc_prepin(escape::RM_ALLOC_MEMORY, packet).map(|request| (
                    request.address,
                    request.pages,
                    request.writable
                )),
                Some((DESCRIPTOR_ADDRESS, DESCRIPTOR_PAGES, true))
            );
        }
        assert!(memory::os_desc_prepin(escape::RM_ALLOC, &top).is_none());
        assert!(memory::os_desc_prepin(escape::RM_ALLOC_MEMORY, &top[..39]).is_none());
        set_word(&mut top, 12, 0x70);
        assert!(memory::os_desc_prepin(escape::RM_ALLOC_MEMORY, &top).is_none());
        set_word(&mut top, 12, memory::CLASS_OS_DESCRIPTOR);
        set_word(&mut top, 16, 0x1010);
        assert!(memory::os_desc_prepin(escape::RM_ALLOC_MEMORY, &top).is_none());
        set_word(&mut top, 16, 0x4000_1010);
        set_quad(&mut top, 24, DESCRIPTOR_ADDRESS + 1);
        assert!(memory::os_desc_prepin(escape::RM_ALLOC_MEMORY, &top).is_none());
    }

    #[test]
    fn pre_pin_layout_matches_ioctl_slot() {
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<OsDescPin>(), 32);
        assert_eq!(offset_of!(OsDescPin, address), 0);
        assert_eq!(offset_of!(OsDescPin, pages), 8);
        assert_eq!(offset_of!(OsDescPin, token), 16);
        assert_eq!(offset_of!(OsDescPin, status), 24);
        assert_eq!(offset_of!(OsDescPin, writable), 28);
        assert_eq!(offset_of!(OsDescPin, taken), 29);
    }

    #[test]
    fn external_user_pages_export_import_lifetime() {
        let mut node = ControlNode::<0, 0>::new();
        node.gpus.add(ga102_gpu()).unwrap();
        node.gpu_open(0).unwrap();
        let mut os = TrackOs {
            export_fd: 42,
            export_owner: 0xFD42,
            unlocked: [0; 4],
            unlocked_len: 0,
            ..Default::default()
        };
        let mut eng = NoEngine;
        let mut writes = UserWrites::default();

        let kms_owner = 0x1001;
        let peer_owner = 0x2002;
        let kms_client = 0xc1d0_0001u32;
        let peer_client = 0xc1d0_0002u32;
        let h_tmp = 0x1000_0001;
        let h_imp = 0x2000_0001;

        let caller_for = |owner: u64| Caller {
            owner,
            pid: 1,
            admin: false,
            gpu_access: u32::MAX,
            pinned: false,
        };

        alloc_root(&mut node, kms_owner, kms_client);
        let h_dev = alloc_device(&mut node, kms_owner, kms_client);
        alloc_root(&mut node, peer_owner, peer_client);
        let peer_dev = alloc_device(&mut node, peer_owner, peer_client);

        // Validation checks.
        assert_eq!(
            node.register_external_user_pages(kms_client, h_dev, h_tmp, 0, 0xCAFE, 0),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            node.register_external_user_pages(kms_client, h_dev, h_tmp, 0, 0xCAFE, 123),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            node.register_external_user_pages(0xDEAD, h_dev, h_tmp, 0, 0xCAFE, 0x2000),
            status::INVALID_CLIENT
        );

        // Register external DMA-BUF user pages under temporary handle h_tmp.
        assert_eq!(
            node.register_external_user_pages(kms_client, h_dev, h_tmp, 0, 0xCAFE, 0x2000),
            status::OK
        );

        // Export h_tmp to export FD 42 via 0x00003d05.
        let mut exp_top = [0u8; 32];
        set_word(&mut exp_top, 0, kms_client);
        set_word(&mut exp_top, 4, kms_client);
        set_word(&mut exp_top, 8, CMD_OS_UNIX_EXPORT_OBJECT_TO_FD);
        set_quad(&mut exp_top, 16, 0x1000);
        set_word(&mut exp_top, 24, 24);
        let mut exp_params = [0u8; 24];
        set_word(&mut exp_params, 0, 1); // NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM
        set_word(&mut exp_params, 4, h_dev);
        set_word(&mut exp_params, 8, h_dev);
        set_word(&mut exp_params, 12, h_tmp);
        set_word(&mut exp_params, 16, 42);
        let exp_call = Call {
            caller: caller_for(kms_owner),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &exp_call,
                &mut exp_top,
                &mut exp_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&exp_top, 28), status::OK.0);

        // Free temporary handle h_tmp: export FD pin must keep OsToken(0xCAFE) alive.
        let mut free_top = [0u8; 16];
        set_word(&mut free_top, 0, kms_client);
        set_word(&mut free_top, 4, h_dev);
        set_word(&mut free_top, 8, h_tmp);
        let free_call = Call {
            caller: caller_for(kms_owner),
            escape: escape::RM_FREE,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &free_call,
                &mut free_top,
                &mut [],
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&free_top, 12), status::OK.0);
        assert_eq!(
            os.unlocked_len, 0,
            "export FD must keep external backing pinned"
        );

        // Peer imports from FD 42 via 0x00003d06.
        let mut imp_top = [0u8; 32];
        set_word(&mut imp_top, 0, peer_client);
        set_word(&mut imp_top, 4, peer_client);
        set_word(&mut imp_top, 8, CMD_OS_UNIX_IMPORT_OBJECT_FROM_FD);
        set_quad(&mut imp_top, 16, 0x1000);
        set_word(&mut imp_top, 24, 20);
        let mut imp_params = [0u8; 20];
        set_word(&mut imp_params, 0, 42);
        set_word(&mut imp_params, 4, 1);
        set_word(&mut imp_params, 12, peer_dev);
        set_word(&mut imp_params, 16, h_imp);
        let imp_call = Call {
            caller: caller_for(peer_owner),
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &imp_call,
                &mut imp_top,
                &mut imp_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&imp_top, 28), status::OK.0);

        // Close export FD: imported peer handle h_imp must still keep OsToken(0xCAFE) alive.
        let export_owner = os.export_owner;
        node.close_full(&mut os, &mut eng, export_owner);
        assert_eq!(
            os.unlocked_len, 0,
            "imported RM handle must keep external backing pinned"
        );

        // Free peer's imported handle: last reference drops -> unlock_user_pages called once.
        let mut free_imp = [0u8; 16];
        set_word(&mut free_imp, 0, peer_client);
        set_word(&mut free_imp, 4, peer_dev);
        set_word(&mut free_imp, 8, h_imp);
        let free_imp_call = Call {
            caller: caller_for(peer_owner),
            escape: escape::RM_FREE,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &free_imp_call,
                &mut free_imp,
                &mut [],
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&free_imp, 12), status::OK.0);
        assert_eq!(&os.unlocked[..os.unlocked_len], &[0xCAFE]);

        // Forwarded GSP-RM device (recorded only in `classes` via
        // `on_gsp_legacy_object_alloc`, absent from `server`) must also be accepted
        // as a valid parent when registering external DMA-BUF user pages.
        let gsp_owner = 0x3003;
        let gsp_client = 0xc1d0_0003u32;
        let gsp_dev = 0x0080_0099u32;
        let gsp_tmp = 0x1000_0099u32;
        alloc_root(&mut node, gsp_owner, gsp_client);
        node.classes
            .insert_entry(crate::rmapi::gpu::Entry {
                client: gsp_client,
                handle: gsp_dev,
                parent: gsp_client,
                kind: Kind::Device,
                gpu_id: 0,
                instance: 0,
                cache_instance: None,
                watchdog: Default::default(),
                resource_locks: [0; 3],
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
            })
            .unwrap();
        assert_eq!(
            node.register_external_user_pages(gsp_client, gsp_dev, gsp_tmp, 0, 0xBEEF, 0x1000),
            status::OK
        );
    }

    #[test]
    fn legacy_gsp_subdevice_watchdog_controls_mirror_into_server_and_release_on_free() {
        use crate::rmapi::gpu::{
            CMD_RC_DISABLE_WATCHDOG, CMD_RC_ENABLE_WATCHDOG, CMD_RC_GET_WATCHDOG_INFO,
            CMD_RC_GET_WATCHDOG_TIMEOUT, CMD_RC_RELEASE_WATCHDOG_REQUESTS,
            CMD_RC_SOFT_DISABLE_WATCHDOG,
        };

        let mut node = ControlNode::<0, 0>::new();
        let mut gpu = ga102_gpu();
        gpu.facts = Some(crate::rmapi::gpu::GpuFacts::new(
            0x1720_00a1,
            0x2232_10de,
            0,
            0xa1,
        ));
        let gpu_id = gpu.card.gpu_id;
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();

        let owner = 0x4004u64;
        let other_owner = 0x5005u64;
        let client = 0xc1d0_0044u32;
        let dev = 0x0080_0044u32;
        let sub = 0x2080_0044u32;
        alloc_root(&mut node, owner, client);

        // Simulate `on_gsp_legacy_object_alloc`: device and subdevice exist only in `classes`.
        node.classes
            .insert_entry(crate::rmapi::gpu::Entry {
                client,
                handle: dev,
                parent: client,
                kind: Kind::Device,
                gpu_id,
                instance: 0,
                cache_instance: None,
                watchdog: Default::default(),
                resource_locks: [0; 3],
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
            })
            .unwrap();
        node.classes
            .insert_entry(crate::rmapi::gpu::Entry {
                client,
                handle: sub,
                parent: dev,
                kind: Kind::Subdevice,
                gpu_id,
                instance: 0,
                cache_instance: None,
                watchdog: Default::default(),
                resource_locks: [0; 3],
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
            })
            .unwrap();
        assert!(node.server.resource_meta(client, dev).is_none());
        assert!(node.server.resource_meta(client, sub).is_none());

        let mut os = NoOs;
        let mut eng = NoEngine;
        let caller = Caller {
            owner,
            pid: 42,
            admin: false,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let other_caller = Caller {
            owner: other_owner,
            pid: 43,
            admin: false,
            gpu_access: u32::MAX,
            pinned: false,
        };

        let run_wd_ctrl = |node: &mut ControlNode<0, 0>,
                           caller: Caller,
                           obj: u32,
                           cmd: u32,
                           params: &mut [u8]|
         -> u32 {
            let mut local_os = NoOs;
            let mut local_eng = NoEngine;
            let mut writes = UserWrites::default();
            let mut top = [0u8; 32];
            set_word(&mut top, 0, client);
            set_word(&mut top, 4, obj);
            set_word(&mut top, 8, cmd);
            set_quad(&mut top, 16, if params.is_empty() { 0 } else { 0x1000 });
            set_word(&mut top, 24, params.len() as u32);
            let call = Call {
                caller,
                escape: escape::RM_CONTROL,
                control_node: true,
            };
            assert_eq!(
                node.execute_full(
                    &mut local_os,
                    &mut local_eng,
                    &call,
                    &mut top,
                    params,
                    &mut [],
                    &mut writes,
                ),
                0
            );
            word(&top, 28)
        };

        // Unowned caller and unknown handle still get exact Server errors without creating mirrors.
        let mut wd_info = [0u8; 4];
        assert_eq!(
            run_wd_ctrl(
                &mut node,
                other_caller,
                sub,
                CMD_RC_GET_WATCHDOG_INFO,
                &mut wd_info
            ),
            status::INVALID_CLIENT.0
        );
        assert_eq!(
            run_wd_ctrl(
                &mut node,
                caller,
                0xdead_beef,
                CMD_RC_GET_WATCHDOG_INFO,
                &mut wd_info
            ),
            status::OBJECT_NOT_FOUND.0
        );
        assert!(node.server.resource_meta(client, sub).is_none());

        // Host watchdog controls on the legacy GSP-allocated subdevice mirror (dev, sub) cleanly.
        assert_eq!(
            run_wd_ctrl(
                &mut node,
                caller,
                sub,
                CMD_RC_GET_WATCHDOG_INFO,
                &mut wd_info
            ),
            status::OK.0
        );
        assert_eq!(word(&wd_info, 0), 0);
        assert!(node.server.resource_meta(client, dev).is_some());
        assert!(node.server.resource_meta(client, sub).is_some());

        let mut timeout = [0u8; 4];
        assert_eq!(
            run_wd_ctrl(
                &mut node,
                caller,
                sub,
                CMD_RC_GET_WATCHDOG_TIMEOUT,
                &mut timeout
            ),
            status::OK.0
        );
        assert_eq!(word(&timeout, 0), 1);

        assert_eq!(
            run_wd_ctrl(&mut node, caller, sub, CMD_RC_DISABLE_WATCHDOG, &mut []),
            status::OK.0
        );
        assert_eq!(
            run_wd_ctrl(
                &mut node,
                caller,
                sub,
                CMD_RC_GET_WATCHDOG_INFO,
                &mut wd_info
            ),
            status::OK.0
        );
        assert_eq!(word(&wd_info, 0), 1);
        assert_eq!(
            node.gpus
                .facts_mut(gpu_id)
                .unwrap()
                .props
                .watchdog
                .disable_requests,
            1
        );

        // Freeing the subdevice via `free_native_subtree` (called by `on_gsp_object_free`)
        // cleans up the Server mirror and releases the client's watchdog disable request.
        node.free_native_subtree(&mut os, &mut eng, client, sub);
        assert!(node.server.resource_meta(client, sub).is_none());
        assert_eq!(
            node.gpus
                .facts_mut(gpu_id)
                .unwrap()
                .props
                .watchdog
                .disable_requests,
            0
        );

        // Re-test release/soft-disable/enable controls on a second legacy subdevice mirror.
        let sub2 = 0x2080_0045u32;
        node.classes
            .insert_entry(crate::rmapi::gpu::Entry {
                client,
                handle: sub2,
                parent: dev,
                kind: Kind::Subdevice,
                gpu_id,
                instance: 0,
                cache_instance: None,
                watchdog: Default::default(),
                resource_locks: [0; 3],
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
            })
            .unwrap();
        assert_eq!(
            run_wd_ctrl(
                &mut node,
                caller,
                sub2,
                CMD_RC_SOFT_DISABLE_WATCHDOG,
                &mut []
            ),
            status::OK.0
        );
        assert_eq!(
            run_wd_ctrl(
                &mut node,
                caller,
                sub2,
                CMD_RC_RELEASE_WATCHDOG_REQUESTS,
                &mut []
            ),
            status::OK.0
        );
        assert_eq!(
            run_wd_ctrl(&mut node, caller, sub2, CMD_RC_ENABLE_WATCHDOG, &mut []),
            status::OK.0
        );
        node.free_native_subtree(&mut os, &mut eng, client, dev);
        assert!(node.server.resource_meta(client, dev).is_none());
        assert!(node.server.resource_meta(client, sub2).is_none());
        assert_eq!(
            node.gpus
                .facts_mut(gpu_id)
                .unwrap()
                .props
                .watchdog
                .enable_requests,
            0
        );
    }

    #[test]
    fn ensure_server_subdevice_rolls_back_parent_only_when_newly_imported() {
        use crate::rmapi::gpu::CMD_RC_GET_WATCHDOG_INFO;

        let owner = 0x6006u64;
        let client = 0xc1d0_0066u32;
        let filler = 0x0080_0065u32;
        let dev = 0x0080_0066u32;
        let sub = 0x2080_0066u32;
        let caller = Caller {
            owner,
            pid: 66,
            admin: false,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let insert_legacy = |node: &mut ControlNode<0, 2>, gpu_id: u32| {
            node.classes
                .insert_entry(crate::rmapi::gpu::Entry {
                    client,
                    handle: dev,
                    parent: client,
                    kind: Kind::Device,
                    gpu_id,
                    instance: 0,
                    cache_instance: None,
                    watchdog: Default::default(),
                    resource_locks: [0; 3],
                    va_mode: 0,
                    va_plain: false,
                    default_va_geometry: false,
                    dma_offset: 0,
                    dma_limit: 0,
                    default_pdb: None,
                    default_space_id: 0,
                    ctxdma_flags: 0,
                    ctxdma_offset: 0,
                    ctxdma_limit: 0,
                    is_notifier: false,
                })
                .unwrap();
            node.classes
                .insert_entry(crate::rmapi::gpu::Entry {
                    client,
                    handle: sub,
                    parent: dev,
                    kind: Kind::Subdevice,
                    gpu_id,
                    instance: 0,
                    cache_instance: None,
                    watchdog: Default::default(),
                    resource_locks: [0; 3],
                    va_mode: 0,
                    va_plain: false,
                    default_va_geometry: false,
                    dma_offset: 0,
                    dma_limit: 0,
                    default_pdb: None,
                    default_space_id: 0,
                    ctxdma_flags: 0,
                    ctxdma_offset: 0,
                    ctxdma_limit: 0,
                    is_notifier: false,
                })
                .unwrap();
        };
        let alloc_client_2 = |node: &mut ControlNode<0, 2>| {
            let mut top = [0u8; 48];
            set_word(&mut top, 0, client);
            set_word(&mut top, 8, client);
            set_word(&mut top, 12, 0x41);
            let call = Call {
                caller,
                escape: escape::RM_ALLOC,
                control_node: true,
            };
            let mut writes = UserWrites::default();
            assert_eq!(node.execute(&call, &mut top, &mut [], &mut writes), 0);
            assert_eq!(word(&top, 40), 0);
        };
        let run_wd_info = |node: &mut ControlNode<0, 2>| -> u32 {
            let mut os = NoOs;
            let mut eng = NoEngine;
            let mut writes = UserWrites::default();
            let mut top = [0u8; 32];
            let mut wd_info = [0u8; 4];
            set_word(&mut top, 0, client);
            set_word(&mut top, 4, sub);
            set_word(&mut top, 8, CMD_RC_GET_WATCHDOG_INFO);
            set_quad(&mut top, 16, 0x1000);
            set_word(&mut top, 24, 4);
            let call = Call {
                caller,
                escape: escape::RM_CONTROL,
                control_node: true,
            };
            assert_eq!(
                node.execute_full(
                    &mut os,
                    &mut eng,
                    &call,
                    &mut top,
                    &mut wd_info,
                    &mut [],
                    &mut writes,
                ),
                0
            );
            word(&top, 28)
        };

        // Case 1: cap=2 with 1 slot occupied -> parent import takes last slot, subdevice import
        // fails with INSUFFICIENT_RESOURCES -> parent mirror must be rolled back cleanly while
        // preserving live `classes` metadata and freeing the slot for other allocations.
        let mut node = ControlNode::<0, 2>::new();
        let gpu = ga102_gpu();
        let gpu_id = gpu.card.gpu_id;
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        alloc_client_2(&mut node);
        let mut fh = filler;
        node.server
            .import_resource(&caller, client, client, &mut fh, 0x0080, 0xe0ac20, false)
            .unwrap();
        insert_legacy(&mut node, gpu_id);

        assert_eq!(run_wd_info(&mut node), status::INSUFFICIENT_RESOURCES.0);
        assert!(node.server.resource_meta(client, dev).is_none());
        assert!(node.server.resource_meta(client, sub).is_none());
        assert!(node.classes.find(client, dev).is_some());
        assert!(node.classes.find(client, sub).is_some());

        // The rolled-back slot is still available for another resource.
        let mut probe_h = 0x0080_0067u32;
        assert!(node
            .server
            .import_resource(
                &caller,
                client,
                client,
                &mut probe_h,
                0x0080,
                0xe0ac20,
                false
            )
            .is_ok());

        // Case 2: pre-existing parent mirror (`had_parent == true`) must NOT be removed when
        // subdevice import fails with INSUFFICIENT_RESOURCES.
        let mut node2 = ControlNode::<0, 2>::new();
        let gpu2 = ga102_gpu();
        let gpu_id2 = gpu2.card.gpu_id;
        node2.gpus.add(gpu2).unwrap();
        node2.gpu_open(0).unwrap();
        alloc_client_2(&mut node2);
        let mut dh = dev;
        node2
            .server
            .import_resource(&caller, client, client, &mut dh, 0x0080, 0xe0ac20, false)
            .unwrap();
        let mut fh2 = filler;
        node2
            .server
            .import_resource(&caller, client, client, &mut fh2, 0x0080, 0xe0ac20, false)
            .unwrap();
        insert_legacy(&mut node2, gpu_id2);

        assert_eq!(run_wd_info(&mut node2), status::INSUFFICIENT_RESOURCES.0);
        assert!(node2.server.resource_meta(client, dev).is_some());
        assert!(node2.server.resource_meta(client, sub).is_none());
        assert!(node2.classes.find(client, dev).is_some());
        assert!(node2.classes.find(client, sub).is_some());
    }

    #[test]
    fn kernel_nvos64_subdevice_nonstall_callback_bumps_event_generation() {
        use crate::rmapi::channel::NoEngine;
        use crate::rmapi::memory::{MappingContext, NoOs, OsToken};

        struct KernelCbOs;
        impl OsMemory for KernelCbOs {
            fn alloc_pages(
                &mut self,
                gpu: u32,
                count: u64,
                page: u64,
                contiguous: bool,
                cache: u32,
                node: i32,
            ) -> Result<OsToken, NvStatus> {
                NoOs.alloc_pages(gpu, count, page, contiguous, cache, node)
            }
            fn free_pages(
                &mut self,
                gpu: u32,
                pages: OsToken,
                count: u64,
                contiguous: bool,
                cache: u32,
            ) {
                NoOs.free_pages(gpu, pages, count, contiguous, cache)
            }
            fn kernel_map(&mut self, gpu: u32, pages: OsToken, size: u64) -> Result<(), NvStatus> {
                NoOs.kernel_map(gpu, pages, size)
            }
            fn kernel_unmap(&mut self, gpu: u32, pages: OsToken) {
                NoOs.kernel_unmap(gpu, pages)
            }
            fn user_map(
                &mut self,
                pages: OsToken,
                page_index: u64,
                page_offset: u32,
                size: u64,
                protection: u32,
            ) -> Result<u64, NvStatus> {
                NoOs.user_map(pages, page_index, page_offset, size, protection)
            }
            fn user_unmap(&mut self, pages: OsToken, address: u64) {
                NoOs.user_unmap(pages, address)
            }
            fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64> {
                NoOs.match_offset(pages, address)
            }
            fn add_context(&mut self, context: &MappingContext) -> NvStatus {
                NoOs.add_context(context)
            }
            fn lock_user_pages(
                &mut self,
                address: u64,
                count: u64,
                writable: bool,
            ) -> Result<OsToken, NvStatus> {
                NoOs.lock_user_pages(address, count, writable)
            }
            fn unlock_user_pages(&mut self, lock: OsToken, count: u64, writable: bool) {
                NoOs.unlock_user_pages(lock, count, writable)
            }
            fn lookup_user_io(&mut self, address: u64, count: u64) -> NvStatus {
                NoOs.lookup_user_io(address, count)
            }
            fn register_user_pages(
                &mut self,
                gpu: u32,
                lock: OsToken,
                count: u64,
                unprotected: bool,
            ) -> Result<OsToken, NvStatus> {
                NoOs.register_user_pages(gpu, lock, count, unprotected)
            }
            fn unregister_user_pages(&mut self, gpu: u32, pages: OsToken, count: u64) {
                NoOs.unregister_user_pages(gpu, pages, count)
            }
            fn reserve_page_tables(&mut self, gpu: u32, base: u64, size: u64) -> NvStatus {
                NoOs.reserve_page_tables(gpu, base, size)
            }
            fn flush_gpu_cache(&mut self, gpu: u32) {
                NoOs.flush_gpu_cache(gpu)
            }
            fn map_video(
                &mut self,
                gpu: u32,
                offset: u64,
                length: u64,
                descriptor: i32,
            ) -> Result<u64, NvStatus> {
                NoOs.map_video(gpu, offset, length, descriptor)
            }
            fn unmap_video(&mut self, gpu: u32, address: u64) {
                NoOs.unmap_video(gpu, address)
            }
            fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)> {
                (addr == 0xffff_8880_0000_7770)
                    .then_some((0xffff_ffff_c002_2220, 0xffff_8880_1234_5678))
            }
        }

        let mut node = ControlNode::<0, 0>::new();
        node.gpus.add(ga102_gpu()).unwrap();
        node.gpu_open(0).unwrap();

        let owner = crate::rmapi::server::KERNEL_MODESET_OWNER;
        let caller = Caller {
            owner,
            pid: 0,
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let client = 0xc1d0_0010u32;
        alloc_root(&mut node, owner, client);
        let device = alloc_device(&mut node, owner, client);
        let subdevice = 0x2080_0010u32;

        let mut os = KernelCbOs;
        let mut eng = NoEngine;
        let mut writes = UserWrites::default();

        let mut sub_top = [0u8; 48];
        set_word(&mut sub_top, 0, client);
        set_word(&mut sub_top, 4, device);
        set_word(&mut sub_top, 8, subdevice);
        set_word(&mut sub_top, 12, 0x2080);
        sub_top[16..24].copy_from_slice(&0x7000_0200u64.to_le_bytes());
        let mut sub_params = [0u8; 4];
        let sub_call = Call {
            caller,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        assert_eq!(
            node.execute_full_kernel(
                &mut os,
                &mut eng,
                &sub_call,
                &mut sub_top,
                &mut sub_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&sub_top, 40), status::OK.0);

        let gen_before = node.classes.events.generation;
        let h_event = 0x007e_0010u32;
        let mut ev_top = [0u8; 48];
        set_word(&mut ev_top, 0, client);
        set_word(&mut ev_top, 4, subdevice);
        set_word(&mut ev_top, 8, h_event);
        set_word(&mut ev_top, 12, event::CLASS_KERNEL_CALLBACK_EX);
        ev_top[16..24].copy_from_slice(&0x7000_0300u64.to_le_bytes());
        let mut ev_params = [0u8; event::PARAMS];
        set_word(&mut ev_params, 0, client);
        set_word(&mut ev_params, 4, subdevice);
        set_word(&mut ev_params, 8, event::CLASS_KERNEL_CALLBACK_EX);
        set_word(&mut ev_params, 12, event::FLAG_NONSTALL_INTR | 0x0c);
        ev_params[16..24].copy_from_slice(&0xffff_8880_0000_7770u64.to_le_bytes());

        assert!(event::fast_nonstall_may_mutate(escape::RM_ALLOC, &ev_top));
        let ev_call = Call {
            caller,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        assert_eq!(
            node.execute_full_kernel(
                &mut os,
                &mut eng,
                &ev_call,
                &mut ev_top,
                &mut ev_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&ev_top, 40), status::OK.0);
        assert_eq!(node.classes.events.generation, gen_before + 1);
        let ev = node
            .classes
            .events
            .events
            .iter()
            .flatten()
            .find(|e| e.client == client && e.handle == h_event)
            .expect("kernel nonstall callback registered");
        assert!(ev.nonstall);
        assert_eq!(ev.notify_index, 0x0800_000c);
        assert_eq!(ev.callback_fn, 0xffff_ffff_c002_2220);

        let mut free_top = [0u8; 16];
        set_word(&mut free_top, 0, client);
        set_word(&mut free_top, 4, subdevice);
        set_word(&mut free_top, 8, h_event);
        assert!(event::fast_nonstall_may_mutate(escape::RM_FREE, &free_top));
        let free_call = Call {
            caller,
            escape: escape::RM_FREE,
            control_node: true,
        };
        assert_eq!(
            node.execute_full_kernel(
                &mut os,
                &mut eng,
                &free_call,
                &mut free_top,
                &mut [],
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&free_top, 12), status::OK.0);
        assert_eq!(node.classes.events.generation, gen_before + 2);
    }

    #[test]
    fn close_full_purges_separate_file_os_event_and_bumps_generation() {
        use crate::rmapi::channel::NoEngine;
        use crate::rmapi::memory::NoOs;

        let mut node = ControlNode::<0, 0>::new();
        node.gpus.add(ga102_gpu()).unwrap();
        node.gpu_open(0).unwrap();

        let owner_closing = 0x1001u64;
        let owner_event_file = 0x2002u64;
        let owner_live = 0x3003u64;
        let client_closing = 0xc1d0_0101u32;
        let client_live = 0xc1d0_0102u32;
        let client_os_only = 0xc1d0_0103u32;
        let owner_os_only = 0x4004u64;

        let mut os = NoOs;
        let mut eng = NoEngine;
        let mut writes = UserWrites::default();

        let mk_caller = |owner: u64| Caller {
            owner,
            pid: 99,
            admin: false,
            gpu_access: u32::MAX,
            pinned: false,
        };

        for (owner, client) in [
            (owner_closing, client_closing),
            (owner_live, client_live),
            (owner_os_only, client_os_only),
        ] {
            let mut root_top = [0u8; 48];
            set_word(&mut root_top, 0, client);
            set_word(&mut root_top, 8, client);
            set_word(&mut root_top, 12, 0x0041);
            assert_eq!(
                node.execute_full(
                    &mut os,
                    &mut eng,
                    &Call {
                        caller: mk_caller(owner),
                        escape: escape::RM_ALLOC,
                        control_node: true,
                    },
                    &mut root_top,
                    &mut [],
                    &mut [],
                    &mut writes,
                ),
                0
            );
            assert_eq!(word(&root_top, 40), status::OK.0);
        }
        let dev = alloc_device(&mut node, owner_closing, client_closing);
        let sub = 0x2080_0101u32;

        // Subdevice for closing client.
        let mut sub_top = [0u8; 48];
        set_word(&mut sub_top, 0, client_closing);
        set_word(&mut sub_top, 4, dev);
        set_word(&mut sub_top, 8, sub);
        set_word(&mut sub_top, 12, 0x2080);
        sub_top[16..24].copy_from_slice(&0x7000_0200u64.to_le_bytes());
        let mut sub_params = [0u8; 4];
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &Call {
                    caller: mk_caller(owner_closing),
                    escape: escape::RM_ALLOC,
                    control_node: true,
                },
                &mut sub_top,
                &mut sub_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&sub_top, 40), status::OK.0);

        // Register OS-event destinations for all three clients on the same separate event file.
        for (client, fd) in [
            (client_closing, 77u32),
            (client_live, 88),
            (client_os_only, 99),
        ] {
            let mut os_top = [0u8; event::ESCAPE_BYTES];
            set_word(&mut os_top, 0, client);
            set_word(&mut os_top, 8, fd);
            assert_eq!(
                node.execute_full(
                    &mut os,
                    &mut eng,
                    &Call {
                        caller: mk_caller(owner_event_file),
                        escape: event::ESC_ALLOC_OS_EVENT,
                        control_node: true,
                    },
                    &mut os_top,
                    &mut [],
                    &mut [],
                    &mut writes,
                ),
                0
            );
            assert_eq!(word(&os_top, 12), status::OK.0);
        }

        // Bind a non-stall OS event on `client_closing` targeting `owner_event_file` (`fd = 77`).
        let mut ev_top = [0u8; 48];
        set_word(&mut ev_top, 0, client_closing);
        set_word(&mut ev_top, 4, sub);
        set_word(&mut ev_top, 8, 0x0079_0101);
        set_word(&mut ev_top, 12, event::CLASS_OS_EVENT);
        ev_top[16..24].copy_from_slice(&0x7000_0300u64.to_le_bytes());
        let mut ev_params = [0u8; event::PARAMS];
        set_word(&mut ev_params, 0, client_closing);
        set_word(&mut ev_params, 4, sub);
        set_word(&mut ev_params, 8, event::CLASS_OS_EVENT);
        set_word(&mut ev_params, 12, event::FLAG_NONSTALL_INTR | 0x0c);
        ev_params[16..24].copy_from_slice(&77u64.to_le_bytes());
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &Call {
                    caller: mk_caller(owner_closing),
                    escape: escape::RM_ALLOC,
                    control_node: true,
                },
                &mut ev_top,
                &mut ev_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(word(&ev_top, 40), status::OK.0);

        let find_os_record = |node: &ControlNode<0, 0>, client: u32, fd: u32| {
            node.classes
                .events
                .os
                .iter()
                .flatten()
                .copied()
                .find(|r| r.client == client && r.fd == fd)
        };

        // Closing `owner_closing` purges its cross-file OS-event record and non-stall event,
        // bumps `events.generation`, and preserves `client_live`'s record on `owner_event_file`.
        let gen_before_close = node.classes.events.generation;
        assert_eq!(node.close_full(&mut os, &mut eng, owner_closing), 1);
        assert!(node.classes.events.generation > gen_before_close);
        assert!(find_os_record(&node, client_closing, 77).is_none());
        assert!(node
            .classes
            .events
            .events
            .iter()
            .flatten()
            .all(|e| e.client != client_closing));
        assert_eq!(
            find_os_record(&node, client_live, 88)
                .expect("live client OS-event preserved")
                .file,
            owner_event_file
        );

        // Even when a closing client only had a cross-file OS-event record (no event handle),
        // `close_full` still clears it and bumps `events.generation`.
        let gen_before_os_only = node.classes.events.generation;
        assert_eq!(node.close_full(&mut os, &mut eng, owner_os_only), 1);
        assert_eq!(node.classes.events.generation, gen_before_os_only + 1);
        assert!(find_os_record(&node, client_os_only, 99).is_none());
        assert!(find_os_record(&node, client_live, 88).is_some());
    }
}
