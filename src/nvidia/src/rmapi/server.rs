//! The resource server's handle database as the original keeps it, and the alloc, free
//! and control entry rules in front of it.
//!
//! Original path (all executed by the oracle):
//! `_nv000646rm`/`_nv000647rm` -> `_nv054201rm` (rmapiAllocWithSecInfo) -> `_nv056297rm`
//! (serverAllocResource) -> client factory or `_nv056299rm` (serverAllocResourceUnderLock);
//! `_nv000641rm` -> `_nv054234rm` -> `_nv056325rm` (serverFreeResourceTree);
//! `_nv000653rm` -> `_nv014199rm` -> `_nv015942rm` (_rmapiRmControl) -> `_nv056303rm`.
//!
//! Rules and where each one comes from are tabulated in
//! `analysis/closed-driver-580/rmapi-implementation-notes.md`. Storage is fixed-size: when a
//! table is full the request fails with INSUFFICIENT_RESOURCES, where the original would
//! only fail on memory exhaustion.
use crate::resources::{self, ResourceDescriptor};
use crate::rmapi::abi;
use crate::rmapi::client::{self, ShareList, SystemView, UserWrites};
use crate::rmapi::control_access::PrivLevel;
use crate::rmapi::control_table::ControlMethod;
use crate::rmapi::slab::{DefaultAlloc, DynVec, HandleIndex, RmAlloc, Slab};
use crate::rmapi::{escape, r620_translate, status};
use nv_rs_abi::NvStatus;

/// `_nv054244rm` passes this base to `_nv056365rm` (serverSetClientHandleBase).
pub const CLIENT_HANDLE_BASE: u32 = 0xc1d0_0000;
pub const CLIENT_INDEX_MASK: u32 = 0x000f_ffff;
pub const CLIENT_BUCKET_MASK: u32 = 0x3ff;
pub const CLIENT_BUCKET_COUNT: u32 = 0x400;
/// Generated resource handles: RsClient+0xa0 (start) and +0xa4 (count).
pub const RESOURCE_HANDLE_BASE: u32 = 0xcaf0_0000;
pub const RESOURCE_HANDLE_COUNT: u32 = 0x0008_0000;
/// Range a caller may not choose handles from: RsClient+0xa8..=+0xb0, set by the RmClient
/// constructor `_nv054356rm` through `_nv019566rm(client, 0xc9f00000, 0x80000)`.
pub const RESTRICTED_FIRST: u32 = 0xc9f0_0000;
pub const RESTRICTED_LAST: u32 = 0xc9f7_ffff;
/// Reserved range of internal client handles used by the driver outside the user handle
/// allocator (`INTERNAL_CLIENT_MODESET_VRAM`, `INTERNAL_CLIENT_GOLDEN`, and future internal
/// clients). Non-kernel callers may never allocate or collide with any handle in this range.
pub const INTERNAL_CLIENT_FIRST: u32 = 0xc1e0_f000;
pub const INTERNAL_CLIENT_LAST: u32 = 0xc1e0_ffff;
/// Client handles the driver uses outside this server: the GSP-RM golden-context client
/// (`ga10x_objects`) and the owner of the modeset scanout records (`rmapi_node`).
pub const INTERNAL_CLIENT_GOLDEN: u32 = 0xc1e0_f001;
pub const INTERNAL_CLIENT_MODESET_VRAM: u32 = 0xc1e0_f000;

/// Returns `true` if `handle` falls in the driver's reserved internal client range (including
/// the legacy `0xc1d0_f000` modeset handle).
pub const fn is_reserved_internal_client(handle: u32) -> bool {
    (handle >= INTERNAL_CLIENT_FIRST && handle <= INTERNAL_CLIENT_LAST) || handle == 0xc1d0_f000
}
/// NVOC class id of RmClientResource, the class of every client's root object.
pub const CLIENT_CLASS_ID: u32 = 0x37a701;
pub const ROOT_CLASS: u32 = escape::ROOT_CLIENT_CLASS;

const CLASS_PRIVILEGED: u32 = 0x200;
const CLASS_KERNEL_PRIVILEGED: u32 = 0x400;
const CLASS_INTERNAL_ONLY: u32 = 0x80;
const ALLOC_FLAG_SERIALIZED: u32 = 1;
const CONTROL_FLAGS_REJECTED: u32 = 3;
pub(crate) const CONTROL_FLAG_SERIALIZED: u32 = 4;

/// Owner tag for in-kernel RM API callers (`rm_kernel_rmapi_op` / `nvidia-modeset`).
pub const KERNEL_MODESET_OWNER: u64 = 0x4d4f_4445_5345_5400;

/// Who issued the request: the file it came through (the original compares the client's
/// `nv_file_private_t` with the caller's) and whether the caller is an administrator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caller {
    pub owner: u64,
    /// Calling process id (`os_get_current_process`), recorded on client creation for
    /// ChID isolation; 0 falls back to `owner`.
    pub pid: u32,
    pub admin: bool,
    /// Bit n: the calling process holds the device node with minor number n open
    /// (`nv_is_gpu_accessible` of the open layer walks the process's descriptors).
    pub gpu_access: u32,
    /// The request is the kernel-built allocation of `NV_ESC_RM_ALLOC_MEMORY` (class 0x71
    /// with a pinned page array), which user callers cannot issue themselves.
    pub pinned: bool,
}

impl Caller {
    /// True when the request originates from an in-kernel RM client (`RS_PRIV_LEVEL_KERNEL`).
    pub const fn is_kernel(&self) -> bool {
        self.owner == KERNEL_MODESET_OWNER
    }

    /// The privilege level the control prologue checks the caller at (`API_SECURITY_INFO.privLevel`).
    pub const fn priv_level(&self) -> PrivLevel {
        if self.is_kernel() {
            PrivLevel::Kernel
        } else {
            PrivLevel::of_user(self.admin)
        }
    }
}

/// One object as class code sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectRef {
    pub client: u32,
    pub handle: u32,
    pub parent: u32,
    pub class: u32,
    pub internal_class: u32,
}

/// What a constructor may ask about the request beyond its own object.
pub struct Scope<'a> {
    pub caller: &'a Caller,
    /// The file that owns a client handle; `None` when no such client exists.
    pub owner_of: &'a dyn Fn(u32) -> Option<u64>,
    /// The ChID isolation id of a client handle (its creation `pid` when non-zero, else
    /// its owning file); `None` when no such client exists.
    pub isolation_of: &'a dyn Fn(u32) -> Option<u64>,
    /// An allocation the constructor makes itself through the internal RM API, as the
    /// original's constructors do (a channel group's graphics context objects, a
    /// channel's physical channel): a child of `parent` (an object of the same client) of
    /// class `class`, with a generated handle, which is returned. The resource exists once
    /// the constructor has succeeded; a failing constructor leaves only the handle
    /// counter advanced. `None` when no handle or no room is left.
    pub internal: &'a dyn Fn(u32, u32) -> Option<u32>,
}

/// Internal allocations one constructor can make (up to 6 for a device-parented channel
/// that creates its own RM-allocated TSG, 0x93, 0x90, 2 legacy shares, and 0xc572).
pub const INTERNAL_PER_REQUEST: usize = 8;

/// Class-specific behaviour behind the resource server. A constructor runs after every
/// server check has passed and the handle has been assigned.
pub trait Objects {
    fn construct(
        &mut self,
        object: &ObjectRef,
        descriptor: &'static ResourceDescriptor,
        params: &mut [u8],
        scope: &Scope,
    ) -> NvStatus;
    fn destruct(&mut self, object: &ObjectRef);
    fn control(
        &mut self,
        object: &ObjectRef,
        method: &ControlMethod,
        params: &mut [u8],
    ) -> NvStatus;
    /// Whether `candidate` has registered itself as a dependant of `object`
    /// (`refAddDependant`). Queried during `clientUpdatePendingFreeList` to enumerate
    /// live dependants in `(internal_class, handle)` order. This is a read-only
    /// predicate; callers may skip candidates that cannot be selected.
    fn depends_on(&self, _candidate: &ObjectRef, _object: &ObjectRef) -> bool {
        false
    }
    /// Fast pre-check before scanning every client resource in `next_dependant`.
    /// Returning `false` promises `depends_on(candidate, object)` is `false` for all
    /// live candidates.
    fn may_have_dependants(&self, _object: &ObjectRef) -> bool {
        true
    }
    /// An internal resource handle that `object`'s destructor frees via a nested
    /// `pRmApi->Free` (e.g., a channel's RM-allocated 0xa06c group, or a group's
    /// 0x90 KernelGraphicsContext when invalidated).
    fn nested_free(&self, _object: &ObjectRef) -> Option<u32> {
        None
    }
    /// A command of the client object that reads other objects of the client (0xd01).
    fn client_control(&mut self, _client: u32, _cmd: u32, _params: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

/// No class other than the client is available: constructors and controls answer
/// NOT_SUPPORTED. This is the production table of the first slice.
pub struct NoObjects;
impl Objects for NoObjects {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn destruct(&mut self, _: &ObjectRef) {}
    fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

/// NVOS21/NVOS64 fields the server reads and writes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alloc {
    pub root: u32,
    pub parent: u32,
    pub new: u32,
    pub class: u32,
    pub flags: u32,
}

/// NVOS54 fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    pub client: u32,
    pub object: u32,
    pub cmd: u32,
    pub flags: u32,
    pub params_size: u32,
    pub pointer_nonnull: bool,
}

/// What the adapter does before it calls [`Server::control`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlPlan {
    /// Finished without touching the parameter block.
    Done(NvStatus),
    /// Copy this many bytes of the parameter block in, call `control`, copy them back.
    Copy(usize),
}

/// Classes whose NVOC `resCanCopy` method is `NV_FALSE` (`g_mig_{config,monitor}_session_nvoc.h`),
/// so stock `serverCopyResource` (`rs_server.c:1725-1729`) and `RmExportObject`
/// (`rmobjexportimport.c:499-506`) reject duplication/export with `NV_ERR_INVALID_ARGUMENT`.
pub(crate) const fn is_non_copyable_class(class: u32) -> bool {
    matches!(class, 0xc639 | 0xc640)
}

/// Validated destination/source authorization and `resCanCopy` state produced by
/// [`Server::validate_dup`] for [`Server::commit_dup`].
#[derive(Clone, Copy)]
pub(crate) struct ValidatedDup {
    dst_client_slot: usize,
    dst_client: u32,
    dst_parent: u32,
    class: u32,
    internal_class: u32,
    high_priority: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Freed {
    pub status: NvStatus,
    /// The request freed a client itself: the caller purges that client's OS events
    /// (`_nv054153rm`).
    pub client: bool,
}

const MAX_CLIENT_GPUS: usize = 8;

#[derive(Clone, Copy)]
struct Client {
    handle: u32,
    owner: u64,
    pid: u32,
    /// RsClient+0xb8: next generated resource index.
    generator: u32,
    share: ShareList,
    /// Sticky set of GPUs (`gpu_id != 0`) this client has touched via devices, allocations,
    /// DMA mappings, or GSP sessions (survives remote FREE and GPU teardown).
    gpus: [u32; MAX_CLIENT_GPUS],
    gpus_overflow: bool,
}

impl Client {
    /// Whether the client was allocated through file `owner`.
    fn owned_by(&self, owner: u64) -> bool {
        self.owner == owner
    }
}

#[derive(Clone, Copy)]
struct Resource {
    instance_id: u64,
    client: u32,
    handle: u32,
    parent: u32,
    class: u32,
    internal_class: u32,
    high_priority: bool,
    /// Destroyed as a dependant of another resource; the handle is still assigned.
    invalidated: bool,
    /// Explicit cross-client share policy (`NV_ESC_RM_SHARE` / `_nv000663rm`).
    shared_all: bool,
    shared_pid: u32,
    /// Number of live direct child resources (`parent == self.handle`), used to skip
    /// scanning the resource slab in `update_pending` for leaf objects.
    child_count: u32,
}

pub struct Server<const C: usize, const R: usize, A: RmAlloc = DefaultAlloc> {
    clients: Slab<Client, C, A>,
    resources: Slab<Resource, R, A>,
    /// O(1) chained hash index over `resources` keyed by `(client, handle)`.
    res_index: HandleIndex<A>,
    /// RsServer `clientCurrentHandleIndex`.
    client_index: u32,
    next_instance_id: u64,
    /// Pending-free list of the request being served (slot numbers).
    order: DynVec<usize, A>,
}

impl<const C: usize, const R: usize, A: RmAlloc> Default for Server<C, R, A> {
    fn default() -> Self {
        Self::new()
    }
}

/// A command with a zero command or interface field is a NULL command: it succeeds before
/// any other check.
pub const fn is_null_command(cmd: u32) -> bool {
    cmd & 0x3fff == 0
}

/// R620 (620.73.04) resized RM controls whose parameter struct size changed relative to
/// the 580.178.04 export table (`captures/golden/controls.tsv`, `ctrl2080{gpu,fb,nvlink}.h`).
pub const fn r620_resized_control(cmd: u32) -> Option<u32> {
    match cmd {
        0x0073_010c => Some(20),
        0x0073_1369 => Some(64),
        0x2080_0102 => Some(588),
        0x2080_0110 => Some(68),
        0x2080_012f => Some(1_824),
        0x2080_019f => Some(688),
        0x2080_01a3 => Some(320),
        0x2080_121b => Some(10_264),
        0x2080_1361 => Some(8_208),
        0x2080_3002 => Some(27_704),
        0x2080_3083 => Some(40),
        0x2080_852e => Some(1_432),
        0x2080_852f => Some(844),
        0x2080_a612 => Some(54_352),
        0x2080_a618 => Some(20_512),
        0x2081_0108 => Some(1_376),
        _ => None,
    }
}

/// R595 (595.112.07) resized RM controls that `r620_translate` maps onto the 580.178.04 layout:
/// sizes from the 595 `nv-kernel.o_binary` export table, equal to `libcuda.so.595.112.07`'s
/// paramsSize immediates. Other 595 resizes stay refused (no verified translation).
pub const fn r595_resized_control(cmd: u32) -> Option<u32> {
    match cmd {
        0x2080_012f => Some(1_664),
        0x2080_019f => Some(400),
        0x2080_3002 => Some(13_864),
        _ => None,
    }
}

/// Whether `size` is the R620 or R595 size of `cmd` (accepted next to the 580 table size).
pub const fn resized_control_matches(cmd: u32, size: u32) -> bool {
    matches!(r620_resized_control(cmd), Some(s) if s == size)
        || matches!(r595_resized_control(cmd), Some(s) if s == size)
}

/// Controls that 580.178.04 exports PRIVILEGED (`RMCTRL_FLAGS_PRIVILEGED`, 0x4) and 615.71.09 and later export
/// NON_PRIVILEGED (0x8) with the same parameter block. `0x2080_2a0c` is `NV2080_CTRL_CMD_CE_GET_LCE_SHIM_INFO`
/// (`subdeviceCtrlCmdCeGetLceShimInfo`, 12 bytes): `g_subdevice_nvoc.c` gives it flags 0x145 through 610.57.04
/// and 0x149 from 615.71.09 on. `libcuda.so` sends it from `cuInit` as any user from those releases on (620.85.02
/// does, 580.178.04's never does) and reports `CUDA_ERROR_NO_DEVICE` when it is refused.
pub const fn r615_unprivileged_control(cmd: u32) -> bool {
    matches!(cmd, 0x2080_2a0c)
}

/// Whether `cmd` may be sent without being an administrator although the active table lists it PRIVILEGED:
/// under the 580.178.04 interface, the commands of [`r615_unprivileged_control`], for every caller, the way
/// the R620 parameter sizes are accepted next to the table's ([`extra_control_size_matches`]).
///
/// The caller's own release is not asked. It cannot be established: `libcuda.so` never sends
/// `NV_ESC_CHECK_VERSION_STR`, and what a client does send is its own claim, so a rule keyed on it would not
/// restrict anyone. This is a deliberate difference from 580.178.04, whose RM refuses these commands to a
/// caller without administrator rights and whose own userspace never sends them. A GMCAPI-generation interface
/// has its own exact table, so nothing is added there.
pub fn unprivileged_since_r615(cmd: u32) -> bool {
    abi::current() == abi::Abi::R580 && r615_unprivileged_control(cmd)
}

/// Whether `size` is a 620.73.04 or 595.112.07 extra size of `cmd`, accepted next to the
/// 580.178.04 table size. The 615.71.09 interface has its own exact table, so nothing extra is
/// accepted there.
pub fn extra_control_size_matches(cmd: u32, size: u32) -> bool {
    match abi::current() {
        abi::Abi::R580 => resized_control_matches(cmd, size),
        abi::Abi::Gmc => false,
    }
}

/// Returns `true` when `size` matches either the active table's size, the 620.73.04 or
/// 595.112.07 resized control size (580 interface only), or the deprecated `0x101` (40-byte)
/// build-version converter.
pub fn control_size_matches(cmd: u32, size: u32) -> bool {
    if cmd == client::CMD_BUILD_VERSION {
        return size == 40;
    }
    control_info(cmd).is_some_and(|m| m.param_size == size || extra_control_size_matches(cmd, size))
}

/// Static synthetic descriptors for controls handled outside the 580 class export table
/// (`0x3d0f` OS-Unix 620 control, `0x20800802` BIOS info v1, `0x20801802` bus info v1,
/// `0x2080183c` PCI info v2).
const SYNTH_CMD_3D0F: ControlMethod = ControlMethod {
    class: CLIENT_CLASS_ID,
    id: 0x0000_3d0f,
    flags: 0x48,
    access_right: 0,
    param_size: 4,
    handler: 0,
};
const SYNTH_CMD_2080_0802: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_0802,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};
const SYNTH_CMD_2080_1802: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_1802,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};
const SYNTH_CMD_2080_183C: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_183c,
    flags: 0x48,
    access_right: 0,
    param_size: 28,
    handler: 0,
};
const SYNTH_CMD_2080_1301: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_1301,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};
const SYNTH_CMD_2080_0101: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_0101,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};

/// 580.178.04 open-RM `DispObject` (`0x36aa0b`) and `DispCommon` (`0x41f4f2`) controls
/// extracted from `__nvoc_exported_method_def_DispObject` / `DispCommon` in stock
/// `nv-kernel.o_binary` (used by `nvidia-modeset.ko` on GSP-RM desktop GPUs).
pub(crate) const OPEN_RM_DISP_METHODS: &[ControlMethod] = &[
    ControlMethod {
        class: 0x41f4f2,
        id: 0x0073_02a0,
        flags: 0x44,
        access_right: 0,
        param_size: 48,
        handler: 0,
    },
    ControlMethod {
        class: 0x41f4f2,
        id: 0x0073_136a,
        flags: 0x48,
        access_right: 0,
        param_size: 64,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0115,
        flags: 0x48,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0116,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0117,
        flags: 0x40,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0118,
        flags: 0x48,
        access_right: 0,
        param_size: 24,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0119,
        flags: 0x48,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0202,
        flags: 0x44,
        access_right: 0,
        param_size: 20,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0203,
        flags: 0x48,
        access_right: 0,
        param_size: 24,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0204,
        flags: 0x48,
        access_right: 0,
        param_size: 24,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0205,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0206,
        flags: 0x40,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020a,
        flags: 0x00,
        access_right: 0,
        param_size: 28,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020b,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020c,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020d,
        flags: 0x40,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0422,
        flags: 0x44,
        access_right: 0,
        param_size: 76,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0423,
        flags: 0x44,
        access_right: 0,
        param_size: 76,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0457,
        flags: 0x44,
        access_right: 0,
        param_size: 20,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0709,
        flags: 0x48,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0xc370_0401,
        flags: 0x44,
        access_right: 0,
        param_size: 20,
        handler: 0,
    },
];

/// `rmControlValidateClientPrivilegeAccess` for a user caller: an INTERNAL control is refused, a PRIVILEGED one
/// needs admin, and one marked neither NON_PRIVILEGED nor PRIVILEGED is kernel-only. A control with an access right
/// (RS_ACCESS_NICE) needs admin as in the GSP route `validate`, except SET_INTERLEAVE_LEVEL: the kernel adapter
/// gates it before this (`on_interleave_request`, the CAP_SYS_NICE and desktop boost rules). Stock RM also grants
/// RS_ACCESS_NICE to a CAP_SYS_NICE caller (`cliresAccessCallback`); `Caller` carries no such bit yet, so both
/// routes are stricter there.
#[inline(never)]
fn user_control_access(method: &ControlMethod, admin: bool) -> Result<(), NvStatus> {
    const PRIVILEGED: u32 = 0x4;
    const NON_PRIVILEGED: u32 = 0x8;
    const INTERNAL: u32 = 0x80;
    let flags = method.flags;
    if flags & INTERNAL != 0 {
        return Err(status::NOT_SUPPORTED);
    }
    if flags & (PRIVILEGED | NON_PRIVILEGED) == 0 || (flags & PRIVILEGED != 0 && !admin) {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    if method.access_right != 0 && !admin && !matches!(method.id, 0xa06c_0107 | 0xa06f_0109) {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    Ok(())
}

/// `_nv054283rm` (rmapiutilGetControlInfo): the class is named by the command's upper half
/// and only that class's own export table is searched.
pub fn control_info(cmd: u32) -> Option<&'static ControlMethod> {
    control_info_in(abi::current(), cmd)
}

/// [`control_info`] in the tables of `abi`. The synthetic entries are commands the original
/// answers outside its export tables (the deprecated-command converters); `0x3d0f` is in
/// the 615.71.09 table itself.
pub fn control_info_in(abi: abi::Abi, cmd: u32) -> Option<&'static ControlMethod> {
    let t = abi::tables(abi);
    if let Some(desc) = abi::resource_in(abi, cmd >> 16) {
        if let Some(method) = object_method(&t, desc.internal_class, cmd) {
            return Some(method);
        }
    }
    // The compile-time index is bound to the exact R580 method table. GMC
    // uses the active versioned profile; keep its own table and precedence.
    let global = match abi {
        abi::Abi::R580 => crate::rmapi::control_lookup::first_by_id(cmd),
        abi::Abi::Gmc => t.methods.iter().find(|method| method.id == cmd),
    };
    if let Some(method) = global {
        return Some(method);
    }
    if let Some(method) = t.extra.iter().find(|method| method.id == cmd) {
        return Some(method);
    }
    match cmd {
        0x0000_3d0f => Some(&SYNTH_CMD_3D0F),
        0x2080_0802 => Some(&SYNTH_CMD_2080_0802),
        0x2080_1802 => Some(&SYNTH_CMD_2080_1802),
        0x2080_183c => Some(&SYNTH_CMD_2080_183C),
        0x2080_1301 => Some(&SYNTH_CMD_2080_1301),
        0x2080_0101 => Some(&SYNTH_CMD_2080_0101),
        _ => None,
    }
}

/// Controls on a GSP-RM-mirrored object that nvdriver's own server answers (the kernel's
/// gsp_route.rs does not forward them): v1 pointer control 0x00801401, `_nv057857rm` 0x20808165,
/// 0x2080183c (BUS_GET_PCI_INFO_V2, newer than the 580.178.04 export table), 0x20800195
/// GET_COMPUTE_POLICY_CONFIG, a CPU-RM control in 580.178.04 (no ROUTE_TO_PHYSICAL) that GSP-RM
/// refuses with 0x57, 0x208001a3 GET_GPU_FABRIC_PROBE_INFO (flags 0x118, no ROUTE_TO_PHYSICAL in
/// 580 or 615/620/621; `subdeviceCtrlCmdGetGpuFabricProbeInfo_IMPL` answers NV_OK with
/// `state = UNSUPPORTED (0)` locally on direct-attached GPUs), and 0x00801402 HOST_GET_CAPS_V2
/// (flags 0x518, no ROUTE_TO_PHYSICAL), the CPU-RM's own `deviceCtrlCmdHostGetCapsV2_IMPL` ->
/// `kbusGetDeviceCaps` in 580 and 615 alike: the host bridge and the chipset's IO coherence,
/// which GSP-RM does not see (615 GSP-RM set EXPLICIT_CACHE_FLUSH_REQD, trial 615-9);
/// `providers::kernel_bus` answers it, as the v1 form.
/// 0x0080180d DMA_GET_CAPS (`_nv022162rm`, flags 0x10109, no ROUTE_TO_PHYSICAL) reads the CPU-RM's own
/// OBJDMA flags, set per chip by the HAL init `_nv005860rm` (ChipHal idx masks, same numbering as `GB10x` 0x3d/0x3e):
/// every Turing, Ampere, Ada, Hopper and Blackwell chip of 580.178.04 (idx 37..47, 52..56, 60..63, 65..66, 69..75)
/// gets +0x12d (0x01), +0x12b (0x08) and +0x12f (0x10), never +0x12a (0x04): 0x19 [A]. GSP-RM's copy answers 0x18
/// (no 0x01) where stock answers 0x19 [O, AD106M capture]. Volta also yields 0x19 [O mock_gv100_diff.py, A].
/// 615.71.09 builds the same 0x0080180d answer: the same `deviceCtrlCmdDmaGetCaps_IMPL` body, flags 0x10109, and the
/// same Turing+ ChipHal set for `bDmaEnforce32BitPointer` / `bDmaIsSupportedSparseVirtual` [S, open RM 615.71.09
/// `dma.c`, `g_device_nvoc.c`, `g_virt_mem_allocator_nvoc.c`].
pub fn gsp_host_side_control(cmd: u32) -> bool {
    GSP_HOST_SIDE_CONTROLS.contains(&cmd)
}

/// The members of [`gsp_host_side_control`], in one place so every route and test iterates the same list.
pub const GSP_HOST_SIDE_CONTROLS: [u32; 7] = [
    0x0080_1401,
    0x0080_1402,
    0x0080_180d,
    0x2080_8165,
    0x2080_183c,
    0x2080_0195,
    0x2080_01a3,
];

/// Whether a legacy GSP-RM session's escape forwarder keeps `cmd` on nvdriver's own server: a
/// [`gsp_host_side_control`], except a GSS-legacy command under 615 (`abi::gss_legacy`, e.g. 0x20808165), which
/// GSP-RM owns there. Shared by both forwarder checks (`ControlNode::gsp_forward_allowed` and
/// `gsp_pointer_controls::escape_forwards_flat`) so the ioctl and kernel-modeset sites agree.
pub fn gsp_forwarder_keeps_host_side(cmd: u32) -> bool {
    gsp_host_side_control(cmd) && !abi::gss_legacy(abi::current(), cmd)
}

fn find_method(t: &abi::Tables, class: u32, cmd: u32) -> Option<&'static ControlMethod> {
    let methods = t.methods;
    if let Some(method) = methods
        .binary_search_by(|method| (method.class, method.id).cmp(&(class, cmd)))
        .ok()
        .map(|index| &methods[index])
    {
        return Some(method);
    }
    t.extra
        .iter()
        .find(|method| method.class == class && method.id == cmd)
}

/// The client's root object (`handle == client`), which has parent 0.
const fn root_object(client: u32) -> ObjectRef {
    ObjectRef {
        client,
        handle: client,
        parent: 0,
        class: ROOT_CLASS,
        internal_class: CLIENT_CLASS_ID,
    }
}

/// The object's class first, then its ancestors, as `resControlLookup` walks them.
fn object_method(t: &abi::Tables, class: u32, cmd: u32) -> Option<&'static ControlMethod> {
    if let Some(method) = find_method(t, class, cmd) {
        return Some(method);
    }
    let ancestors = t.ancestors;
    let ancestors = ancestors
        .binary_search_by(|entry| entry.0.cmp(&class))
        .ok()
        .map(|index| ancestors[index].1)?;
    ancestors
        .iter()
        .find_map(|ancestor| find_method(t, *ancestor, cmd))
}

impl<const C: usize, const R: usize, A: RmAlloc> Server<C, R, A> {
    pub const fn new() -> Self {
        Self {
            clients: Slab::new(),
            resources: Slab::new(),
            res_index: HandleIndex::new(),
            client_index: 0,
            next_instance_id: 1,
            order: DynVec::new(),
        }
    }
    pub fn client_count(&self) -> usize {
        self.clients.iter().flatten().count()
    }
    pub fn resource_count(&self) -> usize {
        self.resources.iter().flatten().count()
    }
    pub fn client_exists(&self, handle: u32) -> bool {
        self.client_slot(handle).is_some()
    }
    /// The file a client was allocated through.
    pub fn client_owner(&self, handle: u32) -> Option<u64> {
        let slot = self.client_slot(handle)?;
        self.clients[slot].map(|client| client.owner)
    }
    /// Collects the handles of all clients allocated through `owner` into `out`,
    /// returning the number written (capped at `out.len()`).
    pub fn clients_of_owner(&self, owner: u64, out: &mut [u32]) -> usize {
        let mut count = 0usize;
        for client in self.clients.iter().flatten() {
            if client.owned_by(owner) && count < out.len() {
                out[count] = client.handle;
                count += 1;
            }
        }
        count
    }
    /// Visits every client handle allocated through `owner`, without any fixed buffer cap.
    pub fn for_each_client_of_owner(&self, owner: u64, mut f: impl FnMut(u32)) {
        for client in self.clients.iter().flatten() {
            if client.owned_by(owner) {
                f(client.handle);
            }
        }
    }
    /// The process a client was allocated by (`RmClient::ProcID`); 0 for a client the kernel made.
    pub fn client_pid(&self, handle: u32) -> Option<u32> {
        let slot = self.client_slot(handle)?;
        self.clients[slot].map(|client| client.pid)
    }
    /// Whether `caller` came through the file that allocated `handle`.
    pub fn client_owned_by(&self, handle: u32, caller: &Caller) -> bool {
        self.client_slot(handle)
            .is_some_and(|slot| self.slot_owned_by(slot, caller.owner))
    }
    /// Records that `handle` (a live client) has bound resources, backings, DMA mappings, or
    /// GSP state reachable by `gpu_id`.
    pub fn record_client_gpu(&mut self, handle: u32, gpu_id: u32) {
        if handle == 0 || gpu_id == 0 {
            return;
        }
        let Some(slot) = self.client_slot(handle) else {
            return;
        };
        let Some(client) = self.clients[slot].as_mut() else {
            return;
        };
        if client.gpus_overflow || client.gpus.contains(&gpu_id) {
            return;
        }
        if let Some(empty) = client.gpus.iter_mut().find(|g| **g == 0) {
            *empty = gpu_id;
        } else {
            client.gpus_overflow = true;
        }
    }
    /// Returns `true` if `handle` has recorded a dependency on `gpu_id` (or exceeded
    /// `MAX_CLIENT_GPUS`, falling back conservatively to all GPUs).
    pub fn client_has_gpu_dep(&self, handle: u32, gpu_id: u32) -> bool {
        if handle == 0 || gpu_id == 0 {
            return false;
        }
        let Some(slot) = self.client_slot(handle) else {
            return false;
        };
        self.clients[slot]
            .as_ref()
            .is_some_and(|client| client.gpus_overflow || client.gpus.contains(&gpu_id))
    }
    /// Cross-process share policy that `dup_resource` enforces (`_nv000655rm` ->
    /// `serverDupResource` -> `clientCanShareResource`): same owner, same non-zero PID,
    /// admin, or explicitly shared via `NV_ESC_RM_SHARE` (`_nv000663rm`). `src` is the
    /// source object when this table holds it; without it only the client-level rules apply.
    fn may_share_from(&self, caller: &Caller, src_client: u32, src: Option<&Resource>) -> bool {
        let src_pid = self.client_pid(src_client).unwrap_or(0);
        self.client_owned_by(src_client, caller)
            || caller.admin
            || (caller.pid != 0 && src_pid == caller.pid)
            || src.is_some_and(|r| {
                r.shared_all || (r.shared_pid != 0 && caller.pid != 0 && r.shared_pid == caller.pid)
            })
    }
    /// `ksmdbgssnConstruct_IMPL` (CPU-RM) for a `GT200_DEBUGGER` (`0x83de`) of a user: the debugged client
    /// (`hAppClient` at +4, 0 = the caller's) must exist and hold `hClass3dObject` (+8), and the caller needs debug
    /// rights on that object (`rsAccessCheckRights` RS_ACCESS_DEBUG, the share policy here).
    #[inline(never)]
    fn debugger_target(&self, caller: &Caller, root: u32, params: &[u8]) -> NvStatus {
        // a short buffer reads as zero: the API checks the application's PID, never the layout
        let field = |at: usize| crate::le::u32(params, at);
        let app = match field(4) {
            0 => root,
            handle => handle,
        };
        let object = field(8);
        if !self.client_exists(app) {
            return status::INVALID_CLIENT;
        }
        if object == app || self.object(app, object).is_none() {
            return status::INVALID_OBJECT_PARENT;
        }
        if !self.may_dup_from(caller, app, object) {
            return status::INSUFFICIENT_PERMISSIONS;
        }
        status::OK
    }

    /// Returns `true` when `(client, handle)` resolves to a live resource whose class has
    /// `resCanCopy == NV_FALSE` (`0xc639`/`0xc640`).
    pub(crate) fn is_non_copyable_resource(&self, client: u32, handle: u32) -> bool {
        self.resource_slot(client, handle)
            .and_then(|slot| self.resources[slot])
            .is_some_and(|r| is_non_copyable_class(r.class))
    }
    /// `may_share_from` for `(src_client, src_handle)`, using the object's share flags when
    /// this table holds it. Declines non-copyable host-side classes (`0xc639`/`0xc640`) so
    /// GSP forwarding falls through to `ControlNode::dup_object` / `validate_dup`.
    pub fn may_dup_from(&self, caller: &Caller, src_client: u32, src_handle: u32) -> bool {
        let src = self
            .resource_slot(src_client, src_handle)
            .and_then(|slot| self.resources[slot]);
        if src.is_some_and(|r| is_non_copyable_class(r.class)) {
            return false;
        }
        self.may_share_from(caller, src_client, src.as_ref())
    }
    /// Parent and class of a live object; the client's root object has parent 0.
    pub fn object(&self, client: u32, handle: u32) -> Option<ObjectRef> {
        self.client_slot(client)?;
        if handle == client {
            return Some(root_object(client));
        }
        self.resource_slot(client, handle)
            .and_then(|slot| self.resources[slot])
            .map(|resource| resource.object())
    }
    pub fn resource_instance_id(&self, client: u32, handle: u32) -> Option<u64> {
        let resource = self.resources[self.resource_slot(client, handle)?]?;
        (!resource.invalidated).then_some(resource.instance_id)
    }

    /// The share policies recorded for a client by 0xd04.
    pub fn share_list(&self, client: u32) -> Option<&ShareList> {
        let slot = self.client_slot(client)?;
        self.clients[slot].as_ref().map(|entry| &entry.share)
    }

    /// Whether `caller` may take a reference to `(client, handle)` under the share policy in
    /// [`Self::may_share_from`], after checking the object exists. Returns the resource slot.
    fn share_check(&self, caller: &Caller, client: u32, handle: u32) -> Result<usize, NvStatus> {
        let Some(slot) = self.resource_slot(client, handle) else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        let Some(res) = self.resources[slot] else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        if !self.may_share_from(caller, client, Some(&res)) {
            return Err(status::INSUFFICIENT_PERMISSIONS);
        }
        Ok(slot)
    }

    /// The share policy of [`Self::dup_resource`] for kernel paths that take a reference to
    /// a user's object without an RM dup of their own (the integrated UVM node's
    /// `uvm_rm_user_object_t` arguments, which the original dups through RM).
    pub fn may_share(&self, caller: &Caller, client: u32, handle: u32) -> Result<(), NvStatus> {
        self.share_check(caller, client, handle).map(|_| ())
    }

    /// Validates destination ownership, source lookup, destination parent, `resCanCopy`, and
    /// source share policy without mutating server state, matching stock `serverCopyResource`
    /// (`rs_server.c:1701-1729`) and `clientCopyResource` (`rs_client.c:542-552`) status order.
    /// `dst_parent_in_classes` lets the host preflight recognize a live GSP-forwarded parent
    /// recorded only in `GpuClasses` so non-copyable SMC sources return `INVALID_ARGUMENT`
    /// rather than `INVALID_OBJECT_PARENT`.
    pub(crate) fn validate_dup(
        &self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_parent_in_classes: bool,
        src_client: u32,
        src_handle: u32,
    ) -> Result<ValidatedDup, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if !self.slot_owned_by(dst_client_slot, caller.owner) {
            return Err(status::INVALID_CLIENT);
        }
        let Some(src_slot) = self.resource_slot(src_client, src_handle) else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        let Some(src) = self.resources[src_slot] else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        let parent_in_server = self.object_exists(dst_client, dst_parent);
        if !parent_in_server && !dst_parent_in_classes {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        // `MIGConfigSession` (`0xc639`) and `MIGMonitorSession` (`0xc640`) inherit
        // `resCanCopy_IMPL == NV_FALSE` (`g_mig_{config,monitor}_session_nvoc.h:116-117`);
        // stock `serverCopyResource` returns `NV_ERR_INVALID_ARGUMENT` (`rs_server.c:1725-1729`)
        // before `clientCopyResource` runs `rsAccessCheckRights` (`rs_client.c:551`).
        if is_non_copyable_class(src.class) {
            return Err(status::INVALID_ARGUMENT);
        }
        if !parent_in_server {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        if !self.may_share_from(caller, src_client, Some(&src)) {
            return Err(status::INSUFFICIENT_PERMISSIONS);
        }
        Ok(ValidatedDup {
            dst_client_slot,
            dst_client,
            dst_parent,
            class: src.class,
            internal_class: src.internal_class,
            high_priority: src.high_priority,
        })
    }

    /// Commits a [`ValidatedDup`] by validating/generating `*dst_handle` and inserting the
    /// duplicated resource record.
    pub(crate) fn commit_dup(
        &mut self,
        validated: ValidatedDup,
        dst_handle: &mut u32,
    ) -> Result<ObjectRef, NvStatus> {
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(validated.dst_client_slot)?
        } else {
            if *dst_handle == validated.dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(validated.dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.resources.alloc_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let dup = Resource {
            instance_id: 0,
            client: validated.dst_client,
            handle,
            parent: validated.dst_parent,
            class: validated.class,
            internal_class: validated.internal_class,
            high_priority: validated.high_priority,
            invalidated: false,
            shared_all: false,
            shared_pid: 0,
            child_count: 0,
        };
        self.insert_resource_at(slot, dup);
        Ok(dup.object())
    }

    /// `serverDupResource` (`NV_ESC_RM_DUP_OBJECT`): duplicates `(src_client, src_handle)`
    /// into `(dst_client, dst_parent, *dst_handle)`.
    pub fn dup_resource(
        &mut self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        src_client: u32,
        src_handle: u32,
    ) -> Result<ObjectRef, NvStatus> {
        let validated = self.validate_dup(
            caller, dst_client, dst_parent, false, src_client, src_handle,
        )?;
        self.commit_dup(validated, dst_handle)
    }

    /// Allocates an internal duplicated resource handle (e.g. `semsurfCtrlCmdRefMemory_IMPL`
    /// `0x00da_0001`) under `(dst_client, dst_parent)` without requiring an active source
    /// handle in another client.
    pub fn alloc_internal_resource(
        &mut self,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        class: u32,
    ) -> Result<ObjectRef, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if !self.object_exists(dst_client, dst_parent) {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(dst_client_slot)?
        } else {
            if *dst_handle == dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.resources.alloc_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let res = Resource {
            instance_id: 0,
            client: dst_client,
            handle,
            parent: dst_parent,
            class,
            internal_class: class,
            high_priority: false,
            invalidated: false,
            shared_all: false,
            shared_pid: 0,
            child_count: 0,
        };
        self.insert_resource_at(slot, res);
        Ok(res.object())
    }

    /// Removes a freshly inserted resource handle on caller-side rollback (e.g. when a secondary
    /// table insertion fails after [`Self::dup_resource`]).
    pub fn remove_resource(&mut self, client: u32, handle: u32) {
        if let Some(slot) = self.resource_slot(client, handle) {
            let _ = self.remove_resource_at(slot);
        }
    }

    /// `NV_ESC_RM_SHARE` (`_nv000663rm`): updates the share policy of `(client, handle)`.
    pub fn share_resource(
        &mut self,
        caller: &Caller,
        client: u32,
        handle: u32,
        target: u32,
        share_type: u16,
        action: u16,
    ) -> NvStatus {
        if !self.client_owned_by(client, caller) {
            return status::INVALID_CLIENT;
        }
        let Some(slot) = self.resource_slot(client, handle) else {
            return status::OBJECT_NOT_FOUND;
        };
        let Some(res) = self.resources[slot].as_mut() else {
            return status::OBJECT_NOT_FOUND;
        };
        // rs_access.h: RS_SHARE_ACTION_FLAG_REVOKE = NVBIT(0), _REQUIRE = NVBIT(1),
        // _COMPOSE = NVBIT(2); action 0 = plain share (what CUDA IPC sends).
        // RS_SHARE_TYPE_ALL = 1, RS_SHARE_TYPE_PID = 4 (target = non-zero PID).
        // The policy here is one ALL flag plus one PID, so REQUIRE (a restriction, never a
        // grant) and COMPOSE (adds to or removes from a policy list) are refused without
        // touching the existing grants. Everything is validated before anything changes.
        if action & !0x7 != 0 {
            return status::INVALID_ARGUMENT;
        }
        if action & 0x6 != 0 {
            return status::NOT_SUPPORTED;
        }
        match share_type {
            1 => {}
            4 => {
                if action == 0 && target == 0 {
                    return status::INVALID_ARGUMENT;
                }
            }
            _ => return status::NOT_SUPPORTED,
        }
        if action & 0x1 != 0 {
            res.shared_all = false;
            res.shared_pid = 0;
        } else if share_type == 4 {
            res.shared_pid = target;
        } else {
            res.shared_all = true;
        }
        status::OK
    }

    /// Returns `(class, internal_class, high_priority)` for a live resource handle.
    pub fn resource_meta(&self, client: u32, handle: u32) -> Option<(u32, u32, bool)> {
        let slot = self.resource_slot(client, handle)?;
        let res = self.resources[slot]?;
        Some((res.class, res.internal_class, res.high_priority))
    }

    /// Inserts a duplicated resource into `(dst_client, dst_parent, *dst_handle)` from
    /// exported metadata (`NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT(S)_FROM_FD`).
    #[allow(clippy::too_many_arguments)]
    pub fn import_resource(
        &mut self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        class: u32,
        internal_class: u32,
        high_priority: bool,
    ) -> Result<ObjectRef, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if !self.slot_owned_by(dst_client_slot, caller.owner) {
            return Err(status::INVALID_CLIENT);
        }
        if !self.object_exists(dst_client, dst_parent) {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(dst_client_slot)?
        } else {
            if *dst_handle == dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.resources.alloc_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let dup = Resource {
            instance_id: 0,
            client: dst_client,
            handle,
            parent: dst_parent,
            class,
            internal_class,
            high_priority,
            invalidated: false,
            shared_all: false,
            shared_pid: 0,
            child_count: 0,
        };
        self.insert_resource_at(slot, dup);
        Ok(dup.object())
    }

    fn insert_resource_at(&mut self, slot: usize, mut res: Resource) {
        res.instance_id = self.next_instance_id;
        self.next_instance_id += 1;
        self.resources[slot] = Some(res);
        self.res_index.insert(res.client, res.handle, slot);
        self.inc_parent_children(res.client, res.parent);
    }

    fn remove_resource_at(&mut self, slot: usize) -> Option<Resource> {
        let res = self.resources.clear_slot(slot)?;
        self.res_index.remove(res.client, res.handle, slot);
        self.dec_parent_children(res.client, res.parent);
        Some(res)
    }

    fn inc_parent_children(&mut self, client: u32, parent: u32) {
        if parent == 0 || parent == client {
            return;
        }
        if let Some(slot) = self.resource_slot(client, parent) {
            if let Some(res) = self.resources[slot].as_mut() {
                res.child_count = res.child_count.saturating_add(1);
            }
        }
    }

    fn dec_parent_children(&mut self, client: u32, parent: u32) {
        if parent == 0 || parent == client {
            return;
        }
        if let Some(slot) = self.resource_slot(client, parent) {
            if let Some(res) = self.resources[slot].as_mut() {
                res.child_count = res.child_count.saturating_sub(1);
            }
        }
    }

    fn client_slot(&self, handle: u32) -> Option<usize> {
        self.clients
            .iter()
            .position(|entry| entry.is_some_and(|client| client.handle == handle))
    }
    fn resource_slot(&self, client: u32, handle: u32) -> Option<usize> {
        if self.res_index.is_active() {
            return self.res_index.find(client, handle, |slot| {
                self.resources[slot]
                    .is_some_and(|resource| resource.client == client && resource.handle == handle)
            });
        }
        self.resources.iter().position(|entry| {
            entry.is_some_and(|resource| resource.client == client && resource.handle == handle)
        })
    }
    /// The control target: [`Self::object`] plus the resource's `invalidated` flag, read
    /// from one resource-slab scan (the control path used to scan twice for the same
    /// `(client, handle)`). Fails with `OBJECT_NOT_FOUND`, then `RESOURCE_LOST`.
    fn control_target(&self, client: u32, handle: u32) -> Result<ObjectRef, NvStatus> {
        if self.client_slot(client).is_none() {
            return Err(status::OBJECT_NOT_FOUND);
        }
        let resource = self
            .resource_slot(client, handle)
            .and_then(|slot| self.resources[slot]);
        let object = if handle == client {
            root_object(client)
        } else {
            match resource {
                Some(resource) => resource.object(),
                None => return Err(status::OBJECT_NOT_FOUND),
            }
        };
        if resource.is_some_and(|resource| resource.invalidated) {
            return Err(status::RESOURCE_LOST);
        }
        Ok(object)
    }
    fn object_exists(&self, client: u32, handle: u32) -> bool {
        handle == client || self.resource_slot(client, handle).is_some()
    }

    /// `_serverCreateEntryAndLockForNewClient` with a zero handle: the index advances once
    /// per attempt; inside a bucket an occupied handle moves on by the bucket count; leaving
    /// the handle prefix means trying the next index.
    fn generate_client_handle(&mut self) -> Result<u32, NvStatus> {
        let mut index = self.client_index;
        let first_bucket = index & CLIENT_BUCKET_MASK;
        loop {
            let start = CLIENT_HANDLE_BASE | index;
            index = if index >= CLIENT_INDEX_MASK {
                0
            } else {
                index + 1
            };
            if index & CLIENT_BUCKET_MASK == first_bucket {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
            let mut handle = start;
            let mut steps = 0;
            let max_steps = self.clients.len();
            while self.client_exists(handle) && steps <= max_steps {
                handle = handle.wrapping_add(CLIENT_BUCKET_COUNT);
                steps += 1;
            }
            if handle & !CLIENT_INDEX_MASK == start & !CLIENT_INDEX_MASK {
                self.client_index = index;
                return Ok(handle);
            }
        }
    }

    fn alloc_client(
        &mut self,
        caller: &Caller,
        request: &mut Alloc,
        params: &mut [u8],
    ) -> NvStatus {
        let Some(slot) = self.clients.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let handle = if request.root == 0 {
            match self.generate_client_handle() {
                Ok(handle) => handle,
                Err(status) => return status,
            }
        } else {
            if self.client_exists(request.root) || is_reserved_internal_client(request.root) {
                return status::INSERT_DUPLICATE_NAME;
            }
            request.root
        };
        // serverAllocClient stores the handle as hResource before the client object exists;
        // it stays in the reply when construction then fails.
        request.new = handle;
        if request.parent != 0 {
            return status::OBJECT_NOT_FOUND;
        }
        self.clients[slot] = Some(Client {
            handle,
            owner: caller.owner,
            pid: caller.pid,
            generator: 0,
            share: ShareList::new(),
            gpus: [0; MAX_CLIENT_GPUS],
            gpus_overflow: false,
        });
        if params.len() >= 4 {
            params[..4].copy_from_slice(&handle.to_le_bytes());
        }
        status::OK
    }

    /// `_nv019538rm` (clientGenResourceHandle).
    fn generate_resource_handle(&mut self, slot: usize) -> Result<u32, NvStatus> {
        let client = self.clients[slot].expect("client slot is live");
        let mut generator = client.generator;
        let mut first = None;
        let result = loop {
            let handle = RESOURCE_HANDLE_BASE + generator % RESOURCE_HANDLE_COUNT;
            generator = generator.wrapping_add(1);
            if !self.object_exists(client.handle, handle) {
                break Ok(handle);
            }
            match first {
                None => first = Some(handle),
                Some(start) if start == handle => break Err(status::INSUFFICIENT_RESOURCES),
                Some(_) => {}
            }
        };
        if let Some(entry) = self.clients[slot].as_mut() {
            entry.generator = generator;
        }
        result
    }

    /// `NV_ESC_RM_ALLOC` after the dispatcher. `pointer_nonnull` says whether the caller
    /// passed a parameter pointer; `params` is the copied-in block, whose length is
    /// `abi::parameter_size(class, pointer_nonnull)` (empty when that fails: the
    /// failure is reported from here). The size field of NVOS64 is not consulted, as in the
    /// original.
    pub fn alloc<O: Objects>(
        &mut self,
        caller: &Caller,
        request: &mut Alloc,
        pointer_nonnull: bool,
        params: &mut [u8],
        objects: &mut O,
    ) -> NvStatus {
        // serverAllocApiCopyIn (_nv056291rm): class and parameter rules come first.
        let expected = match abi::parameter_size(request.class, pointer_nonnull) {
            Ok(size) => size as usize,
            Err(status) => return status,
        };
        if params.len() != expected {
            // An R620+ userspace sends the 376-byte `NV_CHANNEL_ALLOC_PARAMS` (it added
            // `hHandleVASpace`), which the GSP route translates into this table's 368-byte struct
            // after the handle is placed here; the extra 8 bytes are never read as R580 fields.
            let r620_channel = expected == r620_translate::SIZE_580_CHANNEL_ALLOC
                && params.len() == r620_translate::SIZE_620_CHANNEL_ALLOC;
            if !r620_channel {
                return status::INVALID_ARGUMENT;
            }
        }
        if request.flags & ALLOC_FLAG_SERIALIZED != 0 {
            return status::LIB_RM_VERSION_MISMATCH;
        }
        if escape::is_client_class(request.class) {
            return self.alloc_client(caller, request, params);
        }
        let Some(descriptor) = resources::lookup(request.class) else {
            return status::INVALID_CLASS;
        };
        let Some(client_slot) = self.client_slot(request.root) else {
            return status::INVALID_OBJECT_HANDLE;
        };
        if !self.slot_owned_by(client_slot, caller.owner) {
            return status::INVALID_CLIENT;
        }
        let client = self.clients[client_slot].expect("client slot is live");
        // _nv056299rm from here on.
        if descriptor.flags & CLASS_KERNEL_PRIVILEGED != 0
            || (descriptor.flags & CLASS_PRIVILEGED != 0 && !caller.admin)
        {
            return status::INSUFFICIENT_PERMISSIONS;
        }
        let parent = if request.new == request.root {
            if !descriptor.parents.is_empty() {
                return status::INVALID_OBJECT_PARENT;
            }
            None
        } else {
            match self.object(request.root, request.parent) {
                Some(parent) => Some(parent),
                None => return status::OBJECT_NOT_FOUND,
            }
        };
        if descriptor.flags & CLASS_INTERNAL_ONLY != 0 {
            return status::INVALID_CLASS;
        }
        if let Some(parent) = parent {
            if !descriptor.multi_instance {
                let parent_has_children = parent.handle == request.root
                    || self
                        .resource_slot(request.root, parent.handle)
                        .and_then(|s| self.resources[s])
                        .is_none_or(|r| r.child_count > 0);
                if parent_has_children
                    && self.resources.iter().flatten().any(|resource| {
                        resource.client == request.root
                            && resource.parent == parent.handle
                            && resource.internal_class == descriptor.internal_class
                    })
                {
                    return status::STATE_IN_USE;
                }
            }
            if !descriptor.any_parent && !descriptor.parents.contains(&parent.internal_class) {
                return status::INVALID_OBJECT_PARENT;
            }
        }
        if request.class == 0x83de && !caller.is_kernel() {
            let st = self.debugger_target(caller, request.root, params);
            if st != status::OK {
                return st;
            }
        }
        // clientAssignResourceHandle (_nv019503rm).
        let handle = if request.new == 0 {
            match self.generate_resource_handle(client_slot) {
                Ok(handle) => handle,
                Err(status) => return status,
            }
        } else {
            if request.new == request.root
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(&request.new)
            {
                return status::INVALID_OBJECT_HANDLE;
            }
            if self.object_exists(request.root, request.new) {
                return status::INSERT_DUPLICATE_NAME;
            }
            request.new
        };
        request.new = handle;
        let Some(slot) = self.resources.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let resource = Resource {
            instance_id: 0,
            client: request.root,
            handle,
            parent: parent.map_or(request.root, |parent| parent.handle),
            class: request.class,
            internal_class: descriptor.internal_class,
            high_priority: descriptor.free_priority != 0,
            invalidated: false,
            shared_all: false,
            shared_pid: 0,
            child_count: 0,
        };
        let clients = &self.clients;
        let owner_of = |handle: u32| {
            clients
                .iter()
                .flatten()
                .find(|client| client.handle == handle)
                .map(|client| client.owner)
        };
        let isolation_of = |handle: u32| {
            clients
                .iter()
                .flatten()
                .find(|client| client.handle == handle)
                .map(|client| {
                    if client.pid != 0 {
                        u64::from(client.pid)
                    } else {
                        client.owner
                    }
                })
        };
        // Internal allocations of the constructor: handles come from the client's
        // generator (`_nv019538rm`), in the order the constructor asks.
        let generator = core::cell::Cell::new(
            self.clients[client_slot].map_or(client.generator, |entry| entry.generator),
        );
        let pending = core::cell::Cell::new([(0u32, 0u32, 0u32); INTERNAL_PER_REQUEST]);
        let count = core::cell::Cell::new(0usize);
        let resources = &self.resources;
        let res_index = &self.res_index;
        let free_slots = resources.free_slots_capped(INTERNAL_PER_REQUEST + 1);
        let max_tries = resources.len() + INTERNAL_PER_REQUEST + 1;
        let internal = |parent: u32, class: u32| {
            if count.get() >= INTERNAL_PER_REQUEST || count.get() + 1 >= free_slots {
                return None;
            }
            let mut tries = 0;
            let found = loop {
                let candidate = RESOURCE_HANDLE_BASE + generator.get() % RESOURCE_HANDLE_COUNT;
                generator.set(generator.get().wrapping_add(1));
                let used = candidate == handle
                    || if res_index.is_active() {
                        res_index
                            .find(request.root, candidate, |s| {
                                resources[s].is_some_and(|resource| {
                                    resource.client == request.root && resource.handle == candidate
                                })
                            })
                            .is_some()
                    } else {
                        resources.iter().flatten().any(|resource| {
                            resource.client == request.root && resource.handle == candidate
                        })
                    };
                if !used {
                    break candidate;
                }
                tries += 1;
                if tries > max_tries {
                    return None;
                }
            };
            let mut list = pending.get();
            list[count.get()] = (found, parent, class);
            pending.set(list);
            count.set(count.get() + 1);
            Some(found)
        };
        let scope = Scope {
            caller,
            owner_of: &owner_of,
            isolation_of: &isolation_of,
            internal: &internal,
        };
        let constructed = objects.construct(&resource.object(), descriptor, params, &scope);
        let (generator, pending, count) = (generator.get(), pending.get(), count.get());
        if let Some(entry) = self.clients[client_slot].as_mut() {
            entry.generator = generator;
        }
        if constructed != status::OK {
            return constructed;
        }
        self.insert_resource_at(slot, resource);
        for (handle, parent, class) in pending.iter().take(count) {
            let Some(descriptor) = resources::lookup(*class) else {
                continue;
            };
            if let Some(child_slot) = self.resources.alloc_slot() {
                self.insert_resource_at(
                    child_slot,
                    Resource {
                        instance_id: 0,
                        client: request.root,
                        handle: *handle,
                        parent: *parent,
                        class: *class,
                        internal_class: descriptor.internal_class,
                        high_priority: descriptor.free_priority != 0,
                        invalidated: false,
                        shared_all: false,
                        shared_pid: 0,
                        child_count: 0,
                    },
                );
            }
        }
        status::OK
    }

    /// Inserts a lightweight mirror `Resource` for an object that GSP-RM already allocated
    /// (e.g. R620 channel groups `0xa06c`, context shares `0x9067`, and GPFIFO channels
    /// `0xc36f..=0xcb6f` whose R620 alloc-param sizes differ from R580's table) without
    /// re-running R580 parameter-size validation or modifying user params.
    pub fn insert_gsp_mirror(
        &mut self,
        caller: &Caller,
        root: u32,
        parent: u32,
        handle: u32,
        class: u32,
    ) -> NvStatus {
        let Some(descriptor) = resources::lookup(class).or_else(|| {
            matches!(class, 0xc76f | 0xcb6f)
                .then(|| resources::lookup(0xc56f))
                .flatten()
        }) else {
            return status::INVALID_CLASS;
        };
        let Some(client_slot) = self.client_slot(root) else {
            return status::INVALID_OBJECT_HANDLE;
        };
        if !self.slot_owned_by(client_slot, caller.owner) {
            return status::INVALID_CLIENT;
        }
        let Some(parent_obj) = self.object(root, parent) else {
            return status::OBJECT_NOT_FOUND;
        };
        if !descriptor.any_parent && !descriptor.parents.contains(&parent_obj.internal_class) {
            return status::INVALID_OBJECT_PARENT;
        }
        if handle == 0 || handle == root || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(&handle) {
            return status::INVALID_OBJECT_HANDLE;
        }
        if self.object_exists(root, handle) {
            return status::INSERT_DUPLICATE_NAME;
        }
        let Some(slot) = self.resources.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        self.insert_resource_at(
            slot,
            Resource {
                instance_id: 0,
                client: root,
                handle,
                parent: parent_obj.handle,
                class,
                internal_class: descriptor.internal_class,
                high_priority: descriptor.free_priority != 0,
                invalidated: false,
                shared_all: false,
                shared_pid: 0,
                child_count: 0,
            },
        );
        status::OK
    }

    fn list_len(&self) -> usize {
        self.order.len()
    }
    /// listRemove + listPrependExisting on the pending-free list.
    fn move_to_front(&mut self, slot: usize) {
        let end = match self
            .order
            .as_slice()
            .iter()
            .position(|entry| *entry == slot)
        {
            Some(position) => position,
            None => {
                if !self.order.try_push(slot) {
                    return;
                }
                self.order.len() - 1
            }
        };
        // black_box: a plain shift loop is lowered to memmove, which the kernel build of
        // this crate cannot link.
        let mut index = end;
        while index > 0 {
            self.order[index] = core::hint::black_box(self.order[index - 1]);
            index -= 1;
        }
        self.order[0] = slot;
    }
    /// The next child of `parent` after `after` in the child map's order: NVOC class id,
    /// then handle.
    fn next_child(&self, client: u32, parent: u32, after: Option<(u32, u32)>) -> Option<usize> {
        let mut best: Option<(usize, (u32, u32))> = None;
        for (slot, entry) in self.resources.iter().enumerate() {
            let Some(resource) = entry else { continue };
            if resource.client != client || resource.parent != parent {
                continue;
            }
            let key = (resource.internal_class, resource.handle);
            if after.is_some_and(|after| key <= after) {
                continue;
            }
            if best.is_none_or(|(_, best_key)| key < best_key) {
                best = Some((slot, key));
            }
        }
        best.map(|(slot, _)| slot)
    }
    /// The next live (non-invalidated) dependant of `object` after `after` in
    /// `(internal_class, handle)` order (`depRefMap`).
    fn next_dependant<O: Objects>(
        &self,
        object: &ObjectRef,
        after: Option<(u32, u32)>,
        objects: &O,
    ) -> Option<usize> {
        let mut entries = self.resources.iter().enumerate();
        // Avoid ordering work until the first matching dependant is found.
        let (first_slot, first) = if let Some(after) = after {
            entries.find_map(|(slot, entry)| {
                let resource = entry.as_ref()?;
                (resource.client == object.client
                    && !resource.invalidated
                    && (resource.internal_class, resource.handle) > after
                    && objects.depends_on(&resource.object(), object))
                .then_some((slot, resource))
            })?
        } else {
            entries.find_map(|(slot, entry)| {
                let resource = entry.as_ref()?;
                (resource.client == object.client
                    && !resource.invalidated
                    && objects.depends_on(&resource.object(), object))
                .then_some((slot, resource))
            })?
        };
        let mut best = (first_slot, (first.internal_class, first.handle));
        for (slot, entry) in entries {
            let Some(resource) = entry else { continue };
            if resource.client != object.client || resource.invalidated {
                continue;
            }
            let key = (resource.internal_class, resource.handle);
            if key < best.1
                && after.is_none_or(|after| key > after)
                && objects.depends_on(&resource.object(), object)
            {
                best = (slot, key);
            }
        }
        Some(best.0)
    }
    /// `clientUpdatePendingFreeList(target, move)`: prepends `slot` (or moves it to the
    /// front when `move_to_front`), then recurses on its children in `(internal_class,
    /// handle)` order and its live dependants in `(internal_class, handle)` order.
    fn update_pending<O: Objects>(
        &mut self,
        slot: usize,
        move_to_front: bool,
        objects: &O,
        depth: u8,
    ) {
        if depth >= WALK_DEPTH {
            return;
        }
        let Some(current) = self.resources[slot] else {
            return;
        };
        let present = self.order.as_slice().contains(&slot);
        if !present || move_to_front {
            self.move_to_front(slot);
        }
        let object = current.object();
        if current.child_count > 0 {
            let mut after = None;
            while let Some(child) = self.next_child(current.client, current.handle, after) {
                let child_res = self.resources[child].expect("slot is live");
                after = Some((child_res.internal_class, child_res.handle));
                self.update_pending(child, true, objects, depth + 1);
            }
        }
        if objects.may_have_dependants(&object) {
            let mut after = None;
            while let Some(dep) = self.next_dependant(&object, after, objects) {
                let dep_res = self.resources[dep].expect("slot is live");
                after = Some((dep_res.internal_class, dep_res.handle));
                self.update_pending(dep, true, objects, depth + 1);
            }
        }
    }
    /// Builds the pending-free list for `target` (a resource slot) or, with `None`, for
    /// every resource of `client`: serverFreeResourceTree's clientUpdatePendingFreeList and
    /// the RmClient post-processing `rmclientPostProcessPendingFreeList`, which moves each
    /// high-priority resource (class record `freePriority` 1) and its subtree to the front.
    ///
    /// Walks an index of the client's resources ([`FreeWalk`]). When the index cannot be
    /// allocated it falls back to [`Self::build_free_order_scan`], which builds the same list
    /// without one.
    ///
    /// A target without children and without dependants is the whole list: the scan lists
    /// it in at most one pass over the slab, where the index would first copy and sort the
    /// whole client, so such a target takes the scan.
    fn build_free_order<O: Objects>(&mut self, client: u32, target: Option<usize>, objects: &O) {
        if self.is_lone_leaf(target, objects) {
            self.build_free_order_scan(client, target, objects);
            return;
        }
        // The index goes before the scan runs: the scan may need that memory for the list.
        let indexed = {
            let mut walk = FreeWalk::<A>::new();
            self.build_free_order_indexed(&mut walk, client, target, objects)
        };
        if !indexed {
            self.build_free_order_scan(client, target, objects);
        }
    }

    /// Whether `target` is a resource without children and without dependants. A class
    /// that may have dependants (every VA space) costs one pass over the slab to tell,
    /// which stops at the first dependant.
    fn is_lone_leaf<O: Objects>(&self, target: Option<usize>, objects: &O) -> bool {
        let Some(resource) = target.and_then(|slot| self.resources[slot]) else {
            return false;
        };
        if resource.child_count != 0 {
            return false;
        }
        let object = resource.object();
        // The same candidates as `next_dependant`.
        !objects.may_have_dependants(&object)
            || !self.resources.iter().flatten().any(|candidate| {
                candidate.client == object.client
                    && !candidate.invalidated
                    && objects.depends_on(&candidate.object(), &object)
            })
    }

    /// [`Self::build_free_order`] over `walk`; `false` (with `self.order` unspecified) when
    /// memory ran out.
    fn build_free_order_indexed<O: Objects>(
        &mut self,
        walk: &mut FreeWalk<A>,
        client: u32,
        target: Option<usize>,
        objects: &O,
    ) -> bool {
        let mut target_node = WALK_NONE;
        for (slot, entry) in self.resources.iter().enumerate() {
            let Some(resource) = entry else { continue };
            if resource.client != client {
                continue;
            }
            let index = walk.nodes.len() as u32;
            if target == Some(slot) {
                target_node = index;
            }
            if !walk.nodes.try_push(WalkNode::new(slot, resource)) {
                return false;
            }
            if !walk.by_parent.try_push(index) {
                return false;
            }
        }
        if target.is_some() && target_node == WALK_NONE {
            return false;
        }
        walk.sort_by_parent();
        match target {
            Some(_) => {
                if !walk.update(target_node, false, objects, 0) {
                    return false;
                }
            }
            None => {
                let (start, end) = walk.children(client);
                for index in start..end {
                    let child = walk.by_parent[index];
                    if !walk.update(child, true, objects, 0) {
                        return false;
                    }
                }
            }
        }
        // As in the scan: the walk follows the list as it stood before each move, and a moved
        // entry lands in front of the walk, so going on at the remembered successor is exact.
        let mut node = walk.head;
        while node != WALK_NONE && node != target_node {
            let (high_priority, next) = {
                let entry = &walk.nodes[node as usize];
                (entry.high_priority, entry.next)
            };
            if high_priority && !walk.update(node, true, objects, 0) {
                return false;
            }
            node = next;
        }
        self.order.clear();
        let mut node = walk.head;
        while node != WALK_NONE {
            let (slot, next) = {
                let entry = &walk.nodes[node as usize];
                (entry.slot as usize, entry.next)
            };
            if !self.order.try_push(slot) {
                return false;
            }
            node = next;
        }
        true
    }

    /// The handles of the pending-free list for freeing `object` of `client` (the client
    /// itself: the whole client, root excluded), built by the index walk or, with `scan`, by
    /// the slab scan.
    #[cfg(test)]
    pub fn pending_free_handles<O: Objects>(
        &mut self,
        client: u32,
        object: u32,
        objects: &O,
        scan: bool,
        out: &mut dyn FnMut(u32),
    ) {
        let target = if object == client {
            None
        } else {
            Some(self.resource_slot(client, object).expect("object exists"))
        };
        if scan {
            self.build_free_order_scan(client, target, objects);
        } else {
            let mut walk = FreeWalk::<A>::new();
            assert!(self.build_free_order_indexed(&mut walk, client, target, objects));
        }
        for &slot in self.order.as_slice() {
            if let Some(resource) = self.resources[slot] {
                out(resource.handle);
            }
        }
    }

    /// [`Self::build_free_order`] by scans of the resource slab: every child and dependant
    /// lookup passes over all slots, and the list is an array that entries are moved
    /// through, so the cost grows with the square of the client's size. Needs no memory
    /// beyond `self.order`.
    fn build_free_order_scan<O: Objects>(
        &mut self,
        client: u32,
        target: Option<usize>,
        objects: &O,
    ) {
        self.order.clear();
        match target {
            Some(slot) => self.update_pending(slot, false, objects, 0),
            None => {
                let mut after = None;
                while let Some(child) = self.next_child(client, client, after) {
                    let resource = self.resources[child].expect("slot is live");
                    after = Some((resource.internal_class, resource.handle));
                    self.update_pending(child, true, objects, 0);
                }
            }
        }
        // The walk visits the list as it stood before each move; a moved entry lands in
        // front of the walk, so visiting by handle of the remembered successor is exact.
        let mut position = 0;
        while position < self.list_len() {
            let slot = self.order[position];
            let next = if position + 1 < self.list_len() {
                Some(self.order[position + 1])
            } else {
                None
            };
            if target.is_some_and(|target| target == slot) {
                break;
            }
            if self.resources[slot].is_some_and(|resource| resource.high_priority) {
                self.update_pending(slot, true, objects, 0);
            }
            let Some(next_slot) = next else {
                break;
            };
            position = self
                .order
                .as_slice()
                .iter()
                .position(|entry| *entry == next_slot)
                .unwrap_or(self.order.len());
        }
    }

    /// Whether `slot` is `ancestor` or a descendant of `ancestor` in the parent tree.
    fn is_in_subtree(&self, slot: usize, ancestor: usize) -> bool {
        if slot == ancestor {
            return true;
        }
        let Some(root) = self.resources[ancestor] else {
            return false;
        };
        let mut current = self.resources[slot];
        for _ in 0..16 {
            let Some(res) = current else {
                return false;
            };
            if res.client != root.client {
                return false;
            }
            if res.parent == root.handle {
                return true;
            }
            if res.parent == res.client || res.parent == 0 {
                return false;
            }
            current = self
                .resource_slot(res.client, res.parent)
                .and_then(|parent_slot| self.resources[parent_slot]);
        }
        false
    }

    /// `NV_ESC_RM_FREE`. The `hObjectParent` field of NVOS00 is not passed on by the
    /// original thunk `_nv000641rm` and is not looked at here.
    pub fn free<O: Objects>(
        &mut self,
        caller: &Caller,
        root: u32,
        object: u32,
        objects: &mut O,
    ) -> Freed {
        let fail = |status| Freed {
            status,
            client: false,
        };
        let (client_slot, target) = match self.free_target(Some(caller.owner), root, object) {
            Ok(target) => target,
            Err(status) => return fail(status),
        };
        let Some(slot) = target else {
            self.free_client(client_slot, objects);
            return Freed {
                status: status::OK,
                client: true,
            };
        };
        self.build_free_order(root, Some(slot), objects);
        self.destroy_listed(Some(slot), objects);
        fail(status::OK)
    }

    fn destroy_listed<O: Objects>(&mut self, target: Option<usize>, objects: &mut O) {
        // Every nested free that lies outside the list is deferred, in list order: one list
        // can hold several channels with an RM-allocated group each (channels invalidated
        // together as dependants of one error notifier, context share or VA space). The
        // deferred slots are kept at the front of the list itself, so recording one needs no
        // memory: there are never more of them than entries already destroyed.
        let mut deferred = 0;
        let len = self.order.len();
        for position in 0..len {
            let slot = self.order[position];
            let Some(resource) = self.resources[slot] else {
                continue;
            };
            let object = resource.object();
            let real_free = self.is_freed(slot, target);
            let nested = objects.nested_free(&object);
            if real_free {
                let _ = self.remove_resource_at(slot);
            } else if let Some(entry) = self.resources[slot].as_mut() {
                entry.invalidated = true;
            }
            objects.destruct(&object);
            if let Some(nested_handle) = nested {
                if let Some(nested_slot) = self.resource_slot(object.client, nested_handle) {
                    // If the nested handle is already on our pending list after `position`
                    // (e.g. a group's 0x90 child freed by 0x93 while invalidating a TSG),
                    // destroy and remove it right here so it is gone on later frees.
                    let in_list = self.order.as_slice()[position + 1..].contains(&nested_slot);
                    if in_list {
                        if let Some(nested_res) = self.remove_resource_at(nested_slot) {
                            objects.destruct(&nested_res.object());
                        }
                    } else if target.is_some() {
                        // Outside the target's list (e.g. a device-parented channel's
                        // RM-allocated 0xa06c group): free after this list completes.
                        self.order[deferred] = nested_slot;
                        deferred += 1;
                    }
                }
            }
        }
        self.free_deferred(deferred, objects);
    }

    /// Frees the `count` resources that [`Self::destroy_listed`] deferred to the front of the
    /// list, in order. Every free builds a list of its own: all but the last run with the
    /// deferred slots moved out of `self.order`, the last on the list's own storage.
    fn free_deferred<O: Objects>(&mut self, count: usize, objects: &mut O) {
        let Some(last) = count.checked_sub(1) else {
            return;
        };
        if last > 0 {
            let deferred = core::mem::take(&mut self.order);
            for &slot in &deferred.as_slice()[..last] {
                self.free_slot(slot, objects);
            }
            self.order = deferred;
        }
        let slot = self.order[last];
        self.free_slot(slot, objects);
    }

    /// Frees the resource in `slot` and its subtree; nothing when an earlier free took it.
    fn free_slot<O: Objects>(&mut self, slot: usize, objects: &mut O) {
        let Some(resource) = self.resources[slot] else {
            return;
        };
        self.build_free_order(resource.client, Some(slot), objects);
        self.destroy_listed(Some(slot), objects);
    }

    fn free_client<O: Objects>(&mut self, client_slot: usize, objects: &mut O) {
        let client = self.clients[client_slot].expect("client slot is live");
        self.build_free_order(client.handle, None, objects);
        self.destroy_listed(None, objects);
        objects.destruct(&ObjectRef {
            client: client.handle,
            handle: client.handle,
            parent: 0,
            class: ROOT_CLASS,
            internal_class: CLIENT_CLASS_ID,
        });
        self.clients[client_slot] = None;
    }

    /// Frees `handle` of `client` and its subtree whoever asks: the adapter of the GPU the
    /// object is bound to is being shut down (public `RmShutdownAdapter`, which deletes the
    /// devices of every client on that GPU before it detaches it).
    pub fn free_object<O: Objects>(&mut self, client: u32, handle: u32, objects: &mut O) -> bool {
        let Some(slot) = self.resource_slot(client, handle) else {
            return false;
        };
        self.free_slot(slot, objects);
        true
    }

    /// In pending-free-list order, the high-priority resources (class record `freePriority` 1)
    /// whose parent is not high-priority, below `handle` (`handle == client`: in the whole client),
    /// that a free of `handle` through file `owner` (`None`: any) would free. Invalidated dependants
    /// outside the subtree are not listed. Changes nothing but the scratch list, which a free
    /// rebuilds: the caller frees them from the returned copy. Out of memory: the ones found so far.
    pub fn high_priority_free_roots<O: Objects>(
        &mut self,
        owner: Option<u64>,
        client: u32,
        handle: u32,
        objects: &O,
    ) -> DynVec<u32, A> {
        let mut roots = DynVec::new();
        let Ok((_, target)) = self.free_target(owner, client, handle) else {
            return roots;
        };
        self.build_free_order(client, target, objects);
        for position in 0..self.order.len() {
            let slot = self.order[position];
            if target == Some(slot) {
                break;
            }
            let Some(resource) = self.resources[slot] else {
                continue;
            };
            if !resource.high_priority || !self.is_freed(slot, target) {
                continue;
            }
            let parent_high = self
                .resource_meta(resource.client, resource.parent)
                .is_some_and(|(_, _, high)| high);
            if !parent_high && !roots.try_push(resource.handle) {
                break;
            }
        }
        roots
    }

    /// Whether `slot` holds a client allocated through file `owner`.
    fn slot_owned_by(&self, slot: usize, owner: u64) -> bool {
        self.clients[slot].is_some_and(|client| client.owned_by(owner))
    }

    /// What a free of `handle` (`handle == client`: the whole client) through file `owner` (`None`: any) frees: the
    /// client's slot and the resource's (`None`: the whole client). `Err` is the status [`Self::free`] returns
    /// instead; a handle that is not a resource is `OK` (compatibility mode of
    /// serverFreeResourceTreeLockAndFindResource).
    fn free_target(
        &self,
        owner: Option<u64>,
        client: u32,
        handle: u32,
    ) -> Result<(usize, Option<usize>), NvStatus> {
        let Some(client_slot) = self.client_slot(client) else {
            return Err(status::INVALID_OBJECT_HANDLE);
        };
        if owner.is_some_and(|owner| !self.slot_owned_by(client_slot, owner)) {
            return Err(status::INVALID_CLIENT);
        }
        if handle == client {
            return Ok((client_slot, None));
        }
        match self.resource_slot(client, handle) {
            Some(slot) => Ok((client_slot, Some(slot))),
            None => Err(status::OK),
        }
    }

    /// Whether a free of `target` (`None`: the whole client) frees the listed `slot`, rather than
    /// only invalidating it as a dependant outside the subtree.
    fn is_freed(&self, slot: usize, target: Option<usize>) -> bool {
        target.is_none_or(|ancestor| self.is_in_subtree(slot, ancestor))
    }

    /// Frees every client that was allocated through `owner` (`rm_cleanup_file_private`).
    /// Returns how many clients were freed.
    pub fn close_owner<O: Objects>(&mut self, owner: u64, objects: &mut O) -> usize {
        let mut freed = 0;
        for slot in 0..self.clients.len() {
            if self.slot_owned_by(slot, owner) {
                self.free_client(slot, objects);
                freed += 1;
            }
        }
        freed
    }

    /// Reassigns `client_handle`'s owning file token (used when remote GSP teardown fails on
    /// close so local memory objects and DMA mappings stay pinned under a retired owner).
    pub fn set_client_owner(&mut self, client_handle: u32, new_owner: u64) -> bool {
        let Some(slot) = self.client_slot(client_handle) else {
            return false;
        };
        if let Some(client) = self.clients[slot].as_mut() {
            client.owner = new_owner;
            true
        } else {
            false
        }
    }

    /// Frees a single client by handle regardless of owner (used to retire retained GSP
    /// clients once firmware confirms free or hardware teardown quiesces the GPU).
    pub fn free_client_by_handle<O: Objects>(
        &mut self,
        client_handle: u32,
        objects: &mut O,
    ) -> bool {
        let Some(slot) = self.client_slot(client_handle) else {
            return false;
        };
        self.free_client(slot, objects);
        true
    }

    /// The checks of `_rmapiRmControl` that precede the parameter copy.
    pub fn control_plan(&self, caller: &Caller, request: &Control) -> ControlPlan {
        if is_null_command(request.cmd) {
            return ControlPlan::Done(status::OK);
        }
        if request.flags & CONTROL_FLAGS_REJECTED != 0 {
            return ControlPlan::Done(status::INVALID_ARGUMENT);
        }
        if request.cmd == client::CMD_BUILD_VERSION {
            // Deprecated command: _nv014199rm hands it to a converter that copies its own
            // 40-byte structure whatever size the caller declared.
            if request.flags & CONTROL_FLAG_SERIALIZED != 0 {
                return ControlPlan::Done(status::NOT_SUPPORTED);
            }
            if !request.pointer_nonnull {
                return ControlPlan::Done(status::INVALID_ARGUMENT);
            }
            return ControlPlan::Copy(40);
        }
        let Some(slot) = self.client_slot(request.client) else {
            return ControlPlan::Done(status::INVALID_CLIENT);
        };
        if !self.slot_owned_by(slot, caller.owner) {
            return ControlPlan::Done(status::INVALID_CLIENT);
        }
        // a GSS-legacy command of the 615 interface goes to GSP-RM before any table lookup
        // (`RmDeprecatedGetControlHandler` -> `RmGssLegacyRpcCmd`): an exported row of it sizes nothing
        let table_sized = !abi::gss_legacy(abi::current(), request.cmd);
        if (table_sized
            && control_info(request.cmd).is_some_and(|method| {
                method.param_size != request.params_size
                    && !extra_control_size_matches(request.cmd, request.params_size)
            }))
            || (request.params_size != 0) != request.pointer_nonnull
        {
            return ControlPlan::Done(status::INVALID_ARGUMENT);
        }
        ControlPlan::Copy(request.params_size as usize)
    }

    /// `NV_ESC_RM_CONTROL`. `params` holds the bytes [`Self::control_plan`] asked for.
    /// `writes` receives the string copies of 0x101, to be performed by the adapter.
    pub fn control<O: Objects, S: SystemView>(
        &mut self,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
        system: &S,
        objects: &mut O,
        writes: &mut UserWrites,
    ) -> NvStatus {
        self.control_with_version(
            caller,
            request,
            params,
            system,
            objects,
            writes,
            client::global_version_store(),
            None,
        )
    }

    /// [`Self::control`] with an explicit [`client::VersionStore`] and optional per-file
    /// negotiated driver version string for `0x101` and `0x13e`.
    #[allow(clippy::too_many_arguments)]
    pub fn control_with_version<O: Objects, S: SystemView>(
        &mut self,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
        system: &S,
        objects: &mut O,
        writes: &mut UserWrites,
        version_store: &client::VersionStore,
        negotiated_version: Option<&[u8]>,
    ) -> NvStatus {
        writes.count = 0;
        writes.driver_version_len = 0;
        let expected = match self.control_plan(caller, request) {
            ControlPlan::Done(status) => return status,
            ControlPlan::Copy(size) => size,
        };
        if params.len() != expected {
            return status::INVALID_ARGUMENT;
        }
        if request.cmd == client::CMD_BUILD_VERSION {
            // The converter runs 0x13e on (hClient, hClient) with kernel credentials: the
            // client has to exist, the object handle and the calling file are not checked.
            if !self.client_exists(request.client) {
                return status::INVALID_CLIENT;
            }
            return client::build_version_with_version(
                params,
                writes,
                version_store,
                negotiated_version,
            );
        }
        let object = match self.control_target(request.client, request.object) {
            Ok(object) => object,
            Err(status) => return status,
        };
        let synth;
        let mut converted = false;
        // the object's NVOC class in the active interface's tables (named by its external class: a few NVOC ids,
        // e.g. the event classes', differ between 580 and 615)
        let active = abi::current();
        let tables = abi::tables(active);
        let internal = match active {
            abi::Abi::R580 => object.internal_class,
            abi::Abi::Gmc => abi::resource_in(active, object.class)
                .map_or(object.internal_class, |d| d.internal_class),
        };
        let method = if let Some(method) = object_method(&tables, internal, request.cmd) {
            method
        } else if request.cmd == 0x0000_3d0f
            && object.internal_class == CLIENT_CLASS_ID
            && request.params_size == 4
        {
            &SYNTH_CMD_3D0F
        } else if ((request.cmd == crate::rmapi::gpu::CMD_BUS_INFO
            || request.cmd == crate::rmapi::gpu::CMD_BIOS_INFO
            || request.cmd == crate::rmapi::gpu::CMD_FB_INFO_V1)
            && object.class == crate::rmapi::gpu::CLASS_SUBDEVICE
            && request.params_size == 16)
            || (request.cmd == crate::rmapi::gpu::CMD_PCI_INFO_V2
                && object.class == crate::rmapi::gpu::CLASS_SUBDEVICE
                && request.params_size == 28)
            || (request.cmd == 0x80_1b01
                && object.class == crate::rmapi::gpu::CLASS_DEVICE
                && request.params_size == 16)
            || (request.cmd == 0x80_1c01
                && object.class == crate::rmapi::gpu::CLASS_DEVICE
                && request.params_size == 24)
            || (request.cmd == 0x2080_2002
                && object.class == crate::rmapi::gpu::CLASS_SUBDEVICE
                && request.params_size == 24)
        {
            // Deprecated v1 converter commands (not in NVOC_EXPORTED_METHOD_DEF):
            // 0x2080183c BUS_GET_PCI_INFO_V2 (28 B),
            // 0x20801802 BUS_GET_INFO, 0x20800802 BIOS_GET_INFO, 0x00801b01 MSENC_GET_CAPS,
            // 0x00801c01 NVDEC_GET_CAPS (`_nv012973rm`, 24 B),
            // 0x20802002 PERF_GET_LEVEL_INFO (`_nv012984rm`, 24 B).
            converted = true;
            synth = ControlMethod {
                class: object.internal_class,
                id: request.cmd,
                flags: 0,
                access_right: 0,
                param_size: request.params_size,
                handler: 0,
            };
            &synth
        } else {
            return status::NOT_SUPPORTED;
        };
        if request.flags & CONTROL_FLAG_SERIALIZED != 0 {
            return status::LIB_RM_VERSION_MISMATCH;
        }
        if !abi::native_body_applies(active, request.cmd, request.params_size) {
            return status::NOT_SUPPORTED;
        }
        // The flag checks of the original's control prologue (`_nv056312rm`): INTERNAL,
        // privilege flags, and access_right of the exported method. The deprecated v1
        // converters above have no exported method of their own; they keep their synthetic
        // descriptor's answer.
        if !converted {
            if let Err(status) = method.caller_check(caller.priv_level()) {
                return status;
            }
            if !caller.is_kernel()
                && let Err(status) = user_control_access(method, caller.admin)
            {
                return status;
            }
        }
        if object.internal_class != CLIENT_CLASS_ID {
            return objects.control(&object, method, params);
        }
        match request.cmd {
            client::CMD_BUILD_VERSION_V2 => {
                client::build_version_v2_with_version(params, version_store, negotiated_version)
            }
            client::CMD_SYSTEM_CPU_INFO => client::system_cpu_info(system, params),
            client::CMD_FEATURES => client::features(system, params),
            client::CMD_ATTACHED_IDS => client::attached_ids(system, params),
            client::CMD_ID_INFO => client::id_info(system, params),
            client::CMD_DEVICE_IDS => client::device_ids(system, params),
            client::CMD_ID_INFO_V2 => client::id_info_v2(system, params),
            client::CMD_PROBED_IDS => client::probed_ids(system, params),
            client::CMD_ATTACH_IDS => client::attach_ids(system, params),
            client::CMD_ACTIVE_DEVICE_IDS => client::active_device_ids(system, params),
            client::CMD_GSYNC_ATTACHED_IDS => client::gsync_attached_ids(params),
            client::CMD_BOOST_GROUP_INFO => client::boost_group_info(params),
            client::CMD_GET_ACCOUNTING_STATE => client::get_accounting_state(system, params),
            client::CMD_MEMOP_ENABLE => client::memop_enable(system, params),
            client::CMD_FABRIC_STATUS => client::fabric_status(system, params),
            client::CMD_P2P_GET_CAPS_V2 | client::CMD_P2P_GET_CAPS_V2_EXT => {
                client::p2p_get_caps_v2(system, params)
            }
            client::CMD_P2P_CAPS_MATRIX => client::p2p_caps_matrix(system, params),
            client::CMD_DETACH_IDS => client::detach_ids(system, params),
            client::CMD_GET_PCI_INFO => client::get_pci_info(system, params),
            client::CMD_QUERY_DRAIN_STATE => client::query_drain_state(system, params),
            client::CMD_WAIT_ATTACH_NODES => client::wait_attach_nodes(system, params),
            client::CMD_SET_INHERITED_SHARE_POLICY => {
                let slot = self
                    .client_slot(request.client)
                    .expect("checked by the plan");
                let (left, rest) = self.clients.as_mut_slice().split_at_mut(slot);
                let (cur, right) = rest.split_at_mut(1);
                let entry = cur[0].as_mut().expect("client slot is live");
                let cur_handle = entry.handle;
                entry.share.set_inherited(request.client, params, |handle| {
                    handle == cur_handle
                        || left.iter().flatten().any(|c| c.handle == handle)
                        || right.iter().flatten().any(|c| c.handle == handle)
                })
            }
            // R620 OS-Unix client control `NV0000_CTRL_CMD_OS_UNIX_MEMACCT_GET_IMPL` (4 bytes):
            // explicitly report `NV0000_CTRL_OS_UNIX_MEMACCT_IMPL_NONE` (0).
            0x0000_3d0f => {
                if params.len() < 4 {
                    return status::INVALID_PARAM_STRUCT;
                }
                params[0..4].copy_from_slice(&0u32.to_le_bytes());
                status::OK
            }
            // The other RmClientResource commands have no body yet, unless the class
            // table answers them from its objects.
            _ => objects.client_control(request.client, request.cmd, params),
        }
    }
}

impl Resource {
    fn object(&self) -> ObjectRef {
        ObjectRef {
            client: self.client,
            handle: self.handle,
            parent: self.parent,
            class: self.class,
            internal_class: self.internal_class,
        }
    }
}

/// End of a [`FreeWalk`]'s pending-free list; no node.
const WALK_NONE: u32 = u32::MAX;
/// Deepest nesting the pending-free walk follows, in both builds of the list.
const WALK_DEPTH: u8 = 16;

/// One resource of the client in a [`FreeWalk`], with its place in the pending-free list.
#[derive(Clone, Copy)]
struct WalkNode {
    slot: u32,
    object: ObjectRef,
    key: (u32, u32),
    high_priority: bool,
    invalidated: bool,
    has_children: bool,
    listed: bool,
    deps_known: bool,
    prev: u32,
    next: u32,
    /// The live dependants, `FreeWalk::deps[deps_start..][..deps_len]`, once `deps_known`.
    deps_start: u32,
    deps_len: u32,
}

impl WalkNode {
    fn new(slot: usize, resource: &Resource) -> Self {
        Self {
            slot: slot as u32,
            object: resource.object(),
            key: (resource.internal_class, resource.handle),
            high_priority: resource.high_priority,
            invalidated: resource.invalidated,
            has_children: resource.child_count > 0,
            listed: false,
            deps_known: false,
            prev: WALK_NONE,
            next: WALK_NONE,
            deps_start: 0,
            deps_len: 0,
        }
    }
}

/// The pending-free walk over an index of one client's resources. Children come from a
/// list of the nodes sorted by parent (one binary search per parent), each object's
/// dependants are collected once by one pass over the client's resources, and the
/// pending-free list is linked through the nodes, so moving an entry to the front costs
/// O(1). Building the index costs one pass over the resource slab and a sort.
struct FreeWalk<A: RmAlloc> {
    nodes: DynVec<WalkNode, A>,
    /// Node indices in (parent handle, internal class, handle) order: the children of one
    /// parent are one run, in child-map order.
    by_parent: DynVec<u32, A>,
    /// The dependant lists of the nodes, each in `(internal_class, handle)` order.
    deps: DynVec<u32, A>,
    head: u32,
}

impl<A: RmAlloc> FreeWalk<A> {
    const fn new() -> Self {
        Self {
            nodes: DynVec::new(),
            by_parent: DynVec::new(),
            deps: DynVec::new(),
            head: WALK_NONE,
        }
    }

    fn sort_by_parent(&mut self) {
        let nodes = self.nodes.as_slice();
        heap_sort(self.by_parent.as_mut_slice(), &|index| {
            let node = &nodes[index as usize];
            (node.object.parent, node.key.0, node.key.1)
        });
    }

    /// The run of `by_parent` that holds the children of `parent`.
    fn children(&self, parent: u32) -> (usize, usize) {
        let nodes = self.nodes.as_slice();
        let sorted = self.by_parent.as_slice();
        let parent_of = |index: &u32| nodes[*index as usize].object.parent;
        let start = sorted.partition_point(|index| parent_of(index) < parent);
        let len = sorted[start..].partition_point(|index| parent_of(index) == parent);
        (start, start + len)
    }

    /// listRemove + listPrependExisting.
    fn list_front(&mut self, node: u32) {
        let (listed, prev, next) = {
            let entry = &self.nodes[node as usize];
            (entry.listed, entry.prev, entry.next)
        };
        if listed {
            if self.head == node {
                return;
            }
            self.nodes[prev as usize].next = next;
            if next != WALK_NONE {
                self.nodes[next as usize].prev = prev;
            }
        }
        let head = self.head;
        if head != WALK_NONE {
            self.nodes[head as usize].prev = node;
        }
        let entry = &mut self.nodes[node as usize];
        entry.prev = WALK_NONE;
        entry.next = head;
        entry.listed = true;
        self.head = node;
    }

    /// Collects the live dependants of `node` once; `false` when memory ran out.
    fn find_dependants<O: Objects>(&mut self, node: u32, objects: &O) -> bool {
        if self.nodes[node as usize].deps_known {
            return true;
        }
        let object = self.nodes[node as usize].object;
        let start = self.deps.len();
        for candidate in 0..self.nodes.len() {
            let other = &self.nodes[candidate];
            if other.invalidated || !objects.depends_on(&other.object, &object) {
                continue;
            }
            if !self.deps.try_push(candidate as u32) {
                return false;
            }
        }
        let nodes = self.nodes.as_slice();
        heap_sort(&mut self.deps.as_mut_slice()[start..], &|index| {
            let node = &nodes[index as usize];
            (0, node.key.0, node.key.1)
        });
        let len = (self.deps.len() - start) as u32;
        let entry = &mut self.nodes[node as usize];
        entry.deps_known = true;
        entry.deps_start = start as u32;
        entry.deps_len = len;
        true
    }

    /// `clientUpdatePendingFreeList(node, move)`, as `Server::update_pending` does it on the
    /// slab; `false` when memory ran out.
    fn update<O: Objects>(
        &mut self,
        node: u32,
        move_to_front: bool,
        objects: &O,
        depth: u8,
    ) -> bool {
        if depth >= WALK_DEPTH {
            return true;
        }
        let (listed, has_children, object) = {
            let entry = &self.nodes[node as usize];
            (entry.listed, entry.has_children, entry.object)
        };
        if !listed || move_to_front {
            self.list_front(node);
        }
        if has_children {
            let (start, end) = self.children(object.handle);
            for index in start..end {
                let child = self.by_parent[index];
                if !self.update(child, true, objects, depth + 1) {
                    return false;
                }
            }
        }
        if objects.may_have_dependants(&object) {
            if !self.find_dependants(node, objects) {
                return false;
            }
            let (start, len) = {
                let entry = &self.nodes[node as usize];
                (entry.deps_start as usize, entry.deps_len as usize)
            };
            for index in start..start + len {
                let dep = self.deps[index];
                if !self.update(dep, true, objects, depth + 1) {
                    return false;
                }
            }
        }
        true
    }
}

/// Sorts node indices by `key` in place: a heapsort, so no allocation and no recursion.
fn heap_sort(items: &mut [u32], key: &dyn Fn(u32) -> (u32, u32, u32)) {
    fn sift(items: &mut [u32], key: &dyn Fn(u32) -> (u32, u32, u32), root: usize, end: usize) {
        let mut root = root;
        loop {
            let mut child = 2 * root + 1;
            if child >= end {
                return;
            }
            if child + 1 < end && key(items[child]) < key(items[child + 1]) {
                child += 1;
            }
            if key(items[root]) >= key(items[child]) {
                return;
            }
            items.swap(root, child);
            root = child;
        }
    }
    let len = items.len();
    for root in (0..len / 2).rev() {
        sift(items, key, root, len);
    }
    for end in (1..len).rev() {
        items.swap(0, end);
        sift(items, key, 0, end);
    }
}

#[cfg(test)]
mod dependant_order_tests {
    extern crate std;
    use super::*;
    use core::cell::Cell;
    use std::vec::Vec;

    struct Probe<'a> {
        handles: &'a [u32],
        calls: Cell<usize>,
    }
    impl Objects for Probe<'_> {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, _: &ObjectRef) {}
        fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn depends_on(&self, candidate: &ObjectRef, _: &ObjectRef) -> bool {
            self.calls.set(self.calls.get() + 1);
            self.handles.contains(&candidate.handle)
        }
    }

    #[test]
    fn dependant_selection_preserves_order_and_skips_ineligible_queries() {
        let mut server = Server::<4, 0>::new();
        let mut expected = Vec::new();
        let mut handles = Vec::new();
        for i in 0..128u32 {
            let slot = server.resources.alloc_slot().unwrap();
            let resource = Resource {
                instance_id: u64::from(i),
                client: if i % 11 == 0 { 2 } else { 1 },
                handle: i + 1,
                parent: 1,
                class: 0x80,
                internal_class: i % 7,
                high_priority: false,
                invalidated: i % 13 == 0,
                shared_all: false,
                shared_pid: 0,
                child_count: 0,
            };
            if i % 17 == 0 {
                continue;
            }
            server.resources[slot] = Some(resource);
            if i % 3 == 0 {
                handles.push(resource.handle);
                if resource.client == 1 && !resource.invalidated {
                    expected.push(((resource.internal_class, resource.handle), slot));
                }
            }
        }
        expected.sort_unstable_by_key(|e| e.0);
        let object = ObjectRef {
            client: 1,
            handle: 999,
            parent: 1,
            class: 0x80,
            internal_class: 0,
        };
        let probe = Probe {
            handles: &handles,
            calls: Cell::new(0),
        };
        let live = server
            .resources
            .iter()
            .flatten()
            .filter(|r| r.client == 1 && !r.invalidated)
            .count();
        let mut after = None;
        for &(key, slot) in &expected {
            assert_eq!(server.next_dependant(&object, after, &probe), Some(slot));
            after = Some(key);
        }
        assert_eq!(server.next_dependant(&object, after, &probe), None);
        assert!(probe.calls.get() < live * (expected.len() + 1));
        probe.calls.set(0);
        assert_eq!(
            server.next_dependant(&object, Some((u32::MAX, u32::MAX)), &probe),
            None
        );
        assert_eq!(probe.calls.get(), 0);
    }
}
