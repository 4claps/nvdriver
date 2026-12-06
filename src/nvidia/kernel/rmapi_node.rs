//! FFI of the RM API control node and the per-GPU device nodes
//! (`kernel-open/nvidia/rmapi_node.c`).
//!
//! The C side owns the character devices, copies user memory and serializes every call
//! below with one mutex, which stands in for the original's RM API lock. No user pointer is
//! dereferenced here. The state is a single `ControlNode` in storage the C side allocates.
//! Memory objects reach the kernel's page allocator through `memory_os::KernelOs`; nothing
//! on these paths touches a device.
/// The operating-system side of memory objects (`rmapi::memory::OsMemory`).
#[path = "rmapi_memory.rs"]
mod memory_os;

use crate::protocol;
#[cfg(not(nv_rs_edu_guest))]
use crate::rmapi_engine::LiveEnginePool;
use core::{mem, ptr, slice};
use memory_os::KernelOs;
use nv_rs_abi::{CardInfo, PciInfo};
use nv_rs_core::inventory::CardInventory;
use nv_rs_core::rmapi::client::UserWrites;
use nv_rs_core::rmapi::gpu::{GpuFacts, PciBars};
use nv_rs_core::rmapi::node::{self, Call, ControlNode, FileRole, Step, ATTACH_REGISTERS};
use nv_rs_core::rmapi::server::Caller;
use nv_rs_core::rmapi::system::{Gpu, ESC_CHECK_VERSION_STR};

/// `0` means unbounded dynamic growth via the kernel `kvzalloc`/`kvfree` slab backend.
pub const MAX_CLIENTS: usize = 0;
pub const MAX_RESOURCES: usize = 0;
pub type Node = ControlNode<MAX_CLIENTS, MAX_RESOURCES, kernel_alloc::KernelAlloc>;
/// Largest escape block (the 32-entry `NV_ESC_CARD_INFO` reply is 2,304 bytes).
pub const TOP_MAX: usize = 16_384;
const EINVAL: i32 = -22;
/// Sentinel `owner` passed to `nv_rs_rmapi_close` during `nv_rs_rmapi_node_exit` to drop
/// all dynamic RM slabs and release kernel-heap storage before `kvfree(nv_rs_rmapi_state)`.
const CLOSE_SHUTDOWN_OWNER: u64 = u64::MAX;

mod kernel_alloc {
    use core::ffi::c_void;
    use core::mem::{self, MaybeUninit};
    use core::{ptr, slice};
    use nv_rs_core::rmapi::slab::{RmAlloc, SlotStorage, VecStorage};

    unsafe extern "C" {
        fn nv_rs_rmapi_kvzalloc(size: usize) -> *mut c_void;
        fn nv_rs_rmapi_kvfree(ptr: *mut c_void);
    }

    const INITIAL_CAP: usize = 16;

    /// Growable kernel-heap array backed by `nv_rs_rmapi_kvzalloc`/`nv_rs_rmapi_kvfree`.
    /// Uses byte-wise volatile copies so LLVM never emits `memcpy`/`memset`/`memmove`
    /// GOT relocations or SIMD instructions.
    pub struct RmapiVec<T> {
        ptr: *mut T,
        len: usize,
        cap: usize,
    }

    // SAFETY: `ControlNode` is serialized by `nv_rs_rmapi_lock`, and `EMPTY` is an
    // immutable constant template with null pointers.
    unsafe impl<T: Send> Send for RmapiVec<T> {}
    unsafe impl<T: Sync> Sync for RmapiVec<T> {}

    impl<T> RmapiVec<T> {
        pub const fn new() -> Self {
            Self {
                ptr: ptr::null_mut(),
                len: 0,
                cap: 0,
            }
        }

        #[inline]
        fn as_slice(&self) -> &[T] {
            if self.ptr.is_null() || self.len == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(self.ptr, self.len) }
            }
        }

        #[inline]
        fn as_mut_slice(&mut self) -> &mut [T] {
            if self.ptr.is_null() || self.len == 0 {
                &mut []
            } else {
                unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
            }
        }

        #[inline(never)]
        fn reserve_one(&mut self) -> bool {
            if self.len < self.cap {
                return true;
            }
            let elem_size = mem::size_of::<T>();
            if elem_size == 0 {
                return false;
            }
            let new_cap = if self.cap == 0 {
                INITIAL_CAP
            } else {
                match self.cap.checked_mul(2) {
                    Some(c) => c,
                    None => return false,
                }
            };
            let Some(new_bytes) = new_cap.checked_mul(elem_size) else {
                return false;
            };
            let new_raw = unsafe { nv_rs_rmapi_kvzalloc(new_bytes) };
            if new_raw.is_null() {
                return false;
            }
            if !self.ptr.is_null() && self.len > 0 {
                let old_bytes = self.len * elem_size;
                let src = self.ptr.cast::<MaybeUninit<u8>>();
                let dst = new_raw.cast::<MaybeUninit<u8>>();
                for i in 0..old_bytes {
                    unsafe {
                        ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                    }
                }
            }
            if !self.ptr.is_null() {
                unsafe { nv_rs_rmapi_kvfree(self.ptr.cast()) };
            }
            self.ptr = new_raw.cast::<T>();
            self.cap = new_cap;
            true
        }

        #[inline(never)]
        fn push_val(&mut self, value: T) -> Option<usize> {
            if !self.reserve_one() {
                return None;
            }
            let idx = self.len;
            let elem_size = mem::size_of::<T>();
            let src = ptr::addr_of!(value).cast::<MaybeUninit<u8>>();
            let dst = unsafe { self.ptr.add(idx) }.cast::<MaybeUninit<u8>>();
            for i in 0..elem_size {
                unsafe {
                    ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                }
            }
            mem::forget(value);
            self.len += 1;
            Some(idx)
        }
    }

    impl<T> Drop for RmapiVec<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { nv_rs_rmapi_kvfree(self.ptr.cast()) };
                self.ptr = ptr::null_mut();
            }
            self.len = 0;
            self.cap = 0;
        }
    }

    impl<T> SlotStorage<T> for RmapiVec<Option<T>> {
        const EMPTY: Self = Self::new();
        #[inline]
        fn as_slice(&self) -> &[Option<T>] {
            RmapiVec::as_slice(self)
        }
        #[inline]
        fn as_mut_slice(&mut self) -> &mut [Option<T>] {
            RmapiVec::as_mut_slice(self)
        }
        #[inline]
        fn push_none(&mut self) -> Option<usize> {
            self.push_val(None)
        }
    }

    impl<T> VecStorage<T> for RmapiVec<T> {
        const EMPTY: Self = Self::new();
        #[inline]
        fn as_slice(&self) -> &[T] {
            RmapiVec::as_slice(self)
        }
        #[inline]
        fn as_mut_slice(&mut self) -> &mut [T] {
            RmapiVec::as_mut_slice(self)
        }
        #[inline]
        fn clear(&mut self) {
            self.len = 0;
        }
        #[inline]
        fn try_push(&mut self, value: T) -> bool {
            self.push_val(value).is_some()
        }
    }

    pub struct KernelAlloc;

    impl RmAlloc for KernelAlloc {
        type Slots<T> = RmapiVec<Option<T>>;
        type Vec<T> = RmapiVec<T>;
    }
}

static EMPTY: Node = Node::new();
#[cfg(not(nv_rs_edu_guest))]
static mut LIVE_ENGINES: LiveEnginePool = LiveEnginePool::new();
#[cfg(not(nv_rs_edu_guest))]
static mut RMAPI_NODE_PTR: *mut Node = ptr::null_mut();

/// The facts of a GA10x GPU run by GSP-RM (`ga10x.rs`): the user video-memory range of its heap split and the UUID
/// GSP-RM reports (the UVM node finds GPUs by UUID). The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_facts(gpu_id: u32, base: u64, last: u64, uuid: Option<[u8; 16]>) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        if let Some(facts) = (*node_ptr).gpus.facts_mut(gpu_id) {
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion { base, last });
            if let Some(uuid) = uuid {
                facts.uuid = uuid;
            }
        }
    }
}

/// Bytes of a GV100's video memory its BAR1 identity window maps from VRAM 0 (bar1_bringup's first 2 GiB - 2 MiB,
/// or what `extend_bar1_identity_map` extended it to); 0 without a window.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_identity_bytes(gpu_id: u32) -> u64 {
    unsafe {
        (*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .map_or(0, |e| {
                if e.bar1_identity_base == 0 {
                    0
                } else if e.bar1_ext_bytes != 0 {
                    e.bar1_ext_bytes
                } else {
                    0x7fe0_0000
                }
            })
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_identity_base(gpu_id: u32) -> u64 {
    unsafe {
        (*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .map_or(0, |e| e.bar1_identity_base)
    }
}

/// Returns the PCIe bus physical base of `gpu_id`'s BAR1 identity window
/// (`bar1_phys + bar1_identity_base`) for direct hardware PCIe BAR1 P2P mappings.
#[cfg(not(nv_rs_edu_guest))]
#[allow(dead_code)]
pub(crate) unsafe fn bar1_p2p_bus_base(gpu_id: u32) -> Option<u64> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let id_base = bar1_identity_base(gpu_id);
        if id_base == 0 {
            return None;
        }
        (&*ptr).gpus.bar1_phys(gpu_id)?.checked_add(id_base)
    }
}

/// GM10x peer window: `owner`'s PCI BAR1 base and size, only with the `force_p2p` GM10x opt-in bit.
/// With no RM loaded (stock unbinds before nvidia_rs takes the die) BAR1 sits in physical mode
/// (`0x1704` bit 31 clear) and maps VRAM 1:1 from offset 0 (checked 2026-12-06 on all four dies:
/// 6400/6400 words equal through BAR1 and PRAMIN). A peer reaches VRAM `[0, bar1_size)` there.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gm10x_peer_bar1(owner: u32) -> Option<(u64, u64)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let gpus = &(&*ptr).gpus;
        if gpus.force_p2p & nv_rs_core::rmapi::client::FORCE_P2P_GM10X_BIT == 0 {
            return None;
        }
        Some((gpus.bar1_phys(owner)?, gpus.bar1_size(owner)?))
    }
}

/// Ensures the GV100 hardware PCIe P2P Mailbox is programmed between `local_gpu` and
/// `remote_gpu`, returning `local_gpu`'s 3-bit `peer_id` (0..7) for
/// `NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY` PTEs.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ensure_p2p_peer_id(local_gpu: u32, remote_gpu: u32) -> Option<u8> {
    unsafe {
        if local_gpu == 0 || remote_gpu == 0 || local_gpu == remote_gpu {
            return None;
        }
        let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
        if let Some(peer_id) = engines.peer_id_for(local_gpu, remote_gpu) {
            return Some(peer_id);
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let gpus = &(&*ptr).gpus;
        let bar0_a = gpus.bar0_phys(local_gpu)?;
        let bar1_a = gpus.bar1_phys(local_gpu)?;
        let bar0_b = gpus.bar0_phys(remote_gpu)?;
        let bar1_b = gpus.bar1_phys(remote_gpu)?;
        engines
            .setup_p2p_mailbox(local_gpu, bar0_a, bar1_a, remote_gpu, bar0_b, bar1_b)
            .map(|(peer_a, _)| peer_a)
    }
}

/// Returns `(peer_a_to_b, peer_b_to_a)` if the hardware PCIe P2P Mailbox is already
/// programmed between `gpu_a` and `gpu_b` (without allocating a new link).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn p2p_peer_ids(gpu_a: u32, gpu_b: u32) -> Option<(u8, u8)> {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let engines = &*ptr::addr_of!(LIVE_ENGINES);
        let pa = engines.peer_id_for(gpu_a, gpu_b)?;
        let pb = engines.peer_id_for(gpu_b, gpu_a)?;
        Some((pa, pb))
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn p2p_peer_ids(_gpu_a: u32, _gpu_b: u32) -> Option<(u8, u8)> {
    None
}

/// Returns the number of ACTIVE NVLink 2.0 links from `gpu_a` to `gpu_b` (0 if PCIe-only).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn nvlink_link_count(gpu_a: u32, gpu_b: u32) -> u32 {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return 0;
        }
        (*ptr::addr_of!(LIVE_ENGINES))
            .nvlink_mask_between(gpu_a, gpu_b)
            .count_ones()
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn nvlink_link_count(_gpu_a: u32, _gpu_b: u32) -> u32 {
    0
}

/// Programs (or increments refcount on) the bidirectional GV100 hardware PCIe P2P Mailbox
/// between `gpu_a` and `gpu_b`, returning `(peer_a_to_b, peer_b_to_a)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn setup_p2p_mailbox_pair(gpu_a: u32, gpu_b: u32) -> Option<(u8, u8)> {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let gpus = &(&*ptr).gpus;
        let bar0_a = gpus.bar0_phys(gpu_a)?;
        let bar1_a = gpus.bar1_phys(gpu_a)?;
        let bar0_b = gpus.bar0_phys(gpu_b)?;
        let bar1_b = gpus.bar1_phys(gpu_b)?;
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn setup_p2p_mailbox_pair(_gpu_a: u32, _gpu_b: u32) -> Option<(u8, u8)> {
    None
}

/// Decrements refcount and tears down the GV100 hardware PCIe P2P Mailbox between
/// `gpu_a` and `gpu_b` when the last P2P object referencing the pair is destroyed.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn teardown_p2p_mailbox_pair(gpu_a: u32, gpu_b: u32) {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return;
        }
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).teardown_p2p_mailbox(gpu_a, gpu_b);
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn teardown_p2p_mailbox_pair(_gpu_a: u32, _gpu_b: u32) {}

/// Cross-node lookup of a GPU by its 16-byte UUID, returning `(minor, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_gpu_by_uuid(uuid: &[u8; 16]) -> Option<(u8, u32)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr)
            .gpus
            .find_by_uuid(uuid)
            .map(|(minor, gpu_id)| (minor as u8, gpu_id))
    }
}

/// Cross-node lookup of `gpu_id` by device-node `minor` number.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gpu_id_of_minor(minor: u8) -> Option<u32> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr).gpus.gpu_id_of_minor(u32::from(minor))
    }
}

/// Cross-node lookup of a `0x3e` sysmem or `0x40` video memory object for `/dev/nvidia-rs-uvm`.
/// Returns `(is_video, mem_gpu_id, token_or_vram_offset, size, pte_kind)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_memory(client: u32, handle: u32) -> Option<(bool, u32, u64, u64, u8)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let obj = (&*ptr).classes.memory.find(client, handle)?;
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::System { pages, .. }
            | nv_rs_core::rmapi::memory::Backing::UserPages { pages, .. } => {
                Some((false, obj.gpu, pages, obj.size, 0))
            }
            nv_rs_core::rmapi::memory::Backing::Video {
                offset, pte_kind, ..
            } => Some((true, obj.gpu, offset, obj.size, pte_kind)),
            _ => None,
        }
    }
}

/// Commits or revokes the UVM page directory on an externally owned `0x90f1` VA space.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_vaspace_page_directory(
    client: u32,
    handle: u32,
    root_phys: Option<u64>,
) -> nv_rs_abi::NvStatus {
    unsafe { set_vaspace_page_directory_full(client, handle, root_phys, 512, true) }
}

/// Commits or revokes an externally owned `0x90f1` VA space page directory with explicit
/// entry count and aperture (`sysmem = true` for coherent system memory, `false` for vidmem).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_vaspace_page_directory_full(
    client: u32,
    handle: u32,
    root_phys: Option<u64>,
    entries: u32,
    sysmem: bool,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        let dir = root_phys.map(|address| nv_rs_core::rmapi::channel::PageDir {
            address,
            entries,
            sysmem,
        });
        // on a GA10x GPU GSP-RM binds channels to the directory: an UNSET there first (the tree stays while GSP-RM may
        // still use it), a SET after the local commit
        if root_phys.is_none() {
            if let Some(st) = crate::gsp_route::ga10x_page_directory(client, handle, None, sysmem) {
                if st != 0 {
                    return nv_rs_abi::NvStatus(st);
                }
            }
        }
        let previous = (&*ptr).classes.page_directory(client, handle);
        let st = (&mut *ptr).classes.set_page_directory(client, handle, dir);
        if st == nv_rs_core::rmapi::status::OK && root_phys.is_some() {
            if let Some(gsp) =
                crate::gsp_route::ga10x_page_directory(client, handle, root_phys, sysmem)
            {
                if gsp != 0 {
                    // GSP-RM did not bind it: the space keeps what it had, and the caller sends no UNSET for it
                    let _ = (&mut *ptr)
                        .classes
                        .set_page_directory(client, handle, previous);
                }
                return nv_rs_abi::NvStatus(gsp);
            }
        }
        st
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn set_vaspace_page_directory_full(
    _client: u32,
    _handle: u32,
    _root_phys: Option<u64>,
    _entries: u32,
    _sysmem: bool,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

/// Cross-node lookup of a `0xc36f` channel object for `/dev/nvidia-rs-uvm`.
/// Returns `Ok((runlist_id, group_id, chid, inst_addr, gr_ctx_vram, gr_ctx_size))` or an
/// RM error status (e.g. `INVALID_CHANNEL`, `NV_ERR_TIMEOUT` on pending CE retirement).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_channel(
    client: u32,
    handle: u32,
) -> Result<(u32, u32, u32, u64, u64, u64), nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let node = &*ptr;
        let Some(info) = node.classes.channels.channel_info(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_CHANNEL);
        };
        let (ctx_vram, ctx_size) = if info.runlist == 0 {
            match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
                Some(eng) => {
                    eng.gr_context_buffer_for_group(info.group_id, &node.classes.channels)?
                }
                None => (0, 0),
            }
        } else {
            (0, 0)
        };
        Ok((
            info.runlist,
            info.group_id,
            info.id,
            info.instance.address,
            ctx_vram,
            ctx_size,
        ))
    }
}

/// Returns `(va, phys, size)` triples for the 3 global GR circular buffers
/// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) referenced by the saved golden context.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn global_ctx_buffers_phys(gpu_id: u32) -> [(u64, u64, u64); 5] {
    unsafe {
        (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .map_or([(0, 0, 0); 5], |eng| eng.global_ctx_buffers_phys())
    }
}

/// Resolves the GPU id of a channel object without mutating its context-bound state.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn channel_gpu_id(client: u32, handle: u32) -> Result<u32, nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let Some(info) = (&*ptr).classes.channels.channel_info(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_CHANNEL);
        };
        Ok(info.gpu)
    }
}

/// Marks a channel context-bound (`bIsContextBound`) and promotes its virtual context
/// buffers (`0x210`/`0x214` in the instance block) when the GPU's `LiveEngine` is active.
/// Returns `(status, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn bind_channel_context(
    client: u32,
    handle: u32,
    resources: &[(u32, u64)],
) -> (nv_rs_abi::NvStatus, u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return (nv_rs_core::rmapi::status::INVALID_STATE, 0);
        }
        let node = &mut *ptr;
        let Some(info) = node.classes.channels.channel_info(client, handle) else {
            return (nv_rs_core::rmapi::status::INVALID_CHANNEL, 0);
        };
        node.classes
            .channels
            .set_context_bound(client, handle, true);
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
            if eng.active && !resources.is_empty() {
                use nv_rs_core::rmapi::channel::{Engine, PromoteEntry};
                let mut entries = [PromoteEntry {
                    gpu_phys_addr: 0,
                    gpu_virt_addr: 0,
                    size: 0,
                    phys_attr: 0,
                    buffer_id: 0,
                    initialize: false,
                    nonmapped: false,
                }; 4];
                let count = resources.len().min(entries.len());
                for i in 0..count {
                    entries[i].buffer_id = resources[i].0 as u16;
                    entries[i].gpu_virt_addr = resources[i].1;
                    entries[i].initialize = true;
                }
                let st = eng.promote_ctx(
                    info.gpu,
                    info.group_id,
                    info.id,
                    info.instance,
                    &entries[..count],
                );
                return (st, info.gpu);
            }
        }
        (nv_rs_core::rmapi::status::OK, info.gpu)
    }
}

/// Clears `bIsContextBound` and evicts the channel context on `UVM_UNREGISTER_CHANNEL`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn stop_channel_context(client: u32, handle: u32) {
    unsafe {
        // a GA10x channel lives in GSP-RM; it is stopped and its context evicted there
        if crate::gsp_route::ga10x_stop_channel(client, handle).is_some() {
            return;
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return;
        }
        let node = &mut *ptr;
        if let Some(info) = node.classes.channels.channel_info(client, handle) {
            let _ = node
                .classes
                .channels
                .set_context_bound(client, handle, false);
            if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
                if eng.active {
                    use nv_rs_core::rmapi::channel::Engine;
                    let _ = eng.evict_ctx(info.gpu, info.group_id, info.id, info.instance);
                }
            }
        }
    }
}

/// Activates the live GV100 engine and exposes the usable VRAM heap (`usable - 512 MiB`) when
/// `runtime_engines=1` reaches Level 9 + BAR1 ready.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn activate_runtime(
    pci: *mut core::ffi::c_void,
    main_ctx_size: u64,
    bar1_base: u64,
    vram_usable: u64,
    nvlink_ready: bool,
    golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let node = &mut *node_ptr;
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        let (_, _, video_last) = crate::rmapi_engine::gv100_vram_window(vram_usable);
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion {
                base: 0,
                last: video_last,
            });
        }
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).activate(
            gpu_id,
            pci,
            main_ctx_size,
            bar1_base,
            vram_usable,
            golden,
            &node.classes.channels,
        );
        if nvlink_ready {
            let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
            engines.set_nvlink_ready_and_train(gpu_id, &node.classes.channels);
            engines.for_each_nvlink_state(|gid, mask, links| {
                if let Some(f) = node.gpus.facts_mut(gid) {
                    f.active_nvlink_mask = mask;
                    for (i, link) in links.iter().enumerate() {
                        f.nvlink_links[i] = *link;
                    }
                }
            });
        }
        if let Some(f) = node.gpus.facts_mut(gpu_id) {
            let rd = |off: u64| -> u32 {
                let mut v = 0u32;
                let _ = nv_rs_pci_read32(pci, off, &mut v);
                v
            };
            let uuid = nv_rs_core::rmapi::gpu::compute_gpu_uuid_from_fuses(
                rd(0x2_125c),
                rd(0x2_1260),
                rd(0x2_1264),
                rd(0x2_1268),
                rd(0x2_126c),
                rd(0x2_1270),
                rd(0x2_1274),
                rd(0x0),
                rd(0xa00),
            );
            if let Some((bver, oem)) = nv_rs_core::rmapi::nvml_ctrl::read_prom_bios_version(&rd) {
                f.bios_version = bver;
                f.bios_oem_version = oem;
            }
            f.uuid = uuid;
            unsafe extern "C" {
                fn nv_rs_pci_pdev(pci: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
                fn nv_rs_pci_bar0_info(
                    pci: *mut core::ffi::c_void,
                    mapped: *mut u64,
                    physical: *mut u64,
                    bytes: *mut u64,
                ) -> i32;
            }
            let mut bar0_mapped = 0u64;
            let mut bar0_phys = 0u64;
            let mut bar0_bytes = 0u64;
            let _ = nv_rs_pci_bar0_info(pci, &mut bar0_mapped, &mut bar0_phys, &mut bar0_bytes);
            let (fault_ring_cpu, fault_ring_size) = (*ptr::addr_of!(LIVE_ENGINES))
                .by_gpu(gpu_id)
                .map_or((0usize, 0u32), |e| {
                    (e.fault_ring_cpu as usize, e.fault_ring_entries * 32)
                });
            crate::uvm_interface_ffi::register_live_gv100(
                gpu_id,
                uuid,
                f.pci_device_id,
                vram_usable,
                nv_rs_pci_pdev(pci) as usize,
                bar0_mapped as usize,
                fault_ring_cpu,
                fault_ring_size,
            );
            crate::modeset_ffi::register_live_gpu(gpu_id);
        }
    }
}

/// Refreshes live per-GPU temperature, NAFLL clocks, HBM2 MCLK, hardware GPU/memory
/// utilization, rail voltage, and hardware board power draw into `GpuFacts`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn update_live_telemetry(
    pci: *mut core::ffi::c_void,
    mclk_khz: u32,
    hw_util: Option<(u32, u32)>,
    hw_power_mw: Option<u32>,
    hw_volt_uv: Option<u32>,
) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        if pci.is_null() {
            return;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        let node = &mut *node_ptr;
        let Some(f) = node.gpus.facts_mut(gpu_id) else {
            return;
        };
        let rd = |off: u64| -> u32 {
            let mut v = 0u32;
            let _ = nv_rs_pci_read32(pci, off, &mut v);
            v
        };
        let raw_temp = rd(0x2_0400);
        if (raw_temp >> 20) != 0xbad && raw_temp != u32::MAX {
            let c = (raw_temp & 0x1ff) as i32;
            if (1..=125).contains(&c) {
                f.temp_celsius = c;
            }
        }
        let read_nafll_khz = |reg: u64| -> Option<u32> {
            let v = rd(reg);
            if (v >> 20) == 0xbad || v == u32::MAX {
                return None;
            }
            let ndiv = (v >> 4) & 0x1ff;
            if (40..=300).contains(&ndiv) {
                Some(ndiv * 7_500)
            } else {
                None
            }
        };
        if let Some(khz) = read_nafll_khz(0x13_2a58) {
            f.live_gpc_khz = khz;
        }
        if let Some(khz) = read_nafll_khz(0x13_6458) {
            f.live_xbar_khz = khz;
        }
        if let Some(khz) = read_nafll_khz(0x13_6e58) {
            f.live_sys_khz = khz;
        }
        if let Some(khz) = read_nafll_khz(0x13_6658) {
            f.live_nvd_khz = khz;
        }
        if mclk_khz == 0 || mclk_khz >= 400_000 {
            f.live_mclk_khz = mclk_khz;
        }
        if let Some(uv) = hw_volt_uv {
            if (500_000..=1_200_000).contains(&uv) {
                f.live_volt_uv = uv;
            }
        }
        let _util = if let Some((gpu_pct, mem_pct)) = hw_util {
            f.live_gpu_util_pct = gpu_pct.min(100);
            f.live_mem_util_pct = mem_pct.min(100);
            f.live_gpu_util_pct
        } else {
            let gr_st = rd(0x40_0700);
            let eng_st = rd(0x00_2640);
            let busy = ((gr_st >> 20) != 0xbad && gr_st != 0)
                || ((eng_st >> 20) != 0xbad && (eng_st & 0x8000_0000) != 0);
            let sample = if busy { 100u32 } else { 0u32 };
            let u = (f.live_gpu_util_pct + sample) / 2;
            f.live_gpu_util_pct = u;
            u
        };
        if let Some(mw) = hw_power_mw.filter(|mw| (10_000..=350_000).contains(mw)) {
            f.live_power_mw = mw;
        } else {
            f.live_power_mw = 0;
        }
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn nv_rs_hwmon_update(
                    gpu_id: u32,
                    temp_c: u32,
                    power_mw: u32,
                    volt_uv: u32,
                    gpc_mhz: u32,
                    mem_mhz: u32,
                    gpu_util_pct: u32,
                    mem_util_pct: u32,
                );
            }
            nv_rs_hwmon_update(
                gpu_id,
                f.temp_celsius.max(0) as u32,
                f.live_power_mw,
                f.live_volt_uv,
                f.live_gpc_khz / 1000,
                f.live_mclk_khz / 1000,
                f.live_gpu_util_pct,
                f.live_mem_util_pct,
            );
        }
    }
}

/// Activates a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`) pre-GSP live engine
/// using real hardware-probed `vram_bytes` (`_nv041678rm`: `0x1183a4 << 20`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn activate_legacy_runtime(
    pci: *mut core::ffi::c_void,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    main_ctx_size: u64,
    vram_bytes: u64,
) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let node = &mut *node_ptr;
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        let total_vram = if vram_bytes >= 256 * 1024 * 1024 {
            vram_bytes
        } else {
            16 * 1024 * 1024 * 1024
        };
        let reserved = crate::rmapi_engine::legacy_engine_reserve(total_vram);
        let user_top = total_vram.saturating_sub(reserved);
        let mut legacy_uuid = [0u8; 16];
        let mut legacy_pci_dev_id = 0u32;
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            // 29bs: the legacy path never set the UUID, so GID_INFO answered a synthetic one
            // while the UVM node looked GPUs up by `facts.uuid` (all zero): every lookup
            // missed and fell back to minor 0, building the second die's page tables on the
            // first die. Derive it from the fuses as the GV100 path does; stock GM107 reads
            // the same registers (0x2125c..0x21274, 0x0, 0xa00).
            if facts.uuid == [0u8; 16] {
                unsafe extern "C" {
                    fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
                }
                let rd = |off: u64| -> u32 {
                    let mut v = 0u32;
                    let _ = nv_rs_pci_read32(pci, off, &mut v);
                    v
                };
                facts.uuid = nv_rs_core::rmapi::gpu::compute_gpu_uuid_from_fuses(
                    rd(0x2_125c),
                    rd(0x2_1260),
                    rd(0x2_1264),
                    rd(0x2_1268),
                    rd(0x2_126c),
                    rd(0x2_1270),
                    rd(0x2_1274),
                    rd(0x0),
                    rd(0xa00),
                );
            }
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion {
                // VRAM [0, 1 MiB) holds the RM-owned BAR1 USERD slots (chid * 512).
                base: 0x10_0000,
                last: user_top.saturating_sub(1),
            });
            facts.vram_bytes = total_vram;
            legacy_uuid = facts.uuid;
            legacy_pci_dev_id = facts.pci_device_id;
        }
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).activate_legacy(
            gpu_id,
            pci,
            profile,
            main_ctx_size,
            total_vram,
        );
        crate::uvm_interface_ffi::register_live_gv100(
            gpu_id,
            legacy_uuid,
            legacy_pci_dev_id,
            total_vram,
            0,
            0,
            0,
            0,
        );
        crate::modeset_ffi::register_live_gpu(gpu_id);
    }
}

/// Deactivates the live GV100/legacy/GSP-RM engine before teardown.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn deactivate_runtime(pci: *mut core::ffi::c_void) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id != u32::MAX {
            if crate::gsp_bringup::has_active_session(gpu_id) {
                crate::gsp_bringup::teardown_gsp_rm(gpu_id);
            }
            (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).deactivate_gpu(gpu_id);
            let node_ptr = RMAPI_NODE_PTR;
            if !node_ptr.is_null() {
                let node = &mut *node_ptr;
                if let Some(facts) = node.gpus.facts_mut(gpu_id) {
                    facts.video = None;
                }
            }
        }
    }
}

/// Issues an exact GV100 GPU MMU TLB invalidate (`0x100cb8/0x100cec/0x100cbc`) + FB flush
/// on `gpu_id` (or all active GPUs if `gpu_id == 0`). Caller must hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn flush_gpu_tlb(gpu_id: u32, pdb_phys: u64) {
    unsafe {
        if crate::gsp_route::ga10x_flush(gpu_id).is_some() {
            return;
        }
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).flush_gpu_tlb(gpu_id, pdb_phys);
    }
}

/// Non-blocking variant of [`flush_gpu_tlb`] for `.mmap` / `vm_ops->close` paths that hold
/// `mmap_lock` and cannot acquire `nv_rs_rmapi_lock` blocking without AB-BA inversion.
/// Returns `true` if the flush ran, or `false` if `nv_rs_rmapi_lock` was busy (caller defers).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn flush_gpu_tlb_trylock(gpu_id: u32, pdb_phys: u64) -> bool {
    unsafe extern "C" {
        fn nv_rs_rmapi_node_trylock() -> i32;
        fn nv_rs_rmapi_node_unlock();
    }
    unsafe {
        if nv_rs_rmapi_node_trylock() == 0 {
            return false;
        }
        flush_gpu_tlb(gpu_id, pdb_phys);
        nv_rs_rmapi_node_unlock();
        true
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_create_vas(gpu_id: u32) -> Option<(u64, u64)> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_create_vas()
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_create_vas(_gpu_id: u32) -> Option<(u64, u64)> {
    None
}

/// hwtest 16 follow-up (stock GM107 mmiotrace): the UVM Maxwell tree helpers
/// (`uvm_node.rs`): arch gate, the hardware big-page shift, and the VRAM page-table
/// pages + PRAMIN writes of the 2-level GF100 tree.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_is_maxwell(gpu_id: u32) -> bool {
    unsafe {
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            Some(engine) => engine.arch_mode.is_maxwell(),
            None => false,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_is_maxwell(_gpu_id: u32) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_big_page_shift(gpu_id: u32) -> u8 {
    unsafe {
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            Some(engine) => engine.maxwell_big_page_shift(),
            None => 17,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_big_page_shift(_gpu_id: u32) -> u8 {
    17
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_tree_alloc_page(gpu_id: u32, bytes: u64) -> Option<u64> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_tree_alloc_page(bytes)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_tree_alloc_page(_gpu_id: u32, _bytes: u64) -> Option<u64> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_tree_free_page(gpu_id: u32, root: u64, phys: u64, bytes: u64) {
    if let Some(engine) = unsafe { (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) } {
        engine.uvm_tree_free_page(root, phys, bytes);
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_tree_free_page(_gpu_id: u32, _root: u64, _phys: u64, _bytes: u64) {}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_tree_release(gpu_id: u32) {
    if let Some(engine) = unsafe { (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) } {
        engine.uvm_tree_release();
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_tree_release(_gpu_id: u32) {}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_tree_write64(gpu_id: u32, phys: u64, val: u64) {
    if let Some(engine) = unsafe { (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) } {
        engine.uvm_tree_write64(phys, val);
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_tree_write64(_gpu_id: u32, _phys: u64, _val: u64) {}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_map_range(
    gpu_id: u32,
    pde3: u64,
    pde0: u64,
    va_base: u64,
    phys_base: u64,
    bytes: u64,
    is_video: bool,
) -> Option<()> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_map_range(pde3, pde0, va_base, phys_base, bytes, is_video)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_map_range(
    _gpu_id: u32,
    _pde3: u64,
    _pde0: u64,
    _va_base: u64,
    _phys_base: u64,
    _bytes: u64,
    _is_video: bool,
) -> Option<()> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_map_pages(
    gpu_id: u32,
    pde3: u64,
    pde0: u64,
    va_base: u64,
    page_phys: &[u64],
) -> Option<()> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_map_pages(pde3, pde0, va_base, page_phys)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_map_pages(
    _gpu_id: u32,
    _pde3: u64,
    _pde0: u64,
    _va_base: u64,
    _page_phys: &[u64],
) -> Option<()> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_bind_ce_channel(
    gpu_id: u32,
    hw_chid: u32,
    pde3: u64,
    gpfifo_va: u64,
    gpfifo_entries: u32,
    userd_phys: u64,
) -> Option<u64> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_bind_ce_channel(hw_chid, pde3, gpfifo_va, gpfifo_entries, userd_phys)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_bind_ce_channel(
    _gpu_id: u32,
    _hw_chid: u32,
    _pde3: u64,
    _gpfifo_va: u64,
    _gpfifo_entries: u32,
    _userd_phys: u64,
) -> Option<u64> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_submit_ce_runlist(
    gpu_id: u32,
    runlist: u32,
    entries: &[(u16, u16, u64, u64)],
) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.uvm_submit_ce_runlist(runlist, entries);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_submit_ce_runlist(
    _gpu_id: u32,
    _runlist: u32,
    _entries: &[(u16, u16, u64, u64)],
) {
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_disable_preempt_ce_channel(gpu_id: u32, hw_tsg_id: u32, hw_chid: u32) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.uvm_disable_preempt_ce_channel(hw_tsg_id, hw_chid);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_disable_preempt_ce_channel(
    _gpu_id: u32,
    _hw_tsg_id: u32,
    _hw_chid: u32,
) {
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_finish_unbind_ce_channel(gpu_id: u32, hw_chid: u32) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.uvm_finish_unbind_ce_channel(hw_chid);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_finish_unbind_ce_channel(_gpu_id: u32, _hw_chid: u32) {}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_set_page_directory(
    gpu_id: u32,
    old_pde3: u64,
    new_pde3: u64,
    vidmem: bool,
    channel_insts: &[u64],
) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.uvm_set_page_directory(old_pde3, new_pde3, vidmem, channel_insts);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_set_page_directory(
    _gpu_id: u32,
    _old_pde3: u64,
    _new_pde3: u64,
    _vidmem: bool,
    _channel_insts: &[u64],
) {
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_map_global_ctx_in_pde3(gpu_id: u32, pde3: u64) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.uvm_map_global_ctx_in_pde3(pde3);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_map_global_ctx_in_pde3(_gpu_id: u32, _pde3: u64) {}

// hwtest 20: bind-path diagnostics from `uvm_node.rs` into the bring-up note sink.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_note(gpu_id: u32, code: u32, value: u32) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.note_bringup(code, value);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_note(_gpu_id: u32, _code: u32, _value: u32) {}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn is_replayable_fault_buffer_enabled() -> bool {
    unsafe { (&*ptr::addr_of!(LIVE_ENGINES)).any_fault_buffer_enabled() }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn is_replayable_fault_buffer_enabled() -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn service_replayable_faults(
    mapper: &mut impl nv_rs_core::uvm::replayable_faults::FaultPageMapper,
) -> Option<(nv_rs_core::uvm::replayable_faults::ServiceSummary, u32)> {
    unsafe { (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).service_all_replayable_faults(mapper) }
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_modeset_register_gpu(
    _gpu_id: u32,
    _domain: u32,
    _bus: u8,
    _slot: u8,
    _function: u8,
    _os_device_ptr: *mut core::ffi::c_void,
) -> bool {
    true
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_modeset_unregister_gpu(_gpu_id: u32) -> bool {
    true
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn service_replayable_faults(
    _mapper: &mut impl nv_rs_core::uvm::replayable_faults::FaultPageMapper,
) -> Option<(nv_rs_core::uvm::replayable_faults::ServiceSummary, u32)> {
    None
}

/// Performs Robust Channel (RC) fault recovery for a cancelled/fatal MMU fault under
/// `nv_rs_rmapi_lock`: disables/preempts the faulting TSG, rebuilds the runlist, clears
/// engine faults, and writes Xid `xid_code` into record 0 of every TSG channel's
use core::sync::atomic::{AtomicU32, Ordering};

/// Updates live BAR0 GV100 FBPA DRAM ECC counts for the GPU owned by `pci`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn update_live_ecc(
    pci: *mut core::ffi::c_void,
    snap: &nv_rs_core::gpu::hbm_clock::FbpaEccSnapshot,
) {
    unsafe extern "C" {
        fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
    }
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        if let Some(f) = (&mut *node_ptr).gpus.facts_mut(gpu_id) {
            f.live_ecc_dram_sbe = snap.total_sbe;
            f.live_ecc_dram_dbe = snap.total_dbe;
            let mut i = 0usize;
            while i < 16 {
                f.live_ecc_per_fbpa_sbe[i] = snap.per_fbpa_sbe[i];
                f.live_ecc_per_fbpa_dbe[i] = snap.per_fbpa_dbe[i];
                i += 1;
            }
        }
    }
}

/// Per-GPU monotonic instability counters incremented on GPU instability events (CE scrub timeout,
/// ECC poison, or RC fault) so GV100's adaptive HBM2 auto-backoff steps down only the affected GPU
/// instead of cascading across all GPUs on a multi-GPU host (#160).
struct HbmInstabilitySlot {
    gpu_id: AtomicU32,
    epoch: AtomicU32,
}

impl HbmInstabilitySlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
        }
    }
}

const HBM_INSTABILITY_SLOTS: usize = 16;
static HBM_INSTABILITY_EPOCHS: [HbmInstabilitySlot; HBM_INSTABILITY_SLOTS] =
    [const { HbmInstabilitySlot::empty() }; HBM_INSTABILITY_SLOTS];

fn hbm_instability_slot(gpu_id: u32, allocate: bool) -> Option<&'static HbmInstabilitySlot> {
    if gpu_id == 0 {
        return None;
    }
    for slot in &HBM_INSTABILITY_EPOCHS {
        let cur = slot.gpu_id.load(Ordering::Acquire);
        if cur == gpu_id {
            return Some(slot);
        }
        if cur == 0 && allocate {
            if slot
                .gpu_id
                .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
                || slot.gpu_id.load(Ordering::Acquire) == gpu_id
            {
                return Some(slot);
            }
        }
    }
    None
}

#[inline]
pub(crate) fn signal_hbm_instability(gpu_id: u32) {
    if let Some(slot) = hbm_instability_slot(gpu_id, true) {
        slot.epoch.fetch_add(1, Ordering::Release);
    }
}

#[inline]
pub(crate) fn hbm_instability_epoch(gpu_id: u32) -> u32 {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| slot.epoch.load(Ordering::Acquire))
        .unwrap_or(0)
}

/// Per-GPU enforced power limit in mW (`#136`: updated when `nvidia-smi -pl` executes `0x2080e61e`,
/// polled by the 1 Hz `pmu_bringup.rs` governor loop).
struct PowerLimitSlot {
    gpu_id: AtomicU32,
    limit_mw: AtomicU32,
}

impl PowerLimitSlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(0),
            limit_mw: AtomicU32::new(0),
        }
    }
}

static GPU_POWER_LIMITS: [PowerLimitSlot; HBM_INSTABILITY_SLOTS] =
    [const { PowerLimitSlot::empty() }; HBM_INSTABILITY_SLOTS];

fn power_limit_slot(gpu_id: u32, allocate: bool) -> Option<&'static PowerLimitSlot> {
    if gpu_id == 0 {
        return None;
    }
    for slot in &GPU_POWER_LIMITS {
        let cur = slot.gpu_id.load(Ordering::Acquire);
        if cur == gpu_id {
            return Some(slot);
        }
        if cur == 0 && allocate {
            if slot
                .gpu_id
                .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
                || slot.gpu_id.load(Ordering::Acquire) == gpu_id
            {
                return Some(slot);
            }
        }
    }
    None
}

#[inline]
pub(crate) fn set_gpu_power_limit_mw(gpu_id: u32, limit_mw: u32) {
    if let Some(slot) = power_limit_slot(gpu_id, true) {
        slot.limit_mw.store(limit_mw, Ordering::Release);
    }
}

#[inline]
pub(crate) fn gpu_power_limit_mw(gpu_id: u32) -> u32 {
    power_limit_slot(gpu_id, false)
        .map(|slot| slot.limit_mw.load(Ordering::Acquire))
        .unwrap_or(0)
}

/// `error_notifier`. Returns the number of channels notified.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock`. `ch_out` and `tsg_out` are optional writable pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_rmapi_rc_recover_fault(
    gpu_id: u32,
    inst_ptr: u64,
    xid_code: u32,
    ch_out: *mut u32,
    tsg_out: *mut u32,
    diag_out: *mut u32,
) -> u32 {
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, inst_ptr, xid_code, ch_out, tsg_out, diag_out);
        0
    }
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() || inst_ptr == 0 {
            return 0;
        }
        let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) else {
            return 0;
        };
        let node = &mut *ptr;
        if let Some(gpu) = node.gpus.facts_mut(gpu_id) {
            gpu.props.last_mmu_fault_valid = true;
            // `_nv040797rm`: valid(bit 31) | client_type=GPC(bit 20) | access_type=WRITE(2<<16)
            // | replayable(bit 7) | fault_type=PDE(0).
            gpu.props.last_mmu_fault_info = 0x8012_0080;
        }
        let mut os = KernelOs;
        // Signal adaptive HBM2 stability backoff on this GPU only on any live RC / ECC poison fault.
        signal_hbm_instability(gpu_id);
        // Classify ECC poison faults (Xid 94 contained vs Xid 95 uncontained) via EccPoisonController.
        if xid_code == 94 || xid_code == 95 {
            static mut POISON_CTRL: nv_rs_core::gpu::ecc_poison::EccPoisonController =
                nv_rs_core::gpu::ecc_poison::EccPoisonController::new(true);
            let source = if xid_code == 95 {
                nv_rs_core::gpu::ecc_poison::PoisonSource::NvlinkTlcRx
            } else {
                nv_rs_core::gpu::ecc_poison::PoisonSource::FbDram
            };
            let _ = (&mut *ptr::addr_of_mut!(POISON_CTRL)).handle_poison_event(
                source,
                Some((inst_ptr >> 12) as u32),
                inst_ptr,
            );
        }
        // First clear PGRAPH SM HWW exceptions so FECS can preempt the faulting TSG cleanly.
        eng.rc_clear_pgraph_exceptions();
        let res = node.classes.channels.rc_recover_by_instance(
            eng, &mut os, gpu_id, inst_ptr, xid_code,
            1, // NV2080_ENGINE_TYPE_GRAPHICS (`_nv030672rm(1) == 1`)
        );
        let rl = res.map_or(0, |(_, _, r, _)| r);
        let (gr_st, fecs_ctx, eng_st) = eng.rc_clear_engine_faults(rl);
        if !diag_out.is_null() {
            ptr::write(diag_out, gr_st);
            ptr::write(diag_out.add(1), fecs_ctx);
            ptr::write(diag_out.add(2), eng_st);
        }
        if let Some((chid, tsg_id, _rl, notified)) = res {
            static mut RC_WD: nv_rs_core::gpu::rc_watchdog::RcWatchdog =
                nv_rs_core::gpu::rc_watchdog::RcWatchdog::new();
            let _ = (&mut *ptr::addr_of_mut!(RC_WD)).poll_channel(0, chid, xid_code, false);
            if !ch_out.is_null() {
                ptr::write(ch_out, chid);
            }
            if !tsg_out.is_null() {
                ptr::write(tsg_out, tsg_id);
            }
            notified
        } else {
            0
        }
    }
}

/// PCI facts of a GPU this driver has bound, as the PCI probe saw them.
#[repr(C)]
pub struct RmapiGpu {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub reserved: u8,
    pub vendor: u16,
    pub device: u16,
    pub irq: u32,
    pub bar0: u64,
    pub bar0_size: u64,
    pub bar1: u64,
    pub bar1_size: u64,
    pub bar2: u64,
    pub bar2_size: u64,
    pub subsystem_vendor: u16,
    pub subsystem: u16,
    pub revision: u8,
    /// PMC_BOOT_0 as the PCI probe read it.
    pub boot0: u32,
}

/// One buffer the C side writes to user memory after `nv_rs_rmapi_execute`.
#[repr(C)]
pub struct RmapiWrite {
    pub address: u64,
    pub data: *const u8,
    pub length: usize,
}

fn valid(node: *mut Node) -> bool {
    !node.is_null() && (node as usize).is_multiple_of(mem::align_of::<Node>())
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_state_size() -> usize {
    mem::size_of::<Node>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_state_align() -> usize {
    mem::align_of::<Node>()
}

/// # Safety
/// `node` is exclusive writable storage of `nv_rs_rmapi_state_size()` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_init(node: *mut Node) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        // Byte copy of the constant initial value: no large temporary, no memcpy call.
        let source = ptr::addr_of!(EMPTY).cast::<mem::MaybeUninit<u8>>();
        let target = node.cast::<mem::MaybeUninit<u8>>();
        for index in 0..mem::size_of::<Node>() {
            ptr::write_volatile(target.add(index), ptr::read_volatile(source.add(index)));
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            RMAPI_NODE_PTR = node;
        }
        0
    }
}

/// Gives the GPU the lowest minor number no listed GPU has and returns it.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex; `gpu` is readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_add(node: *mut Node, gpu: *const RmapiGpu) -> i32 {
    unsafe {
        if !valid(node) || gpu.is_null() {
            return EINVAL;
        }
        let (node, gpu) = (&mut *node, &*gpu);
        if gpu.slot > 31 || gpu.function > 7 || gpu.irq > u32::from(u16::MAX) {
            return EINVAL;
        }
        let mut minor = 0u32;
        while (0..node.gpus.len())
            .filter_map(|index| node.gpus.card(index))
            .any(|card| card.info.minor_number == minor)
        {
            minor += 1;
        }
        let card = CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: gpu.domain,
                bus: gpu.bus,
                slot: gpu.slot,
                function: gpu.function,
                vendor_id: gpu.vendor,
                device_id: gpu.device,
            },
            // gpuGenerate32BitId: the function number is not part of the id.
            gpu_id: (gpu.domain & 0xffff) << 16 | u32::from(gpu.bus) << 8 | u32::from(gpu.slot),
            interrupt_line: gpu.irq as u16,
            reg_address: gpu.bar0,
            reg_size: gpu.bar0_size,
            fb_address: gpu.bar1,
            fb_size: gpu.bar1_size,
            minor_number: minor,
            dev_name: [0; 10],
        };
        match node.gpus.add(Gpu {
            card,
            extra: 0,
            excluded: false,
            // Attached while the GPU's device node is open (`GpuTable::open`).
            attached: None,
            facts: Some({
                let mut facts = GpuFacts::new(
                    gpu.boot0,
                    u32::from(gpu.device) << 16 | u32::from(gpu.vendor),
                    u32::from(gpu.subsystem) << 16 | u32::from(gpu.subsystem_vendor),
                    gpu.revision,
                );
                facts.bars = Some(PciBars {
                    bar0: gpu.bar0,
                    bar0_size: gpu.bar0_size,
                    bar1: gpu.bar1,
                    bar1_size: gpu.bar1_size,
                    bar2: gpu.bar2,
                    bar2_size: gpu.bar2_size,
                });
                facts
            }),
            opens: 0,
        }) {
            Ok(_) => minor as i32,
            Err(error) => error,
        }
    }
}

/// # Safety
/// As for `nv_rs_rmapi_gpu_add`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_remove(
    node: *mut Node,
    domain: u32,
    bus: u8,
    slot: u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let gpu_id = (domain & 0xffff) << 16 | u32::from(bus) << 8 | u32::from(slot);
        // a GA10x GPU's GSP-RM ends while the PCI lease (BAR0, DMA) still exists
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::ga10x::end(gpu_id);
            crate::gsp_route::forget_gpu(gpu_id);
        }
        // Devices bound to the GPU go first, whoever owns them.
        #[cfg(not(nv_rs_edu_guest))]
        (&mut *node).detach_full(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            gpu_id,
        );
        #[cfg(nv_rs_edu_guest)]
        (&mut *node).detach_with(&mut KernelOs, gpu_id);
        match (&mut *node).gpus.remove(gpu_id) {
            Ok(()) => 0,
            Err(error) => error,
        }
    }
}

/// Minor number of a listed GPU, or a negative errno.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_add`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_minor(
    node: *mut Node,
    domain: u32,
    bus: u8,
    slot: u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let gpu_id = (domain & 0xffff) << 16 | u32::from(bus) << 8 | u32::from(slot);
        (&*node)
            .gpus
            .minor_of(gpu_id)
            .map_or(-2, |minor| minor as i32)
    }
}

unsafe fn block<'a>(data: *mut u8, length: usize) -> &'a mut [u8] {
    unsafe {
        if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(data, length)
        }
    }
}

/// Returns 1 when the request is complete (`*result` is the ioctl result, the escape block
/// is to be copied back), 0 when `*length` bytes at user address `*address` are to be
/// copied in before `nv_rs_rmapi_execute`, or a negative errno for invalid arguments.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex; `top` holds `top_length`
/// copied bytes; the three out pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_prepare(
    node: *mut Node,
    owner: u64,
    admin: bool,
    control_node: bool,
    gpu_access: u32,
    escape: u32,
    top: *mut u8,
    top_length: usize,
    address: *mut u64,
    length: *mut usize,
    result: *mut i32,
) -> i32 {
    unsafe {
        if !valid(node)
            || (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || address.is_null()
            || length.is_null()
            || result.is_null()
        {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let caller_pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let caller_pid = 0u32;
        let call = Call {
            caller: Caller {
                owner,
                pid: caller_pid,
                admin,
                gpu_access,
                pinned: false,
            },
            escape,
            control_node,
        };
        match (&*node).prepare(&call, block(top, top_length)) {
            Step::Finish(value) => {
                ptr::write(result, value);
                1
            }
            Step::Copy { address: user, len } => {
                ptr::write(address, user);
                ptr::write(length, len);
                0
            }
        }
    }
}

/// Returns 1 and fills `(input, output, length)` when the control carries a nested buffer.
///
/// # Safety
/// `top` and `params` are readable for their lengths; output pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_nested_plan(
    top: *const u8,
    top_length: usize,
    params: *const u8,
    params_length: usize,
    input: *mut u64,
    output: *mut u64,
    length: *mut usize,
) -> i32 {
    unsafe {
        if (top.is_null() && top_length != 0)
            || (params.is_null() && params_length != 0)
            || input.is_null()
            || output.is_null()
            || length.is_null()
        {
            return EINVAL;
        }
        let top_slice = if top_length == 0 {
            &[]
        } else {
            slice::from_raw_parts(top, top_length)
        };
        let params_slice = if params_length == 0 {
            &[]
        } else {
            slice::from_raw_parts(params, params_length)
        };
        match Node::nested_plan(top_slice, params_slice) {
            Some(plan) => {
                ptr::write(input, plan.input);
                ptr::write(output, plan.output);
                ptr::write(length, plan.len);
                1
            }
            None => 0,
        }
    }
}

/// Executes a kernel-mode `rm_kernel_rmapi_op` command from `nvidia-modeset.ko`
/// against the live `ControlNode` (caller holds `nv_rs_rmapi_lock`).
///
/// `ops_cmd` layout (`nv-kernel.o_binary` `rm_kernel_rmapi_op`):
/// - `+0x00`: `u32` NVOS opcode (`0x00`=NVOS00/RM_FREE, `0x15`=NVOS21/RM_ALLOC,
///   `0x36`=NVOS54/RM_CONTROL, `0x37`=NVOS55/RM_DUP_OBJECT)
/// - `+0x08`: `NVOSxx_PARAMETERS` struct (with kernel virtual pointers for nested params)
#[inline(never)]
pub(crate) unsafe fn execute_kernel_rmapi_op(ops_cmd: *mut core::ffi::c_void) {
    unsafe {
        if ops_cmd.is_null() {
            return;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let node = RMAPI_NODE_PTR;
        #[cfg(nv_rs_edu_guest)]
        let node: *mut Node = ptr::null_mut();
        if !valid(node) {
            return;
        }
        let op = *(ops_cmd as *const u32);
        let (escape, top_len) = match op {
            0x00 => (0x29u32, 0x10usize), // NVOS00 -> NV_ESC_RM_FREE
            0x15 => (0x2bu32, 0x20usize), // NVOS21 -> NV_ESC_RM_ALLOC
            0x36 => (0x2au32, 0x20usize), // NVOS54 -> NV_ESC_RM_CONTROL
            0x37 => (0x34u32, 0x1cusize), // NVOS55 -> NV_ESC_RM_DUP_OBJECT
            _ => return,
        };
        let top = slice::from_raw_parts_mut((ops_cmd as *mut u8).add(8), top_len);
        let call = Call {
            caller: Caller {
                owner: 0x4d4f_4445_5345_5400, // "MODESET\0"
                pid: 0,
                admin: true,
                gpu_access: u32::MAX,
                pinned: false,
            },
            escape,
            control_node: true,
        };
        let (params_ptr, params_len) = match (&mut *node).prepare(&call, top) {
            Step::Finish(_) => return,
            Step::Copy { address, len } => (address as *mut u8, len),
        };
        let params = if !params_ptr.is_null() && params_len != 0 {
            slice::from_raw_parts_mut(params_ptr, params_len)
        } else {
            &mut []
        };
        let nested = match Node::nested_plan(top, params) {
            Some(plan) if plan.input != 0 && plan.len != 0 => {
                slice::from_raw_parts_mut(plan.input as *mut u8, plan.len)
            }
            _ => &mut [],
        };
        let mut pending = UserWrites::default();
        #[cfg(not(nv_rs_edu_guest))]
        let _ = (&mut *node).execute_full(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            &call,
            top,
            params,
            nested,
            &mut pending,
        );
        #[cfg(nv_rs_edu_guest)]
        let _ = (&mut *node).execute_full(
            &mut KernelOs,
            &mut nv_rs_core::rmapi::channel::NoEngine,
            &call,
            top,
            params,
            nested,
            &mut pending,
        );
        for write in &pending.writes[..pending.count] {
            let dst = write.address as *mut u8;
            let src = write.text.as_ptr();
            let len = write.text.len();
            if !dst.is_null() && len != 0 && (dst as usize) != (src as usize) {
                let mut i = 0;
                while i < len {
                    ptr::write_volatile(dst.add(i), *src.add(i));
                    i += 1;
                }
            }
        }
    }
}

/// Runs the escape and returns the ioctl result. `writes` receives up to three buffers to
/// copy to user memory and `write_count` their number.
///
/// # Safety
/// As for `nv_rs_rmapi_prepare`; `params` holds the `params_length` bytes that call asked
/// for; `nested` holds `nested_length` bytes when `nv_rs_rmapi_nested_plan` returned 1;
/// `writes` has room for three entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_execute(
    node: *mut Node,
    owner: u64,
    admin: bool,
    control_node: bool,
    gpu_access: u32,
    escape: u32,
    top: *mut u8,
    top_length: usize,
    params: *mut u8,
    params_length: usize,
    nested: *mut u8,
    nested_length: usize,
    writes: *mut RmapiWrite,
    write_count: *mut u32,
) -> i32 {
    unsafe {
        if !valid(node)
            || (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || (params.is_null() && params_length != 0)
            || (nested.is_null() && nested_length != 0)
            || writes.is_null()
            || write_count.is_null()
        {
            return EINVAL;
        }
        ptr::write(write_count, 0);
        let top = block(top, top_length);
        if escape == ESC_CHECK_VERSION_STR {
            // rm_perform_version_check; nv.c accepts it on the control node only.
            return if control_node {
                protocol::version_check(top)
            } else {
                EINVAL
            };
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let params_slice = block(params, params_length);
            // GA10x GPUs run by GSP-RM are routed per GPU (gsp_route.rs)
            if crate::ga10x::any_active() {
                if let Some(v) = crate::gsp_route::pre(
                    &mut *node,
                    owner,
                    escape,
                    top,
                    params_slice,
                    block(nested, nested_length),
                ) {
                    return v;
                }
            }
            // Turing–Blackwell live GSP-RM RPC forwarding (`ALLOC`/`CONTROL`/`FREE`/`DUP_OBJECT`/`MAP_MEMORY_DMA`),
            // routed strictly per-GPU so mixed Pre-GSP (GV100) + GSP-RM (Turing–Blackwell) hosts
            // never misroute Pre-GSP escapes into a GSP-RM session (#127).
            if crate::gsp_bringup::any_active_session()
                && matches!(escape, 0x29 | 0x2a | 0x2b | 0x34 | 0x57)
            {
                if let Some(target_gpu) = (&*node).escape_target_gpu_id(escape, top, params_slice) {
                    if crate::gsp_bringup::has_session_for(target_gpu)
                        && crate::gsp_bringup::forward_escape(target_gpu, escape, top, params_slice)
                            .is_some()
                    {
                        return 0;
                    }
                }
            }
            if escape == 0x2a && top.len() >= 32 {
                let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                if cmd == 0x2080_1702 {
                    (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).service_all_interrupts();
                } else if let Some(st) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
                    .handle_pmu_mig_control(0, cmd, params_slice)
                {
                    let b = st.0.to_le_bytes();
                    top[28] = b[0];
                    top[29] = b[1];
                    top[30] = b[2];
                    top[31] = b[3];
                    return 0;
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        let caller_pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let caller_pid = 0u32;
        let call = Call {
            caller: Caller {
                owner,
                pid: caller_pid,
                admin,
                gpu_access,
                pinned: false,
            },
            escape,
            control_node,
        };
        let mut pending = UserWrites::default();
        #[cfg(not(nv_rs_edu_guest))]
        let value = (&mut *node).execute_full(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            &call,
            top,
            block(params, params_length),
            block(nested, nested_length),
            &mut pending,
        );
        #[cfg(not(nv_rs_edu_guest))]
        if crate::ga10x::any_active() {
            crate::gsp_route::post(
                &mut *node,
                escape,
                top,
                block(params, params_length),
                owner,
                value,
            );
            // Sync live PMGR power limit (`0x2080e61e` `nvidia-smi -pl`) into per-GPU governor (#136).
            if value == 0 && escape == 0x2a && top.len() >= 32 {
                let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                let st = u32::from_le_bytes([top[28], top[29], top[30], top[31]]);
                if cmd == 0x2080_e61e && st == 0 {
                    if let Some(gid) =
                        (&*node).escape_target_gpu_id(escape, top, block(params, params_length))
                    {
                        if let Some(f) = (&mut *node).gpus.facts_mut(gid) {
                            set_gpu_power_limit_mw(gid, f.power_limit_mw);
                        }
                    }
                }
            }
        }
        #[cfg(nv_rs_edu_guest)]
        let value = (&mut *node).execute_full(
            &mut KernelOs,
            &mut nv_rs_core::rmapi::channel::NoEngine,
            &call,
            top,
            block(params, params_length),
            block(nested, nested_length),
            &mut pending,
        );
        for (index, write) in pending.writes[..pending.count].iter().enumerate() {
            let (data, length) = if write.text.as_ptr()
                == nv_rs_core::rmapi::client::DRIVER_VERSION_Z.as_ptr()
                && DRIVER_VERSION_Z_LEN != 0
            {
                (
                    ptr::addr_of!(DRIVER_VERSION_Z_BUF).cast::<u8>(),
                    DRIVER_VERSION_Z_LEN + 1,
                )
            } else {
                (write.text.as_ptr(), write.text.len())
            };
            ptr::write(
                writes.add(index),
                RmapiWrite {
                    address: write.address,
                    data,
                    length,
                },
            );
        }
        ptr::write(write_count, pending.count as u32);
        value
    }
}

/// A parameter or string copy faulted; see `ControlNode::copy_fault`.
///
/// # Safety
/// `top` holds `top_length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_copy_fault(
    escape: u32,
    top: *mut u8,
    top_length: usize,
    output: bool,
) -> i32 {
    unsafe {
        if top.is_null() || top_length > TOP_MAX {
            return EINVAL;
        }
        Node::copy_fault(escape, block(top, top_length), output)
    }
}

/// The file identified by `owner` was released: its clients are freed.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_close(node: *mut Node, owner: u64) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        if owner == CLOSE_SHUTDOWN_OWNER {
            #[cfg(not(nv_rs_edu_guest))]
            {
                crate::ga10x::end_all();
                crate::gsp_bringup::teardown_all_gsp_sessions();
                (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).clear_and_free();
                RMAPI_NODE_PTR = ptr::null_mut();
            }
            ptr::drop_in_place(node);
            return 0;
        }
        #[cfg(not(nv_rs_edu_guest))]
        crate::gsp_route::close(owner);
        #[cfg(not(nv_rs_edu_guest))]
        {
            (&mut *node).close_full(&mut KernelOs, &mut *ptr::addr_of_mut!(LIVE_ENGINES), owner)
                as i32
        }
        #[cfg(nv_rs_edu_guest)]
        {
            (&mut *node).close_with(&mut KernelOs, owner) as i32
        }
    }
}

/// A file of the device node `minor` was opened; the first one attaches the GPU.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_open(node: *mut Node, minor: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        match (&mut *node).gpu_open(minor) {
            Ok(()) => 0,
            Err(error) => error,
        }
    }
}

/// Number of BAR0 registers the first open of a GV100's device node reads
/// (`node::ATTACH_REGISTERS`: the Jtag word 0x1373a0 and the display fuse word 0x21c04 of
/// the original's attach-time presence check of the display engines, then the eleven
/// PCE-LCE words 0x104040..0x104060, 0x104034 and 0x104038 the copy-engine class update of
/// the original's KernelCE StateLoad reads). All are read, none is written.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_attach_register_count() -> u32 {
    ATTACH_REGISTERS.len() as u32
}
/// BAR0 offset of attach register `index`, or `u32::MAX`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_attach_register(index: u32) -> u32 {
    ATTACH_REGISTERS
        .get(index as usize)
        .copied()
        .unwrap_or(u32::MAX)
}

/// Whether the attach registers of the GPU behind `minor` are still to be read.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_needs_registers(node: *mut Node, minor: u32) -> bool {
    unsafe { valid(node) && (&mut *node).gpu_needs_attach_registers(minor) }
}

/// Hands over the `nv_rs_rmapi_attach_register_count()` values read from the GPU.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`; `values` holds `count` readable words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_attach_registers(
    node: *mut Node,
    minor: u32,
    values: *const u32,
    count: u32,
) -> i32 {
    unsafe {
        if !valid(node) || values.is_null() || count as usize != ATTACH_REGISTERS.len() {
            return EINVAL;
        }
        let mut words = [0u32; ATTACH_REGISTERS.len()];
        for (index, word) in words.iter_mut().enumerate() {
            *word = values.add(index).read();
        }
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn nv_rs_disable_ecc() -> bool;
            }
            if nv_rs_disable_ecc() {
                // Dynamic zero-reboot ECC disable: clear the ECC-enabled status bit
                // without flashing InfoROM so RMAPI / NVML reports ECC off.
                words[22] &= !1;
            }
        }
        match (&mut *node).gpu_attach_registers(minor, &words) {
            Ok(()) => {
                // If display is not fused off (NV_FUSE_STATUS_OPT_DISPLAY 0x21c04 bit 0 == 0),
                // configure live NVDisplay heads in modeset_ffi for Titan V / Quadro GV100 / desktop GPUs.
                if (words[1] & 1) == 0 {
                    #[cfg(all(not(test), not(nv_rs_edu_guest)))]
                    crate::modeset_ffi::configure_live_display(words[0], words[1]);
                }
                0
            }
            Err(error) => error,
        }
    }
}

/// PCI vendor and device id of the machine's first host bridge: the chipset inputs of the
/// host capabilities (0x801402).
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_host_bridge(
    node: *mut Node,
    vendor: u16,
    device: u16,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let chipset = &mut (&mut *node).gpus.props.chipset;
        chipset.bridge_vendor = vendor;
        chipset.bridge_device = device;
        0
    }
}

/// Sets the PCIe P2P override bitmask (`force_p2p` module param; default `0x11`,
/// `0x211` enables PCIe P2P Atomics).
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex or is in `nv_rs_rmapi_node_init`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_force_p2p(node: *mut Node, force_p2p: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        (&mut *node).gpus.force_p2p = force_p2p;
        0
    }
}

static mut DRIVER_VERSION_Z_BUF: [u8; 64] = [0; 64];
static mut DRIVER_VERSION_Z_LEN: usize = 0;

/// Sets an optional runtime override for the reported NVIDIA driver version string
/// (default `580.178.04`, e.g. `driver_version=580.196.07` on newer 580.x userspace).
///
/// # Safety
/// `ptr` must be valid for `len` bytes when `len != 0`. Called once during module init.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_driver_version(ptr: *const u8, len: usize) {
    unsafe {
        if ptr.is_null() || len == 0 {
            nv_rs_core::rmapi::client::set_driver_version_override(&[]);
            DRIVER_VERSION_Z_LEN = 0;
            return;
        }
        let bytes = slice::from_raw_parts(ptr, len.min(63));
        nv_rs_core::rmapi::client::set_driver_version_override(bytes);
        let mut buf = [0u8; 64];
        let out_len = nv_rs_core::rmapi::client::copy_driver_version(&mut buf);
        let dst = ptr::addr_of_mut!(DRIVER_VERSION_Z_BUF).cast::<u8>();
        let mut i = 0usize;
        while i <= out_len {
            ptr::write_volatile(dst.add(i), buf[i]);
            i += 1;
        }
        DRIVER_VERSION_Z_LEN = out_len;
    }
}

/// Sets the GSP-RM wire protocol ABI version (`620` = 620.70.06 MCTP+NVDM default,
/// `580` = 580.178.04 legacy).
///
/// Returns `false` when `gsp_abi_ver` is neither `580` nor `620`; the active ABI is
/// then left unchanged, so an out-of-range `gsp_abi` module parameter keeps the
/// default framing instead of silently selecting the 620 wire protocol.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_set_gsp_abi(gsp_abi_ver: u32) -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        match nv_rs_core::gpu::gsp_rpc::GspAbiVersion::from_module_param(gsp_abi_ver) {
            Some(abi) => {
                crate::gsp_bringup::set_gsp_abi(abi);
                true
            }
            None => false,
        }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gsp_abi_ver;
        true
    }
}

/// A file of the device node `minor` was released; with the last one the GPU is detached
/// and the devices bound to it are freed. Returns the number of devices freed.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_release(node: *mut Node, minor: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let freed = (&mut *node).gpu_release_full(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            minor,
        ) as i32;
        #[cfg(nv_rs_edu_guest)]
        let freed = (&mut *node).gpu_release_with(&mut KernelOs, minor) as i32;
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(gpu_id) = (&*node).gpus.gpu_id_of_minor(minor) {
            if freed > 0 && crate::gsp_bringup::has_active_session(gpu_id) {
                crate::gsp_bringup::teardown_gsp_rm(gpu_id);
            }
            // nvdriver's device trees of a GA10x GPU went: their GSP-RM mirrors go too
            if freed > 0 {
                crate::gsp_route::sync_gpu(&mut *node, gpu_id);
            }
        }
        freed
    }
}

/// The NV status of `NV_ESC_REGISTER_FD` for a calling file and the file its descriptor
/// names (`target_control`: it is a control file of this driver).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_register_fd(
    caller_registered: bool,
    target_control: bool,
    target_registered: bool,
    same_file: bool,
) -> u32 {
    let caller = FileRole {
        registered: caller_registered,
        referenced: false,
    };
    let target = FileRole {
        registered: target_registered,
        referenced: false,
    };
    node::register_fd(&caller, target_control.then_some(&target), same_file).0
}
