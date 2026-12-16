//! GA10x kernel-side RM objects: what NVIDIA's kernel side does itself for channel groups, context shares,
//! channels, GR objects and VA spaces on a GPU run by GSP-RM (open-gpu-kernel-modules 580.178.04:
//! `kernel_channel_group_api.c`, `kernel_channel_group_gv100.c`, `kernel_ctxshare.c`, `kernel_channel.c`,
//! `kernel_graphics_object.c`, `kernel_graphics_context.c`, `vaspace_api.c`, `subdevice_ctrl_timer_kernel.c`), checked
//! call by call against NVIDIA's open 580.178.04 modules running the same CUDA programs on an RTX 3090. GSP-RM gets
//! the objects; the kernel side gives them their memory (instance blocks, method buffers, GR context buffers, page
//! directories) and answers the controls that are its own.
//!
//! All entry points run under the RM API node's lock.
use core::ffi::c_void;

use crate::dma::LinuxDma;
use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, DmaBuf, EBUSY, EINVAL, ENOMEM, ENOSPC};
use crate::kernel_vec::KernelVec;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gsp_xid::ChannelProcess;
use nv_rs_core::uvm::channel_stop::{self, ChannelStop};

unsafe extern "C" {
    fn nv_rs_rmapi_os_kernel_write(
        gpu_id: u32,
        token: u64,
        offset: u64,
        bytes: *const u8,
        length: usize,
    ) -> u32;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_os_capable_admin() -> bool;
    pub(crate) fn nv_rs_os_tgid() -> u32;
    fn nv_rs_current_comm(out: *mut u8, len: usize);
    fn nv_rs_os_cpu_clock(which: u32) -> u64;
}

const CHIDS: usize = 2048;
const MAX_CHAN: usize = CHIDS;
// gpu_nice can track every channel and channel group of one GPU, so none of them is left without a policy.
// A CUDA context takes 16 channels in 3 groups, so 256 groups are enough for 85 contexts.
const MAX_TSG: usize = nv_rs_core::gpu_nice::MAX_TRACKED_TSGS;
const _: () = assert!(MAX_CHAN <= nv_rs_core::gpu_nice::MAX_TRACKED_CHANNELS);
const MAX_SHARE: usize = 1024;
const MAX_VAS: usize = 256;
const CHID_MIN: usize = 8;
const TSG_IDS: usize = 512;
/// Counting hash buckets tracking channel-referenced memory handles (`userd_mem` / `err_mem`)
/// so `channel_using_memory` rejects the 99.9% unattached allocations in O(1).
const CHAN_MEM_BUCKETS: usize = 1024;

#[inline]
fn chan_mem_bucket(client: u32, memory: u32) -> usize {
    let h = client.wrapping_mul(0x9e37_79b1) ^ memory.wrapping_mul(0x85eb_ca77);
    ((h ^ (h >> 11)) as usize) & (CHAN_MEM_BUCKETS - 1)
}

const ST_INSERT_DUPLICATE_NAME: u32 = nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0;
const ST_NO_MEMORY: u32 = 0x51;
const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const ST_INSUFFICIENT_PERMISSIONS: u32 = 0x1b;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;
pub(crate) const ST_OBJECT_NOT_FOUND: u32 = 0x57;
const ST_OUT_OF_RANGE: u32 = 0x5b;

/// Reserved high-VA region inside the 40-bit GR VA range (`960 GiB .. 1020 GiB`) for
/// kernel-mapped GR context buffers (global buffers at `KERNEL_CTX_VA_START`, per-TSG buffers
/// indexed by TSG slot at `KERNEL_CTX_TSG_VA_BASE`). Must stay within 40 bits because GR
/// context-buffer registers truncate VAs to 40 bits, and stops below `0xff_0000_0000` so
/// userspace (`libnvidia-eglcore.so`) can still reserve the top-of-40-bit guard page at
/// `0x0000_00ff_ffff_0000`.
pub(crate) const KERNEL_CTX_VA_START: u64 = 0x0000_00f0_0000_0000;
pub(crate) const KERNEL_CTX_TSG_VA_BASE: u64 = 0x0000_00f1_0000_0000;
pub(crate) const KERNEL_CTX_VA_END: u64 = 0x0000_00fe_ffff_ffff;

#[derive(Clone, Copy)]
struct Tsg {
    client: u32,
    handle: u32,
    /// True for kernel-synthesized implicit TSGs created for standalone channels;
    /// excluded from explicit handle lookups so client TSG handles can never collide.
    implicit: bool,
    /// Caller admin privilege (`CAP_SYS_ADMIN`) recorded at TSG creation; channels joining
    /// this TSG must match so GR context promotion maps the right access map for all members.
    privileged: bool,
    engine: u32,
    vas: u32,
    mthd_size: u32,
    mthd: [u64; 2],
    ctx_promoted: bool,
    ctx: [u64; 3],
    ctx_size: [u64; 3],
    /// Kernel-managed VA space root and GPU VAs where per-TSG `ctx[0..3]` were mapped (0 = unmapped).
    ctx_map_root: u64,
    ctx_map_va: [u64; 3],
    ctx_map_len: [u64; 3],
    /// The 64 subcontext ids in use.
    subctx: u64,
}

#[derive(Clone, Copy)]
struct Chan {
    client: u32,
    handle: u32,
    /// RM parent handle (`tsg` for TSG channels, `device` for standalone channels).
    parent: u32,
    /// Parent TSG handle (`0xa06c`), or `0` for standalone Device-parented channels
    /// (used by NVENC/NVDEC/NVJPG/OFA and non-TSG Vulkan/CUDA clients).
    tsg: u32,
    /// Non-zero (`slot + 1`) when a standalone Device-parented GR channel created a local TSG tracking slot.
    internal_tsg_slot: u16,
    /// `NV2080_ENGINE_TYPE_*` for this channel (standalone or TSG).
    engine: u32,
    /// Bound `FERMI_VASPACE_A` handle (from `hContextShare`, `hVASpace`, parent TSG, or `DEV_DEFAULT_VAS`).
    vas: u32,
    chid: u32,
    inst: u64,
    /// Kernel-owned method buffer for standalone Device-parented channels (`0` when TSG-owned).
    own_mthd: u64,
    own_mthd_size: u32,
    /// Kernel-allocated Falcon engine context buffer for NVDEC/NVENC/NVJPG/OFA (`kflcnAllocContext`).
    flcn_ctx_pa: u64,
    flcn_ctx_va: u64,
    flcn_ctx_size: u64,
    /// The error notifier's system-memory allocation (nvdriver's OS token), 0 = none.
    err: u64,
    /// Byte offset inside the error notifier allocation (non-zero when bound via `NV01_CONTEXT_DMA`).
    err_off: u64,
    /// True when the error notifier resides in VRAM (`err_pa` is FB physical offset).
    err_vram: bool,
    err_pa: u64,
    err_size: u64,
    /// Notifier index for `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN` (default 1,
    /// updated by `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX`).
    notif_index: u32,
    /// The client's memory objects GSP-RM has the addresses of: USERD (`hUserdMemory[0]`) and the error notifier
    /// (`hObjectError` backing memory, 0 = none). The channel goes before either of them (`channel_using_memory`).
    userd_pa: u64,
    userd_mem: u32,
    err_mem: u32,
    /// Original `NV01_CONTEXT_DMA` (`0x0002`) handle and monotonic `gpu::Table` entry identity
    /// from `hObjectError`, or `0` if none / direct memory.
    err_ctxdma: u32,
    err_ctxdma_id: u64,
    /// Monotonic channel insertion sequence (`>= 1`, `0` when free) preserving stock
    /// `kfifoChannelListAppend` TSG membership order even when freed slots are reused.
    alloc_seq: u64,
    /// True when allocated with `NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE` (root/kernel).
    privileged: bool,
    /// The `ProcessID` the channel was allocated with (`KernelChannel::ProcessID`) and that process's name then: the
    /// process its Xid lines name.
    process: ChannelProcess,
    /// True once the host mirror was dropped after an unconfirmed GSP-RM free: firmware-owned
    /// backing memory stays retained until `client_free`/`release_all`, while the entry is no
    /// longer eligible for host-side control lookup or TSG error-notifier fan-out.
    host_retired: bool,
}

#[derive(Clone, Copy)]
struct Share {
    client: u32,
    handle: u32,
    tsg: u32,
    vas: u32,
    id: u32,
}

#[derive(Clone, Copy)]
struct Vas {
    client: u32,
    /// Parent handle used when GSP-RM allocated `gsp_handle` (e.g. `Device` handle), so
    /// [`reconcile_retained_vas`] can target the exact `(client, parent, gsp_handle)` key.
    parent: u32,
    handle: u32,
    /// GSP-RM `FERMI_VASPACE_A` handle (equals `handle` for explicit VA spaces, or an internal
    /// `0x5b00_0000 | slot` handle when backing a `Device`'s implicit default VA space).
    gsp_handle: u32,
    /// Set when `COPY_SERVER_RESERVED_PDES` was published to GSP-RM and its reply failed or timed
    /// out: the PD root must stay allocated until confirmed object/client free (or GPU stop) plus
    /// FB flush + TLB invalidate, and is excluded from all live handle lookups and `vas_dup`.
    retained: bool,
    root: u64,
    /// Monotonic RM VA-space identity (`SpaceEntry::space_id` or `Entry::default_space_id`,
    /// `0` for internal golden/untracked spaces), preventing stale pending cleanups from acting
    /// on a recycled root page owned by another client.
    space_id: u64,
}

impl Vas {
    #[inline]
    fn is_live(&self) -> bool {
        self.handle != 0 && self.root != 0 && !self.retained
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.handle == 0 && self.root == 0 && !self.retained
    }
}

/// The kernel-side object tables of one GA10x GPU. Valid all-zero.
pub(crate) struct Objects {
    tsg: [Tsg; MAX_TSG],
    /// One past the last occupied `tsg` slot.
    tsg_end: usize,
    chan: [Chan; MAX_CHAN],
    /// One past the last occupied `chan` slot. Hardware ChIDs are independent.
    chan_end: usize,
    /// Total active channel memory attachments (`userd_mem` + `err_mem`) and per-bucket counts.
    chan_mem_count: u32,
    chan_mem_buckets: [u16; CHAN_MEM_BUCKETS],
    share: [Share; MAX_SHARE],
    /// One past the last occupied `share` slot.
    share_end: usize,
    vas: [Vas; MAX_VAS],
    /// One past the last occupied `vas` slot.
    vas_end: usize,
    retired_vas: [(u64, u64); MAX_VAS],
    next_retired_vas: usize,
    /// Quarantined `(root, space_id)` VA spaces whose `vas_release` TLB invalidation failed:
    /// dynamically backed so every unretired root retains an owned recovery record until a
    /// subsequent flush + TLB invalidate confirms retirement and frees its page tables.
    unretired_vas: KernelVec<(u64, u64)>,
    /// Defensive fallback set only if kernel-heap growth fails when quarantining a root;
    /// forces global TLB invalidation on retry.
    unretired_vas_oom: bool,
    chids: [u64; CHIDS / 64],
    tsg_ids: [u64; TSG_IDS / 64],
    next_chan_seq: u64,
    /// Cached `NV2080_CTRL_CMD_GPU_GET_CONSTRUCTED_FALCON_INFO` (`engDesc`, `ctxBufferSize`).
    flcn_loaded: bool,
    flcn_count: usize,
    flcn_desc: [u32; 32],
    flcn_ctx_size: [u32; 32],
}

impl Objects {
    fn active_tsgs(&self) -> &[Tsg] {
        &self.tsg[..self.tsg_end]
    }

    fn note_tsg_used(&mut self, slot: usize) {
        self.tsg_end = self.tsg_end.max(slot + 1);
    }

    fn shrink_tsg_end(&mut self) {
        while self.tsg_end > 0 && self.tsg[self.tsg_end - 1].handle == 0 {
            self.tsg_end -= 1;
        }
    }

    fn active_channels(&self) -> &[Chan] {
        &self.chan[..self.chan_end]
    }

    fn note_chan_used(&mut self, slot: usize) {
        self.chan_end = self.chan_end.max(slot + 1);
    }

    fn shrink_chan_end(&mut self) {
        while self.chan_end > 0 && self.chan[self.chan_end - 1].handle == 0 {
            self.chan_end -= 1;
        }
    }

    fn active_shares(&self) -> &[Share] {
        &self.share[..self.share_end]
    }

    fn note_share_used(&mut self, slot: usize) {
        self.share_end = self.share_end.max(slot + 1);
    }

    fn shrink_share_end(&mut self) {
        while self.share_end > 0 && self.share[self.share_end - 1].handle == 0 {
            self.share_end -= 1;
        }
    }

    fn active_vas(&self) -> &[Vas] {
        &self.vas[..self.vas_end]
    }

    fn active_vas_mut(&mut self) -> &mut [Vas] {
        &mut self.vas[..self.vas_end]
    }

    fn note_vas_used(&mut self, slot: usize) {
        self.vas_end = self.vas_end.max(slot + 1);
    }

    fn shrink_vas_end(&mut self) {
        while self.vas_end > 0 && self.vas[self.vas_end - 1].is_empty() {
            self.vas_end -= 1;
        }
    }

    #[inline]
    fn chan_mem_add(&mut self, client: u32, memory: u32) {
        if memory == 0 {
            return;
        }
        let b = chan_mem_bucket(client, memory);
        self.chan_mem_buckets[b] = self.chan_mem_buckets[b].saturating_add(1);
        self.chan_mem_count = self.chan_mem_count.saturating_add(1);
    }

    #[inline]
    fn chan_mem_remove(&mut self, client: u32, memory: u32) {
        if memory == 0 {
            return;
        }
        let b = chan_mem_bucket(client, memory);
        self.chan_mem_buckets[b] = self.chan_mem_buckets[b].saturating_sub(1);
        self.chan_mem_count = self.chan_mem_count.saturating_sub(1);
    }

    #[inline]
    fn chan_mem_may_exist(&self, client: u32, memory: u32) -> bool {
        memory != 0
            && self.chan_mem_count != 0
            && self.chan_mem_buckets[chan_mem_bucket(client, memory)] != 0
    }

    fn find_channel_using_memory(&self, client: u32, memory: u32) -> Option<(u32, u32)> {
        if !self.chan_mem_may_exist(client, memory) {
            return None;
        }
        self.active_channels()
            .iter()
            .find(|c| {
                c.handle != 0
                    && c.client == client
                    && (c.userd_mem == memory || c.err_mem == memory)
            })
            .map(|c| (c.handle, c.parent))
    }

    /// Returns `true` if any live or retained `Vas` entry for `client` occupies `handle` either
    /// as its logical tracking handle or as its underlying GSP-RM firmware handle (`gsp_handle`).
    fn has_vas_entry(&self, client: u32, handle: u32) -> bool {
        self.active_vas().iter().any(|v| {
            !v.is_empty() && v.client == client && (v.handle == handle || v.gsp_handle == handle)
        })
    }

    fn free_vas_slot(&self) -> Option<usize> {
        self.vas.iter().position(Vas::is_empty)
    }

    fn tsg(&mut self, client: u32, handle: u32) -> Option<usize> {
        self.active_tsgs()
            .iter()
            .position(|t| !t.implicit && t.handle != 0 && t.client == client && t.handle == handle)
    }

    fn chan_tsg(&mut self, c: usize) -> Option<usize> {
        let ch = self.chan[c];
        if ch.internal_tsg_slot != 0 {
            let ts = (ch.internal_tsg_slot - 1) as usize;
            if ts < MAX_TSG && self.tsg[ts].handle != 0 && self.tsg[ts].client == ch.client {
                return Some(ts);
            }
            return None;
        }
        if ch.tsg != 0 {
            self.tsg(ch.client, ch.tsg)
        } else {
            None
        }
    }

    fn chan(&mut self, client: u32, handle: u32) -> Option<usize> {
        self.active_channels()
            .iter()
            .position(|c| c.handle != 0 && c.client == client && c.handle == handle)
    }

    fn live_chan(&self, client: u32, handle: u32) -> Option<usize> {
        self.active_channels().iter().position(|c| {
            c.handle != 0 && !c.host_retired && c.client == client && c.handle == handle
        })
    }

    pub(crate) fn channel_tsg(&self, client: u32, handle: u32) -> Option<u32> {
        self.active_channels()
            .iter()
            .find(|c| c.handle != 0 && c.client == client && c.handle == handle)
            .map(|c| c.tsg)
    }

    /// The process of the channel with `chid` (`kfifoChidMgrGetKernelChannel` -> `KernelChannel::ProcessID` and the
    /// name `RmClient::name` holds).
    pub(crate) fn chid_process(&self, chid: u32) -> Option<ChannelProcess> {
        self.chan
            .iter()
            .find(|c| c.handle != 0 && c.chid == chid)
            .map(|c| c.process)
    }

    pub(crate) fn chid_used(&self, i: usize) -> bool {
        i < CHIDS && self.chids[i / 64] >> (i % 64) & 1 != 0
    }

    pub(crate) fn chid_set(&mut self, i: usize, on: bool) {
        if i >= CHIDS {
            return;
        }
        if on {
            self.chids[i / 64] |= 1 << (i % 64);
        } else {
            self.chids[i / 64] &= !(1 << (i % 64));
        }
    }

    fn tsg_id_used(&self, i: u32) -> bool {
        let i = i as usize;
        i < TSG_IDS && self.tsg_ids[i / 64] >> (i % 64) & 1 != 0
    }

    #[allow(dead_code)]
    pub(crate) fn tsg_id_set(&mut self, i: u32, on: bool) {
        let i = i as usize;
        if i == 0 || i >= TSG_IDS {
            return;
        }
        if on {
            self.tsg_ids[i / 64] |= 1 << (i % 64);
        } else {
            self.tsg_ids[i / 64] &= !(1 << (i % 64));
        }
    }

    /// Lowest free TSG id from `GSP_RESERVED_TSGS` (TSG 0 is GSP-RM's).
    #[allow(dead_code)]
    pub(crate) fn free_tsg_id(&self) -> Option<u32> {
        (nv_rs_core::gpu::kchan::GSP_RESERVED_TSGS..TSG_IDS as u32)
            .find(|&id| !self.tsg_id_used(id))
    }

    fn free_chid(&self, from: usize) -> Option<usize> {
        (from..CHIDS).find(|&i| !self.chid_used(i))
    }

    pub(crate) fn alloc_internal_chid(&mut self) -> Option<u32> {
        let chid = self.free_chid(CHID_MIN)?;
        self.chid_set(chid, true);
        Some(chid as u32)
    }

    pub(crate) fn free_internal_chid(&mut self, chid: u32) {
        let idx = chid as usize;
        if idx < CHIDS {
            self.chid_set(idx, false);
        }
    }

    #[cfg(test)]
    pub(crate) fn test_seed_chan(&mut self, slot: usize, client: u32, parent: u32, handle: u32, chid: u32) {
        self.chan[slot].client = client;
        self.chan[slot].parent = parent;
        self.chan[slot].handle = handle;
        self.chan[slot].chid = chid;
        self.note_chan_used(slot);
    }

    #[cfg(test)]
    pub(crate) fn test_count_chan(&self, client: u32, handle: u32) -> usize {
        self.chan
            .iter()
            .filter(|c| c.handle == handle && c.client == client)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn test_count_share(&self, client: u32, handle: u32) -> usize {
        self.share
            .iter()
            .filter(|s| s.handle == handle && s.client == client)
            .count()
    }
}

// ---- system memory for GPU objects (method buffers, the FECS event buffer) ----

const POOL_CHUNK: u64 = 0x20_0000;
const POOL_CHUNKS: usize = 16;
const POOL_PAGES: usize = (POOL_CHUNK >> 12) as usize;

/// Coherent system memory handed to GSP-RM for objects: 2 MiB chunks (one DMA context, allocated as needed), 4 KiB
/// pages, first fit. Valid all-zero.
pub(crate) struct SysPool {
    pci: *mut c_void,
    dma: LinuxDma,
    open: bool,
    chunks: [DmaBuf; POOL_CHUNKS],
    map: [[u64; POOL_PAGES / 64]; POOL_CHUNKS],
}

static ZERO_PAGE: [u8; 4096] = [0; 4096];

impl SysPool {
    #[inline(never)]
    pub fn open(&mut self, pci: *mut c_void) -> Result<(), i32> {
        self.pci = pci;
        let dma = match unsafe { LinuxDma::from_owned_pci(pci, 47) } {
            Ok(d) => Ok(d),
            Err(e) if e.0 == ga10x_gsp::EBUSY => unsafe { LinuxDma::from_owned_pci(pci, 32) },
            Err(e) => Err(e),
        };
        self.dma = dma.map_err(|e| e.0)?;
        self.open = true;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn is_open(&self) -> bool {
        self.open
    }

    fn chunk_of(&self, addr: u64, bytes: u64) -> Option<(usize, u64)> {
        if !self.open || addr == 0 || bytes == 0 {
            return None;
        }
        let end = addr.checked_add(bytes)?;
        for c in 0..POOL_CHUNKS {
            if self.chunks[c].live {
                let base = self.chunks[c].addr();
                if addr >= base && end <= base + POOL_CHUNK {
                    return Some((c, addr - base));
                }
            }
        }
        None
    }

    /// Writes `src` into an allocation at device address `addr` inside the pool.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn write(&mut self, addr: u64, src: &[u8]) -> Result<(), i32> {
        let (c, off) = self.chunk_of(addr, src.len() as u64).ok_or(EINVAL)?;
        self.chunks[c].write(&mut self.dma, off, src)
    }

    /// Reads one 32-bit word at device address `addr` inside the pool.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn read_u32(&self, addr: u64) -> Option<u32> {
        let (c, off) = self.chunk_of(addr, 4)?;
        Some(self.chunks[c].rd32(&self.dma, off))
    }

    fn used(&self, c: usize, i: usize) -> bool {
        self.map[c][i / 64] >> (i % 64) & 1 != 0
    }

    fn mark(&mut self, c: usize, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            if on {
                self.map[c][i / 64] |= 1 << (i % 64);
            } else {
                self.map[c][i / 64] &= !(1 << (i % 64));
            }
        }
    }

    /// `bytes` (up to 2 MiB) of zeroed system memory; its device address.
    #[inline(never)]
    pub fn alloc(&mut self, bytes: u64) -> Result<u64, i32> {
        if !self.open || bytes == 0 || bytes > POOL_CHUNK {
            return Err(EINVAL);
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            if !self.chunks[c].live {
                self.chunks[c].alloc_into(&mut self.dma, POOL_CHUNK)?;
            }
            let mut i = 0usize;
            while i + n <= POOL_PAGES {
                match (i..i + n).find(|&k| self.used(c, k)) {
                    Some(k) => i = k + 1,
                    None => {
                        self.mark(c, i, n, true);
                        for p in i..i + n {
                            self.chunks[c].write(&mut self.dma, (p as u64) << 12, &ZERO_PAGE)?;
                        }
                        return Ok(self.chunks[c].addr() + ((i as u64) << 12));
                    }
                }
            }
        }
        Err(ENOMEM)
    }
    #[inline(never)]
    pub fn free(&mut self, addr: u64, bytes: u64) {
        if addr == 0 || bytes == 0 {
            return;
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            let (live, base) = (self.chunks[c].live, self.chunks[c].addr());
            if live && addr >= base && addr + bytes <= base + POOL_CHUNK {
                let start = ((addr - base) >> 12) as usize;
                self.mark(c, start, n, false);
                return;
            }
        }
        ga10x_gsp::error(
            self.pci,
            b"system memory free outside the pool (address, bytes)\0",
            addr,
            bytes,
            0,
            0,
        );
    }

    #[inline(never)]
    pub fn alloc_dma_buf(&mut self, buf: &mut DmaBuf, bytes: u64) -> Result<(), i32> {
        if !self.open || bytes == 0 {
            return Err(EINVAL);
        }
        let aligned = fw::align_up(bytes, 0x1000);
        buf.alloc_into(&mut self.dma, aligned)?;
        let mut off = 0u64;
        while off < aligned {
            if let Err(e) = buf.write(&mut self.dma, off, &ZERO_PAGE) {
                buf.free(&mut self.dma);
                return Err(e);
            }
            off += 0x1000;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn free_dma_buf(&mut self, buf: &mut DmaBuf) {
        if self.open && buf.live {
            buf.free(&mut self.dma);
        }
    }

    pub fn dma(&self) -> &LinuxDma {
        &self.dma
    }

    pub fn dma_mut(&mut self) -> &mut LinuxDma {
        &mut self.dma
    }

    pub fn abandon_pci(&mut self) -> bool {
        if !self.open {
            return true;
        }
        if self.dma.abandon_pci().is_ok() {
            self.open = false;
            true
        } else {
            false
        }
    }
    #[inline(never)]
    pub fn close(&mut self) -> bool {
        if !self.open {
            return true;
        }
        let (chunks, dma) = (&mut self.chunks, &mut self.dma);
        for c in chunks.iter_mut() {
            c.free(dma);
        }
        if self.dma.close_in_place().is_ok() {
            self.open = false;
        }
        !self.open
    }
}

// ---- VA spaces ----

/// `FERMI_VASPACE_A` the kernel side manages: page directories down to GSP-RM's reserved range, then
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` on the object. `(RM status, root)`.
#[inline(never)]
pub(crate) fn vas_kernel_side(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    space_id: u64,
) -> Result<(u32, u64), i32> {
    vas_kernel_side_staged(g, client, parent, object, space_id).map_err(|(e, _, _)| e)
}

/// Reconciles retained failed `Vas` entries under `(client, handle)` with GSP-RM before
/// allocating or duplicating a replacement under the same handle.
///
/// When `child_only` is true (device default-VA retries), only reconciles kernel-private child
/// entries (`v.gsp_handle != handle`) so a live `Device` handle is never passed to `rm_free`.
/// Returns `Err(EBUSY)` without releasing if GSP-RM does not confirm the old object is absent
/// (`Ok(0 | ST_OBJECT_NOT_FOUND)`), or if a live entry already owns `(client, handle)` when
/// `!child_only`.
#[inline(never)]
fn reconcile_retained_vas_inner(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    child_only: bool,
) -> Result<(), i32> {
    if handle == 0 {
        return Err(EINVAL);
    }
    while let Some(i) = g.objs.active_vas().iter().position(|v| {
        v.retained
            && v.client == client
            && if child_only {
                v.handle == handle && v.gsp_handle != handle
            } else {
                v.handle == handle || v.gsp_handle == handle
            }
    }) {
        let (parent, old_gsp) = (g.objs.vas[i].parent, g.objs.vas[i].gsp_handle);
        match g.rm_free(client, parent, old_gsp) {
            Ok(0 | ST_OBJECT_NOT_FOUND) => vas_release(g, i),
            _ => return Err(EBUSY),
        }
    }
    if !child_only && g.objs.has_vas_entry(client, handle) {
        return Err(EBUSY);
    }
    Ok(())
}

/// Marks any kernel-managed `Vas` entries for `(client, handle)` as retained/recoverable after an
/// unconfirmed teardown dropped the routing mirror, excluding them from live handle lookups while
/// preserving their PD roots and `space_id` until confirmed free + FB flush + TLB invalidate.
#[inline(never)]
pub(crate) fn mark_vas_retained(g: &mut Ga10xGpu, client: u32, handle: u32) {
    if handle == 0 {
        return;
    }
    for v in g.objs.active_vas_mut() {
        if !v.is_empty() && v.client == client && v.handle == handle {
            v.retained = true;
        }
    }
}

/// Reconciles any retained VA entry under `(client, handle)` before GSP-RM creates a new
/// firmware object of any class (`rm_alloc`, `rm_alloc_memory_contiguous`, `rm_dup_object`) under
/// that key, and rejects with `EBUSY` if `handle` is still occupied by any live or retained
/// entry's logical `handle` or firmware `gsp_handle`.
pub(crate) fn reconcile_retained_vas(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
) -> Result<(), i32> {
    reconcile_retained_vas_inner(g, client, handle, false)
}

/// Staged variant of [`vas_kernel_side`] returning `Err((errno, published, root))`.
///
/// When `COPY_SERVER_RESERVED_PDES` was published to GSP-RM before its reply failed or timed out
/// (`published == true`), the page-directory tree is **not** freed immediately: its `Vas` entry is
/// retained so GSP-RM cannot touch recycled PD pages, and freeing is deferred until GSP-RM
/// confirms freeing the VA space/client (or stops) and FB flush + TLB invalidate succeed.
#[inline(never)]
pub(crate) fn vas_kernel_side_staged(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    space_id: u64,
) -> Result<(u32, u64), (i32, bool, u64)> {
    if object == 0 {
        return Err((EINVAL, false, 0));
    }
    // Reject handle reuse while a live or retained-failed entry still owns `(client, object)` so
    // a retry can never publish a second root under the same key before the prior entry is
    // reconciled and retired.
    if g.objs.has_vas_entry(client, object) {
        return Err((EBUSY, false, 0));
    }
    let slot = g.objs.free_vas_slot().ok_or((ENOSPC, false, 0))?;
    // Pre-reserve enough quarantine slots for every live root (plus this new one) so
    // `vas_release` can always record an unretired root without risking OOM later.
    let mut live_roots = 0usize;
    for i in 0..g.objs.vas_end {
        let r = g.objs.vas[i].root;
        if g.objs.vas[i].handle != 0
            && r != 0
            && !g.objs.vas[..i].iter().any(|p| p.handle != 0 && p.root == r)
        {
            live_roots += 1;
        }
    }
    let free_unretired = g
        .objs
        .unretired_vas
        .iter()
        .filter(|&&(r, _)| r == 0)
        .count();
    let needed = (live_roots + 1).saturating_sub(free_unretired);
    if needed != 0 && !g.objs.unretired_vas.reserve(needed) {
        return Err((ENOMEM, false, 0));
    }
    let mut p = crate::ga10x_mem::params(0xb8).map_err(|e| (e, false, 0))?;
    let root = g
        .mem
        .vas_server_pdes(&mut p.get()[..0xb8])
        .map_err(|e| (e, false, 0))?;
    if let Err(e) = g.fb_flush() {
        free_space(g, root);
        return Err((e, false, 0));
    }
    let st = match g.rm_page_directory_control(client, object, 0x90f1_0106, &mut p.get()[..0xb8]) {
        Ok(st) => st,
        Err((e, false)) => {
            free_space(g, root);
            return Err((e, false, 0));
        }
        Err((e, true)) => {
            // Retain the PD root with `retained: true` and `space_id: 0` so it stays completely
            // invisible to live handle lookups and `vas_dup`, while remaining allocated until
            // confirmed object/client free (or GPU stop) + FB flush + TLB invalidate.
            g.objs.vas[slot] = Vas {
                client,
                parent,
                handle: object,
                gsp_handle: object,
                retained: true,
                root,
                space_id: 0,
            };
            g.objs.note_vas_used(slot);
            return Err((e, true, root));
        }
    };
    if st != 0 {
        free_space(g, root);
        return Ok((st, 0));
    }
    g.objs.vas[slot] = Vas {
        client,
        parent,
        handle: object,
        gsp_handle: object,
        retained: false,
        root,
        space_id,
    };
    g.objs.note_vas_used(slot);
    Ok((0, root))
}

/// Returns the PD3 root physical address for a live kernel-managed VA space (`FERMI_VASPACE_A`
/// handle or `Device` handle for the implicit default VA space).
pub(crate) fn vas_root(g: &Ga10xGpu, client: u32, handle: u32) -> Option<u64> {
    if handle == 0 {
        return None;
    }
    g.objs
        .active_vas()
        .iter()
        .find(|v| v.is_live() && v.client == client && v.handle == handle)
        .map(|v| v.root)
}

/// Returns `(root, space_id)` for a live kernel-managed VA space (`FERMI_VASPACE_A` or `Device`).
pub(crate) fn vas_root_and_space_id(g: &Ga10xGpu, client: u32, handle: u32) -> Option<(u64, u64)> {
    if handle == 0 {
        return None;
    }
    g.objs
        .active_vas()
        .iter()
        .find(|v| v.is_live() && v.client == client && v.handle == handle)
        .map(|v| (v.root, v.space_id))
}

/// Binds a monotonic RM `space_id` onto an existing live kernel-managed `Vas` entry if it was
/// created before its RM `space_id` was supplied (e.g. standalone channel alloc before first DMA
/// map).
pub(crate) fn bind_vas_space_id(g: &mut Ga10xGpu, client: u32, handle: u32, space_id: u64) {
    if handle == 0 || space_id == 0 {
        return;
    }
    if let Some(v) = g
        .objs
        .active_vas_mut()
        .iter_mut()
        .find(|v| v.is_live() && v.client == client && v.handle == handle)
    {
        if v.space_id == 0 {
            v.space_id = space_id;
        }
    }
}

/// Returns `true` if `root` is a live kernel-managed VA-space PD3 root on `g`.
pub(crate) fn has_vas_root(g: &Ga10xGpu, root: u64) -> bool {
    root != 0
        && g.objs
            .active_vas()
            .iter()
            .any(|v| v.is_live() && v.root == root)
}

/// Returns `true` if `root` is a live or still-unretired kernel-managed VA-space PD3 root
/// belonging to `space_id` (or any live VA space when `space_id == 0`).
pub(crate) fn has_vas_root_for_space(g: &Ga10xGpu, root: u64, space_id: u64) -> bool {
    if root == 0 {
        return false;
    }
    g.objs.active_vas().iter().any(|v| {
        v.handle != 0
            && v.root == root
            && (!v.retained || v.space_id != 0)
            && (space_id == 0 || v.space_id == space_id)
    })
}

pub(crate) fn has_retired_vas(g: &Ga10xGpu, root: u64, space_id: u64) -> bool {
    space_id != 0
        && g.objs.retired_vas.contains(&(root, space_id))
        && !has_vas_root_for_space(g, root, space_id)
        && !is_vas_space_unretired(g, root, space_id)
}

/// Returns `true` if `(root, space_id)` is still quarantined awaiting TLB invalidation after
/// `vas_release`.
pub(crate) fn is_vas_space_unretired(g: &Ga10xGpu, root: u64, space_id: u64) -> bool {
    if g.objs.unretired_vas_oom {
        return true;
    }
    g.objs
        .unretired_vas
        .iter()
        .any(|&(r, sid)| r != 0 && (root == 0 || r == root) && (space_id == 0 || sid == space_id))
}

/// Returns `true` if `g` has any live implicit device default VA space or quarantined unretired
/// VA space awaiting TLB invalidation.
pub(crate) fn has_any_device_default_vas(g: &Ga10xGpu) -> bool {
    if g.objs.unretired_vas_oom || g.objs.unretired_vas.iter().any(|&(r, _)| r != 0) {
        return true;
    }
    g.objs
        .active_vas()
        .iter()
        .any(|v| v.handle != 0 && v.root != 0 && v.gsp_handle != v.handle)
}

/// Retries FB flush + TLB invalidation for a quarantined `(root, space_id)` whose `vas_release`
/// invalidation previously failed. Returns `None` if not quarantined, `Some(true)` once retired
/// (and its page tables freed), or `Some(false)` if invalidation failed again.
#[inline(never)]
pub(crate) fn retry_unretired_vas(g: &mut Ga10xGpu, root: u64, space_id: u64) -> Option<bool> {
    if !is_vas_space_unretired(g, root, space_id) {
        return None;
    }
    let global = g.objs.unretired_vas_oom || root == 0;
    let inv_root = if global { 0 } else { root };
    if g.fb_flush().is_err() || g.mem.tlb_invalidate(inv_root).is_err() {
        return Some(false);
    }
    let n = g.objs.unretired_vas.len();
    let mut remaining = false;
    let mut matched = root == 0;
    for i in 0..n {
        let (r, sid) = g.objs.unretired_vas.as_slice()[i];
        if r == 0 {
            continue;
        }
        let matches = r == root && (space_id == 0 || sid == space_id);
        matched |= matches;
        if global || matches {
            g.objs.unretired_vas.as_mut_slice()[i] = (0, 0);
            retire_vas(g, r, sid);
        } else {
            remaining = true;
        }
    }
    if global {
        g.objs.unretired_vas_oom = false;
    }
    if !remaining && !g.objs.unretired_vas_oom {
        // Keep pre-reserved quarantine capacity while VA roots may still be live so a later
        // failed invalidation never needs a heap allocation; `release_all` frees the buffer.
        g.objs.unretired_vas.clear();
    }
    matched.then_some(true)
}

#[inline(never)]
fn record_unretired_vas(g: &mut Ga10xGpu, root: u64, space_id: u64) {
    if root == 0 {
        return;
    }
    for slot in g.objs.unretired_vas.iter_mut() {
        if slot.0 == 0 {
            *slot = (root, space_id);
            return;
        }
    }
    if g.objs.unretired_vas.push((root, space_id)).is_none() {
        g.objs.unretired_vas_oom = true;
    }
}

/// Base of kernel-internal `FERMI_VASPACE_A` handles backing each `Device`'s implicit default VA
/// space (`hVASpace == 0`, used by standalone RM channels such as NVENC/NVDEC). Each slot uses a
/// distinct `DEV_DEFAULT_VAS_BASE + slot + 1` handle so clients with multiple devices never collide.
const DEV_DEFAULT_VAS_BASE: u32 = 0x5b00_0000;

/// Ensures a `Device`'s implicit default VA space (`hVASpace == 0`) has a live kernel-managed
/// `FERMI_VASPACE_A` on GSP-RM with its split-VAS server-reserved PDEs installed, tracked under
/// `(client, device)` so freeing the `Device` releases the page tables cleanly.
/// When another Device already owns a live root for the same nonzero `space_id` (`hClientShare`),
/// reuses that existing root and duplicates the GSP-RM `FERMI_VASPACE_A` handle so each Device
/// retains its own reference and the root is only retired/freed when the last Device releases it.
/// Returns `Ok((0, gsp_vas_handle))` on success.
#[inline(never)]
pub(crate) fn ensure_device_vas_kernel_side(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    space_id: u64,
) -> Result<(u32, u32), i32> {
    if device == 0 {
        return Err(EINVAL);
    }
    if let Some(v) = g
        .objs
        .active_vas_mut()
        .iter_mut()
        .find(|v| v.is_live() && v.client == client && v.handle == device)
    {
        if v.space_id == 0 && space_id != 0 {
            v.space_id = space_id;
        }
        return Ok((0, v.gsp_handle));
    }
    // Reconcile any retained failed default-VA child associated with this `device` before
    // reserving another slot so repeated failures cannot accumulate in the shared 256-entry
    // table.
    reconcile_retained_vas_inner(g, client, device, true)?;
    let slot = g.objs.free_vas_slot().ok_or(ENOSPC)?;
    let default_vas_handle = |idx: usize| DEV_DEFAULT_VAS_BASE | ((idx as u32) + 1);
    let gsp_handle = Some(default_vas_handle(slot))
        .filter(|&h| !g.objs.has_vas_entry(client, h))
        .or_else(|| {
            (0..MAX_VAS)
                .map(default_vas_handle)
                .find(|&h| !g.objs.has_vas_entry(client, h))
        })
        .ok_or(ENOSPC)?;
    // Reuse the existing PD3 root when another Device shares the same default-space identity
    // (`hClientShare`), duplicating the GSP-RM `0x90f1` handle under `(client, device)` so each
    // Device retains its own reference to the shared root.
    if space_id != 0 {
        if let Some((src_client, src_gsp_handle, existing_root)) = g
            .objs
            .active_vas()
            .iter()
            .find(|v| v.is_live() && v.space_id == space_id)
            .map(|v| (v.client, v.gsp_handle, v.root))
        {
            let st = g.rm_dup_object(client, device, gsp_handle, src_client, src_gsp_handle, 0)?;
            if st != 0 {
                return Ok((st, 0));
            }
            g.objs.vas[slot] = Vas {
                client,
                parent: device,
                handle: device,
                gsp_handle,
                retained: false,
                root: existing_root,
                space_id,
            };
            g.objs.note_vas_used(slot);
            return Ok((0, gsp_handle));
        }
    }
    let mut pb = crate::ga10x_mem::params(0x38)?;
    let va = &mut pb.get()[..0x38];
    fw::zero(va);
    // NV_VASPACE_ALLOCATION_INDEX_GPU_NEW = 0x00, flags = 0 (kernel-managed).
    let st = g.rm_alloc(client, device, gsp_handle, 0x90f1, va)?;
    if st != 0 {
        return Ok((st, 0));
    }
    match vas_kernel_side_staged(g, client, device, gsp_handle, space_id) {
        Ok((0, _root)) => {
            if let Some(v) = g
                .objs
                .active_vas_mut()
                .iter_mut()
                .find(|v| v.is_live() && v.client == client && v.handle == gsp_handle)
            {
                v.handle = device;
                v.gsp_handle = gsp_handle;
                v.space_id = space_id;
            }
            Ok((0, gsp_handle))
        }
        Ok((st, _)) => {
            let _ = g.rm_free(client, device, gsp_handle);
            Ok((st, 0))
        }
        Err((e, published, _)) => {
            let freed = matches!(
                g.rm_free(client, device, gsp_handle),
                Ok(0 | ST_OBJECT_NOT_FOUND)
            );
            if freed {
                release_kernel_vas(g, client, gsp_handle);
            } else if published {
                if let Some(v) = g
                    .objs
                    .active_vas_mut()
                    .iter_mut()
                    .find(|v| v.retained && v.client == client && v.handle == gsp_handle)
                {
                    // Keep the parent `device` handle on the newly retained child entry so
                    // `obj_free(g, client, device)` releases it and a retry reconciles this slot
                    // instead of allocating another one.
                    v.handle = device;
                }
            }
            Err(e)
        }
    }
}

/// Frees the tables of the kernel-managed space with root `root` (`free_tree`).
fn free_space(g: &mut Ga10xGpu, root: u64) {
    let level = if g.mem.v3 { 4 } else { 3 };
    free_tree(g, root, level);
}

/// Frees a kernel-managed space's tables: every directory and page table reached from `table` that is in the
/// kernel-side area (GSP-RM's own tables below its reserved range are not ours and stay). `level`: 4 = PD4 (the root
/// in MMU format version 3) .. 0 = PD0.
#[inline(never)]
fn free_tree(g: &mut Ga10xGpu, table: u64, level: u32) {
    if table < g.mem.int_floor || table >= g.mem.int_top {
        return;
    }
    let (entries, stride) = match level {
        4 => (2u64, 8u64),
        3 if !g.mem.v3 => (4, 8),
        1..=3 => (512, 8),
        0 => (256, 16),
        _ => (0, 0),
    };
    for i in 0..entries {
        let off = i * stride;
        // PD0: the small-page table pointer is the upper half; the lower half is a big-page table or a 2 MiB PTE
        let halves: &[u64] = if level == 0 { &[0, 8] } else { &[0] };
        for &h in halves {
            let Some(child) = g.mem.pde_target(g.mem.rd64(table + off + h)) else {
                continue; // a PTE, or nothing
            };
            if level > 0 {
                free_tree(g, child, level - 1);
            } else if child >= g.mem.int_floor && child < g.mem.int_top {
                g.mem.free(child, 0x1000);
            }
        }
    }
    g.mem.free(table, 0x1000);
}
#[inline(never)]
pub(crate) fn vas_dup(
    g: &mut Ga10xGpu,
    src_client: u32,
    src_object: u32,
    dst_client: u32,
    dst_parent: u32,
    dst_object: u32,
) -> Result<(), i32> {
    let Some((root, space_id)) = g
        .objs
        .active_vas()
        .iter()
        .find(|v| v.is_live() && v.handle == src_object && v.client == src_client)
        .map(|v| (v.root, v.space_id))
    else {
        return Ok(());
    };
    if dst_object == 0 {
        return Err(EINVAL);
    }
    if g.objs.has_vas_entry(dst_client, dst_object) {
        return Err(EBUSY);
    }
    let slot = g.objs.free_vas_slot().ok_or(ENOSPC)?;
    g.objs.vas[slot] = Vas {
        client: dst_client,
        parent: dst_parent,
        handle: dst_object,
        gsp_handle: dst_object,
        retained: false,
        root,
        space_id,
    };
    g.objs.note_vas_used(slot);
    Ok(())
}

#[inline(never)]
fn retire_vas(g: &mut Ga10xGpu, root: u64, space_id: u64) {
    free_space(g, root);
    if space_id != 0 {
        let slot = g.objs.next_retired_vas;
        g.objs.retired_vas[slot] = (root, space_id);
        g.objs.next_retired_vas = (slot + 1) % MAX_VAS;
    }
}

#[inline(never)]
fn vas_release(g: &mut Ga10xGpu, i: usize) {
    let root = g.objs.vas[i].root;
    let space_id = g.objs.vas[i].space_id;
    g.objs.vas[i] = Vas {
        client: 0,
        parent: 0,
        handle: 0,
        gsp_handle: 0,
        retained: false,
        root: 0,
        space_id: 0,
    };
    g.objs.shrink_vas_end();
    if root != 0
        && !g
            .objs
            .active_vas()
            .iter()
            .any(|v| v.handle != 0 && v.root == root)
    {
        g.mem.invalidate_pd0_cache_root(root);
        // Only recycle `root` back into `g.mem`'s first-fit pool after confirming FB flush and
        // TLB invalidation; otherwise quarantine `(root, space_id)` so hardware cannot walk
        // stale PTEs in a reused root page.
        if g.fb_flush().is_ok() && g.mem.tlb_invalidate(root).is_ok() {
            retire_vas(g, root, space_id);
        } else {
            record_unretired_vas(g, root, space_id);
        }
    }
}

/// Releases all kernel-managed VA space entries (live or retained) tracked under
/// `(client, handle)`, flushing FB and invalidating each root's TLB entries (or quarantining
/// its root on invalidation failure).
#[inline(never)]
pub(crate) fn release_kernel_vas(g: &mut Ga10xGpu, client: u32, handle: u32) {
    if handle == 0 {
        return;
    }
    let end = g.objs.vas_end;
    for i in 0..end {
        if g.objs.vas[i].client == client && g.objs.vas[i].handle == handle {
            vas_release(g, i);
        }
    }
}

// ---- channel groups, context shares, channels ----
#[inline(never)]
fn chan_release(g: &mut Ga10xGpu, i: usize) {
    let c = g.objs.chan[i];
    g.xid_channel_freed(c.chid, c.process);
    g.objs.chid_set(c.chid as usize, false);
    if c.own_mthd != 0 && c.own_mthd_size != 0 {
        g.sys.free(c.own_mthd, u64::from(c.own_mthd_size));
    }
    if c.flcn_ctx_pa != 0 && c.flcn_ctx_size != 0 {
        if c.flcn_ctx_va != 0 {
            if let Some(root) = vas_root(g, c.client, c.vas) {
                let mut off = 0u64;
                while off < c.flcn_ctx_size {
                    g.mem.unmap4k(root, c.flcn_ctx_va + off);
                    off += 0x1000;
                }
                let _ = g.mem.tlb_invalidate(root);
            }
        }
        g.mem.free(c.flcn_ctx_pa, c.flcn_ctx_size);
    }
    let inst = c.inst;
    let old_client = c.client;
    let old_userd_mem = c.userd_mem;
    let old_err_mem = c.err_mem;
    let c = &mut g.objs.chan[i];
    c.handle = 0;
    c.client = 0;
    c.parent = 0;
    c.tsg = 0;
    c.internal_tsg_slot = 0;
    c.engine = 0;
    c.vas = 0;
    c.own_mthd = 0;
    c.own_mthd_size = 0;
    c.flcn_ctx_pa = 0;
    c.flcn_ctx_va = 0;
    c.flcn_ctx_size = 0;
    c.err = 0;
    c.err_off = 0;
    c.err_vram = false;
    c.err_pa = 0;
    c.err_size = 0;
    c.notif_index = 0;
    c.userd_pa = 0;
    c.alloc_seq = 0;
    c.privileged = false;
    c.host_retired = false;
    c.userd_mem = 0;
    c.err_mem = 0;
    c.process = ChannelProcess::NONE;
    c.err_ctxdma = 0;
    c.err_ctxdma_id = 0;
    g.objs.chan_mem_remove(old_client, old_userd_mem);
    g.objs.chan_mem_remove(old_client, old_err_mem);
    g.objs.shrink_chan_end();
    g.mem.free(inst, 0x1000);
}
#[inline(never)]
fn unmap_ctx_bufs(g: &mut Ga10xGpu, root: u64, vas: &[u64; 3], lens: &[u64; 3]) {
    if root == 0 {
        return;
    }
    let mut any = false;
    for k in 0..3 {
        let va = vas[k];
        let len = lens[k];
        if va == 0 || len == 0 {
            continue;
        }
        any = true;
        let mut off = 0u64;
        while off < len {
            g.mem.unmap4k(root, va + off);
            off += 0x1000;
        }
    }
    if any {
        let _ = g.mem.tlb_invalidate(0);
    }
}

fn tsg_release(g: &mut Ga10xGpu, i: usize) {
    let mthd_size = u64::from(g.objs.tsg[i].mthd_size);
    let m0 = g.objs.tsg[i].mthd[0];
    let m1 = g.objs.tsg[i].mthd[1];
    let ctx_promoted = g.objs.tsg[i].ctx_promoted;
    let ctx = g.objs.tsg[i].ctx;
    let ctx_size = g.objs.tsg[i].ctx_size;
    let ctx_map_root = g.objs.tsg[i].ctx_map_root;
    let ctx_map_va = g.objs.tsg[i].ctx_map_va;
    let ctx_map_len = g.objs.tsg[i].ctx_map_len;
    g.sys.free(m0, mthd_size);
    g.sys.free(m1, mthd_size);
    if ctx_map_root != 0 {
        unmap_ctx_bufs(g, ctx_map_root, &ctx_map_va, &ctx_map_len);
    }
    if ctx_promoted {
        for k in 0..3 {
            if ctx[k] != 0 && ctx_size[k] != 0 {
                g.mem.free(ctx[k], ctx_size[k]);
            }
        }
    }
    let t = &mut g.objs.tsg[i];
    t.handle = 0;
    t.client = 0;
    t.implicit = false;
    t.privileged = false;
    t.ctx_promoted = false;
    t.ctx_map_root = 0;
    t.subctx = 0;
    for k in 0..3 {
        t.ctx[k] = core::hint::black_box(0);
        t.ctx_size[k] = core::hint::black_box(0);
        t.ctx_map_va[k] = core::hint::black_box(0);
        t.ctx_map_len[k] = core::hint::black_box(0);
    }
    t.mthd[0] = core::hint::black_box(0);
    t.mthd[1] = core::hint::black_box(0);
    g.objs.shrink_tsg_end();
}
#[inline(never)]
fn share_release(g: &mut Ga10xGpu, i: usize) {
    let s = g.objs.share[i];
    if let Some(t) = g.objs.tsg(s.client, s.tsg) {
        g.objs.tsg[t].subctx &= !(1u64 << (s.id & 63));
    }
    g.objs.share[i] = Share {
        client: 0,
        handle: 0,
        tsg: 0,
        vas: 0,
        id: 0,
    };
    g.objs.shrink_share_end();
}

pub(crate) fn put_memdesc(
    p: &mut [u8],
    off: usize,
    base: u64,
    size: u64,
    aperture: u32,
    cache: u32,
) -> Result<(), i32> {
    let e = |_| EINVAL;
    fw::wr64(p, off, base).map_err(e)?;
    fw::wr64(p, off + 8, size).map_err(e)?;
    fw::wr32(p, off + 16, aperture).map_err(e)?;
    fw::wr32(p, off + 20, cache).map_err(e)
}

/// `KEPLER_CHANNEL_GROUP_A`: `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` (0x20802a08) on GSP-RM's internal
/// subdevice, the alloc with the user's parameters, then the two method buffers (system memory, zeroed) through
/// `NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS` (0xa06c010a: `methodBufferMemdesc[2]` of { base, size,
/// alignment, addressSpace 1 = system, cpuCacheAttrib 0 }, `bar2Addr[2]` = 0, `numValidEntries` = 2; 0x58 bytes).
#[inline(never)]
pub(crate) fn tsg_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    if object == 0 {
        return Ok(ST_INVALID_ARGUMENT);
    }
    if g.objs.tsg(client, object).is_some() {
        return Ok(ST_INSERT_DUPLICATE_NAME);
    }
    let slot = g
        .objs
        .tsg
        .iter()
        .position(|t| t.handle == 0)
        .ok_or(ENOSPC)?;
    let size = match g.ce_mthd_buf_size_status()? {
        Ok(sz) => sz,
        Err(st) => {
            crate::gsp_route::trace(
                b"tsg: method buffer size query (object, status, size)\0",
                object,
                st,
                0,
                0,
            );
            return Ok(st);
        }
    };
    // NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS: hObjectError (+0) and hObjectEccError (+4)
    // name kernel-side memory handles that are not mirrored into GSP-RM; clear them before
    // forwarding to GSP-RM so GSP-RM does not reject the TSG with OBJECT_NOT_FOUND (0x57).
    if params.len() >= 8 {
        let _ = fw::wr32(params, 0, 0);
        let _ = fw::wr32(params, 4, 0);
    }
    let st = g.rm_alloc(client, parent, object, 0xa06c, params)?;
    crate::gsp_route::trace(
        b"tsg: GSP-RM alloc (object, status, params bytes, engineType)\0",
        object,
        st,
        params.len() as u32,
        fw::rd32(params, 12).unwrap_or(0),
    );
    if st != 0 {
        return Ok(st);
    }
    let vas = if params.len() >= 12 {
        fw::rd32(params, 8).unwrap_or(0)
    } else {
        0
    };
    let engine = if params.len() >= 16 {
        fw::rd32(params, 12).unwrap_or(0)
    } else {
        0
    };
    let admin = unsafe { nv_rs_os_capable_admin() };
    {
        let t = &mut g.objs.tsg[slot];
        t.client = client;
        t.handle = object;
        t.implicit = false;
        t.privileged = admin;
        t.engine = engine;
        t.vas = vas;
        t.mthd_size = size;
        t.mthd = [0; 2];
        t.ctx_promoted = false;
        t.ctx = [0; 3];
        t.subctx = 0;
    }
    g.objs.note_tsg_used(slot);
    let mut p = [0u8; 0x58];
    let mut r = Ok(0u32);
    for i in 0..2 {
        match g.sys.alloc(u64::from(size)) {
            Ok(a) => g.objs.tsg[slot].mthd[i] = a,
            Err(_) => r = Ok(ST_NO_MEMORY),
        }
    }
    if r == Ok(0) {
        // methodBufferMemdesc: base +0, size +8, alignment +16 (u64), addressSpace +24 (1 = system), cpuCacheAttrib +28
        let e = |_| EINVAL;
        for i in 0..2 {
            let m = g.objs.tsg[slot].mthd[i];
            fw::wr64(&mut p, 32 * i, m).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 8, u64::from(size)).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 16, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 24, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 28, 0).map_err(e)?;
        }
        fw::wr32(&mut p, 0x50, 2).map_err(e)?;
        r = g.rm_control(client, object, 0xa06c_010a, &mut p);
    }
    crate::gsp_route::trace(
        b"tsg: promote method buffers (object, status, errno, size)\0",
        object,
        r.unwrap_or(0),
        r.err().unwrap_or(0) as u32,
        size,
    );
    match r {
        Ok(0) => Ok(0),
        other => {
            // undo: GSP-RM's group goes, and its kernel-side memory only once GSP-RM freed it
            let freed = g.rm_free(client, parent, object);
            if freed == Ok(0) {
                tsg_release(g, slot);
            }
            match other {
                Ok(st) => Ok(st),
                Err(e) => Err(e),
            }
        }
    }
}

/// `FERMI_CONTEXT_SHARE_A`: the kernel side picks the subcontext id (params: hVASpace, flags, subctxId): ASYNC
/// (flags 1) the highest free one, SYNC the lowest (`kctxshareInitCommon`); the id stays taken until the share is
/// freed.
#[inline(never)]
pub(crate) fn ctxshare_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    if object == 0 {
        return Ok(ST_INVALID_ARGUMENT);
    }
    if g.objs
        .active_shares()
        .iter()
        .any(|s| s.handle == object && s.client == client)
    {
        return Ok(ST_INSERT_DUPLICATE_NAME);
    }
    let t = g.objs.tsg(client, parent).ok_or(EINVAL)?;
    let slot = g
        .objs
        .share
        .iter()
        .position(|s| s.handle == 0)
        .ok_or(ENOSPC)?;
    if params.len() < 12 {
        return Err(EINVAL);
    }
    let used = g.objs.tsg[t].subctx;
    let async_ = fw::rd32(params, 4).unwrap_or(0) & 1 != 0;
    let id = if async_ {
        (0..64).rev().find(|&i| used & (1 << i) == 0)
    } else {
        (0..64).find(|&i| used & (1 << i) == 0)
    };
    let Some(id) = id else {
        return Ok(ST_INSUFFICIENT_RESOURCES);
    };
    fw::wr32(params, 8, id).map_err(|_| EINVAL)?;
    let st = g.rm_alloc(client, parent, object, 0x9067, params)?;
    if st == 0 {
        let vas = fw::rd32(params, 0).unwrap_or(0);
        g.objs.tsg[t].subctx |= 1 << id;
        g.objs.share[slot] = Share {
            client,
            handle: object,
            tsg: parent,
            vas,
            id,
        };
        g.objs.note_share_used(slot);
    }
    Ok(st)
}

/// `AMPERE_CHANNEL_GPFIFO_A` (`NV_CHANNEL_ALLOC_PARAMS`: 0x170 bytes on 580, 0x178 on 615, offsets from
/// [`channel_layout`]): the user's part up to `hObjectEccError` as given; the ChID ours, pinned through flags `USERD_INDEX_PAGE_FIXED` (21) with page (20:12) = ChID / 8
/// and index (10:8) = ChID % 8; `PRIVILEGED_CHANNEL` (5) set only for a process with CAP_SYS_ADMIN, as NVIDIA's
/// kernel side does (the caller's bit is ignored); a 4 KiB instance block in video memory with RAMFC its first
/// 0x200 bytes; USERD and the error notifier at their physical addresses; the group's method buffer of the
/// channel's runqueue (flags 4:4); `internalFlags` PRIVILEGE (1:0) ADMIN or USER, ERROR_NOTIFIER_TYPE (3:2) MEMORY 3
/// or NONE 1, ECC_ERROR_NOTIFIER_TYPE (5:4) NONE 1; `ProcessID`. The ChID goes back to the caller (`cid`, +0x84).
/// `err_token` is the error notifier's allocation (written by [`work_submit_token`]).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn channel_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    user: &mut [u8],
    userd_pa: u64,
    err_pa: u64,
    err_token: u64,
    err_off: u64,
    err_size: u64,
    err_vram: bool,
    err_mem: u32,
    err_ctxdma: u32,
    err_ctxdma_id: u64,
    dev_space_id: u64,
) -> Result<u32, i32> {
    if object == 0 {
        return Ok(ST_INVALID_ARGUMENT);
    }
    if g.objs.chan(client, object).is_some() {
        return Ok(ST_INSERT_DUPLICATE_NAME);
    }
    if err_pa != 0 && err_size < 32 {
        return Ok(0x1f); // NV_ERR_INVALID_ARGUMENT: notifier backing too small for slot 1 (32 B)
    }
    let tsg_idx = g.objs.tsg(client, parent);
    let admin = unsafe { nv_rs_os_capable_admin() };
    if let Some(t) = tsg_idx {
        if g.objs.tsg[t].privileged != admin {
            return Ok(ST_INSUFFICIENT_PERMISSIONS);
        }
    }
    let slot = g
        .objs
        .chan
        .iter()
        .position(|c| c.handle == 0)
        .ok_or(ENOSPC)?;
    let chid = g.objs.free_chid(CHID_MIN).ok_or(ENOSPC)? as u32;
    let l = channel_layout(g);
    let mut pb = crate::ga10x_mem::params(l.bytes)?;
    let p = &mut pb.get()[..l.bytes];
    fw::zero(p);
    let n = l.user_end.min(user.len());
    fw::copy(&mut p[..n], &user[..n]);
    let mut flags = fw::rd32(p, 0x14).unwrap_or(0);
    let rq = (flags >> 4) & 1;
    // Clear USERD_INDEX_PAGE_FIXED/VALUE (21:12), USERD_INDEX_FIXED/VALUE (11:8), PRIVILEGED (5).
    // PAGE_FIXED=1 with INDEX_FIXED=1 returns NV_ERR_INVALID_STATE in GSP-RM.
    flags &= !((0x3ff << 12) | (0xf << 8) | (1 << 5));
    flags |= (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8;
    if admin {
        flags |= 1 << 5;
    }
    let mut chan_vas_key = fw::rd32(p, 0x1c).unwrap_or(0);
    if tsg_idx.is_none() && chan_vas_key == 0 {
        let (st, gsp_vas) = ensure_device_vas_kernel_side(g, client, parent, dev_space_id)?;
        if st != 0 {
            return Ok(st);
        }
        fw::wr32(p, 0x1c, gsp_vas).map_err(|_| EINVAL)?;
        chan_vas_key = parent;
    }
    let (mthd_pa, mthd_size, own_mthd, phys_tsg, chan_engine) = match tsg_idx {
        Some(t) => {
            let tsg = g.objs.tsg[t];
            (tsg.mthd[rq as usize], tsg.mthd_size, 0u64, 0u32, tsg.engine)
        }
        None => {
            // Standalone Device-parented channel (NVENC / NVDEC / NVJPG / OFA / non-TSG):
            // mirrors `kchannelConstruct_IMPL` + `_kchannelSendChannelAllocRpc`, which wraps
            // the channel in an implicit physical TSG (`hPhysChannelGroup`) with its own
            // fault method buffer in system memory.
            let sz = match g.ce_mthd_buf_size_status()? {
                Ok(sz) => sz,
                Err(st) => return Ok(st),
            };
            let m = g.sys.alloc(u64::from(sz))?;
            let eng = fw::rd32(p, l.engine_type).unwrap_or(0);
            let implicit_tsg = 0x5a00_0000u32 | (chid & 0xfff);
            (m, sz, m, implicit_tsg, eng)
        }
    };
    let inst = match g.mem.alloc(0x1000, 0x1000) {
        Some(a) => a,
        None => {
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(ENOMEM);
        }
    };
    let e = |_| EINVAL;
    fw::wr32(p, 0x14, flags).map_err(e)?;
    fw::wr32(p, l.cid, 0).map_err(e)?;
    put_memdesc(p, l.instance_mem, inst, 0x1000, 2, 1)?;
    put_memdesc(p, l.userd_mem, userd_pa, 0x200, 2, 1)?;
    put_memdesc(p, l.ramfc_mem, inst, 0x200, 2, 1)?;
    put_memdesc(p, l.mthdbuf_mem, mthd_pa, u64::from(mthd_size), 1, 0)?;
    if phys_tsg != 0 {
        fw::wr32(p, l.h_phys_channel_group, phys_tsg).map_err(e)?;
    }
    if err_pa != 0 {
        let (ap, cache) = if err_vram { (2, 1) } else { (1, 0) };
        let desc_sz = if err_size != 0 { err_size } else { 0x1000 };
        put_memdesc(p, l.error_notifier_mem, err_pa, desc_sz, ap, cache)?;
    }
    let notifier = if err_pa != 0 { 3u32 } else { 1 };
    fw::wr32(
        p,
        l.internal_flags,
        u32::from(admin) | notifier << 2 | 1 << 4,
    )
    .map_err(e)?;
    // the name is kept with the pid, as stock prints the name its RM client stored when it was made
    // (`rmclientConstruct`, `client.c:118`), not one looked up by a pid the process may have given up since
    let mut process = ChannelProcess::NONE;
    process.pid = unsafe { nv_rs_os_tgid() };
    unsafe { nv_rs_current_comm(process.name.as_mut_ptr(), process.name.len()) };
    fw::wr32(p, l.process_id, process.pid).map_err(e)?;
    let st = match g.rm_alloc(client, parent, object, class, p) {
        Ok(st) => st,
        Err(err) => {
            g.mem.free(inst, 0x1000);
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(err);
        }
    };
    if st != 0 {
        g.mem.free(inst, 0x1000);
        if own_mthd != 0 {
            g.sys.free(own_mthd, u64::from(mthd_size));
        }
        return Ok(st);
    }
    {
        let h_ctxshare = fw::rd32(user, 0x18).unwrap_or(0);
        let share_vas = if h_ctxshare != 0 {
            g.objs
                .active_shares()
                .iter()
                .find(|s| s.handle == h_ctxshare && s.client == client)
                .map_or(0, |s| s.vas)
        } else {
            0
        };
        let chan_vas = if share_vas != 0 {
            share_vas
        } else if chan_vas_key != 0 {
            chan_vas_key
        } else if let Some(t) = tsg_idx {
            g.objs.tsg[t].vas
        } else {
            0
        };
        g.objs.next_chan_seq += 1;
        let alloc_seq = g.objs.next_chan_seq;
        let c = &mut g.objs.chan[slot];
        c.client = client;
        c.handle = object;
        c.parent = parent;
        c.tsg = if tsg_idx.is_some() { parent } else { 0 };
        c.internal_tsg_slot = 0;
        c.engine = chan_engine;
        c.vas = chan_vas;
        c.chid = chid;
        c.inst = inst;
        c.own_mthd = own_mthd;
        c.own_mthd_size = if own_mthd != 0 { mthd_size } else { 0 };
        c.flcn_ctx_pa = 0;
        c.flcn_ctx_va = 0;
        c.flcn_ctx_size = 0;
        c.err = if err_pa != 0 && !err_vram {
            err_token
        } else {
            0
        };
        c.err_off = if err_pa != 0 && !err_vram { err_off } else { 0 };
        c.err_vram = err_pa != 0 && err_vram;
        c.err_pa = err_pa;
        c.err_size = if err_pa != 0 { err_size } else { 0 };
        c.notif_index = 1;
        c.userd_pa = userd_pa;
        let userd_mem = fw::rd32(user, l.h_userd_memory).unwrap_or(0);
        let bound_err_mem = if err_pa != 0 { err_mem } else { 0 };
        c.userd_mem = userd_mem;
        c.err_mem = bound_err_mem;
        c.err_ctxdma = if err_pa != 0 { err_ctxdma } else { 0 };
        c.err_ctxdma_id = if err_pa != 0 && err_ctxdma != 0 {
            err_ctxdma_id
        } else {
            0
        };
        c.alloc_seq = alloc_seq;
        c.privileged = admin;
        c.process = process;
        c.host_retired = false;
        g.objs.chan_mem_add(client, userd_mem);
        g.objs.chan_mem_add(client, bound_err_mem);
    }
    g.objs.note_chan_used(slot);
    g.objs.chid_set(chid as usize, true);
    // events GSP-RM sent before this allocation returned were of the ChID's earlier channel
    g.xid_channel_allocated(chid);
    if user.len() >= l.cid + 4 {
        fw::wr32(user, l.cid, chid).map_err(e)?;
    }
    Ok(0)
}

/// The `NV_CHANNEL_ALLOC_PARAMS` layout GSP-RM speaks (and the client sent): 615.71.09's with `ga10x_gsp_rm=615`.
pub(crate) fn channel_layout(g: &Ga10xGpu) -> nv_rs_core::gpu::gsp_gmc::rm_layout::ChannelAlloc {
    use nv_rs_core::gpu::gsp_gmc::rm_layout::{channel_alloc, CHANNEL_ALLOC_580};
    if g.gmc() {
        channel_alloc()
    } else {
        CHANNEL_ALLOC_580
    }
}

// ---- GR contexts ----

const GOLD_CLIENT: u32 = nv_rs_core::rmapi::server::INTERNAL_CLIENT_GOLDEN;
const GOLD_DEVICE: u32 = 0xcaf0_0000;
const GOLD_SUBDEV: u32 = 0xcaf0_0001;
const GOLD_GROUP: u32 = 0xcaf0_0002;
const GOLD_VAS: u32 = 0xbaba_0042;
const GOLD_CHAN: u32 = 0xbaba_0045;
const GOLD_GR: u32 = 0xbaba_0046;

/// A golden attempt's temporaries (0: none): main, patch, instance block and USERD in video memory, the method buffer
/// in system memory. `held`: the free of that attempt's golden client failed, so GSP-RM may still have the client, its
/// VA space (with our tables) and these buffers.
#[derive(Clone, Copy)]
pub(crate) struct GoldenTemps {
    held: bool,
    vid: [u64; 4],
    vid_size: [u64; 4],
    mthd: u64,
    mthd_size: u64,
}

/// The golden context. Before any client's GR context, NVIDIA's kernel side makes one GR channel of its own during
/// init: an internal client with device, subdevice and a kernel-managed VA space, a channel under the device (engine
/// GR0, no subcontexts, privileged, internalFlags 0x16, hPhysChannelGroup naming its internal group), PROMOTE_CTX of
/// the main, patch, global and FECS / priv-access buffers at VAs it mapped itself, and a 3D object (AMPERE_B 0xc797,
/// no parameters); GSP-RM captures the golden context image there. Then all of it is freed: in GSP-RM, and here the
/// VA space's tables and the temporary buffers. Without it the first client context GSP-RM builds faults
/// (INJECTED_BUNDLE_ERROR through subcontext 0's empty PDB).
#[inline(never)]
fn golden(g: &mut Ga10xGpu) -> Result<(), i32> {
    // an earlier attempt whose client free failed: that free again first. Until GSP-RM confirms it, nothing of that
    // attempt is freed and no new attempt starts (it would ask GSP-RM for the same handles). When that attempt made
    // the golden context, only this cleanup is left, and each GR allocation tries it again
    if g.golden_held.held {
        if g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT) != Ok(0) {
            return if g.golden_done {
                Ok(())
            } else {
                Err(ga10x_gsp::EBUSY)
            };
        }
        ga10x_gsp::note(
            g.pci,
            b"golden: earlier client freed, its memory released\0",
            0,
            0,
            0,
            0,
        );
        let t = g.golden_held;
        g.golden_held.held = false;
        golden_release(g, t);
    }
    if g.golden_done {
        return Ok(());
    }
    let ctx = g.ctx_sizes();
    let main = g.mem.alloc(ctx[0], 0x1000);
    let patch = g.mem.alloc(ctx[2], 0x1000);
    let inst = g.mem.alloc(0x1000, 0x1000);
    let userd = g.mem.alloc(0x1000, 0x1000);
    let chid = g.objs.free_chid(1).filter(|&c| c < CHID_MIN);
    let (st, size) = match g.ce_mthd_buf_size_status() {
        Ok(Ok(sz)) => (Ok(0), u64::from(sz)),
        Ok(Err(rm_st)) => (Ok(rm_st), 0),
        Err(e) => (Err(e), 0),
    };
    let mthd = if size != 0 {
        g.sys.alloc(size).ok()
    } else {
        None
    };
    // whether GSP-RM may hold the golden client (and so the buffers below it)
    let mut client = false;
    let r = match (main, patch, inst, userd, chid, st, mthd) {
        (Some(main), Some(patch), Some(inst), Some(userd), Some(chid), Ok(0), Some(mthd)) => {
            golden_run(
                g,
                main,
                patch,
                ctx,
                inst,
                userd,
                chid as u32,
                mthd,
                size,
                &mut client,
            )
        }
        _ => {
            ga10x_gsp::error(
                g.pci,
                b"golden: setup (chid, method buffer size)\0",
                chid.unwrap_or(usize::MAX) as u64,
                size,
                0,
                0,
            );
            Err(ENOMEM)
        }
    };
    let t = GoldenTemps {
        held: false,
        vid: [
            main.unwrap_or(0),
            patch.unwrap_or(0),
            inst.unwrap_or(0),
            userd.unwrap_or(0),
        ],
        vid_size: [ctx[0], ctx[2], 0x1000, 0x1000],
        mthd: mthd.unwrap_or(0),
        mthd_size: size,
    };
    // all of it was GSP-RM's to keep only until the free of its client; without a client GSP-RM never had any of it.
    // A failed free keeps it all, and the next attempt frees that client first
    if !client {
        golden_release(g, t);
    } else {
        let freed = g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT);
        if freed == Ok(0) {
            golden_release(g, t);
        } else {
            ga10x_gsp::error(
                g.pci,
                b"golden: client free (status, error), its memory kept\0",
                u64::from(freed.unwrap_or(u32::MAX)),
                freed.err().unwrap_or(0) as u64,
                0,
                0,
            );
            g.golden_held = GoldenTemps { held: true, ..t };
        }
    }
    r
}

/// Frees a golden attempt's temporaries: the VA space's tables and the buffers. Only once GSP-RM has no golden client.
#[inline(never)]
fn golden_release(g: &mut Ga10xGpu, t: GoldenTemps) {
    release_kernel_vas(g, GOLD_CLIENT, GOLD_VAS);
    for (pa, sz) in t.vid.into_iter().zip(t.vid_size) {
        if pa != 0 && sz != 0 {
            g.mem.free(pa, sz);
        }
    }
    if t.mthd != 0 {
        g.sys.free(t.mthd, t.mthd_size);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn golden_run(
    g: &mut Ga10xGpu,
    main: u64,
    patch: u64,
    ctx: [u64; 3],
    inst: u64,
    userd: u64,
    chid: u32,
    mthd: u64,
    mthd_size: u64,
    client: &mut bool,
) -> Result<(), i32> {
    let (chan_class, gr_class) = g.golden_classes();
    // VAs as NVIDIA's kernel side used: main, patch, bundle CB, pagepool, attribute CB, RTV, FECS event, priv access
    // map (not mapped), unrestricted priv access map
    const GID: [u16; 9] = [0, 2, 3, 4, 5, 6, 9, 10, 11];
    const GVA: [u64; 9] = [
        0x1_2002_0000,
        0x1_201b_6000,
        0x1_201b_b000,
        0x1_2024_0000,
        0x1_2100_0000,
        0x1_2026_0000,
        0x1_2001_0000,
        0,
        0x1_201c_0000,
    ];
    let mut gva = GVA;
    if ctx[0] > GVA[1] - GVA[0] {
        gva[0] = 0x1_2400_0000;
    }
    if ctx[2] > GVA[2] - GVA[1] {
        gva[1] = 0x1_2500_0000;
    }
    // those addresses fit a GA102's sizes: by the GPU's own sizes here, each aligned to its size (the attribute CB
    // must be, `kgraphicsMapCtxBuffer`)
    if g.mem.v3 {
        let mut va = GVA[6];
        for i in 0..9 {
            let size = match GID[i] {
                0 => ctx[0],
                2 => ctx[2],
                id => g.gr_global_size[id as usize],
            };
            if gva[i] != 0 && size != 0 {
                let size = size.next_power_of_two();
                gva[i] = fw::align_up(va, size);
                va = gva[i] + size;
            }
        }
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let fail = |g: &Ga10xGpu, what: &'static [u8], st: u32| {
        ga10x_gsp::error(g.pci, what, u64::from(st), 0, 0, 0);
        Err(ga10x_gsp::EIO)
    };
    // client (NV0000_ALLOC_PARAMETERS: hClient, processID), device, subdevice, VA space
    {
        let p = &mut pb.get()[..120];
        fw::wr32(p, 0, GOLD_CLIENT).map_err(|_| EINVAL)?;
        fw::wr32(p, 4, u32::MAX).map_err(|_| EINVAL)?;
        // from here GSP-RM may have the client (a transport error leaves that open); a refusal says it has not
        *client = true;
        let st = g.rm_alloc(GOLD_CLIENT, 0, GOLD_CLIENT, 0, p)?;
        if st != 0 {
            *client = false;
            return fail(g, b"golden: client (status)\0", st);
        }
    }
    for (parent, object, class, len) in [
        (GOLD_CLIENT, GOLD_DEVICE, 0x80u32, 0x38usize),
        (GOLD_DEVICE, GOLD_SUBDEV, 0x2080, 4),
        (GOLD_DEVICE, GOLD_VAS, 0x90f1, 0x38),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        let st = g.rm_alloc(GOLD_CLIENT, parent, object, class, p)?;
        if st != 0 {
            return fail(g, b"golden: device / subdevice / VA space (status)\0", st);
        }
    }
    let (st, root) = vas_kernel_side(g, GOLD_CLIENT, GOLD_DEVICE, GOLD_VAS, 0)?;
    if st != 0 {
        return fail(g, b"golden: VA space directories (status)\0", st);
    }
    // the buffers at their VAs, 4 KiB pages in the space's tables
    for i in 0..9 {
        if gva[i] == 0 {
            continue;
        }
        let (pa, sz, sys) = match GID[i] {
            0 => (main, ctx[0], false),
            2 => (patch, ctx[2], false),
            id => (
                g.gr_global_pa[id as usize],
                g.gr_global_size[id as usize],
                id == 9,
            ),
        };
        let mut off = 0u64;
        while off < sz && pa != 0 {
            g.mem.map4k(root, gva[i] + off, pa + off, sys)?;
            off += 0x1000;
        }
    }
    g.mem.tlb_invalidate(0)?;
    // the channel (as NVIDIA's: GPFIFO none, 0x20 entries, flags PAGE_FIXED + ChID, PRIVILEGED; engine GR0)
    {
        let l = channel_layout(g);
        let p = &mut pb.get()[..l.bytes];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x10, 0x20).map_err(e)?;
        fw::wr32(
            p,
            0x14,
            (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8 | (1 << 5),
        )
        .map_err(e)?;
        fw::wr32(p, 0x1c, GOLD_VAS).map_err(e)?;
        fw::wr32(p, l.engine_type, 1).map_err(e)?;
        put_memdesc(p, l.instance_mem, inst, 0x1000, 2, 1)?;
        put_memdesc(p, l.userd_mem, userd, 0x200, 2, 1)?;
        put_memdesc(p, l.ramfc_mem, inst, 0x200, 2, 1)?;
        put_memdesc(p, l.mthdbuf_mem, mthd, mthd_size, 1, 0)?;
        fw::wr32(p, l.h_phys_channel_group, GOLD_GROUP).map_err(e)?;
        fw::wr32(p, l.internal_flags, 0x16).map_err(e)?; // PRIVILEGE KERNEL, notifiers NONE
        fw::wr32(p, l.process_id, unsafe { nv_rs_os_tgid() }).map_err(e)?;
        let st = g.rm_alloc(GOLD_CLIENT, GOLD_DEVICE, GOLD_CHAN, chan_class, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: channel (chid, instance, root, status)\0",
            u64::from(chid),
            inst,
            root,
            u64::from(st),
        );
        if st != 0 {
            return fail(g, b"golden: channel (status)\0", st);
        }
    }
    // PROMOTE_CTX on the subdevice: hChanClient, hObject = the channel; entries with VAs
    {
        let p = &mut pb.get()[..0x230];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?;
        fw::wr32(p, 0x0c, GOLD_CLIENT).map_err(e)?;
        fw::wr32(p, 0x10, GOLD_CHAN).map_err(e)?;
        let mut n = 0usize;
        for i in 0..9 {
            let id = GID[i];
            let (pa, sz) = match id {
                0 => (main, ctx[0]),
                2 => (patch, ctx[2]),
                id => (g.gr_global_pa[id as usize], g.gr_global_size[id as usize]),
            };
            if pa == 0 {
                continue;
            }
            let o = 0x30 + 0x20 * n;
            if matches!(id, 0 | 2 | 9 | 10 | 11) {
                fw::wr64(p, o, pa).map_err(e)?;
                fw::wr64(p, o + 0x10, sz).map_err(e)?;
                fw::wr32(p, o + 0x18, if id == 9 { 5 } else { 4 }).map_err(e)?;
                fw::wr8(p, o + 0x1e, 1).map_err(e)?;
            }
            fw::wr64(p, o + 0x08, gva[i]).map_err(e)?;
            fw::wr16(p, o + 0x1c, id).map_err(e)?;
            fw::wr8(p, o + 0x1f, u8::from(gva[i] == 0)).map_err(e)?;
            n += 1;
        }
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        let st = g.rm_control(GOLD_CLIENT, GOLD_SUBDEV, 0x2080_012b, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: promote (buffers, status)\0",
            n as u64,
            u64::from(st),
            0,
            0,
        );
        if st != 0 {
            return fail(g, b"golden: promote (status)\0", st);
        }
    }
    // the 3D object: GSP-RM captures the golden context
    let st = g.rm_alloc(GOLD_CLIENT, GOLD_CHAN, GOLD_GR, gr_class, &mut [])?;
    ga10x_gsp::note(
        g.pci,
        b"golden: 3D class (class, status)\0",
        u64::from(gr_class),
        u64::from(st),
        0,
        0,
    );
    if st != 0 {
        return fail(g, b"golden: 3D class (status)\0", st);
    }
    g.golden_done = true;
    g.gr_global_init = true;
    Ok(())
}

/// Maps `[0..size)` of physical memory at `pa` into `root` at `va` in 4 KiB pages with explicit
/// MMU v2 `PRIVILEGE` / `READ_ONLY` protection bits.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn map_ctx_buf(
    g: &mut Ga10xGpu,
    root: u64,
    va: u64,
    pa: u64,
    sz: u64,
    sys: bool,
    priv_only: bool,
    read_only: bool,
) -> Result<(), i32> {
    let mut off = 0u64;
    while off < sz && pa != 0 {
        g.mem
            .map4k_flags(root, va + off, pa + off, sys, 0, priv_only, read_only)?;
        off += 0x1000;
    }
    Ok(())
}

/// A GR object (compute / 3D / 2D / I2M) under a channel: promotes the group's GR context buffers
/// (`NV2080_CTRL_CMD_GPU_PROMOTE_CTX` 0x2080012b on the client's subdevice) before the group's first
/// GR object. For externally owned UVM VA spaces (CUDA), buffers are promoted `bNonmapped = 1`. For
/// kernel-managed RM VA spaces (Vulkan/OpenGL), per-TSG and global GR buffers (`MAIN`, `PM`, `PATCH`,
/// `BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`, `RTV_CB_GLOBAL`, `FECS_EVENT`, `UNRESTRICTED_PRIV_ACCESS_MAP`)
/// are mapped into the channel's GPU VA space and promoted with their GPU VAs (matching 580.126.09
/// `kgrobjGetPromoteIds_FWCLIENT` + `kgrctxPreparePromoteCtxBuffer`).
#[inline(never)]
pub(crate) fn gr_object_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let tsg_handle = g.objs.chan[c].tsg;
    let ch_vas = g.objs.chan[c].vas;
    let t = if tsg_handle == 0 {
        let implicit_tsg = 0x5a00_0000u32 | (g.objs.chan[c].chid & 0xfff);
        let ts = g
            .objs
            .tsg
            .iter()
            .position(|x| x.handle == 0)
            .ok_or(ENOSPC)?;
        let lt = &mut g.objs.tsg[ts];
        lt.client = client;
        lt.handle = implicit_tsg;
        lt.implicit = true;
        lt.privileged = g.objs.chan[c].privileged;
        lt.engine = g.objs.chan[c].engine;
        lt.vas = ch_vas;
        lt.mthd = [0, 0];
        lt.mthd_size = 0;
        lt.ctx_promoted = false;
        lt.ctx = [0; 3];
        lt.ctx_size = [0; 3];
        lt.ctx_map_root = 0;
        lt.ctx_map_va = [0; 3];
        lt.ctx_map_len = [0; 3];
        lt.subctx = 0;
        g.objs.note_tsg_used(ts);
        g.objs.chan[c].tsg = implicit_tsg;
        g.objs.chan[c].internal_tsg_slot = (ts + 1) as u16;
        ts
    } else if g.objs.chan[c].internal_tsg_slot != 0 {
        let ts = (g.objs.chan[c].internal_tsg_slot - 1) as usize;
        if ts < MAX_TSG && g.objs.tsg[ts].handle != 0 && g.objs.tsg[ts].client == client {
            ts
        } else {
            return Err(EINVAL);
        }
    } else {
        g.objs.tsg(client, tsg_handle).ok_or(EINVAL)?
    };
    // Ok also when the golden context is in place and only the cleanup of its attempt is pending
    if !g.golden_done || g.golden_held.held {
        if let Err(e) = golden(g) {
            ga10x_gsp::error(g.pci, b"golden context (error)\0", e as u64, 0, 0, 0);
            return Ok(if e == ENOMEM {
                ST_NO_MEMORY
            } else {
                ST_INVALID_STATE
            });
        }
    }
    if !g.objs.tsg[t].ctx_promoted {
        let ctx = g.ctx_sizes();
        let mut pa = [0u64; 3];
        for k in 0..3 {
            let Some(a) = g.mem.alloc(ctx[k], 0x1000) else {
                for (a, sz) in pa.into_iter().zip(ctx) {
                    if a != 0 {
                        g.mem.free(a, sz);
                    }
                }
                return Ok(ST_NO_MEMORY);
            };
            pa[k] = a;
        }
        let mut pb = match crate::ga10x_mem::params(0x230) {
            Ok(pb) => pb,
            Err(err) => {
                for k in 0..3 {
                    g.mem.free(pa[k], ctx[k]);
                }
                return Err(err);
            }
        };
        let p = &mut pb.get()[..0x230];
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?; // engineType GR0
        fw::wr32(p, 0x0c, client).map_err(e)?; // hChanClient
        fw::wr32(p, 0x10, parent).map_err(e)?; // hObject: the channel
        let mut n = 0usize;
        let mut mapped_root = 0u64;
        let mut mapped_va = [0u64; 3];
        let mut mapped_len = [0u64; 3];
        if let Some(root) = vas_root(g, client, ch_vas) {
            // Kernel-managed RM VA space (Vulkan/OpenGL): map & promote all 3D/2D/compute GR buffers
            // in the reserved top-of-47-bit region (`KERNEL_CTX_VA_START..=KERNEL_CTX_VA_END`).
            // Global buffers (3..=6, 9, 10/11) share fixed VAs at `KERNEL_CTX_VA_START`; per-TSG buffers
            // (0, 1, 2) get unique TSG-slot-indexed VAs so multiple TSGs sharing one VA space never collide.
            const IDS: [u16; 10] = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11];
            const STRIDE: u64 = 0x0200_0000;
            // the attribute CB of a GB205 is 50 MiB, and must be aligned to its size
            const GLOBAL_STRIDE: u64 = 0x1000_0000;
            const TSG_STRIDE: u64 = 0x0600_0000;
            // every channel group's buffers stay below the Falcon context VAs
            const _: () =
                assert!(KERNEL_CTX_TSG_VA_BASE + MAX_TSG as u64 * TSG_STRIDE <= FLCN_CTX_VA_BASE);
            mapped_root = root;
            let privileged = g.objs.chan[c].privileged;
            for (slot_idx, &id) in IDS.iter().enumerate() {
                let (buf_pa, buf_sz, sys, init_buf) = match id {
                    0 => (pa[0], ctx[0], false, true),
                    1 => (pa[1], ctx[1], false, true),
                    2 => (pa[2], ctx[2], false, true),
                    9 => (
                        g.gr_global_pa[9],
                        g.gr_global_size[9],
                        true,
                        !g.gr_global_init,
                    ),
                    10 | 11 => (
                        g.gr_global_pa[id as usize],
                        g.gr_global_size[id as usize],
                        false,
                        !g.gr_global_init,
                    ),
                    _ => (
                        g.gr_global_pa[id as usize],
                        g.gr_global_size[id as usize],
                        false,
                        false,
                    ),
                };
                if buf_pa == 0 || buf_sz == 0 {
                    continue;
                }
                // Privileged channels map UNRESTRICTED_PRIV_ACCESS_MAP (11) and leave
                // PRIV_ACCESS_MAP (10) unmapped; non-privileged channels map PRIV_ACCESS_MAP
                // (10) and leave UNRESTRICTED_PRIV_ACCESS_MAP (11) unmapped (exact 580.178.04
                // `kgrctxMapGlobalCtxBuffer` / `kgrctxPromoteCtx`).
                let mapped = if privileged { id != 10 } else { id != 11 };
                if !mapped && !init_buf {
                    continue;
                }
                let va = if !mapped {
                    0
                } else if id < 3 {
                    KERNEL_CTX_TSG_VA_BASE + (t as u64) * TSG_STRIDE + u64::from(id) * STRIDE
                } else {
                    KERNEL_CTX_VA_START + (slot_idx as u64) * GLOBAL_STRIDE
                };
                if mapped {
                    // Kernel/shared GR context buffers must never be writable (or accessible) by
                    // unprivileged GPU shaders (580.126.09 `kgrctxMapGlobalCtxBuffer`): mark all
                    // GR context buffers privileged (`NV_MMU_VER2_PTE_PRIVILEGE_TRUE`), and mark
                    // `PRIV_ACCESS_MAP` (10) / `UNRESTRICTED_PRIV_ACCESS_MAP` (11) / FECS (9) read-only.
                    let read_only = matches!(id, 7 | 9 | 10 | 11);
                    if let Err(err) = map_ctx_buf(g, root, va, buf_pa, buf_sz, sys, true, read_only)
                    {
                        if id < 3 {
                            mapped_va[id as usize] = va;
                            mapped_len[id as usize] = buf_sz;
                        }
                        unmap_ctx_bufs(g, mapped_root, &mapped_va, &mapped_len);
                        for k in 0..3 {
                            g.mem.free(pa[k], ctx[k]);
                        }
                        return Err(err);
                    }
                    if id < 3 {
                        mapped_va[id as usize] = va;
                        mapped_len[id as usize] = buf_sz;
                    }
                }
                let o = 0x30 + 0x20 * n;
                if init_buf {
                    fw::wr64(p, o, buf_pa).map_err(e)?;
                    fw::wr64(p, o + 0x10, buf_sz).map_err(e)?;
                    fw::wr32(p, o + 0x18, if id == 9 { 5 } else { 4 }).map_err(e)?;
                    fw::wr8(p, o + 0x1e, 1).map_err(e)?; // bInitialize
                }
                fw::wr64(p, o + 0x08, va).map_err(e)?; // gpuVirtAddr
                fw::wr16(p, o + 0x1c, id).map_err(e)?; // bufferId
                fw::wr8(p, o + 0x1f, u8::from(!mapped)).map_err(e)?; // bNonmapped
                n += 1;
            }
            g.fb_flush()?;
            g.mem.tlb_invalidate(root)?;
        } else {
            // Externally owned UVM VA space (CUDA): initialize per-TSG buffers as bNonmapped.
            for k in 0..3 {
                let o = 0x30 + 0x20 * k;
                fw::wr64(p, o, pa[k]).map_err(e)?;
                fw::wr64(p, o + 0x10, ctx[k]).map_err(e)?;
                fw::wr32(p, o + 0x18, 4).map_err(e)?; // physAttr
                fw::wr16(p, o + 0x1c, k as u16).map_err(e)?; // MAIN, PM, PATCH
                fw::wr8(p, o + 0x1e, 1).map_err(e)?; // bInitialize
                fw::wr8(p, o + 0x1f, 1).map_err(e)?; // bNonmapped
            }
            n = 3;
            if !g.gr_global_init {
                for id in [9u16, 10, 11] {
                    let g_pa = g.gr_global_pa[id as usize];
                    if g_pa == 0 {
                        continue;
                    }
                    let o = 0x30 + 0x20 * n;
                    fw::wr64(p, o, g_pa).map_err(e)?;
                    fw::wr64(p, o + 0x10, g.gr_global_size[id as usize]).map_err(e)?;
                    fw::wr32(p, o + 0x18, if id == 9 { 5 } else { 4 }).map_err(e)?;
                    fw::wr16(p, o + 0x1c, id).map_err(e)?;
                    fw::wr8(p, o + 0x1e, 1).map_err(e)?;
                    fw::wr8(p, o + 0x1f, 1).map_err(e)?;
                    n += 1;
                }
            }
        }
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        let st = g.rm_control(client, subdevice, 0x2080_012b, p);
        if st != Ok(0) {
            ga10x_gsp::error(
                g.pci,
                b"gr_object_alloc: promote failed (class, n, vas, status)\0",
                u64::from(class),
                n as u64,
                u64::from(ch_vas),
                u64::from(st.unwrap_or(u32::MAX)),
            );
            unmap_ctx_bufs(g, mapped_root, &mapped_va, &mapped_len);
            for k in 0..3 {
                g.mem.free(pa[k], ctx[k]);
            }
            return st;
        }
        g.gr_global_init = true;
        g.objs.tsg[t].ctx_promoted = true;
        g.objs.tsg[t].ctx = pa;
        g.objs.tsg[t].ctx_size = ctx;
        g.objs.tsg[t].ctx_map_root = mapped_root;
        g.objs.tsg[t].ctx_map_va = mapped_va;
        g.objs.tsg[t].ctx_map_len = mapped_len;
    }
    g.rm_alloc(client, parent, object, class, params)
}

fn media_eng_desc(nv2080_engine: u32) -> Option<u32> {
    fw::media_eng_desc(nv2080_engine)
}

/// Queries (and caches) `NV2080_CTRL_CMD_GPU_GET_CONSTRUCTED_FALCON_INFO` (`0x208001b0`) from
/// GSP-RM to obtain the exact `ctxBufferSize` for a Falcon engine descriptor (`gpu.c:5350`).
#[inline(never)]
fn falcon_ctx_buffer_size(g: &mut Ga10xGpu, eng_desc: u32) -> Result<u32, i32> {
    if !g.objs.flcn_loaded {
        let mut pb = crate::ga10x_mem::params(0x504)?;
        let p = &mut pb.get()[..0x504];
        let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
        let st = g.rm_control(ic, is, 0x2080_01b0, p)?;
        if st == 0 {
            let count = (fw::rd32(p, 0).unwrap_or(0) as usize).min(32);
            for i in 0..count {
                let off = 4 + i * 20;
                g.objs.flcn_desc[i] = fw::rd32(p, off).unwrap_or(0);
                g.objs.flcn_ctx_size[i] = fw::rd32(p, off + 8).unwrap_or(0);
            }
            g.objs.flcn_count = count;
            g.objs.flcn_loaded = true;
        } else {
            return Ok(0);
        }
    }
    for i in 0..g.objs.flcn_count {
        if g.objs.flcn_desc[i] == eng_desc {
            return Ok(g.objs.flcn_ctx_size[i]);
        }
    }
    Ok(0)
}

/// Per-ChID stride (1 MiB) in the kernel-reserved Falcon context VA window.
const FLCN_CTX_VA_BASE: u64 = 0x0000_00f8_0000_0000;
const FLCN_CTX_VA_STRIDE: u64 = 0x0010_0000;

/// Video/media Falcon object (`NVC*B7_VIDEO_ENCODER`, `NVC*B0_VIDEO_DECODER`, `NVC*D1_VIDEO_NVJPG`,
/// `NVC*FA_VIDEO_OFA`) under a channel: mirrors `msencctxConstructHal_KERNEL` /
/// `nvdecctxConstructHal_KERNEL` -> `kflcnAllocContext_IMPL` (`kernel_falcon.c:279`):
/// allocates a zeroed Falcon context buffer of `ctxBufferSize`, maps it into the channel's
/// kernel-managed VA space (or promotes physical address when externally owned), calls
/// `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`0x2080012b`), and forwards `GSP_RM_ALLOC`.
#[inline(never)]
pub(crate) fn media_object_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let (chid, eng_type, chan_vas, has_ctx) = {
        let ch = &g.objs.chan[c];
        (ch.chid, ch.engine, ch.vas, ch.flcn_ctx_pa != 0)
    };
    let eng_desc = media_eng_desc(eng_type);
    let ctx_size = match eng_desc {
        Some(d) => falcon_ctx_buffer_size(g, d)?,
        None => 0,
    };
    if ctx_size != 0 && !has_ctx {
        let sz = fw::align_up(u64::from(ctx_size), 0x1000);
        if sz > FLCN_CTX_VA_STRIDE {
            return Ok(ST_OUT_OF_RANGE);
        }
        let Some(pa) = g.mem.alloc(sz, 0x1000) else {
            return Ok(ST_NO_MEMORY);
        };
        let vas_root = vas_root(g, client, chan_vas).unwrap_or(0);
        let mut va = 0u64;
        let mut pb = match crate::ga10x_mem::params(0x230) {
            Ok(b) => b,
            Err(e) => {
                g.mem.free(pa, sz);
                return Err(e);
            }
        };
        let p = &mut pb.get()[..0x230];
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, eng_type).map_err(e)?;
        fw::wr32(p, 0x04, client).map_err(e)?;
        fw::wr32(p, 0x08, chid).map_err(e)?;
        fw::wr32(p, 0x0c, client).map_err(e)?;
        fw::wr32(p, 0x10, parent).map_err(e)?;
        fw::wr64(p, 0x20, u64::from(ctx_size)).map_err(e)?;
        if vas_root != 0 {
            va = FLCN_CTX_VA_BASE + (u64::from(chid) * FLCN_CTX_VA_STRIDE);
            let mut off = 0u64;
            while off < sz {
                if let Err(err) = g.mem.map4k(vas_root, va + off, pa + off, false) {
                    let mut u = 0u64;
                    while u < off {
                        g.mem.unmap4k(vas_root, va + u);
                        u += 0x1000;
                    }
                    g.mem.free(pa, sz);
                    return Err(err);
                }
                off += 0x1000;
            }
            let _ = g.mem.tlb_invalidate(vas_root);
            fw::wr64(p, 0x18, va).map_err(e)?;
            fw::wr32(p, 0x28, 0).map_err(e)?;
        } else {
            fw::wr32(p, 0x28, 1).map_err(e)?;
            fw::wr64(p, 0x30, pa).map_err(e)?;
            fw::wr64(p, 0x40, sz).map_err(e)?;
            fw::wr32(p, 0x48, 4).map_err(e)?;
            fw::wr16(p, 0x4c, 0).map_err(e)?;
            fw::wr8(p, 0x4e, 1).map_err(e)?;
            fw::wr8(p, 0x4f, 1).map_err(e)?;
        }
        let st = g.rm_control(client, subdevice, 0x2080_012b, p);
        if st != Ok(0) {
            if vas_root != 0 {
                let mut off = 0u64;
                while off < sz {
                    g.mem.unmap4k(vas_root, va + off);
                    off += 0x1000;
                }
                let _ = g.mem.tlb_invalidate(vas_root);
            }
            g.mem.free(pa, sz);
            return st;
        }
        // Retained on the channel until `chan_release` (even if `rm_alloc` below fails)
        // because GSP-RM now holds the promoted context reference for the channel's lifetime.
        let ch = &mut g.objs.chan[c];
        ch.flcn_ctx_pa = pa;
        ch.flcn_ctx_va = va;
        ch.flcn_ctx_size = sz;
    }
    g.rm_alloc(client, parent, object, class, params)
}

// ---- channel queries and controls the kernel side answers ----
/// A channel of `client` whose USERD or error notifier is the client's memory object `memory`: `(channel, group)`.
pub(crate) fn channel_using_memory(g: &Ga10xGpu, client: u32, memory: u32) -> Option<(u32, u32)> {
    g.objs.find_channel_using_memory(client, memory)
}

/// `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` (0xc36f010a):
/// Kernel-side only on GSP-RM (mirrors `kchannelCtrlCmdGpfifoSetWorkSubmitTokenNotifIndex_IMPL` +
/// `kchannelUpdateWorkSubmitTokenNotifIndex_IMPL` in 580.126.09 `kernel_channel.c`).
#[inline(never)]
pub(crate) fn set_work_submit_token_notif_index(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    index: u32,
) -> u32 {
    let Some(c) = g.objs.live_chan(client, object) else {
        return ST_OBJECT_NOT_FOUND;
    };
    // Clobbering slot 0 (NV_CHANNELGPFIFO_NOTIFICATION_TYPE_ERROR) is illegal.
    if index == 0 {
        return ST_INVALID_ARGUMENT;
    }
    let Some(needed) = u64::from(index)
        .checked_add(1)
        .and_then(|n| n.checked_mul(16))
    else {
        return ST_OUT_OF_RANGE;
    };
    let ch = g.objs.chan[c];
    if ch.err_mem == 0 || ch.err_size == 0 {
        return ST_OBJECT_NOT_FOUND;
    }
    if ch.err_size < needed {
        return ST_OUT_OF_RANGE;
    }
    g.objs.chan[c].notif_index = index;
    0
}

#[inline(never)]
pub(crate) fn channel_chid(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.live_chan(client, object)?;
    Some(g.objs.chan[c].chid)
}

#[inline(never)]
pub(crate) fn channel_engine(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.chan(client, object)?;
    Some(g.objs.chan[c].engine)
}

/// Marks channel slot(s) whose host mirror was dropped after an unconfirmed GSP-RM free as
/// ineligible for host-side control lookup and TSG error-notifier fan-out, while retaining
/// firmware-owned backing resources until `client_free`/`release_all`.
#[inline(never)]
pub(crate) fn retire_channels_host(g: &mut Ga10xGpu, client: u32, object: Option<u32>) {
    for c in &mut g.objs.chan[..g.objs.chan_end] {
        if c.handle != 0 && c.client == client && object.is_none_or(|h| c.handle == h) {
            c.host_retired = true;
        }
    }
}

pub(crate) fn ptimer(g: &Ga10xGpu) -> u64 {
    #[cfg(test)]
    if g.mem.regs.0.is_null() {
        return 0;
    }
    let r = g.mem.regs;
    loop {
        let hi = r.rd(0x9410);
        let lo = r.rd(0x9400);
        if r.rd(0x9410) == hi {
            return u64::from(hi) << 32 | u64::from(lo);
        }
    }
}


/// Builds the `NV_VIRTUAL_FUNCTION_DOORBELL` work-submit token for `(runlist, chid)` across
/// Turing through Blackwell (`kfifoGenerateWorkSubmitTokenHal_{TU102,GA100,GB100,GB202}`).
pub(crate) fn work_submit_token_for(g: &Ga10xGpu, runlist: u8, chid: u32) -> u32 {
    // Same encoder as `work_submit_token`; the scrubber already knows its runlist id.
    nv_rs_core::gpu::gsp_engine_topology::DoorbellPolicy::for_existing_boot(g.boot_id())
        .encode(runlist, chid)
}

fn chan_engine_nv2080(g: &mut Ga10xGpu, c: usize) -> Option<u32> {
    let ch = g.objs.chan[c];
    if let Some(t) = g.objs.chan_tsg(c) {
        Some(if g.objs.tsg[t].engine != 0 {
            g.objs.tsg[t].engine
        } else {
            1
        })
    } else if ch.tsg != 0 {
        None
    } else if ch.engine != 0 {
        Some(ch.engine)
    } else {
        Some(1)
    }
}

fn write_notifier_slot(
    g: &Ga10xGpu,
    ch: &Chan,
    slot: u64,
    rec: &[u8; fw::NV_NOTIFICATION_BYTES],
) -> u32 {
    let need = fw::NV_NOTIFICATION_BYTES as u64;
    let Some(slot_off) = slot.checked_mul(need) else {
        return ST_OBJECT_NOT_FOUND;
    };
    let Some(end) = slot_off.checked_add(need) else {
        return ST_OBJECT_NOT_FOUND;
    };
    if ch.err_mem == 0 || ch.err_size < end {
        return ST_OBJECT_NOT_FOUND;
    }
    if ch.err != 0
        && let Some(base) = ch.err_off.checked_add(slot_off)
        && base.checked_add(need).is_some()
    {
        let gpu_id = unsafe { nv_rs_pci_gpu_id(g.mem.regs.0) };
        let (prefix_len, tail_len) = fw::notifier_prefix_tail(base);
        let st =
            unsafe { nv_rs_rmapi_os_kernel_write(gpu_id, ch.err, base, rec.as_ptr(), prefix_len) };
        if st != 0 {
            return st;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        return unsafe {
            nv_rs_rmapi_os_kernel_write(
                gpu_id,
                ch.err,
                base + prefix_len as u64,
                rec[prefix_len..].as_ptr(),
                tail_len,
            )
        };
    }
    if ch.err_vram
        && ch.err_pa != 0
        && let Some(pa) = ch.err_pa.checked_add(slot_off)
        && pa.checked_add(need).is_some()
    {
        return match fw::write_vram_notification_ordered(
            |addr| g.mem.try_rd32(addr),
            |addr, word| g.mem.try_wr32(addr, word),
            pa,
            rec,
        ) {
            Ok(()) => 0,
            Err(_) => ST_INVALID_STATE,
        };
    }
    ST_OBJECT_NOT_FOUND
}

fn write_error_notifier_slot0(
    g: &Ga10xGpu,
    ch: &Chan,
    rec: &[u8; fw::NV_NOTIFICATION_BYTES],
) -> u32 {
    write_notifier_slot(g, ch, 0, rec)
}

fn set_error_notifier_with(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    each_in_tsg: bool,
    mut sample_time: impl FnMut(&Ga10xGpu) -> u64,
    mut write_slot: impl FnMut(&Ga10xGpu, &Chan, &[u8; fw::NV_NOTIFICATION_BYTES]) -> u32,
    mut on_write: impl FnMut(&Ga10xGpu, u32, u64) -> u32,
) -> u32 {
    let Some(c) = g.objs.live_chan(client, object) else {
        return ST_OBJECT_NOT_FOUND;
    };
    let engine = chan_engine_nv2080(g, c).unwrap_or(1);
    let (ch_client, ch_tsg, ch_err_ctxdma, ch_err_ctxdma_id) = (
        g.objs.chan[c].client,
        g.objs.chan[c].tsg,
        g.objs.chan[c].err_ctxdma,
        g.objs.chan[c].err_ctxdma_id,
    );
    if each_in_tsg && ch_tsg != 0 {
        // Traverse live TSG members in membership insertion order (`alloc_seq`), matching stock
        // `kfifoChannelListAppend` + `krcErrorSetNotifier_IMPL` (`pChanList->pHead -> pNext`).
        let mut prev_seq = 0u64;
        let mut notify_err = 0u32;
        loop {
            let mut next: Option<(u64, usize)> = None;
            for i in 0..g.objs.chan_end {
                let member = &g.objs.chan[i];
                if member.handle != 0
                    && !member.host_retired
                    && member.client == ch_client
                    && member.tsg == ch_tsg
                    && member.alloc_seq > prev_seq
                    && next.is_none_or(|(best_seq, _)| member.alloc_seq < best_seq)
                {
                    next = Some((member.alloc_seq, i));
                }
            }
            let Some((seq, idx)) = next else {
                break;
            };
            let member = &g.objs.chan[idx];
            // Stock `krcErrorSetNotifier_IMPL` invokes the notifier writer per TSG member,
            // sampling PTIMER independently inside each member's write (`method_notification.c`).
            let rec = fw::error_notifier_record(sample_time(g), engine);
            let st = write_slot(g, member, &rec);
            if st != 0 {
                return if notify_err != 0 { notify_err } else { st };
            }
            if member.err_ctxdma != 0 {
                let notify_st = on_write(g, member.err_ctxdma, member.err_ctxdma_id);
                if notify_st != 0 && notify_err == 0 {
                    notify_err = notify_st;
                }
            }
            prev_seq = seq;
        }
        notify_err
    } else {
        let rec = fw::error_notifier_record(sample_time(g), engine);
        let st = write_slot(g, &g.objs.chan[c], &rec);
        if st == 0 && ch_err_ctxdma != 0 {
            return on_write(g, ch_err_ctxdma, ch_err_ctxdma_id);
        }
        st
    }
}

/// `NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER` (`0xa06f_0108`): CPU-RM only on GSP-RM
/// (`kchannelCtrlCmdSetErrorNotifier_IMPL` -> `krcErrorSetNotifier_IMPL` in 580.178.04 & 620.73.04).
/// Writes slot 0 (`ROBUST_CHANNEL_GR_EXCEPTION`, engine type, status `0xffff`) of the channel's
/// error notifier, or of every channel in its explicit TSG when `each_in_tsg` is set; stops on
/// the first channel without a valid error notifier with `NV_ERR_OBJECT_NOT_FOUND`.
#[inline(never)]
pub(crate) fn set_error_notifier(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    each_in_tsg: bool,
    on_write: impl FnMut(&Ga10xGpu, u32, u64) -> u32,
) -> u32 {
    set_error_notifier_with(
        g,
        client,
        object,
        each_in_tsg,
        ptimer,
        write_error_notifier_slot0,
        on_write,
    )
}

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN`: `NV_CTRL_VF_DOORBELL` RUNLIST_ID (22:16) | VECTOR (11:0) = ChID
/// (`kfifoGenerateWorkSubmitTokenHal_GA100`). As `kchannelNotifyWorkSubmitToken`, the token also goes into the
/// channel's error notifier, `NvNotification` slot `token_notif_idx` (default 1 =
/// `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN`):
/// timeStamp (PTIMER ns), info32 = token, info16 = 0, status = IN_PROGRESS | 0x7fff, the status written last. libcuda
/// reads the token there and rings the doorbell only once it has it.
#[inline(never)]
pub(crate) fn work_submit_token(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
) -> Result<Option<u32>, u32> {
    let Some(c) = g.objs.live_chan(client, object) else {
        return if g.objs.chan(client, object).is_some() {
            Err(ST_OBJECT_NOT_FOUND)
        } else {
            Ok(None)
        };
    };
    let ch = g.objs.chan[c];
    let Some(engine_nv2080) = chan_engine_nv2080(g, c) else {
        return Ok(None);
    };
    let policy = nv_rs_core::gpu::gsp_engine_topology::DoorbellPolicy::for_existing_boot(g.boot_id());
    let Some(token) = g
        .engine_topology()
        .work_submit_token(policy, engine_nv2080, ch.chid)
    else {
        return Ok(None);
    };
    let slot = u64::from(ch.notif_index.max(1));
    let notif_off = slot * 16;
    if ch.err_mem != 0
        && notif_off
            .checked_add(16)
            .is_some_and(|end| end <= ch.err_size)
        && ((ch.err != 0 && ch.err_off.checked_add(notif_off + 16).is_some())
            || (ch.err_vram && ch.err_pa != 0 && ch.err_pa.checked_add(notif_off + 16).is_some()))
    {
        // NvNotification slot `notif_index` at `err_off`: timeStamp, info32, then info16 + status (written last)
        let ns = ptimer(g);
        let mut rec = [0u8; fw::NV_NOTIFICATION_BYTES];
        let _ = fw::wr64(&mut rec, 0, ns);
        let _ = fw::wr32(&mut rec, 8, token);
        let _ = fw::wr32(&mut rec, 12, 0xffff_0000);
        let st = write_notifier_slot(g, &g.objs.chan[c], slot, &rec);
        if st != 0 {
            return Err(st);
        }
    }
    Ok(Some(token))
}

/// UVM stops a channel before it unmaps the channel's context buffers (`uvm_va_space_destroy` ->
/// `remove_gpu_va_space`). NVIDIA's UVM (`nvGpuOpsStopChannel`) sends `NVA06F_CTRL_CMD_STOP_CHANNEL` (0xa06f0112,
/// the caller's bImmediate: 580.178.04 nv_gpu_ops.c:10960; one NvBool, ctrla06fgpfifo.h:241-243) on the channel, then
/// for a GR channel `NV2080_CTRL_CMD_GPU_EVICT_CTX` (0x2080012c: engineType GR0, hClient, ChID 0, hChanClient, hObject;
/// 20 bytes) on its session's subdevice, so the engine saves the context while the buffers are still mapped. Here on
/// the channel's own client and subdevice (`channel_stop::gsp_stop_channel`). EVICT_CTX goes out whatever
/// STOP_CHANNEL returned, as in stock (each control is only `NV_ASSERT_OK`, nv_gpu_ops.c:10961-10988).
///
/// `Unconfirmed` when neither control was answered: nothing shows that GSP-RM finished the stop, and the integrated
/// UVM then keeps the channel's GPU VA space instead of unmapping it (`VaSpace::remove_gpu_va_space`). Logged once
/// here. A channel the kernel side no longer has was freed in GSP-RM (`obj_free` runs only after GSP-RM freed it):
/// `Stopped`.
#[inline(never)]
pub(crate) fn stop_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
    immediate: bool,
) -> ChannelStop {
    let Some(c) = g.objs.chan(client, handle) else {
        return ChannelStop::Stopped;
    };
    let ch = g.objs.chan[c];
    let engine = if ch.tsg != 0 {
        g.objs.chan_tsg(c).map_or(1, |t| {
            if g.objs.tsg[t].engine != 0 {
                g.objs.tsg[t].engine
            } else {
                1
            }
        })
    } else if ch.engine != 0 {
        ch.engine
    } else {
        1
    };
    // A STOP_CHANNEL whose reply wait timed out here (bImmediate = 0 may wait for a busy channel) does not skip
    // EVICT_CTX. GSP-RM answers in order (620.73.04 kernel_gsp.c:3957-3961, :1852-1854), so EVICT_CTX's reply
    // comes only after GSP-RM has finished the stop; the late STOP_CHANNEL reply is dropped as stale
    // (`Ga10xGsp::wait`).
    let r = channel_stop::gsp_stop_channel(
        &mut |object, cmd, p: &mut [u8]| g.rm_control(client, object, cmd, p),
        client,
        subdevice,
        handle,
        engine == 1,
        immediate,
    );
    let (st, st2) = (r.stop.unwrap_or(0), r.evict.map_or(0, |e| e.unwrap_or(0)));
    if st != 0 || st2 != 0 {
        ga10x_gsp::error(
            g.pci,
            b"stop channel: STOP_CHANNEL, EVICT_CTX status (handle)\0",
            u64::from(st),
            u64::from(st2),
            u64::from(handle),
            0,
        );
    }
    let outcome = r.outcome();
    if outcome == ChannelStop::Unconfirmed {
        let errno =
            |reply: Result<u32, i32>| reply.err().map_or(0, |e| u64::from(e.unsigned_abs()));
        ga10x_gsp::error(
            g.pci,
            b"stop channel: no answer to STOP_CHANNEL or EVICT_CTX, not confirmed stopped (errno, errno, handle)\0",
            errno(r.stop),
            r.evict.map_or(0, errno),
            u64::from(handle),
            0,
        );
    }
    outcome
}

/// UVM_REGISTER_CHANNEL: runlist, group index, and the context buffers UVM maps into the VA space, by PROMOTE_CTX
/// id (as NVIDIA's UVM bound them on this card: MAIN 0, PM 1, PATCH 2 of the group; BUNDLE_CB 3, PAGEPOOL 4,
/// ATTRIBUTE_CB 5, RTV_CB 6, FECS_EVENT 9 (system memory: bit 63 of the address), PRIV_ACCESS_MAP 10,
/// UNRESTRICTED_PRIV_ACCESS_MAP 11 of the GPU).
#[inline(never)]
pub(crate) fn channel_info(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    ids: &mut [u32; 12],
    pa: &mut [u64; 12],
    size: &mut [u64; 12],
) -> Option<(u32, u32, usize)> {
    let c = g.objs.chan(client, handle)?;
    let t = g.objs.chan_tsg(c)?;
    let tsg = g.objs.tsg[t];
    let runlist = g.engine_topology().uvm_runlist(if tsg.engine != 0 { tsg.engine } else { 1 });
    let mut k = 0usize;
    if tsg.ctx_promoted {
        for (id, sz) in [
            (0u32, fw::align_up(tsg.ctx_size[0], 0x1000)),
            (1, fw::align_up(tsg.ctx_size[1], 0x1000)),
            (2, fw::align_up(tsg.ctx_size[2], 0x1000)),
        ] {
            ids[k] = id;
            pa[k] = tsg.ctx[id as usize];
            size[k] = sz;
            k += 1;
        }
        for id in [3usize, 4, 5, 6, 9, 10, 11] {
            if g.gr_global_pa[id] == 0 {
                continue;
            }
            ids[k] = id as u32;
            pa[k] = g.gr_global_pa[id] | if id == 9 { 1 << 63 } else { 0 };
            size[k] = g.gr_global_size[id];
            k += 1;
        }
    }
    Some((runlist, t as u32, k))
}

/// The binding: PROMOTE_CTX with each buffer's GPU VA (bInitialize 0, bNonmapped 0) on the client's subdevice, as
/// NVIDIA's UVM `BindChannelResources` did (hChanClient = the channel's client, hObject = the channel).
#[inline(never)]
pub(crate) fn bind_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
    ids: &[u32],
    vas: &[u64],
) -> Result<u32, i32> {
    let n = ids.len().min(vas.len());
    if n > 16 {
        return Err(EINVAL);
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let p = &mut pb.get()[..0x230];
    let e = |_| EINVAL;
    fw::wr32(p, 0x00, 1).map_err(e)?;
    fw::wr32(p, 0x0c, client).map_err(e)?;
    fw::wr32(p, 0x10, handle).map_err(e)?;
    fw::wr32(p, 0x28, n as u32).map_err(e)?;
    for i in 0..n {
        fw::wr64(p, 0x30 + 0x20 * i + 0x08, vas[i]).map_err(e)?;
        fw::wr16(p, 0x30 + 0x20 * i + 0x1c, ids[i] as u16).map_err(e)?;
    }
    g.rm_control(client, subdevice, 0x2080_012b, p)
}

/// Controls whose answer NVIDIA's kernel side shapes from GSP-RM's: `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2`
/// (0x20800170: only the engines it exposes) and `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` (0x20802a0a: the exposed CEs
/// present, under 580 the first two non-GR CEs given SYSMEM_READ and SYSMEM_WRITE).
#[inline(never)]
pub(crate) fn kernel_view(g: &mut Ga10xGpu, cmd: u32, p: &mut [u8]) {
    if g.mem.info.engine_caps[0] == 0 {
        return;
    }
    if cmd == 0x2080_0170 && p.len() >= 4 {
        nv_rs_core::gpu::gsp_split_turing::filter_engine_list(g.mem.exposed_engines(), p);
    } else if cmd == 0x2080_2a0a && p.len() >= 0x88 {
        let engines = g.mem.exposed_engines();
        // Preserve the 580 assignment policy; GMC does not synthesize
        // SYSMEM_READ/WRITE flags. Existing firmware caps are authoritative.
        nv_rs_core::gpu::gsp_split_turing::filter_ce_caps(engines, !g.gmc(), p);
    }
}

/// `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (0x00801813 on the device: physAddress, numEntries, flags (APERTURE 1:0
/// 0 = video memory, 1 = coherent system; ALL_CHANNELS 3), hVASpace, chId, subDeviceId (instance + 1), pasid; 0x20
/// bytes; as NVIDIA's UVM: 4 PDE3 entries, or 2 PDE4 entries in MMU format version 3, flags 8, subDeviceId 1, pasid 0xffffffff).
#[inline(never)]
pub(crate) fn set_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
    root: u64,
    sysmem: bool,
) -> Result<u32, (i32, bool)> {
    let mut p = [0u8; 0x20];
    let e = |_| (EINVAL, false);
    fw::wr64(&mut p, 0, root).map_err(e)?;
    fw::wr32(&mut p, 0x08, if g.mem.v3 { 2 } else { 4 }).map_err(e)?;
    fw::wr32(&mut p, 0x0c, (1 << 3) | u32::from(sysmem)).map_err(e)?;
    fw::wr32(&mut p, 0x10, vas).map_err(e)?;
    fw::wr32(&mut p, 0x18, 1).map_err(e)?;
    fw::wr32(&mut p, 0x1c, u32::MAX).map_err(e)?;
    g.rm_page_directory_control(client, device, 0x0080_1813, &mut p)
}

/// `NV0080_CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY` (0x00801814: hVASpace, subDeviceId).
#[inline(never)]
pub(crate) fn unset_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
) -> Result<u32, (i32, bool)> {
    let mut p = [0u8; 8];
    fw::wr32(&mut p, 0, vas).map_err(|_| (EINVAL, false))?;
    fw::wr32(&mut p, 4, 1).map_err(|_| (EINVAL, false))?;
    g.rm_page_directory_control(client, device, 0x0080_1814, &mut p)
}

/// `NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO` for the CPU clocks, as NVIDIA's kernel side
/// (`subdevice_ctrl_timer_kernel.c`): GSP-RM cannot read them. Params (264 B): cpuClkId u8, sampleCount u8,
/// samples[16] { u64 cpuTime, u64 gpuTime } at +8. `None`: the GSP's own clock, GSP-RM answers.
#[inline(never)]
pub(crate) fn time_correlation(g: &mut Ga10xGpu, p: &mut [u8]) -> Option<u32> {
    if p.len() < 264 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let (id, n) = (p[0], usize::from(p[1]));
    if id >> 4 == 1 {
        return None;
    }
    if id >> 4 != 0 || n > 16 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let clock = match id & 0xf {
        1 => 1, // OSTIME: microseconds since the epoch
        2 => 2, // TSC
        3 => 3, // PLATFORM_API: CLOCK_MONOTONIC_RAW, ns
        _ => return Some(ST_NOT_SUPPORTED),
    };
    for i in 0..n {
        let o = 8 + 16 * i;
        if clock == 3 {
            // the GPU time between two CPU reads, the pair with the shortest gap of three
            let r = g.mem.regs;
            let (mut best, mut cpu, mut gpu) = (u64::MAX, 0u64, 0u64);
            for _ in 0..3 {
                let hi = r.rd(0x9410);
                let a = unsafe { nv_rs_os_cpu_clock(3) };
                let lo = r.rd(0x9400);
                let b = unsafe { nv_rs_os_cpu_clock(3) };
                if r.rd(0x9410) != hi || b < a {
                    continue;
                }
                if b - a < best {
                    best = b - a;
                    cpu = a + (b - a) / 2;
                    gpu = u64::from(hi) << 32 | u64::from(lo);
                }
            }
            if best == u64::MAX {
                cpu = unsafe { nv_rs_os_cpu_clock(3) };
                gpu = ptimer(g);
            }
            let _ = fw::wr64(p, o, cpu);
            let _ = fw::wr64(p, o + 8, gpu);
        } else {
            let _ = fw::wr64(p, o, unsafe { nv_rs_os_cpu_clock(clock) });
            let _ = fw::wr64(p, o + 8, ptimer(g));
        }
    }
    Some(0)
}

// ---- object lifetime ----

/// An object of the GPU went away in GSP-RM: its kernel-side state and memory go.
#[inline(never)]
pub(crate) fn obj_free(g: &mut Ga10xGpu, client: u32, object: u32) {
    if let Some(c) = g.objs.chan(client, object) {
        let internal_tsg_slot = g.objs.chan[c].internal_tsg_slot;
        chan_release(g, c);
        if internal_tsg_slot != 0 {
            let t = (internal_tsg_slot - 1) as usize;
            if t < MAX_TSG && g.objs.tsg[t].handle != 0 && g.objs.tsg[t].client == client {
                tsg_release(g, t);
            }
        }
    }
    if let Some(i) = g
        .objs
        .active_shares()
        .iter()
        .position(|s| s.handle == object && s.client == client)
    {
        share_release(g, i);
    }
    if let Some(t) = g.objs.tsg(client, object) {
        tsg_release(g, t);
    }
    release_kernel_vas(g, client, object);
}

/// A client went away in GSP-RM (with everything below it).
#[inline(never)]
pub(crate) fn client_free(g: &mut Ga10xGpu, client: u32) {
    for i in 0..g.objs.chan_end {
        if g.objs.chan[i].handle != 0 && g.objs.chan[i].client == client {
            chan_release(g, i);
        }
    }
    for i in 0..g.objs.share_end {
        if g.objs.share[i].handle != 0 && g.objs.share[i].client == client {
            share_release(g, i);
        }
    }
    for i in 0..g.objs.tsg_end {
        if g.objs.tsg[i].handle != 0 && g.objs.tsg[i].client == client {
            tsg_release(g, i);
        }
    }
    for i in 0..g.objs.vas_end {
        if !g.objs.vas[i].is_empty() && g.objs.vas[i].client == client {
            vas_release(g, i);
        }
    }
}

/// The GPU's GSP-RM session ends: all kernel-side object state goes.
#[inline(never)]
pub(crate) fn release_all(g: &mut Ga10xGpu) {
    for i in 0..g.objs.chan_end {
        if g.objs.chan[i].handle != 0 {
            chan_release(g, i);
        }
    }
    for i in 0..g.objs.tsg_end {
        if g.objs.tsg[i].handle != 0 {
            tsg_release(g, i);
        }
    }
    for i in 0..g.objs.share_end {
        if g.objs.share[i].handle != 0 {
            g.objs.share[i].handle = 0;
        }
    }
    g.objs.share_end = 0;
    for i in 0..g.objs.vas_end {
        if !g.objs.vas[i].is_empty() {
            vas_release(g, i);
        }
    }
    let unretired_n = g.objs.unretired_vas.len();
    for i in 0..unretired_n {
        let r = g.objs.unretired_vas.as_slice()[i].0;
        if r != 0 {
            g.objs.unretired_vas.as_mut_slice()[i] = (0, 0);
            free_space(g, r);
        }
    }
    g.objs.unretired_vas.clear_and_free();
    g.objs.unretired_vas_oom = false;
    let fecs = g.gr_global_pa[9];
    g.sys.free(fecs, g.gr_global_size[9]);
    g.gr_global_pa[9] = 0;
}

#[cfg(test)]
pub(crate) fn seed_test_channel(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    err_mem: u32,
    err_ctxdma: u32,
) {
    g.objs.chan[0].client = client;
    g.objs.chan[0].handle = handle;
    g.objs.chan[0].err_mem = err_mem;
    g.objs.chan[0].err_ctxdma = err_ctxdma;
    g.objs.chan[0].err_size = 64;
    g.objs.chan[0].alloc_seq = 1;
    g.objs.note_chan_used(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_default_va_gsp_handle_blocks_unconfirmed_reuse_and_reconciles_when_absent() {
        let gpu_id = 0x0007_0001u32;
        let client = 0xc1e0_0001u32;
        let device = 0xde00_0001u32;
        let gsp_handle = DEV_DEFAULT_VAS_BASE | 1;

        // 1. Retained default-VA child whose rollback FREE cannot be confirmed:
        //    all object creation/dup paths targeting `gsp_handle` must fail with EBUSY before
        //    issuing the allocation/dup RPC, keeping the retained entry intact.
        let (cmds_before_reject, still_retained) = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                g.objs.vas[0] = Vas {
                    client,
                    parent: device,
                    handle: device,
                    gsp_handle,
                    retained: true,
                    root: 0,
                    space_id: 0,
                };
                g.objs.note_vas_used(0);
                assert!(g.objs.has_vas_entry(client, device));
                assert!(g.objs.has_vas_entry(client, gsp_handle));
                assert_eq!(vas_root(g, client, device), None);
                assert_eq!(vas_root(g, client, gsp_handle), None);

                let mut params = [0u8; 0x38];
                assert_eq!(
                    g.rm_alloc(client, device, gsp_handle, 0x90f1, &mut params),
                    Err(EBUSY)
                );
                let hdr = nv_rs_core::gpu::gsp_rpc::AllocMemoryHeader {
                    client,
                    device,
                    memory: gsp_handle,
                    class: 0x003e,
                    flags: 0,
                    pte_adjust: 0,
                    format: 0,
                    length: 0x1000,
                    page_count: 1,
                };
                assert_eq!(g.rm_alloc_memory_contiguous(&hdr, 0x10_0000), Err(EBUSY));
                assert_eq!(
                    g.rm_dup_object(client, device, gsp_handle, client, 0x1234, 0),
                    Err(EBUSY)
                );

                (0u32, g.objs.vas[0].retained && g.objs.vas[0].gsp_handle == gsp_handle)
            })
        });
        assert_eq!(cmds_before_reject, 0);
        assert!(still_retained);

        // 2. When GSP-RM confirms the retained child is absent (`ST_OBJECT_NOT_FOUND` = 0x57)
        //    on the reconciliation `FREE`, `reconcile_retained_vas` retires the reservation
        //    and lets the replacement `rm_alloc` succeed with 0x00.
        let mut free_reply = [0u8; 16];
        fw::wr32(&mut free_reply, 12, ST_OBJECT_NOT_FOUND).unwrap();
        let mut alloc_reply = [0u8; 24];
        fw::wr32(&mut alloc_reply, 16, 0).unwrap();

        let (res, entry_cleared) = crate::ga10x_gsp::with_test_rm_replies(
            &[
                (fw::function::FREE, &free_reply),
                (fw::function::GSP_RM_ALLOC, &alloc_reply),
            ],
            |gsp| {
                crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    g.objs.vas[0] = Vas {
                        client,
                        parent: device,
                        handle: device,
                        gsp_handle,
                        retained: true,
                        root: 0,
                        space_id: 0,
                    };
                    g.objs.note_vas_used(0);
                    let mut params = [0u8; 0x38];
                    let r = g.rm_alloc(client, device, gsp_handle, 0x90f1, &mut params);
                    (r, g.objs.vas[0].is_empty())
                })
            },
        );
        assert_eq!(res, Ok(0));
        assert!(entry_cleared);
    }

    #[test]
    fn channel_alloc_rejects_retained_duplicate_handle_before_rm_alloc() {
        let gpu_id = 0x0007_0002u32;
        let client = 0xc1e0_0002u32;
        let parent = 0xa06c_0001u32;
        let handle = 0xc56f_0001u32;

        let (st, count) = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                // Simulate a channel record retained after `gsp_route::record()` failed rollback.
                g.objs.chan[0].client = client;
                g.objs.chan[0].handle = handle;
                g.objs.chan[0].parent = parent;
                g.objs.chan[0].chid = 8;
                g.objs.note_chan_used(0);

                let mut user = [0u8; 0x170];
                let st = channel_alloc(
                    g, client, parent, handle, 0xc56f, &mut user, 0x10_0000, 0, 0, 0, 0, false, 0,
                    0, 0, 0,
                );
                let count = g
                    .objs
                    .chan
                    .iter()
                    .filter(|c| c.handle == handle && c.client == client)
                    .count();
                (st, count)
            })
        });
        assert_eq!(st, Ok(ST_INSERT_DUPLICATE_NAME));
        assert_eq!(count, 1);
    }

    #[test]
    fn retained_default_va_gsp_handle_blocks_short_free_reply() {
        let gpu_id = 0x0007_0005u32;
        let client = 0xc1e0_0005u32;
        let device = 0xde00_0005u32;
        let gsp_handle = DEV_DEFAULT_VAS_BASE | 1;

        // A truncated FREE reply (`rpc_result = 0`, payload length 12 < 16 bytes, omitting the
        // RM status word at +12) must not be treated as `Ok(0)` from the zeroed request scratch:
        // `rm_free` returns `Err(EIO)`, `rm_alloc` rejects with `EBUSY`, and the retained entry
        // stays intact.
        let short_free_reply = [0u8; 12];
        let (free_res, alloc_res, still_retained) = crate::ga10x_gsp::with_test_rm_replies(
            &[
                (fw::function::FREE, &short_free_reply),
                (fw::function::FREE, &short_free_reply),
            ],
            |gsp| {
                crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    g.objs.vas[0] = Vas {
                        client,
                        parent: device,
                        handle: device,
                        gsp_handle,
                        retained: true,
                        root: 0,
                        space_id: 0,
                    };
                    g.objs.note_vas_used(0);
                    let free_res = g.rm_free(client, device, gsp_handle);
                    let mut params = [0u8; 0x38];
                    let alloc_res = g.rm_alloc(client, device, gsp_handle, 0x90f1, &mut params);
                    let still_retained =
                        g.objs.vas[0].retained && g.objs.vas[0].gsp_handle == gsp_handle;
                    (free_res, alloc_res, still_retained)
                })
            },
        );
        assert_eq!(free_res, Err(crate::ga10x_gsp::EIO));
        assert_eq!(alloc_res, Err(EBUSY));
        assert!(still_retained);
    }

    #[test]
    fn freed_channel_xids_keep_their_process_when_chid_and_client_handle_are_reused() {
        use nv_rs_core::gpu::gsp_xid::{LogPush, OsErrorLog, RcTriggered};
        let gpu_id = 0x0007_0006u32;
        // client A's handle is given to client B after A goes (an explicit `hClient`); B's channel gets A's ChID
        let client = 0xc1e0_000au32;
        let (chan_a, chan_b) = (0xc56f_000au32, 0xc56f_000bu32);
        let (proc_a, proc_b) = (test_process(3730, b"cuda-soak-fault"), test_process(4242, b"proc-b"));
        let mut rc = [0u8; 0x30];
        fw::wr32(&mut rc, 0x04, 8).unwrap();
        fw::wr32(&mut rc, 0x10, 31).unwrap();
        let rc = RcTriggered::parse(&rc).unwrap();
        let mut log = [0u8; 0x20];
        fw::wr32(&mut log, 0x00, 31).unwrap();
        fw::wr32(&mut log, 0x0c, 8).unwrap();
        log[0x10..0x15].copy_from_slice(b"B's\0\0");
        let log = OsErrorLog::parse(&log).unwrap();

        let owners = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            let gsp: *mut crate::ga10x_gsp::Ga10xGsp = gsp;
            crate::ga10x::with_test_control_gpu(gpu_id, unsafe { &mut *gsp }, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                // the queue is reached again for each use: `g` reaches it too
                let xid = || unsafe { &mut (*gsp).xid };
                g.objs.test_seed_chan(0, client, client, chan_a, 8);
                g.objs.chan[0].process = proc_a;
                assert!(xid().push_rc_triggered(&rc));
                // channel A goes with its Xid still queued; ChID 8 and the client handle go to B, whose error log
                // follows
                obj_free(g, client, chan_a);
                assert_eq!(g.objs.chan[0].process, ChannelProcess::NONE);
                g.objs.test_seed_chan(1, client, client, chan_b, 8);
                g.objs.chan[1].process = proc_b;
                g.xid_channel_allocated(8);
                assert_eq!(xid().push_os_error_log(&log), LogPush::Queued);
                let mut owners = std::vec::Vec::new();
                while let Some(r) = xid().front() {
                    owners.push(r.owner_process(|chid| g.objs.chid_process(chid)));
                    xid().pop();
                }
                owners
            })
        });
        assert_eq!(owners, [Some(proc_a), Some(proc_b)]);
    }

    /// A channel process as `channel_alloc` captures it (the kernel crate cannot reach `gsp_xid`'s test `process`).
    fn test_process(pid: u32, name: &[u8]) -> ChannelProcess {
        let mut p = ChannelProcess::NONE;
        p.pid = pid;
        p.name[..name.len()].copy_from_slice(name);
        p
    }

    unsafe extern "C" {
        /// The last line `nv_rs_ga10x_xid` printed since the previous call (tests/kernel-unit/ffi.c), 0 bytes for none.
        fn nv_rs_test_last_xid_line(out: *mut u8, len: u32) -> u32;
    }

    fn last_xid_line() -> std::vec::Vec<u8> {
        let mut line = [0u8; nv_rs_core::gpu::gsp_xid::LINE_BYTES];
        let n = unsafe { nv_rs_test_last_xid_line(line.as_mut_ptr(), line.len() as u32) };
        line[..n as usize].to_vec()
    }

    #[test]
    fn xid_lines_name_the_process_as_captured_when_its_channel_was_allocated() {
        use nv_rs_core::gpu::gsp_xid::RcTriggered;
        let gpu_id = 0x0007_0006u32;
        let client = 0xc1e0_000au32;
        let (chan_a, chan_b) = (0xc56f_000au32, 0xc56f_000bu32);
        let rc = |chid: u32| {
            let mut p = [0u8; 0x30];
            fw::wr32(&mut p, 0x04, chid).unwrap();
            fw::wr32(&mut p, 0x10, 31).unwrap();
            RcTriggered::parse(&p).unwrap()
        };

        let lines = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            let gsp: *mut crate::ga10x_gsp::Ga10xGsp = gsp;
            crate::ga10x::with_test_control_gpu(gpu_id, unsafe { &mut *gsp }, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                let xid = || unsafe { &mut (*gsp).xid };
                let mut lines = std::vec::Vec::new();
                // a live channel's line names the process its allocation captured
                g.objs.test_seed_chan(0, client, client, chan_a, 8);
                g.objs.chan[0].process = test_process(3730, b"cuda-soak-fault");
                assert!(xid().push_rc_triggered(&rc(8)));
                g.log_gsp_xids(gpu_id);
                lines.push(last_xid_line());
                // A is freed with an Xid queued: the line still names A as captured, whatever process holds pid 3730
                // when it is printed; nothing is looked up by pid
                assert!(xid().push_rc_triggered(&rc(8)));
                obj_free(g, client, chan_a);
                g.log_gsp_xids(gpu_id);
                lines.push(last_xid_line());
                // a channel whose allocation captured no name prints the no-owner form
                g.objs.test_seed_chan(1, client, client, chan_b, 9);
                g.objs.chan[1].process.pid = 4242;
                assert!(xid().push_rc_triggered(&rc(9)));
                g.log_gsp_xids(gpu_id);
                lines.push(last_xid_line());
                lines
            })
        });
        let line = |owner: &str, chid: u32| {
            std::format!("NVRM: Xid (PCI:0007:00:06): 31, {owner}channel 0x{chid:08x}, engine 0x00000000").into_bytes()
        };
        assert_eq!(
            lines,
            [
                line("pid=3730, name=cuda-soak-fault, ", 8),
                line("pid=3730, name=cuda-soak-fault, ", 8),
                line("", 9),
            ]
        );
    }

    fn zeroed_objects() -> std::boxed::Box<Objects> {
        let layout = core::alloc::Layout::new::<Objects>();
        // SAFETY: `Objects` documents "Valid all-zero" and contains only zero-valid primitives/arrays.
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Objects;
            assert!(!ptr.is_null());
            std::boxed::Box::from_raw(ptr)
        }
    }

    #[test]
    fn chan_mem_o1_index_and_hi_water_bounds_o6a() {
        let mut o = zeroed_objects();
        assert_eq!(o.chan_mem_count, 0);
        assert!(!o.chan_mem_may_exist(0xc1, 0x1001));
        assert!(o.find_channel_using_memory(0xc1, 0x1001).is_none());

        // Attach USERD and error notifier handles for a channel.
        o.chan[3].client = 0xc1;
        o.chan[3].handle = 0x5000;
        o.chan[3].parent = 0x6000;
        o.chan[3].userd_mem = 0x1001;
        o.chan[3].err_mem = 0x1002;
        o.note_chan_used(3);
        o.chan_mem_add(0xc1, 0x1001);
        o.chan_mem_add(0xc1, 0x1002);

        assert_eq!(o.chan_mem_count, 2);
        assert!(o.chan_mem_may_exist(0xc1, 0x1001));
        assert!(o.chan_mem_may_exist(0xc1, 0x1002));
        assert_eq!(
            o.find_channel_using_memory(0xc1, 0x1001),
            Some((0x5000, 0x6000))
        );
        assert_eq!(
            o.find_channel_using_memory(0xc1, 0x1002),
            Some((0x5000, 0x6000))
        );
        // Unattached allocations miss in O(1).
        assert!(o.find_channel_using_memory(0xc1, 0x9999).is_none());
        assert!(o.find_channel_using_memory(0xc2, 0x1001).is_none());

        // Detach and shrink back to empty.
        o.chan[3].handle = 0;
        o.chan_mem_remove(0xc1, 0x1001);
        o.chan_mem_remove(0xc1, 0x1002);
        o.shrink_chan_end();
        assert_eq!(o.chan_mem_count, 0);
        assert_eq!(o.chan_end, 0);
        assert!(!o.chan_mem_may_exist(0xc1, 0x1001));

        // Hi-water bounds for tsg, share, and vas grow and shrink accurately (including retained Vas).
        o.tsg[7].client = 0xc1;
        o.tsg[7].handle = 0x2007;
        o.note_tsg_used(7);
        assert_eq!(o.active_tsgs().len(), 8);
        assert_eq!(o.tsg(0xc1, 0x2007), Some(7));
        o.tsg[7].handle = 0;
        o.shrink_tsg_end();
        assert_eq!(o.active_tsgs().len(), 0);
        assert_eq!(o.tsg(0xc1, 0x2007), None);

        o.share[12].client = 0xc1;
        o.share[12].handle = 0x3012;
        o.note_share_used(12);
        assert_eq!(o.active_shares().len(), 13);
        assert_eq!(
            o.active_shares()
                .iter()
                .position(|s| s.client == 0xc1 && s.handle == 0x3012),
            Some(12)
        );
        o.share[12].handle = 0;
        o.shrink_share_end();
        assert_eq!(o.active_shares().len(), 0);

        o.vas[5].client = 0xc1;
        o.vas[5].handle = 0x4005;
        o.vas[5].retained = true;
        o.note_vas_used(5);
        assert_eq!(o.active_vas().len(), 6);
        assert!(o.has_vas_entry(0xc1, 0x4005));
        o.vas[5].handle = 0;
        // Retained slot must NOT be shrunk past until `retained` is cleared.
        o.shrink_vas_end();
        assert_eq!(o.active_vas().len(), 6);
        o.vas[5].retained = false;
        o.shrink_vas_end();
        assert_eq!(o.active_vas().len(), 0);
    }

    #[test]
    fn set_error_notifier_notifies_ctxdma_per_successful_write_only() {
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                let client = 0xc1d0_0001;
                let tsg = 0xa06c_0001;
                g.objs.tsg[0].client = client;
                g.objs.tsg[0].handle = tsg;
                g.objs.tsg[0].engine = 1;
                g.objs.note_tsg_used(0);

                // Populate channels out of slot order to verify alloc_seq traversal and ContextDma notification.
                for (slot, handle, err_mem, err_ctxdma, alloc_seq, host_retired) in [
                    (2usize, 0xc36f_0001u32, 0x3001u32, 0x2001u32, 10u64, false),
                    (0, 0xc36f_0002, 0x3002, 0x2002, 20, false),
                    // Direct memory hObjectError (no ContextDma) succeeds without a ContextDma event.
                    (1, 0xc36f_0003, 0x3003, 0, 30, false),
                    // Host-retired sibling is skipped in TSG fan-out.
                    (3, 0xc36f_0004, 0x3004, 0x2004, 15, true),
                ] {
                    g.objs.chan[slot].client = client;
                    g.objs.chan[slot].handle = handle;
                    g.objs.chan[slot].parent = tsg;
                    g.objs.chan[slot].tsg = tsg;
                    g.objs.chan[slot].err_mem = err_mem;
                    g.objs.chan[slot].err_ctxdma = err_ctxdma;
                    g.objs.chan[slot].err_size = 64;
                    g.objs.chan[slot].alloc_seq = alloc_seq;
                    g.objs.chan[slot].host_retired = host_retired;
                    g.objs.note_chan_used(slot);
                }

                let mut notified = std::vec::Vec::new();
                let mut ts_samples = 0u64;
                let mut seen_ts = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| {
                        ts_samples += 1;
                        0x1000_0000_0000_0000 + ts_samples
                    },
                    |_, _, rec| {
                        let hi = u64::from(fw::rd32(rec, 0).unwrap());
                        let lo = u64::from(fw::rd32(rec, 4).unwrap());
                        seen_ts.push((hi << 32) | lo);
                        0
                    },
                    |_, ctxdma, _| {
                        notified.push(ctxdma);
                        0
                    },
                );
                assert_eq!(st, 0);
                assert_eq!(notified, std::vec![0x2001, 0x2002]);
                assert_eq!(
                    seen_ts,
                    std::vec![
                        0x1000_0000_0000_0001,
                        0x1000_0000_0000_0002,
                        0x1000_0000_0000_0003,
                    ],
                    "each live TSG member must sample ptimer independently"
                );

                // Failed write on single channel does not notify and samples ptimer exactly once.
                let mut single_fail = std::vec::Vec::new();
                let mut single_samples = 0u64;
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    false,
                    |_| {
                        single_samples += 1;
                        single_samples
                    },
                    |_, _, _| ST_OBJECT_NOT_FOUND,
                    |_, ctxdma, _| {
                        single_fail.push(ctxdma);
                        0
                    },
                );
                assert_eq!(st, ST_OBJECT_NOT_FOUND);
                assert_eq!(single_samples, 1);
                assert!(single_fail.is_empty());

                // Mid-TSG write failure stops and skips notification for the failing channel, while
                // keeping notification for earlier channels whose notifier write succeeded.
                let mut partial = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| 1,
                    |_, ch, _| {
                        if ch.handle == 0xc36f_0002 {
                            ST_OBJECT_NOT_FOUND
                        } else {
                            0
                        }
                    },
                    |_, ctxdma, _| {
                        partial.push(ctxdma);
                        0
                    },
                );
                assert_eq!(st, ST_OBJECT_NOT_FOUND);
                assert_eq!(partial, std::vec![0x2001]);

                // Earlier listener-delivery failure must be preserved if a later TSG member's write
                // fails, while still stopping traversal at the failing member.
                let mut written_before_stop = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| 1,
                    |_, ch, _| {
                        written_before_stop.push(ch.handle);
                        if ch.handle == 0xc36f_0002 {
                            ST_OBJECT_NOT_FOUND
                        } else {
                            0
                        }
                    },
                    |_, ctxdma, _| if ctxdma == 0x2001 { 0x51 } else { 0 },
                );
                assert_eq!(
                    st, 0x51,
                    "first nonzero failure (earlier notify_err) must not be hidden by later write failure"
                );
                assert_eq!(written_before_stop, std::vec![0xc36f_0001, 0xc36f_0002]);

                // Listener-delivery failure on an earlier TSG member must NOT halt notifier writes
                // or notifications for subsequent valid TSG members; returns the first delivery
                // error after completing traversal.
                let mut written = std::vec::Vec::new();
                let mut delivered = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| 1,
                    |_, ch, _| {
                        written.push(ch.handle);
                        0
                    },
                    |_, ctxdma, _| {
                        delivered.push(ctxdma);
                        if ctxdma == 0x2001 { 0x51 } else { 0 }
                    },
                );
                assert_eq!(st, 0x51);
                assert_eq!(written, std::vec![0xc36f_0001, 0xc36f_0002, 0xc36f_0003]);
                assert_eq!(delivered, std::vec![0x2001, 0x2002]);

                // Host-retired channel must be rejected by token and notifier-index controls.
                assert_eq!(
                    set_work_submit_token_notif_index(g, client, 0xc36f_0004, 2),
                    ST_OBJECT_NOT_FOUND
                );
                assert_eq!(
                    work_submit_token(g, client, 0xc36f_0004),
                    Err(ST_OBJECT_NOT_FOUND)
                );
            });
        });
    }
}
