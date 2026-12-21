//! Kernel FFI for `/dev/nvidia-rs-uvm` (`kernel-open/nvidia/uvm_node.c`),
//! wrapping `nv_rs_core::uvm::va_space::KernelFile` and a 5-level GV100 sysmem
//! GPU page-table walker (`SysmemPageTree`).
use crate::kernel_vec::KernelVec;
use crate::rmapi_node;
use core::ffi::{c_char, c_void};
use core::{mem, ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::uvm::gpu_ops::Unavailable;
use nv_rs_core::uvm::ioctl::{self, MappingAttributes};
// The Maxwell (GM10x) form of the tree uses the MMU v1 GF100 encoders (the same module
// `rmapi_engine.rs`'s `uvm_map_range` walks).
use nv_rs_core::gpu::legacy_hal::mmu_v1;
use nv_rs_core::uvm::range_cursor::RangeCursor;
use nv_rs_core::uvm::replayable_faults::{CoalescedFault, FaultMapResult, FaultPageMapper};
use nv_rs_core::uvm::status;
use nv_rs_core::uvm::va_space::{
    finish_external_host_map, map_external_host_pages, Backend, ChannelInfo, ChannelResource,
    ChannelStop, Environment, GpuProperties, KernelFile, Protection, RmUserObject, TreeHold, Vma,
    FILE_CHANNELS, FILE_RANGES,
};
use nv_rs_core::uvm::{mmu_v2, mmu_v3};

unsafe extern "C" {
    fn nv_rs_uvm_dev_get(gpu_id: u32) -> *mut c_void;
    fn nv_rs_uvm_dev_put(dev_ptr: *mut c_void);
    fn nv_rs_uvm_alloc_pt_page_for_dev(
        dev_ptr: *mut c_void,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
        coherent_out: *mut bool,
    ) -> i32;
    fn nv_rs_uvm_free_pt_page_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
    );
    fn nv_rs_uvm_alloc_pt_page(phys_out: *mut u64, cpu_out: *mut *mut c_void) -> i32;
    fn nv_rs_uvm_free_pt_page(cpu_ptr: *mut c_void);
    fn nv_rs_uvm_cpu_to_dma(gpu_id: u32, cpu_ptr: *mut c_void) -> u64;
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_schedule_deferred_drain();
    fn nv_rs_uvm_write64_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
        offset: u32,
        val: u64,
    );
    fn nv_rs_uvm_read64(cpu_ptr: *mut c_void, offset: u32) -> u64;
    fn nv_rs_uvm_write32(cpu_ptr: *mut c_void, offset: u32, val: u32);
    fn nv_rs_uvm_insert_page(vma: *mut c_void, addr: u64, cpu_ptr: *mut c_void) -> i32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
    fn nv_rs_rmapi_os_page_dma_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_uvm_pt_vidmem() -> u32;
    fn nv_rs_rmapi_node_trylock() -> i32;
    fn nv_rs_rmapi_node_unlock();
}

const MAX_RANGES: usize = FILE_RANGES;
const MAX_CHANNELS: usize = FILE_CHANNELS;
const MAX_MANAGED_BYTES: u64 = 256 * 1024 * 1024;
const PAGE_4K: u64 = mmu_v2::PAGE_4K;
const PAGE_2M: u64 = mmu_v2::PAGE_2M;

#[derive(Clone, Copy, PartialEq, Eq)]
enum HugeMapResult {
    Mapped,
    HasSubtable,
    NoMemory,
}

pub type UvmFile = KernelFile<MAX_RANGES, MAX_CHANNELS>;

static EMPTY: UvmFile = UvmFile::new();

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EOPNOTSUPP: i32 = -95;

#[derive(Clone, Copy)]
struct PtPage {
    phys: u64,
    cpu: *mut c_void,
    /// For a directory (levels 0-3): the index in `pages` of the table under each of its
    /// [`SysmemPageTree::child_slots`] slots, 0 for none (index 0 is the root, never a child).
    /// Stock's `uvm_page_directory_t::entries[]` (580.178.04 uvm_mmu.h:166-169), allocated
    /// zeroed with the directory as `allocate_directory` does (uvm_mmu.c:513-535). Null for a
    /// page table (level 4): stock keeps no `entries[]` at the PTE depth either (:528-529).
    children: *mut u32,
    level: u8,
    /// `uvm_pt_vidmem`: the video-memory page the GPU walks instead of `phys` (0: none, the
    /// tree is in system memory). The CPU page stays the copy the driver reads and writes.
    vram: u64,
    /// `uvm_pt_vidmem`: 8-byte entries `[dirty_lo, dirty_hi)` changed in the CPU page and not
    /// yet written to `vram` (empty when `dirty_lo >= dirty_hi`).
    dirty_lo: u16,
    dirty_hi: u16,
    coherent: bool,
}

/// Entries of one 4 KiB table page.
const PT_ENTRIES: u16 = 512;

/// Frees a directory's child array ([`PtPage::children`]); null is a no-op.
fn free_children(children: *mut u32) {
    if !children.is_null() {
        unsafe { nv_rs_uvm_kvfree(children.cast()) };
    }
}

/// Dynamically scaled 5-level GV100 sysmem GPU page-table tree (PDE3 -> PDE2 -> PDE1 -> PDE0 -> 4K PTE). In MMU format
/// version 3 (`v3`) a PDE4 page is the root.
struct SysmemPageTree {
    active: bool,
    v3: bool,
    globals_mapped: bool,
    has_cached_sysmem: bool,
    /// What unconfirmed channel stops made of it: from `hold_gpu_va_space` on, the file's semaphore pools stay
    /// allocated; once kept (`keep_gpu_va_space`) it has token 0, is never destroyed before module unload, and gets or
    /// loses no file-wide mapping (`TreeHold`).
    hold: TreeHold,
    token: u64,
    owner: usize,
    gpu_id: u32,
    dev: *mut c_void,
    root_phys: u64,
    /// `uvm_pt_vidmem` mode of this whole tree, fixed at `init`: 0 = system memory (as before),
    /// 1 = video memory with PDE VOL clear, 2 = video memory with PDE VOL set.
    vidmem: u8,
    /// The engine activation the tree's video-memory pages belong to (`LiveEngine::uvm_pt_epoch`).
    epoch: u32,
    /// `uvm_pt_vidmem`: the root's video-memory page (the instance-block PDB), 0 otherwise.
    root_gpu: u64,
    /// `uvm_pt_vidmem`: some page has entries not yet written to video memory.
    dirty: bool,
    /// Every table of the tree, the root first. A table stays until [`Self::destroy`], so a
    /// directory's child index ([`PtPage::children`]) never goes stale.
    pages: KernelVec<PtPage>,
    /// GM10x (stock GM107 mmiotrace): the CUDA VA space of a Maxwell device is an MMU v1
    /// tree - 2-level GF100 (a 16 KiB root of dual PDEs + small page tables), every table in
    /// VRAM from the engine's window, read and written through PRAMIN (`cpu` is null), not a
    /// sysmem tree. `big_shift` is the hardware big-page shift from `mmu_ctl`.
    maxwell: bool,
    big_shift: u8,
}

/// GM10x tree root: 2048 dual PDEs (VA < 256 GiB at 128 KiB big pages), 16 KiB, like the
/// stock CUDA directory.
const MAXWELL_ROOT_PDES: usize = 2048;
const MAXWELL_ROOT_BYTES: u64 = 0x4000;

impl SysmemPageTree {
    const fn new() -> Self {
        Self {
            active: false,
            v3: false,
            globals_mapped: false,
            has_cached_sysmem: false,
            hold: TreeHold::Normal,
            token: 0,
            owner: 0,
            gpu_id: 0,
            dev: ptr::null_mut(),
            root_phys: 0,
            vidmem: 0,
            epoch: 0,
            root_gpu: 0,
            dirty: false,
            pages: KernelVec::new(),
            maxwell: false,
            big_shift: 17,
        }
    }

    /// GM10x: a table in VRAM from the engine's window (`bytes`: the 16 KiB root or a small
    /// page table), with the root's child index; `cpu` stays null.
    fn alloc_maxwell_page(&mut self, level: u8, bytes: u64) -> Option<usize> {
        if self.pages.len() >= u32::MAX as usize {
            return None;
        }
        let slots = self.child_slots(level);
        let children = if slots == 0 {
            ptr::null_mut()
        } else {
            let children =
                unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if children.is_null() {
                return None;
            }
            children
        };
        let Some(phys) = (unsafe { rmapi_node::uvm_hw_tree_alloc_page(self.gpu_id, bytes) }) else {
            free_children(children);
            return None;
        };
        let Some(idx) = self.pages.push(PtPage {
            phys,
            cpu: ptr::null_mut(),
            children,
            level,
            vram: 0,
            dirty_lo: 0,
            dirty_hi: 0,
            coherent: false,
        }) else {
            unsafe { rmapi_node::uvm_hw_tree_free_page(self.gpu_id, self.root_phys, phys, bytes) };
            free_children(children);
            return None;
        };
        Some(idx)
    }

    /// GM10x: bytes of table `level` (the root or a small page table).
    fn maxwell_page_bytes(&self, level: u8) -> u64 {
        if level == 0 { MAXWELL_ROOT_BYTES } else { mmu_v1::small_pt_bytes(self.big_shift) }
    }

    /// A zeroed table at `level`, and for a directory its zeroed child array, allocated
    /// before the table enters `pages`; on any failure both go again.
    fn alloc_page(&mut self, level: u8) -> Option<usize> {
        // the index of every table fits its parent's u32 child slot
        if self.pages.len() >= u32::MAX as usize {
            return None;
        }
        let slots = self.child_slots(level);
        let children = if slots == 0 {
            ptr::null_mut()
        } else {
            let children =
                unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if children.is_null() {
                return None;
            }
            children
        };
        let mut phys = 0u64;
        let mut cpu: *mut c_void = ptr::null_mut();
        let mut coherent = false;
        if unsafe { nv_rs_uvm_alloc_pt_page_for_dev(self.dev, &mut phys, &mut cpu, &mut coherent) }
            != 0
        {
            free_children(children);
            return None;
        }
        // `uvm_pt_vidmem`: the page's video-memory twin, written whole (the zeroed CPU page and
        // what is stored into it) before any PDE pointing at it reaches video memory. No
        // twin, no table: the mapping fails as it would without memory.
        let vram = if self.vidmem != 0 {
            match take_pt_vram(self.gpu_id, self.epoch) {
                Some(vram) => vram,
                None => {
                    unsafe {
                        nv_rs_uvm_free_pt_page_for_dev(self.dev, cpu, phys, coherent);
                        rmapi_node::uvm_pt_note(self.gpu_id, NOTE_PT_NO_VRAM, self.pages.len() as u32);
                    }
                    free_children(children);
                    return None;
                }
            }
        } else {
            0
        };
        let (dirty_lo, dirty_hi) = if vram != 0 { (0, PT_ENTRIES) } else { (0, 0) };
        let Some(idx) = self.pages.push(PtPage {
            phys,
            cpu,
            children,
            level,
            vram,
            dirty_lo,
            dirty_hi,
            coherent,
        }) else {
            unsafe { nv_rs_uvm_free_pt_page_for_dev(self.dev, cpu, phys, coherent) };
            if vram != 0 {
                release_pt_vram(self.gpu_id, self.epoch, vram);
            }
            free_children(children);
            return None;
        };
        if vram != 0 {
            self.dirty = true;
        }
        Some(idx)
    }

    /// One 8-byte store into table `idx` at byte `off`: the CPU page (the copy the driver
    /// reads), and with `uvm_pt_vidmem` the entry is marked for [`Self::sync_vram`].
    fn store(&mut self, idx: usize, off: u32, val: u64) {
        let vidmem = self.vidmem != 0;
        let Some(page) = self.pages.as_mut_slice().get_mut(idx) else {
            return;
        };
        unsafe {
            nv_rs_uvm_write64_for_dev(self.dev, page.cpu, page.phys, page.coherent, off, val)
        };
        if vidmem && page.vram != 0 {
            let entry = (off / 8) as u16;
            if page.dirty_lo >= page.dirty_hi {
                page.dirty_lo = entry;
                page.dirty_hi = entry + 1;
            } else {
                page.dirty_lo = page.dirty_lo.min(entry);
                page.dirty_hi = page.dirty_hi.max(entry + 1);
            }
            self.dirty = true;
        }
    }

    /// The PDB the GPU uses for this tree: the video-memory root with `uvm_pt_vidmem`.
    fn gpu_root(&self) -> u64 {
        if self.vidmem != 0 { self.root_gpu } else { self.root_phys }
    }

    /// The entry the GPU sees at 8-byte index `entry` of table `idx`: a leaf entry as the CPU
    /// page holds it, a directory entry with a child re-pointed at the child's video-memory
    /// page (video aperture, VOL per mode). The CPU page keeps the system-memory PDE.
    fn gpu_entry(&self, idx: usize, entry: usize) -> u64 {
        let tables = self.pages.as_slice();
        let page = tables[idx];
        let cpu = unsafe { ptr::read_volatile(page.cpu.cast::<u64>().add(entry)) };
        let slot = match page.level {
            4 => return cpu,
            // PDE0: 16-byte dual entries; only the upper (small, 4K) half points at a table,
            // the lower half is 0 or a 2 MiB PTE
            3 if entry & 1 == 0 => return cpu,
            3 => entry / 2,
            _ => entry,
        };
        match mmu_v2::dir_child(self.children(idx), slot as u16, tables.len()) {
            Some(child) => mmu_v2::make_video_pde(tables[child].vram, self.vidmem == 2),
            None => cpu,
        }
    }

    /// `uvm_pt_vidmem`: writes every changed entry to video memory, the deepest tables first
    /// (a child always has a higher index than its parent, so a table is complete in video
    /// memory before the PDE pointing at it is written), then flushes FB. Caller holds the
    /// RM API lock. False when a PRAMIN write or the flush failed; the entries stay marked.
    fn sync_vram(&mut self) -> bool {
        if self.vidmem == 0 || !self.active {
            return true;
        }
        if !self.dirty {
            return true;
        }
        if !unsafe { RM_LOCKED } {
            // PRAMIN only under the RM API lock; the entries stay marked for a later sync
            return false;
        }
        let mut wrote = false;
        for idx in (0..self.pages.len()).rev() {
            let page = self.pages.as_slice()[idx];
            if page.dirty_lo >= page.dirty_hi || page.vram == 0 {
                continue;
            }
            let lo = usize::from(page.dirty_lo);
            let hi = usize::from(page.dirty_hi).min(usize::from(PT_ENTRIES));
            let mut cached = (usize::MAX, 0u64);
            let mut word = |w: usize| -> u32 {
                let entry = lo + w / 2;
                if cached.0 != entry {
                    cached = (entry, self.gpu_entry(idx, entry));
                }
                if w & 1 == 0 { cached.1 as u32 } else { (cached.1 >> 32) as u32 }
            };
            let phys = page.vram + lo as u64 * 8;
            let result =
                unsafe { rmapi_node::uvm_pt_write(self.gpu_id, phys, (hi - lo) * 2, &mut word) };
            if let Err(error) = result {
                unsafe { rmapi_node::uvm_pt_note(self.gpu_id, NOTE_PT_WRITE_FAILED, error as u32) };
                return false;
            }
            let page = &mut self.pages.as_mut_slice()[idx];
            page.dirty_lo = 0;
            page.dirty_hi = 0;
            wrote = true;
        }
        if wrote {
            if let Err(error) = unsafe { rmapi_node::uvm_pt_flush(self.gpu_id) } {
                unsafe { rmapi_node::uvm_pt_note(self.gpu_id, NOTE_PT_FLUSH_FAILED, error as u32) };
                return false;
            }
        }
        self.dirty = false;
        refill_pt_vram(self.gpu_id, self.epoch);
        true
    }

    /// Makes the tree's changes visible and invalidates the GPU TLB for it. Caller holds the
    /// RM API lock. False when `uvm_pt_vidmem` could not write the changes to video memory
    /// (the invalidate is issued anyway).
    fn flush(&mut self) -> bool {
        let synced = self.sync_vram();
        unsafe { rmapi_node::flush_gpu_tlb(self.gpu_id, self.gpu_root()) };
        synced
    }

    /// [`Self::flush`] as a status for the end of a mapping call.
    fn flush_status(&mut self) -> NvStatus {
        if self.flush() { status::OK } else { status::INVALID_STATE }
    }

    /// [`Self::flush`] for paths that hold only the UVM lock (`.mmap`, `vm_ops->close`): the
    /// RM API lock is only tried. False when it was busy (or the video-memory write failed):
    /// the caller keeps its deferred-flush bookkeeping, and with `uvm_pt_vidmem` a drain is
    /// scheduled so the changes reach video memory soon.
    fn flush_trylock(&mut self) -> bool {
        if self.vidmem == 0 {
            return unsafe { rmapi_node::flush_gpu_tlb_trylock(self.gpu_id, self.root_phys) };
        }
        if unsafe { RM_LOCKED } {
            return self.flush();
        }
        if unsafe { nv_rs_rmapi_node_trylock() } == 0 {
            unsafe { nv_rs_uvm_schedule_deferred_drain() };
            return false;
        }
        let flushed = {
            let _locked = RmLocked::enter();
            self.flush()
        };
        unsafe { nv_rs_rmapi_node_unlock() };
        if !flushed {
            unsafe { nv_rs_uvm_schedule_deferred_drain() };
        }
        flushed
    }

    fn init(&mut self, token: u64, gpu_id: u32) -> bool {
        if self.active && self.token == token {
            return true;
        }
        self.dev = unsafe { nv_rs_uvm_dev_get(gpu_id) };
        self.v3 = v3_tables(gpu_id);
        self.maxwell = unsafe { rmapi_node::uvm_hw_is_maxwell(gpu_id) };
        self.big_shift = unsafe { rmapi_node::uvm_hw_big_page_shift(gpu_id) };
        // `uvm_pt_vidmem` decides for the whole tree, here: never a tree with some tables in
        // system memory and some in video memory
        self.gpu_id = gpu_id;
        self.vidmem = 0;
        self.epoch = 0;
        self.root_gpu = 0;
        self.dirty = false;
        let mode = unsafe { nv_rs_uvm_pt_vidmem() };
        if (mode == 1 || mode == 2) && !self.v3 && !self.maxwell {
            if let Some(epoch) = unsafe { RM_LOCKED }
                .then(|| unsafe { rmapi_node::uvm_pt_vidmem_epoch(gpu_id) })
                .flatten()
            {
                self.vidmem = mode as u8;
                self.epoch = epoch;
            } else {
                unsafe { rmapi_node::uvm_pt_note(gpu_id, NOTE_PT_SYSMEM_TREE, mode) };
            }
        }
        let root = if self.maxwell {
            self.alloc_maxwell_page(0, MAXWELL_ROOT_BYTES)
        } else {
            self.alloc_page(0)
        };
        if let Some(root) = root {
            self.token = token;
            self.owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
            self.root_phys = self.pages.as_slice()[root].phys;
            self.root_gpu = self.pages.as_slice()[root].vram;
            self.active = true;
            if self.vidmem != 0 {
                unsafe {
                    rmapi_node::uvm_pt_note(gpu_id, NOTE_PT_VIDMEM_TREE, (self.root_gpu >> 12) as u32)
                };
            }
            true
        } else {
            if !self.dev.is_null() {
                unsafe { nv_rs_uvm_dev_put(self.dev) };
                self.dev = ptr::null_mut();
            }
            self.gpu_id = 0;
            self.vidmem = 0;
            self.epoch = 0;
            false
        }
    }

    /// The PDE3 page for `va`: the root in version 2, and in version 3 the child of the PDE4 root that VA bit 56 picks.
    fn pde3(&self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_child(0, mmu_v3::va_indices_4k(va).0)
        } else {
            Some(0)
        }
    }

    /// [`Self::pde3`], made if it is not there yet.
    fn pde3_or_alloc(&mut self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_or_alloc_child(0, mmu_v3::va_indices_4k(va).0, 0)
        } else {
            Some(0)
        }
    }

    /// [`mmu_v2::dir_child_slots`], with the 512 entries a version 3 PDE3 has. The PDE4 root is made as level 0 too.
    fn child_slots(&self, level: u8) -> usize {
        if self.maxwell {
            return if level == 0 { MAXWELL_ROOT_PDES } else { 0 };
        }
        if self.v3 && level == 0 {
            512
        } else {
            mmu_v2::dir_child_slots(level)
        }
    }

    /// `(pde3, pde2, pde1, pde0, pte4k)`: PDE3 has 4 entries in version 2 and 512 in version 3.
    fn indices(&self, va: u64) -> (u16, u16, u16, u16, u16) {
        let (_, i3, i2, i1, i0, ip) = mmu_v3::va_indices_4k(va);
        (if self.v3 { i3 } else { i3 & 3 }, i2, i1, i0, ip)
    }

    fn pde(&self, phys: u64) -> u64 {
        if self.v3 {
            mmu_v3::make_single_pde(Some((phys, false)), false)
        } else {
            mmu_v2::make_single_pde(phys, false)
        }
    }

    fn destroy(&mut self) {
        let dev = self.dev;
        // GM10x tree pages are VRAM (null cpu) from the engine's window: the 16 KiB root and
        // the small page tables go back to it, held until no bound channel uses this root.
        // Kept for good, they leaked ~36 MiB a die per Inkling run until the window ran out.
        let mut maxwell_pages = false;
        for page in self.pages.iter() {
            if !page.cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page_for_dev(dev, page.cpu, page.phys, page.coherent) };
            } else if self.maxwell && self.active {
                let bytes = self.maxwell_page_bytes(page.level);
                unsafe {
                    rmapi_node::uvm_hw_tree_free_page(self.gpu_id, self.root_phys, page.phys, bytes)
                };
                maxwell_pages = true;
            }
            // the GPU no longer walks the tree (UNSET and the TLB invalidate came first); the
            // page is rewritten whole before it is used again
            if page.vram != 0 {
                release_pt_vram(self.gpu_id, self.epoch, page.vram);
            }
            free_children(page.children);
        }
        if maxwell_pages {
            unsafe { rmapi_node::uvm_hw_tree_release(self.gpu_id) };
        }
        self.pages.clear_and_free();
        if !dev.is_null() {
            unsafe { nv_rs_uvm_dev_put(dev) };
            self.dev = ptr::null_mut();
        }
        self.token = 0;
        self.gpu_id = 0;
        self.root_phys = 0;
        self.vidmem = 0;
        self.epoch = 0;
        self.root_gpu = 0;
        self.dirty = false;
        self.active = false;
        self.globals_mapped = false;
        self.has_cached_sysmem = false;
        self.hold = TreeHold::Normal;
        self.maxwell = false;
        self.big_shift = 17;
    }

    /// The child-index array of directory `dir`; empty for a page table or an index past the
    /// tree.
    fn children(&self, dir: usize) -> &[u32] {
        match self.pages.as_slice().get(dir) {
            // `alloc_page` gave a directory `child_slots(level)` zeroed entries, kept until
            // `destroy`
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts(page.children, self.child_slots(page.level))
            },
            _ => &[],
        }
    }

    /// [`Self::children`], writable.
    fn children_mut(&mut self, dir: usize) -> &mut [u32] {
        match self.pages.as_slice().get(dir) {
            // as in `children`; `&mut self` keeps any other view of the array out
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts_mut(page.children, self.child_slots(page.level))
            },
            _ => &mut [],
        }
    }

    /// The table under `slot` of directory `parent`: one read of its child array, as stock's
    /// walk reads `dir->entries[index]` (580.178.04 try_get_ptes, uvm_mmu.c:1444).
    fn find_child(&self, parent: usize, slot: u16) -> Option<usize> {
        mmu_v2::dir_child(self.children(parent), slot, self.pages.len())
    }

    fn find_or_alloc_child(&mut self, parent: usize, slot: u16, level: u8) -> Option<usize> {
        if let Some(i) = self.find_child(parent, slot) {
            return Some(i);
        }
        // no table for a slot the directory does not have
        if usize::from(slot) >= self.children(parent).len() {
            return None;
        }
        let child = if self.maxwell {
            self.alloc_maxwell_page(level, mmu_v1::small_pt_bytes(self.big_shift))?
        } else {
            self.alloc_page(level)?
        };
        // the array is the parent's own allocation, which the push of the child into `pages`
        // did not move; `alloc_page` keeps every index below u32::MAX and the root is 0, so
        // this records it (uvm_mmu.c:1465). Were it refused, the table would stay unlinked in
        // `pages` until `destroy`.
        if !mmu_v2::set_dir_child(self.children_mut(parent), slot, child) {
            return None;
        }
        let child_phys = self.pages.as_slice()[child].phys;
        if self.maxwell {
            // GF100 dual PDE: the small half points at the page table (VRAM); the big half
            // stays empty (every mapping is a 4 KiB PTE).
            let pde = mmu_v1::encode_pde_multi(mmu_v1::PdeMultiParams {
                aperture_big: mmu_v1::PdeAperture::Invalid,
                size: mmu_v1::PdeSize::Full,
                addr_big: 0,
                vol_big: false,
                aperture_small: mmu_v1::PdeAperture::VideoMemory,
                vol_small: false,
                addr_small: child_phys,
            });
            let parent_phys = self.pages.as_slice()[parent].phys;
            unsafe {
                rmapi_node::uvm_hw_tree_write64(self.gpu_id, parent_phys + u64::from(slot) * 8, pde)
            };
        } else if level == 4 {
            // PDE0 entries are 16 bytes: low 8 B has IS_PDE (bit 0 = 0 for PDE),
            // upper 8 B points to the 4K PTE table. Clear low 8 B in case a 2M PTE
            // previously lived in this slot.
            let pde = self.pde(child_phys); // the small half is laid out as a single PDE
            let slot_off = u32::from(slot) * 16;
            self.store(parent, slot_off, 0);
            self.store(parent, slot_off + 8, pde);
        } else {
            let pde = self.pde(child_phys);
            self.store(parent, u32::from(slot) * 8, pde);
        }
        Some(child)
    }

    /// Writes a 2 MiB huge-page PTE directly into PDE0 (depth 3, 16-byte slot:
    /// low 64 bits = PTE with VALID=1/IS_PDE=0, high 64 bits = 0), matching
    /// `uvm_pascal_mmu.c` `page_table_depth_pascal(UVM_PAGE_SIZE_2M) == 3`.
    fn write_pte_2m(&mut self, va: u64, pte: u64) -> HugeMapResult {
        if !self.active {
            return HugeMapResult::NoMemory;
        }
        // GM10x has no 2 MiB PDE0 slots: "has a subtable" sends every caller down its
        // 4 KiB path (512 v1 PTEs for the span).
        if self.maxwell {
            return HugeMapResult::HasSubtable;
        }
        let (i3, i2, i1, i0, _) = self.indices(va);
        let Some(p3) = self.pde3_or_alloc(va) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, 1) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, 2) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, 3) else {
            return HugeMapResult::NoMemory;
        };
        if self.find_child(p0, i0).is_some() {
            return HugeMapResult::HasSubtable;
        }
        let slot_off = u32::from(i0) * 16;
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        if nv_rs_core::mmu::l2_flush::is_cached_sysmem_pte(pte) {
            self.has_cached_sysmem = true;
        }
        self.store(p0, slot_off, pte);
        self.store(p0, slot_off + 8, 0);
        HugeMapResult::Mapped
    }

    fn write_pte_4k(&mut self, va: u64, pte: u64) -> bool {
        if !self.active {
            return false;
        }
        // GM10x: a 2-level walk; the PDE is made on demand and the 8-byte v1 PTE lands in
        // the small page table.
        if self.maxwell {
            let Some(walk) = mmu_v1::walk_va(va, self.big_shift).ok() else {
                return false;
            };
            let Some(pt) = self.find_or_alloc_child(0, walk.pde_index as u16, 1) else {
                return false;
            };
            let pt_phys = self.pages.as_slice()[pt].phys;
            unsafe {
                rmapi_node::uvm_hw_tree_write64(
                    self.gpu_id,
                    pt_phys + u64::from(walk.small_pte_index) * 8,
                    pte,
                )
            };
            return true;
        }
        let (i3, i2, i1, i0, ip) = self.indices(va);
        let Some(p3) = self.pde3_or_alloc(va) else {
            return false;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, 1) else {
            return false;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, 2) else {
            return false;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, 3) else {
            return false;
        };
        let Some(pt) = self.find_or_alloc_child(p0, i0, 4) else {
            return false;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        if nv_rs_core::mmu::l2_flush::is_cached_sysmem_pte(pte) {
            self.has_cached_sysmem = true;
        }
        self.store(pt, u32::from(ip) * 8, pte);
        true
    }

    fn map_page_4k_kind(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> bool {
        self.write_pte_4k(va, self.pte_4k(phys, is_video, prot, cached, kind))
    }

    /// The 4 KiB PTE word in the tree's MMU format: the v1 GF100 layout on GM10x
    /// (`mmu_v1::encode_pte`, aperture from the mapping), the v2 layout otherwise.
    fn pte_4k(&self, phys: u64, is_video: bool, prot: Protection, cached: bool, kind: u64) -> u64 {
        if self.maxwell {
            mmu_v1::encode_pte(mmu_v1::PteParams {
                valid: true,
                privilege: false,
                read_only: matches!(prot, Protection::ReadOnly),
                encrypted: false,
                phys_addr: phys,
                peer_id: 0,
                volatile: !cached,
                aperture: if is_video {
                    mmu_v1::PteAperture::VideoMemory
                } else {
                    mmu_v1::PteAperture::SysMemCoh
                },
                lock: false,
                kind: kind as u8,
                comptagline: 0,
                read_disable: false,
                write_disable: matches!(prot, Protection::ReadOnly),
            })
        } else {
            mmu_v2::make_pte_4k_kind(phys, is_video, prot, cached, kind)
        }
    }

    fn map_page_4k(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
    ) -> bool {
        self.map_page_4k_kind(va, phys, is_video, prot, cached, mmu_v2::PTE_KIND_PITCH)
    }

    fn map_sked_reflected_4k(&mut self, va: u64) -> bool {
        // GM10x: the SMSKED message PTE in the v1 layout.
        let pte = if self.maxwell {
            mmu_v1::encode_pte(mmu_v1::PteParams {
                valid: true,
                privilege: false,
                read_only: false,
                encrypted: false,
                phys_addr: 0,
                peer_id: 0,
                volatile: false,
                aperture: mmu_v1::PteAperture::SysMemCoh,
                lock: false,
                kind: mmu_v1::NV_MMU_PTE_KIND_SMSKED_MESSAGE,
                comptagline: 0,
                read_disable: false,
                write_disable: false,
            })
        } else {
            mmu_v2::make_sked_reflected_pte()
        };
        self.write_pte_4k(va, pte)
    }

    fn unmap_page_4k(&mut self, va: u64) -> bool {
        if !self.active {
            return false;
        }
        // GM10x: clear the v1 PTE in the small page table (no cached-sysmem PTEs here).
        if self.maxwell {
            let Some(walk) = mmu_v1::walk_va(va, self.big_shift).ok() else {
                return false;
            };
            if let Some(pt) = self.find_child(0, walk.pde_index as u16) {
                let pt_phys = self.pages.as_slice()[pt].phys;
                unsafe {
                    rmapi_node::uvm_hw_tree_write64(
                        self.gpu_id,
                        pt_phys + u64::from(walk.small_pte_index) * 8,
                        0,
                    )
                };
            }
            return false;
        }
        let (i3, i2, i1, i0, ip) = self.indices(va);
        if let Some(p2) = self.pde3(va).and_then(|p3| self.find_child(p3, i3)) {
            if let Some(p1) = self.find_child(p2, i2) {
                if let Some(p0) = self.find_child(p1, i1) {
                    if let Some(pt) = self.find_child(p0, i0) {
                        let pt_cpu = self.pages.as_slice()[pt].cpu;
                        let off = u32::from(ip) * 8;
                        let old = unsafe { nv_rs_uvm_read64(pt_cpu, off) };
                        self.store(pt, off, 0);
                        return nv_rs_core::mmu::l2_flush::is_cached_sysmem_pte(old);
                    }
                }
            }
        }
        false
    }

    fn unmap_range(&mut self, base: u64, length: u64) -> bool {
        if !self.active {
            return false;
        }
        // GM10x has no 2 MiB PDE0 slots for the fast path below: clear page by page.
        if self.maxwell {
            let mut cur = 0u64;
            while cur < length {
                self.unmap_page_4k(base + cur);
                cur += PAGE_4K;
            }
            return false;
        }
        let mut had_cached_sysmem = false;
        let mut cur = 0u64;
        while cur < length {
            let va = base + cur;
            if (va & (PAGE_2M - 1)) == 0 && (length - cur) >= PAGE_2M {
                let (i3, i2, i1, i0, _) = self.indices(va);
                if let Some(p2) = self.pde3(va).and_then(|p3| self.find_child(p3, i3)) {
                    if let Some(p1) = self.find_child(p2, i2) {
                        if let Some(p0) = self.find_child(p1, i1) {
                            if let Some(pt) = self.find_child(p0, i0) {
                                for ip in 0..512u32 {
                                    let off = ip * 8;
                                    let pt_cpu = self.pages.as_slice()[pt].cpu;
                                    let old = unsafe { nv_rs_uvm_read64(pt_cpu, off) };
                                    if nv_rs_core::mmu::l2_flush::is_cached_sysmem_pte(old) {
                                        had_cached_sysmem = true;
                                    }
                                    self.store(pt, off, 0);
                                }
                            } else {
                                let slot_off = u32::from(i0) * 16;
                                let p0_cpu = self.pages.as_slice()[p0].cpu;
                                let old = unsafe { nv_rs_uvm_read64(p0_cpu, slot_off) };
                                if nv_rs_core::mmu::l2_flush::is_cached_sysmem_pte(old) {
                                    had_cached_sysmem = true;
                                }
                                self.store(p0, slot_off, 0);
                                self.store(p0, slot_off + 8, 0);
                            }
                        }
                    }
                }
                cur += PAGE_2M;
            } else {
                had_cached_sysmem |= self.unmap_page_4k(va);
                cur += PAGE_4K;
            }
        }
        had_cached_sysmem
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn v3_tables(gpu_id: u32) -> bool {
    crate::gsp_route::mmu_v3(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn v3_tables(_gpu_id: u32) -> bool {
    false
}

static mut PAGE_TREES: KernelVec<SysmemPageTree> = KernelVec::new();

/// True while this thread's entry point holds the RM API lock (`nv_rs_rmapi_node_lock`) as
/// well as the UVM lock: ioctl, file release, the deferred drain, the fault worker, unload,
/// and [`SysmemPageTree::flush_trylock`] after a successful try. `uvm_pt_vidmem` touches
/// the engine (VRAM allocator, PRAMIN window) only then. Guarded by the UVM lock.
static mut RM_LOCKED: bool = false;

/// Sets [`RM_LOCKED`] for a scope and puts the previous value back.
struct RmLocked(bool);

impl RmLocked {
    fn enter() -> Self {
        let previous = unsafe { RM_LOCKED };
        unsafe { RM_LOCKED = true };
        Self(previous)
    }
}

impl Drop for RmLocked {
    fn drop(&mut self) {
        unsafe { RM_LOCKED = self.0 };
    }
}

/// `uvm_pt_vidmem` bringup notes (`bringup note 5554000n value`).
/// 1: a tree in video memory, value = root page >> 12 (once per GPU VA space).
const NOTE_PT_VIDMEM_TREE: u32 = 0x5554_0001;
/// 2: no video-memory page for a table (mapping failed), value = tables in the tree.
const NOTE_PT_NO_VRAM: u32 = 0x5554_0002;
/// 3: a PRAMIN page-table write failed, value = error.
const NOTE_PT_WRITE_FAILED: u32 = 0x5554_0003;
/// 4: the FB flush after page-table writes failed, value = error.
const NOTE_PT_FLUSH_FAILED: u32 = 0x5554_0004;
/// 5: the parameter is set but this tree stays in system memory (not a live Pascal engine,
/// MMU format 3, or no RM API lock), value = the parameter.
const NOTE_PT_SYSMEM_TREE: u32 = 0x5554_0005;

/// One video-memory page made for `uvm_pt_vidmem` tables. Pages are never given back to the
/// engine's allocator (it cannot free); a destroyed tree's pages come back here for the next
/// tree of the same GPU and engine activation. `gpu_id == 0` marks a dead entry.
#[derive(Clone, Copy)]
struct PtVram {
    gpu_id: u32,
    epoch: u32,
    vram: u64,
    free: bool,
}

static mut PT_VRAM_POOL: KernelVec<PtVram> = KernelVec::new();

/// Free pages kept ready for trees that grow on paths without the RM API lock (`.mmap`).
const PT_VRAM_RESERVE: usize = 16;

/// Records `vram` in the pool (in a dead entry if there is one).
fn register_pt_vram(entry: PtVram) -> bool {
    let pool = unsafe { &mut *ptr::addr_of_mut!(PT_VRAM_POOL) };
    if let Some(slot) = pool.iter_mut().find(|p| p.gpu_id == 0) {
        *slot = entry;
        return true;
    }
    pool.push(entry).is_some()
}

/// A page for a table of GPU `gpu_id` in activation `epoch`: a free pooled one, else (only
/// with the RM API lock held) a fresh one from the engine. Entries of an older activation of
/// the GPU are dropped on the way, never handed out.
fn take_pt_vram(gpu_id: u32, epoch: u32) -> Option<u64> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(PT_VRAM_POOL) };
    for slot in pool.iter_mut() {
        if slot.gpu_id == gpu_id && slot.epoch != epoch {
            slot.gpu_id = 0;
            slot.free = false;
        }
    }
    if let Some(slot) = pool
        .iter_mut()
        .find(|p| p.gpu_id == gpu_id && p.epoch == epoch && p.free)
    {
        slot.free = false;
        return Some(slot.vram);
    }
    if !unsafe { RM_LOCKED } {
        return None;
    }
    let vram = unsafe { rmapi_node::uvm_pt_alloc_vram(gpu_id) }?;
    // unrecorded, the page still serves this table; it is recorded when the tree goes
    let _ = register_pt_vram(PtVram {
        gpu_id,
        epoch,
        vram,
        free: false,
    });
    Some(vram)
}

/// Returns a page of a destroyed tree to the pool.
fn release_pt_vram(gpu_id: u32, epoch: u32, vram: u64) {
    let pool = unsafe { &mut *ptr::addr_of_mut!(PT_VRAM_POOL) };
    if let Some(slot) = pool
        .iter_mut()
        .find(|p| p.gpu_id == gpu_id && p.epoch == epoch && p.vram == vram)
    {
        slot.free = true;
        return;
    }
    // not recorded (the pool could not grow at allocation): one more try, else it is lost
    let _ = register_pt_vram(PtVram {
        gpu_id,
        epoch,
        vram,
        free: true,
    });
}

/// Tops the free pages of `gpu_id` / `epoch` up to [`PT_VRAM_RESERVE`]. RM API lock held.
fn refill_pt_vram(gpu_id: u32, epoch: u32) {
    if !unsafe { RM_LOCKED } {
        return;
    }
    let pool = unsafe { &*ptr::addr_of!(PT_VRAM_POOL) };
    let free = pool
        .iter()
        .filter(|p| p.gpu_id == gpu_id && p.epoch == epoch && p.free)
        .count();
    for _ in free..PT_VRAM_RESERVE {
        let Some(vram) = (unsafe { rmapi_node::uvm_pt_alloc_vram(gpu_id) }) else {
            return;
        };
        if !register_pt_vram(PtVram {
            gpu_id,
            epoch,
            vram,
            free: true,
        }) {
            return;
        }
    }
}

/// Writes every tree's pending `uvm_pt_vidmem` changes to video memory and invalidates its
/// TLB: the end of each entry point that holds the RM API lock, for changes made where the
/// lock was busy (`.mmap`, `vm_ops->close`). Only `uvm_pt_vidmem` trees are ever dirty.
/// RM API lock held.
fn sync_all_trees() {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    for tree in trees.iter_mut() {
        if tree.active && tree.dirty {
            let _ = tree.flush();
        }
    }
}

/// Owner of a kept page tree or semaphore pool once its file is gone (`nv_rs_uvm_file_release`): no file has this
/// address, so nothing a later file does finds or reuses them.
const KEPT_OWNER: usize = usize::MAX;

/// True when a page tree of `owner` is held or kept (`hold_gpu_va_space`, `keep_gpu_va_space`): its semaphore pools
/// stay allocated with it.
fn keeps_memory(owner: usize) -> bool {
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    trees
        .iter()
        .any(|t| t.active && t.hold.keeps_memory() && t.owner == owner)
}

/// A tree that a mapping made for every GPU VA space of `owner` at once goes into, and its rollback comes out of: not a
/// kept one, which the GPU may still walk as it was kept (`TreeHold::takes_new_mappings`).
fn takes_owner_mappings(tree: &SysmemPageTree, owner: usize) -> bool {
    tree.active && tree.owner == owner && tree.hold.takes_new_mappings()
}

fn find_tree_mut(token: u64) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    trees.iter_mut().find(|t| t.active && t.token == token)
}

fn find_tree_by_client_and_gpu_mut(
    client: u32,
    gpu_id: u32,
) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    if let Some(pos) = trees
        .iter()
        .position(|t| t.active && (t.token >> 32) as u32 == client && t.gpu_id == gpu_id)
    {
        return Some(&mut trees.as_mut_slice()[pos]);
    }
    trees
        .iter_mut()
        .find(|t| t.active && (t.token >> 32) as u32 == client)
}

/// UVM peer mapping into a GA10x pair's BAR1 window: system-memory-aperture PTEs to the owner's BAR1 bus address,
/// uncached, without atomics (PCIe), pitch kind; 2 MiB PTEs where the VA, the bus address and the length allow (as
/// nvdriver's own video-memory path and NVIDIA's UVM for external memory), 4 KiB at the edges. With 4 KiB tables for
/// 20 GiB of peer memory the V100's stores into it ran at a quarter of the speed.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn map_peer_bar1(
    tree: &mut SysmemPageTree,
    base: u64,
    bus: u64,
    length: u64,
    attributes: &MappingAttributes,
) -> NvStatus {
    let (p, _) =
        mmu_v2::decode_external_attrs(attributes.mapping_type, attributes.caching_type, false);
    let p = if matches!(p, Protection::ReadWriteAtomic) {
        Protection::ReadWrite
    } else {
        p
    };
    let mut cur = 0u64;
    while cur < length {
        if (base + cur) & (PAGE_2M - 1) == 0
            && (bus + cur) & (PAGE_2M - 1) == 0
            && length - cur >= PAGE_2M
        {
            // Peer BAR1 is PCIe MMIO: use SYSTEM_NON_COHERENT_MEMORY (aperture=3) so SM reads
            // do not issue coherent snoops that stall/return 0xFFFFFFFF (#522).
            let pte = mmu_v2::make_pte_sys_non_coherent_4k_kind(
                bus + cur,
                p,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            match tree.write_pte_2m(base + cur, pte) {
                HugeMapResult::Mapped => {
                    cur += PAGE_2M;
                    continue;
                }
                HugeMapResult::NoMemory => {
                    if cur > 0 {
                        tree.unmap_range(base, cur);
                        let _ = tree.flush();
                    }
                    return status::NO_MEMORY;
                }
                HugeMapResult::HasSubtable => {}
            }
        }
        let pte =
            mmu_v2::make_pte_sys_non_coherent_4k_kind(bus + cur, p, false, mmu_v2::PTE_KIND_PITCH);
        if !tree.write_pte_4k(base + cur, pte) {
            if cur > 0 {
                tree.unmap_range(base, cur);
                let _ = tree.flush();
            }
            return status::NO_MEMORY;
        }
        cur += PAGE_4K;
    }
    let _ = tree.flush();
    status::OK
}

#[cfg(not(nv_rs_edu_guest))]
unsafe extern "C" {
    fn nv_rs_log_gm10x_peer_map(gpu: u32, va: u64, vram: u64, len: u64, mapped: u64);
}

/// GM10x peer VRAM through the owner's BAR1 physical window (see `gm10x_peer_bar1`): 4 KiB v1
/// PTEs, system-memory aperture, uncached, pitch, at `bar1 + vram`. Only the first `bar1_size`
/// bytes of the owner's VRAM can be reached, and the caller refuses any range that leaves the
/// window before calling this: a page left unmapped there is an MMU fault on Maxwell, which
/// this driver does not recover from (the copy engine hangs).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn map_peer_bar1_v1(
    tree: &mut SysmemPageTree,
    base: u64,
    bar1: u64,
    bar1_size: u64,
    vram: u64,
    length: u64,
    attributes: &MappingAttributes,
) -> NvStatus {
    let (p, _) =
        mmu_v2::decode_external_attrs(attributes.mapping_type, attributes.caching_type, false);
    let p = if matches!(p, Protection::ReadWriteAtomic) {
        Protection::ReadWrite
    } else {
        p
    };
    if vram.checked_add(length).is_none_or(|end| end > bar1_size) {
        return status::NOT_SUPPORTED;
    }
    let mut cur = 0u64;
    while cur < length {
        if !tree.map_page_4k_kind(base + cur, bar1 + vram + cur, false, p, false, mmu_v2::PTE_KIND_PITCH) {
            return status::NO_MEMORY;
        }
        cur += PAGE_4K;
    }
    let st = tree.flush_status();
    unsafe { nv_rs_log_gm10x_peer_map(tree.gpu_id, base, vram, length, length) };
    st
}

/// Maps all 4 KiB pages of the global GR context buffers into `tree`: the 3 circular buffers
/// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`), and on GM10x also the patch buffer and the
/// priv access map (zero elsewhere).
/// On OOM, unmaps every page mapped during this attempt and returns `false` so
/// the caller can fail the bind while leaving `tree.globals_mapped = false` for retry.
#[inline(never)]
fn map_global_ctx_buffers(tree: &mut SysmemPageTree, globals: &[(u64, u64, u64); 5]) -> bool {
    let mut seen = 0;
    for (buf_idx, &(va, phys, size)) in globals.iter().enumerate() {
        if va != 0 && phys != 0 && size != 0 {
            seen += 1;
            let pages = size / PAGE_4K;
            for i in 0..pages {
                if !tree.map_page_4k(
                    va + i * PAGE_4K,
                    phys + i * PAGE_4K,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                ) {
                    for j in 0..i {
                        tree.unmap_page_4k(va + j * PAGE_4K);
                    }
                    for &(prev_va, prev_phys, prev_size) in &globals[..buf_idx] {
                        if prev_va != 0 && prev_phys != 0 && prev_size != 0 {
                            for j in 0..(prev_size / PAGE_4K) {
                                tree.unmap_page_4k(prev_va + j * PAGE_4K);
                            }
                        }
                    }
                    return false;
                }
            }
        }
    }
    // GM10x: success only when at least one buffer existed and every one mapped; all-zero
    // triples (the engine has not allocated them yet) leave `globals_mapped` false for retry.
    seen != 0 || !tree.maxwell
}

/// Notes of the GSP-side bind path into the bring-up note sink (0x4747_08xx).
pub(crate) const NOTE_BIND_FFI_RAN: u32 = 0x4747_0800; // FFI bind ran (handle)

/// The GSP-side bind path (`nv_rs_uvm_iface_bind_channel_resources`) binds the context without
/// going through `Backend::bind_channel`, so the global GR buffers would never be mapped into
/// the channel's VA space and FECS stalls on the switch-in fetching the golden image's buffer
/// VAs (found on GM107). Idempotent via `globals_mapped`; no tree for `(client, gpu_id)` is
/// not a failure.
#[inline(never)]
pub(crate) unsafe fn ensure_globals_mapped(client: u32, gpu_id: u32) -> bool {
    let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id) else {
        return true;
    };
    if tree.globals_mapped {
        return true;
    }
    let globals = unsafe { rmapi_node::global_ctx_buffers_phys(gpu_id) };
    let ok = map_global_ctx_buffers(tree, &globals);
    tree.globals_mapped = ok;
    let _ = tree.flush();
    ok
}

fn alloc_tree(token: u64, gpu_id: u32) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    if let Some(pos) = trees.iter().position(|t| t.active && t.token == token) {
        return Some(&mut trees.as_mut_slice()[pos]);
    }
    let pos = if let Some(pos) = trees.iter().position(|t| !t.active) {
        pos
    } else {
        trees.push(SysmemPageTree::new())?
    };
    let slice = trees.as_mut_slice();
    if slice[pos].init(token, gpu_id) {
        Some(&mut slice[pos])
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct SemPool {
    active: bool,
    owner: usize,
    base: u64,
    length: u64,
}

impl SemPool {
    const fn empty() -> Self {
        Self {
            active: false,
            owner: 0,
            base: 0,
            length: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct SemPage {
    cpu: *mut c_void,
    pool: u32,
    index: u32,
}

impl SemPage {
    const fn empty() -> Self {
        Self {
            cpu: ptr::null_mut(),
            pool: u32::MAX,
            index: 0,
        }
    }
}

struct SemaphorePoolTable {
    pools: KernelVec<SemPool>,
    pages: KernelVec<SemPage>,
}

impl SemaphorePoolTable {
    const fn new() -> Self {
        Self {
            pools: KernelVec::new(),
            pages: KernelVec::new(),
        }
    }

    fn find_pool(&self, owner: usize, base: u64) -> Option<usize> {
        self.pools
            .iter()
            .position(|p| p.active && p.owner == owner && p.base == base)
    }

    fn alloc(&mut self, owner: usize, base: u64, length: u64) -> NvStatus {
        let count = (length / PAGE_4K) as usize;
        if count == 0 || count > u32::MAX as usize {
            return status::INVALID_ARGUMENT;
        }
        let pool_idx = if let Some(idx) = self.pools.iter().position(|p| !p.active) {
            idx
        } else {
            let Some(idx) = self.pools.push(SemPool::empty()) else {
                return status::NO_MEMORY;
            };
            idx
        };
        let pool_id = pool_idx as u32;
        let mut search = 0usize;
        for allocated in 0..count {
            let mut _phys = 0u64;
            let mut cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut _phys, &mut cpu) } != 0 {
                self.free_pool_pages(pool_id);
                return status::NO_MEMORY;
            }
            let entry = SemPage {
                cpu,
                pool: pool_id,
                index: allocated as u32,
            };
            let existing_len = self.pages.len();
            let mut placed = false;
            if search < existing_len {
                let slice = self.pages.as_mut_slice();
                while search < existing_len {
                    if slice[search].pool == u32::MAX {
                        slice[search] = entry;
                        search += 1;
                        placed = true;
                        break;
                    }
                    search += 1;
                }
            }
            if !placed {
                if self.pages.push(entry).is_none() {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                    self.free_pool_pages(pool_id);
                    return status::NO_MEMORY;
                }
                search = self.pages.len();
            }
        }
        self.pools.as_mut_slice()[pool_idx] = SemPool {
            active: true,
            owner,
            base,
            length,
        };
        status::OK
    }

    fn free_pool_pages(&mut self, pool_idx: u32) {
        for slot in self.pages.iter_mut() {
            if slot.pool == pool_idx {
                if !slot.cpu.is_null() {
                    unsafe { nv_rs_uvm_free_pt_page(slot.cpu) };
                }
                *slot = SemPage::empty();
            }
        }
    }

    fn free(&mut self, owner: usize, base: u64) {
        if let Some(pool_idx) = self.find_pool(owner, base) {
            self.free_pool_pages(pool_idx as u32);
            self.pools.as_mut_slice()[pool_idx] = SemPool::empty();
        }
    }

    /// Instead of `free` while a held or kept page tree may map the pool: its pages stay, owned by no file.
    fn disown(&mut self, owner: usize, base: u64) {
        if let Some(pool_idx) = self.find_pool(owner, base) {
            self.pools.as_mut_slice()[pool_idx].owner = KEPT_OWNER;
        }
    }

    fn disown_all_for_owner(&mut self, owner: usize) {
        for pool in self.pools.iter_mut() {
            if pool.active && pool.owner == owner {
                pool.owner = KEPT_OWNER;
            }
        }
    }

    fn free_all_for_owner(&mut self, owner: usize) {
        for pool_idx in 0..self.pools.len() {
            if self.pools.as_slice()[pool_idx].active
                && self.pools.as_slice()[pool_idx].owner == owner
            {
                self.free_pool_pages(pool_idx as u32);
                self.pools.as_mut_slice()[pool_idx] = SemPool::empty();
            }
        }
    }

    fn destroy_all(&mut self, free_pages: bool) {
        if free_pages {
            for slot in self.pages.iter() {
                if !slot.cpu.is_null() {
                    unsafe { nv_rs_uvm_free_pt_page(slot.cpu) };
                }
            }
        }
        self.pages.clear_and_free();
        self.pools.clear_and_free();
    }
}

static mut SEM_POOLS: SemaphorePoolTable = SemaphorePoolTable::new();
static mut CURRENT_MMAP_VMA: *mut c_void = ptr::null_mut();
static mut CURRENT_UVM_FILE: usize = 0;

fn valid(file: *mut UvmFile) -> bool {
    !file.is_null() && (file as usize).is_multiple_of(mem::align_of::<UvmFile>())
}

/// Per-ioctl output shared with the C logging adapter. Stage is a static C string.
#[repr(C)]
#[derive(Default)]
pub struct ExternalMapDiagnostic {
    stage: *const c_char,
    gpu_minor: i32,
    mapped_bytes: u64,
}

/// Kernel UVM backend bridging `va_space::KernelFile` to the 5-level GV100 sysmem page tree
/// and the RM API node.
#[derive(Default)]
struct KernelUvmBackend {
    diagnostic: ExternalMapDiagnostic,
}

impl Backend for KernelUvmBackend {
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        if rm.control_fd >= 0 && rm.client != 0 && rm.object != 0 {
            let st =
                unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
            if st != status::OK {
                return Ok(Err(st));
            }
        }
        let Some((minor, _)) = (unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }) else {
            return Ok(Err(NvStatus(0x12))); // NV_ERR_GPU_UUID_NOT_FOUND
        };
        let arch = unsafe { rmapi_node::gpu_arch_of_minor(minor) };
        Ok(Ok(GpuProperties::for_arch(minor, *uuid, arch)))
    }

    fn release_gpu(&mut self, _gpu: u8) -> Result<(), Unavailable> {
        Ok(())
    }

    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<u64, NvStatus>, Unavailable> {
        let st = unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
        if st != status::OK {
            return Ok(Err(st));
        }
        let token = (u64::from(rm.client) << 32) | u64::from(rm.object);
        let gpu_id = unsafe { rmapi_node::gpu_id_of_minor(gpu) }.unwrap_or(0);
        if alloc_tree(token, gpu_id).is_none() {
            return Ok(Err(status::NO_MEMORY));
        }
        Ok(Ok(token))
    }

    fn set_page_directory(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if tree.root_phys == 0 {
            return Ok(status::INVALID_STATE);
        }
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        if tree.vidmem != 0 {
            // `uvm_pt_vidmem`: the whole tree is in video memory before a channel can point at
            // it; the PDB then targets video memory with VOL clear
            if tree.root_gpu == 0 || !tree.sync_vram() {
                return Ok(status::INVALID_STATE);
            }
            return Ok(unsafe {
                rmapi_node::set_vaspace_page_directory_video(client, handle, tree.root_gpu)
            });
        }
        // GM10x: the tree root is a VRAM PDE table (stock CUDA directory): commit it with the
        // vidmem aperture and 2048 PDE entries, so the instance-block PDB gets aperture 0 and
        // the 40-bit limit from `VaSpace`.
        if tree.maxwell {
            return Ok(unsafe {
                rmapi_node::set_vaspace_page_directory_full(
                    client,
                    handle,
                    Some(tree.root_phys),
                    MAXWELL_ROOT_PDES as u32,
                    false,
                )
            });
        }
        Ok(unsafe { rmapi_node::set_vaspace_page_directory(client, handle, Some(tree.root_phys)) })
    }

    fn destroy_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let st = unsafe { rmapi_node::set_vaspace_page_directory(client, handle, None) };
        // When UNSET fails on any build (not only GA10x), GPU channels or deferred
        // `vma_closed` drains may still rely on this tree to flush pending translations
        // before freeing host backing pages — keep the tree (leak, never UAF/reuse).
        if st != status::OK {
            return Ok(());
        }
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let had_cached_sysmem = tree.has_cached_sysmem;
            let gpu_id = tree.gpu_id;
            let _ = tree.flush();
            if had_cached_sysmem {
                let st = unsafe { rmapi_node::flush_gpu_l2_sysmem(gpu_id) };
                if st != status::OK {
                    if tree.hold == TreeHold::Normal {
                        tree.hold = TreeHold::Unstopped;
                    }
                    return Err(Unavailable("GPU L2 sysmem eviction failed"));
                }
            }
            tree.destroy();
        }
        Ok(())
    }

    fn hold_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel in it was not confirmed stopped and may still reach what this tree maps: from now on the file's
        // semaphore pools stay allocated (`semaphore_pool_free`, `nv_rs_uvm_file_release`).
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            if tree.hold == TreeHold::Normal {
                tree.hold = TreeHold::Unstopped;
            }
        }
        Ok(())
    }

    fn keep_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel in it was not confirmed stopped, so the GPU may still walk this tree and reach what it maps: no
        // UNSET, unmap or free, as for a failed UNSET above. Token 0 (no RM client handle is 0) keeps any later
        // lookup or `alloc_tree` from finding it again; `Kept` keeps the file's semaphore pools and every file-wide
        // mapping out of it.
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.token = 0;
            tree.hold = TreeHold::Kept;
        }
        Ok(())
    }

    fn external_map_table_full(&mut self, gpu: u8) {
        self.diagnostic = ExternalMapDiagnostic {
            stage: c"map-table".as_ptr(),
            gpu_minor: i32::from(gpu),
            mapped_bytes: 0,
        };
    }

    fn map_external(
        &mut self,
        gpu_va_space: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        let st = unsafe {
            rmapi_node::uvm_may_use_rm_object(memory.control_fd, memory.client, memory.object)
        };
        if st != status::OK {
            return Ok(st);
        }
        let Some((is_video, mem_gpu_id, token_or_vram, size, obj_pte_kind, gpu_cacheable)) =
            (unsafe { rmapi_node::lookup_memory(memory.client, memory.object) })
        else {
            return Ok(status::INVALID_ARGUMENT);
        };
        if offset.checked_add(length).is_none_or(|end| end > size) {
            return Ok(status::INVALID_ARGUMENT);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let is_peer_vram = is_video && tree.gpu_id != 0 && mem_gpu_id != tree.gpu_id;
        let default_cached = gpu_cacheable && !is_peer_vram;
        let (mut prot, mut cached) = mmu_v2::decode_external_attrs(
            attributes.mapping_type,
            attributes.caching_type,
            default_cached,
        );
        if is_peer_vram {
            // Peer VRAM (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY`): uncached in local L2 (`VOL=1`).
            // Preserve `ReadWriteAtomic` (`ATOMIC_DISABLE=0`) over NVLink 2.0 peers (`uvm_volta_mmu.c:178-251`),
            // and downgrade to `ReadWrite` (`ATOMIC_DISABLE=1`) only for PCIe P2P peers.
            cached = false;
            let has_nvlink = unsafe {
                rmapi_node::nvlink_link_count(tree.gpu_id, mem_gpu_id) > 0
                    && rmapi_node::nvlink_link_count(mem_gpu_id, tree.gpu_id) > 0
            };
            prot = mmu_v2::peer_protection(prot, has_nvlink);
        }
        let kind = if is_peer_vram {
            mmu_v2::PTE_KIND_PITCH
        } else if attributes.format_type == 1 {
            mmu_v2::PTE_KIND_GENERIC_16BX2
        } else {
            u64::from(obj_pte_kind)
        };
        if is_video {
            if (base & (PAGE_4K - 1)) != 0
                || (offset & (PAGE_4K - 1)) != 0
                || (length & (PAGE_4K - 1)) != 0
            {
                return Ok(status::INVALID_ARGUMENT);
            }
            // GM10x has neither the GV100 P2P mailbox nor v2 PTEs: `ensure_p2p_peer_id` would
            // write GV100 register offsets into the die, and a v2 peer PTE is garbage in a v1
            // table (2026-12-06: a forced P2P copy then hung an M10 die's copy engine). Only
            // the opt-in owner-BAR1 window (`force_p2p` bit 0x1000) maps a peer.
            #[cfg(not(nv_rs_edu_guest))]
            if is_peer_vram && tree.maxwell {
                let Some((bar1, bar1_size)) = (unsafe { rmapi_node::gm10x_peer_bar1(tree.gpu_id, mem_gpu_id) })
                else {
                    return Ok(status::NOT_SUPPORTED);
                };
                // All or nothing: a range that leaves the window is refused before any PTE is
                // written, so CUDA gets an error instead of a mapping that hangs the copy engine.
                let gpu = tree.gpu_id;
                let pre = unsafe {
                    rmapi_node::visit_video_range(
                        memory.client,
                        memory.object,
                        offset,
                        length,
                        |cur, seg_phys, seg_len| {
                            if seg_phys.checked_add(seg_len).is_none_or(|end| end > bar1_size) {
                                nv_rs_log_gm10x_peer_map(gpu, base + cur, seg_phys, seg_len, 0);
                                return Err(status::NOT_SUPPORTED);
                            }
                            Ok(())
                        },
                    )
                };
                if let Err(st) = pre {
                    return Ok(st);
                }
                let res = unsafe {
                    rmapi_node::visit_video_range(
                        memory.client,
                        memory.object,
                        offset,
                        length,
                        |cur, seg_phys, seg_len| {
                            let st = map_peer_bar1_v1(
                                tree, base + cur, bar1, bar1_size, seg_phys, seg_len, attributes,
                            );
                            if st == status::OK { Ok(()) } else { Err(st) }
                        },
                    )
                };
                return Ok(match res {
                    Ok(_) => status::OK,
                    Err(st) => {
                        tree.unmap_range(base, length);
                        let _ = tree.flush();
                        st
                    }
                });
            }
            let mut peer_id: Option<u8> = None;
            // Preflight all segments before writing any PTE: reject unaligned segments and
            // resolve non-BAR1 peer-ID eligibility up front so a failing later segment cannot
            // leave an earlier BAR1/P2P prefix mapped on this GPU.
            let preflight = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        if (cur & (PAGE_4K - 1)) != 0
                            || (seg_phys & (PAGE_4K - 1)) != 0
                            || (seg_len & (PAGE_4K - 1)) != 0
                        {
                            return Err(status::INVALID_ARGUMENT);
                        }
                        if is_peer_vram {
                            #[cfg(not(nv_rs_edu_guest))]
                            if crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            )
                            .is_some()
                            {
                                return Ok(());
                            }
                            if peer_id.is_none() {
                                let Some(pid) =
                                    rmapi_node::ensure_p2p_peer_id(tree.gpu_id, mem_gpu_id)
                                else {
                                    return Err(status::INVALID_STATE);
                                };
                                peer_id = Some(pid);
                            }
                        }
                        Ok(())
                    },
                )
            };
            if let Err(st) = preflight {
                return Ok(st);
            }
            let mut wrote_non_bar1 = false;
            let mut mapped_bytes = 0u64;
            let map_res = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        // a peer pair with a GA10x GPU: the owner's video memory through its BAR1 window,
                        // system-memory PTEs (uncached, no atomics, pitch): a PCIe write to the peer's BAR; no mailbox
                        #[cfg(not(nv_rs_edu_guest))]
                        if is_peer_vram {
                            if let Some(bus) = crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            ) {
                                let st = map_peer_bar1(tree, base + cur, bus, seg_len, attributes);
                                return if st == status::OK {
                                    mapped_bytes = mapped_bytes.saturating_add(seg_len);
                                    Ok(())
                                } else {
                                    Err(st)
                                };
                            }
                        }
                        let pid = if is_peer_vram {
                            peer_id.ok_or(status::INVALID_STATE)?
                        } else {
                            0
                        };
                        wrote_non_bar1 = true;
                        let mut seg_off = 0u64;
                        while seg_off < seg_len {
                            let va = base + cur + seg_off;
                            let phys = seg_phys + seg_off;
                            if (va & (PAGE_2M - 1)) == 0
                                && (phys & (PAGE_2M - 1)) == 0
                                && (seg_len - seg_off) >= PAGE_2M
                            {
                                let pte = if is_peer_vram {
                                    mmu_v2::make_pte_peer_4k_kind(phys, pid, prot, cached, kind)
                                } else {
                                    mmu_v2::make_pte_4k_kind(phys, true, prot, cached, kind)
                                };
                                match tree.write_pte_2m(va, pte) {
                                    HugeMapResult::Mapped => {
                                        seg_off += PAGE_2M;
                                        mapped_bytes = mapped_bytes.saturating_add(PAGE_2M);
                                        continue;
                                    }
                                    HugeMapResult::NoMemory => return Err(status::NO_MEMORY),
                                    HugeMapResult::HasSubtable => {}
                                }
                            }
                            let mapped = if is_peer_vram {
                                let pte =
                                    mmu_v2::make_pte_peer_4k_kind(phys, pid, prot, cached, kind);
                                tree.write_pte_4k(va, pte)
                            } else {
                                tree.map_page_4k_kind(va, phys, true, prot, cached, kind)
                            };
                            if !mapped {
                                return Err(status::NO_MEMORY);
                            }
                            seg_off += PAGE_4K;
                            mapped_bytes = mapped_bytes.saturating_add(PAGE_4K);
                        }
                        Ok(())
                    },
                )
            };
            if let Err(st) = map_res {
                if mapped_bytes > 0 {
                    tree.unmap_range(base, mapped_bytes);
                    let _ = tree.flush();
                }
                return Ok(st);
            }
            if wrote_non_bar1 {
                let _ = tree.flush();
            }
            return Ok(status::OK);
        }
        if (base & (PAGE_4K - 1)) != 0
            || (offset & (PAGE_4K - 1)) != 0
            || (length & (PAGE_4K - 1)) != 0
        {
            return Ok(status::INVALID_ARGUMENT);
        }
        let start_page = offset / PAGE_4K;
        let gpu_id = tree.gpu_id;
        let result = map_external_host_pages(
            length,
            |start, out| unsafe {
                nv_rs_rmapi_os_page_dma_batch(
                    gpu_id,
                    token_or_vram,
                    start_page + start,
                    out.len() as u64,
                    out.as_mut_ptr(),
                ) == 0
            },
            |bytes, dma| tree.map_page_4k_kind(base + bytes, dma, false, prot, cached, kind),
        );
        // a flush that fails after every PTE was written is rolled back here too
        let result = finish_external_host_map(result, length, || tree.flush());
        if let Err(failure) = result {
            self.diagnostic = ExternalMapDiagnostic {
                stage: failure.stage.as_ptr(),
                gpu_minor: unsafe { rmapi_node::lookup_gpu_by_uuid(&attributes.gpu_uuid) }
                    .map_or(-1, |(minor, _)| i32::from(minor)),
                mapped_bytes: failure.mapped_bytes,
            };
            if failure.mapped_bytes > 0 {
                let had_cached_sysmem = tree.unmap_range(base, failure.mapped_bytes);
                // `flush` (not a bare `flush_gpu_tlb` on `root_phys`): with `uvm_pt_vidmem` the
                // cleared entries must reach the video-memory copy of the tree first
                let _ = tree.flush();
                if had_cached_sysmem {
                    let st = unsafe { rmapi_node::flush_gpu_l2_sysmem(tree.gpu_id) };
                    if st != status::OK {
                        return Ok(st);
                    }
                }
            }
            return Ok(failure.status);
        }
        if cached {
            let st = unsafe { rmapi_node::flush_gpu_l2_sysmem(tree.gpu_id) };
            if st != status::OK {
                tree.unmap_range(base, length);
                let _ = tree.flush();
                return Ok(st);
            }
        }
        Ok(status::OK)
    }

    fn unmap_external(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let had_cached_sysmem = tree.unmap_range(base, length);
            let _ = tree.flush();
            if had_cached_sysmem {
                let st = unsafe { rmapi_node::flush_gpu_l2_sysmem(tree.gpu_id) };
                if st != status::OK {
                    return Err(Unavailable("GPU L2 sysmem eviction failed"));
                }
            }
        }
        Ok(())
    }

    fn retain_channel(
        &mut self,
        _gpu_va_space: u64,
        _channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        Err(Unavailable("use retain_channel_into"))
    }

    fn retain_channel_into(
        &mut self,
        _gpu_va_space: u64,
        channel: &RmUserObject,
        out: &mut ChannelInfo,
    ) -> Result<NvStatus, Unavailable> {
        let st = unsafe {
            rmapi_node::uvm_may_use_rm_object(channel.control_fd, channel.client, channel.object)
        };
        if st != status::OK {
            return Ok(st);
        }
        // a GA10x channel lives in GSP-RM; its context buffers come from the kernel side (ga10x_objects.rs)
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_route::ga10x_retain_into(channel.client, channel.object, out) {
            return Ok(status::OK);
        }
        let (runlist_id, group_id, _chid, _inst_addr, graphics, ctx_vram, ctx_size) =
            match unsafe { rmapi_node::lookup_channel(channel.client, channel.object) } {
                Ok(found) => found,
                Err(st) => return Ok(st),
            };
        // channel_alloc already wrote the exact GV100 PDB words (0x200..0x20c, 0x298, 0x2a0..)
        // via channel_image::PdbWords using the PageDir committed in set_page_directory.
        out.token = (u64::from(channel.client) << 32) | u64::from(channel.object);
        out.runlist_id = runlist_id;
        out.tsg = Some(group_id);
        if graphics && ctx_vram != 0 && ctx_size != 0 {
            out.resources[0] = ChannelResource {
                id: 0,
                descriptor: ctx_vram,
                alignment: PAGE_4K,
                size: ctx_size,
                page_size: PAGE_4K,
            };
            out.resource_count = 1;
        } else {
            out.resource_count = 0;
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn map_channel_resource(
        &mut self,
        gpu_va_space: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::OK);
        };
        if resource.descriptor == 0 || resource.size == 0 {
            return Ok(status::OK);
        }
        // bit 63 of a GA10x resource address marks system memory (the FECS event buffer)
        let (descriptor, video) = (
            resource.descriptor & !(1u64 << 63),
            resource.descriptor >> 63 == 0,
        );
        let pages = resource.size / PAGE_4K;
        for i in 0..pages {
            if !tree.map_page_4k(
                va + i * PAGE_4K,
                descriptor + i * PAGE_4K,
                video,
                Protection::ReadWriteAtomic,
                true,
            ) {
                if i > 0 {
                    for j in 0..i {
                        tree.unmap_page_4k(va + j * PAGE_4K);
                    }
                    let _ = tree.flush();
                }
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(tree.flush_status())
    }

    fn unmap_channel_resource(
        &mut self,
        gpu_va_space: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            for i in 0..(size / PAGE_4K) {
                tree.unmap_page_4k(va + i * PAGE_4K);
            }
        }
        Ok(())
    }

    fn bind_channel(
        &mut self,
        channel: u64,
        resources: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        // GA10x: GSP-RM binds the buffers at UVM's VAs (PROMOTE_CTX); the mappings are in place
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(st) = crate::gsp_route::ga10x_bind(client, handle, resources) {
            return Ok(NvStatus(st));
        }
        let gpu_id = match unsafe { rmapi_node::channel_gpu_id(client, handle) } {
            Ok(id) => id,
            Err(st) => return Ok(st),
        };
        if let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id) {
            // Map the 3 global GR circular buffers (BUNDLE_CB, PAGEPOOL, ATTRIBUTE_CB)
            // referenced by the saved golden context image once per V2 VA space, before
            // promoting the channel context so OOM leaves channel state untouched and
            // fails the current bind while preserving retry on a later bind.
            if !resources.is_empty() && !tree.globals_mapped {
                let globals = unsafe { rmapi_node::global_ctx_buffers_phys(gpu_id) };
                if !map_global_ctx_buffers(tree, &globals) {
                    let _ = tree.flush();
                    return Ok(status::NO_MEMORY);
                }
                tree.globals_mapped = true;
            }
        }
        let (st, gpu_id) = unsafe { rmapi_node::bind_channel_context(client, handle, resources) };
        if let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id) {
            let _ = tree.flush();
        }
        Ok(st)
    }

    fn stop_channel(&mut self, channel: u64, immediate: bool) -> Result<ChannelStop, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        Ok(unsafe { rmapi_node::stop_channel_context(client, handle, immediate) })
    }

    fn release_channel(&mut self, _channel: u64) -> Result<(), Unavailable> {
        Ok(())
    }

    #[inline(never)]
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        Ok(table.alloc(owner, base, length))
    }

    fn semaphore_pool_map_kernel(&mut self, _base: u64, _gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }

    #[inline(never)]
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
        protection: Protection,
        cached: bool,
    ) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 {
                let va = base + u64::from(slot.index) * PAGE_4K;
                let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, slot.cpu) };
                if dma == 0 || !tree.map_page_4k(va, dma, false, protection, cached) {
                    return Ok(status::NO_MEMORY);
                }
            }
        }
        let st = tree.flush_status();
        if st != status::OK {
            return Ok(st);
        }
        if cached {
            let st = unsafe { rmapi_node::flush_gpu_l2_sysmem(tree.gpu_id) };
            if st != status::OK {
                for slot in table.pages.iter() {
                    if slot.pool == pool_idx as u32 {
                        let va = base + u64::from(slot.index) * PAGE_4K;
                        tree.unmap_page_4k(va);
                    }
                }
                let _ = tree.flush();
                if tree.hold == TreeHold::Normal {
                    tree.hold = TreeHold::Unstopped;
                }
                return Ok(st);
            }
        }
        Ok(status::OK)
    }

    fn semaphore_pool_unmap_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        if let Some(pool_idx) = table.find_pool(owner, base) {
            let length = table.pools.as_slice()[pool_idx].length;
            if let Some(tree) = find_tree_mut(gpu_va_space) {
                let mut had_cached_sysmem = false;
                for i in 0..(length / PAGE_4K) {
                    had_cached_sysmem |= tree.unmap_page_4k(base + i * PAGE_4K);
                }
                let _ = tree.flush();
                if had_cached_sysmem {
                    let st = unsafe { rmapi_node::flush_gpu_l2_sysmem(tree.gpu_id) };
                    if st != status::OK {
                        if tree.hold == TreeHold::Normal {
                            tree.hold = TreeHold::Unstopped;
                        }
                        return Err(Unavailable("GPU L2 sysmem eviction failed"));
                    }
                }
            }
        }
        Ok(())
    }

    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 {
                let va = base + u64::from(slot.index) * PAGE_4K;
                if unsafe { nv_rs_uvm_insert_page(vma, va, slot.cpu) } != 0 {
                    return Ok(status::NO_MEMORY);
                }
            }
        }
        Ok(status::OK)
    }

    fn semaphore_pool_free(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        // a held or kept page tree (`hold_gpu_va_space`, `keep_gpu_va_space`) may still map the pool for a channel
        // that was not confirmed stopped
        if keeps_memory(owner) {
            table.disown(owner, base);
        } else {
            table.free(owner, base);
        }
        Ok(())
    }

    fn map_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let pages = length / PAGE_4K;
        for i in 0..pages {
            if !tree.map_sked_reflected_4k(base + i * PAGE_4K) {
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(tree.flush_status())
    }

    fn unmap_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            for i in 0..(length / PAGE_4K) {
                tree.unmap_page_4k(base + i * PAGE_4K);
            }
            let _ = tree.flush();
        }
        Ok(())
    }

    #[inline(never)]
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if length == 0 || !length.is_multiple_of(PAGE_4K) || length > MAX_MANAGED_BYTES {
            return Ok(status::NO_MEMORY);
        }
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let slot_idx = if let Some(idx) = table.iter().position(|e| !e.active && !e.pending_free) {
            idx
        } else {
            let Some(idx) = table.push(ManagedRange::empty()) else {
                return Ok(status::NO_MEMORY);
            };
            idx
        };
        let pages = (length / PAGE_4K) as usize;
        let ptr_array = unsafe {
            nv_rs_uvm_kvzalloc(pages.saturating_mul(mem::size_of::<*mut c_void>()))
                .cast::<*mut c_void>()
        };
        if ptr_array.is_null() {
            return Ok(status::NO_MEMORY);
        }
        let on_demand = unsafe { rmapi_node::is_replayable_fault_buffer_enabled() };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut allocated = 0usize;
        let mut failed = false;
        for i in 0..pages {
            let mut phys = 0u64;
            let mut cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) } != 0 {
                failed = true;
                break;
            }
            unsafe { ptr::write(ptr_array.add(i), cpu) };
            allocated = i + 1;
            let va = base + (i as u64) * PAGE_4K;
            if unsafe { nv_rs_uvm_insert_page(vma, va, cpu) } != 0 {
                failed = true;
                break;
            }
            if !on_demand {
                for tree in trees.iter_mut() {
                    if takes_owner_mappings(tree, owner) {
                        let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                        if dma == 0
                            || !tree.map_page_4k(va, dma, false, Protection::ReadWriteAtomic, false)
                        {
                            failed = true;
                            break;
                        }
                    }
                }
            }
            if failed {
                break;
            }
        }
        if failed {
            for i in 0..allocated {
                if !on_demand {
                    for tree in trees.iter_mut() {
                        if takes_owner_mappings(tree, owner) {
                            tree.unmap_page_4k(base + (i as u64) * PAGE_4K);
                        }
                    }
                }
                let cpu = unsafe { ptr::read(ptr_array.add(i)) };
                if !cpu.is_null() {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                }
            }
            unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
            if !on_demand {
                for tree in trees.iter_mut() {
                    if takes_owner_mappings(tree, owner) {
                        if !tree.flush_trylock() {
                            TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
                        }
                    }
                }
            }
            return Ok(status::NO_MEMORY);
        }
        if !on_demand {
            for tree in trees.iter_mut() {
                if takes_owner_mappings(tree, owner) {
                    if !tree.flush_trylock() {
                        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
                    }
                }
            }
        }
        table.as_mut_slice()[slot_idx] = ManagedRange {
            active: true,
            pending_free: false,
            owner,
            base,
            pages: pages as u32,
            cpu_pages: ptr_array,
        };
        if on_demand {
            unsafe { nv_rs_uvm_fault_poll_start() };
        }
        Ok(status::OK)
    }

    fn managed_unmap(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        if let Some(slot) = table
            .iter_mut()
            .find(|e| e.active && e.owner == owner && e.base == base)
        {
            free_managed_range_slot(slot, false);
        }
        Ok(())
    }

    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.pools.iter().position(|p| {
            p.active && p.owner == owner && addr >= p.base && addr + 4 <= p.base + p.length
        }) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let rel = addr - table.pools.as_slice()[pool_idx].base;
        let page_idx = (rel / PAGE_4K) as u32;
        let page_off = (rel % PAGE_4K) as u32;
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 && slot.index == page_idx && !slot.cpu.is_null() {
                unsafe { nv_rs_uvm_write32(slot.cpu, page_off, payload) };
                return Ok(status::OK);
            }
        }
        Ok(status::INVALID_ADDRESS)
    }

    #[inline(never)]
    fn managed_prefetch_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let tree_owner = tree.owner;
        if !length.is_multiple_of(PAGE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        let pages = length / PAGE_4K;
        // A one-page request needs one range lookup and the same two DMA
        // translations as the general preflight/write path.
        if pages == 1 {
            let Some(range) = table.iter().find(|r| {
                r.active
                    && (tree_owner == 0 || r.owner == tree_owner)
                    && base >= r.base
                    && base < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
            }) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((base - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() || unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) } == 0 {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if !tree.map_page_4k(base, phys, false, Protection::ReadWriteAtomic, false) {
                return Ok(status::NO_MEMORY);
            }
            unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) };
            return Ok(status::OK);
        }
        let bounds = |r: &ManagedRange| {
            (r.active && (tree_owner == 0 || r.owner == tree_owner))
                .then(|| (r.base, r.base.saturating_add(u64::from(r.pages) * PAGE_4K)))
        };
        let mut cursor = RangeCursor::new(table.as_slice(), bounds);
        // Preflight range lookup and DMA translation before writing any PTE so
        // an invalid tail page never leaves a partial prefix mapped.
        for i in 0..pages {
            let Some(va) = i.checked_mul(PAGE_4K).and_then(|d| base.checked_add(d)) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let Some(range) = cursor.find(va) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() {
                return Ok(status::INVALID_ADDRESS);
            }
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if phys == 0 {
                return Ok(status::INVALID_ADDRESS);
            }
        }
        for i in 0..pages {
            let va = base + i * PAGE_4K;
            let Some(range) = cursor.find(va) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if !tree.map_page_4k(va, phys, false, Protection::ReadWriteAtomic, false) {
                if i > 0 {
                    let _ = tree.flush();
                }
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(tree.flush_status())
    }

    #[inline(never)]
    fn managed_unmap_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if length == 0 {
            return Ok(());
        }
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.unmap_range(base, length);
            let _ = tree.flush();
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ManagedRange {
    active: bool,
    pending_free: bool,
    owner: usize,
    base: u64,
    pages: u32,
    cpu_pages: *mut *mut c_void,
}

impl ManagedRange {
    const fn empty() -> Self {
        Self {
            active: false,
            pending_free: false,
            owner: 0,
            base: 0,
            pages: 0,
            cpu_pages: ptr::null_mut(),
        }
    }
}

static mut MANAGED_RANGES: KernelVec<ManagedRange> = KernelVec::new();
static TLB_FLUSH_PENDING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn free_managed_backing_pages(pages: usize, ptr_array: *mut *mut c_void) {
    if !ptr_array.is_null() {
        for i in 0..pages {
            let cpu = unsafe { ptr::read(ptr_array.add(i)) };
            if !cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page(cpu) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
    }
}

fn drain_deferred_tlb_and_frees(rmapi_lock_held: bool) {
    let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    let has_pending_free = ranges.iter().any(|s| s.pending_free);
    let need_flush =
        TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire) || has_pending_free;
    if !need_flush {
        return;
    }
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let mut all_flushed = true;
    for tree in trees.iter_mut() {
        if tree.active {
            if rmapi_lock_held {
                if !tree.flush() {
                    all_flushed = false;
                }
            } else if !tree.flush_trylock() {
                all_flushed = false;
            }
        }
    }
    if !all_flushed {
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        return;
    }
    TLB_FLUSH_PENDING.store(false, core::sync::atomic::Ordering::Release);
    for slot in ranges.iter_mut() {
        if slot.pending_free {
            free_managed_backing_pages(slot.pages as usize, slot.cpu_pages);
            *slot = ManagedRange::empty();
        }
    }
}

fn free_managed_range_slot(slot: &mut ManagedRange, rmapi_lock_held: bool) {
    if !slot.active {
        return;
    }
    let owner = slot.owner;
    let pages = slot.pages as usize;
    let ptr_array = slot.cpu_pages;
    let base = slot.base;
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let total_len = (pages as u64).saturating_mul(PAGE_4K);
    // 1. Unmap both 4 KiB and 2 MiB THP PDE0 entries before flushing TLB.
    for tree in trees.iter_mut() {
        if tree.active && tree.owner == owner {
            tree.unmap_range(base, total_len);
        }
    }
    // 2. Flush GPU TLBs before returning backing host pages to Linux.
    let mut all_flushed = true;
    for tree in trees.iter_mut() {
        if tree.active && tree.owner == owner {
            if rmapi_lock_held {
                if !tree.flush() {
                    all_flushed = false;
                }
            } else if !tree.flush_trylock() {
                all_flushed = false;
            }
        }
    }
    // 3. Free backing host pages only after GPU TLB invalidation has completed.
    //    If trylock contended under mmap_lock, keep ownership in-place in this
    //    slot (allocation-free) marked `pending_free` until the next TLB flush.
    if all_flushed || ptr_array.is_null() {
        free_managed_backing_pages(pages, ptr_array);
        *slot = ManagedRange::empty();
    } else {
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        slot.active = false;
        slot.pending_free = true;
        slot.owner = 0;
        slot.base = 0;
        unsafe { nv_rs_uvm_schedule_deferred_drain() };
    }
}

fn free_managed_ranges_for_owner(owner: usize, rmapi_lock_held: bool) {
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    for slot in table.iter_mut() {
        if slot.active && slot.owner == owner {
            free_managed_range_slot(slot, rmapi_lock_held);
        }
    }
}

/// On-demand `FaultPageMapper` bridging GV100 replayable MMU faults to `MANAGED_RANGES`
/// and active `PAGE_TREES`.
struct ManagedFaultMapper {
    faulting_gpu_id: u32,
}

impl FaultPageMapper for ManagedFaultMapper {
    fn set_faulting_gpu(&mut self, gpu_id: u32) {
        self.faulting_gpu_id = gpu_id;
    }

    fn map_fault_page(&mut self, fault: &CoalescedFault) -> FaultMapResult {
        let va = fault.page_va;
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let trees_ro = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        let Some(range) = table.iter().find(|r| {
            r.active
                && va >= r.base
                && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
                && trees_ro.iter().any(|t| {
                    t.active
                        && (self.faulting_gpu_id == 0 || t.gpu_id == self.faulting_gpu_id)
                        && (r.owner == 0 || t.owner == 0 || t.owner == r.owner)
                })
        }) else {
            return FaultMapResult::Cancel;
        };
        let page_idx = ((va - range.base) / PAGE_4K) as usize;
        if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
            return FaultMapResult::Cancel;
        }
        let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
        if cpu.is_null() {
            return FaultMapResult::Cancel;
        }
        let aligned_va_opt =
            nv_rs_core::uvm::replayable_faults::coalesce_2m_pmd_base(va, range.base, range.pages);

        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut mapped_any = false;
        let mut mapped_faulting = false;
        let mut target_pdb = 0u64;
        let mut active_trees = 0u32;
        for tree in trees.iter_mut() {
            if !tree.active {
                continue;
            }
            if self.faulting_gpu_id != 0 && tree.gpu_id != self.faulting_gpu_id {
                continue;
            }
            if range.owner != 0 && tree.owner != 0 && tree.owner != range.owner {
                continue;
            }
            {
                active_trees += 1;
                let is_faulting = self.faulting_gpu_id != 0 && tree.gpu_id == self.faulting_gpu_id;
                // Finding A (integrated / unified-memory THP preservation): if the
                // faulting VA lies inside a 2 MiB-aligned sub-range whose 512 backing
                // pages are DMA-contiguous and 2 MiB-aligned on this GPU, install a single
                // 2 MiB PDE0 entry instead of splitting into 512 x 4 KiB PTEs.
                if let Some(aligned_va) = aligned_va_opt {
                    let base_idx = ((aligned_va - range.base) / PAGE_4K) as usize;
                    let base_cpu = unsafe { ptr::read(range.cpu_pages.add(base_idx)) };
                    if !base_cpu.is_null() {
                        let base_dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, base_cpu) };
                        if base_dma != 0 && (base_dma & (PAGE_2M - 1)) == 0 {
                            let mut contiguous = true;
                            for i in 1..512usize {
                                let c = unsafe { ptr::read(range.cpu_pages.add(base_idx + i)) };
                                if c.is_null()
                                    || unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, c) }
                                        != base_dma + (i as u64) * PAGE_4K
                                {
                                    contiguous = false;
                                    break;
                                }
                            }
                            if contiguous {
                                let pte = mmu_v2::make_pte_4k_kind(
                                    base_dma,
                                    false,
                                    Protection::ReadWriteAtomic,
                                    false,
                                    mmu_v2::PTE_KIND_PITCH,
                                );
                                if tree.write_pte_2m(aligned_va, pte) == HugeMapResult::Mapped {
                                    mapped_any = true;
                                    if is_faulting {
                                        mapped_faulting = true;
                                    }
                                    target_pdb = tree.gpu_root();
                                    continue;
                                }
                            }
                        }
                    }
                }
                let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                if dma != 0 && tree.map_page_4k(va, dma, false, Protection::ReadWriteAtomic, false)
                {
                    mapped_any = true;
                    if is_faulting {
                        mapped_faulting = true;
                    }
                    target_pdb = tree.gpu_root();
                }
            }
        }
        let ok = if self.faulting_gpu_id != 0 {
            mapped_faulting
        } else {
            mapped_any
        };
        if !ok {
            return FaultMapResult::Cancel;
        }
        // `uvm_pt_vidmem`: the new entries reach video memory before the replay's invalidate
        for tree in trees.iter_mut() {
            if tree.active && tree.vidmem != 0 && !tree.sync_vram() {
                return FaultMapResult::Cancel;
            }
        }
        let pdb_phys = if active_trees == 1 { target_pdb } else { 0 };
        FaultMapResult::Mapped { pdb_phys }
    }
}

/// Services pending GV100 replayable MMU faults under `nv_rs_uvm_lock`.
/// Returns the raw fault packet count serviced in this pass.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock`; `pages_mapped_out` and `replays_out` are optional writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_service_replayable_faults(
    pages_mapped_out: *mut u32,
    replays_out: *mut u32,
    cancelled_gpu_id_out: *mut u32,
    cancelled_inst_ptr_out: *mut u64,
    cancelled_va_out: *mut u64,
) -> u32 {
    unsafe {
        if !cancelled_gpu_id_out.is_null() {
            ptr::write(cancelled_gpu_id_out, 0);
        }
        if !cancelled_inst_ptr_out.is_null() {
            ptr::write(cancelled_inst_ptr_out, 0);
        }
        if !cancelled_va_out.is_null() {
            ptr::write(cancelled_va_out, 0);
        }
        let _locked = RmLocked::enter();
        let mut mapper = ManagedFaultMapper { faulting_gpu_id: 0 };
        if let Some((summary, cancelled_gpu_id)) =
            rmapi_node::service_replayable_faults(&mut mapper)
        {
            if !pages_mapped_out.is_null() {
                ptr::write(pages_mapped_out, summary.pages_mapped);
            }
            if !replays_out.is_null() {
                ptr::write(
                    replays_out,
                    u32::from(
                        summary.replay_issued
                            != nv_rs_core::uvm::replayable_faults::ReplayType::None,
                    ),
                );
            }
            if let Some(fatal) = summary.first_cancelled {
                if !cancelled_gpu_id_out.is_null() {
                    ptr::write(cancelled_gpu_id_out, cancelled_gpu_id);
                }
                if !cancelled_inst_ptr_out.is_null() {
                    ptr::write(cancelled_inst_ptr_out, fatal.inst_ptr);
                }
                if !cancelled_va_out.is_null() {
                    ptr::write(cancelled_va_out, fatal.page_va);
                }
            }
            summary.raw_fetched
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_size() -> usize {
    mem::size_of::<UvmFile>()
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_align() -> usize {
    mem::align_of::<UvmFile>()
}

/// # Safety
/// `file` is exclusive writable storage of `nv_rs_uvm_file_size()` bytes; caller holds
/// `nv_rs_rmapi_node_lock()` so the process's negotiated RM version can be latched once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_init(file: *mut UvmFile) -> i32 {
    unsafe {
        if !valid(file) {
            return EINVAL;
        }
        let src = ptr::addr_of!(EMPTY).cast::<mem::MaybeUninit<u8>>();
        let dst = file.cast::<mem::MaybeUninit<u8>>();
        for i in 0..mem::size_of::<UvmFile>() {
            ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
        }
        #[cfg(not(nv_rs_edu_guest))]
        let pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let pid = 0u32;
        if crate::rmapi_node::negotiated_major_for_pid(pid).is_some_and(|m| m >= 615) {
            (*file).set_r615_uvm_free(true);
        }
        0
    }
}

/// Per-file [`nv_rs_uvm_route_size`] honoring the file's latched `UVM_FREE` layout (#849).
///
/// # Safety
/// `file` was initialized by `nv_rs_uvm_file_init`; `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_route_size(
    file: *const UvmFile,
    command: u32,
    size: *mut usize,
) -> i32 {
    unsafe {
        if file.is_null() || size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_for_file((*file).r615_uvm_free(), command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// Per-file [`nv_rs_uvm_route_status_offset`] honoring the file's latched `UVM_FREE` layout (#849).
///
/// # Safety
/// `file` was initialized by `nv_rs_uvm_file_init`; `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_route_status_offset(
    file: *const UvmFile,
    command: u32,
    offset: *mut usize,
) -> i32 {
    unsafe {
        if file.is_null() || offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_for_file((*file).r615_uvm_free(), command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// Returns 0 and writes `size` for a known UVM ioctl, 1 for `UVM_DEINITIALIZE` (no copy),
/// or `-ENOSYS` for an unknown command.
///
/// # Safety
/// `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_size(command: u32, size: *mut usize) -> i32 {
    unsafe {
        if size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `block` holds `length` bytes; `mm_other` is either null or
/// another initialized `UvmFile` distinct from `file`. `diagnostic` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_ioctl(
    file: *mut UvmFile,
    command: u32,
    block: *mut u8,
    length: usize,
    mm_same: bool,
    mm_other: *mut UvmFile,
    diagnostic: *mut ExternalMapDiagnostic,
) -> i32 {
    unsafe {
        if !valid(file) || (block.is_null() && length != 0) {
            return EINVAL;
        }
        let _locked = RmLocked::enter();
        drain_deferred_tlb_and_frees(true);
        let slice = if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(block, length)
        };
        let other = if !mm_other.is_null() && valid(mm_other) && mm_other != file {
            Some(&mut *mm_other)
        } else {
            None
        };
        let mut backend = KernelUvmBackend::default();
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let rc = match (&mut *file).ioctl(
            &Environment::PROPRIETARY_BUILD,
            &mut backend,
            command,
            slice,
            mm_same,
            other,
        ) {
            Ok(rc) => rc,
            Err(_) => EOPNOTSUPP,
        };
        sync_all_trees();
        ptr::write(diagnostic, backend.diagnostic);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        rc
    }
}

/// nvidia_rs dma-buf export by GPU virtual address: the RM memory object of `[va, va + len)` in this UVM file's
/// VA space. 0 and the outputs written, or -ENOENT when no external mapping covers the range.
///
/// # Safety
/// `file` was initialized; the outputs are writable; the caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_external_object(
    file: *mut UvmFile,
    va: u64,
    len: u64,
    client: *mut u32,
    object: *mut u32,
    offset: *mut u64,
) -> i32 {
    unsafe {
        if !valid(file) || client.is_null() || object.is_null() || offset.is_null() {
            return EINVAL;
        }
        match (&*file).external_object(va, len) {
            Some((c, o, off)) => {
                ptr::write(client, c);
                ptr::write(object, o);
                ptr::write(offset, off);
                0
            }
            None => -2, // ENOENT
        }
    }
}

/// # Safety
/// `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_status_offset(command: u32, offset: *mut usize) -> i32 {
    unsafe {
        if offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `vma` is the kernel `struct vm_area_struct *`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_mmap(
    file: *mut UvmFile,
    vma: *mut c_void,
    start: u64,
    end: u64,
    offset: u64,
    shared_rw: bool,
    same_mm: bool,
) -> i32 {
    unsafe {
        if !valid(file) || vma.is_null() {
            return EINVAL;
        }
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = vma;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend::default();
        let desc = Vma {
            start,
            end,
            offset,
            shared_rw,
            same_mm,
        };
        let rc = match (&mut *file).mmap(&Environment::PROPRIETARY_BUILD, &mut backend, &desc) {
            Ok(rc) => rc,
            Err(_) => EOPNOTSUPP,
        };
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = ptr::null_mut();
        rc
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_closed(file: *mut UvmFile, start: u64) {
    unsafe {
        if !valid(file) {
            return;
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend::default();
        (&mut *file).vma_closed(&mut backend, start);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_release(file: *mut UvmFile) {
    unsafe {
        if !valid(file) {
            return;
        }
        let _locked = RmLocked::enter();
        let owner = file as usize;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
        let mut backend = KernelUvmBackend::default();
        let _ = (&mut *file).release(&mut backend);
        let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
        let kept = keeps_memory(owner);
        if kept {
            // a held or kept page tree may still map them (`hold_gpu_va_space`, `keep_gpu_va_space`)
            pools.disown_all_for_owner(owner);
        } else {
            pools.free_all_for_owner(owner);
        }
        // managed pages go only once unmapped from every tree of the file, a kept one included
        free_managed_ranges_for_owner(owner, true);
        if kept {
            let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
            for tree in trees.iter_mut() {
                if tree.active && tree.hold == TreeHold::Kept && tree.owner == owner {
                    tree.owner = KEPT_OWNER;
                }
            }
        }
        drain_deferred_tlb_and_frees(true);
        sync_all_trees();
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// Drains any pending GPU TLB flushes and deferred managed-range page frees
/// scheduled when `vma_closed` contended on `nv_rs_rmapi_lock`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_drain_deferred_frees() {
    let _locked = RmLocked::enter();
    drain_deferred_tlb_and_frees(true);
    sync_all_trees();
}

/// Releases all dynamically allocated UVM kernel slabs on module unload.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock` after
/// deregistering `/dev/nvidia-rs-uvm` and stopping fault polling.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_node_cleanup() {
    unsafe {
        let _locked = RmLocked::enter();
        let ranges = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
        for slot in ranges.iter_mut() {
            free_managed_range_slot(slot, true);
        }
        drain_deferred_tlb_and_frees(true);
        ranges.clear_and_free();

        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        let mut l2_evict_ok = true;
        for tree in trees.iter_mut() {
            if tree.active && tree.has_cached_sysmem {
                if rmapi_node::flush_gpu_l2_sysmem(tree.gpu_id) != status::OK {
                    l2_evict_ok = false;
                }
            }
        }

        // Evict cached sysmem from GPU L2 before freeing semaphore pool pages; if any
        // eviction failed, retain (leak) the backing pages rather than returning them to Linux.
        (&mut *ptr::addr_of_mut!(SEM_POOLS)).destroy_all(l2_evict_ok);

        for tree in trees.iter_mut() {
            if tree.active {
                tree.destroy();
            } else {
                for page in tree.pages.iter() {
                    free_children(page.children);
                }
                tree.pages.clear_and_free();
            }
        }
        trees.clear_and_free();
        (&mut *ptr::addr_of_mut!(PT_VRAM_POOL)).clear_and_free();
    }
}
