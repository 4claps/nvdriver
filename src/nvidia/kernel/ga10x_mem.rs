//! GA10x kernel-side memory for a GPU run by GSP-RM 580.178.04.
//!
//! With GSP-RM, NVIDIA's kernel side keeps client video memory, page tables and CPU mappings; GSP-RM keeps the
//! engines. This is that memory side (NVIDIA: `gpu_gspclient.c`, `kern_bus_gm107.c`, `kern_gmmu_tu102.c`; nouveau
//! `r535_bar_bar1_init`, `r535_mmu_vaspace_new`):
//!  - facts from `GET_GSP_STATIC_INFO`: the FB regions, GSP-RM's BAR1 / BAR2 root page directories, its internal
//!    client / device / subdevice, the GPU UUID, the engines exposed;
//!  - video memory reached through the BAR0 window (`NV_PBUS_BAR0_WINDOW` 0x1700, 1 MiB at BAR0 0x700000;
//!    `kbusSetBAR0WindowVidOffset_GM107` is still the GA102 path);
//!  - an allocator for kernel-side objects carved from the client heap (page tables, instance blocks, context
//!    buffers): 4 KiB pages, first fit in a bitmap, returned with their objects;
//!  - the BAR1 window: video memory 1:1 under GSP-RM's BAR1 root, 2 MiB pages (MMU format version 2: PDE =
//!    address >> 4 | aperture << 1, a 2 MiB PTE in the low half of a 16-byte PDE0 entry = address >> 4 | valid);
//!  - Hopper and later (`v3`): the window register moved (`NV_XAL_EP_BAR0_WINDOW`, `kbusSetBAR0WindowVidOffset_GH100`)
//!    and the tables are MMU format version 3, with one more directory level above (PDE4, `kgmmuFmtInitLevels_GH10X`);
//!  - TLB invalidates through `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` (`kgmmuCommitTlbInvalidate_TU102`);
//!  - VA spaces whose page tables the kernel side owns, with GSP-RM's server-reserved range.
//!
//! Callers hold the RM API node's lock, or are the boot before the GPU is published.
use core::ffi::c_void;

use crate::ga10x_gsp::{Bytes, Regs, EINVAL, EIO, ENOMEM, ENOSPC, ETIMEDOUT};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, VfTlbInvalidate};
use nv_rs_core::uvm::mmu_v3;

unsafe extern "C" {
    fn nv_rs_pci_context_wc_flush();
    fn nv_rs_ga10x_bar0_fill32(pci: *mut c_void, offset: u64, value: u32, count: u32) -> i32;
    fn nv_rs_ga10x_bar0_write_vram_ptes(
        pci: *mut c_void,
        offset: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_ga10x_bar0_write_sysmem_ptes(
        pci: *mut c_void,
        offset: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_zero(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_wc_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_wc_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_wc_read64(pci: *mut c_void, rel_off: u64, value: *mut u64) -> i32;
    fn nv_rs_pci_bar1_wc_write64(pci: *mut c_void, rel_off: u64, value: u64) -> i32;
    fn nv_rs_pci_bar1_wc_write_words(
        pci: *mut c_void,
        rel_off: u64,
        words: *const u32,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_wc_fill32(pci: *mut c_void, rel_off: u64, value: u32, count: u32) -> i32;
    fn nv_rs_pci_bar1_wc_write_vram_ptes(
        pci: *mut c_void,
        rel_off: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_wc_write_sysmem_ptes(
        pci: *mut c_void,
        rel_off: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
}

const PBUS_BAR0_WINDOW: u32 = 0x1700;
/// The same window from Hopper on; video memory only, so without a target field.
const XAL_EP_BAR0_WINDOW: u32 = 0x10_fd40;
const PRAMIN: u32 = 0x70_0000;
/// The page of `NV_VIRTUAL_FUNCTION_DOORBELL` (0x30090). Reached as coherent system memory of kind SMSKED_MESSAGE.
const VF_DOORBELL_PAGE: u64 = 0x3_0000;
const BAR1_DOORBELL_BYTES: u64 = 0x1_0000;

/// Queried boot footprints passed to [`Ga10xMem::init`] to size and place the internal VRAM pool.
pub(crate) struct PoolFootprint {
    pub gr_global_bytes: u64,
    pub gr_global_max_align: u64,
    pub gr_ctx_bytes: u64,
    pub has_display: bool,
}
/// `SPLIT_VAS_SERVER_RM_MANAGED_VA_START` / `_SIZE`: GSP-RM's range in a kernel-managed VA space.
pub(crate) const SPLIT_VAS_START: u64 = 0x1_0000_0000;
pub(crate) const SPLIT_VAS_SIZE: u64 = 0x2000_0000;

/// MMU v2 PDE to video memory: address 53:8 = pa >> 12 (pa >> 4), aperture 2:1 = 1.
pub(crate) const fn pde_vid(pa: u64) -> u64 {
    (pa >> 4) | 0x2
}

/// MMU v2 sparse PDE (PD3/PD2/PD1) and PD0 `DUAL_PDE` low qword (`kgmmuFmtFamiliesInit_GM200`
/// 0x290490..0x290624): `APERTURE = INVALID (0)`, `VOL = TRUE (1 << 3)`.
pub(crate) const SPARSE_PDE: u64 = 0x8;

/// MMU v2 sparse PTE (`make_sparse_pte_pascal` / `NV_MMU_VER2_PTE`): `VALID = FALSE (0)`,
/// `VOL = TRUE (1 << 3)`. Reads return 0 and writes are silently dropped without MMU fault.
pub(crate) const SPARSE_PTE: u64 = 0x8;

/// The memory side of one GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xMem {
    pub regs: Regs,
    /// Hopper and later: MMU format version 3 (`MmuFormat::Ver3`).
    pub v3: bool,
    /// Per-chip sysmembar flush transport (stock 580.178.04 `kbusSendSysmembarSingle`).
    pub flush_mode: fw::SysmembarFlush,
    pub info: fw::StaticInfo,
    pub bar1_phys: u64,
    pub bar1_size: u64,
    /// User video memory nvdriver's allocator hands out: `[client_base, client_last]`.
    pub client_base: u64,
    pub client_last: u64,
    /// Effective `vram_limit_mb` / `vram_limit_mb_map` ceiling in bytes (0 = uncapped).
    pub vram_limit_bytes: u64,
    pub int_floor: u64,
    pub int_top: u64,
    /// GSP-RM 615: the user register access map GSP-RM reports, which the stock CPU-RM's reserved heap includes
    /// (`Ga10xGpu::user_register_access_map`); 0 before the query or when GSP-RM reports none.
    pub access_map: u64,
    /// The GPU's display is not fused off, so the stock CPU-RM has a KernelDisplay and its reserved memory holds
    /// display instance memory (`fb_heap_gmc::cpu_rm_reserved`).
    pub has_display: bool,
    map: *mut u64,
    pub int_used: u64,
    pub int_peak: u64,
    int_pages: usize,
    /// VRAM [0, bar1_mapped) is at BAR1 [0, bar1_mapped).
    pub bar1_mapped: u64,
    /// True when `[int_floor, int_top)` is write-combining mapped through BAR1 (`nv_rs_pci_bar1_wc_*`).
    pt_wc: bool,
    /// Where the doorbell page is in BAR1 (MMU format version 3), 0 = nowhere.
    pub bar1_doorbell: u64,
    /// A TU10x / TU11x, GA100, Ada or GB20x GPU: its engines are exposed by NVIDIA's rule (`gsp_split_turing`), not by the
    /// RTX 3090's answers.
    pub ce_class_db: bool,
    /// SEC2 is an exposed engine: the static 580 class database of the board has a SEC2 class (AD106M [O]), set
    /// in `class_list_580_boot`. False on Turing, GB20x and the 615/GMC path (no evidence there).
    pub sec2_class: bool,
    /// Turing: `NV2080_CTRL_CE_UPDATE_CLASS_DB_PARAMS.stubbedCeMask` (bit i: COPYi has no physical engine), with
    /// the copy engines GSP-RM gave no runlist added.
    pub ce_stubbed: u32,
    /// Direct-mapped CPU-side cache of `(root, va >> 29, pd0_pa)` avoiding 3 BAR1 WC reads
    /// (`PD3 -> PD2 -> PD1`) on repeated maps/unmaps in the same 512 MiB region.
    pd0_cache: [(u64, u64, u64); 64],
    /// Which `init` of any GPU this allocator is (never 0): a table it handed out goes back only to it.
    pub generation: u32,
}

/// The last [`Ga10xMem::generation`] handed out.
static GENERATION: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// [`Ga10xMem::pt_window`]: the kernel-side area through the BAR1 write-combined window, written without the
/// allocator. Valid until that allocator's [`Ga10xMem::fini`] unmaps it; a UVM page tree drops its copy before then,
/// under the UVM lock it writes under (`uvm_node::nv_rs_uvm_vid_area_lost`).
#[derive(Clone, Copy)]
pub(crate) struct PtWindow {
    pci: *mut c_void,
    floor: u64,
    top: u64,
}

impl PtWindow {
    /// One 8-byte entry at FB address `fb`; false: not written (`fb` unaligned or outside the area, or the write
    /// failed).
    pub fn wr64(&self, fb: u64, v: u64) -> bool {
        (fb & 7) == 0
            && fb >= self.floor
            && fb.checked_add(8).is_some_and(|end| end <= self.top)
            && unsafe { nv_rs_pci_bar1_wc_write64(self.pci, fb - self.floor, v) } == 0
    }

    /// One 8-byte entry at FB address `fb`, through the same BAR1 window as [`Self::wr64`]. `None`: `fb` is
    /// unaligned or outside the area, or the read failed. A failed read is not a zero entry.
    pub fn rd64(&self, fb: u64) -> Option<u64> {
        if (fb & 7) != 0 || fb < self.floor || !fb.checked_add(8).is_some_and(|end| end <= self.top) {
            return None;
        }
        let mut v = 0u64;
        if unsafe { nv_rs_pci_bar1_wc_read64(self.pci, fb - self.floor, &mut v) } == 0 {
            Some(v)
        } else {
            None
        }
    }
}

impl Ga10xMem {
    /// The heap size the stock CPU-RM reports for GSP-RM's region table (615: `HEAP_SIZE`, CUDA's total memory);
    /// 0 when the region table is not known (580).
    pub fn pma_total(&self) -> u64 {
        let reserved = nv_rs_core::gpu::fb_heap_gmc::cpu_rm_reserved(self.has_display, self.v3);
        self.info.pma.total(self.access_map, reserved)
    }

    #[inline(never)]
    pub fn init(
        &mut self,
        pci: *mut c_void,
        info: fw::StaticInfo,
        bar1_phys: u64,
        bar1_size: u64,
        v3: bool,
        pool: &PoolFootprint,
    ) -> Result<(), i32> {
        self.regs = Regs(pci);
        self.v3 = v3;
        self.has_display = pool.has_display;
        self.info = info;
        self.bar1_phys = bar1_phys;
        self.bar1_size = bar1_size;
        let (bar1_usable, bar1_pt_bytes) =
            fw::bar1_usable_and_pt_bytes(bar1_size, info.fb_length, v3).unwrap_or((0, 0));
        let limit_mb = crate::adapter_start::effective_vram_limit_mb(pci);
        let Some(plan) = fw::plan_internal_vram_split(fw::InternalVramSpec {
            heap_base: info.heap_base,
            heap_limit: info.heap_limit,
            bar1_usable,
            vram_limit_mb: limit_mb,
            gr_global_bytes: pool.gr_global_bytes,
            gr_global_max_align: pool.gr_global_max_align,
            gr_ctx_bytes: pool.gr_ctx_bytes,
            bar1_pt_bytes,
            has_display: pool.has_display,
        }) else {
            return Err(ENOSPC);
        };
        self.int_pages = (plan.internal_bytes >> 12) as usize;
        self.int_floor = plan.int_floor;
        self.int_top = plan.int_top;
        self.client_base = plan.client_base;
        self.client_last = plan.client_last;
        self.vram_limit_bytes =
            nv_rs_core::mmu::vram::effective_vram_limit_bytes(info.fb_length, limit_mb);
        let p = crate::ga10x_gsp::alloc_zeroed(self.int_pages / 8).cast::<u64>();
        if p.is_null() {
            return Err(ENOMEM);
        }
        self.map = p;
        self.generation = GENERATION.fetch_add(1, core::sync::atomic::Ordering::Relaxed).wrapping_add(1).max(1);
        Ok(())
    }

    pub fn fini(&mut self) {
        for entry in &mut self.pd0_cache {
            *entry = core::hint::black_box((0, 0, 0));
        }
        if self.pt_wc {
            unsafe { nv_rs_pci_bar1_wc_unmap(self.regs.0) };
            self.pt_wc = false;
        }
        if !self.map.is_null() {
            crate::ga10x_gsp::note(
                self.regs.0,
                b"kernel-side video memory: peak, in use at teardown, reserved\0",
                self.int_peak,
                self.int_used,
                (self.int_pages as u64) << 12,
                0,
            );
            crate::ga10x_gsp::free(self.map.cast());
            self.map = core::ptr::null_mut();
        }
    }

    #[inline(always)]
    fn pt_wc_off(&self, fb: u64, bytes: u64) -> Option<u64> {
        if self.pt_wc
            && fb >= self.int_floor
            && fb.checked_add(bytes).is_some_and(|end| end <= self.int_top)
        {
            Some(fb - self.int_floor)
        } else {
            None
        }
    }

    // ---- video memory through the BAR0 window ----

    /// Points the 1 MiB window at `fb` (64 KiB steps), propagating BAR0 access errors; returns the BAR0 offset of `fb`.
    fn try_window(&self, fb: u64) -> Result<u32, i32> {
        let want = (fb >> 16) as u32; // TARGET (25:24) 0: video memory
        let reg = if self.v3 {
            XAL_EP_BAR0_WINDOW
        } else {
            PBUS_BAR0_WINDOW
        };
        if self.regs.try_rd(reg)? != want {
            self.regs.try_wr(reg, want)?;
            let _ = self.regs.try_rd(reg)?;
        }
        Ok(PRAMIN + (fb & 0xffff) as u32)
    }

    /// Points the 1 MiB window at `fb` (64 KiB steps); returns the BAR0 offset of `fb`.
    fn window(&self, fb: u64) -> u32 {
        self.try_window(fb)
            .unwrap_or(PRAMIN + (fb & 0xffff) as u32)
    }

    pub fn rd32(&self, fb: u64) -> u32 {
        let a = self.window(fb);
        self.regs.rd(a)
    }

    pub fn try_rd32(&self, fb: u64) -> Result<u32, i32> {
        let a = self.try_window(fb)?;
        self.regs.try_rd(a)
    }

    pub fn wr32(&self, fb: u64, v: u32) {
        let a = self.window(fb);
        self.regs.wr(a, v);
    }

    pub fn try_wr32(&self, fb: u64, v: u32) -> Result<(), i32> {
        let a = self.try_window(fb)?;
        self.regs.try_wr(a, v)
    }

    /// Writes `words` sequentially within a single 64 KiB BAR0 window (or via BAR1 WC when in kernel pool).
    pub fn wr32_words(&self, fb: u64, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        if let Some(rel) = self.pt_wc_off(fb, (words.len() as u64) * 4) {
            if unsafe {
                nv_rs_pci_bar1_wc_write_words(self.regs.0, rel, words.as_ptr(), words.len() as u32)
            } == 0
            {
                return;
            }
        }
        let a = self.window(fb);
        for (i, &w) in words.iter().enumerate() {
            self.regs.wr(a + (i as u32) * 4, w);
        }
    }

    /// Drains any posted BAR1 WC page-table writes (matching `kbusFlushSingle_GV100` BAR1 readback).
    pub fn drain_bar1_wc(&self) {
        if self.pt_wc {
            let mut dummy = 0u64;
            let _ = unsafe { nv_rs_pci_bar1_wc_read64(self.regs.0, 0, &mut dummy) };
        }
    }

    /// Drains any posted BAR1 WC page-table writes and pulses the direct-MMIO sysmembar flush
    /// (`NV_XAL_EP_ZB_UFLUSH_FB_FLUSH` `0x10f800`/`0x10f804` for [`fw::SysmembarFlush::XalUflush`]
    /// or `NV_UFLUSH_FB_FLUSH` `0x70000` for [`fw::SysmembarFlush::LegacyUflush`]). Chips that
    /// require GSP control `0x2080_0a70` ([`fw::SysmembarFlush::GspControl`], GH100/GB100/GB102)
    /// must call [`crate::ga10x::Ga10x::fb_flush`] and fail closed here with `EOPNOTSUPP`.
    pub fn fb_flush(&self) -> Result<(), i32> {
        self.drain_bar1_wc();
        let ok = match self.flush_mode {
            fw::SysmembarFlush::XalUflush => {
                let start = self.regs.rd(fw::XAL_UFLUSH_FB_FLUSH);
                fw::xal_fb_flush_wait(
                    start,
                    || self.regs.rd(fw::XAL_UFLUSH_FB_FLUSH_COMPLETED),
                    crate::ga10x_gsp::now_ns,
                    || crate::ga10x_gsp::busy_us(1),
                )
            }
            fw::SysmembarFlush::LegacyUflush => {
                self.regs.wr(fw::UFLUSH_FB_FLUSH, 1);
                fw::fb_flush_wait(
                    || self.regs.rd(fw::UFLUSH_FB_FLUSH),
                    crate::ga10x_gsp::now_ns,
                    || crate::ga10x_gsp::busy_us(1),
                )
            }
            fw::SysmembarFlush::GspControl => return Err(-95), // -EOPNOTSUPP
        };
        if ok { Ok(()) } else { Err(ETIMEDOUT) }
    }

    pub fn rd64(&self, fb: u64) -> u64 {
        if (fb & 7) == 0 {
            if let Some(rel) = self.pt_wc_off(fb, 8) {
                let mut v = 0u64;
                if unsafe { nv_rs_pci_bar1_wc_read64(self.regs.0, rel, &mut v) } == 0 {
                    return v;
                }
            }
        }
        let a = self.window(fb);
        u64::from(self.regs.rd(a)) | u64::from(self.regs.rd(a + 4)) << 32
    }

    /// The BAR1 write-combined window over `[int_floor, int_top)`; `None`: the area has none.
    pub fn pt_window(&self) -> Option<PtWindow> {
        self.pt_wc.then_some(PtWindow {
            pci: self.regs.0,
            floor: self.int_floor,
            top: self.int_top,
        })
    }

    pub fn wr64(&self, fb: u64, v: u64) {
        if self.pt_window().is_some_and(|w| w.wr64(fb, v)) {
            return;
        }
        let a = self.window(fb);
        self.regs.wr(a, v as u32);
        self.regs.wr(a + 4, (v >> 32) as u32);
    }

    /// `bytes` (4-byte multiple) of `v` from `fb`.
    #[inline(never)]
    pub fn fill(&self, mut fb: u64, v: u32, mut bytes: u64) -> Result<(), i32> {
        if (fb & 3) != 0 || (bytes & 3) != 0 {
            return Err(EINVAL);
        }
        let end = fb.checked_add(bytes).ok_or(EINVAL)?;
        if bytes > 0 && ((end - 1) >> 16) > 0x00ff_ffff {
            return Err(EINVAL);
        }
        if bytes > 0 && bytes <= u64::from(u32::MAX) * 4 {
            if let Some(rel) = self.pt_wc_off(fb, bytes) {
                if unsafe { nv_rs_pci_bar1_wc_fill32(self.regs.0, rel, v, (bytes / 4) as u32) } == 0
                {
                    return Ok(());
                }
            }
        }
        while bytes > 0 {
            let a = self.window(fb);
            let n = bytes.min(0x10_0000 - (fb & 0xffff));
            let rc =
                unsafe { nv_rs_ga10x_bar0_fill32(self.regs.0, u64::from(a), v, (n / 4) as u32) };
            if rc != 0 {
                return Err(rc);
            }
            fb += n;
            bytes -= n;
        }
        Ok(())
    }

    #[inline(never)]
    fn write_vram_ptes(
        &self,
        pt: u64,
        start_idx: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u64,
    ) -> Result<(), i32> {
        if count == 0 {
            return Ok(());
        }
        let dst = pt + start_idx * 8;
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            let rc = unsafe {
                nv_rs_pci_bar1_wc_write_vram_ptes(
                    self.regs.0,
                    rel,
                    phys_start,
                    step_bytes,
                    flags,
                    count as u32,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        let pt_bar0 = self.window(pt);
        let a = u64::from(pt_bar0 + (start_idx as u32) * 8);
        let rc = unsafe {
            nv_rs_ga10x_bar0_write_vram_ptes(
                self.regs.0,
                a,
                phys_start,
                step_bytes,
                flags,
                count as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    #[inline(never)]
    fn write_sysmem_ptes(
        &self,
        pt: u64,
        start_idx: u64,
        dmas: &[u64],
        flags: u64,
    ) -> Result<(), i32> {
        let count = dmas.len() as u64;
        if count == 0 {
            return Ok(());
        }
        let dst = pt + start_idx * 8;
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            let rc = unsafe {
                nv_rs_pci_bar1_wc_write_sysmem_ptes(
                    self.regs.0,
                    rel,
                    dmas.as_ptr(),
                    flags,
                    count as u32,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        let pt_bar0 = self.window(pt);
        let a = u64::from(pt_bar0 + (start_idx as u32) * 8);
        let rc = unsafe {
            nv_rs_ga10x_bar0_write_sysmem_ptes(self.regs.0, a, dmas.as_ptr(), flags, count as u32)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    #[inline(never)]
    fn zero_ptes(&self, pt: u64, start_idx: u64, count: u64) {
        if count == 0 {
            return;
        }
        let dst = pt + start_idx * 8;
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            if unsafe { nv_rs_pci_bar1_wc_fill32(self.regs.0, rel, 0, (count as u32) * 2) } == 0 {
                return;
            }
        }
        let pt_bar0 = self.window(pt);
        let a = pt_bar0 + (start_idx as u32) * 8;
        let _ =
            unsafe { nv_rs_ga10x_bar0_fill32(self.regs.0, u64::from(a), 0, (count as u32) * 2) };
    }

    // ---- kernel-side video memory: 4 KiB pages, first fit ----

    fn bit(&self, i: usize) -> bool {
        unsafe { *self.map.add(i / 64) >> (i % 64) & 1 != 0 }
    }

    fn set_bits(&mut self, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            let w = unsafe { &mut *self.map.add(i / 64) };
            if on {
                *w |= 1 << (i % 64);
            } else {
                *w &= !(1 << (i % 64));
            }
        }
    }

    /// `size` bytes at an address aligned to `align` (a power of two), zeroed; `None` when the area is full.
    #[inline(never)]
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        self.alloc_inner(size, align, false)
    }

    /// Like [`Self::alloc`], but places the allocation as high as possible in `[int_floor, int_top)`
    /// so permanent 4 KiB BAR1 identity tables do not occupy `int_floor + 0` and push a
    /// large-alignment GR global buffer (such as GB205's 50 MiB Attribute CB) to the next alignment
    /// boundary.
    #[inline(never)]
    fn alloc_top(&mut self, size: u64, align: u64) -> Option<u64> {
        self.alloc_inner(size, align, true)
    }

    #[inline(never)]
    fn alloc_inner(&mut self, size: u64, align: u64, top_down: bool) -> Option<u64> {
        if self.map.is_null() || size == 0 {
            return None;
        }
        let n = (fw::align_up(size, 0x1000) >> 12) as usize;
        let step = (align.max(0x1000).next_power_of_two() >> 12) as usize;
        // the first page index whose address is aligned
        let floor_page = (self.int_floor >> 12) as usize;
        let r = (step - floor_page % step) % step;
        let found = if !top_down {
            let mut i = r;
            let mut res = None;
            while i + n <= self.int_pages {
                if step == 1 && (i & 63) == 0 && i + 64 <= self.int_pages {
                    let w = unsafe { *self.map.add(i / 64) };
                    if w == u64::MAX {
                        i += 64;
                        continue;
                    }
                }
                match (i..i + n).find(|&k| self.bit(k)) {
                    None => {
                        res = Some(i);
                        break;
                    }
                    Some(used) => {
                        // the first aligned index past the used page
                        let next = used + 1;
                        i = next + (r + step - next % step) % step;
                    }
                }
            }
            res
        } else if n <= self.int_pages && self.int_pages - n >= r {
            let max_start = self.int_pages - n;
            let mut i = max_start - (max_start - r) % step;
            let mut res = None;
            loop {
                match (i..i + n).rev().find(|&k| self.bit(k)) {
                    None => {
                        res = Some(i);
                        break;
                    }
                    Some(used) => {
                        if used < n {
                            break;
                        }
                        let cand = used - n;
                        if cand < r {
                            break;
                        }
                        i = cand - (cand - r) % step;
                    }
                }
            }
            res
        } else {
            None
        };
        if let Some(i) = found {
            self.set_bits(i, n, true);
            self.int_used += (n as u64) << 12;
            self.int_peak = self.int_peak.max(self.int_used);
            let pa = self.int_floor + ((i as u64) << 12);
            if self.fill(pa, 0, (n as u64) << 12).is_err() {
                self.free(pa, size);
                return None;
            }
            return Some(pa);
        }
        crate::ga10x_gsp::error(
            self.regs.0,
            b"kernel-side video memory full (in use, wanted)\0",
            self.int_used,
            size,
            0,
            0,
        );
        None
    }

    /// Returns pages to the area; a range outside it or with free pages in it is refused (logged).
    #[inline(never)]
    pub fn free(&mut self, pa: u64, size: u64) {
        if pa == 0 || size == 0 || self.map.is_null() {
            return;
        }
        let size = fw::align_up(size, 0x1000);
        if pa < self.int_floor || pa + size > self.int_top || pa & 0xfff != 0 {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free outside the area (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        let start = ((pa - self.int_floor) >> 12) as usize;
        let n = (size >> 12) as usize;
        if (start..start + n).any(|k| !self.bit(k)) {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free of pages not allocated (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        self.set_bits(start, n, false);
        self.int_used -= size;
    }

    // ---- TLB ----

    fn invalidate_wait(&self) -> Result<(), i32> {
        if crate::ga10x_gsp::poll_busy(200_000, || {
            self.regs.rd(fw::VF_MMU_INVALIDATE) & (1 << 31) == 0
        }) {
            Ok(())
        } else {
            Err(ETIMEDOUT)
        }
    }

    /// TLB invalidate of `pdb` (0 = every PDB).
    #[inline(never)]
    pub fn tlb_invalidate(&self, pdb: u64) -> Result<(), i32> {
        let command = if pdb == 0 {
            VfTlbInvalidate::AllPdbs
        } else {
            VfTlbInvalidate::VideoPdb(pdb)
        };
        command.issue(
            || self.invalidate_wait(),
            |reg, value| self.regs.wr(reg, value),
        )
    }

    // ---- page-table entries ----

    /// A directory entry to a table in video memory.
    fn pde(&self, pa: u64) -> u64 {
        if self.v3 {
            mmu_v3::make_single_pde(Some((pa, true)), false)
        } else {
            pde_vid(pa)
        }
    }

    /// The table a directory entry points to; `None` for a PTE or an entry without one.
    pub fn pde_target(&self, e: u64) -> Option<u64> {
        if self.v3 {
            mmu_v3::pde_child(e)
        } else if e & 1 != 0 || (e >> 1) & 3 == 0 {
            None
        } else {
            Some(((e >> 8) & ((1 << 46) - 1)) << 12)
        }
    }

    fn pte(&self, pa: u64, sys: bool, kind: u8, priv_only: bool, read_only: bool) -> u64 {
        if self.v3 {
            return mmu_v3::make_rm_pte(pa, sys, kind, priv_only, read_only);
        }
        // valid, aperture 0 video / 2 coherent system (+ VOL), PRIVILEGE (5), READ_ONLY (6), address 53:8, kind 63:56
        (pa >> 4)
            | 1
            | if sys { (2 << 1) | (1 << 3) } else { 0 }
            | if priv_only { 1 << 5 } else { 0 }
            | if read_only { 1 << 6 } else { 0 }
            | (u64::from(kind) << 56)
    }

    /// `va`'s entry in each directory from the root down, as byte offsets: the last one is the small-page half of its
    /// PD0 entry. Version 2: PD3 (4 x 8 B, VA 48:47), PD2 (512 x 8 B, 46:38), PD1 (37:29), PD0 (256 x 16 B, 28:21).
    /// Version 3: PD4 (2 x 8 B, VA 56) above, and PD3 is a full table (55:47).
    fn dirs(&self, va: u64) -> ([u64; 5], usize) {
        let [_, _, pd2, pd1, pd0] = fw::v3_dirs(va);
        if self.v3 {
            (fw::v3_dirs(va), 5)
        } else {
            ([((va >> 47) & 3) * 8, pd2, pd1, pd0, 0], 4)
        }
    }

    // ---- BAR1 ----

    /// Maps video memory 1:1 into BAR1 under GSP-RM's BAR1 root (2 MiB pages), then checks a word both ways. The
    /// extent is published (`bar1_mapped`) only once the invalidate and the check succeeded; on any failure the
    /// tables go back.
    ///
    /// The window can be shorter than video memory and shorter than one PD0 covers (`fw::bar1_identity_extent`). The
    /// last PD0 is then filled only as far as BAR1 goes; its other PTEs stay invalid (`alloc` zeroes the page).
    #[inline(never)]
    pub fn bar1_identity(&mut self, chip: nv_rs_core::gpu::chip_arch::BootId) -> Result<(), i32> {
        let kind = fw::Bar1Invalidate::from_boot(chip);
        // The last 2 MiB go to the doorbell in version 3 (`kfifoConstructUsermodeMemdescs_GH100`): `vram` is what is left.
        let doorbell_bytes = if self.v3 { fw::BAR1_DOORBELL_SLOT } else { 0 };
        let Some((len, n_pd0, vram)) =
            fw::bar1_identity_extent(self.bar1_size, self.info.fb_length)
                .and_then(|(len, n)| Some((len, n, len.checked_sub(doorbell_bytes)?)))
                .filter(|e| e.2 != 0)
        else {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 window: no usable extent (BAR1 bytes, video memory bytes)\0",
                self.bar1_size,
                self.info.fb_length,
                0,
                0,
            );
            return Err(EINVAL);
        };
        let root = self.info.bar1_pde;
        let old = self.rd64(root);
        if !kind.root_entry_readable(old) {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 root: unreadable entry (root, entry)\0",
                root,
                old,
                0,
                0,
            );
            return Err(EIO);
        }
        // the directories between the root and PD0, a page each: PD1, PD2 and, in version 3, PD3.
        // Place them at the top of the internal pool so `int_floor + 0` stays free for aligned GR globals.
        let uppers: u64 = if self.v3 { 3 } else { 2 };
        let Some(pd1) = self.alloc_top(uppers << 12, 0x1000) else {
            return Err(ENOMEM);
        };
        let Some(pd0) = self.alloc_top((n_pd0 as u64) << 12, 0x1000) else {
            self.free(pd1, uppers << 12);
            return Err(ENOMEM);
        };
        let mut va = 0u64;
        while va < len {
            let pte = self.pte(va, false, 0, false, false);
            self.wr64(pd0 + (va >> 21) * 16, pte);
            va += 2 << 20;
        }
        for i in 0..n_pd0 as u64 {
            self.wr64(pd1 + 8 * i, self.pde(pd0 + (i << 12)));
        }
        for i in 1..uppers {
            self.wr64(pd1 + (i << 12), self.pde(pd1 + ((i - 1) << 12)));
        }
        let mut small = None;
        if self.v3 {
            let Some(pt) = self.alloc_top(0x1000, 0x1000) else {
                self.free(pd0, (n_pd0 as u64) << 12);
                self.free(pd1, uppers << 12);
                return Err(ENOMEM);
            };
            for i in 0..BAR1_DOORBELL_BYTES >> 12 {
                let reg = VF_DOORBELL_PAGE + (i << 12);
                self.wr64(
                    pt + 8 * i,
                    self.pte(
                        reg,
                        true,
                        mmu_v3::PTE_KIND_SMSKED_MESSAGE as u8,
                        false,
                        false,
                    ),
                );
            }
            let [big, small_pde] = mmu_v3::make_dual_pde(None, Some((pt, true)), false);
            self.wr64(pd0 + (vram >> 21) * 16, big);
            self.wr64(pd0 + (vram >> 21) * 16 + 8, small_pde);
            small = Some(pt);
        }
        let entry = self.pde(pd1 + ((uppers - 1) << 12));
        let r = kind.replace_bar1_root(self, root, old, entry, self.info.fb_length, || {
            self.bar1_check(vram)
        });
        if let Err((e, rollback)) = r {
            // without the invalidate the GPU may still walk these tables: then they stay allocated
            if rollback.is_ok() {
                self.free(pd0, (n_pd0 as u64) << 12);
                self.free(pd1, uppers << 12);
                if let Some(pt) = small {
                    self.free(pt, 0x1000);
                }
            }
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 window: setup failed (error, rollback error)\0",
                e as u64,
                rollback.err().unwrap_or(0) as u64,
                0,
                0,
            );
            return Err(e);
        }
        self.bar1_mapped = vram;
        self.bar1_doorbell = if self.v3 { vram } else { 0 };
        if self.int_top <= vram {
            let wc_rc = unsafe {
                nv_rs_pci_bar1_wc_map(self.regs.0, self.int_floor, self.int_top - self.int_floor)
            };
            if wc_rc == 0 {
                self.pt_wc = true;
            }
            crate::ga10x_gsp::note(
                self.regs.0,
                b"BAR1 PT pool WC map (floor, bytes, rc)\0",
                self.int_floor,
                self.int_top - self.int_floor,
                wc_rc as u64,
                0,
            );
        }
        crate::ga10x_gsp::note(
            self.regs.0,
            b"BAR1 window: VRAM 1:1 (bytes, PD1, PD0, root)\0",
            len,
            pd1,
            pd0,
            root,
        );
        Ok(())
    }

    /// Zeroes newly allocated video memory (4-byte aligned, typically 4 KiB granular): it may hold
    /// what another process left there, and programs rely on it being zero. Uses the fast 1:1 BAR1
    /// window for the prefix below `bar1_mapped` and falls back to the verified BAR0/PRAMIN window
    /// for any tail at or above `bar1_mapped`, failing closed if any byte cannot be zeroed.
    #[inline(never)]
    pub fn zero(&self, phys: u64, bytes: u64) -> Result<(), i32> {
        fw::zero_vram_range(
            phys,
            bytes,
            self.bar1_mapped,
            EINVAL,
            |at, len| unsafe { nv_rs_pci_bar1_zero(self.regs.0, at, len) } == 0,
            |at, len| self.fill(at, 0, len),
        )
    }

    /// A word written through the BAR0 window reads back through BAR1, and the other way round.
    #[inline(never)]
    fn bar1_check(&self, mapped_len: u64) -> Result<(), i32> {
        let va = fw::bar1_probe_va(self.client_base, self.client_last, mapped_len).ok_or(EINVAL)?;
        let pci = self.regs.0;
        if unsafe { nv_rs_pci_bar1_map(pci, va, 0x1000) } != 0 {
            return Err(EIO);
        }
        self.wr32(va, 0x6a10_2b1a);
        let (mut got, mut flush) = (0u32, 0u32);
        unsafe {
            nv_rs_pci_bar1_read32(pci, 0, &mut got);
            nv_rs_pci_bar1_write32(pci, 4, 0x51de_0ba1);
            nv_rs_pci_bar1_read32(pci, 4, &mut flush);
            nv_rs_pci_bar1_unmap(pci);
        }
        let back = self.rd32(va + 4);
        self.wr32(va, 0);
        self.wr32(va + 4, 0);
        crate::ga10x_gsp::note(
            pci,
            b"BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1)\0",
            u64::from(got),
            u64::from(back),
            0,
            0,
        );
        if got == 0x6a10_2b1a && back == 0x51de_0ba1 {
            Ok(())
        } else {
            Err(EIO)
        }
    }

    // ---- VA spaces the kernel side manages ----

    /// The page directories of a new kernel-managed VA space down to the PD0 that covers GSP-RM's reserved range,
    /// and `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` (0xb8 bytes) for them: levels PD3 0x20 bytes
    /// (shift 47), PD2 / PD1 / PD0 0x1000 bytes (38 / 29 / 21), video memory, 2 MiB pages, as NVIDIA's kernel side
    /// sent them on this card. Version 3: PD4 0x10 bytes (shift 56) above, and PD3 0x1000 bytes. Returns the root.
    #[inline(never)]
    pub fn vas_server_pdes(&mut self, params: &mut [u8]) -> Result<u64, i32> {
        const SHIFT: [u32; 5] = [56, 47, 38, 29, 21];
        let (shift, root_size) = if self.v3 {
            (&SHIFT[..], 0x10)
        } else {
            (&SHIFT[1..], 0x20)
        };
        let n = shift.len();
        let mut pd = [0u64; 5];
        let va = SPLIT_VAS_START;
        if params.len() < 0xb8 {
            return Err(EINVAL);
        }
        for i in 0..n {
            match self.alloc(0x1000, 0x1000) {
                Some(p) => pd[i] = p,
                None => {
                    for &p in pd[..i].iter() {
                        self.free(p, 0x1000);
                    }
                    return Err(ENOMEM);
                }
            }
        }
        // each directory down to PD1 -> the next one (PD0's entries are GSP-RM's)
        let (dirs, _) = self.dirs(va);
        for i in 0..n - 1 {
            self.wr64(pd[i] + dirs[i], self.pde(pd[i + 1]));
        }
        fw::zero(&mut params[..0xb8]);
        let w = |p: &mut [u8], o: usize, v: u64| fw::wr64(p, o, v).map_err(|_| EINVAL);
        w(params, 0x08, 0x20_0000)?;
        w(params, 0x10, va)?;
        w(params, 0x18, va + SPLIT_VAS_SIZE - 1)?;
        fw::wr32(params, 0x20, n as u32).map_err(|_| EINVAL)?;
        for i in 0..n {
            let l = 0x28 + 24 * i;
            w(params, l, pd[i])?;
            w(params, l + 8, if i == 0 { root_size } else { 0x1000 })?;
            fw::wr32(params, l + 16, 1).map_err(|_| EINVAL)?;
            fw::wr32(params, l + 20, shift[i]).map_err(|_| EINVAL)?;
        }
        Ok(pd[0])
    }

    #[inline(never)]
    fn fill_ptes(&self, pt: u64, start_idx: u64, count: u64, val: u64) {
        if count == 0 {
            return;
        }
        if val == 0 {
            self.zero_ptes(pt, start_idx, count);
        } else {
            let _ = self.write_vram_ptes(pt, start_idx, 0, 0, val, count);
        }
    }

    #[inline(never)]
    fn fill_sparse_table(&self, table: u64, is_pd0: bool) {
        if is_pd0 {
            // PD0 holds 256 × 16-byte DUAL_PDE entries; sparse pattern is (low = 0x8, high = 0x0)
            // (`kgmmuFmtFamiliesInit_GM200` 0x2905be..0x290624). `table` is zeroed by `alloc`.
            for i in 0..256u64 {
                self.wr64(table + i * 16, SPARSE_PDE);
            }
        } else {
            self.fill_ptes(table, 0, 512, SPARSE_PDE);
        }
    }

    /// The child table an MMU v2 directory entry points to, made (zeroed, or initialized to
    /// sparse entries when splitting a `SPARSE_PDE`) from the kernel-side area when absent.
    #[inline(never)]
    fn pde_child(&mut self, table: u64, off: u64, child_is_pd0: bool) -> Option<u64> {
        let e = self.rd64(table + off);
        if (e >> 1) & 3 != 0 {
            return Some(((e >> 8) & ((1 << 46) - 1)) << 12);
        }
        let child = self.alloc(0x1000, 0x1000)?;
        if e == SPARSE_PDE {
            self.fill_sparse_table(child, child_is_pd0);
        }
        self.wr64(table + off, pde_vid(child));
        Some(child)
    }

    /// Maps one 4 KiB page at `va` in the kernel-managed space with root `root` (PD3): PD3 (4 x 8 B, VA 48:47), PD2
    /// (512 x 8 B, 46:38), PD1 (512 x 8 B, 37:29), PD0 (256 x 16 B, 28:21; the small-page table in the upper 8
    /// bytes), PT (512 x 8 B, 20:12). `sys`: coherent system memory. `kind`: `NV_MMU_VER2_PTE_KIND` (bits 63:56).
    #[inline(never)]
    pub fn map4k(&mut self, root: u64, va: u64, pa: u64, sys: bool) -> Result<(), i32> {
        self.map4k_kind(root, va, pa, sys, 0)
    }

    /// Walks PD3 -> PD2 -> PD1 for `va`, creating missing directories (splitting sparse PDEs).
    #[inline(never)]
    fn ensure_pd1(&mut self, root: u64, va: u64) -> Result<u64, i32> {
        let pd2 = self
            .pde_child(root, ((va >> 47) & 3) * 8, false)
            .ok_or(ENOMEM)?;
        self.pde_child(pd2, ((va >> 38) & 0x1ff) * 8, false)
            .ok_or(ENOMEM)
    }

    #[inline(always)]
    fn pd0_slot(root: u64, key: u64) -> usize {
        (((root >> 12).wrapping_mul(0x9e37_79b9)) ^ key) as usize & 63
    }

    /// Invalidates all cached PD0 entries belonging to VA space `root` (called on VAS teardown).
    pub fn invalidate_pd0_cache_root(&mut self, root: u64) {
        for entry in &mut self.pd0_cache {
            if entry.0 == root {
                *entry = core::hint::black_box((0, 0, 0));
            }
        }
    }

    /// Invalidates the cached PD0 entry covering `(root, va)` (called when a PD1 slot is cleared).
    pub fn invalidate_pd0_cache_va(&mut self, root: u64, va: u64) {
        let key = va >> 29;
        let slot = Self::pd0_slot(root, key);
        if self.pd0_cache[slot].0 == root && self.pd0_cache[slot].1 == key {
            self.pd0_cache[slot] = core::hint::black_box((0, 0, 0));
        }
    }

    /// Walks PD3 -> PD2 -> PD1 -> PD0 for `va`, creating missing directories, and returns PD0 PA.
    #[inline(never)]
    fn ensure_pd0(&mut self, root: u64, va: u64) -> Result<u64, i32> {
        let key = va >> 29;
        let slot = Self::pd0_slot(root, key);
        let (c_root, c_key, c_pd0) = self.pd0_cache[slot];
        if c_pd0 != 0 && c_root == root && c_key == key {
            return Ok(c_pd0);
        }
        let pd1 = self.ensure_pd1(root, va)?;
        let pd0 = self
            .pde_child(pd1, ((va >> 29) & 0x1ff) * 8, true)
            .ok_or(ENOMEM)?;
        self.pd0_cache[slot] = (root, key, pd0);
        Ok(pd0)
    }

    /// Walks PD3 -> PD2 -> PD1 for `va` without allocating; returns `None` if absent.
    #[inline(never)]
    fn find_pd1(&self, root: u64, va: u64) -> Option<u64> {
        let walk = |table: u64, off: u64| -> Option<u64> {
            let e = self.rd64(table + off);
            if (e >> 1) & 3 != 0 {
                Some(((e >> 8) & ((1 << 46) - 1)) << 12)
            } else {
                None
            }
        };
        let pd2 = walk(root, ((va >> 47) & 3) * 8)?;
        walk(pd2, ((va >> 38) & 0x1ff) * 8)
    }

    /// Walks PD3 -> PD2 -> PD1 -> PD0 for `va` without allocating; returns `None` if absent.
    #[inline(never)]
    fn find_pd0(&self, root: u64, va: u64) -> Option<u64> {
        let key = va >> 29;
        let slot = Self::pd0_slot(root, key);
        let (c_root, c_key, c_pd0) = self.pd0_cache[slot];
        if c_pd0 != 0 && c_root == root && c_key == key {
            return Some(c_pd0);
        }
        let pd1 = self.find_pd1(root, va)?;
        let e = self.rd64(pd1 + ((va >> 29) & 0x1ff) * 8);
        if (e >> 1) & 3 != 0 {
            Some(((e >> 8) & ((1 << 46) - 1)) << 12)
        } else {
            None
        }
    }

    /// Demotes an active 2 MiB PD0 leaf PTE at `pd0 + slot_off` into a 4 KiB Small-PT at `pd0 + slot_off + 8`.
    #[inline(never)]
    fn demote_2m_to_4k(&mut self, pd0: u64, slot_off: u64) -> Result<u64, i32> {
        let low = self.rd64(pd0 + slot_off);
        let small_pt = self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
        if (low & 1) != 0 {
            let base_pa = ((low >> 8) & ((1 << 46) - 1)) << 12;
            let flags = low & !0x003f_ffff_ffff_ff00u64;
            self.write_vram_ptes(small_pt, 0, base_pa, 0x1000, flags, 512)?;
            self.wr64(pd0 + slot_off, 0);
        }
        Ok(small_pt)
    }

    /// Demotes an active 2 MiB PD0 leaf PTE at `pd0 + slot_off` into a 64 KiB Big-PT at `pd0 + slot_off`.
    #[inline(never)]
    fn demote_2m_to_64k(&mut self, pd0: u64, slot_off: u64) -> Result<u64, i32> {
        let low = self.rd64(pd0 + slot_off);
        let big_pt = self.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
        if (low & 1) != 0 {
            let base_pa = ((low >> 8) & ((1 << 46) - 1)) << 12;
            let flags = low & !0x003f_ffff_ffff_ff00u64;
            if let Err(e) = self.write_vram_ptes(big_pt, 0, base_pa, 0x1_0000, flags, 32) {
                self.free(big_pt, 0x1000);
                return Err(e);
            }
        }
        self.wr64(pd0 + slot_off, pde_vid(big_pt));
        Ok(big_pt)
    }

    /// Demotes one valid 64 KiB Big-PT entry (`big_idx` in `0..32`) into 16 × 4 KiB Small-PT entries.
    #[inline(never)]
    fn demote_64k_to_4k(&self, big_pt: u64, small_pt: u64, big_idx: u64) -> Result<(), i32> {
        let entry = self.rd64(big_pt + big_idx * 8);
        if (entry & 1) != 0 {
            let base_pa = ((entry >> 8) & ((1 << 46) - 1)) << 12;
            let flags = entry & !0x003f_ffff_ffff_ff00u64;
            self.write_vram_ptes(small_pt, big_idx * 16, base_pa, 0x1000, flags, 16)?;
            self.wr64(big_pt + big_idx * 8, 0);
        }
        Ok(())
    }

    /// Ensures the Small-PT for `cur_va` exists and has no overlapping 2 MiB / 64 KiB entries
    /// (including sparse entries) in `[pt_idx .. pt_idx + chunk)`.
    #[inline(never)]
    fn prepare_small_pt_with_pd0(
        &mut self,
        pd0: u64,
        cur_va: u64,
        pt_idx: u64,
        chunk: u64,
    ) -> Result<u64, i32> {
        let slot_off = ((cur_va >> 21) & 0xff) * 16;
        let low = self.rd64(pd0 + slot_off);
        if (low & 1) != 0 {
            return self.demote_2m_to_4k(pd0, slot_off);
        }
        if low == SPARSE_PDE {
            let small_pt = self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
            self.fill_ptes(small_pt, 0, 512, SPARSE_PTE);
            self.wr64(pd0 + slot_off, 0);
            return Ok(small_pt);
        }
        let small_pt = self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
        if (low >> 1) & 3 != 0 {
            let big_pt = ((low >> 8) & ((1 << 46) - 1)) << 12;
            let b0 = pt_idx >> 4;
            let b1 = (pt_idx + chunk - 1) >> 4;
            for bi in b0..=b1 {
                let entry = self.rd64(big_pt + bi * 8);
                if (entry & 1) != 0 {
                    self.demote_64k_to_4k(big_pt, small_pt, bi)?;
                } else if entry == SPARSE_PTE {
                    self.fill_ptes(small_pt, bi * 16, 16, SPARSE_PTE);
                    self.wr64(big_pt + bi * 8, 0);
                }
            }
        }
        Ok(small_pt)
    }

    #[inline(never)]
    fn prepare_small_pt(
        &mut self,
        root: u64,
        cur_va: u64,
        pt_idx: u64,
        chunk: u64,
    ) -> Result<u64, i32> {
        let pd0 = self.ensure_pd0(root, cur_va)?;
        self.prepare_small_pt_with_pd0(pd0, cur_va, pt_idx, chunk)
    }

    /// The child table a directory entry points to, made (zeroed, from the kernel-side area) when absent.
    #[inline(never)]
    fn pde_child_v3(&mut self, table: u64, off: u64) -> Option<u64> {
        if let Some(child) = self.pde_target(self.rd64(table + off)) {
            return Some(child);
        }
        let child = self.alloc(0x1000, 0x1000)?;
        self.wr64(table + off, self.pde(child));
        Some(child)
    }

    /// Maps one 4 KiB page at `va` in the kernel-managed space with root `root`: the directories of `dirs`, then PT
    /// (512 x 8 B, VA 20:12). `sys`: coherent system memory. `kind`: `NV_MMU_PTE_KIND_*`. `priv_only`, `read_only`:
    /// the privilege and read-only bits (version 3: their `PCF` values).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_flags(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        sys: bool,
        kind: u8,
        priv_only: bool,
        read_only: bool,
    ) -> Result<(), i32> {
        if self.v3 {
            let (dirs, n) = self.dirs(va);
            let mut pt = root;
            for &off in &dirs[..n] {
                pt = self.pde_child_v3(pt, off).ok_or(ENOMEM)?;
            }
            let pte = self.pte(pa, sys, kind, priv_only, read_only);
            self.wr64(pt + ((va >> 12) & 0x1ff) * 8, pte);
        } else {
            let pt_idx = (va >> 12) & 0x1ff;
            let pt = self.prepare_small_pt(root, va, pt_idx, 1)?;
            let pte = self.pte(pa, sys, kind, priv_only, read_only);
            self.wr64(pt + pt_idx * 8, pte);
        }
        Ok(())
    }

    /// Maps one 4 KiB unprivileged read-write page with explicit `NV_MMU_PTE_KIND_*`.
    #[inline(never)]
    pub fn map4k_kind(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        sys: bool,
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_flags(root, va, pa, sys, kind, false, false)
    }

    /// Maps `pages_n` contiguous 4 KiB VRAM pages starting at `(va, phys_start)` using MMU v2
    /// 2 MiB huge pages (PD0 low leaf PTE) and 64 KiB big pages (PD0 low Big-PT) wherever aligned,
    /// falling back to 4 KiB Small-PT entries for unaligned head/tail regions.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_vram(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_range_vram_flags(root, va, phys_start, pages_n, kind, false, false)
    }

    /// Variant of [`Self::map4k_range_vram`] programming explicit MMU v2 `read_only` (bit 6)
    /// and `volatile` (bit 3) PTE attributes.
    #[allow(dead_code)]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_range_vram_flags(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), i32> {
        self.map4k_range_vram_flags_tracked(
            root,
            va,
            phys_start,
            pages_n,
            kind,
            read_only,
            volatile,
        )
        .map_err(|(e, _)| e)
    }

    /// Like [`Self::map4k_range_vram_flags`], returning `Err((errno, written_pages))` on failure
    /// where `written_pages` is the exact count of 4 KiB-equivalent pages whose PTEs were written
    /// before the error (0 if the first writer call rejected before modifying any PTE).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_range_vram_flags_tracked(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), (i32, u64)> {
        if self.v3 {
            return fw::v3_set_4k(self, root, va, pages_n, true, |i, _| {
                fw::v3_range_pte(phys_start + (i << 12), false, kind, read_only, volatile)
            })
            .map_err(|done| (ENOMEM, done));
        }
        let mut flags = 1u64 | (u64::from(kind) << 56);
        if volatile {
            flags |= 1 << 3;
        }
        if read_only {
            flags |= 1 << 6;
        }
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0 = 0u64;
        while done < pages_n {
            let cur_va = va + (done << 12);
            let cur_pa = phys_start + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let slot_rem = (pages_n - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0 = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.ensure_pd0(root, cur_va).map_err(|e| (e, done))?;
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            let slot_off = ((cur_va >> 21) & 0xff) * 16;
            let low = self.rd64(pd0 + slot_off);
            let high = self.rd64(pd0 + slot_off + 8);

            // Fast path 1: 2 MiB huge page in PD0 low 8 bytes (0 PT allocs, 1 GPU TLB entry).
            if pt_idx == 0
                && slot_rem == 512
                && (cur_pa & 0x1f_ffff) == 0
                && high == 0
                && (low == 0 || low == SPARSE_PDE || (low & 1) != 0)
            {
                self.wr64(pd0 + slot_off, (cur_pa >> 4) | flags);
                done += 512;
                continue;
            }

            // Fast path 2: 64 KiB big pages in PD0 low Big-PT (32 entries/PD0, 16x fewer TLB entries).
            if (pt_idx & 0xf) == 0 && slot_rem >= 16 && (cur_pa & 0xffff) == 0 {
                let n_big = slot_rem >> 4;
                let big_idx = pt_idx >> 4;
                let big_pt = if (low & 1) != 0 {
                    self.demote_2m_to_64k(pd0, slot_off)
                        .map_err(|e| (e, done))?
                } else if (low >> 1) & 3 != 0 {
                    ((low >> 8) & ((1 << 46) - 1)) << 12
                } else {
                    let p = self.alloc(0x1000, 0x1000).ok_or((ENOMEM, done))?;
                    if low == SPARSE_PDE && high == 0 {
                        self.fill_ptes(p, 0, 32, SPARSE_PTE);
                    }
                    self.wr64(pd0 + slot_off, pde_vid(p));
                    p
                };
                self.write_vram_ptes(big_pt, big_idx, cur_pa, 0x1_0000, flags, n_big)
                    .map_err(|e| (e, done))?;
                if (high >> 1) & 3 != 0 {
                    let small_pt = ((high >> 8) & ((1 << 46) - 1)) << 12;
                    self.zero_ptes(small_pt, pt_idx, n_big * 16);
                }
                done += n_big * 16;
                continue;
            }

            // Path 3: 4 KiB small pages (if VA/PA share 64 KiB alignment phase, align up to next 64 KiB boundary).
            let chunk = if ((cur_va ^ cur_pa) & 0xffff) == 0 && (pt_idx & 0xf) != 0 {
                slot_rem.min(16 - (pt_idx & 0xf))
            } else {
                slot_rem
            };
            let small_pt = self
                .prepare_small_pt_with_pd0(pd0, cur_va, pt_idx, chunk)
                .map_err(|e| (e, done))?;
            self.write_vram_ptes(small_pt, pt_idx, cur_pa, 0x1000, flags, chunk)
                .map_err(|e| (e, done))?;
            done += chunk;
        }
        Ok(())
    }

    /// Maps a slice of 4 KiB coherent system-memory DMA addresses starting at `va` with MMU v2
    /// PTE `kind` (bits 63:56), demoting any overlapping 2 MiB / 64 KiB entries and writing PTEs
    /// via BAR1 WC (or BAR0 fallback).
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_sysmem(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_range_sysmem_flags(root, va, dmas, kind, false, true)
    }

    /// Variant of [`Self::map4k_range_sysmem`] programming explicit MMU v2 `read_only` (bit 6)
    /// and `volatile` (bit 3) PTE attributes.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_sysmem_flags(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), i32> {
        self.map4k_range_sysmem_flags_tracked(root, va, dmas, kind, read_only, volatile)
            .map_err(|(e, _)| e)
    }

    /// Like [`Self::map4k_range_sysmem_flags`], returning `Err((errno, written_pages))` on failure
    /// where `written_pages` is the exact count of pages whose PTEs were written before the error.
    #[inline(never)]
    pub fn map4k_range_sysmem_flags_tracked(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), (i32, u64)> {
        if self.v3 {
            return fw::v3_set_4k(self, root, va, dmas.len() as u64, true, |i, _| {
                fw::v3_range_pte(dmas[i as usize], true, kind, read_only, volatile)
            })
            .map_err(|done| (ENOMEM, done));
        }
        let mut flags = 1u64 | (2 << 1) | (u64::from(kind) << 56);
        if volatile {
            flags |= 1 << 3;
        }
        if read_only {
            flags |= 1 << 6;
        }
        let total = dmas.len() as u64;
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0 = 0u64;
        while done < total {
            let cur_va = va + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let chunk = (total - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0 = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.ensure_pd0(root, cur_va).map_err(|e| (e, done))?;
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            let pt = self
                .prepare_small_pt_with_pd0(pd0, cur_va, pt_idx, chunk)
                .map_err(|e| (e, done))?;
            let slice = &dmas[done as usize..(done + chunk) as usize];
            self.write_sysmem_ptes(pt, pt_idx, slice, flags)
                .map_err(|e| (e, done))?;
            done += chunk;
        }
        Ok(())
    }

    /// Marks all unmapped entries in `[va, va + len)` as MMU v2 sparse (`SPARSE_PDE` / `SPARSE_PTE`,
    /// `VOL = 1, VALID = 0`), using 512 MiB PD1 and 2 MiB PD0 sparse entries wherever aligned so
    /// multi-gigabyte Vulkan sparse pools require only a handful of page-table writes.
    #[inline(never)]
    pub fn sparsify_range(&mut self, root: u64, va: u64, len: u64) -> Result<(), i32> {
        let mut cur_va = va & !0xfff;
        let mut rem = len.div_ceil(0x1000).saturating_mul(0x1000);
        if self.v3 {
            return fw::v3_sparsify(self, root, cur_va, rem >> 12).map_err(|_| ENOMEM);
        }
        while rem > 0 {
            // Fast path 1: 512 MiB aligned PD1 sparse entry.
            if (cur_va & 0x1fff_ffff) == 0 && rem >= 0x2000_0000 {
                let pd1 = self.ensure_pd1(root, cur_va)?;
                let idx = (cur_va >> 29) & 0x1ff;
                let e = self.rd64(pd1 + idx * 8);
                if e == 0 {
                    self.wr64(pd1 + idx * 8, SPARSE_PDE);
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                } else if e == SPARSE_PDE {
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                }
            }

            // Fast path 2: 2 MiB aligned PD0 sparse DUAL_PDE entry.
            let pd0 = self.ensure_pd0(root, cur_va)?;
            let slot_off = ((cur_va >> 21) & 0xff) * 16;
            let low = self.rd64(pd0 + slot_off);
            let high = self.rd64(pd0 + slot_off + 8);
            if (cur_va & 0x1f_ffff) == 0 && rem >= 0x20_0000 {
                if low == 0 && high == 0 {
                    self.wr64(pd0 + slot_off, SPARSE_PDE);
                    cur_va += 0x20_0000;
                    rem -= 0x20_0000;
                    continue;
                } else if low == SPARSE_PDE && high == 0 {
                    cur_va += 0x20_0000;
                    rem -= 0x20_0000;
                    continue;
                }
            }

            let pt_idx = (cur_va >> 12) & 0x1ff;
            let slot_pages = (rem >> 12).min(512 - pt_idx);
            if low == SPARSE_PDE && high == 0 {
                let step = slot_pages << 12;
                cur_va += step;
                rem -= step;
                continue;
            }

            // Fast path 3: 64 KiB aligned Big-PT sparse entries when no Small-PT is present.
            if (pt_idx & 0xf) == 0 && slot_pages >= 16 && high == 0 && (low & 1) == 0 {
                let n_big = slot_pages >> 4;
                let big_idx = pt_idx >> 4;
                let big_pt = if (low >> 1) & 3 != 0 {
                    ((low >> 8) & ((1 << 46) - 1)) << 12
                } else {
                    let p = self.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
                    self.wr64(pd0 + slot_off, pde_vid(p));
                    p
                };
                for bi in big_idx..big_idx + n_big {
                    if self.rd64(big_pt + bi * 8) == 0 {
                        self.wr64(big_pt + bi * 8, SPARSE_PTE);
                    }
                }
                let step = (n_big * 16) << 12;
                cur_va += step;
                rem -= step;
                continue;
            }

            // Path 4: 4 KiB Small-PT sparse entries (preserve any already-valid PTEs).
            if (low & 1) != 0 {
                let step = slot_pages << 12;
                cur_va += step;
                rem -= step;
                continue;
            }
            let chunk = if (pt_idx & 0xf) != 0 && high == 0 {
                slot_pages.min(16 - (pt_idx & 0xf))
            } else {
                slot_pages
            };
            let small_pt = self.prepare_small_pt(root, cur_va, pt_idx, chunk)?;
            for i in pt_idx..pt_idx + chunk {
                if self.rd64(small_pt + i * 8) == 0 {
                    self.wr64(small_pt + i * 8, SPARSE_PTE);
                }
            }
            let step = chunk << 12;
            cur_va += step;
            rem -= step;
        }
        Ok(())
    }

    /// Clears all sparse and valid entries in `[va, va + len)` back to `0` (`INVALID`) when a
    /// `FLAG_SPARSE` virtual range is freed. Propagates any page-table allocation error when
    /// splitting a partial 512 MiB / 2 MiB / 64 KiB entry so the caller preserves the reservation.
    #[inline(never)]
    pub fn unsparsify_range(&mut self, root: u64, va: u64, len: u64) -> Result<(), i32> {
        let page_off = va & 0xfff;
        let mut cur_va = va & !0xfff;
        let mut rem = page_off
            .saturating_add(len)
            .div_ceil(0x1000)
            .saturating_mul(0x1000);
        if self.v3 {
            return fw::v3_unsparsify(self, root, cur_va, rem >> 12).map_err(|_| ENOMEM);
        }
        while rem > 0 {
            let pd1_rem = 0x2000_0000 - (cur_va & 0x1fff_ffff);
            let Some(pd1) = self.find_pd1(root, cur_va) else {
                let step = rem.min(pd1_rem);
                cur_va += step;
                rem -= step;
                continue;
            };
            let pd1_idx = (cur_va >> 29) & 0x1ff;
            let pd1_e = self.rd64(pd1 + pd1_idx * 8);
            if pd1_e == 0 {
                let step = rem.min(pd1_rem);
                cur_va += step;
                rem -= step;
                continue;
            }
            if pd1_e == SPARSE_PDE {
                if (cur_va & 0x1fff_ffff) == 0 && rem >= 0x2000_0000 {
                    self.wr64(pd1 + pd1_idx * 8, 0);
                    self.invalidate_pd0_cache_va(root, cur_va);
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                }
                self.ensure_pd0(root, cur_va)?;
            }
            let slot_rem_bytes = 0x20_0000 - (cur_va & 0x1f_ffff);
            let step = rem.min(slot_rem_bytes);
            if let Some(pd0) = self.find_pd0(root, cur_va) {
                let slot_off = ((cur_va >> 21) & 0xff) * 16;
                let low = self.rd64(pd0 + slot_off);
                let high = self.rd64(pd0 + slot_off + 8);
                if low == SPARSE_PDE && high == 0 {
                    if (cur_va & 0x1f_ffff) == 0 && step == 0x20_0000 {
                        self.wr64(pd0 + slot_off, 0);
                    } else {
                        let small_pt = self.prepare_small_pt(
                            root,
                            cur_va,
                            (cur_va >> 12) & 0x1ff,
                            step >> 12,
                        )?;
                        self.zero_ptes(small_pt, (cur_va >> 12) & 0x1ff, step >> 12);
                    }
                    cur_va += step;
                    rem -= step;
                    continue;
                }
            }
            self.unmap4k_range_opt(root, cur_va, step >> 12, false)?;
            cur_va += step;
            rem -= step;
        }
        Ok(())
    }

    /// Clears `pages_n` 4 KiB-equivalent VA pages starting at `va` across 2 MiB leaf PTEs,
    /// 64 KiB Big-PTs, and 4 KiB Small-PTs (demoting cleanly on partial unmaps). When
    /// `restore_sparse` is true, unmapped entries revert to `SPARSE_PTE` (`0x8`) instead of `0`.
    /// Propagates demotion allocation errors on partial unmaps while keeping whole-leaf clears
    /// allocation-free.
    #[inline(never)]
    pub fn unmap4k_range_opt(
        &mut self,
        root: u64,
        va: u64,
        pages_n: u64,
        restore_sparse: bool,
    ) -> Result<(), i32> {
        if self.v3 {
            let fill = if restore_sparse {
                mmu_v3::make_sparse_pte()
            } else {
                0
            };
            return fw::v3_set_4k(self, root, va, pages_n, false, |_, _| fill).map_err(|_| ENOMEM);
        }
        let fill_val = if restore_sparse { SPARSE_PTE } else { 0 };
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0: Option<u64> = None;
        while done < pages_n {
            let cur_va = va + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let chunk = (pages_n - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0_opt = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.find_pd0(root, cur_va);
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            if let Some(pd0) = pd0_opt {
                let slot_off = ((cur_va >> 21) & 0xff) * 16;
                let low = self.rd64(pd0 + slot_off);
                let high = self.rd64(pd0 + slot_off + 8);
                if (low & 1) != 0 {
                    if pt_idx == 0 && chunk == 512 {
                        self.wr64(pd0 + slot_off, fill_val);
                    } else {
                        let small_pt = self.demote_2m_to_4k(pd0, slot_off)?;
                        self.fill_ptes(small_pt, pt_idx, chunk, fill_val);
                    }
                } else {
                    let mut created_small = false;
                    if (low >> 1) & 3 != 0 {
                        let big_pt = ((low >> 8) & ((1 << 46) - 1)) << 12;
                        let b0 = pt_idx >> 4;
                        let b1 = (pt_idx + chunk - 1) >> 4;
                        for bi in b0..=b1 {
                            let b_start = bi * 16;
                            let b_end = b_start + 16;
                            let u_start = pt_idx.max(b_start);
                            let u_end = (pt_idx + chunk).min(b_end);
                            if u_start == b_start && u_end == b_end {
                                self.wr64(big_pt + bi * 8, if high == 0 { fill_val } else { 0 });
                            } else {
                                let entry = self.rd64(big_pt + bi * 8);
                                if (entry & 1) != 0 {
                                    let small_pt =
                                        self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
                                    created_small = true;
                                    self.demote_64k_to_4k(big_pt, small_pt, bi)?;
                                    self.fill_ptes(small_pt, u_start, u_end - u_start, fill_val);
                                } else if entry == SPARSE_PTE && !restore_sparse {
                                    let small_pt =
                                        self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
                                    created_small = true;
                                    self.fill_ptes(small_pt, b_start, 16, SPARSE_PTE);
                                    self.wr64(big_pt + bi * 8, 0);
                                    self.zero_ptes(small_pt, u_start, u_end - u_start);
                                }
                            }
                        }
                    }
                    let cur_high = if high != 0 {
                        high
                    } else if created_small {
                        self.rd64(pd0 + slot_off + 8)
                    } else {
                        0
                    };
                    if (cur_high >> 1) & 3 != 0 {
                        let small_pt = ((cur_high >> 8) & ((1 << 46) - 1)) << 12;
                        self.fill_ptes(small_pt, pt_idx, chunk, fill_val);
                    }
                }
            }
            done += chunk;
        }
        Ok(())
    }

    /// Clears `pages_n` 4 KiB-equivalent VA pages starting at `va` to `0` (`INVALID`).
    #[inline(never)]
    pub fn unmap4k_range(&mut self, root: u64, va: u64, pages_n: u64) -> Result<(), i32> {
        self.unmap4k_range_opt(root, va, pages_n, false)
    }

    /// `va`'s small-page entry in the space `root`, read-only (`fw::walk_4k`).
    #[inline(never)]
    pub fn probe4k(&self, root: u64, va: u64) -> (u32, u64, u64) {
        let (dirs, n) = self.dirs(va);
        fw::walk_4k(&dirs[..n], root, va, |a| self.rd64(a), |e| self.pde_target(e))
    }

    /// Clears one 4 KiB PTE at `va` in the kernel-managed space `root` if mapped.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn unmap4k(&mut self, root: u64, va: u64) {
        if self.v3 {
            let (dirs, n) = self.dirs(va);
            let mut pt = root;
            for &off in &dirs[..n] {
                let Some(child) = self.pde_target(self.rd64(pt + off)) else {
                    return;
                };
                pt = child;
            }
            self.wr64(pt + ((va >> 12) & 0x1ff) * 8, 0);
        } else {
            let _ = self.unmap4k_range(root, va, 1);
        }
    }

    /// `GspStaticConfigInfo.engineCaps` by `NV2080_ENGINE_TYPE` (on an RTX 3090: GR0 1, COPY0..4 9..0xd, NVDEC0
    /// 0x13, NVENC0 0x1b, SW 0x22, SEC2 0x26, OFA 0x33). On the RTX 3090 NVIDIA's kernel side exposes all but SEC2 and
    /// COPY4 (its GET_ENGINES_V2 and CE_GET_ALL_CAPS answers on that card; CE4 work faults with RC 71 when a client
    /// uses it); with `ce_class_db` the rule is `ExposurePolicy::ClassDatabase` (SEC2 only with `sec2_class`).
    pub fn exposed_engines(&self) -> nv_rs_core::gpu::gsp_split_turing::ExposedEngines {
        use nv_rs_core::gpu::gsp_split_turing::{ExposedEngines, ExposurePolicy};
        let policy = if self.ce_class_db {
            ExposurePolicy::ClassDatabase {
                stubbed_ce_mask: self.ce_stubbed,
                sec2_class: self.sec2_class,
            }
        } else {
            ExposurePolicy::LegacySplit
        };
        ExposedEngines::from_report(&self.info.engine_caps, policy)
    }
}

impl fw::V3Tables for Ga10xMem {
    fn rd64(&self, pa: u64) -> u64 {
        Ga10xMem::rd64(self, pa)
    }
    fn wr64(&mut self, pa: u64, v: u64) {
        Ga10xMem::wr64(self, pa, v)
    }
    fn alloc_table(&mut self) -> Option<u64> {
        self.alloc(0x1000, 0x1000)
    }
}

/// A heap buffer for one GSP-RM parameter block (kept off the stack).
pub(crate) fn params(len: usize) -> Result<Bytes, i32> {
    Bytes::zeroed(len.max(16))
}

impl fw::Bar1RootIo for Ga10xMem {
    fn read_reg(&self, reg: u32) -> u32 {
        self.regs.rd(reg)
    }

    fn write_reg(&self, reg: u32, value: u32) {
        self.regs.wr(reg, value)
    }

    fn flush_writes(&self) {
        unsafe { nv_rs_pci_context_wc_flush() }
    }

    fn read_fb32(&self, addr: u64) -> u32 {
        self.rd32(addr)
    }

    fn read_root(&self, addr: u64) -> u64 {
        self.rd64(addr)
    }

    fn write_root(&self, addr: u64, entry: u64) {
        self.wr64(addr, entry)
    }

    fn poll_bind(&self, done: impl FnMut() -> bool) -> bool {
        crate::ga10x_gsp::poll_busy(200_000, done)
    }

    fn invalidate_wait(&self) -> Result<(), i32> {
        Ga10xMem::invalidate_wait(self)
    }
}
