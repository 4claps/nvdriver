//! Shared kernel copy-engine channel constructor (`build`, `release`, `release_idle`) for
//! `Ga10xGpu` across both R580 and GMCAPI (615/620/621) GSP-RM and across Turing through
//! Blackwell (`DriverProfile` + `ga10x_objects` + `ga10x_mem`).
//!
//! Sequence matches stock `ceutilsConstruct_IMPL` (`ce_utils.c:248-404`): copy engine selection,
//! kernel ChID/TSG id reservation, instance block / USERD / method buffer / notifier / channel
//! buffer allocation, internal client/device/subdevice/VA space + server PDEs, page-table
//! mapping + TLB invalidate, channel alloc (`_memUtilsAllocateChannel`, `mem_utils_gm107.c:
//! 1086-1234`, with optional sysmem USERD -> VRAM USERD fallback), optional extra child object
//! under the channel (e.g. `GP100_UVM_SW`), copy object (`_memUtilsAllocCe_GM107`, `:924-961`),
//! `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE`, and work-submit token publication.
//!
//! All entry points run under `nv_rs_rmapi_node_lock`. Opt-in infrastructure: nothing invokes
//! this module by default until a kernel CE consumer (e.g. UVM kernel channel or CE scrubber)
//! binds a [`KchanConfig`].

use core::ptr;
use core::sync::atomic::{fence, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, EBUSY, EINVAL, ENOMEM};
use crate::ga10x_objects as objs;
use nv_rs_core::gpu::gsp_gmc::rm_layout::ChannelAlloc;
use nv_rs_core::gpu::kchan::{self, Build, ChannelMemory, Classes, PageRuns, Rpc, Spec, Step};

unsafe extern "C" {
    fn nv_rs_rmapi_os_alloc_pages(
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        token: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_free_pages(token: u64);
    fn nv_rs_rmapi_os_kernel_map(token: u64, size: u64) -> u32;
    fn nv_rs_rmapi_os_kernel_address(token: u64) -> u64;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_os_tgid() -> u32;
}

/// `NV_ERR_INSUFFICIENT_RESOURCES`: no copy engine qualifies (`ceutilsGetFirstCe_IMPL`,
/// `ce_utils.c:85-88`).
pub(crate) const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
/// `NV_ERR_NO_FREE_FIFOS`: no kernel ChID or TSG id left.
const ST_NO_FREE_FIFOS: u32 = 0x4f;

/// One kernel copy-engine channel owned by `Ga10xGpu`. Valid all-zero (nothing allocated,
/// nothing live in GSP-RM).
pub(crate) struct KernelCeChannel {
    /// Whether GSP-RM may hold the channel's client and channel (`kchan::Build`).
    pub build: Build,
    /// A failed build or teardown whose client free or TLB invalidate was not confirmed: backing
    /// resources stay held for the session until GSP-RM stops (or a retry confirms both).
    pub held: bool,
    /// Client free succeeded in GSP-RM, but the post-free FB flush / TLB invalidate has not yet
    /// been confirmed; must succeed before VA tables or channel buffer pages can be released.
    pub tlb_pending: bool,
    /// Selected copy engine index (`COPY(ce)`) and its runlist.
    pub ce: u32,
    pub runlist: u32,
    /// Kernel ChID (0 = none; ChID 0 is GSP-RM's) and instance block PA in kernel-side VRAM.
    pub chid: u32,
    pub inst: u64,
    /// Internal channel group TSG id (0 = none).
    pub tsg: u32,
    /// Work-submit token (`(gb20x << 30) | (runlist << 16) | chid`) written into the notifier.
    pub token: u32,
    /// VA space root PA (`PD3` on MMU v2, `PD4` on MMU v3).
    pub vas_root: u64,
    /// USERD physical address: kernel-side VRAM, or (`userd_sysmem`) DMA address of channel
    /// buffer page `Geometry::userd_page`.
    pub userd: u64,
    /// Whether the currently allocated `userd` resides in system memory (owned by the channel
    /// buffer) rather than kernel-side VRAM. Tracks actual backing ownership for [`release`] and
    /// is managed internally by [`build`] from [`KchanConfig::request_userd_sysmem`].
    pub userd_sysmem: bool,
    /// Internal group fault method buffer and notifier in `SysPool` cached system memory.
    pub mthd: u64,
    pub mthd_size: u64,
    pub notifier: u64,
    /// Channel buffer OS pages (`pb_token`), kernel VA mapping (`pb_cpu`), and CPU-writable byte
    /// span (`pb_bytes <= channel_pages * 4096`).
    pub pb_token: u64,
    pub pb_cpu: *mut u32,
    pub pb_bytes: u32,
}

impl KernelCeChannel {
    /// Returns `true` if this slot still holds any live, held, or unreleased channel state/resources.
    pub(crate) const fn is_busy(&self) -> bool {
        self.held
            || self.tlb_pending
            || self.build.client
            || self.build.channel
            || self.chid != 0
            || self.tsg != 0
            || self.inst != 0
            || self.vas_root != 0
            || self.userd != 0
            || self.mthd != 0
            || self.notifier != 0
            || self.pb_token != 0
    }

    /// Volatile 32-bit write into the channel buffer at 4-byte-aligned offset `off` with
    /// `off + 4 <= pb_bytes`.
    pub(crate) fn pb_write(&self, off: u32, v: u32) -> Result<(), i32> {
        if self.pb_cpu.is_null()
            || !off.is_multiple_of(4)
            || off.checked_add(4).is_none_or(|end| end > self.pb_bytes)
        {
            return Err(EINVAL);
        }
        unsafe { ptr::write_volatile(self.pb_cpu.add((off / 4) as usize), v) };
        Ok(())
    }

    /// Volatile 32-bit read from the channel buffer at 4-byte-aligned offset `off` with
    /// `off + 4 <= pb_bytes` (returns `0` if unmapped or out of bounds).
    pub(crate) fn pb_read(&self, off: u32) -> u32 {
        if self.pb_cpu.is_null()
            || !off.is_multiple_of(4)
            || off.checked_add(4).is_none_or(|end| end > self.pb_bytes)
        {
            return 0;
        }
        unsafe { ptr::read_volatile(self.pb_cpu.add((off / 4) as usize)) }
    }

    /// Clears the channel buffer token and mapping after the pages are freed or retained by the
    /// caller.
    pub(crate) fn pb_forget(&mut self) {
        self.pb_token = 0;
        self.pb_cpu = ptr::null_mut();
        self.pb_bytes = 0;
    }
}

/// Diagnostic klog format strings for one kernel CE channel instance (each NUL-terminated for
/// `ga10x_gsp::note` / `ga10x_gsp::error`).
pub(crate) struct KchanNotes {
    /// Every copy engine in the device-info table (`rm_engine_type`, `runlist`, `pbdma[0]`, `grce`).
    pub copy_engine: &'static [u8],
    /// Selected copy engine (`ce`, `runlist`, `pbdma[0]`, `rm_engine_type`).
    pub chosen: &'static [u8],
    /// Each RPC (`step`, `object_or_cmd`, `rm_status`, `errno_abs`).
    pub rpc: &'static [u8],
    /// Page-table mapping summary (`first_dma`, `runs`, `channel_pages`, `cache`).
    pub mapped: &'static [u8],
    /// Build complete (`chid`, `tsg`, `token`, `vas_root`).
    pub built: &'static [u8],
    /// Sysmem USERD placement/fallback (`in_sysmem`, `addr`, `reason`: 0 placed, 1 >40-bit
    /// unreachable, 2 GSP-RM refused channel with sysmem USERD).
    pub userd: &'static [u8],
    /// Teardown/release diagnostics.
    pub client_free: &'static [u8],
    pub free_unconfirmed: &'static [u8],
    pub tlb_failed: &'static [u8],
    pub ids_kept: &'static [u8],
}

/// Per-instance binding to the shared kernel CE channel constructor.
pub(crate) struct KchanConfig {
    pub spec: Spec,
    /// Whether the caller requests placing USERD in system memory (honored when
    /// `spec.geometry.userd_page.is_some()`, DMA address is within 40-bit reach, and GSP-RM
    /// accepts the channel; falls back to kernel-side VRAM otherwise). Stored separately from
    /// [`KernelCeChannel::userd_sysmem`] so quarantine rollback always frees the old backing
    /// according to its actual placement while retries still honor the caller's request.
    pub request_userd_sysmem: bool,
    pub slot: fn(&mut Ga10xGpu) -> &mut KernelCeChannel,
    pub pick_ce: fn(&mut Ga10xGpu) -> Result<u32, Fail>,
    pub notes: KchanNotes,
}

/// Failed build step with its RM status or negative errno.
#[derive(Clone, Copy)]
pub(crate) struct Fail {
    pub step: Step,
    pub status: u32,
    pub errno: i32,
}

impl Fail {
    pub(crate) const fn errno(step: Step, errno: i32) -> Self {
        Self {
            step,
            status: 0,
            errno,
        }
    }

    pub(crate) const fn status(step: Step, status: u32) -> Self {
        Self {
            step,
            status,
            errno: 0,
        }
    }
}

/// Magnitude of an optional negative errno for `ga10x_gsp::note` (0 = none).
pub(crate) fn errno_note(e: Option<i32>) -> u64 {
    e.map_or(0, |e| u64::from(e.unsigned_abs()))
}

fn ch<'a>(g: &'a mut Ga10xGpu, cfg: &KchanConfig) -> &'a mut KernelCeChannel {
    (cfg.slot)(g)
}

/// Default copy-engine picker matching stock `ceutilsGetFirstCe_IMPL` (`ce_utils.c:49-88`):
/// lowest-index exposed async (non-GRCE) copy engine from `g.engines`.
pub(crate) fn pick_first_async_ce(g: &mut Ga10xGpu) -> Result<u32, Fail> {
    let exposed = g.mem.exposed_engines();
    let engines = &g.engines[..g.num_engines];
    kchan::select_first_async_ce(engines, |rm_t| exposed.contains(rm_t))
        .ok_or(Fail::status(Step::CopyEngine, ST_INSUFFICIENT_RESOURCES))
}

/// Builds a kernel CE channel on `g` according to `cfg` (works on both R580 and GMCAPI
/// 615/620/621).
///
/// Cleanup responsibility is handled internally so a rejected attempt can never tear down an
/// existing live channel owner:
/// - If a prior failed build or teardown left the slot quarantined awaiting confirmation of
///   client free or post-free FB flush / TLB invalidation (`held && (build.client || tlb_pending)`),
///   retries [`release`] first; if recovery clears the slot, proceeds with the fresh build,
///   otherwise returns `Err(Fail::errno(Step::Client, EBUSY))`.
/// - If the slot holds a live channel (`!held`) or session-reserved channel IDs (`is_busy()`),
///   returns `Err(Fail::errno(Step::Client, EBUSY))` without touching the existing owner.
/// - If a fresh build fails at any step, rolls back its own partial state via [`release`] before
///   returning `Err`.
///
/// Callers must **not** call [`release`] when `build` returns `Err`; invoke [`release`] or
/// [`release_idle`] only for a channel previously returned by `Ok(())`.
#[inline(never)]
pub(crate) fn build(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    {
        let s = ch(g, cfg);
        if s.is_busy() {
            let can_retry_quarantine = s.held && (s.build.client || s.tlb_pending);
            if !can_retry_quarantine || !release(g, cfg) || ch(g, cfg).is_busy() {
                return Err(Fail::errno(Step::Client, EBUSY));
            }
        }
    }
    match build_inner(g, cfg) {
        Ok(()) => Ok(()),
        Err(fail) => {
            let _ = release(g, cfg);
            Err(fail)
        }
    }
}

#[inline(never)]
fn build_inner(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let spec = &cfg.spec;
    let va_limit = if g.mem.v3 {
        kchan::VA_LIMIT_V3
    } else {
        kchan::VA_LIMIT_V2
    };
    if !spec.geometry.fits_va_space(
        va_limit,
        crate::ga10x_mem::SPLIT_VAS_START,
        crate::ga10x_mem::SPLIT_VAS_SIZE,
    ) {
        return Err(Fail::errno(Step::ChannelBuffer, EINVAL));
    }
    let classes = g
        .ce_classes()
        .ok_or(Fail::errno(Step::CopyEngine, EINVAL))?;
    let layout = objs::channel_layout(g);

    choose_ce(g, cfg)?;
    take_ids(g, cfg)?;
    alloc_memory(g, cfg)?;

    let mut pb = crate::ga10x_mem::params(layout.bytes.max(kchan::CLIENT_PARAMS))
        .map_err(|e| Fail::errno(Step::Client, e))?;

    for rpc in Rpc::order(spec) {
        match rpc {
            Rpc::ServerPdes => {
                server_pdes(g, cfg)?;
                map(g, cfg)?;
            }
            Rpc::Channel => channel(g, cfg, &layout, classes, pb.get())?,
            _ => {
                let p = &mut pb.get()[..rpc.params_len(&layout)];
                let encoded = match rpc {
                    Rpc::Client => kchan::client_params(p, spec),
                    Rpc::Device => kchan::device_params(p, spec),
                    Rpc::Subdevice => kchan::subdevice_params(p),
                    Rpc::VaSpace => kchan::vaspace_params(p),
                    Rpc::Extra => Ok(()),
                    Rpc::Copy => kchan::copy_params(p, ch(g, cfg).ce),
                    Rpc::Schedule => kchan::schedule_params(p),
                    Rpc::ServerPdes | Rpc::Channel => Ok(()),
                };
                encoded.map_err(|_| Fail::errno(rpc.step(), EINVAL))?;
                send(g, cfg, classes, rpc, p)?;
            }
        }
    }

    token(g, cfg)?;
    let pci = g.pci;
    let s = ch(g, cfg);
    ga10x_gsp::note(
        pci,
        cfg.notes.built,
        u64::from(s.chid),
        u64::from(s.tsg),
        u64::from(s.token),
        s.vas_root,
    );
    Ok(())
}

/// Sends `GSP_RM_ALLOC` for the channel using `layout` (R580 or GMCAPI 615/620/621). If GSP-RM
/// explicitly refuses the channel while USERD is in system memory, moves USERD to kernel-side
/// VRAM and retries once (bounded to at most 2 iterations since `userd_to_video` clears
/// `userd_sysmem`).
#[inline(never)]
fn channel(
    g: &mut Ga10xGpu,
    cfg: &KchanConfig,
    layout: &ChannelAlloc,
    classes: Classes,
    pb: &mut [u8],
) -> Result<(), Fail> {
    let encode_internal_tsg_id = g.gmc();
    loop {
        let s = ch(g, cfg);
        let m = ChannelMemory {
            chid: s.chid,
            tsg: s.tsg,
            encode_internal_tsg_id,
            inst: s.inst,
            userd: s.userd,
            mthd: s.mthd,
            mthd_size: s.mthd_size,
            notifier: s.notifier,
            process_id: unsafe { nv_rs_os_tgid() },
            userd_sysmem: s.userd_sysmem,
        };
        let ce = s.ce;
        let p = &mut pb[..Rpc::Channel.params_len(layout)];
        kchan::channel_params(p, layout, ce, &m, &cfg.spec)
            .map_err(|_| Fail::errno(Step::Channel, EINVAL))?;
        match send(g, cfg, classes, Rpc::Channel, p) {
            Err(f) if f.status != 0 && ch(g, cfg).userd_sysmem => userd_to_video(g, cfg, 2)?,
            r => return r,
        }
    }
}

/// Moves USERD to a zeroed 4 KiB page in kernel-side VRAM (`_memUtilsAllocateUserD`,
/// `mem_utils_gm107.c:1017-1084`; stock UVM default `gpput_loc=vid`, `uvm_channel.c:3393-3398`).
#[inline(never)]
fn userd_to_video(g: &mut Ga10xGpu, cfg: &KchanConfig, reason: u64) -> Result<(), Fail> {
    let page = g
        .mem
        .alloc(0x1000, 0x1000)
        .ok_or(Fail::errno(Step::KernelMemory, ENOMEM))?;
    let pci = g.pci;
    let s = ch(g, cfg);
    s.userd = page;
    s.userd_sysmem = false;
    ga10x_gsp::note(pci, cfg.notes.userd, 0, page, reason, 0);
    Ok(())
}

/// Ensures GSP-RM's device-info table is populated in `g.engines`, notes every copy engine, and
/// invokes `cfg.pick_ce`.
#[inline(never)]
fn choose_ce(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    g.ensure_device_info()
        .map_err(|e| Fail::errno(Step::CopyEngine, e))?;
    let engines = &g.engines[..g.num_engines];
    for e in engines
        .iter()
        .filter(|e| kchan::is_copy_engine(e.rm_engine_type))
    {
        ga10x_gsp::note(
            g.pci,
            cfg.notes.copy_engine,
            u64::from(e.rm_engine_type),
            u64::from(e.runlist),
            u64::from(e.pbdma[0]),
            u64::from(kchan::ce_is_grce(engines, e.rm_engine_type)),
        );
    }
    let ce = (cfg.pick_ce)(g)?;
    let rm_t = kchan::copy_engine_rm_type(ce)
        .ok_or(Fail::status(Step::CopyEngine, ST_INSUFFICIENT_RESOURCES))?;
    let e = g.engines[..g.num_engines]
        .iter()
        .find(|e| e.rm_engine_type == rm_t)
        .copied()
        .ok_or(Fail::status(Step::CopyEngine, ST_INSUFFICIENT_RESOURCES))?;
    if !g.mem.exposed_engines().contains(rm_t) {
        return Err(Fail::status(Step::CopyEngine, ST_INSUFFICIENT_RESOURCES));
    }
    ga10x_gsp::note(
        g.pci,
        cfg.notes.chosen,
        u64::from(ce),
        u64::from(e.runlist),
        u64::from(e.pbdma[0]),
        u64::from(rm_t),
    );
    let s = ch(g, cfg);
    s.ce = ce;
    s.runlist = e.runlist;
    Ok(())
}

/// Reserves a kernel ChID (`1..8`) and an internal TSG id (`>= 1`) before issuing channel RPCs.
#[inline(never)]
fn take_ids(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let chid = kchan::kernel_chid(|c| g.objs.chid_used(c as usize))
        .ok_or(Fail::status(Step::Ids, ST_NO_FREE_FIFOS))?;
    g.objs.chid_set(chid as usize, true);
    ch(g, cfg).chid = chid;
    let tsg = g
        .objs
        .free_tsg_id()
        .ok_or(Fail::status(Step::Ids, ST_NO_FREE_FIFOS))?;
    g.objs.tsg_id_set(tsg, true);
    ch(g, cfg).tsg = tsg;
    Ok(())
}

/// Allocates instance block, USERD, fault method buffer, notifier, and channel buffer OS pages
/// (mapped into kernel VA space).
#[inline(never)]
fn alloc_memory(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let kernel = |g: &mut Ga10xGpu| {
        g.mem
            .alloc(0x1000, 0x1000)
            .ok_or(Fail::errno(Step::KernelMemory, ENOMEM))
    };
    ch(g, cfg).inst = kernel(g)?;
    let geo = &cfg.spec.geometry;
    let want_sysmem = cfg.request_userd_sysmem && geo.userd_page.is_some();
    ch(g, cfg).userd_sysmem = want_sysmem;
    if !want_sysmem {
        ch(g, cfg).userd = kernel(g)?;
    }
    if !g.sys.is_open() {
        g.sys
            .open(g.pci)
            .map_err(|e| Fail::errno(Step::MethodBuffer, e))?;
    }
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    match g.rm_control(ic, is, kchan::FAULT_METHOD_BUFFER_SIZE_CMD, &mut size) {
        Ok(0) => {}
        Ok(st) => return Err(Fail::status(Step::MethodBuffer, st)),
        Err(e) => return Err(Fail::errno(Step::MethodBuffer, e)),
    }
    let size = u64::from(nv_rs_core::gpu::ga10x_gsp::rd32(&size, 0).unwrap_or(0));
    if size == 0 || size > 0x4_0000 {
        return Err(Fail::errno(Step::MethodBuffer, EINVAL));
    }
    let mthd = g
        .sys
        .alloc(size)
        .map_err(|e| Fail::errno(Step::MethodBuffer, e))?;
    let s = ch(g, cfg);
    s.mthd = mthd;
    s.mthd_size = size;
    let notifier = g
        .sys
        .alloc(0x1000)
        .map_err(|e| Fail::errno(Step::Notifier, e))?;
    ch(g, cfg).notifier = notifier;

    let pages = u64::from(geo.channel_pages);
    let mut token = 0u64;
    let st =
        unsafe { nv_rs_rmapi_os_alloc_pages(pages, 0x1000, false, geo.channel_cache, &mut token) };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    ch(g, cfg).pb_token = token;
    let st = unsafe { nv_rs_rmapi_os_kernel_map(token, pages << 12) };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    let cpu = unsafe { nv_rs_rmapi_os_kernel_address(token) } as *mut u32;
    if cpu.is_null() {
        return Err(Fail::errno(Step::ChannelBuffer, ENOMEM));
    }
    let s = ch(g, cfg);
    s.pb_cpu = cpu;
    // Never address past the mapped pages regardless of spec.
    s.pb_bytes = u32::try_from(pages << 12)
        .unwrap_or(u32::MAX)
        .min(geo.channel_size);

    if let (true, Some(page)) = (s.userd_sysmem, geo.userd_page) {
        let mut dma = 0u64;
        let st = unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, u64::from(page), &mut dma) };
        if st != 0 {
            return Err(Fail::status(Step::ChannelBuffer, st));
        }
        if kchan::userd_sysmem_reachable(dma) {
            ch(g, cfg).userd = dma;
            ga10x_gsp::note(g.pci, cfg.notes.userd, 1, dma, 0, 0);
        } else {
            ga10x_gsp::note(g.pci, cfg.notes.userd, 1, dma, 1, 0);
            userd_to_video(g, cfg, 1)?;
        }
    }
    Ok(())
}

/// Issues one build RPC (`GSP_RM_ALLOC` or `GSP_RM_CONTROL`), updating `build` and noting the
/// outcome.
#[inline(never)]
fn send(
    g: &mut Ga10xGpu,
    cfg: &KchanConfig,
    classes: Classes,
    rpc: Rpc,
    p: &mut [u8],
) -> Result<(), Fail> {
    let (client, a, b, class) = rpc.header_of(&cfg.spec, classes);
    ch(g, cfg).build.sending(rpc);
    let answer = if rpc.control() {
        g.rm_control(client, a, b, p)
    } else {
        g.rm_alloc(client, a, b, class, p)
    };
    let go = ch(g, cfg).build.answered(rpc, answer);
    ga10x_gsp::note(
        g.pci,
        cfg.notes.rpc,
        rpc.step() as u64,
        u64::from(b),
        u64::from(answer.unwrap_or(0)),
        errno_note(answer.err()),
    );
    if go {
        Ok(())
    } else {
        Err(Fail {
            step: rpc.step(),
            status: answer.unwrap_or(0),
            errno: answer.err().unwrap_or(0),
        })
    }
}

/// Allocates the VA space's page directories down to GSP-RM's reserved range and calls
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` via `ga10x_objects::vas_kernel_side_staged`.
/// If the control was published to GSP-RM before timing out, records `vas_root` so [`release`]
/// keeps the PD pages until GSP-RM confirms freeing the client and FB flush + TLB invalidate succeed.
#[inline(never)]
fn server_pdes(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let h = cfg.spec.handles;
    ch(g, cfg).build.sending(Rpc::ServerPdes);
    let r = objs::vas_kernel_side_staged(g, h.client, h.device, h.vaspace, 0);
    let (answer, retained_root) = match r {
        Ok((st, root)) => (Ok(st), if st == 0 { root } else { 0 }),
        Err((e, published, root)) => (Err(e), if published { root } else { 0 }),
    };
    let go = ch(g, cfg).build.answered(Rpc::ServerPdes, answer);
    if retained_root != 0 {
        ch(g, cfg).vas_root = retained_root;
    }
    ga10x_gsp::note(
        g.pci,
        cfg.notes.rpc,
        Step::ServerPdes as u64,
        u64::from(kchan::SERVER_PDES_CMD),
        u64::from(answer.unwrap_or(0)),
        errno_note(answer.err()),
    );
    if !go {
        return Err(Fail {
            step: Step::ServerPdes,
            status: answer.unwrap_or(0),
            errno: answer.err().unwrap_or(0),
        });
    }
    Ok(())
}

/// Maps the channel buffer at `Geometry::pb_va` and the notifier at `Geometry::notifier_va` as
/// coherent system-memory 4 KiB PTEs (`SYS_COH` + `VOL`, supporting both MMU v2 and MMU v3),
/// flushes FB, and invalidates TLBs.
#[inline(never)]
fn map(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let err = |e: i32| Fail::errno(Step::Map, e);
    let geo = &cfg.spec.geometry;
    let s = ch(g, cfg);
    let (root, token, notifier) = (s.vas_root, s.pb_token, s.notifier);
    let mut runs = PageRuns::new(geo.pb_va);
    let (mut first, mut count) = (0u64, 0u64);
    for i in 0..u64::from(geo.channel_pages) {
        let mut dma = 0u64;
        let st = unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, i, &mut dma) };
        if st != 0 {
            return Err(Fail::status(Step::Map, st));
        }
        if i == 0 {
            first = dma;
        }
        if runs.push(dma).is_some() {
            count += 1;
        }
        g.mem
            .map4k(root, geo.pb_va + (i << 12), dma, true)
            .map_err(err)?;
    }
    if runs.finish().is_some() {
        count += 1;
    }
    let notifier_pages = u64::from(geo.notifier_size).div_ceil(0x1000);
    for i in 0..notifier_pages {
        g.mem
            .map4k(root, geo.notifier_va + (i << 12), notifier + (i << 12), true)
            .map_err(err)?;
    }
    g.fb_flush().map_err(err)?;
    g.mem.tlb_invalidate(root).map_err(err)?;
    ga10x_gsp::note(
        g.pci,
        cfg.notes.mapped,
        first,
        count,
        u64::from(geo.channel_pages),
        u64::from(geo.channel_cache),
    );
    Ok(())
}

/// Publishes the work-submit token into the notifier (`status` written last with release barrier)
/// and zeroes `Geometry::zero_word` if configured.
#[inline(never)]
fn token(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let (runlist, chid, notifier) = {
        let s = ch(g, cfg);
        (s.runlist, s.chid, s.notifier)
    };
    let (token, at, rec) =
        kchan::work_submit_token(runlist, chid, objs::ptimer(g), g.is_gb20x());
    let addr = notifier + at;
    let err = |e: i32| Fail::errno(Step::Token, e);
    g.sys.write(addr, &rec[..14]).map_err(err)?;
    fence(Ordering::Release);
    g.sys.write(addr + 14, &rec[14..]).map_err(err)?;
    let s = ch(g, cfg);
    s.token = token;
    if let Some(word) = cfg.spec.geometry.zero_word {
        s.pb_write(word, 0).map_err(err)?;
    }
    Ok(())
}

/// Releases what a failed build or non-idle teardown may safely free (`kchan::release`).
/// Returns `true` iff the ChID, TSG id, and instance block were freed.
#[inline(never)]
pub(crate) fn release(g: &mut Ga10xGpu, cfg: &KchanConfig) -> bool {
    release_with(g, cfg, false, None)
}

/// Releases an idle channel whose work has completely drained (`kchan::release_idle`).
/// Runs `drain` after GSP-RM confirms the client free and before the ChID/TSG id are recycled so
/// any queued RC events still attribute to this channel. Returns `true` iff the IDs were freed.
#[inline(never)]
pub(crate) fn release_idle(g: &mut Ga10xGpu, cfg: &KchanConfig, drain: fn()) -> bool {
    release_with(g, cfg, true, Some(drain))
}

#[inline(never)]
fn release_with(g: &mut Ga10xGpu, cfg: &KchanConfig, idle: bool, drain: Option<fn()>) -> bool {
    let client = cfg.spec.handles.client;
    let b = ch(g, cfg).build;
    let mut freed = false;
    if b.client {
        let r = g.rm_free(client, 0, client);
        freed = matches!(r, Ok(0 | objs::ST_OBJECT_NOT_FOUND));
        ga10x_gsp::note(
            g.pci,
            cfg.notes.client_free,
            u64::from(r.unwrap_or(0)),
            errno_note(r.err()),
            0,
            0,
        );
    }
    let rel = if idle {
        b.release_idle(freed)
    } else {
        b.release(freed)
    };
    if !rel.buffers {
        let pci = g.pci;
        let s = ch(g, cfg);
        s.held = true;
        ga10x_gsp::error(
            pci,
            cfg.notes.free_unconfirmed,
            u64::from(s.chid),
            u64::from(s.tsg),
            0,
            0,
        );
        return false;
    }
    // GSP-RM holds no client of this channel from here on, but keep `build.channel` until IDs are
    // actually released and require a confirmed FB flush + global TLB invalidate before freeing
    // VA tables or channel buffer pages (safe across retries if TLB invalidation fails).
    let need_tlb = b.client || ch(g, cfg).tlb_pending;
    {
        let s = ch(g, cfg);
        s.build.client = false;
        if need_tlb {
            s.tlb_pending = true;
        }
    }
    if need_tlb {
        if g.fb_flush().is_err() || g.mem.tlb_invalidate(0).is_err() {
            let pci = g.pci;
            let s = ch(g, cfg);
            s.held = true;
            ga10x_gsp::error(
                pci,
                cfg.notes.tlb_failed,
                u64::from(s.chid),
                u64::from(s.tsg),
                0,
                0,
            );
            return false;
        }
        ch(g, cfg).tlb_pending = false;
    }
    ch(g, cfg).held = false;
    let h = cfg.spec.handles;
    objs::release_kernel_vas(g, h.client, h.vaspace);
    let s = ch(g, cfg);
    s.vas_root = 0;
    let (pb_token, notifier, mthd, mthd_size, userd, userd_sysmem) = (
        s.pb_token,
        s.notifier,
        s.mthd,
        s.mthd_size,
        s.userd,
        s.userd_sysmem,
    );
    if pb_token != 0 {
        unsafe { nv_rs_rmapi_os_free_pages(pb_token) };
        ch(g, cfg).pb_forget();
    }
    g.sys.free(notifier, 0x1000);
    g.sys.free(mthd, mthd_size);
    let s = ch(g, cfg);
    s.notifier = 0;
    s.mthd = 0;
    s.mthd_size = 0;
    // A system-memory USERD is a page of the channel buffer, already freed above.
    if !userd_sysmem {
        g.mem.free(userd, 0x1000);
    }
    let pci = g.pci;
    let s = ch(g, cfg);
    s.userd = 0;
    s.userd_sysmem = false;
    if !rel.channel_ids {
        // Keep `held` set while ChID/TSG/instance block stay reserved for the session (a later
        // drained `release_idle` can still reclaim them, while `build` stays blocked).
        s.held = true;
        ga10x_gsp::note(
            pci,
            cfg.notes.ids_kept,
            u64::from(s.chid),
            u64::from(s.tsg),
            s.inst,
            0,
        );
        return false;
    }
    if let Some(drain) = drain {
        drain();
    }
    let s = ch(g, cfg);
    let (chid, tsg, inst) = (s.chid, s.tsg, s.inst);
    // ChID 0 and TSG id 0 are GSP-RM's, never ours.
    if chid != 0 {
        g.objs.chid_set(chid as usize, false);
    }
    g.objs.tsg_id_set(tsg, false);
    g.mem.free(inst, 0x1000);
    let s = ch(g, cfg);
    s.chid = 0;
    s.tsg = 0;
    s.inst = 0;
    s.build.channel = false;
    true
}
