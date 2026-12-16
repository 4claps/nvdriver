//! Stack-bounded `#![no_std]` kernel FFI helpers for Tegra194 `GV11B`: firmware
//! validation, unified-sysmem BAR2 setup, DVFS hwmon snapshots, and the cold
//! bring-up steps driven by `platform_driver.c` (`tegra_gv11b_bringup` 3 =
//! privring/FB/MMU/WPR1 probe, 4 = PMU HS ACR booting LS FECS/GPCCS, 5 = GR
//! deltas + ctxsw handshake + ECC).
//!
//! Every register sequence lives in `nv_rs_core::gpu::{gv11b_fb, gv11b_acr,
//! gv11b_gr}`; this module only adapts C register callbacks and maps errors.
use core::{ffi::c_void, mem::size_of, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    gpu::{
        gr_golden, gr_netlist,
        gv11b_acr::{self, LsFalcon, LsFalconFw, PmuInstBlock, SysAperture, Wpr1},
        gv11b_dvfs,
        gv11b_fb::{self, Gv11bFbSysmem},
        gv11b_fw, gv11b_gr, registers,
    },
    mmu::{bar2, ramin::Aperture},
};

const EIO: i32 = -5;
const EBUSY: i32 = -16;
const EINVAL: i32 = -22;
const ENOSPC: i32 = -28;
const EOPNOTSUPP: i32 = -95;
const ETIMEDOUT: i32 = -110;

/// nvgpu `NETLIST_REGIONID_{FECS,GPCCS}_UCODE_{DATA,INST}` (same ids as the GV100
/// netlist consumed by `wpr_blob`).
const NETLIST_FECS_UCODE_DATA: u32 = 0;
const NETLIST_FECS_UCODE_INST: u32 = 1;
const NETLIST_GPCCS_UCODE_DATA: u32 = 2;
const NETLIST_GPCCS_UCODE_INST: u32 = 3;

/// `NV_PPRIV_MASTER_RING_START_RESULTS` (`dev_pri_ringmaster.h`): bit 0 = `_CONNECTIVITY_PASS`.
const PRI_RINGMASTER_START_RESULTS: u32 = 0x0012_0050;
const PRI_RINGMASTER_START_RESULTS_CONNECTIVITY_PASS: u32 = 0x1;

type RegReadFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
type RegWriteFn = unsafe extern "C" fn(*mut c_void, u32, u32) -> i32;
type DelayUsFn = unsafe extern "C" fn(u32);

/// `struct nv_rs_gv11b_regio` (`platform_driver.h`): BAR0 accessors owned by C.
#[repr(C)]
pub struct Gv11bRegIo {
    pub ctx: *mut c_void,
    pub read32: Option<RegReadFn>,
    pub write32: Option<RegWriteFn>,
    pub delay_us: Option<DelayUsFn>,
}

/// `struct nv_rs_gv11b_fb_cfg`: sysmem pages owned by C for FB/MMU init.
#[repr(C)]
pub struct Gv11bFbCfg {
    pub flush_dma: u64,
    pub debug_wr_dma: u64,
    pub debug_rd_dma: u64,
    pub coherent: u8,
}

/// `struct nv_rs_gv11b_sec_state`: fuse/SCP security state and WPR1 bounds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gv11bSecState {
    pub wpr1_start: u64,
    pub wpr1_end: u64,
    pub priv_sec_en: u8,
    pub sec_debug_en: u8,
    pub debug_mode: u8,
    pub wpr1_valid: u8,
}

/// `struct nv_rs_gv11b_ls_fw`: LS falcon inputs for the non-WPR ACR blob.
#[repr(C)]
pub struct Gv11bLsFw {
    pub fecs: *const u8,
    pub fecs_len: usize,
    pub fecs_sig: *const u8,
    pub fecs_sig_len: usize,
    pub gpccs: *const u8,
    pub gpccs_len: usize,
    pub gpccs_sig: *const u8,
    pub gpccs_sig_len: usize,
    pub netlist: *const u8,
    pub netlist_len: usize,
}

/// `struct nv_rs_gv11b_acr_status`: post-halt PMU status registers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gv11bAcrStatus {
    pub mailbox0: u32,
    pub mailbox1: u32,
    pub bar0_error: u32,
    pub ecc_status: u32,
}

/// `struct nv_rs_gv11b_gr_state`: FECS ctx buffer sizes and ECC readback.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gv11bGrState {
    pub image_size: u32,
    pub zcull_size: u32,
    pub preempt_size: u32,
    pub pm_size: u32,
    pub ecc_status: [u32; gv11b_gr::GV11B_ECC_STATUS.len()],
    pub fecs_ecc_corrected: u32,
    pub fecs_ecc_uncorrected: u32,
    pub ecc_enabled: u8,
}

// Lockstep with the `_Static_assert`s in `platform_driver.h`.
const _: () = assert!(size_of::<Gv11bFbCfg>() == 32);
const _: () = assert!(size_of::<Gv11bSecState>() == 24);
const _: () = assert!(size_of::<Gv11bAcrStatus>() == 16);
const _: () = assert!(gv11b_gr::GV11B_ECC_STATUS.len() == 8);
const _: () = assert!(size_of::<Gv11bGrState>() == 60);

/// Callback-backed register I/O; keeps the first callback error for errno mapping.
struct CbIo {
    ctx: *mut c_void,
    read: RegReadFn,
    write: RegWriteFn,
    delay: Option<DelayUsFn>,
    err: i32,
}

impl CbIo {
    /// # Safety
    /// `io` must be null or point to a valid `Gv11bRegIo` whose callbacks accept `ctx`.
    unsafe fn from_ffi(io: *const Gv11bRegIo) -> Option<Self> {
        if io.is_null() || !io.is_aligned() {
            return None;
        }
        let io = unsafe { &*io };
        Some(Self {
            ctx: io.ctx,
            read: io.read32?,
            write: io.write32?,
            delay: io.delay_us,
            err: 0,
        })
    }

    fn record(&mut self, rc: i32) {
        if self.err == 0 {
            self.err = if rc < 0 { rc } else { EIO };
        }
    }

    /// The first callback errno, else `fallback`.
    fn errno(&self, fallback: i32) -> i32 {
        if self.err < 0 {
            self.err
        } else {
            fallback
        }
    }
}

impl registers::RegisterIo for CbIo {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut value = 0u32;
        let rc = unsafe { (self.read)(self.ctx, offset, &mut value) };
        if rc != 0 {
            self.record(rc);
            return Err(gr_golden::GENERIC);
        }
        Ok(value)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        let rc = unsafe { (self.write)(self.ctx, offset, value) };
        if rc != 0 {
            self.record(rc);
            return Err(gr_golden::GENERIC);
        }
        Ok(())
    }
}

impl gr_golden::Io for CbIo {
    /// A failed read returns all-ones, which `gv11b_gr` treats as a PRI error.
    fn read32(&mut self, offset: u32) -> u32 {
        if self.err != 0 {
            return u32::MAX;
        }
        <Self as registers::RegisterIo>::read32(self, offset).unwrap_or(u32::MAX)
    }

    /// Failures are kept in `err` and checked after each `gv11b_gr` step.
    fn write32(&mut self, offset: u32, value: u32) {
        if self.err != 0 {
            return;
        }
        let _ = <Self as registers::RegisterIo>::write32(self, offset, value);
    }

    fn delay_us(&mut self, microseconds: u32) {
        if self.err != 0 {
            return;
        }
        if let Some(delay) = self.delay {
            unsafe { delay(microseconds) };
        }
    }
}

const fn sys_aperture(coherent: u8) -> Aperture {
    if coherent != 0 {
        Aperture::SystemCoherent
    } else {
        Aperture::SystemNoncoherent
    }
}

fn fb_errno(err: gv11b_fb::Error, io: &CbIo) -> i32 {
    match err {
        gv11b_fb::Error::Timeout => ETIMEDOUT,
        gv11b_fb::Error::Io(_) => io.errno(EIO),
        gv11b_fb::Error::AddressRange
        | gv11b_fb::Error::Alignment
        | gv11b_fb::Error::VideoAperture => EINVAL,
    }
}

fn acr_errno(err: gv11b_acr::Error, io: &CbIo) -> i32 {
    match err {
        gv11b_acr::Error::ScrubTimeout | gv11b_acr::Error::HaltTimeout => ETIMEDOUT,
        // PMU reset not confirmed: the caller must keep the blob/instance block pinned.
        gv11b_acr::Error::HaltTimeoutUnquiesced(_)
        | gv11b_acr::Error::PostStartIoUnquiesced { .. } => EBUSY,
        gv11b_acr::Error::Io(_) => io.errno(EIO),
        gv11b_acr::Error::AcrFailed(_) => EIO,
        gv11b_acr::Error::BufferTooSmall => ENOSPC,
        gv11b_acr::Error::Fw(_)
        | gv11b_acr::Error::Truncated
        | gv11b_acr::Error::InvalidBounds
        | gv11b_acr::Error::InvalidWpr
        | gv11b_acr::Error::DmaOutOfRange
        | gv11b_acr::Error::InvalidFalcons
        | gv11b_acr::Error::ImemTooSmall
        | gv11b_acr::Error::DmemTooSmall => EINVAL,
    }
}

fn gr_errno(status: NvStatus, io: &CbIo) -> i32 {
    io.errno(if status == gr_golden::TIMEOUT {
        ETIMEDOUT
    } else {
        EIO
    })
}

fn valid_opt_out<T>(out: *mut T) -> bool {
    out.is_null() || out.is_aligned()
}

unsafe fn byte_slice<'a>(bytes: *const u8, len: usize) -> Option<&'a [u8]> {
    if bytes.is_null() || len == 0 || len > isize::MAX as usize {
        return None;
    }
    Some(unsafe { slice::from_raw_parts(bytes, len) })
}

unsafe fn byte_slice_mut<'a>(bytes: *mut u8, len: usize) -> Option<&'a mut [u8]> {
    if bytes.is_null() || len == 0 || len > isize::MAX as usize {
        return None;
    }
    Some(unsafe { slice::from_raw_parts_mut(bytes, len) })
}

/// # Safety
/// `bytes` must be readable for `len` bytes; each non-null out pointer must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_acr(
    bytes: *const u8,
    len: usize,
    out_data_offset: *mut u32,
    out_data_size: *mut u32,
) -> i32 {
    if !valid_opt_out(out_data_offset) || !valid_opt_out(out_data_size) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(hdr) = gv11b_fw::parse_acr_header(data) else {
        return EINVAL;
    };
    if !out_data_offset.is_null() {
        unsafe { out_data_offset.write(hdr.data_offset) };
    }
    if !out_data_size.is_null() {
        unsafe { out_data_size.write(hdr.data_size) };
    }
    0
}

/// # Safety
/// `bytes` must be readable for `len` bytes; each non-null out pointer must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_falcon_desc(
    bytes: *const u8,
    len: usize,
    out_imem_offset: *mut u32,
    out_entry: *mut u32,
) -> i32 {
    if !valid_opt_out(out_imem_offset) || !valid_opt_out(out_entry) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(desc) = gv11b_fw::parse_falcon_desc(data) else {
        return EINVAL;
    };
    if !out_imem_offset.is_null() {
        unsafe { out_imem_offset.write(desc.imem_offset) };
    }
    if !out_entry.is_null() {
        unsafe { out_entry.write(desc.entry_point) };
    }
    0
}

/// # Safety
/// `bytes` must be readable for `len` bytes; each non-null out pointer must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_pmu_desc(
    bytes: *const u8,
    len: usize,
    image_len: usize,
    out_image_size: *mut u32,
) -> i32 {
    if !valid_opt_out(out_image_size) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(desc) = gv11b_fw::parse_pmu_desc(data) else {
        return EINVAL;
    };
    let Some(min_img) = desc.required_image_bytes() else {
        return EINVAL;
    };
    if image_len < min_img || (image_len & 3) != 0 {
        return EINVAL;
    }
    if !out_image_size.is_null() {
        unsafe { out_image_size.write(desc.image_size) };
    }
    0
}

/// # Safety
/// `bytes` must be readable for `len` bytes; each non-null out pointer must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_validate_netlist(
    bytes: *const u8,
    len: usize,
    out_regions: *mut u32,
) -> i32 {
    if !valid_opt_out(out_regions) {
        return EINVAL;
    }
    let Some(data) = (unsafe { byte_slice(bytes, len) }) else {
        return EINVAL;
    };
    let Ok(net) = gv11b_fw::parse_netlist(data) else {
        return EINVAL;
    };
    if !out_regions.is_null() {
        unsafe { out_regions.write(net.region_count()) };
    }
    0
}

/// # Safety
/// `out_reg` must be null or writable; null and misaligned pointers are rejected.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_encode_bar2_bind(inst_dma: u64, out_reg: *mut u32) -> i32 {
    if out_reg.is_null() || !out_reg.is_aligned() {
        return EINVAL;
    }
    let Ok(reg) = bar2::encode_gv11b_sysmem_bind(inst_dma) else {
        return EINVAL;
    };
    unsafe { out_reg.write(reg) };
    0
}

/// FB bring-up: privring enumeration, fuse/SCP security state, sysmem FB/MMU init
/// (`gv11b_fb::fb_init_sysmem`) and the firmware-carved WPR1 bounds.
///
/// An absent or malformed WPR1 is reported as `wpr1_valid == 0`, not as an error;
/// The HS ACR step refuses to run without it.
///
/// # Safety
/// `io`, `cfg`, `out` and `out_published` must be valid, aligned pointers for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_fb_bringup(
    io: *const Gv11bRegIo,
    cfg: *const Gv11bFbCfg,
    out: *mut Gv11bSecState,
    out_published: *mut u8,
) -> i32 {
    if out_published.is_null() {
        return EINVAL;
    }
    unsafe { out_published.write(0) };
    if cfg.is_null() || !cfg.is_aligned() || out.is_null() || !out.is_aligned() {
        return EINVAL;
    }
    let Some(mut io) = (unsafe { CbIo::from_ffi(io) }) else {
        return EINVAL;
    };
    let Some(delay) = io.delay else {
        return EINVAL;
    };
    let cfg = unsafe { &*cfg };
    if let Err(e) =
        gv11b_fb::privring_enumerate_with_delay(&mut io, gv11b_fb::PRIVRING_POLLS, |us| unsafe {
            delay(us)
        })
    {
        return fb_errno(e, &io);
    }
    let Ok(start_results) = registers::RegisterIo::read32(&mut io, PRI_RINGMASTER_START_RESULTS)
    else {
        return io.errno(EIO);
    };
    if gv11b_acr::is_pri_error(start_results)
        || start_results & PRI_RINGMASTER_START_RESULTS_CONNECTIVITY_PASS
            != PRI_RINGMASTER_START_RESULTS_CONNECTIVITY_PASS
    {
        return EIO;
    }
    let sec = match gv11b_acr::read_security_state(&mut io) {
        Ok(sec) => sec,
        Err(e) => return acr_errno(e, &io),
    };
    let fb = Gv11bFbSysmem {
        flush_phys: cfg.flush_dma,
        debug_wr_phys: cfg.debug_wr_dma,
        debug_rd_phys: cfg.debug_rd_dma,
        aperture: sys_aperture(cfg.coherent),
        priv_sec_en: sec.priv_sec_en,
    };
    if let Err(e) = fb.validate() {
        return fb_errno(e, &io);
    }
    unsafe { out_published.write(1) };
    if let Err(e) = gv11b_fb::fb_init_sysmem(&mut io, &fb) {
        return fb_errno(e, &io);
    }
    let wpr = match gv11b_acr::read_wpr1_bounds(&mut io) {
        Ok(wpr) => Some(wpr),
        Err(gv11b_acr::Error::InvalidWpr | gv11b_acr::Error::DmaOutOfRange) => None,
        Err(e) => return acr_errno(e, &io),
    };
    unsafe {
        out.write(Gv11bSecState {
            wpr1_start: wpr.map_or(0, |w| w.start),
            wpr1_end: wpr.map_or(0, |w| w.end),
            priv_sec_en: u8::from(sec.priv_sec_en),
            sec_debug_en: u8::from(sec.sec_debug_en),
            debug_mode: u8::from(sec.debug_mode),
            wpr1_valid: u8::from(wpr.is_some()),
        })
    };
    0
}

const FALCON_MEM_WINDOW: u32 = 64 * 1024;
const LS_BLOCK: u32 = 256;

fn align_ls_block(len: usize) -> Option<u32> {
    u32::try_from(len)
        .ok()?
        .checked_add(LS_BLOCK - 1)
        .map(|v| v & !(LS_BLOCK - 1))
}

/// Splits `fecs.bin`/`gpccs.bin` into its bootloader and pairs it with the
/// netlist inst/data regions and the 108-byte LS signature.
fn ls_falcon<'a>(
    id: LsFalcon,
    file: &'a [u8],
    sig: &'a [u8],
    net: &gr_netlist::Netlist<'a>,
    inst_id: u32,
    data_id: u32,
) -> Option<LsFalconFw<'a>> {
    let desc = gv11b_fw::parse_falcon_desc(file).ok()?;
    let bootloader = desc.bootloader(file)?;
    let inst = net.get(inst_id)?.bytes;
    let data = net.get(data_id)?.bytes;
    let bl_padded = align_ls_block(bootloader.len())?;
    let inst_padded = align_ls_block(inst.len())?;
    let data_padded = align_ls_block(data.len())?;
    if bl_padded == 0
        || inst_padded == 0
        || data_padded == 0
        || desc.imem_offset.checked_add(bl_padded)? > FALCON_MEM_WINDOW
        || bl_padded.checked_add(inst_padded)? > FALCON_MEM_WINDOW
        || data_padded > FALCON_MEM_WINDOW
    {
        return None;
    }
    Some(LsFalconFw {
        id,
        desc,
        bootloader,
        inst,
        data,
        sig,
    })
}

/// LS blob composition: lays out the non-WPR LS blob (`[GPCCS, FECS]`, nvgpu order) into
/// caller-owned DMA memory with `gv11b_acr::compose_wpr_blob`.
///
/// Returns `-ENOSPC` when `out_cap` is too small for the composed blob.
///
/// # Safety
/// `fw` must describe valid, initialized byte slices; `out_blob` must point to `out_cap`
/// initialized, exclusively accessible writable bytes that do not overlap any borrowed firmware
/// input slices in `fw`; and `out_size` must point to aligned writable storage that does not
/// overlap `out_blob`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_compose_ls_blob(
    fw: *const Gv11bLsFw,
    wpr_start: u64,
    wpr_end: u64,
    out_blob: *mut u8,
    out_cap: usize,
    out_size: *mut u32,
) -> i32 {
    if fw.is_null() || !fw.is_aligned() || out_size.is_null() || !out_size.is_aligned() {
        return EINVAL;
    }
    let fw = unsafe { &*fw };
    let inputs = unsafe {
        (
            byte_slice(fw.fecs, fw.fecs_len),
            byte_slice(fw.fecs_sig, fw.fecs_sig_len),
            byte_slice(fw.gpccs, fw.gpccs_len),
            byte_slice(fw.gpccs_sig, fw.gpccs_sig_len),
            byte_slice(fw.netlist, fw.netlist_len),
        )
    };
    let (Some(fecs), Some(fecs_sig), Some(gpccs), Some(gpccs_sig), Some(netlist)) = inputs else {
        return EINVAL;
    };
    let Ok(net) = gv11b_fw::parse_netlist(netlist) else {
        return EINVAL;
    };
    let falcons = [
        ls_falcon(
            LsFalcon::Gpccs,
            gpccs,
            gpccs_sig,
            &net,
            NETLIST_GPCCS_UCODE_INST,
            NETLIST_GPCCS_UCODE_DATA,
        ),
        ls_falcon(
            LsFalcon::Fecs,
            fecs,
            fecs_sig,
            &net,
            NETLIST_FECS_UCODE_INST,
            NETLIST_FECS_UCODE_DATA,
        ),
    ];
    let [Some(gpccs), Some(fecs)] = falcons else {
        return EINVAL;
    };
    let dst = if out_cap == 0 {
        if out_blob.is_null() {
            return EINVAL;
        }
        &mut []
    } else {
        let Some(dst) = (unsafe { byte_slice_mut(out_blob, out_cap) }) else {
            return EINVAL;
        };
        dst
    };
    let wpr = Wpr1 {
        start: wpr_start,
        end: wpr_end,
    };
    match compose_blob(dst, &[gpccs, fecs], &wpr) {
        Ok(size) => {
            unsafe { out_size.write(size) };
            0
        }
        Err(gv11b_acr::Error::BufferTooSmall) => ENOSPC,
        Err(_) => EINVAL,
    }
}

/// Kept out of line so fat LTO cannot merge `compose_wpr_blob`'s frame into the
/// FFI wrapper's (the kernel object gate caps each frame at 1,024 bytes).
#[inline(never)]
fn compose_blob(
    dst: &mut [u8],
    falcons: &[LsFalconFw<'_>; 2],
    wpr: &Wpr1,
) -> Result<u32, gv11b_acr::Error> {
    gv11b_acr::compose_wpr_blob(dst, falcons, wpr).map(|blob| blob.size)
}

/// Ensures `PGRAPH` is out of reset so the HS ACR can bootstrap FECS/GPCCS.
fn enable_gr_engine(io: &mut CbIo) -> Result<(), NvStatus> {
    use registers::RegisterIo;
    let enable = io.read32(gr_golden::PMC_ENABLE)?;
    if gv11b_acr::is_pri_error(enable) {
        return Err(gr_golden::GENERIC);
    }
    if enable & gr_golden::PMC_ENABLE_GR == 0 {
        io.write32(gr_golden::PMC_ENABLE, enable | gr_golden::PMC_ENABLE_GR)?;
        // Read back so the enable has landed before the PMU starts.
        let readback = io.read32(gr_golden::PMC_ENABLE)?;
        if gv11b_acr::is_pri_error(readback) || readback & gr_golden::PMC_ENABLE_GR == 0 {
            return Err(gr_golden::GENERIC);
        }
    }
    Ok(())
}

/// HS ACR run: patches `flcn_acr_desc_v1` with the non-WPR blob, enables `PGRAPH`
/// and boots the HS ACR on the PMU by PIO (`gv11b_acr::run_pmu_hs_acr`), picking
/// the prod or dbg HS signature from the live SCP debug state.
///
/// `acr` is a writable copy of `acr_ucode_prod.bin`. `out` is populated ONLY when
/// the PMU halted and all four post-halt status register reads succeeded (`0` or
/// `AcrFailed` `-EIO`); on any other failure (including a failed post-halt read),
/// `out` is left unwritten and must be treated as unavailable. Returns `-EOPNOTSUPP`
/// when `priv_sec_en` is not fused (non-secure FECS load is not implemented) and
/// `-EBUSY` when the PMU could not be confirmed in reset: the caller must then
/// keep the blob and instance block pinned.
///
/// # Safety
/// `io`, `out` and `out_published` must be valid, aligned pointers; `acr` must be writable for
/// `acr_len` bytes; the blob at `blob_dma` and the instance block at `inst_dma` must stay pinned
/// and device-visible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_acr_run_pmu(
    io: *const Gv11bRegIo,
    acr: *mut u8,
    acr_len: usize,
    inst_dma: u64,
    blob_dma: u64,
    blob_size: u32,
    coherent: u8,
    out: *mut Gv11bAcrStatus,
    out_published: *mut u8,
) -> i32 {
    if out_published.is_null() {
        return EINVAL;
    }
    unsafe { out_published.write(0) };
    if out.is_null() || !out.is_aligned() || blob_size == 0 {
        return EINVAL;
    }
    let Some(mut io) = (unsafe { CbIo::from_ffi(io) }) else {
        return EINVAL;
    };
    let Some(delay) = io.delay else {
        return EINVAL;
    };
    let Some(file) = (unsafe { byte_slice_mut(acr, acr_len) }) else {
        return EINVAL;
    };
    let img = match gv11b_acr::parse_hs_acr_image(file) {
        Ok(img) => img,
        Err(e) => return acr_errno(e, &io),
    };
    let sec = match gv11b_acr::read_security_state(&mut io) {
        Ok(sec) => sec,
        Err(e) => return acr_errno(e, &io),
    };
    if !sec.needs_acr() {
        return EOPNOTSUPP;
    }
    if let Err(e) = gv11b_acr::patch_acr_desc_v1(file, &img, blob_dma, blob_size) {
        return acr_errno(e, &io);
    }
    if enable_gr_engine(&mut io).is_err() {
        return io.errno(EIO);
    }
    let inst = PmuInstBlock {
        phys: inst_dma,
        aperture: if coherent != 0 {
            SysAperture::SystemCoherent
        } else {
            SysAperture::SystemNoncoherent
        },
    };
    let ret = gv11b_acr::run_pmu_hs_acr_with_publish(
        &mut io,
        |us| unsafe { delay(us) },
        file,
        &img,
        sec.image(),
        &inst,
        || unsafe { out_published.write(1) },
    );
    let status = match ret {
        Ok(st) | Err(gv11b_acr::Error::AcrFailed(st)) => st,
        Err(e) => return acr_errno(e, &io),
    };
    unsafe {
        out.write(Gv11bAcrStatus {
            mailbox0: status.mailbox0,
            mailbox1: status.mailbox1,
            bar0_error: status.bar0_error,
            ecc_status: status.ecc_status,
        })
    };
    if ret.is_ok() {
        0
    } else {
        EIO
    }
}

/// GR bring-up: GV11B GR register deltas, FECS/GPCCS start + ctxsw-ready handshake
/// (context image/zcull/preempt/PM sizes), then ECC status and FECS ECC counts.
///
/// FECS/GPCCS must already have been bootstrapped by the HS ACR. When the
/// `fuse_opt_ecc_en` fuse is set, returns `-EOPNOTSUPP` before touching GR: the
/// SM ECC scrub task masks `gv11b_gr::scrub_gv11b_ecc_if_enabled` needs are not
/// yet derived, and GR must not run on unscrubbed SM RAMs. `out.ecc_enabled` is
/// written in that case.
///
/// # Safety
/// `io` and `out` must be valid, aligned pointers for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_gr_bringup(
    io: *const Gv11bRegIo,
    out: *mut Gv11bGrState,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return EINVAL;
    }
    let Some(mut io) = (unsafe { CbIo::from_ffi(io) }) else {
        return EINVAL;
    };
    if io.delay.is_none() {
        return EINVAL;
    }
    let mut state = Gv11bGrState::default();
    match gv11b_gr::gv11b_ecc_enabled(&mut io) {
        Ok(false) => {}
        Ok(true) => {
            state.ecc_enabled = 1;
            unsafe { out.write(state) };
            return EOPNOTSUPP;
        }
        Err(st) => return gr_errno(st, &io),
    }
    let st = gv11b_gr::apply_gv11b_gr_deltas(&mut io);
    if st != NvStatus::OK || io.err != 0 {
        return gr_errno(st, &io);
    }
    let sizes = match gv11b_gr::start_fecs_gpccs_and_handshake(&mut io) {
        Ok(sizes) if io.err == 0 => sizes,
        Ok(_) => return io.errno(EIO),
        Err(st) => return gr_errno(st, &io),
    };
    state.image_size = sizes.image;
    state.zcull_size = sizes.zcull;
    state.preempt_size = sizes.preempt;
    state.pm_size = sizes.pm;
    match gv11b_gr::read_gv11b_ecc_status(&mut io) {
        Ok(words) => state.ecc_status = words,
        Err(st) => return gr_errno(st, &io),
    }
    match gv11b_gr::read_gv11b_fecs_ecc_counts(&mut io) {
        Ok(counts) => {
            state.fecs_ecc_corrected = counts.corrected;
            state.fecs_ecc_uncorrected = counts.uncorrected;
        }
        Err(st) => return gr_errno(st, &io),
    }
    unsafe { out.write(state) };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gv11b_dvfs_hwmon_sample(
    gpc_khz: u32,
    power_cap_mw: u32,
    out_gpc_mhz: *mut u32,
    out_cap_uw: *mut u64,
    out_tmax_mc: *mut i32,
    out_tcrit_mc: *mut i32,
    out_valid_mask: *mut u32,
) -> i32 {
    if !valid_opt_out(out_gpc_mhz)
        || !valid_opt_out(out_cap_uw)
        || !valid_opt_out(out_tmax_mc)
        || !valid_opt_out(out_tcrit_mc)
        || !valid_opt_out(out_valid_mask)
    {
        return EINVAL;
    }
    let gpc = (gpc_khz > 0).then_some(gpc_khz);
    let sample = gv11b_dvfs::build_gv11b_hwmon_sample(gpc, None, None, power_cap_mw);
    unsafe {
        if !out_gpc_mhz.is_null() {
            out_gpc_mhz.write(sample.gpc_mhz);
        }
        if !out_cap_uw.is_null() {
            out_cap_uw.write(sample.power_cap_uw);
        }
        if !out_tmax_mc.is_null() {
            out_tmax_mc.write(sample.temp_max_mc);
        }
        if !out_tcrit_mc.is_null() {
            out_tcrit_mc.write(sample.temp_crit_mc);
        }
        if !out_valid_mask.is_null() {
            out_valid_mask.write(sample.valid_mask);
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    fn put_u32(buf: &mut [u8], offset: usize, value: u32) {
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn ffi_validates_acr_falcon_pmu_netlist_and_bar2() {
        let mut acr = [0u8; 24832];
        for (i, w) in [0x10de, 1, 0x6100, 0x100, 0x200, 0x5f00]
            .into_iter()
            .enumerate()
        {
            put_u32(&mut acr, i * 4, w);
        }
        let mut off = 0u32;
        let mut sz = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_acr(acr.as_ptr(), acr.len(), &mut off, &mut sz),
                0
            );
            assert_eq!(off, 0x200);
            assert_eq!(sz, 0x5f00);
            assert_eq!(
                nv_rs_gv11b_validate_acr(ptr::null(), 24832, &mut off, &mut sz),
                EINVAL
            );
        }

        let mut fecs = [0u8; gv11b_fw::FALCON_CTXSW_DESC_FILE_BYTES];
        put_u32(&mut fecs, 0x04, 0x100);
        put_u32(&mut fecs, 0x08, 0x7e00);
        put_u32(&mut fecs, 0x0c, 0x7e00);
        let mut imem = 0u32;
        let mut entry = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_falcon_desc(fecs.as_ptr(), fecs.len(), &mut imem, &mut entry),
                0
            );
            assert_eq!(imem, 0x7e00);
            assert_eq!(entry, 0x7e00);
            assert_eq!(
                nv_rs_gv11b_validate_falcon_desc(fecs.as_ptr(), 16, &mut imem, &mut entry),
                EINVAL
            );
        }

        let mut desc = [0u8; gv11b_fw::PMU_UCODE_DESC_BYTES];
        put_u32(&mut desc, 0x00, 0x290);
        put_u32(&mut desc, 0x04, 0x400);
        put_u32(&mut desc, 0x54, 0x100);
        put_u32(&mut desc, 0x58, 0x5e00);
        put_u32(&mut desc, 0x5c, 0x5e00);
        put_u32(&mut desc, 0x64, 0x400);
        let mut img_sz = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_pmu_desc(desc.as_ptr(), desc.len(), 0x400, &mut img_sz),
                0
            );
            assert_eq!(img_sz, 0x400);
            assert_eq!(
                nv_rs_gv11b_validate_pmu_desc(desc.as_ptr(), desc.len(), 0x3fc, &mut img_sz),
                EINVAL
            );
        }

        let mut net = [0u8; 24];
        put_u32(&mut net, 4, 1);
        put_u32(&mut net, 8, 1);
        put_u32(&mut net, 12, 4);
        put_u32(&mut net, 16, 20);
        let mut regions = 0u32;
        unsafe {
            assert_eq!(
                nv_rs_gv11b_validate_netlist(net.as_ptr(), net.len(), &mut regions),
                0
            );
            assert_eq!(regions, 1);
        }

        let mut reg = 0u32;
        let mut aligned = [0u32; 2];
        unsafe {
            let bad = aligned.as_mut_ptr().cast::<u8>().add(1).cast::<u32>();
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(0x8000_0000, &mut reg), 0);
            assert_eq!(reg, 0xe008_0000);
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(0, &mut reg), EINVAL);
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(1u64 << 40, &mut reg), EINVAL);
            assert_eq!(
                nv_rs_gv11b_encode_bar2_bind(0x8000_0000, ptr::null_mut()),
                EINVAL
            );
            assert_eq!(nv_rs_gv11b_encode_bar2_bind(0x8000_0000, bad), EINVAL);
            assert_eq!(
                nv_rs_gv11b_validate_acr(acr.as_ptr(), acr.len(), &mut off, bad),
                EINVAL
            );
            assert_eq!(
                nv_rs_gv11b_validate_acr(
                    acr.as_ptr(),
                    (isize::MAX as usize) + 1,
                    &mut off,
                    &mut img_sz
                ),
                EINVAL
            );
            assert_eq!(
                nv_rs_gv11b_validate_falcon_desc(fecs.as_ptr(), fecs.len(), bad, &mut entry),
                EINVAL
            );
            assert_eq!(
                nv_rs_gv11b_validate_pmu_desc(desc.as_ptr(), desc.len(), 0x400, bad),
                EINVAL
            );
            assert_eq!(
                nv_rs_gv11b_validate_netlist(net.as_ptr(), net.len(), bad),
                EINVAL
            );
        }
    }

    #[test]
    fn ffi_dvfs_hwmon_sample_populates_clocks_and_limits() {
        use nv_rs_core::gpu::hwmon_telemetry::{
            VALID_GPC_CLK, VALID_POWER_CAP, VALID_TEMP_CRIT, VALID_TEMP_MAX,
        };

        let mut gpc_mhz = 0u32;
        let mut cap_uw = 0u64;
        let mut tmax_mc = 0i32;
        let mut tcrit_mc = 0i32;
        let mut valid_mask = 0u32;
        let mut aligned = [0u32; 2];

        unsafe {
            assert_eq!(
                nv_rs_gv11b_dvfs_hwmon_sample(
                    675_750,
                    15_000,
                    &mut gpc_mhz,
                    &mut cap_uw,
                    &mut tmax_mc,
                    &mut tcrit_mc,
                    &mut valid_mask,
                ),
                0
            );
            assert_eq!(gpc_mhz, 675);
            assert_eq!(cap_uw, 15_000_000);
            assert_eq!(tmax_mc, 95_000);
            assert_eq!(tcrit_mc, 105_000);
            assert_eq!(
                valid_mask,
                VALID_TEMP_MAX | VALID_TEMP_CRIT | VALID_POWER_CAP | VALID_GPC_CLK
            );

            assert_eq!(
                nv_rs_gv11b_dvfs_hwmon_sample(
                    0,
                    15_000,
                    &mut gpc_mhz,
                    &mut cap_uw,
                    &mut tmax_mc,
                    &mut tcrit_mc,
                    &mut valid_mask,
                ),
                0
            );
            assert_eq!(gpc_mhz, 0);
            assert_eq!(valid_mask & VALID_GPC_CLK, 0);

            let bad = aligned.as_mut_ptr().cast::<u8>().add(1).cast::<u32>();
            assert_eq!(
                nv_rs_gv11b_dvfs_hwmon_sample(
                    675_750,
                    15_000,
                    bad,
                    &mut cap_uw,
                    &mut tmax_mc,
                    &mut tcrit_mc,
                    &mut valid_mask,
                ),
                EINVAL
            );
        }
    }
}

#[cfg(test)]
mod bringup_tests {
    extern crate std;

    use super::*;
    use core::ptr;
    use std::collections::BTreeMap;
    use std::vec;
    use std::vec::Vec;

    const ENODEV: i32 = -19;
    const PRIVRING_CMD: u32 = 0x12_004c;
    const FB_NISO_FLUSH: u32 = 0x10_0c10;
    const PMU_MAILBOX0: u32 = 0x10_a040;
    const PMU_CPUCTL: u32 = 0x10_a100;
    const PMU_HWCFG: u32 = 0x10_a108;
    const PMU_ENGINE: u32 = 0x10_a3c0;
    const CPUCTL_STARTCPU: u32 = 1 << 1;
    const CPUCTL_HALTED: u32 = 1 << 4;
    const WPR1_START: u64 = 0xc980_0000;
    const WPR1_END: u64 = 0xc9a0_0000;

    #[derive(Default)]
    struct FakeGpu {
        regs: BTreeMap<u32, u32>,
        reads: Vec<u32>,
        writes: Vec<(u32, u32)>,
        wpr_info: [u32; 4],
        halt: bool,
        pmu_started: bool,
        mailbox0_after: u32,
        drop_engine_reset: bool,
        engine_readback_override: Option<u32>,
        engine_post_start_override: Option<u32>,
        cpuctl_after_start_override: Option<u32>,
        privring_stuck: bool,
        privring_busy_reads: u32,
        pmc_enable_sticky_zero: bool,
        pmc_enable_readback_override: Option<u32>,
        fail_read: Option<u32>,
        fail_write: Option<u32>,
        last_fecs_method: u32,
    }

    impl FakeGpu {
        fn new() -> Self {
            let mut g = Self {
                halt: true,
                ..Self::default()
            };
            g.regs.insert(
                PRI_RINGMASTER_START_RESULTS,
                PRI_RINGMASTER_START_RESULTS_CONNECTIVITY_PASS,
            );
            g.regs.insert(gv11b_acr::FUSE_OPT_PRIV_SEC_EN, 1);
            // 0x100 IMEM blocks (64 KiB), 0x40 DMEM blocks (16 KiB).
            g.regs.insert(PMU_HWCFG, 0x100 | (0x40 << 9));
            // `fb_mmu_wpr_info` lo/hi encodings for WPR1 = [WPR1_START, WPR1_END).
            g.wpr_info[2] = (WPR1_START >> 8) as u32 | 2;
            g.wpr_info[3] = ((WPR1_END - 0x2_0000) >> 8) as u32 | 3;
            g
        }

        fn read(&mut self, off: u32) -> Option<u32> {
            self.reads.push(off);
            if self.fail_read == Some(off) {
                return None;
            }
            let stored = self.regs.get(&off).copied().unwrap_or(0);
            Some(match off {
                // The ring master clears its command once enumeration finishes.
                PRIVRING_CMD if self.privring_stuck => 4,
                PRIVRING_CMD if self.privring_busy_reads > 0 => {
                    self.privring_busy_reads -= 1;
                    4
                }
                PRIVRING_CMD => 0,
                PMU_CPUCTL if self.pmu_started && self.cpuctl_after_start_override.is_some() => {
                    self.cpuctl_after_start_override.unwrap()
                }
                PMU_CPUCTL if self.halt && self.pmu_started => CPUCTL_HALTED,
                PMU_MAILBOX0 => self.mailbox0_after,
                PMU_ENGINE if self.pmu_started && self.engine_post_start_override.is_some() => {
                    self.engine_post_start_override.unwrap()
                }
                PMU_ENGINE if self.pmu_started && self.engine_readback_override.is_some() => {
                    self.engine_readback_override.unwrap()
                }
                PMU_ENGINE if self.pmu_started && self.drop_engine_reset => stored & !1,
                gr_golden::PMC_ENABLE if self.pmc_enable_sticky_zero => {
                    stored & !gr_golden::PMC_ENABLE_GR
                }
                gr_golden::PMC_ENABLE
                    if self.pmc_enable_readback_override.is_some()
                        && self.writes.iter().any(|&(r, _)| r == gr_golden::PMC_ENABLE) =>
                {
                    self.pmc_enable_readback_override.unwrap()
                }
                gv11b_acr::FB_MMU_WPR_INFO => self.wpr_info[(stored & 3) as usize],
                gr_golden::FECS_MAILBOX0 => match self.last_fecs_method {
                    gv11b_gr::FECS_METHOD_IMAGE_SIZE => 0x1_2000,
                    gv11b_gr::FECS_METHOD_ZCULL_SIZE => 0x400,
                    gv11b_gr::FECS_METHOD_PREEMPT_SIZE => 0x8_0000,
                    gv11b_gr::FECS_METHOD_PM_SIZE => 0x2000,
                    _ => gv11b_gr::MAILBOX_PASS,
                },
                _ => stored,
            })
        }

        fn write(&mut self, off: u32, value: u32) -> bool {
            if self.fail_write == Some(off) {
                return false;
            }
            self.writes.push((off, value));
            if off == PMU_CPUCTL && (value & CPUCTL_STARTCPU) != 0 {
                self.pmu_started = true;
            }
            if off == gr_golden::FECS_METHOD_PUSH {
                self.last_fecs_method = value;
            }
            self.regs.insert(off, value);
            true
        }

        fn wrote(&self, off: u32) -> Vec<u32> {
            self.writes
                .iter()
                .filter(|(r, _)| *r == off)
                .map(|(_, v)| *v)
                .collect()
        }
    }

    unsafe extern "C" fn fake_read(ctx: *mut c_void, off: u32, out: *mut u32) -> i32 {
        let gpu = unsafe { &mut *ctx.cast::<FakeGpu>() };
        match gpu.read(off) {
            Some(v) => {
                unsafe { out.write(v) };
                0
            }
            None => ENODEV,
        }
    }

    unsafe extern "C" fn fake_write(ctx: *mut c_void, off: u32, value: u32) -> i32 {
        if unsafe { &mut *ctx.cast::<FakeGpu>() }.write(off, value) {
            0
        } else {
            ENODEV
        }
    }

    unsafe extern "C" fn fake_delay(_us: u32) {}

    fn regio(gpu: &mut FakeGpu) -> Gv11bRegIo {
        Gv11bRegIo {
            ctx: ptr::from_mut(gpu).cast(),
            read32: Some(fake_read),
            write32: Some(fake_write),
            delay_us: Some(fake_delay),
        }
    }

    fn put(buf: &mut [u8], off: usize, value: u32) {
        buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_words(buf: &mut [u8], off: usize, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            put(buf, off + i * 4, *w);
        }
    }

    /// Same header layout as `gv11b_acr_tests::acr_file` (L4T `acr_ucode_prod.bin`).
    fn acr_file() -> Vec<u8> {
        let mut f = vec![0u8; 24832];
        put_words(&mut f, 0, &[0x10de, 1, 0x6100, 0x100, 0x200, 0x5f00]);
        put_words(
            &mut f,
            0x100,
            &[0x120, 0x10, 0x130, 0x10, 0x140, 0x144, 0x148, 0x24],
        );
        put(&mut f, 0x140, 0x3d00);
        put(&mut f, 0x144, 0);
        put_words(
            &mut f,
            0x148,
            &[0, 0x100, 0x2c00, 0x1200, 1, 0x100, 0x2b00, 0x100, 0],
        );
        f
    }

    const FB_CFG: Gv11bFbCfg = Gv11bFbCfg {
        flush_dma: 0x1_0000_1000,
        debug_wr_dma: 0x1_0000_2000,
        debug_rd_dma: 0x1_0000_3000,
        coherent: 1,
    };

    #[test]
    fn fb_bringup_reports_security_and_wpr1() {
        let mut gpu = FakeGpu::new();
        let io = regio(&mut gpu);
        let mut sec = Gv11bSecState::default();
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            0
        );
        assert_eq!(published, 1);
        assert_eq!(
            sec,
            Gv11bSecState {
                wpr1_start: WPR1_START,
                wpr1_end: WPR1_END,
                priv_sec_en: 1,
                sec_debug_en: 0,
                debug_mode: 0,
                wpr1_valid: 1,
            }
        );
        assert_eq!(gpu.wrote(PRIVRING_CMD), [4]);
        assert_eq!(gpu.wrote(FB_NISO_FLUSH), [(FB_CFG.flush_dma >> 8) as u32]);

        // Unprogrammed WPR1 is reported, not fatal.
        let mut gpu = FakeGpu::new();
        gpu.wpr_info = [0, 0, 2, 3];
        let io = regio(&mut gpu);
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            0
        );
        assert_eq!(published, 1);
        assert_eq!((sec.wpr1_valid, sec.wpr1_start, sec.wpr1_end), (0, 0, 0));
    }

    #[test]
    fn fb_bringup_rejects_privring_connectivity_failure() {
        for start_results in [0u32, 0x2, u32::MAX, 0xbad0_0001] {
            let mut gpu = FakeGpu::new();
            gpu.regs.insert(PRI_RINGMASTER_START_RESULTS, start_results);
            let io = regio(&mut gpu);
            let mut sec = Gv11bSecState::default();
            let mut published = 0xffu8;
            assert_eq!(
                unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
                EIO
            );
            assert_eq!(published, 0);
            assert!(
                !gpu.reads.contains(&gv11b_acr::FUSE_OPT_PRIV_SEC_EN),
                "security state must not be read when privring connectivity fails"
            );
            assert_eq!(
                gpu.writes,
                [(PRIVRING_CMD, 4)],
                "fb_init_sysmem must not run when privring connectivity fails"
            );
        }

        // Security fuse PRI error must fail with -EIO before fb_init_sysmem.
        for reg in [
            gv11b_acr::FUSE_OPT_PRIV_SEC_EN,
            gv11b_acr::FUSE_OPT_SEC_DEBUG_EN,
            gv11b_acr::PWR_PMU_SCPCTL_STAT,
        ] {
            let mut gpu = FakeGpu::new();
            gpu.regs.insert(reg, u32::MAX);
            let io = regio(&mut gpu);
            let mut sec = Gv11bSecState::default();
            let mut published = 0xffu8;
            assert_eq!(
                unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
                EIO
            );
            assert_eq!(published, 0);
            assert!(gpu.wrote(FB_NISO_FLUSH).is_empty());
        }

        // Failure after FB_NISO_FLUSH_SYSMEM_ADDR keeps published == 1.
        let mut gpu = FakeGpu::new();
        gpu.fail_write = Some(0x10_0ccc);
        let io = regio(&mut gpu);
        let mut sec = Gv11bSecState::default();
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            ENODEV
        );
        assert_eq!(published, 1);

        // PRI error in WPR1 bounds must fail with -EIO rather than reporting wpr1_valid = 0.
        let mut gpu = FakeGpu::new();
        gpu.wpr_info[2] = 0x00c9_8002;
        gpu.wpr_info[3] = 0xbad0_0003;
        let io = regio(&mut gpu);
        let mut sec = Gv11bSecState::default();
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            EIO
        );
        assert_eq!(published, 1);

        let mut gpu = FakeGpu::new();
        gpu.fail_read = Some(PRI_RINGMASTER_START_RESULTS);
        let io = regio(&mut gpu);
        let mut sec = Gv11bSecState::default();
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            ENODEV
        );
        assert_eq!(published, 0);
    }

    #[test]
    fn fb_bringup_propagates_callback_errno_and_rejects_bad_args() {
        let mut gpu = FakeGpu::new();
        gpu.fail_read = Some(gv11b_acr::FUSE_OPT_PRIV_SEC_EN);
        let io = regio(&mut gpu);
        let mut sec = Gv11bSecState::default();
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            ENODEV
        );
        assert_eq!(published, 0);

        let mut gpu = FakeGpu::new();
        gpu.privring_stuck = true;
        let io = regio(&mut gpu);
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            ETIMEDOUT
        );
        assert_eq!(published, 0);

        let mut gpu = FakeGpu::new();
        let io = regio(&mut gpu);
        let bad_wr = Gv11bFbCfg {
            debug_wr_dma: 0xba_d000_0000,
            ..FB_CFG
        };
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &bad_wr, &mut sec, &mut published) },
            EINVAL
        );
        assert_eq!(published, 0);
        assert!(gpu.wrote(FB_NISO_FLUSH).is_empty());

        let mut gpu = FakeGpu::new();
        let mut io = regio(&mut gpu);
        let bad_cfg = Gv11bFbCfg {
            flush_dma: 0x80,
            ..FB_CFG
        };
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &bad_cfg, &mut sec, &mut published) },
            EINVAL
        );
        assert_eq!(published, 0);
        assert!(gpu.wrote(FB_NISO_FLUSH).is_empty());
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, ptr::null(), &mut sec, &mut published) },
            EINVAL
        );
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, ptr::null_mut(), &mut published) },
            EINVAL
        );
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, ptr::null_mut()) },
            EINVAL
        );
        io.write32 = None;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            EINVAL
        );
        let no_delay = Gv11bRegIo {
            delay_us: None,
            ..regio(&mut gpu)
        };
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&no_delay, &FB_CFG, &mut sec, &mut published) },
            EINVAL
        );
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(ptr::null(), &FB_CFG, &mut sec, &mut published) },
            EINVAL
        );
    }

    #[test]
    fn fb_bringup_delays_between_privring_polls() {
        use core::sync::atomic::{AtomicU32, Ordering};
        static DELAY_CALLS: AtomicU32 = AtomicU32::new(0);
        static LAST_DELAY_US: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn record_delay(us: u32) {
            DELAY_CALLS.fetch_add(1, Ordering::Relaxed);
            LAST_DELAY_US.store(us, Ordering::Relaxed);
        }

        // Immediate clear invokes zero delays.
        DELAY_CALLS.store(0, Ordering::Relaxed);
        let mut gpu = FakeGpu::new();
        let io = Gv11bRegIo {
            delay_us: Some(record_delay),
            ..regio(&mut gpu)
        };
        let mut sec = Gv11bSecState::default();
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            0
        );
        assert_eq!(published, 1);
        assert_eq!(DELAY_CALLS.load(Ordering::Relaxed), 0);

        // Multi-poll clear invokes 500 us delay between attempts.
        DELAY_CALLS.store(0, Ordering::Relaxed);
        let mut gpu = FakeGpu::new();
        gpu.privring_busy_reads = 2;
        let io = Gv11bRegIo {
            delay_us: Some(record_delay),
            ..regio(&mut gpu)
        };
        let mut published = 0xffu8;
        assert_eq!(
            unsafe { nv_rs_gv11b_fb_bringup(&io, &FB_CFG, &mut sec, &mut published) },
            0
        );
        assert_eq!(published, 1);
        assert_eq!(DELAY_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(
            LAST_DELAY_US.load(Ordering::Relaxed),
            gv11b_fb::PRIVRING_POLL_DELAY_US
        );
    }

    #[test]
    fn acr_run_pmu_boots_and_maps_failures() {
        let blob_dma = 0x1_2340_0000u64;
        let inst_dma = 0x1_2345_0000u64;
        let mut status = Gv11bAcrStatus::default();
        let run = |gpu: &mut FakeGpu, status: &mut Gv11bAcrStatus, published: &mut u8| {
            *published = 0xff;
            let io = regio(gpu);
            let mut file = acr_file();
            unsafe {
                nv_rs_gv11b_acr_run_pmu(
                    &io,
                    file.as_mut_ptr(),
                    file.len(),
                    inst_dma,
                    blob_dma,
                    0x2_4000,
                    1,
                    status,
                    published,
                )
            }
        };

        let mut gpu = FakeGpu::new();
        let mut published = 0u8;
        assert_eq!(run(&mut gpu, &mut status, &mut published), 0);
        assert_eq!(published, 1);
        assert_eq!(status, Gv11bAcrStatus::default());
        assert_eq!(
            gpu.wrote(gr_golden::PMC_ENABLE),
            [gr_golden::PMC_ENABLE_GR],
            "PGRAPH enabled before the PMU boots"
        );
        let pgraph_pos = gpu
            .writes
            .iter()
            .position(|&(r, v)| r == gr_golden::PMC_ENABLE && v == gr_golden::PMC_ENABLE_GR)
            .expect("PGRAPH enable write recorded");
        let pmu_start_pos = gpu
            .writes
            .iter()
            .position(|&(r, v)| r == PMU_CPUCTL && (v & CPUCTL_STARTCPU) != 0)
            .expect("PMU start write recorded");
        assert!(
            pgraph_pos < pmu_start_pos,
            "PGRAPH enable must precede PMU start"
        );
        assert_eq!(gpu.wrote(PMU_MAILBOX0), [gv11b_acr::ACR_MAILBOX0_SENTINEL]);

        let mut gpu = FakeGpu::new();
        gpu.regs
            .insert(gr_golden::PMC_ENABLE, gr_golden::PMC_ENABLE_GR);
        assert_eq!(run(&mut gpu, &mut status, &mut published), 0);
        assert_eq!(published, 1);
        assert!(gpu.wrote(gr_golden::PMC_ENABLE).is_empty());

        let mut gpu = FakeGpu::new();
        gpu.mailbox0_after = 0x12;
        assert_eq!(run(&mut gpu, &mut status, &mut published), EIO);
        assert_eq!(published, 1);
        assert_eq!(status.mailbox0, 0x12);

        let mut gpu = FakeGpu::new();
        gpu.regs.insert(gv11b_acr::FUSE_OPT_PRIV_SEC_EN, 0);
        assert_eq!(run(&mut gpu, &mut status, &mut published), EOPNOTSUPP);
        assert_eq!(published, 0);
        assert!(
            gpu.wrote(PMU_ENGINE).is_empty(),
            "PMU untouched without priv_sec"
        );

        let mut gpu = FakeGpu::new();
        gpu.halt = false;
        assert_eq!(run(&mut gpu, &mut status, &mut published), ETIMEDOUT);
        assert_eq!(published, 1);

        let mut gpu = FakeGpu::new();
        gpu.halt = false;
        gpu.drop_engine_reset = true;
        assert_eq!(
            run(&mut gpu, &mut status, &mut published),
            EBUSY,
            "unquiesced PMU keeps DMA pinned"
        );
        assert_eq!(published, 1);

        // PRI error readbacks on PMU_ENGINE also fail with -EBUSY even if bit 0 is set.
        for bad in [0xbad0_0001u32, 0xbadf_0001, 0xffff_ffff] {
            let mut gpu = FakeGpu::new();
            gpu.halt = false;
            gpu.engine_readback_override = Some(bad);
            assert_eq!(run(&mut gpu, &mut status, &mut published), EBUSY);
            assert_eq!(published, 1);
        }

        // Initial PRI error on PMU_ENGINE during post-start reset must fail with -EBUSY without writing back.
        let mut gpu = FakeGpu::new();
        gpu.halt = false;
        gpu.engine_post_start_override = Some(0xbad0_0000);
        assert_eq!(run(&mut gpu, &mut status, &mut published), EBUSY);
        assert_eq!(published, 1);
        assert_eq!(gpu.wrote(PMU_ENGINE), [1, 0]);

        // PRI error readback on PMU_CPUCTL must trigger assert_pmu_reset (-EIO if reset confirmed, -EBUSY if not).
        for bad in [u32::MAX, 0xbad0_0010u32] {
            let mut gpu = FakeGpu::new();
            gpu.cpuctl_after_start_override = Some(bad);
            assert_eq!(run(&mut gpu, &mut status, &mut published), EIO);
            assert_eq!(published, 1);
            assert_eq!(gpu.wrote(PMU_ENGINE), [1, 0, 1]);

            let mut gpu = FakeGpu::new();
            gpu.cpuctl_after_start_override = Some(bad);
            gpu.drop_engine_reset = true;
            assert_eq!(run(&mut gpu, &mut status, &mut published), EBUSY);
            assert_eq!(published, 1);
        }

        // Ordinary 0x1 readback confirms reset (-ETIMEDOUT, not -EBUSY).
        let mut gpu = FakeGpu::new();
        gpu.halt = false;
        gpu.engine_readback_override = Some(0x1);
        assert_eq!(run(&mut gpu, &mut status, &mut published), ETIMEDOUT);
        assert_eq!(published, 1);

        // PMC_ENABLE remaining clear on post-write readback fails with -EIO before PMU start.
        let mut gpu = FakeGpu::new();
        gpu.pmc_enable_sticky_zero = true;
        assert_eq!(run(&mut gpu, &mut status, &mut published), EIO);
        assert_eq!(published, 0);
        assert!(gpu.wrote(PMU_CPUCTL).is_empty());

        // PRI error values on initial or post-write PMC_ENABLE readback fail with -EIO before PMU start.
        for bad in [0xbad0_1000u32, 0xffff_ffff] {
            let mut gpu = FakeGpu::new();
            gpu.regs.insert(gr_golden::PMC_ENABLE, bad);
            assert_eq!(run(&mut gpu, &mut status, &mut published), EIO);
            assert_eq!(published, 0);
            assert!(gpu.wrote(gr_golden::PMC_ENABLE).is_empty());
            assert!(gpu.wrote(PMU_CPUCTL).is_empty());

            let mut gpu = FakeGpu::new();
            gpu.pmc_enable_readback_override = Some(bad);
            assert_eq!(run(&mut gpu, &mut status, &mut published), EIO);
            assert_eq!(published, 0);
            assert_eq!(gpu.wrote(gr_golden::PMC_ENABLE), [gr_golden::PMC_ENABLE_GR]);
            assert!(gpu.wrote(PMU_CPUCTL).is_empty());
        }

        // Failures in reset_pmu, check_hwcfg, or pre-PMU_NEW_INSTBLK writes keep published == 0.
        let mut gpu = FakeGpu::new();
        gpu.regs.insert(PMU_ENGINE, 0xbad0_0000);
        assert_eq!(run(&mut gpu, &mut status, &mut published), EIO);
        assert_eq!(published, 0);

        let mut gpu = FakeGpu::new();
        gpu.regs.insert(PMU_HWCFG, 0x2b | (0x40 << 9));
        assert_eq!(run(&mut gpu, &mut status, &mut published), EINVAL);
        assert_eq!(published, 0);

        let mut gpu = FakeGpu::new();
        gpu.regs.insert(0x10_a048, u32::MAX);
        assert_eq!(run(&mut gpu, &mut status, &mut published), EIO);
        assert_eq!(published, 0);

        // Once PMU_NEW_INSTBLK write is attempted, published == 1 even if that write fails.
        let mut gpu = FakeGpu::new();
        gpu.fail_write = Some(0x10_a480);
        assert_eq!(run(&mut gpu, &mut status, &mut published), ENODEV);
        assert_eq!(published, 1);

        let mut gpu = FakeGpu::new();
        let io = regio(&mut gpu);
        let mut file = acr_file();
        let (p, n) = (file.as_mut_ptr(), file.len());
        unsafe {
            assert_eq!(
                nv_rs_gv11b_acr_run_pmu(&io, p, n, inst_dma, blob_dma, 0, 1, &mut status, &mut published),
                EINVAL
            );
            assert_eq!(published, 0);
            assert_eq!(
                nv_rs_gv11b_acr_run_pmu(
                    &io,
                    p,
                    n,
                    inst_dma + 0x800,
                    blob_dma,
                    1,
                    1,
                    &mut status,
                    &mut published
                ),
                EINVAL
            );
            assert_eq!(published, 0);
            assert_eq!(
                nv_rs_gv11b_acr_run_pmu(&io, p, 16, inst_dma, blob_dma, 1, 1, &mut status, &mut published),
                EINVAL
            );
            assert_eq!(published, 0);
            assert_eq!(
                nv_rs_gv11b_acr_run_pmu(
                    &io,
                    p,
                    n,
                    inst_dma,
                    blob_dma,
                    1,
                    1,
                    &mut status,
                    ptr::null_mut()
                ),
                EINVAL
            );
            let no_delay = Gv11bRegIo {
                delay_us: None,
                ..regio(&mut gpu)
            };
            assert_eq!(
                nv_rs_gv11b_acr_run_pmu(
                    &no_delay,
                    p,
                    n,
                    inst_dma,
                    blob_dma,
                    1,
                    1,
                    &mut status,
                    &mut published
                ),
                EINVAL
            );
            assert_eq!(published, 0);
        }
    }

    #[test]
    fn gr_bringup_handshakes_and_refuses_unscrubbed_ecc() {
        let mut gpu = FakeGpu::new();
        let io = regio(&mut gpu);
        let mut state = Gv11bGrState::default();
        assert_eq!(unsafe { nv_rs_gv11b_gr_bringup(&io, &mut state) }, 0);
        assert_eq!(
            (
                state.image_size,
                state.zcull_size,
                state.preempt_size,
                state.pm_size
            ),
            (0x1_2000, 0x400, 0x8_0000, 0x2000)
        );
        assert_eq!(state.ecc_enabled, 0);
        assert_eq!(
            gpu.wrote(gv11b_gr::FECS_HOST_INT_ENABLE),
            [gv11b_gr::FECS_HOST_INT_ENABLE_VALUE]
        );
        assert_eq!(
            gpu.wrote(gv11b_gr::FECS_CPUCTL_ALIAS),
            [gv11b_gr::CPUCTL_STARTCPU]
        );

        let mut gpu = FakeGpu::new();
        gpu.regs.insert(gv11b_gr::FUSE_OPT_ECC_EN, 1);
        let io = regio(&mut gpu);
        let mut state = Gv11bGrState::default();
        assert_eq!(
            unsafe { nv_rs_gv11b_gr_bringup(&io, &mut state) },
            EOPNOTSUPP
        );
        assert_eq!(state.ecc_enabled, 1);
        assert!(
            gpu.writes.is_empty(),
            "GR untouched when ECC scrub is required"
        );

        let mut gpu = FakeGpu::new();
        gpu.fail_read = Some(gv11b_gr::FUSE_OPT_ECC_EN);
        let io = regio(&mut gpu);
        assert_eq!(unsafe { nv_rs_gv11b_gr_bringup(&io, &mut state) }, ENODEV);

        // If FECS_MAILBOX0 write fails (even when FECS_MAILBOX0 already reads MAILBOX_PASS),
        // CbIo must short-circuit all subsequent writes and reads and return the recorded errno.
        let mut gpu = FakeGpu::new();
        gpu.fail_write = Some(gr_golden::FECS_MAILBOX0);
        let io = regio(&mut gpu);
        assert_eq!(unsafe { nv_rs_gv11b_gr_bringup(&io, &mut state) }, ENODEV);
        assert!(gpu.wrote(gv11b_gr::FECS_MAILBOX1).is_empty());
        assert!(gpu.wrote(gv11b_gr::FECS_MAILBOX6).is_empty());
        assert!(gpu.wrote(gv11b_gr::FECS_CPUCTL_ALIAS).is_empty());
        assert!(gpu.wrote(gr_golden::GR_CUR_CTX).is_empty());
        assert!(gpu.wrote(gr_golden::FECS_METHOD_PUSH).is_empty());
        assert!(gpu.wrote(gr_golden::FECS_METHOD_DATA).is_empty());
        assert!(gpu.wrote(gr_golden::FECS_MAILBOX0_CLEAR).is_empty());

        let mut gpu = FakeGpu::new();
        let io = Gv11bRegIo {
            delay_us: None,
            ..regio(&mut gpu)
        };
        assert_eq!(unsafe { nv_rs_gv11b_gr_bringup(&io, &mut state) }, EINVAL);
        assert_eq!(
            unsafe { nv_rs_gv11b_gr_bringup(&io, ptr::null_mut()) },
            EINVAL
        );
    }

    #[test]
    fn compose_ls_blob_orders_gpccs_then_fecs() {
        let mut fecs = [0u8; gv11b_fw::FALCON_CTXSW_DESC_FILE_BYTES];
        let mut gpccs = [0u8; gv11b_fw::FALCON_CTXSW_DESC_FILE_BYTES];
        put_words(&mut fecs, 0, &[0, 0x100, 0x7e00, 0x7e00]);
        put_words(&mut gpccs, 0, &[0, 0x100, 0x3400, 0x3400]);
        let sig = [0u8; gv11b_acr::TEGRA_LS_SIG_BYTES];
        // Header (8) + 4 entries (48) = 56; regions 0..3 = FECS data/inst, GPCCS data/inst.
        let mut net = [0u8; 128];
        put(&mut net, 4, 4);
        for (i, (size, off)) in [(16u32, 56u32), (20, 72), (16, 92), (12, 108)]
            .into_iter()
            .enumerate()
        {
            put_words(&mut net, 8 + i * 12, &[i as u32, size, off]);
        }
        let mut fw = Gv11bLsFw {
            fecs: fecs.as_ptr(),
            fecs_len: fecs.len(),
            fecs_sig: sig.as_ptr(),
            fecs_sig_len: sig.len(),
            gpccs: gpccs.as_ptr(),
            gpccs_len: gpccs.len(),
            gpccs_sig: sig.as_ptr(),
            gpccs_sig_len: sig.len(),
            netlist: net.as_ptr(),
            netlist_len: net.len(),
        };
        let mut blob = vec![0u8; 0x8000];
        let mut size = 0u32;
        let compose = |fw: &Gv11bLsFw, blob: &mut [u8], size: &mut u32, wpr_end: u64| unsafe {
            nv_rs_gv11b_compose_ls_blob(
                fw,
                WPR1_START,
                wpr_end,
                blob.as_mut_ptr(),
                blob.len(),
                size,
            )
        };
        assert_eq!(compose(&fw, &mut blob, &mut size, WPR1_END), 0);
        assert!(size as usize <= blob.len() && size > 0);
        let word = |off: usize| u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
        assert_eq!(word(0), LsFalcon::Gpccs as u32);
        assert_eq!(word(gv11b_acr::WPR_HEADER_V1_BYTES), LsFalcon::Fecs as u32);
        assert_eq!(
            word(2 * gv11b_acr::WPR_HEADER_V1_BYTES),
            gv11b_acr::WPR_HEADER_V1_TERMINATOR
        );

        let mut small = vec![0u8; 0x100];
        assert_eq!(compose(&fw, &mut small, &mut size, WPR1_END), ENOSPC);
        assert_eq!(
            unsafe {
                nv_rs_gv11b_compose_ls_blob(&fw, WPR1_START, WPR1_END, blob.as_mut_ptr(), 0, &mut size)
            },
            ENOSPC
        );
        assert_eq!(
            unsafe {
                nv_rs_gv11b_compose_ls_blob(&fw, WPR1_START, WPR1_END, ptr::null_mut(), 0, &mut size)
            },
            EINVAL
        );
        assert_eq!(
            unsafe {
                nv_rs_gv11b_compose_ls_blob(&fw, WPR1_START, WPR1_START, blob.as_mut_ptr(), 0, &mut size)
            },
            EINVAL
        );
        assert_eq!(compose(&fw, &mut blob, &mut size, WPR1_START), EINVAL);
        fw.netlist_len = 8;
        assert_eq!(compose(&fw, &mut blob, &mut size, WPR1_END), EINVAL);
        fw.netlist_len = net.len();
        fw.fecs_sig_len = 64;
        assert_eq!(compose(&fw, &mut blob, &mut size, WPR1_END), EINVAL);
        fw.fecs_sig_len = sig.len();

        // Non-word-aligned netlist instruction regions stay valid; 65,537-byte inst/data
        // (65,792 padded > 64 KiB window) and out-of-window BL IMEM offsets are rejected.
        let mut big_blob = vec![0u8; 0x3_0000];
        let mut unaligned_net = vec![0u8; 160];
        put(&mut unaligned_net, 4, 4);
        for (i, (rsize, roff)) in [(16u32, 56u32), (17, 72), (16, 92), (13, 108)]
            .into_iter()
            .enumerate()
        {
            put_words(&mut unaligned_net, 8 + i * 12, &[i as u32, rsize, roff]);
        }
        fw.netlist = unaligned_net.as_ptr();
        fw.netlist_len = unaligned_net.len();
        assert_eq!(compose(&fw, &mut big_blob, &mut size, WPR1_END), 0);

        let mut oversized_inst = vec![0u8; 65_664];
        put(&mut oversized_inst, 4, 4);
        for (i, (rsize, roff)) in [(16u32, 56u32), (65_537, 72), (16, 65_612), (12, 65_628)]
            .into_iter()
            .enumerate()
        {
            put_words(&mut oversized_inst, 8 + i * 12, &[i as u32, rsize, roff]);
        }
        fw.netlist = oversized_inst.as_ptr();
        fw.netlist_len = oversized_inst.len();
        assert_eq!(compose(&fw, &mut big_blob, &mut size, WPR1_END), EINVAL);

        let mut oversized_data = vec![0u8; 65_664];
        put(&mut oversized_data, 4, 4);
        for (i, (rsize, roff)) in [(65_537u32, 56u32), (16, 65_596), (16, 65_612), (12, 65_628)]
            .into_iter()
            .enumerate()
        {
            put_words(&mut oversized_data, 8 + i * 12, &[i as u32, rsize, roff]);
        }
        fw.netlist = oversized_data.as_ptr();
        fw.netlist_len = oversized_data.len();
        assert_eq!(compose(&fw, &mut big_blob, &mut size, WPR1_END), EINVAL);

        fw.netlist = net.as_ptr();
        fw.netlist_len = net.len();
        let mut oob_fecs = [0u8; gv11b_fw::FALCON_CTXSW_DESC_FILE_BYTES];
        put_words(&mut oob_fecs, 0, &[0, 0x200, 0xff00, 0xff00]);
        fw.fecs = oob_fecs.as_ptr();
        assert_eq!(compose(&fw, &mut blob, &mut size, WPR1_END), EINVAL);
        fw.fecs = fecs.as_ptr();

        fw.fecs_sig = ptr::null();
        assert_eq!(compose(&fw, &mut blob, &mut size, WPR1_END), EINVAL);
    }
}
