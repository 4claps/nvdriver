//! Zero-link-dependency GPU microbenchmark engine (`dlopen("libcuda.so.1")` + embedded PTX).
//!
//! Launches short, interruptible HBM streaming-verify and SM local-register-file (LRF) FMA
//! stress slices while checking for:
//! - Any user process opening the GPU (immediate yield within one ~100 ms slice).
//! - Data verification mismatches (silent bit flips).
//! - NVML DRAM/SM ECC counter increments (via optional `dlopen("libnvidia-ml.so.1")`).
//! - Kernel `/dev/kmsg` Xid 13/48/63/64/94/95 or HBM adaptive backoff events.
//! - Thermal safety guard (`temp >= 80 C`).

use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CString};
use std::ptr;
use std::time::{Duration, Instant};

use crate::sys;

/// Outcome of probing a single `(domain, ndiv)` rung on a GPU.
#[derive(Clone, Debug, PartialEq)]
pub enum ProbeOutcome {
    /// Rung completed cleanly with 0 mismatches, 0 ECC deltas, and 0 Xids.
    Passed { metric: f32 },
    /// Rung failed stability/integrity (ECC delta, Xid, mismatch, or CUDA error).
    Failed { reason: String },
    /// Another process opened the GPU mid-probe; abort cleanly without marking the rung bad.
    YieldedBusy,
    /// `libcuda.so.1` is unavailable on this host; skip synthetic probes gracefully.
    Unavailable,
}

/// Embedded PTX 6.0 HBM streaming write + read-verify kernel (targets `sm_60`+, JIT'd by libcuda).
///
/// Writes `pattern(idx, seed)` across `n_words` `u32` elements in pass 1 (`mode == 0`),
/// then reads and verifies every element in pass 2 (`mode == 1`), atomically adding mismatches
/// to `*err_out`.
pub const PTX_HBM_STREAM_VERIFY: &str = r#".version 6.0
.target sm_60
.address_size 64

.visible .entry hbm_stream_verify(
    .param .u64 p_buf,
    .param .u32 p_nwords,
    .param .u32 p_seed,
    .param .u32 p_mode,
    .param .u64 p_err
)
{
    .reg .pred %p<4>;
    .reg .b32  %r<12>;
    .reg .b64  %rd<8>;

    ld.param.u64 %rd1, [p_buf];
    ld.param.u32 %r1,  [p_nwords];
    ld.param.u32 %r2,  [p_seed];
    ld.param.u32 %r3,  [p_mode];
    ld.param.u64 %rd2, [p_err];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    mov.u32 %r8, %nctaid.x;
    mul.lo.u32 %r9, %r8, %r5;

LOOP:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    // expected = (idx * 2654435761) ^ seed ^ (idx >> 3)
    mul.lo.u32 %r10, %r7, 2654435761;
    shr.u32    %r11, %r7, 3;
    xor.b32    %r10, %r10, %r2;
    xor.b32    %r10, %r10, %r11;

    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3;

    setp.eq.u32 %p2, %r3, 0;
    @%p2 bra DO_WRITE;

    ld.global.u32 %r11, [%rd4];
    setp.eq.u32 %p3, %r11, %r10;
    @%p3 bra NEXT;
    atom.global.add.u32 %r11, [%rd2], 1;
    bra NEXT;

DO_WRITE:
    st.global.u32 [%rd4], %r10;

NEXT:
    add.u32 %r7, %r7, %r9;
    bra LOOP;

DONE:
    ret;
}
"#;

/// Embedded PTX 6.0 SM Local Register File (LRF) + FMA stress kernel (`sm_60`+).
///
/// Keeps 16 live `.reg .f32` accumulators active across `iters` tightly unrolled `fma.rn.f32`
/// rounds (64 FLOPs per iteration per thread) and stores a deterministic checksum per thread so
/// any LRF bit flip or SM ALU corruption is caught immediately.
pub const PTX_SM_LRF_FMA_STRESS: &str = r#".version 6.0
.target sm_60
.address_size 64

.visible .entry sm_lrf_fma_stress(
    .param .u64 p_out,
    .param .u32 p_iters,
    .param .f32 p_alpha
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<6>;
    .reg .f32  %f<20>;
    .reg .b64  %rd<4>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1,  [p_iters];
    ld.param.f32 %f18, [p_alpha];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;

    cvt.rn.f32.u32 %f19, %r4;
    mul.rn.f32 %f19, %f19, 0f3B800000; // * (1/256)

    mov.f32 %f0,  %f19;
    add.rn.f32 %f1,  %f0,  0f3D000000;
    add.rn.f32 %f2,  %f1,  0f3D000000;
    add.rn.f32 %f3,  %f2,  0f3D000000;
    add.rn.f32 %f4,  %f3,  0f3D000000;
    add.rn.f32 %f5,  %f4,  0f3D000000;
    add.rn.f32 %f6,  %f5,  0f3D000000;
    add.rn.f32 %f7,  %f6,  0f3D000000;
    add.rn.f32 %f8,  %f7,  0f3D000000;
    add.rn.f32 %f9,  %f8,  0f3D000000;
    add.rn.f32 %f10, %f9,  0f3D000000;
    add.rn.f32 %f11, %f10, 0f3D000000;
    add.rn.f32 %f12, %f11, 0f3D000000;
    add.rn.f32 %f13, %f12, 0f3D000000;
    add.rn.f32 %f14, %f13, 0f3D000000;
    add.rn.f32 %f15, %f14, 0f3D000000;

    mov.u32 %r2, 0;
LOOP:
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra STORE;

    fma.rn.f32 %f0,  %f0,  %f18, %f1;
    fma.rn.f32 %f1,  %f1,  %f18, %f2;
    fma.rn.f32 %f2,  %f2,  %f18, %f3;
    fma.rn.f32 %f3,  %f3,  %f18, %f4;
    fma.rn.f32 %f4,  %f4,  %f18, %f5;
    fma.rn.f32 %f5,  %f5,  %f18, %f6;
    fma.rn.f32 %f6,  %f6,  %f18, %f7;
    fma.rn.f32 %f7,  %f7,  %f18, %f8;
    fma.rn.f32 %f8,  %f8,  %f18, %f9;
    fma.rn.f32 %f9,  %f9,  %f18, %f10;
    fma.rn.f32 %f10, %f10, %f18, %f11;
    fma.rn.f32 %f11, %f11, %f18, %f12;
    fma.rn.f32 %f12, %f12, %f18, %f13;
    fma.rn.f32 %f13, %f13, %f18, %f14;
    fma.rn.f32 %f14, %f14, %f18, %f15;
    fma.rn.f32 %f15, %f15, %f18, %f0;

    fma.rn.f32 %f0,  %f0,  %f18, %f15;
    fma.rn.f32 %f1,  %f1,  %f18, %f0;
    fma.rn.f32 %f2,  %f2,  %f18, %f1;
    fma.rn.f32 %f3,  %f3,  %f18, %f2;
    fma.rn.f32 %f4,  %f4,  %f18, %f3;
    fma.rn.f32 %f5,  %f5,  %f18, %f4;
    fma.rn.f32 %f6,  %f6,  %f18, %f5;
    fma.rn.f32 %f7,  %f7,  %f18, %f6;
    fma.rn.f32 %f8,  %f8,  %f18, %f7;
    fma.rn.f32 %f9,  %f9,  %f18, %f8;
    fma.rn.f32 %f10, %f10, %f18, %f9;
    fma.rn.f32 %f11, %f11, %f18, %f10;
    fma.rn.f32 %f12, %f12, %f18, %f11;
    fma.rn.f32 %f13, %f13, %f18, %f12;
    fma.rn.f32 %f14, %f14, %f18, %f13;
    fma.rn.f32 %f15, %f15, %f18, %f14;

    add.u32 %r2, %r2, 1;
    bra LOOP;

STORE:
    add.rn.f32 %f0, %f0, %f1;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f10, %f10, %f11;
    add.rn.f32 %f12, %f12, %f13;
    add.rn.f32 %f14, %f14, %f15;
    add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f8, %f8, %f10;
    add.rn.f32 %f12, %f12, %f14;
    add.rn.f32 %f0, %f0, %f4;
    add.rn.f32 %f8, %f8, %f12;
    add.rn.f32 %f0, %f0, %f8;

    mul.wide.u32 %rd2, %r5, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], %f0;
    ret;
}
"#;

type CuHandle = *mut c_void;
type CuInitFn = unsafe extern "C" fn(c_uint) -> c_int;
type CuDevByBusFn = unsafe extern "C" fn(*mut c_int, *const c_char) -> c_int;
type CuDevAttrFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type CuCtxCreateFn = unsafe extern "C" fn(*mut CuHandle, c_uint, c_int) -> c_int;
type CuCtxDestroyFn = unsafe extern "C" fn(CuHandle) -> c_int;
type CuCtxSyncFn = unsafe extern "C" fn() -> c_int;
type CuModLoadDataFn = unsafe extern "C" fn(*mut CuHandle, *const c_void) -> c_int;
type CuModUnloadFn = unsafe extern "C" fn(CuHandle) -> c_int;
type CuModGetFn = unsafe extern "C" fn(*mut CuHandle, CuHandle, *const c_char) -> c_int;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> c_int;
type CuMemsetD32Fn = unsafe extern "C" fn(u64, c_uint, usize) -> c_int;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CuHandle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuHandle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;

struct CudaApi {
    lib: *mut c_void,
    cu_init: CuInitFn,
    cu_dev_by_bus: CuDevByBusFn,
    cu_dev_attr: CuDevAttrFn,
    cu_ctx_create: CuCtxCreateFn,
    cu_ctx_destroy: CuCtxDestroyFn,
    cu_ctx_sync: CuCtxSyncFn,
    cu_mod_load_data: CuModLoadDataFn,
    cu_mod_unload: CuModUnloadFn,
    cu_mod_get_fn: CuModGetFn,
    cu_mem_alloc: CuMemAllocFn,
    cu_mem_free: CuMemFreeFn,
    cu_memset_d32: CuMemsetD32Fn,
    cu_memcpy_dtoh: CuMemcpyDtoHFn,
    cu_launch_kernel: CuLaunchKernelFn,
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &[u8]) -> Option<T> {
    let ptr = unsafe { sys::dlsym(lib, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::mem::transmute_copy(&ptr) })
}

impl CudaApi {
    fn open() -> Option<Self> {
        let lib =
            unsafe { sys::dlopen(c"libcuda.so.1".as_ptr(), sys::RTLD_LAZY | sys::RTLD_LOCAL) };
        if lib.is_null() {
            return None;
        }
        let api = unsafe {
            Some(Self {
                lib,
                cu_init: load_sym(lib, b"cuInit\0")?,
                cu_dev_by_bus: load_sym(lib, b"cuDeviceGetByPCIBusId\0")?,
                cu_dev_attr: load_sym(lib, b"cuDeviceGetAttribute\0")?,
                cu_ctx_create: load_sym(lib, b"cuCtxCreate_v2\0")?,
                cu_ctx_destroy: load_sym(lib, b"cuCtxDestroy_v2\0")?,
                cu_ctx_sync: load_sym(lib, b"cuCtxSynchronize\0")?,
                cu_mod_load_data: load_sym(lib, b"cuModuleLoadData\0")?,
                cu_mod_unload: load_sym(lib, b"cuModuleUnload\0")?,
                cu_mod_get_fn: load_sym(lib, b"cuModuleGetFunction\0")?,
                cu_mem_alloc: load_sym(lib, b"cuMemAlloc_v2\0")?,
                cu_mem_free: load_sym(lib, b"cuMemFree_v2\0")?,
                cu_memset_d32: load_sym(lib, b"cuMemsetD32_v2\0")?,
                cu_memcpy_dtoh: load_sym(lib, b"cuMemcpyDtoH_v2\0")?,
                cu_launch_kernel: load_sym(lib, b"cuLaunchKernel\0")?,
            })
        };
        if api.is_none() {
            unsafe {
                sys::dlclose(lib);
            }
        }
        api
    }
}

impl Drop for CudaApi {
    fn drop(&mut self) {
        if !self.lib.is_null() {
            unsafe {
                sys::dlclose(self.lib);
            }
        }
    }
}

// Optional NVML dynamic loader for direct DRAM/SM ECC delta checks.
type NvmlInitFn = unsafe extern "C" fn() -> c_int;
type NvmlShutdownFn = unsafe extern "C" fn() -> c_int;
type NvmlDevByBusFn = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type NvmlTotalEccFn = unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_ulonglong) -> c_int;

/// Snapshot of volatile single-bit + double-bit ECC counters from NVML (when installed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EccSnapshot {
    pub corrected: u64,
    pub uncorrected: u64,
}

struct NvmlApi {
    lib: *mut c_void,
    shutdown: NvmlShutdownFn,
    dev_by_bus: NvmlDevByBusFn,
    total_ecc: NvmlTotalEccFn,
}

impl NvmlApi {
    fn open() -> Option<Self> {
        let lib = unsafe {
            sys::dlopen(
                c"libnvidia-ml.so.1".as_ptr(),
                sys::RTLD_LAZY | sys::RTLD_LOCAL,
            )
        };
        if lib.is_null() {
            return None;
        }
        let res = unsafe {
            let init: NvmlInitFn = load_sym(lib, b"nvmlInit_v2\0")?;
            let shutdown: NvmlShutdownFn = load_sym(lib, b"nvmlShutdown\0")?;
            let dev_by_bus: NvmlDevByBusFn = load_sym(lib, b"nvmlDeviceGetHandleByPciBusId_v2\0")?;
            let total_ecc: NvmlTotalEccFn = load_sym(lib, b"nvmlDeviceGetTotalEccErrors\0")?;
            if init() != 0 {
                return None;
            }
            Some(Self {
                lib,
                shutdown,
                dev_by_bus,
                total_ecc,
            })
        };
        if res.is_none() {
            unsafe {
                sys::dlclose(lib);
            }
        }
        res
    }

    fn read_volatile_ecc(&self, bdf: &str) -> Option<EccSnapshot> {
        let c_bdf = CString::new(bdf).ok()?;
        let mut dev: *mut c_void = ptr::null_mut();
        if unsafe { (self.dev_by_bus)(c_bdf.as_ptr(), &mut dev) } != 0 || dev.is_null() {
            return None;
        }
        let mut sbe: c_ulonglong = 0;
        let mut dbe: c_ulonglong = 0;
        // NVML_MEMORY_ERROR_TYPE_CORRECTED = 0, UNCORRECTED = 1; NVML_VOLATILE_ECC = 0.
        let rc0 = unsafe { (self.total_ecc)(dev, 0, 0, &mut sbe) };
        let rc1 = unsafe { (self.total_ecc)(dev, 1, 0, &mut dbe) };
        if rc0 != 0 && rc1 != 0 {
            return None;
        }
        Some(EccSnapshot {
            corrected: if rc0 == 0 { sbe } else { 0 },
            uncorrected: if rc1 == 0 { dbe } else { 0 },
        })
    }
}

impl Drop for NvmlApi {
    fn drop(&mut self) {
        unsafe {
            (self.shutdown)();
            sys::dlclose(self.lib);
        }
    }
}

struct CuContextGuard<'a> {
    api: &'a CudaApi,
    ctx: CuHandle,
    module: CuHandle,
    bufs: Vec<u64>,
}

impl<'a> CuContextGuard<'a> {
    fn create(api: &'a CudaApi, bdf: &str) -> Result<(Self, i32), String> {
        let st = unsafe { (api.cu_init)(0) };
        if st != 0 {
            return Err(format!("cuInit failed: {st}"));
        }
        let c_bdf = CString::new(bdf).map_err(|_| "invalid BDF".to_string())?;
        let mut dev: c_int = 0;
        let st = unsafe { (api.cu_dev_by_bus)(&mut dev, c_bdf.as_ptr()) };
        if st != 0 {
            return Err(format!("cuDeviceGetByPCIBusId({bdf}) failed: {st}"));
        }
        let mut sm_count: c_int = 16;
        let _ = unsafe {
            (api.cu_dev_attr)(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)
        };
        let mut ctx: CuHandle = ptr::null_mut();
        let st = unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) };
        if st != 0 {
            return Err(format!("cuCtxCreate_v2 failed: {st}"));
        }
        Ok((
            Self {
                api,
                ctx,
                module: ptr::null_mut(),
                bufs: Vec::new(),
            },
            sm_count.max(1),
        ))
    }

    fn load_ptx(&mut self, ptx: &str, entry: &str) -> Result<CuHandle, String> {
        let c_ptx = CString::new(ptx).map_err(|_| "PTX contains NUL".to_string())?;
        let mut module: CuHandle = ptr::null_mut();
        let st = unsafe { (self.api.cu_mod_load_data)(&mut module, c_ptx.as_ptr().cast()) };
        if st != 0 {
            return Err(format!("cuModuleLoadData failed: {st}"));
        }
        self.module = module;
        let c_entry = CString::new(entry).map_err(|_| "invalid entry".to_string())?;
        let mut func: CuHandle = ptr::null_mut();
        let st = unsafe { (self.api.cu_mod_get_fn)(&mut func, module, c_entry.as_ptr()) };
        if st != 0 {
            return Err(format!("cuModuleGetFunction({entry}) failed: {st}"));
        }
        Ok(func)
    }

    fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        let mut ptr_dev = 0u64;
        let st = unsafe { (self.api.cu_mem_alloc)(&mut ptr_dev, bytes) };
        if st != 0 {
            return Err(format!("cuMemAlloc_v2({bytes}) failed: {st}"));
        }
        self.bufs.push(ptr_dev);
        Ok(ptr_dev)
    }
}

impl Drop for CuContextGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            for b in self.bufs.drain(..) {
                let _ = (self.api.cu_mem_free)(b);
            }
            if !self.module.is_null() {
                let _ = (self.api.cu_mod_unload)(self.module);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

/// Runs the HBM streaming write+verify probe on `bdf` for `duration` (e.g. 1.5 s).
/// Calls `check_abort()` between every ~100 ms slice; returns `Some(reason)` to fail or
/// `ProbeOutcome::YieldedBusy` when `is_busy()` becomes true.
pub fn run_hbm_probe<FBusy, FFault>(
    bdf: &str,
    duration: Duration,
    mut is_busy: FBusy,
    mut check_fault: FFault,
) -> ProbeOutcome
where
    FBusy: FnMut() -> bool,
    FFault: FnMut() -> Option<String>,
{
    let Some(cuda) = CudaApi::open() else {
        return ProbeOutcome::Unavailable;
    };
    let nvml = NvmlApi::open();
    let ecc_before = nvml.as_ref().and_then(|n| n.read_volatile_ecc(bdf));

    let (mut guard, sm_count) = match CuContextGuard::create(&cuda, bdf) {
        Ok(v) => v,
        Err(reason) => return ProbeOutcome::Failed { reason },
    };
    let func = match guard.load_ptx(PTX_HBM_STREAM_VERIFY, "hbm_stream_verify") {
        Ok(f) => f,
        Err(reason) => return ProbeOutcome::Failed { reason },
    };

    // 128 MiB streaming buffer (33,554,432 u32 words) + 4-byte error counter.
    let n_words: u32 = 32 * 1024 * 1024;
    let buf_bytes = (n_words as usize) * 4;
    let mut d_buf = match guard.alloc(buf_bytes) {
        Ok(p) => p,
        Err(reason) => return ProbeOutcome::Failed { reason },
    };
    let mut d_err = match guard.alloc(4) {
        Ok(p) => p,
        Err(reason) => return ProbeOutcome::Failed { reason },
    };
    let blocks = (sm_count as u32).saturating_mul(16).max(64);
    let threads = 256u32;

    let start = Instant::now();
    let mut total_bytes: u64 = 0;
    let mut seed: u32 = 0x5631_3030;
    let mut passes = 0u32;

    while passes < 2 || start.elapsed() < duration {
        if is_busy() {
            return ProbeOutcome::YieldedBusy;
        }
        if let Some(reason) = check_fault() {
            return ProbeOutcome::Failed { reason };
        }
        let st = unsafe { (cuda.cu_memset_d32)(d_err, 0, 1) };
        if st != 0 {
            return ProbeOutcome::Failed {
                reason: format!("cuMemsetD32 failed: {st}"),
            };
        }
        for mode in [0u32, 1u32] {
            let mut m = mode;
            let mut n = n_words;
            let mut s = seed;
            let mut params: [*mut c_void; 5] = [
                (&raw mut d_buf).cast(),
                (&raw mut n).cast(),
                (&raw mut s).cast(),
                (&raw mut m).cast(),
                (&raw mut d_err).cast(),
            ];
            let st = unsafe {
                (cuda.cu_launch_kernel)(
                    func,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            };
            if st != 0 {
                return ProbeOutcome::Failed {
                    reason: format!("cuLaunchKernel(hbm) failed: {st}"),
                };
            }
        }
        let st = unsafe { (cuda.cu_ctx_sync)() };
        if st != 0 {
            return ProbeOutcome::Failed {
                reason: format!("cuCtxSynchronize(hbm) failed: {st}"),
            };
        }
        let mut errs: u32 = 0;
        let st = unsafe { (cuda.cu_memcpy_dtoh)((&raw mut errs).cast(), d_err, 4) };
        if st != 0 {
            return ProbeOutcome::Failed {
                reason: format!("cuMemcpyDtoH(err) failed: {st}"),
            };
        }
        if errs != 0 {
            return ProbeOutcome::Failed {
                reason: format!("HBM verify detected {errs} corrupted words"),
            };
        }
        if let (Some(before), Some(after)) = (
            ecc_before,
            nvml.as_ref().and_then(|n| n.read_volatile_ecc(bdf)),
        ) {
            if after.corrected > before.corrected || after.uncorrected > before.uncorrected {
                return ProbeOutcome::Failed {
                    reason: format!(
                        "HBM ECC delta (+{} corrected, +{} uncorrected)",
                        after.corrected.saturating_sub(before.corrected),
                        after.uncorrected.saturating_sub(before.uncorrected),
                    ),
                };
            }
        }
        // Each pass writes 128 MiB + reads 128 MiB = 256 MiB.
        total_bytes = total_bytes.saturating_add((buf_bytes as u64) * 2);
        seed = seed.wrapping_add(0x9e37_79b9);
        passes += 1;
    }

    if let Some(reason) = check_fault() {
        return ProbeOutcome::Failed { reason };
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let gbps = (total_bytes as f64 / 1e9 / secs) as f32;
    ProbeOutcome::Passed { metric: gbps }
}

/// Runs the SM local-register-file + FMA stress probe on `bdf` for `duration` (e.g. 2.0 s).
pub fn run_sm_probe<FBusy, FFault>(
    bdf: &str,
    duration: Duration,
    mut is_busy: FBusy,
    mut check_fault: FFault,
) -> ProbeOutcome
where
    FBusy: FnMut() -> bool,
    FFault: FnMut() -> Option<String>,
{
    let Some(cuda) = CudaApi::open() else {
        return ProbeOutcome::Unavailable;
    };
    let nvml = NvmlApi::open();
    let ecc_before = nvml.as_ref().and_then(|n| n.read_volatile_ecc(bdf));

    let (mut guard, sm_count) = match CuContextGuard::create(&cuda, bdf) {
        Ok(v) => v,
        Err(reason) => return ProbeOutcome::Failed { reason },
    };
    let func = match guard.load_ptx(PTX_SM_LRF_FMA_STRESS, "sm_lrf_fma_stress") {
        Ok(f) => f,
        Err(reason) => return ProbeOutcome::Failed { reason },
    };

    let blocks = (sm_count as u32).saturating_mul(8).max(64);
    let threads = 256u32;
    let total_threads = (blocks as usize) * (threads as usize);
    let mut d_out = match guard.alloc(total_threads * 4) {
        Ok(p) => p,
        Err(reason) => return ProbeOutcome::Failed { reason },
    };
    let mut host_out = vec![0.0f32; total_threads];
    let mut baseline: Option<Vec<u32>> = None;

    // 4096 iters * 32 FMAs * 2 FLOPs = 262,144 FLOPs per thread (~100 ms per slice on V100).
    let mut iters: u32 = 4096;
    let mut alpha: f32 = 0.999_511_7;
    let start = Instant::now();
    let mut total_flops: f64 = 0.0;
    let mut slices = 0u32;

    while slices < 2 || start.elapsed() < duration {
        if is_busy() {
            return ProbeOutcome::YieldedBusy;
        }
        if let Some(reason) = check_fault() {
            return ProbeOutcome::Failed { reason };
        }
        let mut params: [*mut c_void; 3] = [
            (&raw mut d_out).cast(),
            (&raw mut iters).cast(),
            (&raw mut alpha).cast(),
        ];
        let st = unsafe {
            (cuda.cu_launch_kernel)(
                func,
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if st != 0 {
            return ProbeOutcome::Failed {
                reason: format!("cuLaunchKernel(sm) failed: {st}"),
            };
        }
        let st = unsafe { (cuda.cu_ctx_sync)() };
        if st != 0 {
            return ProbeOutcome::Failed {
                reason: format!("cuCtxSynchronize(sm) failed: {st}"),
            };
        }
        let st = unsafe {
            (cuda.cu_memcpy_dtoh)(host_out.as_mut_ptr().cast(), d_out, total_threads * 4)
        };
        if st != 0 {
            return ProbeOutcome::Failed {
                reason: format!("cuMemcpyDtoH(sm) failed: {st}"),
            };
        }
        // Every block executes identical per-lane math (`tid.x`), so all blocks MUST produce
        // bit-identical results AND repeat identically across slices.
        for v in &host_out {
            if !v.is_finite() {
                return ProbeOutcome::Failed {
                    reason: "SM LRF stress produced non-finite output".into(),
                };
            }
        }
        let first_block: Vec<u32> = host_out[..threads as usize]
            .iter()
            .map(|f| f.to_bits())
            .collect();
        for blk in 1..blocks as usize {
            let off = blk * (threads as usize);
            for lane in 0..threads as usize {
                if host_out[off + lane].to_bits() != first_block[lane] {
                    return ProbeOutcome::Failed {
                        reason: format!("SM LRF checksum mismatch on block {blk} lane {lane}"),
                    };
                }
            }
        }
        if let Some(ref exp) = baseline {
            if exp != &first_block {
                return ProbeOutcome::Failed {
                    reason: "SM LRF checksum diverged across slices".into(),
                };
            }
        } else {
            baseline = Some(first_block);
        }

        if let (Some(before), Some(after)) = (
            ecc_before,
            nvml.as_ref().and_then(|n| n.read_volatile_ecc(bdf)),
        ) {
            if after.corrected > before.corrected || after.uncorrected > before.uncorrected {
                return ProbeOutcome::Failed {
                    reason: format!(
                        "SM/DRAM ECC delta (+{} corrected, +{} uncorrected)",
                        after.corrected.saturating_sub(before.corrected),
                        after.uncorrected.saturating_sub(before.uncorrected),
                    ),
                };
            }
        }
        total_flops += (total_threads as f64) * f64::from(iters) * 64.0;
        slices += 1;
    }

    if let Some(reason) = check_fault() {
        return ProbeOutcome::Failed { reason };
    }
    let secs = start.elapsed().as_secs_f64().max(1e-6);
    let gflops = (total_flops / 1e9 / secs) as f32;
    ProbeOutcome::Passed { metric: gflops }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_ptx_kernels_are_well_formed() {
        assert!(PTX_HBM_STREAM_VERIFY.contains(".entry hbm_stream_verify"));
        assert!(PTX_HBM_STREAM_VERIFY.contains("atom.global.add.u32"));
        assert!(PTX_SM_LRF_FMA_STRESS.contains(".entry sm_lrf_fma_stress"));
        assert!(PTX_SM_LRF_FMA_STRESS.contains("fma.rn.f32"));
        assert!(!PTX_HBM_STREAM_VERIFY.contains('\0'));
        assert!(!PTX_SM_LRF_FMA_STRESS.contains('\0'));
    }
}
