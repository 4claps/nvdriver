#!/usr/bin/env python3
# preflight-allow-file: no-health-gate guest-side payload, runs inside the disposable VFIO VM
"""GA10x+ (AD106M / sm_89 and friends) core parity suite for QEMU/KVM VFIO guests.

Self-contained (Python 3 + ctypes, PTX JIT, no nvcc).  Loads libcuda.so.1 and
libnvidia-ml.so.1 from the dynamic loader path (LD_LIBRARY_PATH first, then the
default library directories; the caller must set LD_LIBRARY_PATH to the userspace under test,
run_vfio_guest.py guests default to the guest's /usr/lib/x86_64-linux-gnu and /usr/local/cuda/lib64)
and checks, against whichever driver owns the GPU:

  nvml_*      NVML identity/PCI/PCIe/memory/clocks/pstate/util/fan/thermal/power
              telemetry plus SetPowerManagementLimit round trip (original restored)
  cuda_*      vec_add + FP64/INT32 + warp shuffle, pinned memory + multi-stream +
              events, stream-ordered alloc, managed memory + advise + prefetch,
              CUDA graph capture/replay/update, VMM, cross-process IPC (memory + event)
  rc_*        Xid-31 style illegal-address kernel in a child (cuCtxSynchronize must
              return 700), then fresh-process and surviving-parent compute
  hwmon_*     /sys/class/hwmon/hwmon*(name == nvdriver) channels (SKIP when module nvidia_rs is not loaded: stock)
  proc_*      /proc/driver/nvidia/version and gpus/<bdf>/power (fresh proc mount when
              the guest bind-mounts a stub over /proc/driver)

Prints GA10X_CORE_PARITY_PASS and exits 0 only if no non-optional check FAILs and every explicitly
requested lane ran: the power-limit opt-in (flag or GA10X_ALLOW_POWER_LIMIT_TEST=1) needs a power PASS.
Suspend/resume lanes (pm_test, rtcwake, RAM staging) were removed from this suite and live on a separate branch.
SKIP means a check did not run: the capability is absent (NOT_SUPPORTED, missing symbol) or
an opt-in is off (the power-limit round trip needs GA10X_ALLOW_POWER_LIMIT_TEST=1). A SKIP is not a PASS.
"""
import argparse
import array
import ctypes
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import traceback

DEFAULT_LIB_DIRS = ("/repo/target/stock-580.178.04/userspace", "/usr/lib/x86_64-linux-gnu", "/usr/lib64")
ILLEGAL_VA = 0xDEADBEEF0000
CUDA_ERROR_ILLEGAL_ADDRESS = 700
CUDA_ERROR_NOT_SUPPORTED = 801
NVML_NOT_SUPPORTED = 3
NVML_FUNCTION_NOT_FOUND = 13


class Skip(Exception):
    pass


def load_lib(name):
    try:
        return ctypes.CDLL(name)
    except OSError as first:
        for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") + list(DEFAULT_LIB_DIRS):
            p = os.path.join(d, name) if d else ""
            if p and os.path.exists(p):
                return ctypes.CDLL(p)
        raise first


# ----------------------------------------------------------------------------- CUDA
class CudaError(RuntimeError):
    def __init__(self, name, rc, msg):
        super().__init__(f"{name} failed: CUresult={rc} ({msg})")
        self.rc = rc


class CU:
    def __init__(self):
        self.lib = load_lib("libcuda.so.1")

    def has(self, name):
        return hasattr(self.lib, name)

    def raw(self, name, *args):
        return getattr(self.lib, name)(*args)

    def call(self, name, *args):
        rc = self.raw(name, *args)
        if rc:
            p = ctypes.c_char_p()
            self.lib.cuGetErrorName(rc, ctypes.byref(p))
            raise CudaError(name, rc, p.value.decode() if p.value else "?")
        return rc


def ptx_header_for_sm(maj, mn):
    sm = (maj, mn)
    if sm <= (7, 5):
        return "6.5", f"sm_{maj}{mn}"
    if sm == (8, 0):
        return "7.0", "sm_80"
    if sm <= (8, 6):
        return "7.5", f"sm_{maj}{mn}"
    if sm == (8, 7):
        return "7.6", "sm_87"
    if sm <= (9, 0):
        return "7.8", f"sm_{maj}{mn}"
    if sm == (10, 0):
        return "8.6", "sm_100"
    if sm == (12, 0):
        return "8.7", "sm_120"
    return "7.8", "sm_90"


PTX = r"""
.version @VER@
.target @TGT@
.address_size 64

.visible .entry vec_add(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u32 pn)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .f32 %f<4>; .reg .b64 %rd<8>;
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [pn];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DA;
    ld.param.u64 %rd1, [pa]; ld.param.u64 %rd2, [pb]; ld.param.u64 %rd3, [pc];
    mul.wide.u32 %rd4, %r4, 4;
    add.s64 %rd5, %rd1, %rd4; add.s64 %rd6, %rd2, %rd4; add.s64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5]; ld.global.f32 %f2, [%rd6];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;
DA:
    ret;
}

// pd[i] = i*1.5+0.5 (fma.rn.f64);  pi[i] = ((i*i) ^ 0x5bd1e995) + i  (u32 wrap)
.visible .entry mix(.param .u64 pdo, .param .u64 pio, .param .u32 pn)
{
    .reg .pred %p<2>; .reg .b32 %r<8>; .reg .f64 %fd<4>; .reg .b64 %rd<8>;
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [pn];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DB;
    ld.param.u64 %rd1, [pdo]; ld.param.u64 %rd2, [pio];
    cvt.rn.f64.u32 %fd1, %r4;
    mov.f64 %fd2, 0d3FF8000000000000;
    mov.f64 %fd3, 0d3FE0000000000000;
    fma.rn.f64 %fd1, %fd1, %fd2, %fd3;
    mul.wide.u32 %rd3, %r4, 8; add.s64 %rd4, %rd1, %rd3;
    st.global.f64 [%rd4], %fd1;
    mul.lo.u32 %r6, %r4, %r4;
    xor.b32 %r6, %r6, 0x5bd1e995;
    add.u32 %r6, %r6, %r4;
    mul.wide.u32 %rd5, %r4, 4; add.s64 %rd6, %rd2, %rd5;
    st.global.u32 [%rd6], %r6;
DB:
    ret;
}

// out[tid] = sum of tid over the warp (xor butterfly)
.visible .entry shfl_sum(.param .u64 po)
{
    .reg .b32 %r<8>; .reg .b64 %rd<4>;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %r1;
    shfl.sync.bfly.b32 %r3, %r2, 16, 0x1f, 0xffffffff; add.u32 %r2, %r2, %r3;
    shfl.sync.bfly.b32 %r3, %r2, 8, 0x1f, 0xffffffff;  add.u32 %r2, %r2, %r3;
    shfl.sync.bfly.b32 %r3, %r2, 4, 0x1f, 0xffffffff;  add.u32 %r2, %r2, %r3;
    shfl.sync.bfly.b32 %r3, %r2, 2, 0x1f, 0xffffffff;  add.u32 %r2, %r2, %r3;
    shfl.sync.bfly.b32 %r3, %r2, 1, 0x1f, 0xffffffff;  add.u32 %r2, %r2, %r3;
    ld.param.u64 %rd1, [po];
    mul.wide.u32 %rd2, %r1, 4; add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r2;
    ret;
}

.visible .entry inc_u32(.param .u64 pp, .param .u32 pn)
{
    .reg .pred %p<2>; .reg .b32 %r<8>; .reg .b64 %rd<5>;
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [pn];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DC;
    ld.param.u64 %rd1, [pp];
    mul.wide.u32 %rd2, %r4, 4; add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r6, [%rd3];
    add.u32 %r6, %r6, 1;
    st.global.u32 [%rd3], %r6;
DC:
    ret;
}

.visible .entry spin_inc_u32(.param .u64 pp, .param .u32 pn, .param .u64 pcyc)
{
    .reg .pred %p<3>; .reg .b32 %r<8>; .reg .b64 %rd<8>;
    ld.param.u64 %rd4, [pcyc];
    mov.u64 %rd5, %clock64;
SP:
    mov.u64 %rd6, %clock64;
    sub.u64 %rd7, %rd6, %rd5;
    setp.lt.u64 %p2, %rd7, %rd4;
    @%p2 bra SP;
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [pn];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DC;
    ld.param.u64 %rd1, [pp];
    mul.wide.u32 %rd2, %r4, 4; add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r6, [%rd3];
    add.u32 %r6, %r6, 1;
    st.global.u32 [%rd3], %r6;
DC:
    ret;
}

.visible .entry bad_write(.param .u64 pbad)
{
    .reg .b32 %r<2>; .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [pbad];
    mov.u32 %r1, 0xDEADBEEF;
    st.global.u32 [%rd1], %r1;
    ret;
}
"""


class CuMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class CuMemAllocFlags(ctypes.Structure):  # cuda.h CUmemAllocationProp.allocFlags: 8 bytes
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]
class CuMemAllocationProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int),
                ("location", CuMemLocation), ("win32HandleMetaData", ctypes.c_void_p),
                ("allocFlags", CuMemAllocFlags)]


assert ctypes.sizeof(CuMemAllocationProp) == 32, "CUmemAllocationProp must be 32 bytes"
class CuMemAccessDesc(ctypes.Structure):
    _fields_ = [("location", CuMemLocation), ("flags", ctypes.c_int)]


class IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_uint8 * 64)]


def ipc_handle_from_bytes(raw):
    if len(raw) != ctypes.sizeof(IpcHandle):
        raise ValueError(f"IPC handle must be {ctypes.sizeof(IpcHandle)} bytes, got {len(raw)}")
    h = IpcHandle()
    ctypes.memmove(ctypes.byref(h), raw, 64)
    return h


def u64(v):
    return ctypes.c_uint64(v)


def sz(v):
    return ctypes.c_size_t(v)


class Gpu:
    """One CUDA context on device 0 plus the JIT-ed test module."""

    def __init__(self):
        self.cu = CU()
        c = self.cu
        c.call("cuInit", 0)
        self.dev = ctypes.c_int()
        c.call("cuDeviceGet", ctypes.byref(self.dev), 0)
        mj, mn = ctypes.c_int(), ctypes.c_int()
        c.call("cuDeviceGetAttribute", ctypes.byref(mj), 75, self.dev)
        c.call("cuDeviceGetAttribute", ctypes.byref(mn), 76, self.dev)
        self.sm = (mj.value, mn.value)
        nb = ctypes.create_string_buffer(256)
        c.call("cuDeviceGetName", nb, 256, self.dev)
        self.name = nb.value.decode()
        self.ctx = ctypes.c_void_p()
        self._fn = {}
        c.call("cuCtxCreate_v2", ctypes.byref(self.ctx), 0, self.dev)
        try:
            ver, tgt = ptx_header_for_sm(*self.sm)
            self.ptx = PTX.replace("@VER@", ver).replace("@TGT@", tgt).encode("ascii") + b"\0"
            self.mod = ctypes.c_void_p()
            c.call("cuModuleLoadData", ctypes.byref(self.mod), self.ptx)
        except BaseException:
            c.raw("cuCtxDestroy_v2", self.ctx)  # keep the original error; nothing owns this context yet
            raise

    def fn(self, name):
        if name not in self._fn:
            f = ctypes.c_void_p()
            self.cu.call("cuModuleGetFunction", ctypes.byref(f), self.mod, name.encode())
            self._fn[name] = f
        return self._fn[name]

    def alloc(self, n):
        d = ctypes.c_uint64()
        self.cu.call("cuMemAlloc_v2", ctypes.byref(d), sz(n))
        return d

    def free(self, d):
        self.cu.call("cuMemFree_v2", d)

    def h2d(self, d, data):
        buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
        self.cu.call("cuMemcpyHtoD_v2", d, buf, sz(len(data)))

    def d2h(self, d, n):
        buf = ctypes.create_string_buffer(n)
        self.cu.call("cuMemcpyDtoH_v2", buf, d, sz(n))
        return buf.raw

    def launch(self, name, grid, block, stream, *vals):
        arr = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        self.cu.call("cuLaunchKernel", self.fn(name), grid, 1, 1, block, 1, 1, 0, stream, arr, None)

    def sync(self):
        self.cu.call("cuCtxSynchronize")

    def close(self):
        rc = self.cu.raw("cuCtxDestroy_v2", self.ctx)
        if rc:
            raise CudaError("cuCtxDestroy_v2", rc, "context teardown failed")


def _close_gpu(g, failing):
    """Close a healthy context; a teardown failure surfaces unless `failing` (another error is propagating)."""
    try:
        g.close()
    except Exception:
        if not failing:
            raise


def vec_add_check(g, n=65536):
    a = array.array("f", [float(i % 97) for i in range(n)])
    b = array.array("f", [float((i * 3) % 89) for i in range(n)])
    bufs = []
    c = array.array("f")
    try:
        for _ in range(3):
            bufs.append(g.alloc(n * 4))
        da, db, dc = bufs
        g.h2d(da, a.tobytes())
        g.h2d(db, b.tobytes())
        g.launch("vec_add", n // 256, 256, None, da, db, dc, ctypes.c_uint32(n))
        g.sync()
        c.frombytes(g.d2h(dc, n * 4))
    finally:
        errs = []
        for d in bufs:
            try:
                g.free(d)
            except Exception as e:
                errs.append(f"free raised {e}")
        if errs and sys.exc_info()[0] is None:
            raise RuntimeError(f"cleanup failed: {'; '.join(errs)}")
    bad = [i for i in range(n) if c[i] != a[i] + b[i]]
    if bad:
        raise RuntimeError(f"vec_add mismatch at {len(bad)} of {n} elements, first idx {bad[0]}: got {c[bad[0]]} want {a[bad[0]] + b[bad[0]]}")
    return f"n={n}"


# ----------------------------------------------------------------------------- CUDA checks
def check_vec_add(g):
    return vec_add_check(g)


def check_fp64_int32_shfl(g):
    n = 4096
    allocs = []
    try:
        dd = g.alloc(n * 8)
        allocs.append(dd)
        di = g.alloc(n * 4)
        allocs.append(di)
        g.launch("mix", n // 256, 256, None, dd, di, ctypes.c_uint32(n))
        g.sync()
        fd = array.array("d")
        fd.frombytes(g.d2h(dd, n * 8))
        iv = array.array("I")
        iv.frombytes(g.d2h(di, n * 4))
        M = 0xFFFFFFFF
        for i in range(n):
            wd = i * 1.5 + 0.5
            wi = ((((i * i) & M) ^ 0x5BD1E995) + i) & M
            if fd[i] != wd or iv[i] != wi:
                raise RuntimeError(f"mix mismatch at {i}: f64 {fd[i]!r} want {wd!r}; u32 {iv[i]:#x} want {wi:#x}")
        do = g.alloc(64 * 4)
        allocs.append(do)
        g.launch("shfl_sum", 1, 64, None, do)
        g.sync()
        sv = struct.unpack("<64I", g.d2h(do, 256))
        for t in range(64):
            want = 496 + 1024 * (t // 32)
            if sv[t] != want:
                raise RuntimeError(f"shfl.sync.bfly mismatch tid={t}: got {sv[t]} want {want}")
        return "fp64 fma, int32, shfl.sync.bfly.b32"
    finally:
        errs = []
        for p in allocs:
            try:
                g.free(p)
            except Exception as e:
                errs.append(f"free raised {e}")
        if errs and sys.exc_info()[0] is None:
            raise RuntimeError(f"cleanup failed: {'; '.join(errs)}")


def _cleanup_cuda(cleanup_errors, c, fn, *args):
    try:
        rc = c.raw(fn, *args)
        if rc:
            cleanup_errors.append(f"{fn} rc={rc}")
    except Exception as e:
        cleanup_errors.append(f"{fn} raised {e}")


def check_streams_pinned(g):
    c, n, S = g.cu, 1024, 4
    nb = n * 4
    streams, evs, d, src, dst = [], [], [], [], []
    big, pin_big, final = None, None, None
    try:
        for s in range(S):
            st = ctypes.c_void_p()
            c.call("cuStreamCreate", ctypes.byref(st), 1)  # CU_STREAM_NON_BLOCKING
            streams.append(st)
            ev = ctypes.c_void_p()
            c.call("cuEventCreate", ctypes.byref(ev), 0)
            evs.append(ev)
            d.append(g.alloc(nb))
            for lst in (src, dst):
                p = ctypes.c_void_p()
                c.call("cuMemHostAlloc", ctypes.byref(p), sz(nb), ctypes.c_uint(0))
                lst.append(p)
            ctypes.memmove(src[s], struct.pack(f"<{n}I", *[i + s * 1000 for i in range(n)]), nb)
            ctypes.memset(dst[s], 0, nb)
        big = g.alloc(nb * S)
        pin_big = ctypes.c_void_p()
        c.call("cuMemHostAlloc", ctypes.byref(pin_big), sz(nb * S), ctypes.c_uint(0))
        for s in range(S):
            c.call("cuMemcpyHtoDAsync_v2", d[s], src[s], sz(nb), streams[s])
            g.launch("inc_u32", n // 256, 256, streams[s], d[s], ctypes.c_uint32(n))
            c.call("cuEventRecord", evs[s], streams[s])
            c.call("cuMemcpyDtoHAsync_v2", dst[s], d[s], sz(nb), streams[s])
        final = ctypes.c_void_p()
        c.call("cuStreamCreate", ctypes.byref(final), 1)
        for s in range(S):  # cross-stream dependency through events
            c.call("cuStreamWaitEvent", final, evs[s], ctypes.c_uint(0))
            c.call("cuMemcpyDtoDAsync_v2", u64(big.value + s * nb), d[s], sz(nb), final)
        c.call("cuMemcpyDtoHAsync_v2", pin_big, big, sz(nb * S), final)
        for st in streams + [final]:
            c.call("cuStreamSynchronize", st)
        ms = ctypes.c_float()
        c.call("cuEventElapsedTime", ctypes.byref(ms), evs[0], evs[S - 1])
        allw = struct.unpack(f"<{n * S}I", ctypes.string_at(pin_big, nb * S))
        for s in range(S):
            want = [i + s * 1000 + 1 for i in range(n)]
            if list(struct.unpack(f"<{n}I", ctypes.string_at(dst[s], nb))) != want:
                raise RuntimeError(f"stream {s}: async D2H result mismatch")
            if list(allw[s * n:(s + 1) * n]) != want:
                raise RuntimeError(f"stream {s}: D2D gather result mismatch")
        return f"{S} streams, event_ms={ms.value:.3f}"
    finally:
        cleanup_errors = []
        for st in ([final] if final is not None else []) + streams:
            _cleanup_cuda(cleanup_errors, c, "cuStreamSynchronize", st)
            _cleanup_cuda(cleanup_errors, c, "cuStreamDestroy_v2", st)
        for ev in evs:
            _cleanup_cuda(cleanup_errors, c, "cuEventDestroy_v2", ev)
        for p in src + dst + ([pin_big] if pin_big is not None and pin_big.value else []):
            _cleanup_cuda(cleanup_errors, c, "cuMemFreeHost", p)
        for dbuf in d + ([big] if big is not None else []):
            try:
                g.free(dbuf)
            except Exception as e:
                cleanup_errors.append(f"free raised {e}")
        if cleanup_errors and sys.exc_info()[0] is None:
            raise RuntimeError(f"cleanup failed: {'; '.join(cleanup_errors)}")


def check_async_alloc(g):
    c = g.cu
    if not (c.has("cuMemAllocAsync") and c.has("cuMemFreeAsync")):
        raise Skip("cuMemAllocAsync/cuMemFreeAsync not exported by this libcuda")
    n = 4096
    st = ctypes.c_void_p()
    c.call("cuStreamCreate", ctypes.byref(st), 1)
    p = None
    pin = None
    try:
        alloc_p = ctypes.c_uint64()
        rc = c.raw("cuMemAllocAsync", ctypes.byref(alloc_p), sz(n * 4), st)
        if rc == CUDA_ERROR_NOT_SUPPORTED:
            raise Skip("stream-ordered allocator not supported (CUDA_ERROR_NOT_SUPPORTED)")
        if rc:
            raise CudaError("cuMemAllocAsync", rc, "unexpected")
        p = alloc_p
        c.call("cuMemsetD32Async", p, ctypes.c_uint(41), sz(n), st)
        g.launch("inc_u32", n // 256, 256, st, p, ctypes.c_uint32(n))
        pin_p = ctypes.c_void_p()
        c.call("cuMemHostAlloc", ctypes.byref(pin_p), sz(n * 4), ctypes.c_uint(0))
        pin = pin_p
        c.call("cuMemcpyDtoHAsync_v2", pin, p, sz(n * 4), st)
        c.call("cuMemFreeAsync", p, st)
        p = None
        c.call("cuStreamSynchronize", st)
        vals = set(struct.unpack(f"<{n}I", ctypes.string_at(pin, n * 4)))
        if vals != {42}:
            raise RuntimeError(f"cuMemAllocAsync buffer wrong: distinct values {sorted(vals)[:4]} want {{42}}")
        return "alloc/memset/kernel/D2H/free all stream-ordered"
    finally:
        cleanup_errors = []
        if p is not None:
            _cleanup_cuda(cleanup_errors, c, "cuMemFreeAsync", p, st)
        _cleanup_cuda(cleanup_errors, c, "cuStreamSynchronize", st)
        if pin is not None and pin.value:
            _cleanup_cuda(cleanup_errors, c, "cuMemFreeHost", pin)
        _cleanup_cuda(cleanup_errors, c, "cuStreamDestroy_v2", st)
        if cleanup_errors and sys.exc_info()[0] in (None, Skip):
            raise RuntimeError(f"cleanup failed: {'; '.join(cleanup_errors)}")


def check_managed(g):
    c = g.cu
    n = 65536
    nb = n * 4
    ptrs = []
    st = None
    try:
        for _ in range(3):
            p = ctypes.c_uint64()
            c.call("cuMemAllocManaged", ctypes.byref(p), sz(nb), ctypes.c_uint(1))
            ptrs.append(p)
        pa, pb, pc = ptrs
        A = (ctypes.c_float * n).from_address(pa.value)
        B = (ctypes.c_float * n).from_address(pb.value)
        for i in range(n):
            A[i] = float(i % 97)
            B[i] = float((i * 3) % 89)
        notes = []

        def soft(rc, what):
            if rc == CUDA_ERROR_NOT_SUPPORTED:
                notes.append(f"{what}=NOT_SUPPORTED")
            elif rc:
                raise CudaError(what, rc, "unexpected")

        dev_loc = CuMemLocation(1, g.dev.value)
        cpu_loc = CuMemLocation(2, 0)
        if c.has("cuMemAdvise_v2"):
            soft(c.raw("cuMemAdvise_v2", pa, sz(nb), 1, dev_loc), "advise READ_MOSTLY")
            soft(c.raw("cuMemAdvise_v2", pc, sz(nb), 3, dev_loc), "advise PREFERRED_LOCATION")
        else:
            soft(c.raw("cuMemAdvise", pa, sz(nb), 1, g.dev), "advise READ_MOSTLY")
            soft(c.raw("cuMemAdvise", pc, sz(nb), 3, g.dev), "advise PREFERRED_LOCATION")
        st = ctypes.c_void_p()
        c.call("cuStreamCreate", ctypes.byref(st), 1)

        def prefetch(p, to_dev):
            if c.has("cuMemPrefetchAsync_v2"):
                return c.raw("cuMemPrefetchAsync_v2", p, sz(nb), dev_loc if to_dev else cpu_loc, ctypes.c_uint(0), st)
            return c.raw("cuMemPrefetchAsync", p, sz(nb), ctypes.c_int(g.dev.value if to_dev else -1), st)

        for p in ptrs:
            soft(prefetch(p, True), "prefetch->GPU")
        g.launch("vec_add", n // 256, 256, st, pa, pb, pc, ctypes.c_uint32(n))
        g.launch("inc_u32", n // 256, 256, st, pb, ctypes.c_uint32(n))  # GPU write into B (bits of float; checked separately)
        soft(prefetch(pc, False), "prefetch->CPU")
        c.call("cuStreamSynchronize", st)
        C = (ctypes.c_float * n).from_address(pc.value)
        Bw = (ctypes.c_uint32 * n).from_address(pb.value)
        for i in range(n):  # every element: a migration bug on any page must fail
            want = float(i % 97) + float((i * 3) % 89)
            if C[i] != want:
                raise RuntimeError(f"managed vec_add mismatch at {i}: got {C[i]} want {want}")
            b0 = struct.unpack("<I", struct.pack("<f", float((i * 3) % 89)))[0] + 1
            if Bw[i] != b0:
                raise RuntimeError(f"managed GPU write not visible to CPU at {i}: got {Bw[i]:#x} want {b0:#x}")
        if notes:  # the data compare above passed, but advise/prefetch did not all run
            raise Skip("managed data ok, advise/prefetch not exercised: " + ", ".join(notes))
        return "advise/prefetch ok"
    finally:
        errs = []
        if st is not None and st.value:
            _cleanup_cuda(errs, c, "cuStreamSynchronize", st)
            _cleanup_cuda(errs, c, "cuStreamDestroy_v2", st)
        for p in ptrs:
            try:
                g.free(p)
            except Exception as e:
                errs.append(f"free raised {e}")
        if errs and sys.exc_info()[0] in (None, Skip):
            raise RuntimeError(f"cleanup failed: {'; '.join(errs)}")


def check_graph(g):
    c, n = g.cu, 1024
    bufs, graphs = [], []
    st = ex = None
    try:
        for _ in range(2):
            bufs.append(g.alloc(n * 4))  # tracked one by one so a failed second alloc still frees the first
        for b in bufs:
            g.h2d(b, bytes(n * 4))
        g.sync()  # pageable H2D may return before the DMA lands; the capture stream does not wait on the legacy stream
        st = ctypes.c_void_p()
        c.call("cuStreamCreate", ctypes.byref(st), 1)

        def capture(buf):
            c.call("cuStreamBeginCapture_v2", st, 0)  # GLOBAL
            gr = ctypes.c_void_p()
            try:
                g.launch("inc_u32", n // 256, 256, st, buf, ctypes.c_uint32(n))
            except BaseException:
                # leave capture mode so later checks can synchronize; keep the launch error
                c.raw("cuStreamEndCapture", st, ctypes.byref(gr))
                if gr.value:
                    graphs.append(gr)
                raise
            c.call("cuStreamEndCapture", st, ctypes.byref(gr))
            graphs.append(gr)
            return gr

        g1 = capture(bufs[0])
        ex = ctypes.c_void_p()
        c.call("cuGraphInstantiateWithFlags", ctypes.byref(ex), g1, ctypes.c_ulonglong(0))
        for _ in range(5):
            c.call("cuGraphLaunch", ex, st)
        c.call("cuStreamSynchronize", st)
        if set(struct.unpack(f"<{n}I", g.d2h(bufs[0], n * 4))) != {5}:
            raise RuntimeError("graph 5x replay: buffer A != 5")
        note = "5x replay ok"
        g2 = capture(bufs[1])
        info = ctypes.create_string_buffer(64)
        if c.has("cuGraphExecUpdate_v2"):
            rc = c.raw("cuGraphExecUpdate_v2", ex, g2, info)
            res = struct.unpack("<i", info.raw[:4])[0]
        elif c.has("cuGraphExecUpdate"):
            node = ctypes.c_void_p()
            res_c = ctypes.c_int()
            rc = c.raw("cuGraphExecUpdate", ex, g2, ctypes.byref(node), ctypes.byref(res_c))
            res = res_c.value
        else:
            rc, res = None, None
        if rc is None:
            raise Skip(note + ", no cuGraphExecUpdate: the exec update was not exercised")
        else:
            if rc or res:
                raise RuntimeError(f"cuGraphExecUpdate rc={rc} updateResult={res}")
            c.call("cuGraphLaunch", ex, st)
            c.call("cuStreamSynchronize", st)
            a = set(struct.unpack(f"<{n}I", g.d2h(bufs[0], n * 4)))
            b = set(struct.unpack(f"<{n}I", g.d2h(bufs[1], n * 4)))
            if a != {5} or b != {1}:
                raise RuntimeError(f"graph update relaunch wrong: A={sorted(a)[:3]} want 5, B={sorted(b)[:3]} want 1")
            note += ", exec update + relaunch ok"
        return note
    finally:
        errs = []
        if st is not None:
            _cleanup_cuda(errs, c, "cuStreamSynchronize", st)
        if ex is not None and ex.value:
            _cleanup_cuda(errs, c, "cuGraphExecDestroy", ex)
        for gr in graphs:
            _cleanup_cuda(errs, c, "cuGraphDestroy", gr)
        if st is not None and st.value:
            _cleanup_cuda(errs, c, "cuStreamDestroy_v2", st)
        for b in bufs:
            try:
                g.free(b)
            except Exception as e:
                errs.append(f"free raised {e}")
        if errs and sys.exc_info()[0] in (None, Skip):
            raise RuntimeError(f"cleanup failed: {'; '.join(errs)}")


def check_vmm(g):
    c = g.cu
    prop = CuMemAllocationProp()
    prop.type = 1  # PINNED
    prop.location = CuMemLocation(1, g.dev.value)
    gran = ctypes.c_size_t()
    c.call("cuMemGetAllocationGranularity", ctypes.byref(gran), ctypes.byref(prop), 0)
    size = max(gran.value, 2 << 20)
    h = ctypes.c_uint64()
    va = ctypes.c_uint64()
    have_h = have_va = mapped = False
    try:
        c.call("cuMemCreate", ctypes.byref(h), sz(size), ctypes.byref(prop), ctypes.c_ulonglong(0))
        have_h = True
        c.call("cuMemAddressReserve", ctypes.byref(va), sz(size), sz(gran.value), u64(0), ctypes.c_ulonglong(0))
        have_va = True
        c.call("cuMemMap", va, sz(size), sz(0), h, ctypes.c_ulonglong(0))
        mapped = True
        acc = CuMemAccessDesc(CuMemLocation(1, g.dev.value), 3)
        c.call("cuMemSetAccess", va, sz(size), ctypes.byref(acc), sz(1))
        n = 1024
        g.h2d(va, struct.pack(f"<{n}I", *range(n)))
        g.launch("inc_u32", n // 256, 256, None, va, ctypes.c_uint32(n))
        g.sync()
        if list(struct.unpack(f"<{n}I", g.d2h(va, n * 4))) != [i + 1 for i in range(n)]:
            raise RuntimeError("VMM mapped buffer: kernel write/readback mismatch")
        return f"granularity={gran.value >> 10}KiB size={size >> 20}MiB"
    finally:
        errs = []
        if mapped:
            _cleanup_cuda(errs, c, "cuMemUnmap", va, sz(size))
        if have_h:
            _cleanup_cuda(errs, c, "cuMemRelease", h)
        if have_va:
            _cleanup_cuda(errs, c, "cuMemAddressFree", va, sz(size))
        if errs and sys.exc_info()[0] is None:
            raise RuntimeError(f"cleanup failed: {'; '.join(errs)}")


def run_child(args, timeout=120):
    return subprocess.run([sys.executable, os.path.abspath(__file__), "--child"] + args,
                          capture_output=True, text=True, timeout=timeout)


def tail(cp):
    return ((cp.stdout or "") + (cp.stderr or "")).strip()[-800:]


IPC_PRE_INCS = 1  # parent-side increment the child must observe through the imported event
IPC_SPIN_CYCLES = 6_000_000_000  # keeps that kernel running (seconds) while the child starts, so only the imported-event wait orders the child


def check_ipc(g):
    c, n = g.cu, 1024
    d, ev = None, None
    try:
        d = g.alloc(n * 4)
        g.h2d(d, struct.pack(f"<{n}I", *[i * 7 + 3 for i in range(n)]))
        g.sync()
        mh = IpcHandle()
        c.call("cuIpcGetMemHandle", ctypes.byref(mh), d)
        ev = ctypes.c_void_p()
        c.call("cuEventCreate", ctypes.byref(ev), ctypes.c_uint(0x6))  # INTERPROCESS | DISABLE_TIMING
        eh = IpcHandle()
        c.call("cuIpcGetEventHandle", ctypes.byref(eh), ev)
        # producer work queued BEFORE the event is recorded and NOT synchronized here: the child's imported-event
        # wait is the only thing that orders its read after these increments. The child is spawned after the
        # record, so the event is recorded when it opens it.
        g.launch("spin_inc_u32", n // 256, 256, None, d, ctypes.c_uint32(n), ctypes.c_uint64(IPC_SPIN_CYCLES))
        c.call("cuEventRecord", ev, None)
        cp = run_child(["ipc", "--mem-handle", bytes(mh.reserved).hex(), "--evt-handle", bytes(eh.reserved).hex()])
        if cp.returncode != 0 or "IPC_CHILD_OK" not in cp.stdout:
            kind = "IPC check INCONCLUSIVE (timing, not an ordering bug)" if "INCONCLUSIVE" in tail(cp) else "IPC child failed"
            raise RuntimeError(f"{kind} rc={cp.returncode}: {tail(cp)}")
        got = list(struct.unpack(f"<{n}I", g.d2h(d, n * 4)))
        if got != [i * 7 + 3 + IPC_PRE_INCS + 1 for i in range(n)]:
            raise RuntimeError("parent did not observe the child's write through the IPC mapping")
        return ("cuIpcGet/OpenMemHandle + Get/OpenEventHandle across child; does NOT prove the imported-event wait "
                "orders the child's read (only that the handles open and the writes are visible)")
    finally:
        errs = []
        if ev is not None and ev.value:
            _cleanup_cuda(errs, c, "cuEventDestroy_v2", ev)
        if d is not None:
            try:
                g.free(d)
            except Exception as e:
                errs.append(f"free raised {e}")
        if errs and sys.exc_info()[0] is None:
            raise RuntimeError(f"cleanup failed: {'; '.join(errs)}")


def check_rc_fault_and_recovery(g):
    cp = run_child(["rc-fault"], timeout=180)
    if cp.returncode != 0 or "RC_FAULT_700" not in cp.stdout:
        raise RuntimeError(f"fault child did not get CUDA_ERROR_ILLEGAL_ADDRESS(700) cleanly: rc={cp.returncode}: {tail(cp)}")
    cp2 = run_child(["vec-add"])
    if cp2.returncode != 0 or "VEC_ADD_CHILD_OK" not in cp2.stdout:
        raise RuntimeError(f"fresh process vec_add after Xid31 failed rc={cp2.returncode}: {tail(cp2)}")
    vec_add_check(g)  # long-lived parent context must be unaffected by another process's RC
    return "child 700 -> fresh process ok -> parent context ok"


# ----------------------------------------------------------------------------- NVML
class NvmlPci(ctypes.Structure):
    _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint),
                ("busId", ctypes.c_char * 32)]


class NvmlMem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class NvmlMem2(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class NvmlBar1(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class NvmlUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class NvmlError(RuntimeError):
    def __init__(self, name, rc, msg):
        super().__init__(f"{name} failed: nvmlReturn={rc} ({msg})")
        self.rc = rc


class Nvml:
    def __init__(self):
        self.lib = load_lib("libnvidia-ml.so.1")
        self.call("nvmlInit_v2")
        self.h = ctypes.c_void_p()
        try:
            self.call("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(0), ctypes.byref(self.h))
        except BaseException:
            self.raw("nvmlShutdown")  # keep the original error
            raise

    def shutdown(self):
        rc = self.raw("nvmlShutdown")
        if rc:
            raise NvmlError("nvmlShutdown", rc, "teardown failed")

    def raw(self, name, *a):
        return getattr(self.lib, name)(*a)

    def call(self, name, *a):
        rc = self.raw(name, *a)
        if rc:
            self.lib.nvmlErrorString.restype = ctypes.c_char_p
            raise NvmlError(name, rc, (self.lib.nvmlErrorString(rc) or b"?").decode())

    def opt(self, name, *a):
        """False when the GPU/driver does not support the query; other errors raise."""
        try:
            getattr(self.lib, name)
        except AttributeError:
            return False
        rc = self.raw(name, *a)
        if rc in (NVML_NOT_SUPPORTED, NVML_FUNCTION_NOT_FOUND):
            return False
        if rc:
            self.lib.nvmlErrorString.restype = ctypes.c_char_p
            raise NvmlError(name, rc, (self.lib.nvmlErrorString(rc) or b"?").decode())
        return True

    def uint(self, name, *pre, required=True):
        v = ctypes.c_uint()
        fn = self.call if required else self.opt
        r = fn(name, self.h, *pre, ctypes.byref(v))
        return v.value if (required or r) else None

    def string(self, name, size=96, required=True):
        b = ctypes.create_string_buffer(size)
        fn = self.call if required else self.opt
        r = fn(name, self.h, b, ctypes.c_uint(size))
        return b.value.decode() if (required or r) else None


def skip_if_unsupported(note, missing):
    """A row whose sub-query answered NOT_SUPPORTED did not run that part: SKIP with the reason, never PASS."""
    if missing:
        raise Skip(f"{note} NOT_SUPPORTED: {', '.join(missing)} (not checked)")
    return note


def check_nvml_identity(nv, st):
    name = nv.string("nvmlDeviceGetName")
    if not name:
        raise RuntimeError("empty GPU name")
    uuid = nv.string("nvmlDeviceGetUUID")
    if not uuid.startswith("GPU-"):
        raise RuntimeError(f"UUID {uuid!r} does not start with GPU-")
    pci = NvmlPci()
    nv.call("nvmlDeviceGetPciInfo_v3", nv.h, ctypes.byref(pci))
    busid = pci.busId.decode()
    if not busid or pci.pciDeviceId & 0xFFFF != 0x10DE:
        raise RuntimeError(f"bad PCI info busId={busid!r} pciDeviceId={pci.pciDeviceId:#x}")
    b = ctypes.create_string_buffer(80)
    nv.call("nvmlSystemGetDriverVersion", b, ctypes.c_uint(80))
    drv = b.value.decode()
    vbios = nv.string("nvmlDeviceGetVbiosVersion", 32, required=False)
    gsp = None
    gb = ctypes.create_string_buffer(80)
    if nv.opt("nvmlDeviceGetGspFirmwareVersion", nv.h, gb):
        gsp = gb.value.decode()
    st.update(busid=busid, domain=pci.domain, bus=pci.bus, device=pci.device, nvml_name=name)
    note = f"{name} {uuid} pci={busid} (dom={pci.domain:#x} bus={pci.bus:#x} dev={pci.device:#x}) drv={drv}"
    if vbios is not None:
        note += f" vbios={vbios}"
    if gsp is not None:
        note += f" gsp_fw={gsp}"
    return skip_if_unsupported(note, [n for n, v in (("vbios_version", vbios), ("gsp_firmware_version", gsp)) if v is None])


def check_nvml_pcie(nv, st):
    vals = {k: nv.uint(f, required=False) for k, f in (
        ("gen", "nvmlDeviceGetCurrPcieLinkGeneration"), ("width", "nvmlDeviceGetCurrPcieLinkWidth"),
        ("max_gen", "nvmlDeviceGetMaxPcieLinkGeneration"), ("max_width", "nvmlDeviceGetMaxPcieLinkWidth"))}
    missing = [k for k, v in vals.items() if v is None]
    for k, v in vals.items():
        if v is not None and v == 0:
            raise RuntimeError(f"PCIe {k}=0")
    for cur, top in (("gen", "max_gen"), ("width", "max_width")):
        if vals[cur] and vals[top] and vals[cur] > vals[top]:
            raise RuntimeError(f"current {cur} {vals[cur]} > {top} {vals[top]}")
    return skip_if_unsupported(" ".join(f"{k}={v}" for k, v in vals.items() if v is not None), missing)


# nvmlMemory_v2_t: the sources disagree on whether `used` contains `reserved` (stock 580 nvidia-smi capture
# reports/vfio-guest-0000_3d_00_0-stock.log: Total 32768, Reserved 274, Used 0, Free 32495 MiB adds up as
# reserved + used + free; a CUDA 13 nvml.h reading says used includes reserved). Either reading is accepted:
# reserved + used + free ~ total, or used >= reserved and used + free ~ total (and reserved <= total).
# nvidia-smi prints whole MiB: allow 2 MiB.
MEM_V2_TOLERANCE = 2 << 20


def memory_v2_consistent(total, reserved, used, free):
    if total <= 0 or reserved > total:
        return False
    near = lambda v: abs(v - total) <= MEM_V2_TOLERANCE
    # reading 1: total = reserved + used + free; reading 2: used already includes reserved (so used >= reserved)
    return near(reserved + used + free) or (used >= reserved and near(used + free))


def check_nvml_memory(nv, st):
    m = NvmlMem()
    nv.call("nvmlDeviceGetMemoryInfo", nv.h, ctypes.byref(m))
    if not (m.total > 0 and m.used + m.free <= m.total + (1 << 20) and m.used <= m.total):
        raise RuntimeError(f"inconsistent memory total={m.total} used={m.used} free={m.free}")
    note = f"fb_total={m.total >> 20}MiB used={m.used >> 20}MiB free={m.free >> 20}MiB"
    missing = []
    m2 = NvmlMem2()
    m2.version = ctypes.sizeof(NvmlMem2) | (2 << 24)
    if nv.opt("nvmlDeviceGetMemoryInfo_v2", nv.h, ctypes.byref(m2)):
        if not memory_v2_consistent(m2.total, m2.reserved, m2.used, m2.free):
            raise RuntimeError(f"inconsistent memory v2 total={m2.total} reserved={m2.reserved} used={m2.used} free={m2.free}")
        note += f" v2(reserved={m2.reserved >> 20}MiB)"
    else:
        missing.append("memory_v2")
    b = NvmlBar1()
    if nv.opt("nvmlDeviceGetBAR1MemoryInfo", nv.h, ctypes.byref(b)):
        if b.total == 0 or b.used > b.total or b.free > b.total:
            raise RuntimeError(f"inconsistent BAR1 total={b.total} used={b.used} free={b.free}")
        note += f" bar1_total={b.total >> 20}MiB bar1_used={b.used >> 20}MiB"
    else:
        missing.append("bar1")
    return skip_if_unsupported(note, missing)


def check_nvml_clocks_pstate_util(nv, st):
    parts, missing = [], []
    for nm, t in (("graphics", 0), ("sm", 1), ("mem", 2), ("video", 3)):
        cur = nv.uint("nvmlDeviceGetClockInfo", ctypes.c_int(t), required=False)
        mx = nv.uint("nvmlDeviceGetMaxClockInfo", ctypes.c_int(t), required=False)
        if cur is not None and mx and cur > mx + 50:
            raise RuntimeError(f"{nm} clock {cur} MHz above max {mx} MHz")
        parts.append(f"{nm}={cur}/{mx}MHz")
        if cur is None and nm != "video":
            raise RuntimeError(f"nvmlDeviceGetClockInfo({nm}) not supported")
        if cur is None:
            missing.append(f"{nm}_clock")
        elif mx is None:
            missing.append(f"max_{nm}_clock")
    ps = ctypes.c_int()
    if nv.opt("nvmlDeviceGetPerformanceState", nv.h, ctypes.byref(ps)):
        if not 0 <= ps.value <= 15:  # 32 is NVML_PSTATE_UNKNOWN
            raise RuntimeError(f"performance state {ps.value} is not P0..P15")
        parts.append(f"pstate=P{ps.value}")
    else:
        missing.append("pstate")
    u = NvmlUtil()
    nv.call("nvmlDeviceGetUtilizationRates", nv.h, ctypes.byref(u))
    if u.gpu > 100 or u.memory > 100:
        raise RuntimeError(f"utilization out of range gpu={u.gpu} mem={u.memory}")
    parts.append(f"util gpu={u.gpu}% mem={u.memory}%")
    fan = nv.uint("nvmlDeviceGetFanSpeed", required=False)
    if fan is not None and fan > 100:
        raise RuntimeError(f"fan speed {fan}% out of range")
    parts.append(f"fan={fan}%" if fan is not None else "fan=NOT_SUPPORTED(informational, not a SKIP)")
    return skip_if_unsupported(" ".join(parts), missing)


def check_nvml_thermal(nv, st):
    t = nv.uint("nvmlDeviceGetTemperature", ctypes.c_int(0))
    if not 0 < t < 120:
        raise RuntimeError(f"GPU temperature {t} C implausible")
    parts, missing = [f"temp={t}C"], []
    for nm, k in (("shutdown", 0), ("slowdown", 1), ("gpu_max", 3)):
        v = nv.uint("nvmlDeviceGetTemperatureThreshold", ctypes.c_int(k), required=False)
        if v is None:
            missing.append(f"{nm}_threshold")
        else:
            parts.append(f"{nm}={v}C")
        if v is not None and not 30 < v < 150:
            raise RuntimeError(f"temperature threshold {nm}={v} implausible")
    return skip_if_unsupported(" ".join(parts), missing)


def cuda_ordinal0_busid(cu):
    """PCI address of CUDA device 0 (CUDA and NVML pick their device 0 independently)."""
    cu.call("cuInit", 0)
    dev = ctypes.c_int()
    cu.call("cuDeviceGet", ctypes.byref(dev), 0)
    buf = ctypes.create_string_buffer(32)
    cu.call("cuDeviceGetPCIBusId", buf, 32, dev)
    return buf.value.decode()


def require_same_gpu(st, cuda_busid):
    nvml_busid = st.get("busid", "")
    if not nvml_busid or bdf_key(cuda_busid) != bdf_key(nvml_busid):
        raise RuntimeError(f"CUDA device 0 is {cuda_busid!r} but NVML index 0 is {nvml_busid!r}: not the same GPU")
    return None


def check_nvml_power(nv, st):
    use = nv.uint("nvmlDeviceGetPowerUsage", required=False)
    if use is not None and use > 2_000_000:  # mW: 2 kW is beyond any board
        raise RuntimeError(f"power usage {use} mW implausible")
    mn, mx = ctypes.c_uint(), ctypes.c_uint()
    if use is None or not nv.opt("nvmlDeviceGetPowerManagementLimitConstraints", nv.h, ctypes.byref(mn), ctypes.byref(mx)):
        raise Skip(f"usage={use} NOT_SUPPORTED: power usage or limit constraints (not checked)")
    lim = nv.uint("nvmlDeviceGetPowerManagementLimit", required=False)
    enf = nv.uint("nvmlDeviceGetEnforcedPowerLimit", required=False)
    orig = lim if lim is not None else enf
    if orig is None:
        raise Skip(f"usage={use}mW constraints=[{mn.value},{mx.value}] limit=NOT_SUPPORTED: no set/readback round trip")
    src_name = "limit" if lim is not None else "enforced(limit=NOT_SUPPORTED)"
    if not (0 < mn.value <= orig <= mx.value):
        raise RuntimeError(f"power {src_name} {orig} mW outside constraints [{mn.value}, {mx.value}]")
    note = f"usage={use}mW {src_name}={orig}mW constraints=[{mn.value},{mx.value}]"
    target = max(mn.value, orig - 2000)
    if abs(target - orig) <= 1000:  # too close to the minimum for a distinguishable step: try upward
        target = min(mx.value, orig + 2000)
    if abs(target - orig) <= 1000 or lim is None or os.environ.get("GA10X_ALLOW_POWER_LIMIT_TEST") != "1":
        # the readback tolerance is 1000 mW: a smaller step cannot be told apart from a no-op setter
        reason = "range<=1000mW" if abs(target - orig) <= 1000 else ("no_pm_limit" if lim is None else "read-only")
        raise Skip(note + f" set=skipped({reason}): no set/readback round trip")
    require_same_gpu(st, cuda_ordinal0_busid(CU()))  # never mutate a GPU other than the compute target
    err, changed = None, True  # changed: the setter took effect (or its status is unknown); a failing setter that left the original limit needs no restore
    try:
        rc = nv.raw("nvmlDeviceSetPowerManagementLimit", nv.h, ctypes.c_uint(target))
        if rc == NVML_NOT_SUPPORTED:
            changed = False
            raise Skip(note + " set=NOT_SUPPORTED: no set/readback round trip")
        if rc:
            try:  # a failing status does not prove the limit stayed: nothing to restore only if it reads back as the original
                changed = nv.uint("nvmlDeviceGetPowerManagementLimit") != orig
            except Exception:
                changed = True
            raise NvmlError("nvmlDeviceSetPowerManagementLimit", rc, "unexpected")
        now = nv.uint("nvmlDeviceGetPowerManagementLimit")
        if abs(now - target) > 1000 or now == orig:
            raise RuntimeError(f"after set {target} mW the limit reads {now} mW (original {orig} mW)")
        note += f" set {target}mW verified"
    except Exception as e:  # Skip included: the finally restores the original limit, then it is re-raised
        err = e
    finally:
        if changed:
            r2 = nv.raw("nvmlDeviceSetPowerManagementLimit", nv.h, ctypes.c_uint(orig))
            try:
                back = nv.uint("nvmlDeviceGetPowerManagementLimit")
            except Exception as e:  # keep the restore status and the first error in the report
                raise RuntimeError(f"cannot read back the power limit after restore (want {orig} mW, restore rc={r2}): {e} (original error: {err})") from e
            if r2 or back != orig:
                raise RuntimeError(f"FAILED TO RESTORE power limit: want {orig} mW restore rc={r2} got {back} mW (original error: {err})")
    if err:
        raise err
    return note + f", restored {orig}mW"


# ----------------------------------------------------------------------------- hwmon / procfs
def bdf_key(s):
    return s.lower()[-12:]


def find_hwmon(bdf="", root="/sys/class/hwmon"):
    """The nvdriver hwmon node; when the tested PCI address is known it must be the node of THAT device."""
    for d in sorted(glob.glob(os.path.join(root, "hwmon*"))):
        try:
            if open(os.path.join(d, "name")).read().strip() != "nvdriver":
                continue
            if bdf and bdf_key(os.path.basename(os.path.realpath(os.path.join(d, "device")))) != bdf_key(bdf):
                continue
            return d
        except OSError:
            pass
    return None


def nvdriver_loaded(root="/sys/bus/pci/drivers"):
    """Only the Rust driver registers the `nvdriver` hwmon node; stock nvidia.ko does not. The PCI driver name is the
    marker: the guest runner bind-mounts a stub over /sys/module (nvidia, nvidia_uvm only), so that path cannot be used."""
    return os.path.isdir(os.path.join(root, "nvidia_rs"))


def check_hwmon_if_nvdriver(nv, st):
    if not nvdriver_loaded():
        raise Skip("stock driver: it registers no `nvdriver` hwmon node")
    return check_hwmon(nv, st)


def check_hwmon(nv, st):
    bdf = st.get("busid", "")
    d = find_hwmon(bdf)
    if not d and not os.path.isdir("/sys/class/hwmon"):
        raise Skip("kernel has no hwmon class (CONFIG_HWMON off): nvidia_rs compiles its hwmon node out")
    if not d:
        raise RuntimeError("no /sys/class/hwmon/hwmon* with name == nvdriver" + (f" bound to {bdf}" if bdf else ""))

    def rd(f):
        try:
            return open(os.path.join(d, f)).read().strip()
        except OSError as e:
            raise RuntimeError(f"{d}/{f}: {e}") from e

    ints = {f: int(rd(f)) for f in ("temp1_input", "temp1_max", "temp1_crit", "power1_average", "power1_cap",
                                    "in0_input", "gpc_clock_mhz", "mem_clock_mhz", "gpu_util_pct", "mem_util_pct")}
    pstate = rd("pstate")
    if not re.fullmatch(r"P(?:\d|1[0-5])", pstate):
        raise RuntimeError(f"pstate {pstate!r} is not P0..P15")
    for f in ("power1_average", "in0_input", "gpc_clock_mhz", "mem_clock_mhz"):
        if ints[f] < 0:
            raise RuntimeError(f"{f}={ints[f]} negative")
    if not 0 < ints["temp1_input"] < 120000:
        raise RuntimeError(f"temp1_input={ints['temp1_input']} mC implausible")
    for f in ("temp1_max", "temp1_crit", "power1_cap"):
        if ints[f] <= 0:
            raise RuntimeError(f"{f}={ints[f]} not positive")
    if ints["temp1_crit"] < ints["temp1_max"]:
        raise RuntimeError(f"temp1_crit {ints['temp1_crit']} < temp1_max {ints['temp1_max']}")
    for f in ("gpu_util_pct", "mem_util_pct"):
        if not 0 <= ints[f] <= 100:
            raise RuntimeError(f"{f}={ints[f]} out of range")
    note = " ".join(f"{k}={v}" for k, v in ints.items()) + f" pstate={pstate}"
    if nv is not None:
        t = nv.uint("nvmlDeviceGetTemperature", ctypes.c_int(0))
        if abs(t - ints["temp1_input"] / 1000) > 15:
            raise RuntimeError(f"hwmon temp {ints['temp1_input'] / 1000}C disagrees with NVML {t}C by >15C")
        note += f" nvml_temp={t}C"
    return note


class ProcView:
    """Yields a directory whose driver/nvidia tree shows the module's real procfs entries."""

    def __enter__(self):
        self.mnt = None
        if os.path.isfile("/proc/driver/nvidia/version"):
            self.root = "/proc"
            return self
        self.mnt = tempfile.mkdtemp(prefix="procview.")
        try:
            r = subprocess.run(["mount", "-t", "proc", "proc", self.mnt], capture_output=True, text=True)
        except OSError as e:  # mount missing: __exit__ never runs after a failed __enter__
            r = subprocess.CompletedProcess([], 127, "", str(e))
        if r.returncode:
            os.rmdir(self.mnt)
            self.mnt = None
            raise RuntimeError(f"/proc/driver/nvidia missing and fresh proc mount failed: {r.stderr.strip()}")
        self.root = self.mnt
        return self

    def __exit__(self, *exc):
        if self.mnt:
            u = subprocess.run(["umount", self.mnt], capture_output=True, text=True)
            if u.returncode:
                # still mounted: do not rmdir under a live mount; always report it
                msg = f"umount {self.mnt} failed rc={u.returncode}: {u.stderr.strip()}"
                if exc[0] is None:
                    raise RuntimeError(msg)
                print(f"WARNING: {msg} (another error is propagating)", file=sys.stderr, flush=True)
                return
            try:
                os.rmdir(self.mnt)
            except OSError as e:
                if exc[0] is None:
                    raise RuntimeError(f"rmdir {self.mnt} failed: {e}") from e


def check_proc(nv, st):
    with ProcView() as pv:
        base = os.path.join(pv.root, "driver/nvidia")
        ver = open(os.path.join(base, "version")).read()
        if "NVRM version" not in ver:
            raise RuntimeError(f"{base}/version lacks 'NVRM version': {ver[:200]!r}")
        gpus = sorted(os.listdir(os.path.join(base, "gpus")))
        bdf = st.get("busid", "").lower()
        bdf = bdf[-12:] if len(bdf) >= 12 else bdf
        want = f"{st['domain']:04x}:{st['bus']:02x}:{st['device']:02x}.0" if "domain" in st else bdf
        pick = next((g for g in gpus if g.lower() == want), None)
        if pick is None:
            raise RuntimeError(f"no gpus/<bdf> dir for {want} (have {gpus})")
        power = open(os.path.join(base, "gpus", pick, "power")).read()
        if "Runtime D3 status" not in power:
            raise RuntimeError(f"gpus/{pick}/power lacks 'Runtime D3 status':\n{power[:400]}")
        d3 = next(l for l in power.splitlines() if l.startswith("Runtime D3 status")).split(":", 1)[1].strip()
    return f"version ok (via {pv.root}); {pick}/power Runtime D3 status={d3}"


# ----------------------------------------------------------------------------- PM
# ----------------------------------------------------------------------------- children
def child_main(args):
    if args.mode == "vec-add":
        g = Gpu()
        failing = True
        try:
            vec_add_check(g, 16384)
            failing = False
        finally:
            _close_gpu(g, failing)
        print("VEC_ADD_CHILD_OK", flush=True)
    elif args.mode == "rc-fault":
        g = Gpu()
        vec_add_check(g, 4096)  # healthy before the fault
        g.launch("bad_write", 1, 1, None, u64(ILLEGAL_VA))
        rc = g.cu.raw("cuCtxSynchronize")
        g.cu.raw("cuCtxDestroy_v2", g.ctx)  # the faulted context's teardown status is expected to be unusable; the 700 above is the result
        print(f"RC_FAULT_RESULT: cuCtxSynchronize={rc}", flush=True)
        if rc != CUDA_ERROR_ILLEGAL_ADDRESS:
            sys.exit(3)
        print("RC_FAULT_700", flush=True)
    elif args.mode == "ipc":
        g = Gpu()
        c, n = g.cu, 1024
        p, ev = ctypes.c_uint64(), ctypes.c_void_p()
        opened_mem = False
        try:
            mh = ipc_handle_from_bytes(bytes.fromhex(args.mem_handle))
            eh = ipc_handle_from_bytes(bytes.fromhex(args.evt_handle))
            c.lib.cuIpcOpenMemHandle_v2.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), IpcHandle, ctypes.c_uint
            ]
            c.call("cuIpcOpenMemHandle_v2", ctypes.byref(p), mh, ctypes.c_uint(1))
            opened_mem = True
            c.lib.cuIpcOpenEventHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), IpcHandle]
            c.call("cuIpcOpenEventHandle", ctypes.byref(ev), eh)
            # the wait only proves ordering if the event is still pending when we get here
            qrc = c.raw("cuEventQuery", ev)
            if qrc not in (0, 600):  # 600 = CUDA_ERROR_NOT_READY, the expected "still pending"
                raise CudaError("cuEventQuery", qrc, "event query failed")
            if qrc == 0:
                raise RuntimeError("child: INCONCLUSIVE, imported event already complete before the wait (child start outlasted IPC_SPIN_CYCLES); raise it")
            c.call("cuEventSynchronize", ev)  # must order this process after the parent's queued increments
            want = [i * 7 + 3 + IPC_PRE_INCS for i in range(n)]
            if list(struct.unpack(f"<{n}I", g.d2h(p, n * 4))) != want:
                raise RuntimeError("child: IPC buffer read before the parent's queued work finished (imported event wait did not order)")
            g.launch("inc_u32", n // 256, 256, None, p, ctypes.c_uint32(n))
            g.sync()
        finally:
            errs = []
            if ev.value:
                _cleanup_cuda(errs, c, "cuEventDestroy_v2", ev)
            if opened_mem:
                _cleanup_cuda(errs, c, "cuIpcCloseMemHandle", p)
            try:
                g.close()
            except Exception as e:
                errs.append(str(e))
            if errs and sys.exc_info()[0] is None:
                raise RuntimeError(f"cleanup failed: {'; '.join(errs)}")
        print("IPC_CHILD_OK", flush=True)


# ----------------------------------------------------------------------------- driver
class Runner:
    def __init__(self):
        self.rows = []

    def run(self, name, fn, *a, optional=False):
        t0 = time.time()
        try:
            detail, status = fn(*a), "PASS"
        except Skip as e:
            detail, status = str(e), "SKIP"
        except Exception as e:
            detail, status = f"{type(e).__name__}: {e}", "FAIL"
            if os.environ.get("GA10X_TRACE"):
                detail += "\n" + traceback.format_exc()
        self.rows.append((name, status, optional))
        print(f"CHECK {name}: {status} ({time.time() - t0:.1f}s) {detail}", flush=True)

    def failed(self):
        return [n for n, s, opt in self.rows if s == "FAIL" and not opt]


def unrun_requested(rows, args):
    """Lanes the caller asked for that produced no PASS: a run that never set the limit is not a pass."""
    st = {}
    for n, s, _ in rows:
        st.setdefault(n, []).append(s)
    out = []
    if (args.allow_power_limit_test or os.environ.get("GA10X_ALLOW_POWER_LIMIT_TEST") == "1") and "PASS" not in st.get("nvml_power_limit_roundtrip", []):
        out.append("nvml_power_limit_roundtrip_requested_not_run")
    return out


def in_vm(cpuinfo="/proc/cpuinfo"):
    """True when the x86 `hypervisor` CPU flag is set (a guest). Unreadable or flagless means not a VM."""
    try:
        with open(cpuinfo) as f:
            return any(l.startswith("flags") and "hypervisor" in l.split(":", 1)[-1].split() for l in f)
    except OSError:
        return False


def require_vm():
    """The suite runs an illegal-address fault and can set the power limit: it must never reach a host GPU by accident."""
    if not in_vm():
        sys.exit("ga10x_core_parity: refusing to run outside a VM (no `hypervisor` flag in /proc/cpuinfo): "
                 "it triggers a GPU illegal-address fault and must only run in the disposable guest")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-power-limit-test", action="store_true",
                    help="allow mutating NVML power limit round-trip test")
    ap.add_argument("--child", dest="mode", choices=("vec-add", "rc-fault", "ipc"), help=argparse.SUPPRESS)
    ap.add_argument("--mem-handle", help=argparse.SUPPRESS)
    ap.add_argument("--evt-handle", help=argparse.SUPPRESS)
    args = ap.parse_args()
    require_vm()
    if args.allow_power_limit_test:
        os.environ["GA10X_ALLOW_POWER_LIMIT_TEST"] = "1"
    if args.mode == "ipc" and not (args.mem_handle and args.evt_handle):
        ap.error("--child ipc needs --mem-handle and --evt-handle")
    if args.mode:
        child_main(args)
        return 0

    r, st = Runner(), {}
    nv = None
    try:
        nv = Nvml()
    except Exception as e:
        r.rows.append(("nvml_init", "FAIL", False))
        print(f"CHECK nvml_init: FAIL {type(e).__name__}: {e}", flush=True)
    if nv:
        for name, fn in (("nvml_identity_pci", check_nvml_identity), ("nvml_pcie", check_nvml_pcie),
                         ("nvml_memory_bar1", check_nvml_memory), ("nvml_clocks_pstate_util", check_nvml_clocks_pstate_util),
                         ("nvml_thermal", check_nvml_thermal), ("nvml_power_limit_roundtrip", check_nvml_power)):
            r.run(name, fn, nv, st)

    g = None
    try:
        g = Gpu()
        print(f"CUDA device: {g.name} sm_{g.sm[0]}{g.sm[1]}", flush=True)
        if nv and st.get("busid"):
            r.run("cuda_nvml_same_gpu", lambda: require_same_gpu(st, cuda_ordinal0_busid(g.cu)) or f"pci={st['busid']}")
        if nv and st.get("nvml_name") and st["nvml_name"] != g.name:
            r.rows.append(("cuda_nvml_name", "FAIL", False))
            print(f"CHECK cuda_nvml_name: FAIL CUDA '{g.name}' != NVML '{st['nvml_name']}'", flush=True)
    except Exception as e:
        r.rows.append(("cuda_context_ptx_jit", "FAIL", False))
        print(f"CHECK cuda_context_ptx_jit: FAIL {type(e).__name__}: {e}", flush=True)
    if g:
        for name, fn in (("cuda_vec_add", check_vec_add), ("cuda_fp64_int32_shfl", check_fp64_int32_shfl),
                         ("cuda_streams_pinned_events", check_streams_pinned), ("cuda_async_alloc", check_async_alloc),
                         ("cuda_managed_advise_prefetch", check_managed), ("cuda_graph", check_graph),
                         ("cuda_vmm", check_vmm), ("cuda_ipc", check_ipc),
                         ("rc_xid31_illegal_address_recovery", check_rc_fault_and_recovery)):
            r.run(name, fn, g)
        r.run("cuda_ctx_teardown", g.close)

    r.run("hwmon_nvdriver", check_hwmon_if_nvdriver, nv, st)
    if st:
        r.run("proc_driver_nvidia", check_proc, nv, st)
    else:
        r.rows.append(("proc_driver_nvidia", "FAIL", False))
        print("CHECK proc_driver_nvidia: FAIL needs NVML identity for the PCI address", flush=True)

    if nv:
        r.run("nvml_shutdown", nv.shutdown)
    bad = r.failed() + unrun_requested(r.rows, args)
    counts = {s: sum(1 for _, x, _ in r.rows if x == s) for s in ("PASS", "FAIL", "SKIP")}
    print(f"SUMMARY: {counts}", flush=True)
    if bad:
        print(f"GA10X_CORE_PARITY_FAIL failed={','.join(bad)}", flush=True)
        return 1
    print("GA10X_CORE_PARITY_PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
