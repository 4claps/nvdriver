#!/usr/bin/env python3
"""CUDA 12 workload parity matrix for GSP-RM / Pre-GSP GPUs (Ampere/Ada/Volta).

Exercises real userspace CUDA 12 libraries (libcuda, libcudart, libcublas, libcublasLt,
and optionally libggml-cuda / libnvidia-ml) against nvidia_rs.ko:
  1. cuBLAS FP32 SGEMM + FP16 & BF16 Tensor Core cublasGemmEx
  2. cuBLASLt FP32 Matmul
  3. Pinned host memory (cudaMallocHost) + multi-stream concurrency + events
  4. CUDA Graphs capture, instantiate, and 5x replay
  5. Stream-ordered memory allocator (cudaMallocAsync / cudaFreeAsync)
  6. CUDA Virtual Memory Management (cuMemCreate / cuMemAddressReserve / cuMemMap / cuMemSetAccess)
  7. Unified / Managed Memory (cudaMallocManaged + GPU kernel + cudaStreamAttachMemAsync
     Single/Global/Host + cudaMemAdvise + cudaMemPrefetchAsync — exercises UVM_SET_RANGE_GROUP)
  8. 2D pitched memory (cudaMallocPitch / cudaMemcpy2D)
  9. Host-registered zero-copy mapped memory (cudaHostRegister / cudaHostGetDevicePointer)
 10. 4-process concurrent cuBLAS execution
 11. Cross-process CUDA IPC memory & event sharing (cuIpcGetMemHandle / cuIpcOpenMemHandle,
     cuIpcGetEventHandle / cuIpcOpenEventHandle)
 12. Optional GGML CUDA (llama.cpp / Ollama) device & memory discovery + NVML telemetry
"""

from contextlib import ExitStack
import ctypes
import multiprocessing
import os
import sys

SEARCH_LIB_DIRS = (
    "/usr/local/cuda/lib64",
    "/usr/local/lib/ollama/cuda_v12",
    "/usr/local/lib/ollama",
    "/usr/lib/x86_64-linux-gnu",
)


def _find_lib(candidates):
    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
        for d in SEARCH_LIB_DIRS:
            path = os.path.join(d, name)
            if os.path.exists(path):
                try:
                    return ctypes.CDLL(path)
                except OSError:
                    pass
    raise RuntimeError(f"Could not load any of {candidates}")


def _checked_call(function, *args):
    status = function(*args)
    if status != 0:
        raise AssertionError(f"{function.__name__}={status}")


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _check_copy(label, output, base, step=1):
    for i, actual in enumerate(output):
        expected = base + i * step
        if actual != expected:
            raise AssertionError(f"{label}[{i}]={actual:#x}, expected {expected:#x}")


def _check_gemm(label, output, expected_at, tolerance=1e-2):
    largest_error = 0.0
    for i, actual in enumerate(output):
        expected = expected_at(i)
        error = abs(actual - expected)
        if not error < tolerance:
            raise AssertionError(f"{label} C[{i}]={actual}, expected {expected}")
        largest_error = max(largest_error, error)
    return largest_error


class CUipcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_uint8 * 64)]


class CUipcEventHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_uint8 * 64)]


class CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_comp", ctypes.c_uint8),
        ("allocFlags_gpuDirect", ctypes.c_uint8),
        ("allocFlags_usage", ctypes.c_uint16),
        ("allocFlags_rsv", ctypes.c_uint8 * 4),
    ]


class CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", CUmemLocation), ("flags", ctypes.c_int)]


def _acquire(stack, create, destroy, *args):
    handle = ctypes.c_void_p()
    _checked_call(create, ctypes.byref(handle), *args)
    stack.callback(destroy, handle)
    return handle


def _mp_worker(idx, q):
    try:
        rt = _find_lib(("libcudart.so.12", "libcudart.so"))
        blas = _find_lib(("libcublas.so.12", "libcublas.so"))
        _checked_call(rt.cudaSetDevice, 0)
        with ExitStack() as resources:
            h = _acquire(resources, blas.cublasCreate_v2, blas.cublasDestroy_v2)
            n = 128
            sz = n * n * 4
            d_a = _acquire(resources, rt.cudaMalloc, rt.cudaFree, sz)
            d_b = _acquire(resources, rt.cudaMalloc, rt.cudaFree, sz)
            d_c = _acquire(resources, rt.cudaMalloc, rt.cudaFree, sz)
            val = float(idx + 2)
            h_a = (ctypes.c_float * (n * n))(*[val] * (n * n))
            h_b = (ctypes.c_float * (n * n))(*[1.0] * (n * n))
            h_c = (ctypes.c_float * (n * n))()
            _checked_call(rt.cudaMemcpy, d_a, h_a, sz, 1)
            _checked_call(rt.cudaMemcpy, d_b, h_b, sz, 1)
            alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
            _checked_call(
                blas.cublasSgemm_v2,
                h, 0, 0, n, n, n, ctypes.byref(alpha), d_a, n, d_b, n, ctypes.byref(beta), d_c, n
            )
            _checked_call(rt.cudaDeviceSynchronize)
            _checked_call(rt.cudaMemcpy, h_c, d_c, sz, 2)
            _check_gemm(f"worker {idx}", h_c, lambda _: val * n)
        q.put((idx, "OK", h_c[0]))
    except Exception as exc:
        q.put((idx, f"ERR:{exc}", 0.0))


def _ipc_child(mbytes, ebytes, q):
    try:
        cu = _find_lib(("libcuda.so.1", "libcuda.so"))
        cu.cuIpcOpenMemHandle_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            CUipcMemHandle,
            ctypes.c_uint,
        ]
        cu.cuIpcOpenEventHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), CUipcEventHandle]
        _checked_call(cu.cuInit, 0)
        dev = ctypes.c_int()
        _checked_call(cu.cuDeviceGet, ctypes.byref(dev), 0)
        with ExitStack() as resources:
            ctx = ctypes.c_void_p()
            _checked_call(cu.cuCtxCreate_v2, ctypes.byref(ctx), 0, dev)
            resources.callback(_checked_call, cu.cuCtxDestroy_v2, ctx)

            mh = CUipcMemHandle()
            ctypes.memmove(ctypes.byref(mh), mbytes, 64)
            dptr = ctypes.c_uint64()
            _checked_call(cu.cuIpcOpenMemHandle_v2, ctypes.byref(dptr), mh, 1)
            resources.callback(_checked_call, cu.cuIpcCloseMemHandle, dptr)

            eh = CUipcEventHandle()
            ctypes.memmove(ctypes.byref(eh), ebytes, 64)
            ev = ctypes.c_void_p()
            _checked_call(cu.cuIpcOpenEventHandle, ctypes.byref(ev), eh)
            resources.callback(_checked_call, cu.cuEventDestroy_v2, ev)
            _checked_call(cu.cuEventSynchronize, ev)

            out = (ctypes.c_uint32 * 1024)()
            _checked_call(cu.cuMemcpyDtoH_v2, out, dptr, 4096)
            _check_copy("IPC producer", out, 0xBEEF0000)
            src = (ctypes.c_uint32 * 1024)(*[0xFEED0000 + i for i in range(1024)])
            _checked_call(cu.cuMemcpyHtoD_v2, dptr, src, 4096)
            # A pageable upload may return after staging. Finish it before releasing the mapping.
            _checked_call(cu.cuCtxSynchronize)
        q.put(("OK", "mem_and_event_ipc_ok"))
    except Exception as exc:
        q.put(("ERR", str(exc)))


def main():
    cu = _find_lib(("libcuda.so.1", "libcuda.so"))
    rt = _find_lib(("libcudart.so.12", "libcudart.so"))
    blas = _find_lib(("libcublas.so.12", "libcublas.so"))
    lt = _find_lib(("libcublasLt.so.12", "libcublasLt.so"))

    _checked_call(rt.cudaSetDevice, 0)
    failures = []

    def run_case(name, fn):
        try:
            detail = fn()
            print(f"WORKLOAD_PASS {name} {detail or ''}", flush=True)
        except Exception as exc:
            print(f"WORKLOAD_FAIL {name} {exc}", flush=True)
            failures.append((name, str(exc)))

    def test_cublas_gemms():
        with ExitStack() as resources:
            h = _acquire(resources, blas.cublasCreate_v2, blas.cublasDestroy_v2)
            n = 128
            sz32, sz16 = n * n * 4, n * n * 2
            d_a, d_b, d_c = [_acquire(resources, rt.cudaMalloc, rt.cudaFree, sz32) for _ in range(3)]
            d_a16, d_b16 = [_acquire(resources, rt.cudaMalloc, rt.cudaFree, sz16) for _ in range(2)]
            h_a = (ctypes.c_float * (n * n))(*[1.0 if (i // n) == (i % n) else 0.0 for i in range(n * n)])
            h_b = (ctypes.c_float * (n * n))(*[float((i % 17) - 8) for i in range(n * n)])
            h_c = (ctypes.c_float * (n * n))()
            _checked_call(rt.cudaMemcpy, d_a, h_a, sz32, 1)
            _checked_call(rt.cudaMemcpy, d_b, h_b, sz32, 1)
            a2, b0 = ctypes.c_float(2.0), ctypes.c_float(0.0)
            _checked_call(blas.cublasSgemm_v2, h, 0, 0, n, n, n, ctypes.byref(a2), d_a, n, d_b, n, ctypes.byref(b0), d_c, n)
            _checked_call(rt.cudaDeviceSynchronize)
            _checked_call(rt.cudaMemcpy, h_c, d_c, sz32, 2)
            err_f32 = _check_gemm("FP32 SGEMM", h_c, lambda i: 2.0 * h_b[i], 1e-4)

            # FP16 Tensor Core (1.0 * 0.5 * N = 64.0)
            a1 = ctypes.c_float(1.0)
            h_a16 = (ctypes.c_uint16 * (n * n))(*[0x3C00] * (n * n))
            h_b16 = (ctypes.c_uint16 * (n * n))(*[0x3800] * (n * n))
            _checked_call(rt.cudaMemcpy, d_a16, h_a16, sz16, 1)
            _checked_call(rt.cudaMemcpy, d_b16, h_b16, sz16, 1)
            _checked_call(blas.cublasGemmEx, h, 0, 0, n, n, n, ctypes.byref(a1), d_a16, 2, n, d_b16, 2, n, ctypes.byref(b0), d_c, 0, n, 68, -1)
            _checked_call(rt.cudaDeviceSynchronize)
            _checked_call(rt.cudaMemcpy, h_c, d_c, sz32, 2)
            _check_gemm("FP16 GEMM", h_c, lambda _: 0.5 * n)

            # BF16 Tensor Core (1.0 * 2.0 * N = 256.0)
            h_abf = (ctypes.c_uint16 * (n * n))(*[0x3F80] * (n * n))
            h_bbf = (ctypes.c_uint16 * (n * n))(*[0x4000] * (n * n))
            _checked_call(rt.cudaMemcpy, d_a16, h_abf, sz16, 1)
            _checked_call(rt.cudaMemcpy, d_b16, h_bbf, sz16, 1)
            _checked_call(blas.cublasGemmEx, h, 0, 0, n, n, n, ctypes.byref(a1), d_a16, 14, n, d_b16, 14, n, ctypes.byref(b0), d_c, 0, n, 68, -1)
            _checked_call(rt.cudaDeviceSynchronize)
            _checked_call(rt.cudaMemcpy, h_c, d_c, sz32, 2)
            _check_gemm("BF16 GEMM", h_c, lambda _: 2.0 * n)

        return f"f32_err={err_f32:.1e} fp16_ok bf16_ok"

    def test_cublaslt():
        lt.cublasLtMatmul.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        with ExitStack() as resources:
            h_lt = _acquire(resources, lt.cublasLtCreate, lt.cublasLtDestroy)
            n = 128
            sz = n * n * 4
            d_a, d_b, d_c = [_acquire(resources, rt.cudaMalloc, rt.cudaFree, sz) for _ in range(3)]
            h_a = (ctypes.c_float * (n * n))(*[2.0] * (n * n))
            h_b = (ctypes.c_float * (n * n))(*[0.5] * (n * n))
            h_c = (ctypes.c_float * (n * n))()
            _checked_call(rt.cudaMemcpy, d_a, h_a, sz, 1)
            _checked_call(rt.cudaMemcpy, d_b, h_b, sz, 1)
            op_desc = _acquire(resources, lt.cublasLtMatmulDescCreate, lt.cublasLtMatmulDescDestroy, 68, 0)
            a_desc, b_desc, c_desc = [
                _acquire(resources, lt.cublasLtMatrixLayoutCreate, lt.cublasLtMatrixLayoutDestroy,
                         0, ctypes.c_uint64(n), ctypes.c_uint64(n), ctypes.c_int64(n))
                for _ in range(3)
            ]
            alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
            _checked_call(
                lt.cublasLtMatmul,
                h_lt, op_desc, ctypes.byref(alpha), d_a, a_desc, d_b, b_desc,
                ctypes.byref(beta), d_c, c_desc, d_c, c_desc, None, None, 0, None
            )
            _checked_call(rt.cudaDeviceSynchronize)
            _checked_call(rt.cudaMemcpy, h_c, d_c, sz, 2)
            _check_gemm("cuBLASLt", h_c, lambda _: float(n))
        return f"C0={h_c[0]}"

    def test_streams_events_pinned():
        n = 4096
        sz = n * 4
        hp = ctypes.c_void_p()
        _checked_call(rt.cudaMallocHost, ctypes.byref(hp), sz)
        arr = (ctypes.c_uint32 * n).from_address(hp.value)
        for i in range(n):
            arr[i] = 0x5A000000 + i
        d1, d2 = ctypes.c_void_p(), ctypes.c_void_p()
        _checked_call(rt.cudaMalloc, ctypes.byref(d1), sz)
        _checked_call(rt.cudaMalloc, ctypes.byref(d2), sz)
        s1, s2 = ctypes.c_void_p(), ctypes.c_void_p()
        e1, e2 = ctypes.c_void_p(), ctypes.c_void_p()
        _checked_call(rt.cudaStreamCreate, ctypes.byref(s1))
        _checked_call(rt.cudaStreamCreate, ctypes.byref(s2))
        _checked_call(rt.cudaEventCreate, ctypes.byref(e1))
        _checked_call(rt.cudaEventCreate, ctypes.byref(e2))
        _checked_call(rt.cudaMemcpyAsync, d1, hp, sz, 1, s1)
        _checked_call(rt.cudaEventRecord, e1, s1)
        _checked_call(rt.cudaStreamWaitEvent, s2, e1, 0)
        _checked_call(rt.cudaMemcpyAsync, d2, d1, sz, 3, s2)
        out = (ctypes.c_uint32 * n)()
        _checked_call(rt.cudaMemcpyAsync, out, d2, sz, 2, s2)
        _checked_call(rt.cudaEventRecord, e2, s2)
        _checked_call(rt.cudaEventSynchronize, e2)
        ms = ctypes.c_float()
        _checked_call(rt.cudaEventElapsedTime, ctypes.byref(ms), e1, e2)
        rt.cudaEventDestroy(e1)
        rt.cudaEventDestroy(e2)
        rt.cudaStreamDestroy(s1)
        rt.cudaStreamDestroy(s2)
        rt.cudaFree(d1)
        rt.cudaFree(d2)
        rt.cudaFreeHost(hp)
        _check_copy("pinned stream", out, 0x5A000000)
        return f"elapsed_ms={ms.value:.3f}"

    def test_cuda_graphs():
        h = ctypes.c_void_p()
        s = ctypes.c_void_p()
        g = ctypes.c_void_p()
        ge = ctypes.c_void_p()
        d_a, d_b, d_c = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        capturing = False
        try:
            _checked_call(blas.cublasCreate_v2, ctypes.byref(h))
            _checked_call(rt.cudaStreamCreate, ctypes.byref(s))
            _checked_call(blas.cublasSetStream_v2, h, s)
            n = 64
            sz = n * n * 4
            for p in (d_a, d_b, d_c):
                _checked_call(rt.cudaMalloc, ctypes.byref(p), sz)
            ones = (ctypes.c_float * (n * n))(*[1.0] * (n * n))
            h_c = (ctypes.c_float * (n * n))()
            _checked_call(rt.cudaMemcpy, d_a, ones, sz, 1)
            _checked_call(rt.cudaMemcpy, d_b, ones, sz, 1)
            _checked_call(rt.cudaMemset, d_c, 0, sz)
            alpha, beta = ctypes.c_float(1.0), ctypes.c_float(1.0)
            _checked_call(rt.cudaStreamBeginCapture, s, 0)
            capturing = True
            try:
                _checked_call(blas.cublasSgemm_v2, h, 0, 0, n, n, n, ctypes.byref(alpha), d_a, n, d_b, n, ctypes.byref(beta), d_c, n)
            finally:
                end_rc = rt.cudaStreamEndCapture(s, ctypes.byref(g))
                capturing = False
            _require(end_rc == 0, f"cudaStreamEndCapture={end_rc}")
            _checked_call(rt.cudaGraphInstantiateWithFlags, ctypes.byref(ge), g, 0)
            for _ in range(5):
                _checked_call(rt.cudaGraphLaunch, ge, s)
            _checked_call(rt.cudaStreamSynchronize, s)
            _checked_call(rt.cudaMemcpy, h_c, d_c, sz, 2)
            _check_gemm("graph replay", h_c, lambda _: 5.0 * n)
            return f"replays=5 C0={h_c[0]}"
        finally:
            if capturing and s.value:
                rt.cudaStreamEndCapture(s, ctypes.byref(g))
            if ge.value:
                rt.cudaGraphExecDestroy(ge)
            if g.value:
                rt.cudaGraphDestroy(g)
            if s.value:
                rt.cudaStreamDestroy(s)
            if h.value:
                blas.cublasDestroy_v2(h)
            for p in (d_a, d_b, d_c):
                if p.value:
                    rt.cudaFree(p)

    def test_malloc_async():
        s = ctypes.c_void_p()
        _checked_call(rt.cudaStreamCreate, ctypes.byref(s))
        p = ctypes.c_void_p()
        _checked_call(rt.cudaMallocAsync, ctypes.byref(p), 1024 * 1024, s)
        _checked_call(rt.cudaMemsetAsync, p, 0xAB, 4096, s)
        out = (ctypes.c_uint8 * 4096)()
        _checked_call(rt.cudaMemcpyAsync, out, p, 4096, 2, s)
        _checked_call(rt.cudaFreeAsync, p, s)
        _checked_call(rt.cudaStreamSynchronize, s)
        rt.cudaStreamDestroy(s)
        _check_copy("stream-ordered allocation", out, 0xAB, step=0)
        return "bytes=1MiB"

    def test_vmm():
        prop = CUmemAllocationProp()
        prop.type = 1
        prop.location.type = 1
        prop.location.id = 0
        gran = ctypes.c_size_t()
        _checked_call(cu.cuMemGetAllocationGranularity, ctypes.byref(gran), ctypes.byref(prop), 0)
        sz = gran.value
        handle, ptr = ctypes.c_uint64(), ctypes.c_uint64()
        _checked_call(cu.cuMemCreate, ctypes.byref(handle), sz, ctypes.byref(prop), 0)
        _checked_call(cu.cuMemAddressReserve, ctypes.byref(ptr), sz, 0, 0, 0)
        _checked_call(cu.cuMemMap, ptr, sz, 0, handle, 0)
        desc = CUmemAccessDesc()
        desc.location.type = 1
        desc.location.id = 0
        desc.flags = 3
        _checked_call(cu.cuMemSetAccess, ptr, sz, ctypes.byref(desc), 1)
        src = (ctypes.c_uint32 * 1024)(*[0xCAFE0000 + i for i in range(1024)])
        dst = (ctypes.c_uint32 * 1024)()
        _checked_call(cu.cuMemcpyHtoD_v2, ptr, src, 4096)
        _checked_call(cu.cuMemcpyDtoH_v2, dst, ptr, 4096)
        _checked_call(cu.cuMemUnmap, ptr, sz)
        _checked_call(cu.cuMemRelease, handle)
        _checked_call(cu.cuMemAddressFree, ptr, sz)
        _check_copy("virtual memory", dst, 0xCAFE0000)
        return f"gran={sz}"

    def test_managed_memory_attach_and_kernel():
        with ExitStack() as resources:
            h = _acquire(resources, blas.cublasCreate_v2, blas.cublasDestroy_v2)
            s = _acquire(resources, rt.cudaStreamCreate, rt.cudaStreamDestroy)
            _checked_call(blas.cublasSetStream_v2, h, s)
            n = 64
            sz = n * n * 4
            m_a, m_b, m_c = [_acquire(resources, rt.cudaMallocManaged, rt.cudaFree, sz, 1) for _ in range(3)]
            # Exercise UVM_SET_RANGE_GROUP via cudaStreamAttachMemAsync (Single -> Global -> Host -> Global)
            _checked_call(rt.cudaStreamAttachMemAsync, s, m_c, 0, 4)
            _checked_call(rt.cudaStreamAttachMemAsync, s, m_c, 0, 1)
            _checked_call(rt.cudaStreamAttachMemAsync, None, m_c, 0, 2)
            _checked_call(rt.cudaStreamAttachMemAsync, None, m_c, 0, 1)
            _checked_call(rt.cudaMemAdvise, m_a, sz, 3, 0)
            _checked_call(rt.cudaMemAdvise, m_b, sz, 5, 0)
            _checked_call(rt.cudaMemAdvise, m_a, sz, 1, 0)
            a_a = (ctypes.c_float * (n * n)).from_address(m_a.value)
            a_b = (ctypes.c_float * (n * n)).from_address(m_b.value)
            a_c = (ctypes.c_float * (n * n)).from_address(m_c.value)
            for i in range(n * n):
                a_a[i] = 1.5
                a_b[i] = 2.0
                a_c[i] = 0.0
            _checked_call(rt.cudaMemPrefetchAsync, m_a, sz, 0, s)
            alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
            _checked_call(blas.cublasSgemm_v2, h, 0, 0, n, n, n, ctypes.byref(alpha), m_a, n, m_b, n, ctypes.byref(beta), m_c, n)
            _checked_call(rt.cudaStreamSynchronize, s)
            c0 = a_c[0]
            _check_gemm("managed memory SGEMM", a_c, lambda _: 3.0 * n)
        return f"attach_ok C0={c0}"

    def test_memcpy2d_and_host_register():
        words, rows = 256, 64
        width = words * ctypes.sizeof(ctypes.c_uint32)
        src_pitch, dst_pitch = width + 4, width + 8
        pitch = ctypes.c_size_t()
        dpitch = ctypes.c_void_p()
        # Request an extra word so the device stride exceeds the copy width even
        # when the runtime adds no alignment padding of its own.
        _checked_call(rt.cudaMallocPitch, ctypes.byref(dpitch), ctypes.byref(pitch), width + 4, rows)
        try:
            src = (ctypes.c_uint32 * ((words + 1) * rows))(
                *(0x22220000 + i for i in range((words + 1) * rows))
            )
            dst = ctypes.create_string_buffer(dst_pitch * rows)
            raw = ctypes.create_string_buffer(pitch.value * rows)
            _checked_call(rt.cudaMemset, dpitch, 0xA5, len(raw))
            _checked_call(rt.cudaMemcpy2D, dpitch, pitch, src, src_pitch, width, rows, 1)
            # Read the device allocation linearly so matching mistakes on both
            # 2D copy directions cannot cancel out in the round trip.
            _checked_call(rt.cudaMemcpy, raw, dpitch, len(raw), 2)
            _checked_call(rt.cudaMemcpy2D, dst, dst_pitch, dpitch, pitch, width, rows, 2)
            source = bytes(src)
            device_padding = b"\xa5" * (pitch.value - width)
            host_padding = bytes(dst_pitch - width)
            for row in range(rows):
                expected = source[row * src_pitch:row * src_pitch + width]
                _require(raw[row * pitch.value:(row + 1) * pitch.value] == expected + device_padding,
                         f"pitched upload or padding mismatch in row {row}")
                _require(dst[row * dst_pitch:(row + 1) * dst_pitch] == expected + host_padding,
                         f"pitched download or padding mismatch in row {row}")
        finally:
            rt.cudaFree(dpitch)

        buf = (ctypes.c_uint32 * 1024)(*[0xA5A50000 + i for i in range(1024)])
        _checked_call(rt.cudaHostRegister, buf, 4096, 2)
        dptr = ctypes.c_void_p()
        _checked_call(rt.cudaHostGetDevicePointer, ctypes.byref(dptr), buf, 0)
        d = ctypes.c_void_p()
        _checked_call(rt.cudaMalloc, ctypes.byref(d), 4096)
        _checked_call(rt.cudaMemcpy, d, dptr, 4096, 3)
        out = (ctypes.c_uint32 * 1024)()
        _checked_call(rt.cudaMemcpy, out, d, 4096, 2)
        rt.cudaFree(d)
        rt.cudaHostUnregister(buf)
        _check_copy("host-registered", out, 0xA5A50000)
        return f"pitch={pitch.value} host_register_ok"

    def _reap_children(procs):
        for p in procs:
            if p.pid is None:
                continue
            if p.is_alive():
                p.terminate()
                p.join(5)
            if p.is_alive():
                p.kill()
                p.join(5)

    def test_multiprocess_cublas():
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_mp_worker, args=(i, q)) for i in range(4)]
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join(60)
                if p.is_alive():
                    raise RuntimeError("multiprocess worker timed out")
                _require(p.exitcode == 0, f"worker exitcode={p.exitcode}")
            results = [q.get(timeout=5) for _ in range(4)]
            for idx, st, _ in results:
                _require(st == "OK", f"worker {idx}: {st}")
            return "workers=4"
        finally:
            _reap_children(procs)

    def test_cuda_ipc():
        dptr = ctypes.c_uint64()
        ev = ctypes.c_void_p()
        procs = []
        try:
            _checked_call(cu.cuMemAlloc_v2, ctypes.byref(dptr), 65536)
            src = (ctypes.c_uint32 * 1024)(*[0xBEEF0000 + i for i in range(1024)])
            _checked_call(cu.cuMemcpyHtoD_v2, dptr, src, 4096)
            mh = CUipcMemHandle()
            _checked_call(cu.cuIpcGetMemHandle, ctypes.byref(mh), dptr)
            _checked_call(cu.cuEventCreate, ctypes.byref(ev), 0x6)
            _checked_call(cu.cuEventRecord, ev, None)
            eh = CUipcEventHandle()
            _checked_call(cu.cuIpcGetEventHandle, ctypes.byref(eh), ev)
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            p = ctx.Process(target=_ipc_child, args=(bytes(mh.reserved), bytes(eh.reserved), q))
            procs.append(p)
            p.start()
            p.join(30)
            if p.is_alive():
                raise RuntimeError("ipc child timed out")
            _require(p.exitcode == 0, f"ipc child exitcode={p.exitcode}")
            st, info = q.get(timeout=5)
            _require(st == "OK", info)
            dst = (ctypes.c_uint32 * 1024)()
            _checked_call(cu.cuMemcpyDtoH_v2, dst, dptr, 4096)
            _check_copy("IPC child", dst, 0xFEED0000)
            return info
        finally:
            _reap_children(procs)
            if ev.value:
                cu.cuEventDestroy_v2(ev)
            if dptr.value:
                cu.cuMemFree_v2(dptr)

    def test_optional_ggml_and_nvml():
        notes = []
        try:
            _find_lib(("libggml-base.so",))
            ggml = _find_lib(("libggml-cuda.so",))
            dc = ggml.ggml_backend_cuda_get_device_count()
            _require(dc >= 1, f"GGML CUDA device count={dc}")
            desc = ctypes.create_string_buffer(256)
            ggml.ggml_backend_cuda_get_device_description(0, desc, 256)
            free_b, total_b = ctypes.c_size_t(), ctypes.c_size_t()
            ggml.ggml_backend_cuda_get_device_memory(0, ctypes.byref(free_b), ctypes.byref(total_b))
            _require(total_b.value > 0, f"GGML CUDA device memory={total_b.value}")
            notes.append(f"ggml_cuda={dc}({desc.value.decode()},{total_b.value>>20}MiB)")
        except RuntimeError:
            notes.append("ggml_cuda=skipped")
        try:
            nvml = _find_lib(("libnvidia-ml.so.1", "libnvidia-ml.so"))
            _checked_call(nvml.nvmlInit_v2)
            dev = ctypes.c_void_p()
            _checked_call(nvml.nvmlDeviceGetHandleByIndex_v2, 0, ctypes.byref(dev))
            temp = ctypes.c_uint()
            _checked_call(nvml.nvmlDeviceGetTemperature, dev, 0, ctypes.byref(temp))
            nvml.nvmlShutdown()
            notes.append(f"nvml_temp={temp.value}C")
        except RuntimeError:
            notes.append("nvml=skipped")
        return " ".join(notes)

    run_case("cublas_f32_fp16_bf16_tc", test_cublas_gemms)
    run_case("cublaslt_matmul", test_cublaslt)
    run_case("streams_events_pinned", test_streams_events_pinned)
    run_case("cuda_graphs_5x", test_cuda_graphs)
    run_case("cuda_malloc_async", test_malloc_async)
    run_case("cuda_vmm", test_vmm)
    run_case("managed_attach_policy_kernel", test_managed_memory_attach_and_kernel)
    run_case("memcpy2d_and_host_register", test_memcpy2d_and_host_register)
    run_case("multiprocess_4x_cublas", test_multiprocess_cublas)
    run_case("cuda_ipc_mem_and_event", test_cuda_ipc)
    run_case("ggml_cuda_and_nvml", test_optional_ggml_and_nvml)

    if failures:
        print(f"CUDA12_MATRIX_FAIL count={len(failures)}", flush=True)
        return 1
    print("CUDA12_MATRIX_PASS all=11", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
