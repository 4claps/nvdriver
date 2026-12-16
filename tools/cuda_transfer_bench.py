"""CUDA driver transfer benchmark, callable without importing PyTorch."""
import ctypes as C
from contextlib import ExitStack, contextmanager
from functools import partial
import time

from cuda_driver_api import COPY_SIGNATURES, DEVICE_PTR, HOST_PTR, MEMORY_SIGNATURES, SIZE
from cuda_driver_api import bind as bind_entrypoints, call

MIB = 1024 * 1024
VERIFY_BLOCK_BYTES = MIB


def bind(cuda, include_queued):
    signatures = {
        **MEMORY_SIGNATURES,
        "cuMemAllocHost_v2": (C.POINTER(HOST_PTR), SIZE),
        "cuMemFreeHost": (HOST_PTR,),
        "cuMemsetD32_v2": (DEVICE_PTR, C.c_uint32, SIZE),
        "cuMemcpyDtoD_v2": (DEVICE_PTR, DEVICE_PTR, SIZE),
    }
    if include_queued:
        signatures.update({
            "cuStreamCreate": (C.POINTER(HOST_PTR), C.c_uint),
            "cuStreamDestroy_v2": (HOST_PTR,),
            "cuStreamSynchronize": (HOST_PTR,),
            **{name + "Async_v2": (*args, HOST_PTR) for name, args in COPY_SIGNATURES.items()},
        })
    bind_entrypoints(cuda, signatures)


@contextmanager
def drained_scope(cuda, *owners):
    with ExitStack() as release:
        needs_drain = False

        def set_work_pending(pending):
            nonlocal needs_drain
            needs_drain = pending

        try:
            yield release, set_work_pending
        finally:
            if needs_drain:
                try:
                    call(cuda.cuCtxSynchronize)
                except BaseException:
                    # Queued work may still reference the allocations.
                    release.pop_all()
                    for owner in owners:
                        owner.pop_all()
                    raise


def measure(copy, synchronize, warmup, iterations, traffic_bytes, *, after_warmup=None):
    for _ in range(warmup):
        copy()
    synchronize()
    if after_warmup is not None:
        after_warmup()
    started = time.perf_counter()
    for _ in range(iterations):
        copy()
    synchronize()
    return round(traffic_bytes * iterations / (time.perf_counter() - started) / 1e9, 2)


def verify_device_bytes(cuda, address, size, expected, label):
    """Check every byte, with bounded pageable scratch for synchronous readback."""
    block = min(size, VERIFY_BLOCK_BYTES)
    scratch = C.create_string_buffer(block)
    pattern = bytes([expected]) * block
    for offset in range(0, size, block):
        length = min(block, size - offset)
        # A successful but skipped readback must not reuse correct stale data.
        C.memset(scratch, expected ^ 0xFF, length)
        call(cuda.cuMemcpyDtoH_v2, scratch, address + offset, length)
        if C.string_at(scratch, length) != pattern[:length]:
            raise RuntimeError(f"{label}: CUDA transfer produced incorrect device data at byte block {offset}")


def verify_host_bytes(host, size, expected):
    block = min(size, VERIFY_BLOCK_BYTES)
    pattern = bytes([expected]) * block
    for offset in range(0, size, block):
        length = min(block, size - offset)
        if C.string_at(host.value + offset, length) != pattern[:length]:
            raise RuntimeError(f"D2H: CUDA transfer produced incorrect host data at byte block {offset}")


def fill_device(cuda, device, value, size, owner):
    with drained_scope(cuda, owner) as (_, set_work_pending):
        set_work_pending(True)
        call(cuda.cuMemsetD32_v2, device, value, size // 4)
        call(cuda.cuCtxSynchronize)
        set_work_pending(False)


def bench_host_copies(cuda, device, host, size, set_work_pending, stream=None):
    # Use different warmup and measured source patterns. Once the warmup
    # completes, neither its result nor the initial device contents can
    # masquerade as the measured H2D result.
    C.memset(host, 0xC3, size)
    if stream is None:
        h2d = partial(call, cuda.cuMemcpyHtoD_v2, device, host, size)
        d2h = partial(call, cuda.cuMemcpyDtoH_v2, host, device, size)
        synchronize = partial(call, cuda.cuCtxSynchronize)
    else:
        h2d = partial(call, cuda.cuMemcpyHtoDAsync_v2, device, host, size, stream)
        d2h = partial(call, cuda.cuMemcpyDtoHAsync_v2, host, device, size, stream)
        synchronize = partial(call, cuda.cuStreamSynchronize, stream)
    set_work_pending(True)
    h2d_gbps = measure(h2d, synchronize, 2, 10, size,
                       after_warmup=lambda: C.memset(host, 0x39, size))
    # The measured stream has drained; the synchronous readback is complete
    # on return. No redundant context drain on successful completion.
    set_work_pending(False)
    verify_device_bytes(cuda, device, size, 0x39, "H2D")
    set_work_pending(True)
    d2h_gbps = measure(d2h, synchronize, 2, 10, size,
                       after_warmup=lambda: C.memset(host, 0x92, size))
    set_work_pending(False)
    verify_host_bytes(host, size, 0x39)
    return h2d_gbps, d2h_gbps


def bench_pcie_and_d2d(*, include_queued=False, d2d_bytes=512 * MIB, pcie_bytes=256 * MIB):
    """Measure transfers in the caller's current CUDA context.

    Validate final destination bytes outside timed loops (not each individual
    copy). Compare drivers using the same revision. A failed context drain
    defers cleanup to process teardown, since queued work can still reference
    the allocations.
    """
    if not 4 <= pcie_bytes <= d2d_bytes <= SIZE(-1).value or d2d_bytes % 4 or pcie_bytes % 4:
        raise ValueError("transfer sizes must fit size_t and be multiples of four, with PCIe size at most D2D size")
    cuda = C.CDLL("libcuda.so.1")
    bind(cuda, include_queued)
    src, dst, host = DEVICE_PTR(), DEVICE_PTR(), HOST_PTR()
    with ExitStack() as release_source, ExitStack() as release_host:
        call(cuda.cuMemAlloc_v2, C.byref(src), d2d_bytes)
        release_source.callback(call, cuda.cuMemFree_v2, src)
        # Distinct aligned regions catch wrong-offset D2D copies. A four-byte
        # transfer has one region; larger transfers have two.
        first = max(4, (d2d_bytes // 8) * 4)
        fill_device(cuda, src, 0xA5A5A5A5, first, release_source)
        if first < d2d_bytes:
            fill_device(cuda, src.value + first, 0x5A5A5A5A,
                        d2d_bytes - first, release_source)
        with ExitStack() as release_destination:
            call(cuda.cuMemAlloc_v2, C.byref(dst), d2d_bytes)
            release_destination.callback(call, cuda.cuMemFree_v2, dst)
            fill_device(cuda, dst, 0, d2d_bytes, release_destination)
            with drained_scope(cuda, release_source, release_destination) as (_, set_work_pending):
                set_work_pending(True)
                copy = partial(call, cuda.cuMemcpyDtoD_v2, dst, src, d2d_bytes)
                def poison_destination():
                    # Warmup is drained. If a fill fails, only the destination
                    # is at risk; preserve the existing per-buffer ownership.
                    set_work_pending(False)
                    fill_device(cuda, dst, 0xCCCCCCCC, d2d_bytes, release_destination)
                    set_work_pending(True)

                d2d = measure(copy, partial(call, cuda.cuCtxSynchronize), 3, 20,
                              2 * d2d_bytes, after_warmup=poison_destination)
                set_work_pending(False)
                verify_device_bytes(cuda, dst.value, first, 0xA5, "D2D")
                if first < d2d_bytes:
                    verify_device_bytes(cuda, dst.value + first,
                                        d2d_bytes - first, 0x5A, "D2D")

        call(cuda.cuMemAllocHost_v2, C.byref(host), pcie_bytes)
        release_host.callback(call, cuda.cuMemFreeHost, host)
        with drained_scope(cuda, release_source, release_host) as (_, set_work_pending):
            h2d, d2h = bench_host_copies(cuda, src.value, host, pcie_bytes, set_work_pending)
        report = {"hbm_d2d_gbps": d2d, "pcie_h2d_gbps": h2d, "pcie_d2h_gbps": d2h}

        if include_queued:
            # Reset only the device buffer so the queued H2D check detects no-op copies.
            fill_device(cuda, src, 0, pcie_bytes, release_source)
            with drained_scope(cuda, release_source, release_host) as (release, set_work_pending):
                stream = HOST_PTR()
                call(cuda.cuStreamCreate, C.byref(stream), 1)
                release.callback(call, cuda.cuStreamDestroy_v2, stream)
                h2d, d2h = bench_host_copies(cuda, src.value, host, pcie_bytes, set_work_pending, stream)
                report.update(pcie_h2d_queued_gbps=h2d, pcie_d2h_queued_gbps=d2h)
        return report
