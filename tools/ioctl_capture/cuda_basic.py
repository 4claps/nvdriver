#!/usr/bin/env python3
"""Minimal CUDA driver-API workload: init, context, alloc, H2D, D2H, free, destroy.

Run under tools/ioctl_capture/capture_stock.sh so the ioctl sequence is recorded.
Set NV_CAPTURE_PCI_BUS_ID to select and record one exact PCI device; without
it, the historical cuDeviceGet(0) sequence is retained.
"""
from contextlib import ExitStack
import ctypes as C
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_driver_api import DEVICE_PTR, HOST_PTR, MEMORY_SIGNATURES, bind, call


def logged(function, *args):
    call(function, *args)
    print(f"{function.__name__}: 0", flush=True)


def _bind_cuda(cuda):
    bind(cuda, {
        **MEMORY_SIGNATURES,
        "cuInit": (C.c_uint,),
        "cuDeviceGet": (C.POINTER(C.c_int), C.c_int),
        "cuCtxCreate_v2": (C.POINTER(HOST_PTR), C.c_uint, C.c_int),
        "cuCtxDestroy_v2": (HOST_PTR,),
    })
    # These are optional so the default recorded call sequence remains
    # unchanged.  They are used only when NV_CAPTURE_PCI_BUS_ID pins a device.
    for name, args in {
        "cuDeviceGetByPCIBusId": (C.POINTER(C.c_int), C.c_char_p),
        "cuDeviceGetPCIBusId": (C.POINTER(C.c_char), C.c_int, C.c_int),
    }.items():
        function = getattr(cuda, name, None)
        if function is not None:
            function.argtypes = args
            function.restype = C.c_int
    return cuda


def _select_device(cuda, logged):
    requested = os.environ.get("NV_CAPTURE_PCI_BUS_ID")
    device = C.c_int()
    if not requested:
        logged(cuda.cuDeviceGet, C.byref(device), 0)
        return device

    logged(cuda.cuDeviceGetByPCIBusId, C.byref(device), requested.encode())
    bus_id = C.create_string_buffer(32)
    call(cuda.cuDeviceGetPCIBusId, bus_id, len(bus_id), device.value)
    actual = bus_id.value.decode(errors="replace").lower()
    print(f"selected_pci_bus_id={actual}", flush=True)
    if actual != requested.lower():
        raise RuntimeError(
            f"selected PCI bus ID {actual} does not match requested {requested}")
    return device


def run(cuda):
    _bind_cuda(cuda)
    logged(cuda.cuInit, 0)
    device = _select_device(cuda, logged)
    context = HOST_PTR()
    pointer = DEVICE_PTR()
    with ExitStack() as release:
        call(cuda.cuCtxCreate_v2, C.byref(context), 0, device)
        release.callback(logged, cuda.cuCtxDestroy_v2, context)
        print("cuCtxCreate_v2: 0", flush=True)
        call(cuda.cuMemAlloc_v2, C.byref(pointer), 1 << 20)
        release.callback(logged, cuda.cuMemFree_v2, pointer)
        print("cuMemAlloc_v2: 0", flush=True)

        payload = bytes(range(256)) * 16
        received = C.create_string_buffer(len(payload))
        logged(cuda.cuMemcpyHtoD_v2, pointer, payload, len(payload))
        logged(cuda.cuMemcpyDtoH_v2, received, pointer, len(payload))
        logged(cuda.cuCtxSynchronize)
        matched = received.raw == payload
        print("roundtrip_match", matched, flush=True)
        if not matched:
            raise RuntimeError("CUDA round trip returned different bytes")


def main():
    try:
        run(C.CDLL("libcuda.so.1"))
    except (AttributeError, OSError, RuntimeError) as error:
        # ExitStack still attempts context teardown when an earlier step fails.
        chain = []
        while error is not None:
            chain.append(str(error))
            error = error.__context__
        print("\n".join(reversed(chain)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
