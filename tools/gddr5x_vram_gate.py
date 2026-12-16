#!/usr/bin/env python3
"""GDDR5X VRAM stress and silent-data-corruption gate (CUDA driver API, stdlib only)."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import struct
import sys
import time
from pathlib import Path

SUPPORTED_PATTERNS = ("zero", "ones", "aa55", "55aa", "addr_xor")
HWMON_INT_SENSORS = (
    "temp1_input",
    "temp1_max",
    "temp1_crit",
    "power1_average",
    "power1_cap",
    "in0_input",
    "gpc_clock_mhz",
    "mem_clock_mhz",
    "gpu_util_pct",
    "mem_util_pct",
)
HWMON_STR_SENSORS = ("pstate",)
HWMON_SENSORS = HWMON_INT_SENSORS + HWMON_STR_SENSORS
HWMON_DIR = "auto"

_MASK64 = 0xFFFFFFFFFFFFFFFF
_ADDR_K = 0xBF58476D1CE4E5B9
_ADDR_TAG = 0x94D049BB133111EB
_ADDR_SEED = 0x9E3779B9
_PAGE_WORDS = 512
_PAGE_BYTES = _PAGE_WORDS * 8
_REPEAT_PAGE = sum(1 << (64 * i) for i in range(_PAGE_WORDS))


class GateError(RuntimeError):
    pass


def _check_rc(rc: int, what: str) -> None:
    if rc != 0:
        raise GateError(f"{what} failed (CUresult={rc})")


def fill_pattern(buf: bytearray, pattern: str, chunk_index: int, pass_index: int) -> None:
    view = memoryview(buf).cast("B")
    n = len(view)
    if pattern == "zero":
        view[:] = b"\x00" * n
        return
    if pattern == "ones":
        view[:] = b"\xff" * n
        return
    if pattern == "aa55":
        view[:] = (b"\xaa\x55" * ((n + 1) // 2))[:n]
        return
    if pattern == "55aa":
        view[:] = (b"\x55\xaa" * ((n + 1) // 2))[:n]
        return
    if pattern != "addr_xor":
        raise ValueError(f"unsupported pattern: {pattern}")

    if n == 0:
        return
    seed = ((pass_index & 0xFFFF) << 48) | ((chunk_index & 0xFFFF) << 32) | _ADDR_SEED
    base_words = [(seed ^ (i * _ADDR_K)) & _MASK64 for i in range(_PAGE_WORDS)]
    base_page = b"".join(struct.pack("<Q", word) for word in base_words)
    base_int = int.from_bytes(base_page, "little")
    full_pages = n // _PAGE_BYTES
    for page in range(full_pages):
        tag = (page * _ADDR_TAG) & _MASK64
        value = base_int ^ (tag * _REPEAT_PAGE)
        start = page * _PAGE_BYTES
        view[start : start + _PAGE_BYTES] = value.to_bytes(_PAGE_BYTES, "little")

    remaining = n - full_pages * _PAGE_BYTES
    if remaining:
        tag = (full_pages * _ADDR_TAG) & _MASK64
        offset = full_pages * _PAGE_BYTES
        word_index = 0
        while remaining >= 8:
            word = base_words[word_index] ^ tag
            view[offset : offset + 8] = word.to_bytes(8, "little")
            offset += 8
            remaining -= 8
            word_index += 1
        if remaining:
            word = base_words[word_index] ^ tag
            view[offset : offset + remaining] = word.to_bytes(8, "little")[:remaining]


def _retarget_addr_xor(
    buf,
    old_chunk: int,
    old_pass: int,
    new_chunk: int,
    new_pass: int,
) -> None:
    """Update an existing addr_xor buffer from (old_chunk, old_pass) to (new_chunk, new_pass)."""
    dc = (old_chunk ^ new_chunk) & 0xFFFF
    dp = (old_pass ^ new_pass) & 0xFFFF
    if dc == 0 and dp == 0:
        return
    view = memoryview(buf).cast("B")
    n = len(view)
    for byte_pos, mask in (
        (4, dc & 0xFF),
        (5, (dc >> 8) & 0xFF),
        (6, dp & 0xFF),
        (7, (dp >> 8) & 0xFF),
    ):
        if mask and byte_pos < n:
            tbl = bytes(b ^ mask for b in range(256))
            view[byte_pos::8] = view[byte_pos::8].tobytes().translate(tbl)


_MEMCMP = None
_MEMCMP_READY = False


def _get_memcmp():
    global _MEMCMP, _MEMCMP_READY
    if not _MEMCMP_READY:
        _MEMCMP_READY = True
        try:
            memcmp = ctypes.CDLL(None).memcmp
            memcmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            memcmp.restype = ctypes.c_int
            _MEMCMP = memcmp
        except (OSError, AttributeError):
            _MEMCMP = None
    return _MEMCMP


def _buffers_equal(observed: memoryview, expected: memoryview) -> bool:
    if observed.format != "B":
        observed = observed.cast("B")
    if expected.format != "B":
        expected = expected.cast("B")
    if len(observed) != len(expected):
        return False
    if not len(observed):
        return True
    try:
        left = ctypes.c_char.from_buffer(observed)
        right = ctypes.c_char.from_buffer(expected)
    except (TypeError, BufferError):
        return observed.tobytes() == expected.tobytes()
    memcmp = _get_memcmp()
    if memcmp is None:
        return observed == expected
    return memcmp(ctypes.addressof(left), ctypes.addressof(right), len(observed)) == 0


def verify_pattern(
    observed: memoryview,
    expected: memoryview,
    chunk_index: int,
    pass_index: int,
    pattern: str,
) -> dict | None:
    observed = memoryview(observed).cast("B")
    expected = memoryview(expected).cast("B")
    if len(observed) != len(expected):
        raise ValueError("observed and expected buffers differ in length")
    if _buffers_equal(observed, expected):
        return None
    lo, hi = 0, len(observed)
    while hi - lo > 65536:
        mid = (lo + hi) // 2
        if not _buffers_equal(observed[lo:mid], expected[lo:mid]):
            hi = mid
        else:
            lo = mid
    for off in range(lo, hi):
        if observed[off] != expected[off]:
            exp_b = int(expected[off])
            obs_b = int(observed[off])
            return {
                "chunk": int(chunk_index),
                "pass": int(pass_index),
                "pattern": pattern,
                "byte_offset": int(off),
                "expected_hex": f"0x{exp_b:02x}",
                "observed_hex": f"0x{obs_b:02x}",
                "xor_hex": f"0x{(exp_b ^ obs_b):02x}",
            }
    return None


def _percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * weight)


def _measure_d2d_samples(
    cu,
    src_ptr: int,
    dst_ptr: int,
    nbytes: int,
    iters: int,
) -> list[float]:
    if nbytes <= 0:
        raise ValueError("nbytes must be positive")
    if iters <= 0:
        raise ValueError("iters must be positive")
    samples: list[float] = []
    for _ in range(iters):
        started = time.perf_counter()
        _check_rc(cu.cuMemcpyDtoD_v2(dst_ptr, src_ptr, nbytes), "cuMemcpyDtoD_v2")
        _check_rc(cu.cuCtxSynchronize(), "cuCtxSynchronize")
        elapsed = time.perf_counter() - started
        if elapsed > 0:
            # Report effective memory bandwidth (read + write VRAM) in decimal GB/s.
            samples.append((2.0 * nbytes) / elapsed / 1e9)
    return samples


def _measure_d2d_pairs(
    cu,
    pairs: list[tuple[int, int]],
    nbytes: int,
    iters: int,
) -> list[float]:
    samples: list[float] = []
    for src_ptr, dst_ptr in pairs:
        samples.extend(_measure_d2d_samples(cu, src_ptr, dst_ptr, nbytes, iters))
    return samples


def measure_d2d_gbps(
    cu,
    src_ptr: int,
    dst_ptr: int,
    nbytes: int,
    iters: int,
) -> tuple[float, float]:
    samples = _measure_d2d_samples(cu, src_ptr, dst_ptr, nbytes, iters)
    if not samples:
        return (0.0, 0.0)
    return (float(statistics.median(samples)), _percentile(samples, 0.10))


def _read_int_file(path: Path) -> int | None:
    try:
        token = path.read_text(encoding="ascii").strip().split()[0]
        return int(token)
    except (OSError, ValueError, IndexError):
        return None


def _read_str_file(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="ascii").strip()
        return text if text else None
    except (OSError, UnicodeDecodeError):
        return None


def _read_hwmon_snapshot(
    pci_bus_id: str | None, hwmon_dir: str
) -> dict[str, int | str | None]:
    if hwmon_dir and hwmon_dir != "auto":
        base = Path(hwmon_dir)
        if any((base / sensor).exists() for sensor in HWMON_SENSORS) or (base / "name").exists():
            dirs = [base]
        else:
            dirs = sorted(base.glob("hwmon*"))
    else:
        base = Path("/sys/class/hwmon")
        dirs = sorted(base.glob("hwmon*"))

    if not dirs:
        return {}

    explicit_dir = bool(hwmon_dir and hwmon_dir != "auto")
    pci_norm = pci_bus_id.lower() if pci_bus_id else None
    matching_by_path: list[Path] = []
    matching_by_name: list[Path] = []
    for directory in dirs:
        if not directory.is_dir():
            continue
        name = ""
        try:
            name = (directory / "name").read_text(encoding="ascii").strip()
        except OSError:
            pass
        matches_path = False
        if pci_norm:
            try:
                real_parts = tuple(part.lower() for part in Path(os.path.realpath(directory)).parts)
                device_parts = tuple(
                    part.lower() for part in Path(os.path.realpath(directory / "device")).parts
                )
                matches_path = pci_norm in real_parts or pci_norm in device_parts
            except OSError:
                matches_path = False
        if explicit_dir:
            matching_by_path.append(directory)
        elif matches_path:
            matching_by_path.append(directory)
        elif name in ("nvdriver", "nvidia"):
            matching_by_name.append(directory)

    if matching_by_path:
        selected = matching_by_path
    elif len(matching_by_name) == 1:
        selected = matching_by_name
    else:
        selected = []
    snapshot: dict[str, int | str | None] = {}
    for directory in selected:
        for sensor in HWMON_SENSORS:
            sensor_path = directory / sensor
            if sensor in snapshot or not sensor_path.exists():
                continue
            if sensor in HWMON_STR_SENSORS:
                snapshot[sensor] = _read_str_file(sensor_path)
            else:
                snapshot[sensor] = _read_int_file(sensor_path)
    return snapshot


def read_hwmon_snapshot(pci_bus_id: str | None) -> dict[str, int | str | None]:
    return _read_hwmon_snapshot(pci_bus_id, HWMON_DIR)


def _patterns_from_arg(patterns) -> list[str]:
    if isinstance(patterns, str):
        items = [part.strip() for part in patterns.split(",")]
    else:
        items = [str(part).strip() for part in patterns]
    items = [item for item in items if item]
    if not items:
        raise GateError("at least one pattern is required")
    for item in items:
        if item not in SUPPORTED_PATTERNS:
            raise GateError(f"unsupported pattern: {item}")
    return items


def _validate_args(args) -> tuple[int, int, int, int, int, list[str]]:
    device = int(getattr(args, "device", 0))
    size_mib = int(getattr(args, "size_mib", 6144))
    chunk_mib = int(getattr(args, "chunk_mib", 256))
    passes = int(getattr(args, "passes", 3))
    d2d_iters = int(getattr(args, "d2d_iters", 20))
    patterns = _patterns_from_arg(getattr(args, "patterns", list(SUPPORTED_PATTERNS)))
    if device < 0:
        raise GateError("--device must be non-negative")
    if chunk_mib <= 0:
        raise GateError("--chunk-mib must be positive")
    if size_mib < chunk_mib:
        raise GateError("--size-mib must be >= --chunk-mib")
    if size_mib % chunk_mib != 0:
        raise GateError("--size-mib must be a multiple of --chunk-mib")
    if passes <= 0:
        raise GateError("--passes must be positive")
    if d2d_iters <= 0:
        raise GateError("--d2d-iters must be positive")
    return device, size_mib, chunk_mib, passes, d2d_iters, patterns


def _check_multi_context(cu, device: int) -> None:
    size = 4 * 1024 * 1024
    tx = bytearray(size)
    rx = bytearray(size)
    fill_pattern(tx, "addr_xor", 0, 0)
    tx_view = (ctypes.c_ubyte * size).from_buffer(tx)
    rx_view = (ctypes.c_ubyte * size).from_buffer(rx)
    tx_addr = ctypes.addressof(tx_view)
    rx_addr = ctypes.addressof(rx_view)
    for attempt in range(2):
        ctx = ctypes.c_void_p()
        _check_rc(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, device), "cuCtxCreate_v2")
        body_ok = False
        cleanup_errors: list[str] = []
        ptr_value: int | None = None
        try:
            ptr = ctypes.c_uint64()
            _check_rc(cu.cuMemAlloc_v2(ctypes.byref(ptr), size), "cuMemAlloc_v2")
            ptr_value = int(ptr.value)
            _check_rc(cu.cuMemcpyHtoD_v2(ptr_value, tx_addr, size), "cuMemcpyHtoD_v2")
            _check_rc(cu.cuMemcpyDtoH_v2(rx_addr, ptr_value, size), "cuMemcpyDtoH_v2")
            _check_rc(cu.cuCtxSynchronize(), "cuCtxSynchronize")
            if not _buffers_equal(memoryview(rx), memoryview(tx)):
                raise GateError(f"multi-context check mismatch on context {attempt}")
            body_ok = True
        finally:
            if ptr_value is not None:
                rc = int(cu.cuMemFree_v2(ptr_value))
                if rc != 0:
                    cleanup_errors.append(f"cuMemFree_v2 failed (CUresult={rc})")
            rc = int(cu.cuCtxDestroy_v2(ctx))
            if rc != 0:
                cleanup_errors.append(f"cuCtxDestroy_v2 failed (CUresult={rc})")
            if body_ok and cleanup_errors:
                raise GateError("; ".join(cleanup_errors))


def _alloc_host_buffer(cu, nbytes: int):
    """Allocate page-locked host buffer when cuMemHostAlloc is available, else bytearray."""
    alloc_fn = getattr(cu, "cuMemHostAlloc", None)
    free_fn = getattr(cu, "cuMemFreeHost", None)
    if alloc_fn is not None and free_fn is not None:
        ptr = ctypes.c_void_p()
        if alloc_fn(ctypes.byref(ptr), nbytes, 0) == 0 and ptr.value:
            buf = (ctypes.c_ubyte * nbytes).from_address(ptr.value)
            return buf, buf, int(ptr.value), ptr.value
    buf = bytearray(nbytes)
    view = (ctypes.c_ubyte * nbytes).from_buffer(buf)
    return buf, view, ctypes.addressof(view), None


def _free_host_buffer(cu, pinned_ptr) -> int:
    if pinned_ptr:
        free_fn = getattr(cu, "cuMemFreeHost", None)
        if free_fn is not None:
            return int(free_fn(pinned_ptr))
    return 0


def _d2d_poison_pattern(pattern: str) -> str:
    return {
        "zero": "ones",
        "ones": "zero",
        "aa55": "55aa",
        "55aa": "aa55",
    }.get(pattern, "ones")


def run_gate(cu, args) -> dict:
    device, size_mib, chunk_mib, passes, d2d_iters, patterns = _validate_args(args)
    hwmon_dir = str(getattr(args, "hwmon_dir", "auto"))
    chunk_bytes = chunk_mib * 1024 * 1024
    n_chunks = size_mib // chunk_mib

    _check_rc(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    _check_rc(cu.cuDeviceGet(ctypes.byref(dev), device), "cuDeviceGet")
    device_id = int(dev.value)
    name_buf = ctypes.create_string_buffer(256)
    _check_rc(cu.cuDeviceGetName(name_buf, len(name_buf), device_id), "cuDeviceGetName")
    device_name = name_buf.value.decode("utf-8", "replace")
    total = ctypes.c_size_t()
    _check_rc(cu.cuDeviceTotalMem_v2(ctypes.byref(total), device_id), "cuDeviceTotalMem_v2")
    total_vram_mib = int(total.value // (1024 * 1024))
    pci_buf = ctypes.create_string_buffer(32)
    _check_rc(cu.cuDeviceGetPCIBusId(pci_buf, len(pci_buf), device_id), "cuDeviceGetPCIBusId")
    pci_bus_id = pci_buf.value.decode("ascii", "replace")

    global HWMON_DIR
    saved_hwmon_dir = HWMON_DIR
    HWMON_DIR = hwmon_dir
    try:
        hwmon_before = read_hwmon_snapshot(pci_bus_id)
    finally:
        HWMON_DIR = saved_hwmon_dir

    ctx = ctypes.c_void_p()
    _check_rc(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, device_id), "cuCtxCreate_v2")
    ptrs: list[int] = []
    tx_buf = None
    rx_buf = None
    tx_pinned = None
    rx_pinned = None

    alloc_ms = 0.0
    h2d_bytes = 0
    h2d_seconds = 0.0
    d2h_bytes = 0
    d2h_seconds = 0.0
    d2d_samples: list[float] = []
    d2d_chunks_touched: set[int] = set()
    bit_flips_detected = 0
    first_mismatch: dict | None = None

    body_ok = False
    try:
        tx_buf, _tx_keep, tx_addr, tx_pinned = _alloc_host_buffer(cu, chunk_bytes)
        rx_buf, _rx_keep, rx_addr, rx_pinned = _alloc_host_buffer(cu, chunk_bytes)

        started = time.perf_counter()
        for _ in range(n_chunks):
            ptr = ctypes.c_uint64()
            _check_rc(cu.cuMemAlloc_v2(ctypes.byref(ptr), chunk_bytes), "cuMemAlloc_v2")
            ptrs.append(int(ptr.value))
        alloc_ms = (time.perf_counter() - started) * 1000.0

        idx_pairs: list[tuple[int, int]] = []
        if len(ptrs) >= 2:
            idx_pairs = [(i, i + 1) for i in range(0, len(ptrs) - 1, 2)]
            if len(ptrs) % 2 == 1:
                idx_pairs.append((len(ptrs) - 3, len(ptrs) - 1))
        d2d_pairs = [(ptrs[src_idx], ptrs[dst_idx]) for src_idx, dst_idx in idx_pairs]
        d2d_src_indices = sorted({src_idx for src_idx, _ in idx_pairs})
        d2d_dst_indices = sorted({dst_idx for _, dst_idx in idx_pairs})
        fixed_d2d_pattern = next((p for p in patterns if p != "addr_xor"), None)

        addr_xor_state: tuple[int, int] | None = None

        for pass_index in range(passes):
            for pattern in patterns:
                chunk_specific = pattern == "addr_xor"
                if not chunk_specific:
                    fill_pattern(tx_buf, pattern, 0, pass_index)
                    addr_xor_state = None
                for chunk_index, ptr in enumerate(ptrs):
                    if chunk_specific:
                        if addr_xor_state is None:
                            fill_pattern(tx_buf, pattern, chunk_index, pass_index)
                        else:
                            _retarget_addr_xor(
                                tx_buf,
                                addr_xor_state[0],
                                addr_xor_state[1],
                                chunk_index,
                                pass_index,
                            )
                        addr_xor_state = (chunk_index, pass_index)
                    started = time.perf_counter()
                    _check_rc(cu.cuMemcpyHtoD_v2(ptr, tx_addr, chunk_bytes), "cuMemcpyHtoD_v2")
                    _check_rc(cu.cuCtxSynchronize(), "cuCtxSynchronize")
                    h2d_seconds += time.perf_counter() - started
                    h2d_bytes += chunk_bytes

                for chunk_index, ptr in enumerate(ptrs):
                    if chunk_specific:
                        if addr_xor_state is None:
                            fill_pattern(tx_buf, pattern, chunk_index, pass_index)
                        else:
                            _retarget_addr_xor(
                                tx_buf,
                                addr_xor_state[0],
                                addr_xor_state[1],
                                chunk_index,
                                pass_index,
                            )
                        addr_xor_state = (chunk_index, pass_index)
                    started = time.perf_counter()
                    _check_rc(cu.cuMemcpyDtoH_v2(rx_addr, ptr, chunk_bytes), "cuMemcpyDtoH_v2")
                    _check_rc(cu.cuCtxSynchronize(), "cuCtxSynchronize")
                    d2h_seconds += time.perf_counter() - started
                    d2h_bytes += chunk_bytes
                    mismatch = verify_pattern(
                        memoryview(rx_buf),
                        memoryview(tx_buf),
                        chunk_index,
                        pass_index,
                        pattern,
                    )
                    if mismatch is not None:
                        bit_flips_detected += 1
                        if first_mismatch is None:
                            first_mismatch = mismatch

                if d2d_pairs:
                    run_d2d = (
                        pattern == fixed_d2d_pattern
                        if fixed_d2d_pattern is not None
                        else pattern == "addr_xor"
                    )
                    if run_d2d:
                        if not chunk_specific:
                            fill_pattern(tx_buf, _d2d_poison_pattern(pattern), 0, pass_index)
                            for dst_idx in d2d_dst_indices:
                                started = time.perf_counter()
                                _check_rc(
                                    cu.cuMemcpyHtoD_v2(ptrs[dst_idx], tx_addr, chunk_bytes),
                                    "cuMemcpyHtoD_v2",
                                )
                                _check_rc(cu.cuCtxSynchronize(), "cuCtxSynchronize")
                                h2d_seconds += time.perf_counter() - started
                                h2d_bytes += chunk_bytes
                            fill_pattern(tx_buf, pattern, 0, pass_index)
                            addr_xor_state = None
                        d2d_samples.extend(
                            _measure_d2d_pairs(cu, d2d_pairs, chunk_bytes, d2d_iters)
                        )
                        for src_idx, dst_idx in idx_pairs:
                            d2d_chunks_touched.add(src_idx)
                            d2d_chunks_touched.add(dst_idx)
                        for src_idx, dst_idx in idx_pairs:
                            if chunk_specific:
                                if addr_xor_state is None:
                                    fill_pattern(tx_buf, pattern, src_idx, pass_index)
                                else:
                                    _retarget_addr_xor(
                                        tx_buf,
                                        addr_xor_state[0],
                                        addr_xor_state[1],
                                        src_idx,
                                        pass_index,
                                    )
                                addr_xor_state = (src_idx, pass_index)
                            started = time.perf_counter()
                            _check_rc(
                                cu.cuMemcpyDtoH_v2(rx_addr, ptrs[dst_idx], chunk_bytes),
                                "cuMemcpyDtoH_v2",
                            )
                            _check_rc(cu.cuCtxSynchronize(), "cuCtxSynchronize")
                            d2h_seconds += time.perf_counter() - started
                            d2h_bytes += chunk_bytes
                            mismatch = verify_pattern(
                                memoryview(rx_buf),
                                memoryview(tx_buf),
                                dst_idx,
                                pass_index,
                                pattern,
                            )
                            if mismatch is not None:
                                bit_flips_detected += 1
                                if first_mismatch is None:
                                    first_mismatch = mismatch
                        for src_idx in d2d_src_indices:
                            if chunk_specific:
                                if addr_xor_state is None:
                                    fill_pattern(tx_buf, pattern, src_idx, pass_index)
                                else:
                                    _retarget_addr_xor(
                                        tx_buf,
                                        addr_xor_state[0],
                                        addr_xor_state[1],
                                        src_idx,
                                        pass_index,
                                    )
                                addr_xor_state = (src_idx, pass_index)
                            started = time.perf_counter()
                            _check_rc(
                                cu.cuMemcpyDtoH_v2(rx_addr, ptrs[src_idx], chunk_bytes),
                                "cuMemcpyDtoH_v2",
                            )
                            _check_rc(cu.cuCtxSynchronize(), "cuCtxSynchronize")
                            d2h_seconds += time.perf_counter() - started
                            d2h_bytes += chunk_bytes
                            mismatch = verify_pattern(
                                memoryview(rx_buf),
                                memoryview(tx_buf),
                                src_idx,
                                pass_index,
                                pattern,
                            )
                            if mismatch is not None:
                                bit_flips_detected += 1
                                if first_mismatch is None:
                                    first_mismatch = mismatch
        body_ok = True
    finally:
        cleanup_errors: list[str] = []
        for ptr in ptrs:
            rc = int(cu.cuMemFree_v2(ptr))
            if rc != 0:
                cleanup_errors.append(f"cuMemFree_v2 failed (CUresult={rc})")
        rc = _free_host_buffer(cu, rx_pinned)
        if rc != 0:
            cleanup_errors.append(f"cuMemFreeHost failed (CUresult={rc})")
        rc = _free_host_buffer(cu, tx_pinned)
        if rc != 0:
            cleanup_errors.append(f"cuMemFreeHost failed (CUresult={rc})")
        rc = int(cu.cuCtxDestroy_v2(ctx))
        if rc != 0:
            cleanup_errors.append(f"cuCtxDestroy_v2 failed (CUresult={rc})")
        if body_ok and cleanup_errors:
            raise GateError("; ".join(cleanup_errors))

    d2d_median = float(statistics.median(d2d_samples)) if d2d_samples else 0.0
    d2d_p10 = _percentile(d2d_samples, 0.10) if d2d_samples else 0.0

    HWMON_DIR = hwmon_dir
    try:
        hwmon_after = read_hwmon_snapshot(pci_bus_id)
    finally:
        HWMON_DIR = saved_hwmon_dir

    if bool(getattr(args, "check_multi_ctx", False)):
        _check_multi_context(cu, device_id)

    return {
        "passed": bit_flips_detected == 0,
        "device_name": device_name,
        "pci_bus_id": pci_bus_id,
        "total_vram_mib": total_vram_mib,
        "tested_mib": size_mib,
        "chunk_mib": chunk_mib,
        "passes": passes,
        "patterns": patterns,
        "alloc_ms": float(alloc_ms),
        "h2d_gbps": (h2d_bytes / h2d_seconds / 1e9) if h2d_seconds > 0 else 0.0,
        "d2h_gbps": (d2h_bytes / d2h_seconds / 1e9) if d2h_seconds > 0 else 0.0,
        "d2d_gbps_median": d2d_median,
        "d2d_gbps_p10": d2d_p10,
        "d2d_payload_gbps_median": d2d_median / 2.0,
        "d2d_bandwidth_convention": "2x_read_plus_write_decimal_gbps",
        "d2d_chunks_covered": len(d2d_chunks_touched),
        "bit_flips_detected": bit_flips_detected,
        "first_mismatch": first_mismatch,
        "hwmon_before": hwmon_before,
        "hwmon_after": hwmon_after,
    }


def _load_cuda() -> ctypes.CDLL:
    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise GateError(f"cannot load libcuda.so.1: {exc}") from exc
    cu.cuInit.argtypes = [ctypes.c_uint]
    cu.cuInit.restype = ctypes.c_int
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cu.cuDeviceGet.restype = ctypes.c_int
    cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    cu.cuDeviceGetName.restype = ctypes.c_int
    cu.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
    cu.cuDeviceTotalMem_v2.restype = ctypes.c_int
    cu.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    cu.cuDeviceGetPCIBusId.restype = ctypes.c_int
    cu.cuCtxCreate_v2.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint,
        ctypes.c_int,
    ]
    cu.cuCtxCreate_v2.restype = ctypes.c_int
    cu.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    cu.cuCtxDestroy_v2.restype = ctypes.c_int
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu.cuMemAlloc_v2.restype = ctypes.c_int
    cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    cu.cuMemFree_v2.restype = ctypes.c_int
    try:
        cu.cuMemHostAlloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        cu.cuMemHostAlloc.restype = ctypes.c_int
        cu.cuMemFreeHost.argtypes = [ctypes.c_void_p]
        cu.cuMemFreeHost.restype = ctypes.c_int
    except AttributeError:
        pass
    cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cu.cuMemcpyHtoD_v2.restype = ctypes.c_int
    cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.restype = ctypes.c_int
    cu.cuMemcpyDtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
    cu.cuMemcpyDtoD_v2.restype = ctypes.c_int
    cu.cuCtxSynchronize.argtypes = []
    cu.cuCtxSynchronize.restype = ctypes.c_int
    return cu


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateError(message)


def self_test() -> None:
    small_size = 131072 + 8
    for pattern in SUPPORTED_PATTERNS:
        first = bytearray(small_size)
        second = bytearray(small_size)
        fill_pattern(first, pattern, 3, 2)
        fill_pattern(second, pattern, 3, 2)
        _require(first == second, f"{pattern}: deterministic fill mismatch")
        _require(
            verify_pattern(memoryview(first), memoryview(second), 3, 2, pattern) is None,
            f"{pattern}: verify_pattern reported unexpected mismatch",
        )
        flip_at = small_size - 3
        second[flip_at] ^= 0x01
        mismatch = verify_pattern(memoryview(first), memoryview(second), 3, 2, pattern)
        _require(mismatch is not None, f"{pattern}: verify_pattern missed injected bit flip")
        _require(
            mismatch["chunk"] == 3 and mismatch["pass"] == 2,
            f"{pattern}: unexpected mismatch coordinates {mismatch}",
        )
        _require(mismatch["pattern"] == pattern, f"{pattern}: wrong pattern tag")
        _require(mismatch["byte_offset"] == flip_at, f"{pattern}: wrong byte_offset")
        _require(mismatch["xor_hex"] == "0x01", f"{pattern}: wrong xor_hex")

    alt_chunk = bytearray(small_size)
    alt_pass = bytearray(small_size)
    base = bytearray(small_size)
    fill_pattern(base, "addr_xor", 1, 1)
    fill_pattern(alt_chunk, "addr_xor", 2, 1)
    fill_pattern(alt_pass, "addr_xor", 1, 2)
    _require(base != alt_chunk and base != alt_pass, "addr_xor seed sensitivity failed")

    retargeted = bytearray(base)
    _retarget_addr_xor(retargeted, 1, 1, 2, 1)
    _require(retargeted == alt_chunk, "_retarget_addr_xor chunk update mismatch")
    _retarget_addr_xor(retargeted, 2, 1, 1, 2)
    _require(retargeted == alt_pass, "_retarget_addr_xor pass update mismatch")

    big = bytearray(256 * 1024 * 1024)
    started = time.perf_counter()
    fill_pattern(big, "addr_xor", 0, 0)
    elapsed = time.perf_counter() - started
    _require(elapsed < 5.0, f"addr_xor 256 MiB took {elapsed:.3f}s")
    _require(
        verify_pattern(memoryview(big), memoryview(big), 0, 0, "addr_xor") is None,
        "addr_xor 256 MiB self-verification failed",
    )
    try:
        fill_pattern(bytearray(8), "nope", 0, 0)
    except ValueError:
        pass
    else:
        raise GateError("unsupported pattern accepted")
    print(f"self-test: OK (addr_xor 256 MiB filled in {elapsed:.3f}s)")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        raise GateError(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--size-mib", type=int, default=6144)
    parser.add_argument("--chunk-mib", type=int, default=256)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--patterns", default=",".join(SUPPORTED_PATTERNS))
    parser.add_argument("--d2d-iters", type=int, default=20)
    parser.add_argument("--hwmon-dir", default="auto")
    parser.add_argument("--json-out")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-multi-ctx", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        if args.self_test:
            self_test()
            return 0
        _validate_args(args)
        cu = _load_cuda()
        summary = run_gate(cu, args)
    except (GateError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json_out:
        out_path = Path(args.json_out)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.json_out}: {exc}", file=sys.stderr)
            return 1

    if summary["bit_flips_detected"] > 0:
        print(
            f"FAIL: {summary['bit_flips_detected']} mismatch(es), first={summary['first_mismatch']}",
            file=sys.stderr,
        )
        return 2
    print(
        f"PASS: {summary['device_name']} tested={summary['tested_mib']} MiB "
        f"d2d={summary['d2d_gbps_median']:.2f} GB/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
