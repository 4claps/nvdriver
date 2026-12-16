#!/usr/bin/env python3
"""probe_a034.py: RM control 0x2080a034 (NV2080 perf, 20-byte params) on one GPU, for nvdriver #1382 / #1415.

Adapted from the repository's tools/probe_fb_stats.py (same client / device / subdevice sequence), with the FB queries
replaced by 0x2080a034, issued twice: params pre-filled with 0x00, then with 0xa5, so bytes the control leaves
untouched show as the fill. Read-only: nothing is written to the GPU. Prints one JSON object.

    timeout -k 10 60 python3 probe_a034.py [GPU_INDEX] > a034.json

GPU_INDEX is the probe order (NV0000_CTRL_CMD_GPU_GET_PROBED_IDS), default 0. The /dev/nvidiaN minor comes from
/proc/driver/nvidia/gpus/<bdf>/information; NV_DEVICE_MINOR overrides it (under tools/rmapi_namespace_launcher.py
the GPU is /dev/nvidia0 and that file is absent):

    NV_DEVICE_MINOR=0 timeout -k 10 60 python3 tools/rmapi_namespace_launcher.py --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 \
        --bdf 0=<bdf> -- python3 -u probe_a034.py 0

Exit status: 0 when both queries succeeded, 1 when the setup failed, 2 when a query returned non-zero status,
3 when its own deadline expired.
"""
import ctypes
import fcntl
import json
import os
import signal
import struct
import sys

NV_IOCTL = lambda nr, size: 0xC0000000 | (size << 16) | (ord("F") << 8) | nr  # noqa: E731
ESC_CHECK_VERSION = NV_IOCTL(0xD2, 72)
ESC_REGISTER_FD = NV_IOCTL(0xC9, 4)
ESC_FREE = NV_IOCTL(0x29, 16)
ESC_CONTROL = NV_IOCTL(0x2A, 32)
ESC_ALLOC = NV_IOCTL(0x2B, 48)


def buf(data):
    b = ctypes.create_string_buffer(bytes(data), len(data))
    return b, ctypes.addressof(b)


def ioctl(fd, req, data):
    b = bytearray(data)
    fcntl.ioctl(fd, req, b, True)
    return b


def alloc(ctl, root, parent, new, cls, params=None):
    # as nvidia-smi: a pointer to the class's parameters with paramsSize 0 (the RM copies them at the class's own
    # size: NV0080_ALLOC_PARAMETERS / NV2080_ALLOC_PARAMETERS, zero = device / subdevice 0); none for the client
    keep, addr = buf(params) if params is not None else (None, 0)
    b = ioctl(ctl, ESC_ALLOC, struct.pack("<IIII QQ III I", root, parent, new, cls, addr, 0, 0, 0, 0, 0))
    del keep
    return struct.unpack_from("<I", b, 8)[0], struct.unpack_from("<I", b, 40)[0]


def control(ctl, client, obj, cmd, size, init=b""):
    p, addr = buf(init.ljust(size, b"\0"))
    b = ioctl(ctl, ESC_CONTROL, struct.pack("<IIII QII", client, obj, cmd, 0, addr, size, 0))
    return struct.unpack_from("<I", b, 28)[0], p.raw


def stats_entry(raw, at):
    reserved_heap, reserved_heap_free, reserved = struct.unpack_from("<QQQ", raw, at)
    owners = {}
    for i in range(201):
        alloc_size, blocks, rsvd = struct.unpack_from("<QI4xQ", raw, at + 24 + 24 * i)
        if alloc_size or blocks or rsvd:
            owners[i + 1] = {"alloc": alloc_size, "blocks": blocks, "rsvd": rsvd}
    return {"reserved_heap": reserved_heap, "reserved_heap_free": reserved_heap_free, "reserved": reserved,
            "owners_by_tag_minus_min": owners}


def main() -> int:
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out = {}
    for path in ("/proc/driver/nvidia/version", "/proc/driver/nvidia_rs/version"):
        try:
            with open(path) as f:
                out["driver"] = f.readline().strip()
            break
        except OSError:
            pass
    ctl = os.open("/dev/nvidiactl", os.O_RDWR)
    dev = None
    client = 0
    try:
        # NV_RM_API_VERSION_CMD_QUERY ('2') returns the driver's version string; the strict check then registers it
        q = ioctl(ctl, ESC_CHECK_VERSION, struct.pack("<II64s", ord("2"), 0, b""))
        version = bytes(q[8:72]).split(b"\0", 1)[0]
        out["rm_api_version"] = version.decode(errors="replace")
        ioctl(ctl, ESC_CHECK_VERSION, struct.pack("<II64s", 0, 0, version))
        client, st = alloc(ctl, 0, 0, 0, 0)
        if st:
            out["error"] = f"client alloc {st:#x}"
            return 1
        st, probed = control(ctl, client, client, 0x214, 384)
        ids = [i for i in struct.unpack_from("<32I", probed) if i != 0xFFFFFFFF]
        if st or index >= len(ids):
            out["error"] = f"probed ids {st:#x} {ids}"
            return 1
        gpu = ids[index]
        out["gpu_id"] = hex(gpu)
        # NV0000_CTRL_GPU_GET_PCI_INFO_PARAMS: gpuId, domain, bus (u16), slot (u16); answered for a probed GPU
        st, raw = control(ctl, client, client, 0x21B, 12, struct.pack("<I", gpu))
        if st:
            out["error"] = f"pci info {gpu:#x}: {st:#x}"
            return 1
        domain, bus, slot = struct.unpack_from("<IHH", raw, 4)
        bdf = f"{domain:04x}:{bus:02x}:{slot:02x}.0"
        out["bdf"] = bdf
        minor = device_minor(bdf)
        if minor is None:
            out["error"] = f"no Device Minor for {bdf} in /proc/driver/nvidia/gpus"
            return 1
        out["device_minor"] = minor
        # held open until the end: the open initializes the GPU, and the id queries below need it initialized
        dev = os.open(f"/dev/nvidia{minor}", os.O_RDWR)
        st, _ = control(ctl, client, client, 0x215, 132, struct.pack("<32I", gpu, *([0xFFFFFFFF] * 31)))
        out["attach_status"] = st
        if st:
            out["error"] = f"attach {gpu:#x}: {st:#x}"
            return 1
        # NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS: gpuId, gpuFlags, deviceInstance, subDeviceInstance, ... (32 bytes)
        st, raw = control(ctl, client, client, 0x205, 32, struct.pack("<I", gpu))
        if st:
            out["error"] = f"id info {gpu:#x}: {st:#x}"
            return 1
        dev_inst, sub_inst = struct.unpack_from("<II", raw, 8)
        out["device_instance"], out["subdevice_instance"] = dev_inst, sub_inst
        ioctl(dev, ESC_REGISTER_FD, struct.pack("<i", ctl))
        # NV0080_ALLOC_PARAMETERS.deviceId / NV2080_ALLOC_PARAMETERS.subDeviceId (rest zero)
        device, st = alloc(ctl, client, client, 0x5AA50020, 0x80, struct.pack("<I", dev_inst).ljust(128, b"\0"))
        if st:
            out["error"] = f"device alloc {st:#x}"
            return 1
        sub, st = alloc(ctl, client, device, 0x5AA50030, 0x2080, struct.pack("<I", sub_inst).ljust(64, b"\0"))
        if st:
            out["error"] = f"subdevice alloc {st:#x}"
            return 1
        # NV2080_CTRL_CMD_PERF_GET_... 0x2080a034 (20-byte params, #1382), issued twice: params pre-filled with
        # zeros, then with 0xa5, so bytes the control leaves untouched show as the fill.
        for fill in (0x00, 0xA5):
            st, raw = control(ctl, client, sub, 0x2080A034, 20, bytes([fill]) * 20)
            out[f"a034_fill_{fill:02x}"] = {"status": st, "bytes": raw[:20].hex(" ")}
        return 0 if all(out[k]["status"] == 0 for k in ("a034_fill_00", "a034_fill_a5")) else 2
    finally:
        if client:
            try:
                ioctl(ctl, ESC_FREE, struct.pack("<IIII", client, client, client, 0))
            except OSError:
                pass
        if dev is not None:
            os.close(dev)
        os.close(ctl)
        print(json.dumps(out, indent=1))


def device_minor(bdf: str):
    """`Device Minor` of the GPU at `bdf` as the loaded driver reports it (stock and nvidia_rs alike).

    `NV_DEVICE_MINOR` overrides it: under `tools/rmapi_namespace_launcher.py` the GPU is `/dev/nvidia0` and
    `/proc/driver/nvidia/gpus/<bdf>/` has no information file."""
    if os.environ.get("NV_DEVICE_MINOR"):
        return int(os.environ["NV_DEVICE_MINOR"])
    try:
        with open(f"/proc/driver/nvidia/gpus/{bdf}/information") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key.strip() == "Device Minor":
                    return int(value.strip())
    except (OSError, ValueError):
        pass
    return None


DEADLINE_S = 45


class DeadlineExpired(Exception):
    pass


def _expired(_signum, _frame):
    raise DeadlineExpired


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, _expired)
    signal.alarm(DEADLINE_S)
    try:
        rc = main()
    except DeadlineExpired:
        print(f"probe_a034: deadline of {DEADLINE_S} s expired", file=sys.stderr)
        rc = 3
    raise SystemExit(rc)
