#!/usr/bin/env python3
"""VRAM persistence probe for gb202_reload.sh (ctypes on libcuda, stdlib only, no nvcc).

    vram_pattern.py fill N MIB     N buffers of MIB MiB, each filled with its own 8-byte word,
                                   read back in full (the positive control), freed
    vram_pattern.py scan N MIB     N fresh buffers of MIB MiB, never written; counts words of any
                                   fill pattern or the foreign word: {"hits":..,"words":..}
    vram_pattern.py inload N MIB   fill N MIB in a child process, then hold all free VRAM (MIB MiB
                                   chunks, halved down to 2 MiB until none fits) and count pattern
                                   words in one 8-byte sample per 64 KiB page:
                                   {"hits":..,"words":..,"bytes":..,"free":..,"covered":..}; exit 3
                                   when the sweep held less than N * MIB MiB, or stopped more
                                   than SWEEP_SLACK short of the free VRAM it read after the fill
    vram_pattern.py pramin RES BASE MIB N
                                   with no driver bound, writes the foreign word (patterns(N + 1)[N])
                                   every 64 KiB of VRAM [BASE, BASE + MIB MiB) through BAR0's PRAMIN
                                   window (RES: the function's sysfs resource0; BASE: 0x hex) and reads it back
    vram_pattern.py big PCT SINCE  one cuMemAlloc of PCT% of free VRAM right after a load; SINCE is
                                   /proc/uptime at the load. Records the time, not a pass/fail
    vram_pattern.py buildid NOTES  the GNU build-id in hex of a raw ELF note file such as
                                   /sys/module/nvidia_rs/notes/.note.gnu.build-id; exit 1 when none
    vram_pattern.py verdict STEP=RC ... inload_hits=H rmmod_hits=H unbind_hits=H
                                   ko_build_id=X start_build_id=X insmod_build_id=X bind_build_id=X
                                   the check's one JSON line
"""
import ctypes
import json
import mmap
import os
import string
import struct
import subprocess
import sys
import time

MIB = 1 << 20
M64 = (1 << 64) - 1
HIT_KEYS = ("inload", "rmmod", "unbind")
# srcversion hashes only a module's C sources, so two Rust builds can share it; the linker's
# build-id covers every byte linked in.
ID_KEYS = ("ko_build_id", "start_build_id", "insmod_build_id", "bind_build_id")
NT_GNU_BUILD_ID = 3
# NV_XAL_EP_BAR0_WINDOW (Hopper and later, gb202/pri_nv_xal_ep.h): BASE = VRAM offset >> 16,
# TARGET 0 = video memory. NV_PRAMIN is the 1 MiB window at BAR0 0x700000 (gb202/dev_ram.h).
BAR0_WINDOW = 0x10FD40
PRAMIN = 0x700000
FOREIGN_STRIDE = 64 << 10
TIMEOUT_MS = 2000  # SCRUB_TIMEOUT_US in kernel/ga10x_scrub.rs
SAMPLE = 64 << 10  # the scrub page: a fill word fills every page it touched
MIN_CHUNK = 2 * MIB
# What a sweep that really filled VRAM may still leave of the free count it read: free gaps under
# MIN_CHUNK, and the page tables and RM objects its own allocations add after the read (under
# 1 MiB of page tables for 95 GiB of 2 MiB pages). An OOM with more than this free is a stall (a
# scrub-wait timeout or a held gpu), not a full VRAM.
SWEEP_SLACK = 32 * MIB
CUDA_ERROR_OUT_OF_MEMORY = 2


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return x, z ^ (z >> 31)


def patterns(n):
    """Buffer i's fill word. Eight nonzero, distinct bytes: a word with distinct bytes cannot
    overlap a shifted copy of itself, so bytes.count() over a run of copies counts every copy."""
    out = []
    x = 0x6A09E667F3BCC908
    while len(out) < n:
        x, z = _splitmix64(x)
        b = z.to_bytes(8, "little")
        if 0 not in b and len(set(b)) == 8 and b not in out:
            out.append(b)
    return out


def count_hits(data, pats):
    # ponytail: counts occurrences at any byte offset, not only 8-aligned words. A fill word is
    # always aligned; an unaligned match needs two foreign words to line up by chance and only
    # makes the check stricter. Exact aligned counting needs numpy, which the guest may lack.
    return sum(data.count(p) for p in pats)


def note_build_id(data):
    """The NT_GNU_BUILD_ID desc in hex from a run of ELF notes (native byte order), "" when none.
    Each note is namesz, descsz, type, then name and desc, each padded to 4 bytes."""
    off = 0
    while off + 12 <= len(data):
        namesz, descsz, ntype = struct.unpack_from("=III", data, off)
        desc = off + 12 + (namesz + 3 & ~3)
        if desc + descsz > len(data):
            break
        if ntype == NT_GNU_BUILD_ID and descsz and data[off + 12:off + 12 + namesz] == b"GNU\0":
            return data[desc:desc + descsz].hex()
        off = desc + (descsz + 3 & ~3)
    return ""


def verdict(args):
    steps = {}
    hits = {k: None for k in HIT_KEYS}
    ids = {k: "" for k in ID_KEYS}
    for arg in args:
        key, _, val = arg.partition("=")
        if key.endswith("_hits") and key[:-5] in hits:
            hits[key[:-5]] = int(val) if val.isdigit() else None
        elif key in ids:
            ids[key] = val.lower() if val and all(c in string.hexdigits for c in val) else ""
        elif key.endswith("_srcversion"):
            pass
        else:
            steps[key] = int(val) if val.lstrip("-").isdigit() else val
    # The module at start (phase a), after the insmod (b) and after the rebind (c) must each be the
    # .ko under test.
    ko = ids["ko_build_id"]
    bad = next((k for k in ID_KEYS[1:] if ids[k] != ko), None)
    if not ko:
        reason = "the .ko has no GNU build-id note (readelf -n): cannot tell which build is loaded"
    elif bad:
        reason = "%s=%s differs from ko_build_id=%s" % (bad, ids[bad] or "none", ko)
    else:
        reason = None
    failed = next((k for k, rc in steps.items() if rc != 0), None)
    if not ko or (failed is None and reason):
        failed = "build_id"
    passed = bool(steps) and failed is None and all(h == 0 for h in hits.values())
    out = {"check": "vram_reload"}
    out.update({k + "_hits": hits[k] for k in ("rmmod", "unbind", "inload")})
    out.update({"build_id_match": reason is None, "build_id_reason": reason, "build_ids": ids,
                "passed": passed, "failed_step": failed, "steps": steps})
    return out


def uptime():
    with open("/proc/uptime") as f:
        return float(f.read().split()[0])


class Cuda:
    def __init__(self):
        lib = ctypes.CDLL("libcuda.so.1")
        u64, size, host = ctypes.c_uint64, ctypes.c_size_t, ctypes.c_char_p
        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(u64), size]
        lib.cuMemFree_v2.argtypes = [u64]
        lib.cuMemcpyHtoD_v2.argtypes = [u64, host, size]
        lib.cuMemcpyDtoH_v2.argtypes = [host, u64, size]
        lib.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(size), ctypes.POINTER(size)]
        self.lib = lib
        self.call("cuInit", 0)
        dev = ctypes.c_int()
        self.call("cuDeviceGet", ctypes.byref(dev), 0)
        ctx = ctypes.c_void_p()
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(ctx), dev)
        self.call("cuCtxSetCurrent", ctx)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError("%s -> CUresult %d" % (name, rc))

    def alloc(self, nbytes):
        p = ctypes.c_uint64()
        self.call("cuMemAlloc_v2", ctypes.byref(p), nbytes)
        return p.value

    def try_alloc(self, nbytes):
        """None when VRAM is full."""
        p = ctypes.c_uint64()
        rc = self.lib.cuMemAlloc_v2(ctypes.byref(p), nbytes)
        if rc == CUDA_ERROR_OUT_OF_MEMORY:
            return None
        if rc:
            raise RuntimeError("cuMemAlloc_v2 -> CUresult %d" % rc)
        return p.value

    def free(self, ptr):
        self.call("cuMemFree_v2", ptr)

    def mem_free(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        return free.value

    def read(self, ptr, buf):
        self.call("cuMemcpyDtoH_v2", buf, ptr, len(buf))
        self.call("cuCtxSynchronize")
        return buf.raw


def fill(n, mib):
    cu = Cuda()
    nbytes = mib * MIB
    pats = patterns(n)
    ptrs = [cu.alloc(nbytes) for _ in range(n)]
    for ptr, p in zip(ptrs, pats):
        cu.call("cuMemcpyHtoD_v2", ptr, p * (nbytes // 8), nbytes)
    cu.call("cuCtxSynchronize")
    buf = ctypes.create_string_buffer(nbytes)
    for i, (ptr, p) in enumerate(zip(ptrs, pats)):
        got = count_hits(cu.read(ptr, buf), [p])
        if got != nbytes // 8:
            print(json.dumps({"error": "fill_readback", "buffer": i, "hits": got, "want": nbytes // 8}))
            return 3
    for ptr in ptrs:
        cu.call("cuMemFree_v2", ptr)
    print(json.dumps({"filled": n, "mib": mib, "words": n * nbytes // 8}, separators=(",", ":")))
    return 0


def scan(n, mib):
    cu = Cuda()
    nbytes = mib * MIB
    pats = patterns(n + 1)
    ptrs = [cu.alloc(nbytes) for _ in range(n)]
    buf = ctypes.create_string_buffer(nbytes)
    hits = sum(count_hits(cu.read(ptr, buf), pats) for ptr in ptrs)
    for ptr in ptrs:
        cu.call("cuMemFree_v2", ptr)
    print(json.dumps({"hits": hits, "words": n * nbytes // 8}, separators=(",", ":")))
    return 0


def fill_child(n, mib):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "fill", str(n), str(mib)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    sys.stdout.write(r.stdout)
    return r.returncode


def inload(n, mib, cu=None, run_fill=fill_child):
    """`scan` takes N fresh buffers, and nothing says the allocator hands back the frames `fill`
    freed. This holds every free byte instead: the sweep ends only when no 2 MiB block is left,
    so fill's frames are in it whatever order they come back in. This context is opened before
    the fill so its own setup does not land on those frames."""
    # ponytail: a free leftover under 2 MiB, and frames this context takes lazily after the
    # fill, are not swept. Upgrade path: record fill's physical frames through a debug ioctl.
    cu = cu or Cuda()
    warm = cu.try_alloc(MIN_CHUNK)
    if warm is not None:
        cu.read(warm, ctypes.create_string_buffer(MIN_CHUNK))
        cu.free(warm)
    rc = run_fill(n, mib)
    if rc:
        return rc
    free = cu.mem_free()
    pats = patterns(n + 1)
    ptrs, samples, swept = [], [], 0
    chunk = mib * MIB
    buf = ctypes.create_string_buffer(chunk)
    try:
        while chunk >= MIN_CHUNK:
            ptr = cu.try_alloc(chunk)
            if ptr is None:
                chunk //= 2
                buf = ctypes.create_string_buffer(chunk)
                continue
            ptrs.append(ptr)
            samples.append(memoryview(cu.read(ptr, buf)).cast("Q")[::SAMPLE // 8].tobytes())
            swept += chunk
    finally:
        for ptr in ptrs:
            cu.free(ptr)
    data = b"".join(samples)
    # ponytail: up to SWEEP_SLACK of fill's frames can sit in an unswept tail. Upgrade path: the
    # debug ioctl above.
    covered = swept >= max(free - SWEEP_SLACK, n * mib * MIB)
    print(json.dumps({"hits": count_hits(data, pats), "words": len(data) // 8, "bytes": swept, "free": free,
                      "covered": covered}, separators=(",", ":")))
    return 0 if covered else 3


def rd32(mm, off):
    return ctypes.c_uint32.from_buffer(mm, off).value


def wr32(mm, off, val):
    ctypes.c_uint32.from_buffer(mm, off).value = val


def pramin(res, base, nbytes, n):
    word = patterns(n + 1)[n]
    lo, hi = int.from_bytes(word[:4], "little"), int.from_bytes(word[4:], "little")
    fd = os.open(res, os.O_RDWR)
    try:
        mm = mmap.mmap(fd, PRAMIN + MIB, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    finally:
        os.close(fd)

    def rd(off):
        return rd32(mm, off)

    def wr(off, val):
        wr32(mm, off, val)

    saved = rd(BAR0_WINDOW)
    written = back = 0
    try:
        fb = base & ~7
        while fb < base + nbytes:
            wr(BAR0_WINDOW, fb >> 16)
            rd(BAR0_WINDOW)
            off = PRAMIN + (fb & 0xFFFF)
            wr(off, lo)
            wr(off + 4, hi)
            written += 1
            back += rd(off) == lo and rd(off + 4) == hi
            fb += FOREIGN_STRIDE
    finally:
        wr(BAR0_WINDOW, saved)
        rd(BAR0_WINDOW)
        mm.close()
    print(json.dumps({"written": written, "readback": back, "base": base, "bytes": nbytes}, separators=(",", ":")))
    return 0 if written and back == written else 3


def big(pct, since):
    cu = Cuda()
    t_init = uptime()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    cu.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
    nbytes = free.value * pct // 100 & ~(2 * MIB - 1)
    p = ctypes.c_uint64()
    t = time.monotonic()
    rc = cu.lib.cuMemAlloc_v2(ctypes.byref(p), nbytes)
    ms = (time.monotonic() - t) * 1000
    if rc == 0:
        cu.call("cuMemFree_v2", p.value)
    print(json.dumps({"pct": pct, "free": free.value, "bytes": nbytes, "init_s": round(t_init - since, 2),
                      "alloc_ms": round(ms, 1), "alloc_rc": rc, "timeout": rc != 0 or ms >= TIMEOUT_MS},
                     separators=(",", ":")))
    return 0


def main(argv):
    if argv[:1] == ["verdict"]:
        print(json.dumps(verdict(argv[1:]), separators=(",", ":")))
        return 0
    if len(argv) == 2 and argv[0] == "buildid":
        # stdout is the id or nothing: the caller stores it as is.
        try:
            with open(argv[1], "rb") as f:
                bid = note_build_id(f.read())
        except OSError as e:
            sys.stderr.write("%s\n" % e)
            return 2
        if bid:
            print(bid)
        return 0 if bid else 1
    try:
        if len(argv) == 5 and argv[0] == "pramin":
            return pramin(argv[1], int(argv[2], 0), int(argv[3]) * MIB, int(argv[4]))
        if len(argv) == 3 and argv[0] == "big" and argv[1].isdigit():
            return big(int(argv[1]), float(argv[2]))
    except (OSError, RuntimeError, ValueError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    if len(argv) == 3 and argv[0] in ("fill", "scan", "inload") and argv[1].isdigit() and argv[2].isdigit():
        try:
            return {"fill": fill, "scan": scan, "inload": inload}[argv[0]](int(argv[1]), int(argv[2]))
        except (OSError, RuntimeError) as e:
            print(json.dumps({"error": str(e)}))
            return 2
    sys.stderr.write(__doc__)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
