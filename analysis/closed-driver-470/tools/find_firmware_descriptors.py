#!/usr/bin/env python3
"""Find firmware descriptors in an NVIDIA userspace library.

An earlier version of this file assumed that the 470 driver pushes the
per-chip GPU firmware (the falcon microcode the kernel's `flcnLoadUcode`
consumes) from userspace through the `nv_put_firmware` interface, so the
payloads would live in `libcuda` rather than in the kernel module.  That is
wrong: `evidence/Kepler470FirmwareSource.txt` shows the 470 stack never
requests the per-chip images at all -- the kernel module has one
`request_firmware` call site (GSP only) and no userspace library mentions
`gk20a`.  The proprietary driver keeps its per-chip data in encrypted netlists
inside `nv-kernel.o_binary`.

The scan is kept because it is the right shape for the question it asks, and
its result for the 470 userspace libraries is negative: there is no such
descriptor table there.

A firmware descriptor is a 32-byte structure:

    +0x00  u32  decoded size
    +0x04  u32  stored (compressed) size
    +0x08  u64  pointer to the stored bytes
    +0x10  u32  flags (bit 0 = the stored bytes are a raw-deflate stream)

This script scans a shared library's initialized data for that structure and
prints the descriptors it finds, together with the SHA-256 of the decoded
payload so they can be identified without committing the blob.

Usage:
    find_firmware_descriptors.py <library> [--min-size 256]
"""

import argparse
import collections
import hashlib
import struct
import subprocess
import sys
import zlib

DATA_SECTIONS = (
    ".rodata",
    ".rodata.cst1",
    ".rodata.cst1.8",
    ".data.rel.ro",
    ".data",
    ".data.rel.ro.local",
)


def elf_regions(path):
    out = subprocess.run(
        ["readelf", "-S", "-W", path], check=True, capture_output=True, text=True
    ).stdout
    regions = {}
    for line in out.splitlines():
        if "]" not in line:
            continue
        fields = line.split("]", 1)[1].split()
        if len(fields) < 5:
            continue
        name = fields[0].split()[0]
        if name not in DATA_SECTIONS:
            continue
        try:
            addr = int(fields[2], 16)
            offset = int(fields[3], 16)
        except ValueError:
            continue
        with open(path, "rb") as handle:
            handle.seek(offset)
            regions[addr] = handle.read()
    return regions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library")
    parser.add_argument("--min-size", type=int, default=256)
    parser.add_argument("--max-size", type=int, default=64 << 20)
    args = parser.parse_args(argv)

    regions = elf_regions(args.library)
    if not regions:
        print("no initialized data sections found")
        return 1
    print("sections: " + ", ".join(
        f"0x{a:x}+{len(d)}" for a, d in regions.items()))

    def read(addr, length):
        for base, data in regions.items():
            if base <= addr and addr + length <= base + len(data):
                return data[addr - base:addr - base + length]
        return None

    hits = []
    for base, data in regions.items():
        for off in range(0, len(data) - 0x18, 4):
            decoded = struct.unpack_from("<I", data, off)[0]
            stored = struct.unpack_from("<I", data, off + 4)[0]
            if not (args.min_size <= decoded <= args.max_size):
                continue
            if not (args.min_size <= stored <= args.max_size) or stored > decoded * 4:
                continue
            ptr = struct.unpack_from("<Q", data, off + 8)[0]
            flags = struct.unpack_from("<I", data, off + 0x10)[0]
            if flags & ~0x1F:
                continue
            blob = read(ptr, stored)
            if blob is None:
                continue
            payload = None
            if flags & 1:
                try:
                    inflater = zlib.decompressobj(-15)
                    out = inflater.decompress(blob)
                    if inflater.eof and len(out) == decoded:
                        payload = out
                except zlib.error:
                    payload = None
            elif stored == decoded:
                payload = blob
            if payload is None:
                continue
            hits.append((base + off, decoded, stored, flags, ptr,
                         hashlib.sha256(payload).hexdigest()))

    print(f"=== {len(hits)} firmware descriptor(s) in {args.library} ===")
    by_flags = collections.Counter(hit[3] for hit in hits)
    print("  flags histogram: " + ", ".join(
        f"0x{f:x}x{n}" for f, n in sorted(by_flags.items())))
    for addr, decoded, stored, flags, ptr, digest in hits[:80]:
        print(f"  descriptor @ 0x{addr:x}  decoded {decoded}  stored {stored}  "
              f"flags 0x{flags:x}  data @ 0x{ptr:x}  sha256 {digest[:16]}…")
    if len(hits) > 80:
        print(f"  ... {len(hits) - 80} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
