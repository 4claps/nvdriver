#!/usr/bin/env python3
"""Locate the 470 driver's RM class table and extract its class IDs.

The 580 driver's class table is 279 records of 56 bytes at `.data+0xb620`,
with the 16-bit external class ID as the first field of each record (see
`tools/check_uvm_gpu_ops_binary.py` and `analysis/closed-driver-580/uvm.md`).
The 470 driver carries the same structure.

This scanner slides a 56-byte record window over the module's initialized
data and scores each offset by how many records start with a plausible RM
class ID.  A real class table scores high at every one of its 279 records;
string data and code do not.

RM class IDs in NVIDIA drivers are 16-bit values.  Their low byte is the
engine role and is stable across driver generations:

    0x6f = channel / GPFIFO
    0x97 = 3D / graphics
    0xb5 = DMA copy
    0xc0 = compute

The high byte is the chip instance, so one table row set = one chip family.

Usage:
    find_470_class_table.py <module.ko> [--record-size 56]
"""

import argparse
import struct
import subprocess
import sys

DATA_SECTIONS = (
    ".rodata",
    ".rodata.cst2",
    ".gspfwhash-rodata",
    ".data",
    ".exit.data",
    ".init.data",
)

ROLE_BYTES = {0x6f, 0x97, 0xb5, 0xc0}

# Known class IDs from the 580 driver, used to recognise the record layout.
KNOWN_580 = {
    0x906f, 0xa06f, 0xa16f, 0xb06f, 0xb069, 0xb0b5, 0xb0c0, 0xb1c0,
    0xc06f, 0xc0b5, 0xc0c0, 0xc1b5, 0xc1c0, 0xc365, 0xc369, 0xc36f,
    0xc3b5, 0xc3c0, 0xc46f, 0xc4c0, 0xc56f, 0xc5b5, 0xc5c0, 0xc6b5,
    0xc6c0, 0xc7b5, 0xc7c0, 0xc86f, 0xc8b5, 0xc96f, 0xc9b5, 0xca6f,
    0xcab5, 0xcba2, 0xcbc0, 0xcd97, 0xcdc0, 0xce97, 0xcec0,
}


def sections(path):
    out = subprocess.run(
        ["readelf", "-S", "-W", path], check=True, capture_output=True, text=True
    ).stdout
    result = []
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
            offset = int(fields[3], 16)
        except ValueError:
            continue
        with open(path, "rb") as handle:
            handle.seek(offset)
            result.append((name, offset, handle.read()))
    return result


def score(data, base, record_size, count):
    """Score a candidate table base: how many consecutive records start with
    a plausible class ID."""
    hits = 0
    ids = []
    for i in range(count):
        off = base + i * record_size
        if off + 1 >= len(data):
            break
        cls = struct.unpack_from("<H", data, off)[0]
        ids.append(cls)
        if cls in KNOWN_580:
            hits += 1
        elif (cls & 0xFF) in ROLE_BYTES and (cls >> 8) != 0:
            hits += 1
    return hits, ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module")
    parser.add_argument("--record-size", type=int, default=56)
    parser.add_argument("--records", type=int, default=279)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)

    for name, offset, data in sections(args.module):
        best = []
        for base in range(0, len(data) - args.record_size, 4):
            hits, ids = score(data, base, args.record_size, args.records)
            if hits >= 40:
                best.append((hits, base, ids))
        if not best:
            continue
        best.sort(key=lambda x: -x[0])
        print(f"== {name} (file offset 0x{offset:x}): {len(best)} candidate(s) ==")
        for hits, base, ids in best[: args.top]:
            print(f"  {name}+0x{base:x}  score={hits}/{args.records}")
            known = [i for i in ids if i in KNOWN_580]
            print(f"    known-580 class IDs matched: {len(known)}")
            print("    first 40 records: " + " ".join(f"{v:04x}" for v in ids[:40]))
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
