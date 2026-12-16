#!/usr/bin/env python3
"""Find RM class-ID tables in a relocatable NVIDIA kernel module.

A class-ID table is a run of 16-bit values where each value is
`<chip instance byte> <engine role byte>`.  The role bytes are stable across
driver generations:

    0x6f = channel / GPFIFO
    0x97 = 3D / graphics
    0xb5 = DMA copy
    0xc0 = compute

The chip instance byte identifies the chip family inside one driver
generation, so a table row for Kepler in the 470 driver holds values whose
high byte is 0xa0, and the same table in the 580 driver holds 0xb0 / 0xc0 /
0xc1 / 0xc3 / ... for Maxwell / Pascal / Volta.

Scanning for maximal runs of u16 values whose high byte is a plausible chip
instance and whose low byte is a known role byte locates those tables
without needing to know the table's address in advance.

Usage:
    find_class_tables.py <module.ko> [--min-run 4] [--stride 2]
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

ROLE_BYTES = {0x6f: "channel", 0x97: "graphics", 0xb5: "copy", 0xc0: "compute"}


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module")
    parser.add_argument("--min-run", type=int, default=4)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-runs", type=int, default=40)
    args = parser.parse_args(argv)

    for name, offset, data in sections(args.module):
        hits = []
        for pos in range(0, len(data) - 1, args.stride):
            value = struct.unpack_from("<H", data, pos)[0]
            role = value & 0xFF
            instance = value >> 8
            if role not in ROLE_BYTES:
                continue
            # Chip instance bytes that are plausible: not zero, and the value
            # must not look like a generic (instance 0) class.
            if instance == 0:
                continue
            hits.append((pos, value, instance, role))

        if not hits:
            continue

        # Group consecutive hits into runs (allowing gaps of a few slots).
        runs = []
        current = [hits[0]]
        for hit in hits[1:]:
            if hit[0] - current[-1][0] <= args.stride * 3:
                current.append(hit)
            else:
                runs.append(current)
                current = [hit]
        runs.append(current)

        # A real class table row keeps ONE chip instance byte across the run
        # (the row is one chip family's classes).  Runs whose instance byte
        # changes from entry to entry are string fragments ("rm", "cl", ...),
        # not class tables, so they are rejected here.
        strict = [r for r in runs if len(r) >= args.min_run]
        strict = [r for r in strict if len({h[2] for h in r}) == 1]
        if not strict:
            continue

        print(f"== {name} (file offset 0x{offset:x}): {len(strict)} candidate run(s) ==")
        for run in strict[: args.max_runs]:
            start = run[0][0]
            instances = sorted({h[2] for h in run})
            roles = sorted({h[3] for h in run})
            roles_desc = ",".join(
                f"{ROLE_BYTES[r]}(0x{r:02x})" for r in roles
            )
            print(
                f"  {name}+0x{start:x} len={len(run)} "
                f"instance=0x{instances[0]:02x} "
                f"roles=[{roles_desc}]"
            )
            for pos, value, instance, role in run[:32]:
                print(f"      +0x{pos:x}  0x{value:04x}  {ROLE_BYTES[role]}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
