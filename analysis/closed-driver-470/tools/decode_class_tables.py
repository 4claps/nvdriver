#!/usr/bin/env python3
"""Decode the 470 driver's RM class-ID tables.

The 470 kernel module carries the same class-ID tables the 580 driver carries.
In the 580 module the tables live at `0x103bd60..0x103f230` and the
repository's `src/nvidia/src/gpu/chip_arch.rs` records the resulting primary
class IDs per architecture.

Structure recovered from the 470 module:

* A class table is an array of 32-bit entries.  Each entry packs a 16-bit
  class ID in the high half and a 16-bit engine index in the low half, so
  consecutive entries are 4 bytes apart and the class ID appears as a u32
  whose top 16 bits are the class ID and whose bottom 16 bits are the
  engine descriptor pointer/offset.

* The role byte of each class ID is stable across driver generations:
  `0x6f` channel, `0x97` graphics, `0xb5` copy, `0xc0` compute.  The high
  byte is the chip instance, so one table row = one chip family.

This script prints, for every class-table run, the class IDs grouped by chip
instance byte, which yields the per-architecture primary class IDs for the
whole driver in one pass.

Usage:
    decode_class_tables.py <module.ko> [--stride 4] [--min-run 3]
"""

import argparse
import collections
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
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--min-run", type=int, default=3)
    parser.add_argument("--max-runs", type=int, default=25)
    args = parser.parse_args(argv)

    for name, offset, data in sections(args.module):
        hits = []
        for pos in range(0, len(data) - 3, args.stride):
            word = struct.unpack_from("<I", data, pos)[0]
            class_id = (word >> 16) & 0xFFFF
            role = class_id & 0xFF
            instance = class_id >> 8
            if role not in ROLE_BYTES or instance == 0:
                continue
            hits.append((pos, class_id, instance, role, word & 0xFFFF))

        if not hits:
            continue

        runs = []
        current = [hits[0]]
        for hit in hits[1:]:
            if hit[0] - current[-1][0] <= args.stride * 3:
                current.append(hit)
            else:
                runs.append(current)
                current = [hit]
        runs.append(current)

        # A class table keeps one chip instance byte across a run.
        strict = [r for r in runs if len(r) >= args.min_run]
        strict = [r for r in strict if len({h[2] for h in r}) == 1]
        if not strict:
            continue

        print(f"== {name} (file offset 0x{offset:x}): {len(strict)} class-table run(s) ==")
        for run in strict[: args.max_runs]:
            start = run[0][0]
            instance = run[0][2]
            roles = collections.Counter(h[3] for h in run)
            roles_desc = ", ".join(
                f"{ROLE_BYTES[r]}(0x{r:02x})x{n}" for r, n in sorted(roles.items())
            )
            uniq = sorted({h[1] for h in run})
            print(
                f"  {name}+0x{start:x} len={len(run)} instance=0x{instance:02x} "
                f"roles=[{roles_desc}]"
            )
            print(f"      distinct class IDs: " + " ".join(f"0x{v:04x}" for v in uniq))
            for pos, class_id, inst, role, low in run[:12]:
                print(
                    f"      +0x{pos:x}  class=0x{class_id:04x} ({ROLE_BYTES[role]})"
                    f"  low=0x{low:04x}"
                )
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
