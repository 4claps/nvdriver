#!/usr/bin/env python3
"""Dump the neighbourhood of specific 16-bit values in a module's data sections.

A targeted neighbourhood is much more precise than a role-byte sweep: a class
ID that is actually stored in a class table sits next to its siblings, so the
adjacent 16-bit values reveal the rest of the table row (and therefore the
other class IDs for the same chip family) even when the neighbours are not
role bytes the caller knows about.

Usage:
    dump_neighbors.py <module> --values 10b5,106f [--stride 2] [--width 24]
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
    parser.add_argument("--values", required=True, help="comma-separated hex u16 values")
    parser.add_argument("--width", type=int, default=24, help="u16s to show either side")
    parser.add_argument("--stride", type=int, default=2, help="byte stride of the table")
    parser.add_argument("--min-run", type=int, default=1, help="require N same-family neighbours")
    args = parser.parse_args(argv)

    wanted = {int(v, 16) for v in args.values.split(",") if v.strip()}
    for name, offset, data in sections(args.module):
        hits = []
        for off in range(0, len(data) - 1, 2):
            value = struct.unpack_from("<H", data, off)[0]
            if value in wanted:
                hits.append((off, value))
        if not hits:
            continue
        print(f"== {name} (file offset 0x{offset:x}): {len(hits)} hit(s) ==")
        for off, value in hits:
            start = max(0, off - args.width * 2)
            end = min(len(data) - 1, off + args.width * 2)
            words = []
            pos = start
            while pos <= end:
                word = struct.unpack_from("<H", data, pos)[0]
                mark = " <<<" if pos == off else ""
                words.append(f"0x{word:04x}{mark}")
                pos += 2
            print(f"  0x{value:04x} @ {name}+0x{off:x}")
            print("    " + " ".join(words))
            # Same-family run test: how many neighbours share the high byte?
            family = value >> 8
            run = 0
            pos = off
            while 0 <= pos < len(data) - 1:
                word = struct.unpack_from("<H", data, pos)[0]
                if word >> 8 != family:
                    break
                run += 1
                pos += args.stride
            print(f"    same-family run (stride {args.stride}): {run}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
