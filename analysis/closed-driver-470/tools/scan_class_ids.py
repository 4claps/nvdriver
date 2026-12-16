#!/usr/bin/env python3
"""Scan an NVIDIA kernel module's initialized data sections for 16-bit RM class IDs.

NVIDIA encodes a Resource Manager class ID as two bytes: a high "generation"
byte and a low "role" byte.  The role byte is stable across driver generations
for a given engine role (e.g. `0xc0` compute, `0x97` 3D/graphics, `0x6f`
channel/GPFIFO, `0xb5` DMA copy), while the high byte identifies the chip
family within one driver generation.  The NVIDIA 580.178.04 table in this
repository fixes the role bytes:

    compute 0x?0c0   graphics 0x?097 / 0x?197
    channel 0x?06f   copy     0x?0b5

This scanner finds every occurrence of those role bytes in the module's
initialized data (`.rodata`, `.data`, `.init.data`, `.exit.data`) and groups
them by high byte, so the class IDs of one driver generation can be compared
against another for the chip families they share.

Usage:
    scan_class_ids.py <module.ko> [--roles 6f,97,b5,c0] [--context 8]
"""

import argparse
import collections
import struct
import subprocess
import sys

DEFAULT_ROLES = "6f,97,b5,c0"

# Section names whose contents are initialized data in a relocatable module.
DATA_SECTIONS = (
    ".rodata",
    ".rodata.cst2",
    ".gspfwhash-rodata",
    ".data",
    ".exit.data",
    ".init.data",
)


def section_bytes(path, name):
    """Return (offset, bytes) for an ELF section, or None when absent."""
    out = subprocess.run(
        ["readelf", "-S", "-W", path],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for line in out.splitlines():
        # [Nr] Name Type Address Offset ...
        if "]" not in line:
            continue
        fields = line.split("]", 1)[1].split()
        if len(fields) < 5:
            continue
        sec_name = fields[0].split()[0]
        if sec_name != name:
            continue
        try:
            offset = int(fields[3], 16)
        except ValueError:
            continue
        with open(path, "rb") as handle:
            handle.seek(offset)
            return offset, handle.read()
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="path to the .ko / .o_binary module")
    parser.add_argument("--roles", default=DEFAULT_ROLES, help="comma-separated role bytes")
    parser.add_argument("--context", type=int, default=8, help="neighbouring u16s to print")
    args = parser.parse_args(argv)

    roles = {int(r, 16) for r in args.roles.split(",") if r.strip()}
    with open(args.module, "rb") as handle:
        blob = handle.read()

    by_family = collections.defaultdict(collections.Counter)
    sites = collections.defaultdict(list)

    for name in DATA_SECTIONS:
        found = section_bytes(args.module, name)
        if found is None:
            continue
        offset, data = found
        # Walk on 2-byte alignment; class-ID tables are u16 arrays.
        for off in range(0, len(data) - 1, 2):
            value = struct.unpack_from("<H", data, off)[0]
            role = value & 0xFF
            if role not in roles:
                continue
            family = value >> 8
            by_family[family][role] += 1
            sites[family].append((name, offset + off, value))

    print(f"# module: {args.module}")
    print(f"# role bytes: {', '.join(f'0x{r:02x}' for r in sorted(roles))}")
    print()

    for family in sorted(by_family):
        counts = by_family[family]
        total = sum(counts.values())
        print(f"family 0x{family:02x}: total={total}")
        for role in sorted(counts):
            role_name = {0x6f: "channel", 0x97: "graphics", 0xb5: "copy", 0xc0: "compute"}.get(
                role, "?"
            )
            print(f"    role 0x{role:02x} ({role_name:<8}) x{counts[role]}")
        if args.context:
            # Show the neighbourhood of the densest cluster for this family.
            best = None
            for site in sites[family]:
                key = site[2] & 0xFF
                best = best or site
            _ = best
            for site in sites[family][: args.context]:
                sec, off, value = site
                print(f"    @ {sec}+0x{off:x} -> 0x{value:04x}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
