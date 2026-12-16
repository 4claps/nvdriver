#!/usr/bin/env python3
"""Locate the per-chip falcon microcode in the NVIDIA 470 userspace driver.

The 470 kernel module carries no firmware payload and the 470 firmware
directory holds only `gsp.bin` (the GSP-RP0 image, which has no Kepler
section), so the falcon microcode that `flcnLoadUcode` consumes has to come
from the userspace driver through `nv_put_firmware`.  This script looks for
that container in `libcuda.so`: a table of `(name, data)` pairs, or a packed
descriptor table in the shape the 580 driver uses.

**The premise above is wrong** (see
`evidence/Kepler470FirmwareSource.txt`): `nv_put_firmware` is a thin wrapper
over the Linux `request_firmware` API and serves the GSP image only, no
userspace library mentions `gk20a` or any of the per-chip file names, and the
proprietary driver keeps its per-chip data in encrypted netlists inside
`nv-kernel.o_binary`.  The scan is kept because it is the right shape of
search, and its result for the 470 userspace libraries is negative.

The name strings are the strongest signal, so the script first reports every
firmware-like name in the library and then, for each, the offset of the data
it points at.

Usage:
    find_kepler_firmware.py <libcuda.so> [--name falcon|pmu|gsp]
"""

import argparse
import hashlib
import re
import struct
import subprocess
import sys

DATA_SECTIONS = (
    ".rodata",
    ".rodata.cst1",
    ".rodata.cst1.8",
    ".data.rel.ro",
    ".data",
    ".data.rel.ro.local",
)

# NVIDIA's falcon microcode starts with a small header whose first word is a
# tag; the images in the 580 driver are stored deflate-compressed, so a
# plausible decode is the test.
NAME_RE = re.compile(rb"[ -~]{4,96}\.(?:fw|bin|ucode|gsp|acr)\x00", re.IGNORECASE)


def sections(path):
    out = subprocess.run(
        ["readelf", "-S", "-W", path], check=True, capture_output=True, text=True
    ).stdout
    regions = []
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
            regions.append((name, addr, handle.read()))
    return regions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library")
    parser.add_argument("--name", default=None, help="substring filter for the name")
    args = parser.parse_args(argv)

    with open(args.library, "rb") as handle:
        blob = handle.read()
    print(f"library: {args.library} ({len(blob)} bytes)")
    print(f"sha256:  {hashlib.sha256(blob).hexdigest()}")

    regions = sections(args.library)
    print("sections: " + ", ".join(f"{n}@0x{a:x}+{len(d)}" for n, a, d in regions))

    # 1. Every firmware-like name string.
    print()
    print("=== firmware-like name strings ===")
    found = []
    for match in NAME_RE.finditer(blob):
        name = match.group(0)[:-1].decode("ascii", "replace")
        if args.name and args.name.lower() not in name.lower():
            continue
        found.append((match.start(), name))
        print(f"  file+0x{match.start():x}  {name}")
    print(f"  total: {len(found)}")

    # 2. Where the named data lives: look for a pointer to the name string
    #    inside the initialized data, then the data it points at.
    print()
    print("=== name -> data pointers ===")
    for offset, name in found:
        name_vaddr = None
        for sec_name, sec_addr, data in regions:
            if sec_addr <= offset < sec_addr + len(data):
                name_vaddr = sec_addr + (offset - sec_addr)
                break
        if name_vaddr is None:
            continue
        hits = []
        for sec_name, sec_addr, data in regions:
            for i in range(0, len(data) - 7, 8):
                word = struct.unpack_from("<Q", data, i)[0]
                if word == name_vaddr:
                    hits.append((sec_name, sec_addr + i))
        for sec_name, ptr in hits[:4]:
            print(f"  {name}")
            print(f"    pointer at {sec_name}+0x{ptr:x}")
            # The data usually follows the name pointer in the same record.
            for _, sec_addr, data in regions:
                for off in range(0, len(data) - 15, 8):
                    if sec_addr + off == ptr:
                        blob2 = struct.unpack_from("<Q", data, off + 8)[0]
                        print(f"    next word: 0x{blob2:x}")
                        break
    return 0


if __name__ == "__main__":
    sys.exit(main())
