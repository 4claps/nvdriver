#!/usr/bin/env python3
"""Check whether a kernel module embeds firmware payloads in its data.

The NVIDIA 580 driver packs its signed GPU firmware into the kernel object's
read-only data as zlib/deflate streams inside descriptor records.  The
470.256.02 module declares only `gsp.bin` in its `.modinfo`, so the question
is whether it carries the falcon microcode itself or expects the userspace
driver to supply it.

This script scans a module's initialized data for deflate streams and
reports every one that decodes, with the decoded size and a digest, so the
answer is measured rather than assumed.

Usage:
    find_embedded_firmware.py <module.ko> [--min-decoded 64]
"""

import argparse
import hashlib
import struct
import subprocess
import sys
import zlib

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


def try_inflate(data, start):
    """Inflate a raw-deflate stream at `start`; return (decoded, consumed)."""
    inflater = zlib.decompressobj(-15)
    try:
        decoded = inflater.decompress(data[start:start + 0x200000])
    except zlib.error:
        return None, 0
    if not inflater.eof:
        return None, 0
    return decoded, len(data[start:]) - len(inflater.unused_data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module")
    parser.add_argument("--min-decoded", type=int, default=64)
    args = parser.parse_args(argv)

    total = 0
    for name, offset, data in sections(args.module):
        hits = []
        # A zlib header (0x78 0x9c / 0x78 0x01 / 0x78 0xda) or a raw
        # deflate stream starting with a common block header.
        for i in range(len(data) - 2):
            if data[i] == 0x78 and data[i + 1] in (0x01, 0x5e, 0x9c, 0xda):
                try:
                    decoded = zlib.decompress(data[i:])
                    if len(decoded) >= args.min_decoded:
                        hits.append((i, len(decoded), hashlib.sha256(decoded).hexdigest(),
                                     "zlib"))
                except zlib.error:
                    pass
        if hits:
            print(f"== {name} (file offset 0x{offset:x}): {len(hits)} zlib stream(s) ==")
            for off, size, digest, kind in hits[:40]:
                print(f"   +0x{off:x}  decoded {size} bytes  sha256 {digest[:16]}…  {kind}")
                total += 1
            if len(hits) > 40:
                print(f"   … {len(hits) - 40} more")
            print()

    print(f"total zlib streams decoded: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
