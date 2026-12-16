#!/usr/bin/env python3
"""Extract the NVIDIA 470.256.02 driver's chip-tuple table.

The 470 kernel module carries the driver's table of supported chip tuples:
an array of 12-byte rows, each `{u32 architecture, u32 implementation,
u32 soc_combined}`.  Unused rows are all zero.  This is the same shape as
the 580 driver's table, which the repository keeps as the hash-pinned
fixture `abi/hardware/chip-tuples.json`; the 470's is a *separate* table
from a *separate* driver vintage, so it gets its own file and its own
provenance rather than being appended to the 580's.

The table's rows are the driver's own list, not a cross-driver chip
enumeration: the shared architectures sit at different row indices in the
two drivers (GM107 is row 26 here and row 24 in the 580's table), so the
index is a row index and not a chip identity.

Usage:
    extract_470_chip_tuples.py <nvidia.ko> [--rows 82]
                               [--out chip-tuples.json]
                               [--provenance provenance.json]
"""

import argparse
import hashlib
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from find_kepler_hal_bodies import Elf  # noqa: E402

DEFAULT_ROWS = 82
ROW = 12


# The table's distinctive rows, from row 17 on: GK100 (architecture 0x0e,
# implementations 4, 6, 7), an unused row, GK110 (0x0f, 0, 1, 2), GK200
# (0x10, 8, 6) and Maxwell1 (0x11, 7, 8).  No other run of rows in the
# module has this shape, so it anchors the table.
FINGERPRINT = (
    (0x0e, 0x4, 0x0), (0x0e, 0x6, 0x0), (0x0e, 0x7, 0x0),
    (0x00, 0x00, 0x00),
    (0x0f, 0x0, 0x0), (0x0f, 0x1, 0x0), (0x0f, 0x2, 0x0),
    (0x10, 0x8, 0x0), (0x10, 0x6, 0x0),
    (0x11, 0x7, 0x0), (0x11, 0x8, 0x0),
)
# The fingerprint starts at this row.
FINGERPRINT_ROW = 17


def find_table(elf, rows):
    """The table's address, anchored on its distinctive rows."""
    for name, header in elf.sections:
        if header[1] != 1 or not header[5] or header[5] > 0x2000000:
            continue
        data = elf.data[header[4]:header[4] + header[5]]
        span = len(FINGERPRINT) * ROW
        for offset in range(0, len(data) - span, 4):
            found = tuple(struct.unpack_from('<III', data, offset + i * ROW)
                          for i in range(len(FINGERPRINT)))
            if found != FINGERPRINT:
                continue
            start = offset - FINGERPRINT_ROW * ROW
            if start < 0 or start + rows * ROW > len(data):
                continue
            values = [struct.unpack_from('<III', data, start + i * ROW)
                      for i in range(rows)]
            return header[3] + start, values
    return None, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built 470 nvidia.ko")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--out", default="chip-tuples.json")
    parser.add_argument("--provenance", default="provenance.json")
    args = parser.parse_args(argv)

    elf = Elf(args.module)
    address, values = find_table(elf, args.rows)
    if values is None:
        raise SystemExit("the chip-tuple table was not found")

    tuples = []
    for index, (architecture, implementation, soc) in enumerate(values):
        tuples.append({
            "architecture": architecture,
            "implementation": implementation,
            "soc_combined": soc,
            "index": index,
        })
    fixture = {
        "symbol": f"chip_tuple_table@0x{address:x}",
        "size": args.rows * ROW,
        "tuples": tuples,
    }
    fixture_bytes = (json.dumps(fixture, indent=1) + "\n").encode()

    module_sha = hashlib.sha256(elf.data).hexdigest()
    section = elf.section(".rodata")
    provenance = {
        "original_elf_sha256": module_sha,
        "table": {
            "section": ".rodata",
            "section_address": section[3],
            "section_file_offset": section[4],
            "section_offset": address - section[3],
            "file_offset": section[4] + (address - section[3]),
            "stride": ROW,
            "count": args.rows,
            "architecture_offset": 0,
            "implementation_offset": 4,
            "soc_combined_offset": 8,
        },
        "fixtures": {
            "chip-tuples.json": hashlib.sha256(fixture_bytes).hexdigest(),
        },
        "evidence": ("analysis/closed-driver-470/evidence/Kepler470ChipTable.txt; "
                     "exact 470.256.02 module, recovered from the driver's own "
                     "initialised data"),
    }
    provenance_bytes = (json.dumps(provenance, indent=1) + "\n").encode()

    out = pathlib.Path(args.out)
    out.write_bytes(fixture_bytes)
    provenance_out = pathlib.Path(args.provenance)
    provenance_out.write_bytes(provenance_bytes)
    print(f"wrote {out} ({args.rows} rows, table @ 0x{address:x})")
    print(f"wrote {provenance_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
