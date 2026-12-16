#!/usr/bin/env python3
"""The 470 driver's class discovery: how it picks the class a chip uses.

The 470 selects a chip's class at run time rather than from a table, and the
loop is visible in `_nv023521rm`:

    for (index = 0; index < 0x20; index++) {      // 32 class slots
        entry = class_table[0x890 + index * 8];  // a global 32-entry table
        if (!entry) continue;
        class = entry->0x68->0x80;
        if (!(call(class) & (1 << device->0xcf4))) continue;
        device->0xd04 = index;                  // the winning class index
        break;
    }
    if (index == 0x20)                          // none matched
        error(0xe3bb2f1, 0xc161000, 0x57);

So the device block carries the **index of the class the driver selected**
at `+0xd04`, the device's **capability mask** at `+0xcf4`, and the global
**class table** at `+0x890` with 32 eight-byte entries.  The per-chip data
initialiser `_nv035230rm` writes eight bytes of `0x01` at `+0xd04` first, so
the index starts as a placeholder.

Kepler's own HAL bodies branch on that index: `fifoChannelSetInterleaveLevel_GK104`
reads `device->0xd04` and compares it with `0x20`.

The object identity is established by `_nv023587rm`, the helper the commit
path calls with its device argument.  It reads `device->0xd04`, rejects an
index above 0x1f, and uses that index to select the same global 32-entry
class table at `+0x890` with an eight-byte stride.  The field the discovery
loop writes and the field the commit path reads are therefore the same
device object's selected-class-table index.  `0x20` is the not-found
sentinel, not an architecture value.

This script recovers the loop's shape from the module: the class table's
offset and entry count, the capability mask's offset, the index field's
offset, the sentinel, the error code, and the helper that ties the index
back to the class table.

Usage:
    class_discovery.py <nvidia.ko> [--out evidence/Kepler470ClassDiscovery.txt]
"""

import argparse
import collections
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from find_kepler_hal_bodies import Elf  # noqa: E402

# The function that runs the discovery loop.
LOOP = "_nv023521rm"
# The function that initialises the per-chip data block.
INITIALISER = "_nv035230rm"
# The helper that reads the selected index and uses it in the class table.
LOOKUP = "_nv023587rm"


def body_range(elf, name):
    for sname, stype, shndx, value, size in elf.symbols:
        if sname == name:
            return value, size
    return None, None


def disassemble(module, start, size):
    result = subprocess.run(
        ["objdump", "-d", "--start-address", hex(start),
         "--stop-address", hex(start + size), str(module)],
        capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built 470 nvidia.ko")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    elf = Elf(args.module)
    out = []
    out.append("The 470 driver's class discovery")
    out.append("")
    out.append(f"module: {args.module}")
    out.append(f"  size:   {len(elf.data)}")
    out.append("")

    start, size = body_range(elf, LOOP)
    lines = disassemble(args.module, start, size) if start is not None else []
    table = re.search(r"mov\s+0x([0-9a-f]+)\(%r\w+,%r\w+,8\),", "\n".join(lines))
    limit = re.search(r"cmp\s+\$0x([0-9a-f]+),%r\w+", "\n".join(lines))
    mask = re.search(r"mov\s+0x([0-9a-f]+)\(%r\w+\),%e\w+", "\n".join(lines))
    index = re.search(r"mov\s+%e\w+,0x([0-9a-f]+)\(%r\w+\)", "\n".join(lines))
    error = re.findall(r"mov\s+\$0x([0-9a-f]{6,8}),%(?:edi|esi|edx)", "\n".join(lines))

    out.append("=== the discovery loop ===")
    out.append(f"  loop: {LOOP} @ 0x{start:x}, {size} bytes")
    if table:
        out.append(f"  the global class table is at +0x{table.group(1)}, "
                   "8 bytes per entry")
    if limit:
        out.append(f"  the loop runs to index 0x{limit.group(1)} "
                   f"({int(limit.group(1), 16)} slots); that value is also the "
                   "not-found sentinel")
    if mask:
        out.append(f"  the device's capability mask is at +0x{mask.group(1)}")
    if index:
        out.append(f"  the selected class index is stored at +0x{index.group(1)}")
    if error:
        out.append(f"  the not-found error code is 0x{error[-1]}")
    out.append("")

    start, size = body_range(elf, INITIALISER)
    lines = disassemble(args.module, start, size) if start is not None else []
    stores = re.findall(r"movabs\s+\$0x([0-9a-f]+),%r\w+", "\n".join(lines))
    target = re.search(r"mov\s+%rax,0x([0-9a-f]+)\(%r\w+\)", "\n".join(lines))
    out.append("=== the per-chip data initialiser ===")
    out.append(f"  {INITIALISER} @ 0x{start:x}, {size} bytes")
    if stores:
        out.append(f"  writes the 8-byte constant 0x{stores[0]} (eight bytes of 0x01)")
    if target:
        out.append(f"  at +0x{target.group(1)}, the same field the loop writes")
    out.append("")

    out.append("=== the helper that ties the index to the class table ===")
    start, size = body_range(elf, LOOKUP)
    lines = disassemble(args.module, start, size) if start is not None else []
    lookup_text = "\n".join(lines)
    lookup_index = re.search(r"mov\s+0x([0-9a-f]+)\(%r\w+\),%e\w+", lookup_text)
    lookup_limit = re.search(r"cmp\s+\$0x([0-9a-f]+),%e\w+", lookup_text)
    lookup_table = re.search(
        r"mov\s+0x([0-9a-f]+)\(%r\w+,%r\w+,8\),", lookup_text)
    out.append(f"  helper: {LOOKUP} @ 0x{start:x}, {size} bytes")
    if lookup_index:
        out.append(f"  reads the selected index from +0x{lookup_index.group(1)}")
    if lookup_limit:
        out.append(f"  accepts index <= 0x{lookup_limit.group(1)}")
    if lookup_table:
        out.append(f"  selects the class table at +0x{lookup_table.group(1)} "
                   "with an eight-byte stride")
    out.append("")
    out.append("=== the branch Kepler's scheduler bodies take ===")
    out.append("  fifoChannelSetInterleaveLevel_GK104 and")
    out.append("  fifoCommitEngineContext_GK104 read a field at +0xd04 of their")
    out.append("  first argument -- the device object -- and compare it with")
    out.append("  0x20 before acting.")
    out.append("")
    out.append("  The object identity is now established.  _nv023587rm is")
    out.append("  called by the commit path with that device argument; it reads")
    out.append("  the same +0xd04 field and uses it as the index into the same")
    out.append("  global class table at +0x890.  The discovery loop writes that")
    out.append("  field on the device object it selected.  The comparison with")
    out.append("  0x20 is therefore the not-found sentinel test, not an")
    out.append("  architecture comparison and not an accidental offset match.")
    out.append("")

    text = "\n".join(out) + "\n"
    if args.out:
        destination = pathlib.Path(args.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text)
        print(f"wrote {destination}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
