#!/usr/bin/env python3
"""What a 470 per-chip HAL body touches: state offsets, not registers.

The 470 reaches the device's registers through a generic dispatcher that takes
the register offset as an argument, loaded into an argument register
immediately before the call.  A function that reads `0x100c80`
(PRI_FIFO_SPACE) does exactly that:

    mov  $0x100c80,%ecx
    xor  %edx,%edx
    xor  %esi,%esi
    mov  %rbx,%rdi
    call <the dispatcher>

But Kepler's scheduler bodies do not use that path.  They read and write the
device's **software state** -- the per-GPU block and the channel's fields --
and compare a per-device field against an architecture value before acting.
The later context commit is a separate path; its resolved owners and exact
GRAPHICS binding are recorded by `commit_path.py`.

This script therefore reports, for a named body:

  * the state offsets it accesses, by base register and displacement;
  * the immediate values it compares against, which is where the
    architecture or feature check appears;
  * the functions it calls.

What it does **not** establish is the context-binding sequence.  That needs
the indirect callee decomposition in `commit_path.py`; this script only
describes the named setter bodies.

Usage:
    hal_body_registers.py <nvidia.ko> <body> [<body> ...]
                          [--out evidence/Kepler470SchedulerBodies.txt]
"""

import argparse
import collections
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from find_kepler_hal_bodies import Elf  # noqa: E402

# A memory operand with a 32-bit displacement: `0x1234(%reg)`.
OPERAND = re.compile(r"(0x[0-9a-f]+)\(%(\w+)\)")
# An instruction and its operands.  objdump separates the fields with tabs,
# so the operands are the last non-empty tab-separated field.
INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+(.*)$")
# `cmp $0x20,%edi` and `test $0x20,%edi`.
COMPARE = re.compile(r"^(?:cmp|test)\s+\$(0x[0-9a-f]+),")


def body_range(elf, name):
    for sname, stype, shndx, value, size in elf.symbols:
        if sname == name:
            return value, size
    return None, None


def call_sites(elf, start, size):
    """The call sites in a function, with the symbol each call targets."""
    sites = []
    for target, entries in elf.relocations().items():
        if elf.sections[target][0] != ".text":
            continue
        for offset, (rtype, sym_index, addend) in entries.items():
            if sym_index >= len(elf.symbols):
                continue
            sname, stype, sshndx, svalue, ssize = elf.symbols[sym_index]
            if stype != 2 or not sname:
                continue
            if start <= offset < start + size:
                sites.append((offset, sname))
    return sorted(sites)


def disassemble(module, start, size):
    result = subprocess.run(
        ["objdump", "-d", "--start-address", hex(start),
         "--stop-address", hex(start + size), str(module)],
        capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built 470 nvidia.ko")
    parser.add_argument("bodies", nargs="+", help="the HAL body functions")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    elf = Elf(args.module)
    out = []
    out.append("What the 470's Kepler scheduler bodies touch")
    out.append("")
    out.append(f"module: {args.module}")
    out.append(f"  size:   {len(elf.data)}")
    out.append("")
    out.append("  The 470 reaches the device's registers through a generic")
    out.append("  dispatcher that takes the register offset as an argument, loaded")
    out.append("  into an argument register immediately before the call.  Kepler's")
    out.append("  scheduler bodies do not use that path: they read and write the")
    out.append("  device's software state and compare a per-device field against")
    out.append("  an architecture value before acting.  The later context commit")
    out.append("  is a separate path; its resolved owners and exact GRAPHICS")
    out.append("  binding are recorded by commit_path.py.")
    out.append("")
    out.append("  What this establishes, and what it does not:")
    out.append("")
    out.append("  * It establishes which state the body touches and which")
    out.append("    architecture value it checks against.")
    out.append("  * It does **not** establish the context-binding sequence.  That")
    out.append("    needs the indirect callee decomposition in commit_path.py;")
    out.append("    this script only describes the named setter bodies.")
    out.append("")

    for name in args.bodies:
        start, size = body_range(elf, name)
        if start is None:
            out.append(f"=== {name}: not found ===")
            out.append("")
            continue
        lines = disassemble(args.module, start, size)
        accesses = collections.Counter()
        compares = collections.Counter()
        for line in lines:
            match = INSTRUCTION.match(line)
            if not match:
                continue
            address, rest = match.groups()
            fields = [field.strip() for field in rest.split("\t") if field.strip()]
            if not fields:
                continue
            mnemonic = fields[0].split()[0]
            operands = " ".join(fields[1:]) if len(fields) > 1 else ""
            for displacement, base in OPERAND.findall(operands):
                accesses[(base, displacement)] += 1
            compare = COMPARE.match(operands)
            if compare:
                compares[compare.group(1)] += 1
        callees = collections.Counter(name for _, name in call_sites(elf, start, size))
        out.append(f"=== {name} @ 0x{start:x}, {size} bytes ===")
        out.append("  state accessed, by base register and displacement:")
        for base, displacement in sorted(accesses, key=lambda k: (k[0], int(k[1], 16))):
            out.append(f"    {base:8s}+{displacement:10s} x{accesses[(base, displacement)]}")
        out.append("  immediate comparisons:")
        if compares:
            for value, count in sorted(compares.items(), key=lambda kv: -kv[1]):
                out.append(f"    {value:12s} x{count}")
        else:
            out.append("    (none)")
        out.append("  functions called:")
        out.append("    " + ", ".join(f"{name} ({count})"
                                      for name, count in callees.most_common()))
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
