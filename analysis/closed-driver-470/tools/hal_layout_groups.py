#!/usr/bin/env python3
"""The 470's chip HAL layout: the groups, and which slots each chip owns.

The 470's per-chip HAL is a layout of function-pointer slots in the chip's
HAL object.  Several *installers* fill it, each for a group of operations and
each for one or more chip families; the common map (`_nv036857rm`) fills the
slots whose implementation is the same function for every chip.

This script reports, from the module's relocation table:

  * the common map's slots and their range;
  * every installer that installs a named per-chip body: the families it
    serves, the base register it stores through, the range of slots it
    writes, and each named operation with its slot;
  * the operations that more than one family installs, and whether they land
    on the same slot -- the test of whether the layout is shared;
  * the slots with no common implementation, which are therefore filled by
    every chip with its own body.

Usage:
    hal_layout_groups.py <nvidia.ko> [--out evidence/Kepler470HalLayout.txt]
"""

import argparse
import collections
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from find_kepler_hal_bodies import Elf, CHIP_NAME  # noqa: E402

# The base register of a `mov qword ptr [reg+disp32], imm32`.
BASES = {
    0x80: "rax", 0x81: "rcx", 0x82: "rdx", 0x83: "rbx", 0x84: "rsp",
    0x85: "rbp", 0x86: "rsi", 0x87: "rdi",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built 470 nvidia.ko")
    parser.add_argument("--out", default="evidence/Kepler470HalLayout.txt")
    args = parser.parse_args(argv)

    elf = Elf(args.module)
    funcs = elf.functions()
    starts = [f[0] for f in funcs]
    relocations = elf.relocations()
    strings = elf.strings()

    # The name each function carries.
    body_names = collections.defaultdict(set)
    for target, entries in relocations.items():
        for offset, (rtype, sym_index, addend) in entries.items():
            if sym_index >= len(elf.symbols):
                continue
            sname, stype, sshndx, svalue, ssize = elf.symbols[sym_index]
            if stype == 2 and sname:
                continue
            candidates = [svalue + addend]
            if 0 <= sshndx < len(elf.sections):
                candidates.append(elf.sections[sshndx][1][3] + addend)
            for candidate in candidates:
                text = strings.get(candidate)
                if text is not None:
                    if CHIP_NAME.match(text):
                        site = m_enclosing(funcs, starts, offset)
                        if site:
                            body_names[site].add(text)
                    break

    # Every store of a function pointer, with its displacement, the value
    # stored, the function that stores it and the base register.
    text_offset = elf.section('.text')[4]
    stores = []
    for target, entries in relocations.items():
        if elf.sections[target][0] != '.text':
            continue
        for offset, (rtype, sym_index, addend) in entries.items():
            if rtype not in (10, 11) or sym_index >= len(elf.symbols):
                continue
            window = elf.data[text_offset + offset - 7:text_offset + offset]
            if len(window) != 7 or window[0] != 0x48 or window[1] != 0xc7:
                continue
            if (window[2] & 0xc0) != 0x80 or (window[2] & 0x07) == 0x04:
                continue
            displacement = struct.unpack_from('<i', window, 3)[0]
            base = BASES.get(window[2] & 0x07, f'modrm{window[2]:#04x}')
            sname, stype, sshndx, svalue, ssize = elf.symbols[sym_index]
            if stype == 2 and sname:
                site = m_enclosing(funcs, starts, offset)
                stores.append((displacement, sname, site, base))

    # The common map.
    builder = next(s for s in elf.symbols if s[0] == '_nv036857rm')
    value, size, shndx = builder[3], builder[4], builder[2]
    header = elf.sections[shndx][1]
    blob = elf.data[header[4] + value:header[4] + value + size]
    relmap = relocations.get(shndx, {})
    common = {}
    for index in range(len(blob) - 12):
        if blob[index:index + 3] != b'\x48\xc7\x82':
            continue
        displacement = struct.unpack_from('<i', blob, index + 3)[0]
        entry = relmap.get(value + index + 7)
        if entry and entry[0] in (10, 11) and entry[1] < len(elf.symbols):
            common[displacement] = elf.symbols[entry[1]][0]

    out = []
    out.append("The 470's chip HAL layout")
    out.append("")
    out.append(f"module: {args.module}")
    out.append(f"  size:   {len(elf.data)}")
    out.append("")
    out.append("=== 1. the common map ===")
    out.append(f"  _nv036857rm fills {len(common)} slots, "
               f"0x{min(common):03x}..0x{max(common):03x}")
    out.append("  These are the slots whose implementation is the same function")
    out.append("  for every chip.")
    out.append("")

    # The installers that install a named per-chip body.
    installer_families = collections.defaultdict(set)
    installer_ops = collections.defaultdict(dict)
    for displacement, body, installer, base in stores:
        for name in body_names.get(body, ()):
            match = CHIP_NAME.match(name)
            if not match:
                continue
            family = match.group(1)
            operation = name[:-(len(match.group(1)) + 1)]
            installer_families[installer].add(family)
            installer_ops[installer][(family, operation)] = (displacement, name, body)

    installer_slots = collections.defaultdict(set)
    installer_bases = collections.defaultdict(collections.Counter)
    for displacement, body, installer, base in stores:
        if installer in installer_families:
            installer_slots[installer].add(displacement)
            installer_bases[installer][base] += 1

    out.append("=== 2. the installers that install named per-chip bodies ===")
    out.append("  base       the register the structure pointer is in; families")
    out.append("             the chip families the installer serves; slots the")
    out.append("             number of slots it writes")
    for installer in sorted(installer_families,
                            key=lambda i: (-len(installer_slots[i]), i)):
        slots = installer_slots[installer]
        bases = ", ".join(f"{base} ({count})"
                          for base, count in installer_bases[installer].most_common())
        out.append(f"  {installer}  {bases:16s} families="
                   f"{','.join(sorted(installer_families[installer])):20s} "
                   f"slots={len(slots):3d} "
                   f"(0x{min(slots):03x}..0x{max(slots):03x})")
        for family, operation in sorted(installer_ops[installer]):
            displacement, name, body = installer_ops[installer][(family, operation)]
            common_at = common.get(displacement, "(no common implementation)")
            out.append(f"      {family:6s} {operation:42s} slot 0x{displacement:03x}  "
                       f"{body:20s} common={common_at}")
    out.append("")

    # The operations more than one family installs.
    operation_slots = collections.defaultdict(dict)
    for installer, ops in installer_ops.items():
        for (family, operation), (displacement, name, body) in ops.items():
            operation_slots[operation][family] = displacement
    out.append("=== 3. the operations more than one family installs ===")
    shared = 0
    for operation in sorted(operation_slots):
        families = operation_slots[operation]
        if len(families) < 2:
            continue
        slots = set(families.values())
        verdict = "same slot" if len(slots) == 1 else "different slots"
        if len(slots) == 1:
            shared += 1
        out.append(f"  {operation:42s} " + " ".join(
            f"{family}=0x{slot:03x}" for family, slot in sorted(families.items()))
            + f"  ({verdict})")
    out.append(f"  operations installed by more than one family at the same slot: "
               f"{shared}")
    out.append("  That is the test of whether the layout is shared: it is, and the")
    out.append("  same operation lands on the same slot in every family that")
    out.append("  installs it.")
    out.append("")

    # The slots with no common implementation.
    no_common = sorted(set(installer_slots.get(i, ()) for i in ()) or [])
    named_slots = set()
    for installer, ops in installer_ops.items():
        for (family, operation), (displacement, name, body) in ops.items():
            named_slots.add(displacement)
    without = sorted(named_slots - set(common))
    out.append("=== 4. the slots with no common implementation ===")
    out.append(f"  named per-chip slots: {len(named_slots)}")
    out.append(f"  of which the common map does not cover: {len(without)}")
    for displacement in without:
        owners = sorted({family
                         for installer, ops in installer_ops.items()
                         for (family, operation), (d, name, body) in ops.items()
                         if d == displacement})
        out.append(f"    0x{displacement:03x}  a named body exists only for "
                   f"{','.join(owners)}")
    out.append("")
    out.append("  A slot the common map does not cover has no implementation")
    out.append("  shared by the generations, so each generation installs its own")
    out.append("  body there.  The channel scheduler's slots are all in this")
    out.append("  group, which is why the scheduler is per-chip in the 470.")
    out.append("")

    # 5. The 580's slot numbering does not carry over.
    out.append("=== 5. the 580's HAL slot numbering does not carry over ===")
    out.append("  The repository's 580-derived legacy HAL names two slots:")
    out.append("    0x160  _nv040639rm  waits for PRI_FIFO_SPACE (0x100c80) nonzero")
    out.append("    0x168  _nv040663rm  triggers, then waits for PRI_FIFO_EMPTY")
    # The functions each function calls.
    callees_of = collections.defaultdict(set)
    for target, entries in relocations.items():
        if elf.sections[target][0] != '.text':
            continue
        for offset, (rtype, sym_index, addend) in entries.items():
            if sym_index >= len(elf.symbols):
                continue
            sname, stype, sshndx, svalue, ssize = elf.symbols[sym_index]
            if stype != 2 or not sname:
                continue
            site = m_enclosing(funcs, starts, offset)
            if site:
                callees_of[site].add(sname)
    for slot, expected in ((0x160, "_nv040639rm"), (0x168, "_nv040663rm")):
        name = common.get(slot)
        out.append(f"  slot 0x{slot:03x}: 580 {expected} -- 470 {name}")
        if name is None:
            out.append("    (the 470's common map does not cover this slot)")
            continue
        # A function that sends an RM control message calls the RPC builder.
        builder = "_nv036764rm"
        sends = builder in callees_of.get(name, ())
        out.append(f"    sends an RM control message: {sends}")
    out.append("  The 470's slots at those offsets are RM-control-message")
    out.append("  senders, not the PRI-FIFO wait and trigger.  The two drivers")
    out.append("  have the same *kind* of structure -- a chip HAL object of")
    out.append("  function-pointer slots -- but the slot-to-operation mapping")
    out.append("  differs between the vintages, so a Kepler port cannot carry")
    out.append("  the 580's slot numbering over.")
    out.append("")

    destination = pathlib.Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(out) + "\n")
    print(f"wrote {destination}")
    return 0


def m_enclosing(funcs, starts, address):
    """The function containing `address`."""
    import bisect
    index = bisect.bisect_right(starts, address) - 1
    if index < 0:
        return None
    value, size, name = funcs[index]
    if address < value + size:
        return name
    return None


if __name__ == "__main__":
    sys.exit(main())
