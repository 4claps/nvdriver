#!/usr/bin/env python3
"""Recover the 470 kernel module's Kepler HAL surface and per-chip table.

The 470 driver dispatches its per-chip HAL through function-pointer slots.
Each named HAL body carries its **name** as a string literal
(`busCreateFbSegment_GK104`, `fifoChannelGroupEnable_GK110`,
`flcnLoadUcode_GK104`, ...); those literals are diagnostic labels used by the
body's logging and assertion path, not dispatch keys.  A named body is
either installed into a function-pointer slot by a per-chip installer or
called directly by the per-chip constructor.

The surface has three levels, and this script recovers all of them:

  * the **body** -- the function that carries the name string, and so
    implements the operation for that chip;
  * the **installer** -- the function that puts the body into the chip's HAL
    structure;
  * the **per-chip init** -- the per-chip entry point the driver keeps in
    its per-chip table.

This script turns that into a table:

  * every per-chip HAL name string in the module's initialised data, grouped
    by the chip suffix, so Kepler's set can be seen against the other
    families' (the control);
  * for each Kepler name, the body and the installer, with addresses and
    sizes;
  * the per-chip table the driver builds in `_nv036857rm`: the stores are
    `mov qword ptr [reg + slot], <per-chip init>`, one 8-byte slot per
    populated slot.

**The slot displacement is not the legacy `PMC_BOOT_0` architecture value.**
An earlier note in this directory said it was, and said that the table held
one entry per architecture.  The table has 142 populated slots at
irregularly spaced 8-byte displacements (0x080, 0x088, 0x090, 0x098, 0x0a0,
0x0a8, 0x0b8, ...), which no architecture encoding can produce: the
architecture values are multiples of 0x10.  The earlier extraction also
filtered the slots to `0x100 <= arch <= 0x180 && (arch & 0xf) == 0`, which
discarded most of the table and kept only the subset that happened to
satisfy the (wrong) shape.

The module is a relocatable ELF, so every reference to a string literal is a
relocation rather than a resolved immediate.  The script therefore works from
the relocation table, not from a byte scan.

Usage:
    find_kepler_hal_bodies.py <nvidia.ko> [--out evidence/Kepler470HalBodies.txt]
"""

import argparse
import bisect
import collections
import hashlib
import pathlib
import re
import struct
import sys

SHT_PROGBITS = 1
SHT_RELA = 4
R_X86_64_32 = 10
R_X86_64_32S = 11

# A per-chip HAL name: an identifier with a chip suffix.
CHIP_NAME = re.compile(r'^_?[A-Za-z][A-Za-z0-9_]*_([A-Z]{2}[0-9]{2,4}[A-Z]?)$')
# The chips the 470 driver carries per-chip HAL bodies for.
KEPLER = ("GK",)
# The store form the per-architecture table is built with.
STORE_PREFIX = b'\x48\xc7\x82'


class Elf:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.data = self.path.read_bytes()
        self.sections = self._sections()
        self.by_name = {name: i for i, (name, _) in enumerate(self.sections)}
        self.symbols = self._symbols()

    def _sections(self):
        data = self.data
        if data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
            raise SystemExit(f'{self.path}: not a 64-bit little-endian ELF file')
        e_shoff, = struct.unpack_from('<Q', data, 40)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', data, 58)
        hdrs = [struct.unpack_from('<IIQQQQIIQQ', data, e_shoff + i * e_shentsize)
                for i in range(e_shnum)]
        str_off, str_size = hdrs[e_shstrndx][4], hdrs[e_shstrndx][5]
        shstr = data[str_off:str_off + str_size]
        out = []
        for h in hdrs:
            nul = shstr.find(b'\x00', h[0])
            name = shstr[h[0]:nul if nul != -1 else len(shstr)].decode('utf-8', 'replace')
            out.append((name, h))
        return out

    def _symbols(self):
        data = self.data
        _, h = self.sections[self.by_name['.symtab']]
        _, strh = self.sections[self.by_name['.strtab']]
        strtab = data[strh[4]:strh[4] + strh[5]]
        entsize = h[9] or 24
        symbols = []
        for i in range(h[5] // entsize):
            st_name, st_info, _st_other, st_shndx, st_value, st_size = \
                struct.unpack_from('<IBBHQQ', data, h[4] + i * entsize)
            nul = strtab.find(b'\x00', st_name)
            name = strtab[st_name:nul if nul != -1 else len(strtab)].decode('utf-8', 'replace')
            symbols.append((name, st_info & 0xf, st_shndx, st_value, st_size))
        return symbols

    def section(self, name):
        return self.sections[self.by_name[name]][1]

    def strings(self):
        """Every NUL-terminated printable string in the initialised data."""
        out = {}
        for name, h in self.sections:
            if h[1] != SHT_PROGBITS or not h[5] or h[5] > 0x2000000:
                continue
            blob = self.data[h[4]:h[4] + h[5]]
            for match in re.finditer(rb'[\x20-\x7e]{4,96}\x00', blob):
                out[h[3] + match.start()] = match.group()[:-1].decode('ascii')
        return out

    def relocations(self):
        """Relocation site -> (type, symbol index, addend), by target section."""
        out = collections.defaultdict(dict)
        for name, h in self.sections:
            if h[1] != SHT_RELA:
                continue
            entsize = h[9] or 24
            target = h[7]  # sh_info: the section the relocations apply to
            for i in range(h[5] // entsize):
                r_offset, r_info, r_addend = struct.unpack_from('<QQq', self.data,
                                                                  h[4] + i * entsize)
                out[target][r_offset] = (r_info & 0xffffffff, r_info >> 32, r_addend)
        return out

    def functions(self):
        """The module's functions, sorted by address."""
        funcs = sorted((value, size, name) for name, stype, _shndx, value, size
                       in self.symbols
                       if stype == 2 and size and name.startswith('_nv'))
        return funcs


def enclosing(funcs, starts, address):
    index = bisect.bisect_right(starts, address) - 1
    if index < 0:
        return None
    value, size, name = funcs[index]
    if address < value + size:
        return name, value, size
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built 470 nvidia.ko")
    parser.add_argument("--out", default="evidence/Kepler470HalBodies.txt")
    parser.add_argument("--table-builder", default="_nv036857rm",
                        help="the function that builds the per-architecture table")
    args = parser.parse_args(argv)

    elf = Elf(args.module)
    funcs = elf.functions()
    starts = [f[0] for f in funcs]
    relocations = elf.relocations()
    all_strings = elf.strings()
    strings = all_strings

    chip_names = {addr: text for addr, text in all_strings.items()
                  if CHIP_NAME.match(text)}
    by_chip = collections.defaultdict(list)
    for addr, text in chip_names.items():
        by_chip[CHIP_NAME.match(text).group(1)].append((addr, text))

    out = []
    out.append("Kepler HAL surface and the 470's per-chip table (NVIDIA 470.256.02)")
    out.append("")
    out.append(f"module: {args.module}")
    out.append(f"  size:   {len(elf.data)}")
    out.append(f"  sha256: {hashlib.sha256(elf.data).hexdigest()}")
    out.append("")

    out.append("=== 1. per-chip HAL name strings, by chip suffix ===")
    out.append("    (the other families are the control: the 470 carries the same")
    out.append("     diagnostic-label and per-chip-body mechanism for them)")
    for chip in sorted(by_chip, key=lambda c: -len(by_chip[c])):
        out.append(f"  {chip:8s} {len(by_chip[chip]):5d} name strings")
    out.append("")

    # Which relocations point at a chip name string?
    hits = collections.defaultdict(list)
    # Which functions reference a given function symbol (the installers).
    body_refs = collections.defaultdict(list)
    # (installer, relocation site) -> the HAL structure slot it writes.
    install_slots = {}
    # Every `mov qword ptr [reg+slot], imm32` in the module: the slot, the
    # function it stores, and the function that stores it.
    writes = []
    # The per-chip HAL name each function carries.
    body_names = collections.defaultdict(set)
    func_by_address = collections.defaultdict(list)
    for name, stype, _shndx, value, _size in elf.symbols:
        if stype == 2 and name.startswith('_nv'):
            func_by_address[value].append(name)
    text_offset = elf.section('.text')[4]
    for target, entries in relocations.items():
        for offset, (rtype, sym_index, addend) in entries.items():
            if sym_index >= len(elf.symbols):
                continue
            sname, stype, sshndx, svalue, ssize = elf.symbols[sym_index]
            candidates = [svalue + addend]
            if 0 <= sshndx < len(elf.sections):
                candidates.append(elf.sections[sshndx][1][3] + addend)
            site = enclosing(funcs, starts, offset)
            for candidate in candidates:
                if candidate in chip_names:
                    hits[chip_names[candidate]].append(
                        (elf.sections[target][0], offset, rtype, site))
                    if site:
                        body_names[site[0]].add(chip_names[candidate])
                    break
                if candidate in strings and CHIP_NAME.match(strings[candidate]):
                    break
                for referenced in func_by_address.get(candidate, ()):
                    if site:
                        body_refs[referenced].append(
                            (elf.sections[target][0], offset, site[0]))
                    break
            if stype == 2 and sname:
                # A call or an address-taken of a function: the target is the
                # symbol itself (the relocation's addend is the PC bias).
                if site:
                    body_refs[sname].append((elf.sections[target][0], offset, site[0]))
                    # An installer stores the body: `mov qword ptr [reg+slot],
                    # imm32` -- the immediate's relocation is the one here.
                    # Only an absolute 32-bit relocation is such a store; a
                    # call's PC-relative relocation is not.
                    if (elf.sections[target][0] == '.text'
                            and rtype in (R_X86_64_32, R_X86_64_32S)):
                        window = elf.data[text_offset + offset - 7:text_offset + offset]
                        if len(window) == 7 and window[0] == 0x48 and window[1] == 0xc7 \
                                and (window[2] & 0xc0) == 0x80 \
                                and (window[2] & 0x07) != 0x04:
                            slot = struct.unpack_from('<i', window, 3)[0]
                            install_slots[(site[0], offset)] = slot
                            writes.append((slot, sname, site[0]))

    # The Kepler bodies: the ones that carry a Kepler name.
    kepler_bodies = {fn for fn, names in body_names.items()
                     if any(CHIP_NAME.match(n).group(1).startswith(KEPLER) for n in names)}
    kepler_writes = [(slot, body, installer) for slot, body, installer in writes
                     if body in kepler_bodies]

    out.append("=== 2. Kepler HAL names, their bodies, their installers and slots ===")
    out.append("    body      = the function that carries the name string, and so")
    out.append("               implements the operation for that chip")
    out.append("    installer = the function that stores the body into the chip's HAL")
    out.append("               structure")
    out.append("    slot      = the offset in that structure the installer writes")
    kepler = sorted((text, addr) for addr, text in chip_names.items()
                    if CHIP_NAME.match(text).group(1).startswith(KEPLER))
    for text, addr in kepler:
        entries = hits.get(text, [])
        bodies = sorted({e[3][0] for e in entries if e[3]})
        detail = []
        for body in bodies:
            value, size = next((v, s) for v, s, n in funcs if n == body)
            installs = sorted({(installer, slot) for slot, stored, installer in writes
                               if stored == body})
            install_text = ", ".join(
                f"{installer}" + (f" @ slot {slot:#x}" if slot is not None else "")
                for installer, slot in installs)
            callers = sorted({r[2] for r in body_refs.get(body, ())}
                             - {installer for installer, _ in installs})
            detail.append(
                f"{body} @ 0x{value:x} (size {size}), installed by "
                f"{install_text if install_text else '(not installed)'}"
                + (f", called by {', '.join(callers)}" if callers else ""))
        out.append(f"  {text}")
        out.append(f"    string @ 0x{addr:x}, references: {len(entries)}")
        out.append(f"    {detail[0] if detail else '(no body found)'}")
    out.append("")

    out.append(f"=== 3. the common HAL table ({args.table_builder}) ===")
    builder = next((s for s in elf.symbols if s[0] == args.table_builder), None)
    if builder is None:
        out.append(f"  {args.table_builder} not found")
        table = {}
    else:
        value, size, shndx = builder[3], builder[4], builder[2]
        header = elf.sections[shndx][1]
        blob = elf.data[header[4] + value: header[4] + value + size]
        relmap = relocations.get(shndx, {})
        rows = {}
        for i in range(len(blob) - len(STORE_PREFIX) - 5):
            if blob[i:i + len(STORE_PREFIX)] != STORE_PREFIX:
                continue
            disp = struct.unpack_from('<i', blob, i + 3)[0]
            site = value + i + len(STORE_PREFIX) + 4
            entry = relmap.get(site)
            if entry is None:
                continue
            rtype, sym_index, addend = entry
            if rtype not in (R_X86_64_32, R_X86_64_32S):
                continue
            if sym_index >= len(elf.symbols):
                continue
            sname, stype, sshndx, svalue, ssize = elf.symbols[sym_index]
            target = sname if sname else f'{elf.sections[sshndx][0]}+{addend:#x}'
            rows[disp] = (target, svalue)
        out.append(f"  {args.table_builder} @ 0x{value:x}, size {size}")
        out.append("  one 8-byte slot per entry of the chip HAL structure")
        for disp in sorted(rows):
            target, tvalue = rows[disp]
            out.append(f"    slot 0x{disp:03x} (index {disp // 8:3d})  ->  "
                       f"{target} @ 0x{tvalue:x}")
        out.append(f"  populated slots: {len(rows)}")
        out.append("  the slot displacement is NOT the legacy PMC_BOOT_0 architecture")
        out.append("  value: the architecture values are multiples of 0x10, and this")
        out.append("  table's displacements are not")
        table = {disp: target for disp, (target, _) in rows.items()}
    out.append("")

    # 4. The slot map the common table and the per-chip installers share,
    #    and what Kepler overrides in it.
    out.append("=== 4. the chip HAL structure's slot map, and Kepler's overrides ===")
    all_slots = {entry[0] for entry in writes}
    out.append(f"  offsets the module writes a function pointer at, in total: "
               f"{len(all_slots)}")
    out.append("  (that total spans several structures: different installers")
    out.append("   fill different-sized structures, and the same offset is")
    out.append("   written by dozens of functions with different targets -- one")
    out.append("   for each chip's own copy of the layout)")
    out.append(f"  offsets the common table fills: {len(table)} "
               f"(0x{min(table):03x}..0x{max(table):03x})")
    missing = [slot for slot in table if slot not in all_slots]
    out.append(f"  common-table offsets no code writes: {len(missing)}")
    overrides = collections.defaultdict(dict)
    for slot, body, installer in kepler_writes:
        overrides[slot][body] = installer
    replaced = len(set(overrides) & set(table))
    out.append(f"  offsets Kepler installs a body into: {len(overrides)}")
    out.append(f"    of which replace a common implementation: {replaced}")
    out.append(f"    of which are Kepler's own: {len(set(overrides) - set(table))}")
    out.append("")
    out.append("  slot      common implementation   Kepler body            installer")
    for slot in sorted(overrides):
        common = table.get(slot, "(no common implementation)")
        for body, installer in sorted(overrides[slot].items()):
            names = ",".join(sorted(body_names.get(body, ())))
            out.append(f"  0x{slot:03x}    {common:22s} {body:20s} {installer:18s} {names}")
    out.append("")

    # 5. How much of the common map each chip family overrides.
    out.append("=== 5. what each chip family overrides ===")
    by_family = collections.defaultdict(set)
    for slot, body, installer in writes:
        names = body_names.get(body, ())
        families = {CHIP_NAME.match(name).group(1) for name in names
                    if CHIP_NAME.match(name)}
        for family in families:
            by_family[family].add(slot)
    union = set()
    for family in sorted(by_family):
        slots = by_family[family]
        union |= slots
        common = len(slots & set(table))
        out.append(f"  {family:8s} overrides {len(slots):3d} slots "
                   f"({common} of them have a common implementation, "
                   f"{len(slots) - common} are its own)")
    out.append(f"  offsets at least one family overrides: {len(union)}")
    out.append(f"  of the {len(table)} common offsets, {len(union & set(table))} are "
               f"overridden by some family and "
               f"{len(table) - len(union & set(table))} are common to all")
    out.append("")

    destination = pathlib.Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(out) + "\n")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
