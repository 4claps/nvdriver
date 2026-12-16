#!/usr/bin/env python3
"""Physical PROM source policy per chip HAL index, from the original 580.178.04 setters.

For each pre-GSP chip HAL index (0x18 GM107 .. 0x23 GV100) this runs, in isolated Unicorn
memory, only original instructions:
  - the pure HAL setters `_nv006045rm` (GPIO object, +0x198 PROM access predicate),
    `_nv006018rm` (VBIOS object, +0x118 image base lookup and +0x158 initial image size; stock does not bound its PROM copy by it)
    and `_nv005901rm` (KernelBif object, +0x228 BAR0 shadow range);
  - then each selected leaf callback once: the predicate at fixed PROM offsets, the capacity
    getter, and the shadow-range getter.
No driver function other than these setters and leaf callbacks is executed. No hardware.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _pf_rom_tail_prom_elf import (
    DIGEST,
    ROOT,
    STT_FUNC,
    discover_rm_object,
    link_rom_functions,
    parse_elf64_rm_object,
    require,
    require_unicorn,
    write_or_check_text,
)

TEXT = 0x10000000
RODATA = 0x20000000
DATA = 0x30000000
STACK = 0x40000000
STOP = 0x60000000
THUNK = 0x61000000
CHIP = DATA + 0x20000
RUNTIME = DATA + 0x21000
OUT = DATA + 0x22000
# Runtime HAL index 2 is PF monolithic (`RuntimeVariant::hal_index`).
RUNTIME_PF_MONOLITHIC = 2
HAL_INDEXES = range(0x18, 0x24)
# PROM offsets at which the +0x198 predicate is evaluated (its third argument).
ACCESS_OFFSETS = [0x0, 0x3FFFC, 0x7FFFC, 0xFFFFC, 0x100000]
SETTERS = {
    "_nv006045rm": [0x198],
    "_nv006018rm": [0x118, 0x158],
    "_nv005901rm": [0x228],
}
TARGET = ROOT / "src/nvidia/src/gpu/rom_selection_vectors.rs"


class Machine:
    def __init__(self, parsed: dict, names: list[str]):
        unicorn, x86 = require_unicorn()
        self.x86 = x86
        text, rodata = link_rom_functions(
            parsed, names, text_base=TEXT, rodata_base=RODATA, thunk_rax_addr=THUNK
        )
        uc = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
        uc.mem_map(TEXT, (len(text) + 0xFFF) & ~0xFFF)
        uc.mem_write(TEXT, bytes(text))
        uc.mem_map(RODATA, (len(rodata) + 0xFFF) & ~0xFFF)
        uc.mem_write(RODATA, rodata)
        uc.mem_map(DATA, 0x30000)
        uc.mem_map(STACK, 0x10000)
        uc.mem_map(STOP, 0x1000)
        self.uc = uc
        self.defined = parsed["defined"]

    def call(self, name: str, rdi=0, rsi=0, rdx=0, rcx=0) -> int:
        x86, uc = self.x86, self.uc
        for reg, value in (
            (x86.UC_X86_REG_RDI, rdi),
            (x86.UC_X86_REG_RSI, rsi),
            (x86.UC_X86_REG_RDX, rdx),
            (x86.UC_X86_REG_RCX, rcx),
            (x86.UC_X86_REG_RAX, 0),
            (x86.UC_X86_REG_RSP, STACK + 0xFFF8),
            (x86.UC_X86_REG_RBP, STACK + 0x8000),
        ):
            uc.reg_write(reg, value)
        uc.mem_write(STACK + 0xFFF8, struct.pack("<Q", STOP))
        uc.emu_start(TEXT + self.defined[name]["st_value"], STOP, count=50000)
        require(uc.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{name} did not return")
        return uc.reg_read(x86.UC_X86_REG_RAX)

    def q(self, address: int) -> int:
        return struct.unpack("<Q", self.uc.mem_read(address, 8))[0]

    def d(self, address: int) -> int:
        return struct.unpack("<I", self.uc.mem_read(address, 4))[0]


def evaluate(parsed: dict) -> list[dict]:
    by_address = {}
    text_index = parsed["section_index"](".text")
    for sym in parsed["symbols"]:
        if sym["st_type"] == STT_FUNC and sym["st_shndx"] == text_index and sym["name"]:
            by_address.setdefault(TEXT + sym["st_value"], sym["name"])

    setters = Machine(parsed, list(SETTERS))
    selected = []
    for hal in HAL_INDEXES:
        row = {"hal": hal}
        for setter, slots in SETTERS.items():
            setters.uc.mem_write(DATA, bytes(0x30000))
            setters.uc.mem_write(CHIP + 0x10, struct.pack("<H", hal))
            setters.uc.mem_write(RUNTIME + 0x10, struct.pack("<H", RUNTIME_PF_MONOLITHIC))
            setters.call(setter, rdi=DATA, rsi=CHIP, rdx=RUNTIME)
            for slot in slots:
                name = by_address.get(setters.q(DATA + slot))
                require(name is not None, f"{setter}+{slot:#x} is not a function for HAL {hal:#x}")
                row[slot] = name
        selected.append(row)

    leaves = sorted({row[slot] for row in selected for slot in (0x198, 0x158, 0x228)})
    for name in leaves:
        size = parsed["defined"][name]["st_size"]
        start = parsed["defined"][name]["st_value"]
        for off, *_ in parsed["iter_relocations"](".rela.text"):
            require(not start <= off < start + size, f"{name} is not a leaf callback")
    run = Machine(parsed, leaves)
    rows = []
    for row in selected:
        access = [bool(run.call(row[0x198], rdx=offset) & 0xFF) for offset in ACCESS_OFFSETS]
        capacity = run.call(row[0x158]) & 0xFFFFFFFF
        run.uc.mem_write(OUT, bytes(8))
        status = run.call(row[0x228], rdx=OUT, rcx=OUT + 4) & 0xFFFFFFFF
        require(status == 0, f"{row[0x228]} returned {status:#x}")
        rows.append(
            {
                "hal": row["hal"],
                "access": access,
                "access_fn": row[0x198],
                "capacity": capacity,
                "capacity_fn": row[0x158],
                "lookup_fn": row[0x118],
                "shadow": (run.d(OUT), run.d(OUT + 4)),
                "shadow_fn": row[0x228],
            }
        )
    return rows


def render(rows: list[dict]) -> str:
    out = [
        "// Generated by tools/generate_pf_rom_selection_oracle.py; do not edit.\n",
        f"// 580.178.04 nv-kernel.o_binary sha256 {DIGEST}.\n",
        "// Original HAL setters _nv006045rm (GPIO +0x198), _nv006018rm (VBIOS +0x118/+0x158) and\n",
        "// _nv005901rm (KernelBif +0x228, runtime HAL index 2) run in Unicorn per chip HAL index;\n",
        "// each selected leaf callback then runs once (predicate at PROM_ACCESS_OFFSETS).\n",
        "const PROM_ACCESS_OFFSETS: [u32; "
        + str(len(ACCESS_OFFSETS))
        + "] = ["
        + ", ".join(f"{o:#x}" for o in ACCESS_OFFSETS)
        + "];\n",
        "const PROM_SELECTION_CASES: &[PromSelectionCase] = &[\n",
    ]
    for r in rows:
        access = ", ".join("true" if a else "false" for a in r["access"])
        out.append(
            f"    PromSelectionCase {{ hal: {r['hal']:#x}, access: [{access}], "
            f"access_fn: \"{r['access_fn']}\", capacity: {r['capacity']:#x}, "
            f"capacity_fn: \"{r['capacity_fn']}\", lookup_fn: \"{r['lookup_fn']}\", "
            f"shadow: ({r['shadow'][0]:#x}, {r['shadow'][1]:#x}), "
            f"shadow_fn: \"{r['shadow_fn']}\" }},\n"
        )
    out.append("];\n")
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the vectors file differs")
    parser.add_argument("--rm-object", help="path to the 580.178.04 nv-kernel.o_binary")
    args = parser.parse_args()
    parsed = parse_elf64_rm_object(discover_rm_object(args.rm_object))
    rows = evaluate(parsed)
    write_or_check_text(TARGET, render(rows), args.check, "PROM selection vectors")
    print(f"{len(rows)} chip HAL indexes: PROM selection vectors {'checked' if args.check else 'written'}")


if __name__ == "__main__":
    main()
