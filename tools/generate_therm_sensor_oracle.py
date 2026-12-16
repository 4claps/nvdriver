#!/usr/bin/env python3
"""GPU die temperature sensor per chip index, from the original 580.178.04 instructions.

The thermal HAL slot +0x1b0 reads the internal temperature sensor. Under Unicorn and in isolated
RAM, the tool:

1. runs ``_nv006048rm``, the thermal HAL constructor, for every chip index 0..=127 (the u16 at
   +0x10 of the chip descriptor in RSI) on a zeroed object, and records which function it stores
   at +0x1b0;
2. runs the three reader functions that slot holds on the chips nvdriver runs natively
   (``_nv059301rm``, ``_nv059302rm``, ``_nv059303rm``) for sensor 0 and 1 and a set of raw
   register words, with the register read (``_nv053907rm``) answered by the tool and the sensor
   count slot (+0x260 of the object) answering 1. It records the register read, the status and
   the 24.8 temperature.

The output is ``src/nvidia/src/gpu/therm_sensor_vectors.rs``. No physical or native calls are
made; ``_nv047869rm``/``_nv046745rm`` (logging) return at once.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _gr_rm_oracle_elf import (
    ROOT,
    discover_rm_object,
    parse_elf64_rm_object,
    require,
    require_unicorn,
    write_or_check_text,
)

TEXT = 0x10000000
DATA = 0x30000000
STACK = 0x40000000
RODATA = 0x50000000
STOP = 0x60000000
BSS = 0x70000000
STUB = 0x61000000
# The retpoline thunk the readers call the sensor-count slot through: a plain `jmp rax`.
THUNK = STUB + 0x100
CTOR = "_nv006048rm"
READERS = ["_nv059301rm", "_nv059302rm", "_nv059303rm"]
SENSOR_COUNT = 1
CHIP_INDICES = range(0x80)
# Raw words: the six GM107 stock values in `stock-clock.HCQg1REx` span (low, peak and the
# bits-30:29 = 0/2/3 cases), sign and field edges, and the bus-error words nvidia_rs can read.
RAW_WORDS = [
    0x0000_0000,
    0x0000_1BF0,
    0x2000_1BF0,
    0x2000_1D90,
    0x2000_1F08,
    0x4000_1F08,
    0x6000_1F08,
    0x2001_FFF8,
    0x2001_0000,
    0x2000_0008,
    0x2000_0007,
    0x3FFF_FFFF,
    0x8000_1F08,
    0xBADF_1100,
    0xBADF_5040,
    0xFFFF_FFFF,
]
OUTPUT = ROOT / "src/nvidia/src/gpu/therm_sensor_vectors.rs"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify the Rust vectors without modifying files.")
    p.add_argument(
        "--rm-object",
        default=None,
        help="Path to 580.178.04 nv-kernel.o_binary (overrides auto-discovery).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    unicorn, x86 = require_unicorn()

    parsed = parse_elf64_rm_object(discover_rm_object(args.rm_object))
    symbols = parsed["symbols"]
    syms = parsed["defined"]
    text = bytearray(parsed["section_bytes"](".text"))
    rodata = parsed["section_bytes"](".rodata")
    tx = parsed["section_index"](".text")
    rd = parsed["section_index"](".rodata")
    bs = parsed["section_index"](".bss")
    names = [CTOR, *READERS]
    spans = [(syms[n]["st_value"], syms[n]["st_size"]) for n in names]

    for off, sym_idx, r_type, addend in parsed["iter_relocations"](".rela.text"):
        if not any(a <= off < a + size for a, size in spans):
            continue
        sym = symbols[sym_idx]
        if sym["name"] == "__x86_indirect_thunk_rax":
            value = THUNK + addend
        else:
            require(sym["st_shndx"] in (tx, rd, bs), f"unsupported section {(sym['name'], sym['st_shndx'])}")
            value = {tx: TEXT, rd: RODATA, bs: BSS}[sym["st_shndx"]] + sym["st_value"] + addend
        if r_type in (2, 4):
            value -= TEXT + off
        else:
            require(r_type == 11, f"unsupported relocation type {r_type}")
        struct.pack_into("<i", text, off, value)

    by_address = {TEXT + s["st_value"]: name for name, s in syms.items() if s["st_shndx"] == tx}

    uc = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    uc.mem_map(TEXT, (len(text) + 4095) & ~4095)
    uc.mem_write(TEXT, bytes(text))
    uc.mem_map(RODATA, (len(rodata) + 4095) & ~4095)
    uc.mem_write(RODATA, rodata)
    uc.mem_map(DATA, 0x100000)
    uc.mem_map(STACK, 0x10000)
    uc.mem_map(STOP, 4096)
    uc.mem_map(STUB, 4096)
    uc.mem_write(THUNK, b"\xff\xe0")
    uc.mem_map(BSS, 0x10000)

    def address(n: str) -> int:
        return TEXT + syms[n]["st_value"]

    def ret(value: int) -> None:
        rsp = uc.reg_read(x86.UC_X86_REG_RSP)
        rip = int.from_bytes(uc.mem_read(rsp, 8), "little")
        uc.reg_write(x86.UC_X86_REG_RAX, value)
        uc.reg_write(x86.UC_X86_REG_RSP, rsp + 8)
        uc.reg_write(x86.UC_X86_REG_RIP, rip)

    addr_read = address("_nv053907rm")
    logs = {address(n) for n in ("_nv047869rm", "_nv046745rm")}
    state = {"raw": 0, "reads": []}

    def hook(emu, pc, _size, _user):
        if pc == addr_read:
            state["reads"].append(emu.reg_read(x86.UC_X86_REG_RCX) & 0xFFFFFFFF)
            ret(state["raw"])
        elif pc == STUB:
            ret(SENSOR_COUNT)
        elif pc in logs:
            ret(0)

    uc.hook_add(unicorn.UC_HOOK_CODE, hook)
    arg_regs = [
        x86.UC_X86_REG_RDI,
        x86.UC_X86_REG_RSI,
        x86.UC_X86_REG_RDX,
        x86.UC_X86_REG_RCX,
        x86.UC_X86_REG_R8,
    ]

    def call(name: str, params: list[int]) -> int:
        for reg_id, value in zip(arg_regs, params):
            uc.reg_write(reg_id, value)
        uc.reg_write(x86.UC_X86_REG_RSP, STACK + 0xFFE8)
        uc.reg_write(x86.UC_X86_REG_RBP, STACK + 0x8000)
        uc.mem_write(STACK + 0xFFE8, struct.pack("<Q", STOP))
        uc.emu_start(address(name), STOP, count=100000)
        require(uc.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{name} did not reach STOP")
        return uc.reg_read(x86.UC_X86_REG_RAX) & 0xFFFFFFFF

    therm = DATA + 0x10000
    chip = DATA + 0x20000
    gpu = DATA + 0x30000
    out = DATA + 0x40000

    providers = []
    for index in CHIP_INDICES:
        uc.mem_write(DATA, bytes(0x50000))
        uc.mem_write(chip + 0x10, struct.pack("<H", index))
        call(CTOR, [therm, chip])
        slot = int.from_bytes(uc.mem_read(therm + 0x1B0, 8), "little")
        name = by_address.get(slot, "none" if slot == 0 else f"0x{slot:x}")
        providers.append((index, name))

    reads = []
    for reader in READERS:
        for sensor in (0, 1):
            for raw in RAW_WORDS:
                uc.mem_write(DATA, bytes(0x50000))
                uc.mem_write(therm + 0x260, struct.pack("<Q", STUB))
                uc.mem_write(out, struct.pack("<I", 0x5A5A5A5A))
                state["raw"] = raw
                state["reads"] = []
                status = call(reader, [gpu, therm, 1, sensor, out])
                require(len(state["reads"]) <= 1, f"{reader}: more than one register read")
                register = state["reads"][0] if state["reads"] else 0
                value = struct.unpack("<i", bytes(uc.mem_read(out, 4)))[0]
                reads.append((reader, sensor, raw, register, status, value))

    lines = [
        "// Generated by tools/generate_therm_sensor_oracle.py; do not edit.",
        "// 580.178.04 `_nv006048rm` (thermal HAL constructor): the function at +0x1b0 per chip",
        "// index, and the three readers it installs on the native chips, under Unicorn.",
        "// (chip index, function stored at +0x1b0)",
        "pub(super) const PROVIDER_VECTORS: &[(u32, &str)] = &[",
    ]
    for index, name in providers:
        lines.append(f'    (0x{index:02x}, "{name}"),')
    lines += [
        "];",
        "// (reader, sensor, raw word, register read (0 = none), status, 24.8 output; 0x5a5a5a5a = unwritten)",
        "pub(super) const READ_VECTORS: &[(&str, u8, u32, u32, u32, i32)] = &[",
    ]
    for reader, sensor, raw, register, status, value in reads:
        lines.append(f'    ("{reader}", {sensor}, 0x{raw:08x}, 0x{register:x}, 0x{status:x}, {value}),')
    lines.append("];")
    write_or_check_text(OUTPUT, "\n".join(lines) + "\n", args.check, "thermal sensor vectors")
    print(len(providers), "chip indices,", len(reads), "reads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
