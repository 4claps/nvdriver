#!/usr/bin/env python3
"""DCB Communications Control Block (CCB) entry decode, from the original 580.178.04 instructions.

``_nv021796rm`` is the stock loop that turns the raw CCB entry words into I2C and DP AUX port
assignments. Its caller ``_nv000057rm`` reads the words with ``_nv021802rm``, which also stores
the CCB version byte at display object +0x208. For each CCB index the loop does one of:

- I2C: ``OBJI2C`` slot +0x240 (``_nv036787rm`` -> ``_nv036790rm``) with the CCB index, the
  physical I2C port and the bus speed in kHz;
- DP AUX: ``_nv026419rm`` with the CCB index and the physical AUX port;
- nothing, or a log call for an entry it does not accept.

The tool runs ``_nv021796rm`` under Unicorn, in isolated RAM, on a list of raw entry words, for
CCB versions 0x30, 0x40, 0x41 and 0x42 and for each value of the two OBJI2C speed flags the loop
reads (+0x24a and +0x24b). It records the calls per CCB index.

Scripted, not run: the GPU lookup (``_nv049086rm`` returns 0, ``_nv005245rm`` returns a GPU whose
+0x20e8 is an OBJI2C and +0x2118 a DP AUX object), the OBJI2C slot +0x240 and ``_nv026419rm``
(recorded), and the log calls ``_nv047869rm``/``_nv046745rm`` (counted). The output is
``src/nvidia/src/gpu/rom_dcb_ccb_vectors.rs``.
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
STUBS = 0x61000000
BSS = 0x70000000
LOOP = "_nv021796rm"
DPAUX_SET_PORT = "_nv026419rm"
OUTPUT = ROOT / "src/nvidia/src/gpu/rom_dcb_ccb_vectors.rs"
VERSIONS = (0x30, 0x40, 0x41, 0x42)
NONE = 0xFF


def entry_words() -> list[int]:
    """Raw CCB entry words: synthetic field combinations plus public 750 Ti / GM20x entries."""
    words: list[int] = []
    # CCB 4.0 layout, access byte 31:24. Access 5 (I2C): port 3:0, speed 7:4, hybrid 8,
    # partner 12:9. Access 6 (DP AUX): port 3:0, hybrid 8, partner 12:9.
    for access in (0x00, 0x01, 0x04, 0x05, 0x06, 0x07, 0x80, 0xFF):
        for low in (0x000, 0x003, 0x00F, 0x180, 0x588, 0x1E1F):
            words.append(access << 24 | low)
    for speed in range(16):
        words.append(0x0500_0002 | speed << 4)
    words += [
        0x0500_0080,  # EVGA GTX 750 Ti (public, #693): port 0, speed 8
        0x0500_0588,  # port 8, speed 8, hybrid, partner 2
        0x0500_0186,  # port 6, speed 8, hybrid, partner 0
        0x0600_0102,  # DP AUX 2, hybrid
        0x0505_0102,  # reserved bits 23:13 set
        0xFFFF_FFFF,
        0x0000_0000,
    ]
    # CCB 4.1 layout: I2C 4:0, AUX 9:5, reserved 27:10, speed 31:28.
    for i2c in (0x00, 0x06, 0x09, 0x0A, 0x1E, 0x1F):
        for aux in (0x00, 0x03, 0x05, 0x1F):
            words.append(aux << 5 | i2c)
    for speed in range(16):
        words.append(speed << 28 | 0x3E0 | 0x04)
    words += [0x1000_0066, 0x1000_0087, 0x1000_03E0, 0x0000_03FF, 0x0FFF_FC00 | 0x3E2]
    seen: set[int] = set()
    out = []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify the Rust vectors without modifying files.",
    )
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
    start, size = syms[LOOP]["st_value"], syms[LOOP]["st_size"]

    # Undefined symbols get a stub address each.
    undefined: dict[str, int] = {}
    for off, sym_idx, r_type, addend in parsed["iter_relocations"](".rela.text"):
        if not start <= off < start + size:
            continue
        sym = symbols[sym_idx]
        if sym["st_shndx"] == 0:
            base = undefined.setdefault(sym["name"], STUBS + 0x10 * len(undefined))
        else:
            require(
                sym["st_shndx"] in (tx, rd, bs),
                f"unsupported section {(sym['name'], sym['st_shndx'])}",
            )
            base = {tx: TEXT, rd: RODATA, bs: BSS}[sym["st_shndx"]] + sym["st_value"]
        value = base + addend
        if r_type == 2:
            value -= TEXT + off
        else:
            require(r_type == 11, f"unsupported relocation type {r_type}")
        struct.pack_into("<i", text, off, value)
    require(set(undefined) == {"__x86_indirect_thunk_rax"}, f"undefined {sorted(undefined)}")

    uc = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    uc.mem_map(TEXT, (len(text) + 4095) & ~4095)
    uc.mem_write(TEXT, bytes(text))
    uc.mem_map(RODATA, (len(rodata) + 4095) & ~4095)
    uc.mem_write(RODATA, rodata)
    uc.mem_map(DATA, 0x100000)
    uc.mem_map(STACK, 0x10000)
    uc.mem_map(STOP, 4096)
    uc.mem_map(STUBS, 4096)
    uc.mem_map(BSS, 0x10000)

    def address(n: str) -> int:
        return TEXT + syms[n]["st_value"]

    def reg(r: int) -> int:
        return uc.reg_read(r)

    def ret(value: int) -> None:
        rsp = reg(x86.UC_X86_REG_RSP)
        rip = int.from_bytes(uc.mem_read(rsp, 8), "little")
        uc.reg_write(x86.UC_X86_REG_RAX, value)
        uc.reg_write(x86.UC_X86_REG_RSP, rsp + 8)
        uc.reg_write(x86.UC_X86_REG_RIP, rip)

    display = DATA + 0x10000
    gpu = DATA + 0x20000
    i2c = DATA + 0x30000
    dpaux = DATA + 0x40000
    words_at = DATA + 0x50000
    i2c_slot = STUBS + 0x800

    a_lookup = address("_nv049086rm")
    a_gpu = address("_nv005245rm")
    a_dpaux = address(DPAUX_SET_PORT)
    logs = {address(n) for n in ("_nv047869rm", "_nv046745rm")}
    thunk = undefined["__x86_indirect_thunk_rax"]
    state: dict = {}

    def hook(emu, pc, _size, _user):
        if pc == thunk:
            emu.reg_write(x86.UC_X86_REG_RIP, reg(x86.UC_X86_REG_RAX))
        elif pc == i2c_slot:
            require(reg(x86.UC_X86_REG_RDI) == i2c, "OBJI2C slot called on another object")
            idx = reg(x86.UC_X86_REG_RSI) & 0xFFFFFFFF
            state["i2c"][idx] = (reg(x86.UC_X86_REG_RDX) & 0xFFFFFFFF, reg(x86.UC_X86_REG_RCX) & 0xFFFFFFFF)
            ret(0)
        elif pc == a_dpaux:
            require(reg(x86.UC_X86_REG_RDI) == dpaux, "DP AUX setter called on another object")
            idx = reg(x86.UC_X86_REG_RSI) & 0xFFFFFFFF
            state["aux"][idx] = reg(x86.UC_X86_REG_RDX) & 0xFFFFFFFF
            ret(0)
        elif pc == a_lookup:
            ret(0)
        elif pc == a_gpu:
            ret(gpu)
        elif pc in logs:
            state["logs"] += 1
            ret(0)
        elif TEXT <= pc < TEXT + len(text) and not address(LOOP) <= pc < address(LOOP) + size:
            raise SystemExit(f"unexpected call into .text+{pc - TEXT:#x}")
        elif STUBS <= pc < STUBS + 0x1000:
            raise SystemExit(f"unexpected stub {pc:#x}")

    uc.hook_add(unicorn.UC_HOOK_CODE, hook)

    def run_one(version: int, word: int, flags: int) -> tuple[int, int, int, bool]:
        uc.mem_write(DATA, bytes(0x60000))
        uc.mem_write(display + 0x208, struct.pack("<I", version))
        uc.mem_write(gpu + 0x20E8, struct.pack("<Q", i2c))
        uc.mem_write(gpu + 0x2118, struct.pack("<Q", dpaux))
        uc.mem_write(i2c + 0x240, struct.pack("<Q", i2c_slot))
        uc.mem_write(i2c + 0x24A, bytes([flags & 1, (flags >> 1) & 1]))
        # Two entries: the word under test at CCB index 1 after a fixed unused 0xff entry, so the
        # CCB index the loop passes is checked too.
        uc.mem_write(words_at, struct.pack("<2I", 0xFFFF_FFFF, word))
        state.update(i2c={}, aux={}, logs=0)
        uc.reg_write(x86.UC_X86_REG_RDI, display)
        uc.reg_write(x86.UC_X86_REG_RSI, words_at)
        uc.reg_write(x86.UC_X86_REG_RDX, 2)
        uc.reg_write(x86.UC_X86_REG_RSP, STACK + 0xFFE8)
        uc.reg_write(x86.UC_X86_REG_RBP, STACK + 0x8000)
        uc.mem_write(STACK + 0xFFE8, struct.pack("<Q", STOP))
        uc.emu_start(address(LOOP), STOP, count=10000)
        require(reg(x86.UC_X86_REG_RIP) == STOP, f"{LOOP} did not reach STOP")
        # 0xffffffff decodes as unused in both layouts, so index 0 must stay silent.
        require(0 not in state["i2c"] and 0 not in state["aux"], "index 0 was assigned")
        require(set(state["i2c"]) <= {1} and set(state["aux"]) <= {1}, "unexpected CCB index")
        port, speed = state["i2c"].get(1, (NONE, 0))
        aux = state["aux"].get(1, NONE)
        return port, speed, aux, state["logs"] != 0

    rows = []
    for version in VERSIONS:
        for word in entry_words():
            runs = [run_one(version, word, flags) for flags in range(4)]
            # Only the I2C speed and the log call can depend on the two speed flags.
            require(len({(r[0], r[2]) for r in runs}) == 1, f"{version:#x} {word:#x}: ports vary")
            speeds = [r[1] for r in runs]
            logged = sum(1 << flags for flags, r in enumerate(runs) if r[3])
            rows.append((version, word, runs[0][0], speeds, runs[0][2], logged))

    lines = [
        "// Generated by tools/generate_ccb_entry_oracle.py; do not edit.",
        "// 580.178.04 `_nv021796rm` (CCB entry -> OBJI2C slot +0x240 / `_nv026419rm`) under Unicorn.",
        "// (CCB version, raw entry, I2C port (0xff: no I2C call),",
        "//  I2C speed in kHz per OBJI2C flags value 0..=3 (bit 0: +0x24a, bit 1: +0x24b; 0: no I2C call),",
        "//  AUX port (0xff: no AUX call), log call made per flags value (bit n: flags value n))",
        "const CCB_ENTRY_VECTORS: &[(u8, u32, u8, [u16; 4], u8, u8)] = &[",
    ]
    for version, word, port, speeds, aux, logged in rows:
        sp = ", ".join(str(v) for v in speeds)
        lines.append(
            f"    (0x{version:02x}, 0x{word:08x}, 0x{port:02x}, [{sp}], 0x{aux:02x}, 0b{logged:04b}),"
        )
    lines.append("];")
    write_or_check_text(OUTPUT, "\n".join(lines) + "\n", args.check, "CCB entry vectors")
    print(len(rows), "vectors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
