#!/usr/bin/env python3
"""Device DMA_GET_CAPS (0x0080180d) per chip index, from the original 580.178.04 instructions.

For every chip index 0..=127 the tool runs, under Unicorn and in isolated RAM:

1. ``_nv005860rm``, the OBJDMA property initializer, on a zeroed 0x138-byte object (the
   constructor ``_nv006808rm`` zeroes it with ``_nv052705rm`` before the call). The chip index is
   the u16 at +0x10 of the chip descriptor in RSI.
2. ``_nv022162rm``, the ``NV0080_CTRL_CMD_DMA_GET_CAPS`` handler, on a Device whose GPU holds that
   object at GPU+0x1fb0, with ``capsTblSize = 8`` and a 0xaa-filled table.

The output is ``src/nvidia/src/rmapi/dma_caps_vectors.rs``: the handler's status and the eight
table bytes per chip index. No physical or native calls are made. The registry key
``RMMmuMemoryMap`` (``_nv026097rm``, it can rewrite OBJDMA+0x12d) is not modelled: the vectors are
the values without that key.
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
INIT = "_nv005860rm"
HANDLER = "_nv022162rm"
NAMES = [INIT, HANDLER]
CHIP_INDICES = range(0x80)
OUTPUT = ROOT / "src/nvidia/src/rmapi/dma_caps_vectors.rs"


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
    spans = [(syms[n]["st_value"], syms[n]["st_size"]) for n in NAMES]

    for off, sym_idx, r_type, addend in parsed["iter_relocations"](".rela.text"):
        if not any(a <= off < a + size for a, size in spans):
            continue
        sym = symbols[sym_idx]
        require(sym["st_shndx"] in (tx, rd, bs), f"unsupported section {(sym['name'], sym['st_shndx'])}")
        value = {tx: TEXT, rd: RODATA, bs: BSS}[sym["st_shndx"]] + sym["st_value"] + addend
        if r_type == 2:
            value -= TEXT + off
        else:
            require(r_type == 11, f"unsupported relocation type {r_type}")
        struct.pack_into("<i", text, off, value)

    uc = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    uc.mem_map(TEXT, (len(text) + 4095) & ~4095)
    uc.mem_write(TEXT, bytes(text))
    uc.mem_map(RODATA, (len(rodata) + 4095) & ~4095)
    uc.mem_write(RODATA, rodata)
    uc.mem_map(DATA, 0x100000)
    uc.mem_map(STACK, 0x10000)
    uc.mem_map(STOP, 4096)
    uc.mem_map(BSS, 0x10000)

    def address(n: str) -> int:
        return TEXT + syms[n]["st_value"]

    def ret(value: int) -> None:
        rsp = uc.reg_read(x86.UC_X86_REG_RSP)
        rip = int.from_bytes(uc.mem_read(rsp, 8), "little")
        uc.reg_write(x86.UC_X86_REG_RAX, value)
        uc.reg_write(x86.UC_X86_REG_RSP, rsp + 8)
        uc.reg_write(x86.UC_X86_REG_RIP, rip)

    # RM API lock-owner predicate: the handler runs with the lock held, as the dispatcher does.
    addr_lock = address("_nv054248rm")
    addr_memset = address("_nv052705rm")
    logs = {address(n) for n in ("_nv047869rm", "_nv046745rm")}
    seen = {"memset": 0, "unexpected": 0}

    def hook(emu, pc, _size, _user):
        if pc == addr_lock:
            ret(1)
        elif pc == addr_memset:
            seen["memset"] += 1
            emu.mem_write(
                emu.reg_read(x86.UC_X86_REG_RDI),
                bytes([emu.reg_read(x86.UC_X86_REG_RSI) & 255]) * emu.reg_read(x86.UC_X86_REG_RDX),
            )
            ret(0)
        elif pc in logs:
            seen["unexpected"] += 1
            ret(0)

    uc.hook_add(unicorn.UC_HOOK_CODE, hook)
    arg_regs = [x86.UC_X86_REG_RDI, x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDX]

    def call(name: str, params: list[int]) -> int:
        for reg_id, value in zip(arg_regs, params):
            uc.reg_write(reg_id, value)
        uc.reg_write(x86.UC_X86_REG_RSP, STACK + 0xFFE8)
        uc.reg_write(x86.UC_X86_REG_RBP, STACK + 0x8000)
        uc.mem_write(STACK + 0xFFE8, struct.pack("<Q", STOP))
        uc.emu_start(address(name), STOP, count=100000)
        require(uc.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{name} did not reach STOP")
        return uc.reg_read(x86.UC_X86_REG_RAX) & 0xFFFFFFFF

    device = DATA + 0x10000
    gpu_res = DATA + 0x11000
    gpu = DATA + 0x20000
    dma = DATA + 0x30000
    chip = DATA + 0x31000
    runtime = DATA + 0x32000
    params = DATA + 0x33000

    rows = []
    for index in CHIP_INDICES:
        uc.mem_write(DATA, bytes(0x40000))
        uc.mem_write(chip + 0x10, struct.pack("<H", index))
        call(INIT, [dma, chip, runtime])
        flags = bytes(uc.mem_read(dma + 0x128, 8))
        uc.mem_write(device + 0x128, struct.pack("<Q", gpu_res))
        uc.mem_write(gpu_res + 0xE0, struct.pack("<Q", gpu))
        uc.mem_write(gpu + 0x1FB0, struct.pack("<Q", dma))
        uc.mem_write(params, struct.pack("<I", 8) + b"\xaa" * 8)
        before = seen["memset"]
        status = call(HANDLER, [device, params])
        require(seen["memset"] == before + 1, f"chip {index:#x}: the caps table was not cleared once")
        rows.append((index, status, bytes(uc.mem_read(params + 4, 8)), flags))
    require(seen["unexpected"] == 0, "the handler took an error path")

    lines = [
        "// Generated by tools/generate_dma_caps_oracle.py; do not edit.",
        "// 580.178.04 `_nv005860rm` (OBJDMA property initializer) then `_nv022162rm`",
        "// (`0x0080180d` DMA_GET_CAPS, capsTblSize 8), per chip index, under Unicorn.",
        "// (chip index, status, capsTbl, OBJDMA bytes +0x128..+0x12f after the initializer)",
        "const DMA_CAPS_VECTORS: &[(u32, u32, [u8; 8], [u8; 8])] = &[",
    ]
    for index, status, caps, flags in rows:
        caps_s = ", ".join(f"0x{b:02x}" for b in caps)
        flags_s = ", ".join(f"0x{b:02x}" for b in flags)
        lines.append(f"    (0x{index:02x}, 0x{status:x}, [{caps_s}], [{flags_s}]),")
    lines.append("];")
    write_or_check_text(OUTPUT, "\n".join(lines) + "\n", args.check, "DMA caps vectors")
    print(len(rows), "chip indices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
