#!/usr/bin/env python3
"""Device BIF_GET_PCIE_POWER_CONTROL_MASK (0x00800106), from the original 580.178.04 instructions.

For each registry scenario the tool runs, under Unicorn and in isolated RAM:

1. ``_nv017792rm``, the OBJBIF StateInitLocked body, on a zeroed 0x12d8-byte OBJBIF (the objCreate
   body ``_nv006622rm`` clears the object with ``_nv052705rm`` before construction). It looks up
   the ``PCIEPowerControl`` key under three names and from up to four sources, then the SBIOS key
   ``RMSbiosEnableASPMDT``, and records the result at OBJBIF+0xbc8/+0xbcc/+0xbd0.
2. ``_nv022143rm``, the ``NV0080_CTRL_CMD_BIF_GET_PCIE_POWER_CONTROL_MASK`` handler, on a Device
   whose GPU holds that OBJBIF at GPU+0x1e88, with a 0xaa-filled 12-byte parameter block.

Scripted, not run: the registry sources that can return a value (``_nv049786rm``, ``_nv012135rm``,
``_nv046529rm``; their answer is the scenario), the OBJBIF/GPU HAL slots the body calls (+0x1c8,
+0x5e8, +0x780 of OBJBIF and +0x3c0 of the GPU: OK / false), the log calls, ``_nv000247rm``, and
the OS ``os_mem_copy``/``os_mem_set`` primitives. The string helpers that build the key names and
the two Linux registry sources ``_nv049668rm``/``_nv049690rm`` (both a fixed ``0x56``) run as they
are. The output is ``src/nvidia/src/rmapi/pcie_power_control_vectors.rs``.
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
INIT = "_nv017792rm"
HANDLER = "_nv022143rm"
# Run as they are: the two functions under test, the string helpers that build the key names, and
# the two registry sources that are fixed stubs in the Linux build.
NATIVE = [
    INIT,
    HANDLER,
    "_nv046885rm",
    "_nv046886rm",
    "_nv052695rm",
    "_nv052705rm",
    "_nv049668rm",
    "_nv049690rm",
]
# Registry sources that can find a value: the scenario decides their answer.
SOURCE_OS = "_nv049786rm"
SOURCE_4 = "_nv012135rm"
SOURCE_SBIOS = "_nv046529rm"
OBJBIF_SIZE = 0x12D8
OUTPUT = ROOT / "src/nvidia/src/rmapi/pcie_power_control_vectors.rs"
# The value a found PCIEPowerControl key holds in these scenarios (ENABLE | ASPM_ENABLE = L1), and
# the RMSbiosEnableASPMDT byte (L1).
KEY_VALUE = 0x21
SBIOS_BYTE = 0x02
# PCI IDs the key names are built from: chipset at OBJCL+0xa8..+0xae, GPU at GPU+0xcec/+0xcf4.
CHIPSET_IDS = (0x8086, 0x0C01, 0x8086, 0x2010)
GPU_CEC = 0x138010DE
GPU_CF4 = 0x362D1462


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
    spans = [(syms[n]["st_value"], syms[n]["st_size"]) for n in NATIVE]

    # Undefined (OS-layer) symbols the native functions reach get a stub address each.
    undefined: dict[str, int] = {}
    for off, sym_idx, r_type, addend in parsed["iter_relocations"](".rela.text"):
        if not any(a <= off < a + size for a, size in spans):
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
    require(
        set(undefined) == {"__x86_indirect_thunk_rax", "os_mem_copy", "os_mem_set"},
        f"unexpected undefined symbols {sorted(undefined)}",
    )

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

    def cstr(ptr: int) -> str:
        raw = bytes(uc.mem_read(ptr, 0x80))
        return raw[: raw.index(0)].decode("ascii")

    # Indirect HAL slots the body calls: OBJBIF +0x1c8, +0x5e8, +0x780 return OK (0) and the
    # GPU predicate at +0x3c0 returns false (0).
    slot_stubs = {STUBS + 0x800 + 0x10 * i: name for i, name in enumerate(
        ("OBJBIF+0x1c8", "OBJBIF+0x5e8", "OBJBIF+0x780", "GPU+0x3c0")
    )}
    stub_by_name = {v: k for k, v in slot_stubs.items()}
    scripted_ok = {address(n) for n in ("_nv000247rm",)}
    logs = {address(n) for n in ("_nv047869rm", "_nv047867rm")}
    sources = {address(SOURCE_OS): "os", address(SOURCE_4): "source4", address(SOURCE_SBIOS): "sbios"}
    fixed = {address("_nv049668rm"): "source1", address("_nv049690rm"): "source3"}
    native_ranges = [(TEXT + a, TEXT + a + size) for a, size in spans]
    state: dict = {}

    def hook(emu, pc, _size, _user):
        if pc == undefined["__x86_indirect_thunk_rax"]:
            emu.reg_write(x86.UC_X86_REG_RIP, reg(x86.UC_X86_REG_RAX))
        elif pc == undefined["os_mem_copy"]:
            dst, src, n = (reg(x86.UC_X86_REG_RDI), reg(x86.UC_X86_REG_RSI), reg(x86.UC_X86_REG_RDX))
            emu.mem_write(dst, bytes(emu.mem_read(src, n)))
            ret(dst)
        elif pc == undefined["os_mem_set"]:
            dst, c, n = (reg(x86.UC_X86_REG_RDI), reg(x86.UC_X86_REG_RSI), reg(x86.UC_X86_REG_RDX))
            emu.mem_write(dst, bytes([c & 0xFF]) * n)
            ret(dst)
        elif pc in slot_stubs:
            state["slots"].append(slot_stubs[pc])
            ret(0)
        elif pc in scripted_ok or pc in logs:
            ret(0)
        elif pc in fixed:
            # Native fixed stubs: (gpu, key, out) for source 1, (key, type, out, len) for source 3.
            key_reg = x86.UC_X86_REG_RSI if fixed[pc] == "source1" else x86.UC_X86_REG_RDI
            state["queries"].append((fixed[pc], cstr(reg(key_reg))))
        elif pc in sources:
            source = sources[pc]
            key = cstr(reg(x86.UC_X86_REG_RSI))
            state["queries"].append((source, key))
            found = state["found"]
            if found is not None and found == (source, key):
                out = reg(x86.UC_X86_REG_RDX)
                if source == "sbios":
                    emu.mem_write(out, bytes([SBIOS_BYTE]))
                else:
                    emu.mem_write(out, struct.pack("<I", KEY_VALUE))
                ret(0)
            else:
                ret(0x56)
        elif TEXT <= pc < TEXT + len(text) and not any(a <= pc < b for a, b in native_ranges):
            raise SystemExit(f"unexpected call into .text+{pc - TEXT:#x}")
        elif STUBS <= pc < STUBS + 0x1000:
            raise SystemExit(f"unexpected stub {pc:#x}")

    uc.hook_add(unicorn.UC_HOOK_CODE, hook)
    arg_regs = [x86.UC_X86_REG_RDI, x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDX]

    def call(name: str, params: list[int]) -> int:
        for reg_id, value in zip(arg_regs, params):
            uc.reg_write(reg_id, value)
        uc.reg_write(x86.UC_X86_REG_RSP, STACK + 0xFFE8)
        uc.reg_write(x86.UC_X86_REG_RBP, STACK + 0x8000)
        uc.mem_write(STACK + 0xFFE8, struct.pack("<Q", STOP))
        uc.emu_start(address(name), STOP, count=200000)
        require(uc.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{name} did not reach STOP")
        return uc.reg_read(x86.UC_X86_REG_RAX) & 0xFFFFFFFF

    device = DATA + 0x10000
    gpu_res = DATA + 0x11000
    gpu = DATA + 0x20000
    bif = DATA + 0x30000
    kbif = DATA + 0x40000
    sysobj = DATA + 0x50000
    cl = DATA + 0x51000
    params = DATA + 0x60000

    # The three key names, then the sources in the order the body tries them.
    key_forms = None
    scenarios: list[tuple[str, tuple[str, str] | None]] = [("none", None)]

    def run(found: tuple[str, str] | None) -> tuple[int, int, bytes, list]:
        uc.mem_write(DATA, bytes(0x70000))
        uc.mem_write(BSS, bytes(0x10000))
        state.update(found=found, queries=[], slots=[])
        uc.mem_write(BSS + syms["_nv029075rm"]["st_value"], struct.pack("<Q", sysobj))
        uc.mem_write(sysobj + 0x208, struct.pack("<Q", cl))
        uc.mem_write(cl + 0xA8, struct.pack("<4H", *CHIPSET_IDS))
        uc.mem_write(gpu + 0xCEC, struct.pack("<I", GPU_CEC))
        uc.mem_write(gpu + 0xCF4, struct.pack("<I", GPU_CF4))
        uc.mem_write(gpu + 0x1E90, struct.pack("<Q", kbif))
        uc.mem_write(gpu + 0x3C0, struct.pack("<Q", stub_by_name["GPU+0x3c0"]))
        for slot in (0x1C8, 0x5E8, 0x780):
            uc.mem_write(bif + slot, struct.pack("<Q", stub_by_name[f"OBJBIF+{slot:#x}"]))
        init_status = call(INIT, [gpu, bif])
        uc.mem_write(device + 0x128, struct.pack("<Q", gpu_res))
        uc.mem_write(gpu_res + 0xE0, struct.pack("<Q", gpu))
        uc.mem_write(gpu + 0x1E88, struct.pack("<Q", bif))
        uc.mem_write(params, b"\xaa" * 12)
        status = call(HANDLER, [device, params])
        return init_status, status, bytes(uc.mem_read(params, 12)), list(state["queries"])

    rows = []
    _, _, _, none_queries = run(None)
    key_forms = []
    for _source, key in none_queries:
        if key.startswith("PCIEPowerControl") and key not in key_forms:
            key_forms.append(key)
    require(len(key_forms) == 3, f"expected three PCIEPowerControl key names, got {key_forms}")
    for key in key_forms:
        for source in ("os", "source4"):
            scenarios.append((f"{source}:{key}", (source, key)))
    scenarios.append(("sbios:RMSbiosEnableASPMDT", ("sbios", "RMSbiosEnableASPMDT")))
    for label, found in scenarios:
        init_status, status, reply, queries = run(found)
        require(init_status == 0, f"{label}: StateInitLocked returned {init_status:#x}")
        if found is not None:
            require(queries[-1] == found or found in queries, f"{label}: the key was not queried")
        rows.append((label, status, struct.unpack("<3I", reply)))

    lines = [
        "// Generated by tools/generate_pcie_power_control_oracle.py; do not edit.",
        "// 580.178.04 `_nv017792rm` (OBJBIF StateInitLocked) on a zeroed OBJBIF, then `_nv022143rm`",
        "// (`0x00800106` BIF_GET_PCIE_POWER_CONTROL_MASK), under Unicorn, per registry scenario.",
        f"// A found PCIEPowerControl key holds {KEY_VALUE:#x}; a found RMSbiosEnableASPMDT byte is {SBIOS_BYTE:#x}.",
        "// (scenario: nothing found, or `source:key` found first; handler status;",
        "//  pciePowerControlMask, pciePowerControlIdentifiedKeyOrder, ...KeyLocation)",
        "const PCIE_POWER_CONTROL_VECTORS: &[(&str, u32, [u32; 3])] = &[",
    ]
    for label, status, (mask, order, location) in rows:
        lines.append(f'    ("{label}", 0x{status:x}, [0x{mask:08x}, {order}, {location}]),')
    lines.append("];")
    lines.append("// The registry queries of the scenario with nothing found, in order: (source, key).")
    lines.append("const PCIE_POWER_CONTROL_QUERIES: &[(&str, &str)] = &[")
    for source, key in none_queries:
        lines.append(f'    ("{source}", "{key}"),')
    lines.append("];")
    write_or_check_text(OUTPUT, "\n".join(lines) + "\n", args.check, "PCIe power control vectors")
    print(len(rows), "scenarios,", len(none_queries), "queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
