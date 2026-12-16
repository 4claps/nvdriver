#!/usr/bin/env python3
"""Original 580.178.04 voltage-map entry and chain evaluation in Unicorn; services scripted.

Executes, with relocations applied from the ELF and nothing patched:
  _nv060916rm and the mode constructors _nv060913rm/_nv060914rm/_nv060915rm/_nv060917rm
  (with _nv021608rm, _nv021652rm), the entry methods +0x18 (_nv016411rm, _nv016412rm) and
  +0x28 (_nv016414rm.._nv016417rm), _nv016671rm, _nv060918rm, _nv060919rm, _nv016578rm,
  _nv060922rm and _nv060923rm.
Scripted: the allocator _nv052687rm (bump allocator, zero-filled), the loggers _nv047869rm and
_nv046745rm (return 0), the indirect-call thunk, and the voltage-device getter at volt+0x198 (a
device object with a level list and +0x8b0 = _nv016578rm). The volt-object fields that
_nv060929rm/_nv000274rm fill at load are written by this script (speedo, its square, field 8,
header byte 4 & 7, temperature cache, mode 2 gate, entry objects), and the table bytes are
decoded into _nv060916rm arguments the way _nv000274rm does (reports/vbios-voltage-map-rea/
parser.md); neither of those two load functions is executed. _nv059099rm (thermal provider) must
not be reached: the temperature comes from the _nv060923rm cache (volt+0x6cc/+0x6d0).

Input table: src/nvidia/tests/fixtures/gm107-750ti-voltage-map.bin (the EVGA GTX 750 Ti table,
BIT 'P' dword 8 of the ROM image with SHA-256 6c9672475620452426d2bc538cc5a05cec39eb0e52b5e28bc0a7dd87d9ee1733).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fifo_oracle_elf import (
    ROOT,
    discover_rm_object,
    link_selected_text,
    parse_elf64_rm_object,
    require,
    require_unicorn,
    write_or_check_text,
)

TEXT = 0x10000000
RO = 0x18000000
HEAP = 0x40000000
STACK = 0x70000000
FRAME = 0x72000000
STUB = 0x74000000
STOP = 0x76000000

VECTORS = ROOT / "src/nvidia/src/gpu/vbios_voltage_map_eval_vectors.rs"
FIXTURE = ROOT / "src/nvidia/tests/fixtures/gm107-750ti-voltage-map.bin"
FIXTURE_SHA256 = "5529c7b97cab2ad03646b9527dd30db2e2071f56e006e18b0207c3ed718eba9c"

# Functions whose instructions run; every call from them lands in this list or in SCRIPTED.
EXECUTED = [
    "_nv060916rm",
    "_nv060913rm",
    "_nv060914rm",
    "_nv060915rm",
    "_nv060917rm",
    "_nv021608rm",
    "_nv021652rm",
    "_nv016411rm",
    "_nv016412rm",
    "_nv016414rm",
    "_nv016415rm",
    "_nv016416rm",
    "_nv016417rm",
    "_nv016671rm",
    "_nv060918rm",
    "_nv060919rm",
    "_nv016578rm",
    "_nv060922rm",
    "_nv060923rm",
]
LOGGERS = ("_nv047869rm", "_nv046745rm")
ALLOCATOR = "_nv052687rm"
FORBIDDEN = ("_nv059099rm",)

# The board's PWM voltage device: 97 levels of 6,250 uV from 600,000 uV (_nv000251rm on this ROM).
LEVELS_750TI = [600000 + k * 600000 // 96 for k in range(97)]
ROM_POINTS = [(1609, 30), (1609, 25), (1500, 30), (1700, 60), (1609, -10)]

SYNTH_LEVELS = [100000, 200000, 300000]
SYNTH_SPEEDOS = (1, 1609, 4095)
SYNTH_TEMPERATURES = (-40.5, 0, 27.25, 127)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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


def s22(v: int) -> int:
    """The 22-bit signed limit, as _nv000274rm extends it."""
    v &= 0x3FFFFF
    return v - (1 << 22) if v & 0x200000 else v


def i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def table_entries(table: bytes) -> tuple[bytes, list[dict]]:
    header_size, entry_size, count = table[1], table[2], table[3]
    entries = []
    for i in range(count):
        e = header_size + i * entry_size
        dw = [struct.unpack_from("<I", table, e + 2 + 4 * k)[0] for k in range(8)]
        entries.append(dict(mode=table[e] & 0x1F, link=table[e + 1], dw=dw))
    return table[:header_size], entries


def synth_entry(mode: int, link: int, mn: int, mx: int, coeffs: list[int]) -> dict:
    dw = [mn & 0x3FFFFF, mx & 0x3FFFFF] + [c & 0xFFFFFFFF for c in coeffs]
    return dict(mode=mode, link=link, dw=dw + [0] * (8 - len(dw)))


SYNTH = [
    synth_entry(0, 0xFF, -100000, 2000000, [-1234567, 3, -7]),
    synth_entry(2, 0xFF, 0, 100000, [500000, 0, 0]),
    synth_entry(3, 0xFF, 600000, 1500001, [0x2000]),
    synth_entry(0, 4, -2000000, 0, [-15000000, 0, 0]),
    synth_entry(1, 0xFF, -1000000, 1000000, [-5000000, 7, -90, 11, 3, -2]),
    synth_entry(0, 0xFF, 500000, 400000, [0, 0, 0]),
    synth_entry(3, 0xFF, -2000000, 2000000, [0x0304]),
    synth_entry(1, 0xFF, 0, 2000000, [-3, 1 << 20, 1 << 12, -(1 << 11), 5, 1 << 9]),
    synth_entry(0, 0xFF, 0, 2000000, [123456789, -98765, 4321]),
    # (c2*S*S + 5000) is a multiple of 10000 at S = 1.
    synth_entry(0, 0xFF, -2000000, 2000000, [4, 0, 5000]),
    # The 2^-24 V fraction leaves remainder 2147 of 4295 (2072 * 256 = 530432).
    synth_entry(1, 0xFF, -2000000, 2000000, [2072, 0, 0, 0, 0, 0]),
]


class Oracle:
    def __init__(self, rm_object: Path):
        unicorn, x86 = require_unicorn()
        self.x86 = x86
        parsed = parse_elf64_rm_object(rm_object)
        self.digest = parsed["digest"]
        syms = parsed["defined"]
        text, ro, external = link_selected_text(
            parsed, EXECUTED, text_base=TEXT, ro_base=RO, stub_base=STUB
        )
        require(
            set(external) == {"__x86_indirect_thunk_rax"},
            f"unexpected external calls {sorted(external)}",
        )
        self.fn = {n: TEXT + syms[n]["st_value"] for n in EXECUTED}
        self.thunk = external["__x86_indirect_thunk_rax"]
        self.getter = STUB + 0x10
        hooks = {self.thunk: "thunk", self.getter: "device"}
        self.loggers = {TEXT + syms[n]["st_value"]: n for n in LOGGERS}
        for address in self.loggers:
            hooks[address] = "log"
        hooks[TEXT + syms[ALLOCATOR]["st_value"]] = "alloc"
        for n in FORBIDDEN:
            hooks[TEXT + syms[n]["st_value"]] = n
        self.hooks = hooks
        self.indirect = set(self.fn.values()) | {self.getter}
        self.logs: set[str] = set()

        uc = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
        for base, size in (
            (TEXT, len(text)),
            (RO, len(ro)),
            (HEAP, 0x400000),
            (STACK, 0x10000),
            (FRAME, 0x10000),
            (STUB, 0x1000),
            (STOP, 0x1000),
        ):
            uc.mem_map(base, (size + 0xFFF) & ~0xFFF)
        uc.mem_write(TEXT, bytes(text))
        uc.mem_write(RO, ro)
        for address in hooks:
            uc.hook_add(unicorn.UC_HOOK_CODE, self._hook, begin=address, end=address)
        self.uc = uc
        self.heap = HEAP + 0x1000
        self.device = 0

    def _ret(self, value: int) -> None:
        x86 = self.x86
        rsp = self.uc.reg_read(x86.UC_X86_REG_RSP)
        self.uc.reg_write(x86.UC_X86_REG_RAX, value)
        self.uc.reg_write(x86.UC_X86_REG_RSP, rsp + 8)
        self.uc.reg_write(x86.UC_X86_REG_RIP, self.r64(rsp))

    def _hook(self, uc, address, _size, _user) -> None:
        x86 = self.x86
        kind = self.hooks[address]
        if kind == "thunk":
            target = uc.reg_read(x86.UC_X86_REG_RAX)
            require(target in self.indirect, f"indirect call to {target:#x}")
            uc.reg_write(x86.UC_X86_REG_RIP, target)
        elif kind == "device":
            self._ret(self.device)
        elif kind == "alloc":
            self._ret(self.alloc(uc.reg_read(x86.UC_X86_REG_RDI)))
        elif kind == "log":
            self.logs.add(self.loggers[address])
            self._ret(0)
        else:
            raise RuntimeError(f"{kind} reached")

    def alloc(self, size: int) -> int:
        address = self.heap
        self.heap += (size + 0x3F) & ~0xF
        require(self.heap < HEAP + 0x400000, "heap exhausted")
        self.uc.mem_write(address, bytes(size))
        return address

    def w8(self, a: int, v: int) -> None:
        self.uc.mem_write(a, struct.pack("<B", v & 0xFF))

    def w16(self, a: int, v: int) -> None:
        self.uc.mem_write(a, struct.pack("<H", v & 0xFFFF))

    def w32(self, a: int, v: int) -> None:
        self.uc.mem_write(a, struct.pack("<I", v & 0xFFFFFFFF))

    def w64(self, a: int, v: int) -> None:
        self.uc.mem_write(a, struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF))

    def r32(self, a: int) -> int:
        return struct.unpack("<I", self.uc.mem_read(a, 4))[0]

    def r64(self, a: int) -> int:
        return struct.unpack("<Q", self.uc.mem_read(a, 8))[0]

    def call(self, fn: int, args: list[int], stack: tuple[int, ...] = ()) -> int:
        x86 = self.x86
        regs = [
            x86.UC_X86_REG_RDI,
            x86.UC_X86_REG_RSI,
            x86.UC_X86_REG_RDX,
            x86.UC_X86_REG_RCX,
            x86.UC_X86_REG_R8,
            x86.UC_X86_REG_R9,
        ]
        for reg, value in zip(regs, args):
            self.uc.reg_write(reg, value & 0xFFFFFFFFFFFFFFFF)
        sp = STACK + 0x8000
        for value in reversed(stack):
            sp -= 8
            self.w64(sp, value)
        sp -= 8
        self.w64(sp, STOP)
        self.uc.reg_write(x86.UC_X86_REG_RSP, sp)
        self.uc.reg_write(x86.UC_X86_REG_RBP, FRAME + 0x8000)
        self.uc.emu_start(fn, STOP, count=2_000_000)
        require(self.uc.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{fn:#x} did not return")
        return self.uc.reg_read(x86.UC_X86_REG_RAX)

    def build(
        self,
        entries: list[dict],
        speedo: int,
        fuse_version: int,
        header_version: int,
        temperature: int,
        mode2_gate: bool | None,
        levels: list[int],
    ) -> tuple[int, int]:
        """A volt object as _nv060929rm leaves it, with entries made by the stock factory."""
        gpu = self.alloc(0x3000)
        volt = self.alloc(0x1000)
        self.w8(volt + 0x14A, 1)
        self.w8(volt + 0x14C, 1)
        self.w32(volt + 0x6B0, speedo)
        square = (speedo * speedo) & 0xFFFFFFFF
        self.w32(volt + 0x6B4, (square >> 12) + ((square >> 11) & 1))
        self.w32(volt + 0x6B8, fuse_version)
        self.w32(volt + 0x6BC, header_version)
        self.w8(volt + 0x6C8, 0)
        self.w8(volt + 0x6CA, 0 if mode2_gate is None else 1)
        self.w8(volt + 0x6CB, 1 if mode2_gate else 0)
        self.w8(volt + 0x6CC, 1)
        self.w32(volt + 0x6D0, temperature)
        self.w8(volt + 0x6C2, len(entries))
        self.w64(volt + 0x198, self.getter)
        self.device = self.alloc(0x1000)
        self.w32(self.device + 0x60, len(levels))
        self.w64(self.device + 0x8B0, self.fn["_nv016578rm"])
        for k, uv in enumerate(levels):
            record = self.alloc(16)
            self.w32(record, uv)
            self.w64(self.device + 0x68 + 8 * k, record)
        for i, entry in enumerate(entries):
            block = self.alloc(0x68)
            mode, dw = entry["mode"], entry["dw"]
            # _nv000274rm 0x2a8cbe..0x2a8cf4, 0x2a8f84, 0x2a8fa3..0x2a8fbd.
            if mode in (0, 2):
                for k in range(3):
                    self.w64(block + 0x48 + 8 * k, i32(dw[2 + k]))
            elif mode == 1:
                for k in range(6):
                    self.w32(block + 0x5C - 4 * k, dw[2 + k])
            elif mode == 3:
                self.w16(block + 0x48, dw[2])
            obj = self.call(
                self.fn["_nv060916rm"],
                [gpu, volt, mode, entry["link"], s22(dw[0]), s22(dw[1])],
                (block,),
            )
            require(obj != 0, f"factory failed for entry {i}")
            self.w64(volt + 0x6E0 + 8 * i, obj)
            status = self.call(self.r64(obj + 0x18), [gpu, volt, obj])
            require(status & 0xFFFFFFFF == 0, f"precompute failed for entry {i}")
        return gpu, volt

    def entry(self, gpu: int, volt: int, index: int, select: int) -> int:
        obj = self.r64(volt + 0x6E0 + 8 * index)
        return i32(self.call(self.fn["_nv016671rm"], [gpu, volt, obj, select]))

    def chain(self, gpu: int, volt: int, index: int, select: int, bound: int, rounded: bool) -> int:
        """_nv060919rm with an unsigned output; with no device levels the value stays unrounded."""
        out = self.alloc(8)
        count = self.r32(self.device + 0x60)
        if not rounded:
            self.w32(self.device + 0x60, 0)
        self.call(self.fn["_nv060919rm"], [gpu, volt, index, bound, 1, select], (out,))
        self.w32(self.device + 0x60, count)
        return self.r32(out + 4)


def arr(values) -> str:
    return "[" + ", ".join(str(v) for v in values) + "]"


def render(digest: str, rom_cases, midpoint, synth_cases) -> str:
    n = len(SYNTH)
    lines = [
        "// Generated by tools/generate_vbios_voltage_map_oracle.py; do not edit.",
        "// Outputs of the original 580.178.04 instructions run in Unicorn (_nv060916rm and the mode",
        "// constructors, entry methods +0x18/+0x28, _nv016671rm, _nv060919rm, _nv016578rm); allocator,",
        "// loggers, indirect-call thunk and voltage-device getter scripted; no hardware access.",
        f"// nv-kernel.o_binary SHA-256 {digest}.",
        "// Table: src/nvidia/tests/fixtures/gm107-750ti-voltage-map.bin, SHA-256",
        f"// {FIXTURE_SHA256}.",
        "",
        "/// Original outputs for every entry of the GTX 750 Ti map at one speedo, temperature and selector.",
        "struct RomCase {",
        "    speedo: u32,",
        "    /// Signed 8.8 degrees Celsius.",
        "    temperature: i32,",
        "    select: u8,",
        "    /// `_nv016671rm`.",
        "    entry: [i32; 90],",
        "    /// `_nv060919rm`, unsigned output, device with no levels (value left unrounded).",
        "    chain: [u32; 90],",
        "    /// `_nv060919rm`, unsigned output, bounded, device levels `600000 + 6250 * duty`, duty 0..=96.",
        "    rounded: [u32; 90],",
        "}",
        "",
        "const ROM_CASES: &[RomCase] = &[",
    ]
    for c in rom_cases:
        lines.append(
            f"    RomCase {{ speedo: {c['S']}, temperature: {c['T']}, select: {c['sel']}, "
            f"entry: {arr(c['entry'])}, chain: {arr(c['chain'])}, rounded: {arr(c['rounded'])} }},"
        )
    lines += [
        "];",
        "",
        "/// `_nv016671rm` at speedo 1609 when the fuse version (0) differs from header byte 4 (1).",
        f"const ROM_MIDPOINT: [i32; 90] = {arr(midpoint)};",
        "",
        "/// Synthetic entries: (mode, link, dwords 0..=7 as stored in the table).",
        "const SYNTH_ENTRIES: &[(u8, u8, [u32; 8])] = &[",
    ]
    for e in SYNTH:
        lines.append(f"    ({e['mode']}, {e['link']}, {arr(e['dw'])}),")
    lines += [
        "];",
        f"const SYNTH_LEVELS: [u32; {len(SYNTH_LEVELS)}] = {arr(SYNTH_LEVELS)};",
        "",
        "struct SynthCase {",
        "    speedo: u32,",
        "    temperature: i32,",
        "    /// Mode 2 gate: `volt+0x6ca` set and `volt+0x6cb` = value; `None` = `+0x6ca` clear.",
        "    gate: Option<bool>,",
        "    select: u8,",
        f"    entry: [i32; {n}],",
        f"    chain: [u32; {n}],",
        f"    bounded: [u32; {n}],",
        f"    unbounded: [u32; {n}],",
        "}",
        "",
        "const SYNTH_CASES: &[SynthCase] = &[",
    ]
    for c in synth_cases:
        gate = "None" if c["gate"] is None else f"Some({str(c['gate']).lower()})"
        lines.append(
            f"    SynthCase {{ speedo: {c['S']}, temperature: {c['T']}, gate: {gate}, "
            f"select: {c['sel']}, entry: {arr(c['entry'])}, chain: {arr(c['chain'])}, "
            f"bounded: {arr(c['bounded'])}, unbounded: {arr(c['unbounded'])} }},"
        )
    lines.append("];")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    table = FIXTURE.read_bytes()
    require(
        hashlib.sha256(table).hexdigest() == FIXTURE_SHA256,
        f"fixture SHA-256 mismatch: {FIXTURE}",
    )
    header, entries = table_entries(table)
    oracle = Oracle(discover_rm_object(options.rm_object))

    rom_cases = []
    for speedo, celsius in ROM_POINTS:
        t = celsius * 256
        gpu, volt = oracle.build(entries, speedo, 1, header[4] & 7, t, None, LEVELS_750TI)
        for sel in (0, 1, 2):
            rom_cases.append(
                dict(
                    S=speedo,
                    T=t,
                    sel=sel,
                    entry=[oracle.entry(gpu, volt, i, sel) for i in range(len(entries))],
                    chain=[oracle.chain(gpu, volt, i, sel, 1, False) for i in range(len(entries))],
                    rounded=[oracle.chain(gpu, volt, i, sel, 1, True) for i in range(len(entries))],
                )
            )
    # Fuse version 0 differs from header byte 4 & 7 and the header sets no speedo.
    gpu, volt = oracle.build(entries, 1609, 0, header[4] & 7, 30 * 256, None, LEVELS_750TI)
    midpoint = [oracle.entry(gpu, volt, i, 0) for i in range(len(entries))]

    synth_cases = []
    for speedo in SYNTH_SPEEDOS:
        for celsius in SYNTH_TEMPERATURES:
            t = int(celsius * 256)
            for gate in (None, False, True):
                gpu, volt = oracle.build(SYNTH, speedo, 1, 1, t, gate, SYNTH_LEVELS)
                for sel in (0, 1, 2):
                    indices = range(len(SYNTH))
                    synth_cases.append(
                        dict(
                            S=speedo,
                            T=t,
                            gate=gate,
                            sel=sel,
                            entry=[oracle.entry(gpu, volt, i, sel) for i in indices],
                            chain=[oracle.chain(gpu, volt, i, sel, 1, False) for i in indices],
                            bounded=[oracle.chain(gpu, volt, i, sel, 1, True) for i in indices],
                            unbounded=[oracle.chain(gpu, volt, i, sel, 0, True) for i in indices],
                        )
                    )

    text = render(oracle.digest, rom_cases, midpoint, synth_cases)
    write_or_check_text(VECTORS, text, options.check, "voltage-map evaluation vectors")
    print(
        f"{len(rom_cases)} ROM cases, {len(synth_cases)} synthetic cases; "
        f"loggers reached: {sorted(oracle.logs) or 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
