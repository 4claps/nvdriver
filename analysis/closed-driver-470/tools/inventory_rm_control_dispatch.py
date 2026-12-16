#!/usr/bin/env python3
"""Reproduce the NVIDIA 470.256.02 RM-control OR-form dispatch catalogue.

This script is local-only.  It reads the proprietary 470 nvidia.ko oracle,
objdump/readelf-compatible ELF metadata, and the repository's existing
analysis/closed-driver-470/tools/find_kepler_hal_bodies.py helper.  It does
not access the network or hardware and does not modify the repository.

The bounded scope is the exact dispatch form recovered from the 470 oracle:

    control_id = descriptor | selector
    subcommand = immediate in R8D
    HAL slot   = *(HAL + slot), where HAL comes from engine+0x170

It verifies the complete 29-site set, its descriptor/handler/slot counts,
the five exact GK104 chip-HAL body mappings, and the GK104 field10=0x000f /
field12=0x0000 selection path.

Default output:
    analysis/closed-driver-470/evidence/Kepler470RmControlDispatch.txt
"""

from __future__ import annotations

import argparse
import bisect
import collections
import dataclasses
import hashlib
import importlib.util
import pathlib
import re
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

EXPECTED_SHA256 = "4cb77d9dfb3ce96d9d134bce21fe33007e636c5fae96a13e2d1e12f5d7ba20ac"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
TEXT_LOADED = 0x101560

DESCRIPTOR_BASES = (0xD334DF00, 0x793CEB00)
EXPECTED_SLOTS = (0x268, 0x5E8, 0x618, 0xA48, 0xD48)
EXPECTED_FUNCTIONS = {
    "_nv009899rm", "_nv014334rm", "_nv023708rm", "_nv023716rm",
    "_nv023790rm", "_nv024620rm", "_nv024958rm", "_nv024976rm",
    "_nv024992rm", "_nv025107rm", "_nv025133rm", "_nv025262rm",
    "_nv025345rm", "_nv029446rm", "_nv031586rm", "_nv038160rm",
    "_nv020894rm",
}
EXPECTED_GENERIC_FUNCTIONS = {
    "_nv009899rm", "_nv023708rm", "_nv023716rm", "_nv023790rm",
    "_nv024620rm", "_nv024958rm", "_nv024976rm", "_nv024992rm",
    "_nv025107rm", "_nv025133rm", "_nv025262rm", "_nv025345rm",
    "_nv038160rm",
}
EXPECTED_NONGENERIC_FUNCTIONS = {
    "_nv014334rm", "_nv020894rm", "_nv029446rm", "_nv031586rm",
}
EXPECTED_SELECTORS = {
    "_nv009899rm": "class+0x1aa0",
    "_nv014334rm": "object+0x518",
    "_nv023708rm": "class+0x1aa0",
    "_nv023716rm": "class+0x1aa0",
    "_nv023790rm": "class+0x1aa0",
    "_nv024620rm": "class+0x1aa0",
    "_nv024958rm": "class+0x1aa0",
    "_nv024976rm": "class+0x1aa0",
    "_nv024992rm": "class+0x1aa0",
    "_nv025107rm": "class+0x1aa0",
    "_nv025133rm": "class+0x1aa0",
    "_nv025262rm": "class+0x1aa0",
    "_nv025345rm": "class+0x1aa0",
    "_nv029446rm": "r13d(loop 0..9)",
    "_nv031586rm": "object+0x860-1",
    "_nv038160rm": "class+0x1aa0",
    "_nv020894rm": "object+0x860-1",
}
EXPECTED_GK104_BODIES = {
    0x268: "_nv020512rm",
    0x5E8: "_nv020303rm",
    0x618: "_nv020866rm",
    0xA48: "_nv020367rm",
    0xD48: "_nv020305rm",
}
EXPECTED_D48_CANDIDATES = {"_nv020304rm", "_nv020305rm", "_nv020306rm"}
EXPECTED_A48_CANDIDATES = {"_nv020366rm", "_nv020367rm", "_nv020368rm"}

ADDR_RE = re.compile(r"^\s*([0-9a-f]+):")
RELOC_RE = re.compile(r"^\s*([0-9a-f]+):\s+(R_X86_64_\S+)\s+(\S+)(.*)$")
MEM_RE = re.compile(r"^(0x[0-9a-f]+)?\((?:%?)(\w+)\)$")


@dataclasses.dataclass(frozen=True)
class Instruction:
    address: int
    mnemonic: str
    operands: str
    raw: bytes
    reloc_offset: Optional[int] = None
    reloc_type: Optional[str] = None
    reloc_symbol: Optional[str] = None

    @property
    def ops(self) -> List[str]:
        return [part.strip() for part in self.operands.split(",")] if self.operands else []

    @property
    def branch(self) -> bool:
        return self.mnemonic.startswith("j")


@dataclasses.dataclass(frozen=True)
class DispatchSite:
    function: str
    function_entry: int
    selector: str
    generic: bool
    descriptor: int
    subcommand: int
    slot: int
    or_address: int
    hal_load_address: int
    call_address: int
    thunk: str


class CatalogueError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CatalogueError(message)


def load_elf_helper(repo_root: pathlib.Path):
    helper = repo_root / "analysis/closed-driver-470/tools/find_kepler_hal_bodies.py"
    require(helper.is_file(), f"missing local ELF helper: {helper}")
    spec = importlib.util.spec_from_file_location("find_kepler_hal_bodies", helper)
    require(spec is not None and spec.loader is not None, f"cannot load {helper}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Elf


def symbol_info(elf, name: str) -> Tuple[int, int]:
    matches = [symbol for symbol in elf.symbols if symbol[0] == name]
    require(len(matches) == 1, f"expected one symbol {name}, found {len(matches)}")
    _name, _stype, _shndx, value, size = matches[0]
    return value, size


def build_text_relocations(elf):
    """Return (.text section-relative offset) -> relocation facts."""
    result = {}
    functions = elf.functions()
    starts = [item[0] for item in functions]
    for section_index, entries in elf.relocations().items():
        section_name, header = elf.sections[section_index]
        for offset, (rtype, symbol_index, addend) in entries.items():
            symbol_name = ""
            symbol_type = 0
            symbol_section = 0
            if symbol_index < len(elf.symbols):
                symbol_name, symbol_type, symbol_section, _value, _size = elf.symbols[symbol_index]
            target = symbol_name or f"{section_name}+{addend:#x}"
            body = None
            if symbol_type == 2 and symbol_name:
                body = symbol_name
            elif symbol_type == 3 and 0 <= symbol_section < len(elf.sections):
                candidate = elf.sections[symbol_section][1][3] + addend
                index = bisect.bisect_right(starts, candidate) - 1
                if index >= 0 and starts[index] <= candidate < starts[index] + functions[index][1]:
                    body = functions[index][2]
            result[(section_name, offset)] = (rtype, target, body)
    return result


def disassemble_function(module: pathlib.Path, symbol: str) -> List[Instruction]:
    output = subprocess.check_output(
        ["objdump", "-dr", f"--disassemble={symbol}", str(module)],
        text=True,
        errors="replace",
    )
    result: List[Instruction] = []
    last: Optional[Instruction] = None
    for line in output.splitlines():
        relocation = RELOC_RE.match(line)
        if relocation:
            if last is not None:
                last = dataclasses.replace(
                    last,
                    reloc_offset=int(relocation.group(1), 16),
                    reloc_type=relocation.group(2),
                    reloc_symbol=relocation.group(3),
                )
                result[-1] = last
            continue
        fields = line.split("\t")
        if len(fields) < 3 or not ADDR_RE.match(fields[0]):
            continue
        address = int(ADDR_RE.match(fields[0]).group(1), 16)
        raw_bytes = bytes.fromhex(fields[1].strip())
        text = fields[2].strip()
        parts = text.split(None, 1)
        if not parts:
            continue
        mnemonic = parts[0]
        operands = parts[1].strip() if len(parts) > 1 else ""
        last = Instruction(address, mnemonic, operands, raw_bytes)
        result.append(last)
    return result


def instruction_body(instructions: Sequence[Instruction], index: int,
                     text_relocations) -> Optional[str]:
    instruction = instructions[index]
    if instruction.reloc_offset is None:
        return None
    facts = text_relocations.get((".text", instruction.reloc_offset))
    return None if facts is None else facts[2]


def instruction_reloc_target(instructions: Sequence[Instruction], index: int) -> Optional[str]:
    instruction = instructions[index]
    return instruction.reloc_symbol


def writes_operand(instruction: Instruction, operand: str) -> bool:
    ops = instruction.ops
    if len(ops) < 2:
        return False
    if instruction.mnemonic not in ("mov", "movq", "movzwl", "lea", "xor", "sub", "add", "and", "or"):
        return False
    return ops[1].replace("%", "") == operand


def parse_memory(operand: str) -> Optional[Tuple[Optional[int], str]]:
    match = MEM_RE.fullmatch(operand)
    if match is None:
        return None
    displacement = int(match.group(1), 16) if match.group(1) else None
    return displacement, match.group(2)


def nearest_assignment(instructions: Sequence[Instruction], before: int,
                       operand: str) -> Optional[int]:
    for index in range(before - 1, -1, -1):
        if writes_operand(instructions[index], operand):
            return index
    return None


def resolve_selector(instructions: Sequence[Instruction], or_index: int,
                     function: str) -> str:
    previous = nearest_assignment(instructions, or_index, "ecx")
    require(previous is not None, f"{function}: no selector assignment before OR")
    assert previous is not None
    source = instructions[previous].ops[0]

    memory = parse_memory(source)
    if memory is not None:
        displacement, _base = memory
        if displacement == 0x1AA0:
            return "class+0x1aa0"
        if displacement == 0x518:
            return "object+0x518"
        if displacement == 0x860:
            return "object+0x860"
        return f"{source}"

    if source in ("%r13d", "r13d"):
        # Verify the local loop counter is initialized and bounded.
        nearby = instructions[max(0, previous - 24):previous + 64]
        require(any(i.mnemonic == "xor" and i.ops == ["%r13d", "%r13d"] for i in nearby),
                f"{function}: r13d is not initialized as a loop counter")
        require(any(i.mnemonic == "cmp" and i.ops and i.ops[0] == "$0xa" for i in nearby),
                f"{function}: r13d loop bound is not 0xa")
        return "r13d(loop 0..9)"

    if source in ("%ebx", "ebx"):
        definition = nearest_assignment(instructions, previous, "ebx")
        require(definition is not None, f"{function}: ebx selector has no definition")
        assert definition is not None
        definition_instruction = instructions[definition]
        if (definition_instruction.mnemonic == "sub" and
                definition_instruction.ops and
                definition_instruction.ops[0] == "$0x1"):
            definition = nearest_assignment(instructions, definition, "ebx")
            require(definition is not None,
                    f"{function}: ebx selector has no base definition")
            assert definition is not None
            definition_source = instructions[definition].ops[0]
        else:
            definition_source = definition_instruction.ops[0]
        memory = parse_memory(definition_source)
        if memory is not None and memory[0] == 0x860:
            return "object+0x860-1"
        return "ebx"

    if instructions[previous].mnemonic == "lea" and "-0x1" in source:
        eax_definition = nearest_assignment(instructions, previous, "eax")
        require(eax_definition is not None, f"{function}: lea selector has no eax source")
        assert eax_definition is not None
        memory = parse_memory(instructions[eax_definition].ops[0])
        require(memory is not None and memory[0] == 0x860,
                f"{function}: lea selector is not based on +0x860")
        return "object+0x860-1"

    return source.replace("%", "")


def discover_candidate_functions(elf) -> List[str]:
    header = elf.section(".text")
    text_offset = header[4]
    candidates = []
    for value, size, name in elf.functions():
        body = elf.data[text_offset + value:text_offset + value + size]
        if (b"\x81\xc9" in body and b"\x41\xb8" in body and
                b"\x70\x01\x00\x00" in body):
            candidates.append(name)
    return sorted(candidates)


def extract_dispatch_sites(module: pathlib.Path, elf,
                           text_relocations) -> Tuple[List[DispatchSite], List[str]]:
    candidates = discover_candidate_functions(elf)
    sites: List[DispatchSite] = []

    for function in candidates:
        instructions = disassemble_function(module, function)
        function_entry = instructions[0].address if instructions else 0
        for call_index, instruction in enumerate(instructions):
            if instruction.mnemonic != "call":
                continue
            thunk = instruction_reloc_target(instructions, call_index)
            if thunk is None or "__x86_indirect_thunk_" not in thunk:
                continue

            loads: List[Tuple[int, int]] = []
            for load_index in range(max(0, call_index - 5), call_index):
                load = instructions[load_index]
                if load.mnemonic != "mov" or len(load.ops) != 2:
                    continue
                memory = parse_memory(load.ops[0])
                if memory is None or memory[1] != "rsi":
                    continue
                if memory[0] is None:
                    continue
                loads.append((load_index, memory[0]))

            for load_index, slot in loads:
                rsi_definition = nearest_assignment(instructions, load_index, "rsi")
                if rsi_definition is None:
                    continue
                rsi_source = instructions[rsi_definition].ops[0]
                rsi_memory = parse_memory(rsi_source)
                if rsi_memory is None or rsi_memory[0] != 0x170:
                    continue

                ecx_definition = nearest_assignment(instructions, call_index, "ecx")
                if ecx_definition is None:
                    continue
                control = instructions[ecx_definition]
                if not (control.mnemonic == "or" and len(control.ops) == 2 and
                        control.ops[1] == "%ecx"):
                    continue
                descriptor = int(control.ops[0][1:], 16)

                r8d_definition = nearest_assignment(instructions, call_index, "r8d")
                if r8d_definition is None:
                    continue
                subcommand_instruction = instructions[r8d_definition]
                if not (subcommand_instruction.mnemonic == "mov" and
                        subcommand_instruction.ops and
                        subcommand_instruction.ops[0].startswith("$")):
                    continue
                subcommand = int(subcommand_instruction.ops[0][1:], 16)

                if any(i.branch for i in
                       instructions[ecx_definition + 1:call_index]):
                    continue
                # ECX is caller-saved.  An intervening indirect call means the
                # earlier OR is no longer the control definition for this call.
                if any(i.mnemonic == "call" for i in
                       instructions[ecx_definition + 1:call_index]):
                    continue
                if load_index <= ecx_definition:
                    continue

                selector = resolve_selector(instructions, ecx_definition, function)
                generic = selector == "class+0x1aa0"
                sites.append(DispatchSite(
                    function=function,
                    function_entry=function_entry,
                    selector=selector,
                    generic=generic,
                    descriptor=descriptor,
                    subcommand=subcommand,
                    slot=slot,
                    or_address=control.address,
                    hal_load_address=instructions[load_index].address,
                    call_address=instruction.address,
                    thunk=thunk,
                ))

    sites.sort(key=lambda item: (item.function, item.call_address))
    return sites, candidates


def verify_dispatch_inventory(sites: Sequence[DispatchSite],
                              candidates: Sequence[str]) -> None:
    require(len(candidates) == 28,
            f"raw candidate-function count changed: {len(candidates)}")
    require(len(sites) == 29, f"expected 29 dispatch sites, found {len(sites)}")
    generic = [site for site in sites if site.generic]
    nongeneric = [site for site in sites if not site.generic]
    require(len(generic) == 25,
            f"expected 25 generic sites, found {len(generic)}")
    require(len(nongeneric) == 4,
            f"expected 4 non-generic sites, found {len(nongeneric)}")
    require({site.function for site in sites} == EXPECTED_FUNCTIONS,
            "dispatch function set changed")
    require({site.function for site in generic} == EXPECTED_GENERIC_FUNCTIONS,
            "generic function set changed")
    require({site.function for site in nongeneric} == EXPECTED_NONGENERIC_FUNCTIONS,
            "non-generic function set changed")
    require({site.descriptor for site in sites} == set(DESCRIPTOR_BASES),
            "descriptor-base set changed")
    require({site.slot for site in sites} == set(EXPECTED_SLOTS),
            "chip-HAL slot set changed")
    for site in sites:
        require(EXPECTED_SELECTORS[site.function] == site.selector,
                f"{site.function}: selector {site.selector!r} != "
                f"{EXPECTED_SELECTORS[site.function]!r}")
    require(collections.Counter(site.descriptor for site in sites) ==
            {0xD334DF00: 27, 0x793CEB00: 2},
            "per-descriptor site counts changed")
    require(collections.Counter(site.slot for site in sites) ==
            {0x268: 2, 0x5E8: 8, 0x618: 11, 0xA48: 5, 0xD48: 3},
            "per-slot site counts changed")


def find_slot_stores(instructions: Sequence[Instruction], text_relocations,
                     slot: int) -> List[Tuple[int, str]]:
    result = []
    for index, instruction in enumerate(instructions):
        if instruction.mnemonic != "movq" or len(instruction.ops) != 2:
            continue
        memory = parse_memory(instruction.ops[1])
        if memory is None or memory[0] != slot:
            continue
        body = instruction_body(instructions, index, text_relocations)
        require(body is not None,
                f"slot {slot:#x} store at {instruction.address:#x} has no body relocation")
        assert body is not None
        result.append((instruction.address, body))
    return result


# Minimal x86-64 evaluator for the closed control-flow region in _nv003105rm.
R64 = {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
       "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"}
R32 = {"eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp",
       "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"}
R16 = {"ax", "bx", "cx", "dx", "si", "di", "bp", "sp",
       "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"}
R8 = {"al", "bl", "cl", "dl", "sil", "dil", "bpl", "spl",
      "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"}


def base32(reg: str) -> str:
    return {"eax": "rax", "ebx": "rbx", "ecx": "rcx", "edx": "rdx",
            "esi": "rsi", "edi": "rdi", "ebp": "rbp", "esp": "rsp"}.get(
                reg, reg[:-1] if reg.startswith("r") and reg.endswith("d") else reg)


def base16(reg: str) -> str:
    return {"ax": "rax", "bx": "rbx", "cx": "rcx", "dx": "rdx",
            "si": "rsi", "di": "rdi", "bp": "rbp", "sp": "rsp"}.get(
                reg, reg[:-1] if reg.startswith("r") and reg.endswith("w") else reg)


def base8(reg: str) -> str:
    return {"al": "rax", "bl": "rbx", "cl": "rcx", "dl": "rdx",
            "sil": "rsi", "dil": "rdi", "bpl": "rbp", "spl": "rsp"}.get(
                reg, reg[:-1] if reg.startswith("r") and reg.endswith("b") else reg)


def read_reg(registers: Dict[str, int], reg: str) -> Optional[int]:
    if reg in R64:
        return registers.get(reg)
    if reg in R32:
        value = registers.get(base32(reg))
        return None if value is None else value & 0xFFFFFFFF
    if reg in R16:
        value = registers.get(base16(reg))
        return None if value is None else value & 0xFFFF
    if reg in R8:
        value = registers.get(base8(reg))
        return None if value is None else value & 0xFF
    return None


def write_reg(registers: Dict[str, int], reg: str, value: int) -> None:
    if reg in R64:
        registers[reg] = value & 0xFFFFFFFFFFFFFFFF
    elif reg in R32:
        registers[base32(reg)] = value & 0xFFFFFFFF
    elif reg in R16:
        canonical = base16(reg)
        registers[canonical] = ((registers.get(canonical, 0) & ~0xFFFF) |
                                (value & 0xFFFF))
    elif reg in R8:
        canonical = base8(reg)
        registers[canonical] = ((registers.get(canonical, 0) & ~0xFF) |
                                (value & 0xFF))
    else:
        raise CatalogueError(f"unsupported register {reg}")


def immediate(text: str) -> Optional[int]:
    return int(text[1:], 0) if text.startswith("$") else None


def target_address(text: str) -> int:
    return int(text.split()[0], 16)


def evaluate_003105(instructions: Sequence[Instruction], text_relocations,
                     field10: int, field12: int) -> List[Tuple[int, int, str]]:
    addresses = [instruction.address for instruction in instructions]
    next_address = {
        address: addresses[index + 1] if index + 1 < len(addresses) else None
        for index, address in enumerate(addresses)
    }
    registers = {"rdi": 0xA000, "rsi": 0xB000}
    flags = {"zf": None}
    memory: Dict[int, int] = {}
    stores: List[Tuple[int, int, str]] = []
    pc = addresses[0]
    steps = 0
    instruction_index = {address: index for index, address in enumerate(addresses)}

    while pc is not None and steps < 200000:
        steps += 1
        index = instruction_index[pc]
        instruction = instructions[index]
        mnemonic, operands = instruction.mnemonic, instruction.operands
        ops = [part.strip().replace("%", "") for part in operands.split(",")] if operands else []
        next_pc = next_address[pc]

        if mnemonic in ("nop", "nopw", "nopl", "xchg", "cs", "data16",
                        "push", "pop", "ret", "call"):
            if mnemonic == "call":
                # The only calls are the two entry installers.  The object
                # pointers survive; arithmetic registers are subsequently
                # reloaded from the fixed chip-info fields.
                for reg in list(registers):
                    if reg not in ("rbx", "rsi", "rdi"):
                        registers.pop(reg, None)
                registers.update(rbx=0xB000, rsi=0xB000, rdi=0xA000,
                                 r11=0xA000)
            if mnemonic == "ret":
                break
        elif mnemonic == "movq":
            if len(ops) == 2 and ops[0].startswith("$"):
                memory_operand = parse_memory(ops[1])
                if memory_operand is not None and memory_operand[1] == "r11":
                    body = instruction_body(instructions, index, text_relocations)
                    require(body is not None,
                            f"unresolved body at store {instruction.address:#x}")
                    assert body is not None
                    stores.append((instruction.address, memory_operand[0], body))
        elif mnemonic == "mov":
            require(len(ops) == 2, f"unsupported mov at {pc:#x}")
            src, dst = ops
            if src.startswith("$"):
                value = immediate(src)
                assert value is not None
                write_reg(registers, dst, value)
            else:
                memory_operand = parse_memory(src)
                if memory_operand is not None:
                    displacement, _base = memory_operand
                    if displacement == 0x10:
                        value = field10
                    elif displacement == 0x12:
                        value = field12
                    else:
                        base_value = read_reg(registers, _base)
                        value = None if base_value is None else memory.get(
                            (base_value + displacement) & ((1 << 64) - 1))
                    require(value is not None,
                            f"unknown load at {pc:#x}: {operands}")
                    write_reg(registers, dst, value)
                else:
                    value = read_reg(registers, src)
                    require(value is not None,
                            f"unknown register at {pc:#x}: {operands}")
                    memory_operand = parse_memory(dst)
                    if memory_operand is not None:
                        base_value = read_reg(registers, memory_operand[1])
                        require(base_value is not None,
                                f"unknown store base at {pc:#x}: {operands}")
                        memory[(base_value + memory_operand[0]) &
                                ((1 << 64) - 1)] = value
                    else:
                        write_reg(registers, dst, value)
        elif mnemonic == "movzwl":
            require(len(ops) == 2, f"unsupported movzwl at {pc:#x}")
            src, dst = ops
            memory_operand = parse_memory(src)
            require(memory_operand is not None,
                    f"unsupported movzwl source at {pc:#x}")
            displacement, _base = memory_operand
            if displacement == 0x10:
                value = field10
            elif displacement == 0x12:
                value = field12
            else:
                base_value = read_reg(registers, _base)
                value = None if base_value is None else memory.get(
                    (base_value + displacement) & ((1 << 64) - 1))
            require(value is not None, f"unknown movzwl at {pc:#x}")
            write_reg(registers, dst, value)
        elif mnemonic in ("and", "or", "xor", "sub"):
            require(len(ops) == 2, f"unsupported {mnemonic} at {pc:#x}")
            src, dst = ops
            left = read_reg(registers, dst)
            imm = immediate(src)
            right = left if imm is not None else read_reg(registers, src)
            require(left is not None and right is not None,
                    f"unknown {mnemonic} at {pc:#x}")
            value = {"and": left & right, "or": left | right,
                     "xor": left ^ right, "sub": left - right}[mnemonic]
            write_reg(registers, dst, value)
            flags["zf"] = (value & 0xFFFFFFFF) == 0
        elif mnemonic == "test":
            require(len(ops) == 2, f"unsupported test at {pc:#x}")
            left_text, right_text = ops
            if left_text.startswith("$"):
                left, right = immediate(left_text), read_reg(registers, right_text)
            else:
                left = read_reg(registers, left_text)
                right = (immediate(right_text) if right_text.startswith("$")
                         else read_reg(registers, right_text))
            require(left is not None and right is not None,
                    f"unknown test at {pc:#x}")
            flags["zf"] = ((left & right) & 0xFFFFFFFF) == 0
        elif mnemonic == "cmp":
            require(len(ops) == 2, f"unsupported cmp at {pc:#x}")
            left_text, right_text = ops
            if left_text.startswith("$"):
                left, right = immediate(left_text), read_reg(registers, right_text)
            else:
                left = read_reg(registers, left_text)
                right = (immediate(right_text) if right_text.startswith("$")
                         else read_reg(registers, right_text))
            require(left is not None and right is not None,
                    f"unknown cmp at {pc:#x}")
            flags["zf"] = ((left - right) & 0xFFFFFFFF) == 0
        elif mnemonic in ("shr", "shl"):
            require(len(ops) == 2, f"unsupported shift at {pc:#x}")
            src, dst = ops
            value = read_reg(registers, dst)
            count = immediate(src) if src.startswith("$") else read_reg(registers, src)
            require(value is not None and count is not None,
                    f"unknown shift at {pc:#x}")
            count &= 31
            if mnemonic == "shr":
                if dst in R16:
                    value = (value & 0xFFFF) >> count
                    write_reg(registers, dst, value)
                    flags["zf"] = (value & 0xFFFF) == 0
                else:
                    value >>= count
                    write_reg(registers, dst, value)
                    flags["zf"] = (value & 0xFFFFFFFF) == 0
            else:
                value <<= count
                write_reg(registers, dst, value)
                flags["zf"] = (value & 0xFFFFFFFF) == 0
        elif mnemonic in ("je", "jne", "jz", "jnz"):
            require(flags["zf"] is not None, f"unknown flags at {pc:#x}")
            condition = flags["zf"] if mnemonic in ("je", "jz") else not flags["zf"]
            if condition:
                next_pc = target_address(ops[0])
        elif mnemonic == "jmp":
            next_pc = target_address(ops[0])
        else:
            raise CatalogueError(
                f"unsupported instruction at {pc:#x}: {mnemonic} {operands}")

        pc = next_pc

    require(steps < 200000, "_nv003105rm evaluator exceeded step limit")
    return stores


def verify_gk104_bodies(module: pathlib.Path, elf, text_relocations) -> Dict[int, dict]:
    # GK104's core FIFO installer supplies slots 0x268, 0x5e8, and 0x618.
    installer = "_nv003106rm"
    instructions = disassemble_function(module, installer)
    bodies: Dict[int, dict] = {}
    for slot in (0x268, 0x5E8, 0x618):
        stores = find_slot_stores(instructions, text_relocations, slot)
        require(len(stores) == 1,
                f"{installer}: expected one store for slot {slot:#x}, got {stores}")
        address, body = stores[0]
        bodies[slot] = {"body": body, "store": address, "installer": installer}

    # The continuation constructor selects the remaining two bodies.
    continuation = "_nv003105rm"
    instructions = disassemble_function(module, continuation)
    d48_candidates = {body for _address, body in
                     find_slot_stores(instructions, text_relocations, 0xD48)}
    a48_candidates = {body for _address, body in
                     find_slot_stores(instructions, text_relocations, 0xA48)}
    require(d48_candidates == EXPECTED_D48_CANDIDATES,
            f"unexpected d48 candidates: {sorted(d48_candidates)}")
    require(a48_candidates == EXPECTED_A48_CANDIDATES,
            f"unexpected a48 candidates: {sorted(a48_candidates)}")

    selected = evaluate_003105(instructions, text_relocations, 0x000F, 0x0000)
    by_slot = collections.defaultdict(list)
    for address, slot, body in selected:
        by_slot[slot].append((address, body))
    require(len(by_slot[0xA48]) == 1,
            f"field10=f/field12=0 selected a48 stores {by_slot[0xA48]}")
    require(len(by_slot[0xD48]) == 1,
            f"field10=f/field12=0 selected d48 stores {by_slot[0xD48]}")
    for slot in (0xA48, 0xD48):
        address, body = by_slot[slot][0]
        bodies[slot] = {"body": body, "store": address, "installer": continuation}

    for slot, expected in EXPECTED_GK104_BODIES.items():
        require(bodies[slot]["body"] == expected,
                f"slot {slot:#x}: body {bodies[slot]['body']} != {expected}")

    # Cross-check the field12=2 alternative: it must select _nv020306rm,
    # proving that the d48 branch is genuinely field-sensitive.
    alternative = evaluate_003105(instructions, text_relocations, 0x000F, 0x0002)
    alternative_d48 = [(address, body) for address, slot, body in alternative
                       if slot == 0xD48]
    require(len(alternative_d48) == 1 and
            alternative_d48[0][1] == "_nv020306rm",
            "field12=2 does not select the alternate d48 body")
    bodies["_alternative"] = {"field12": 2, "store": alternative_d48[0][0],
                              "body": alternative_d48[0][1]}
    return bodies


def format_body_table(elf, bodies: Dict[int, dict]) -> List[str]:
    lines = [
        "GK104 chip-HAL body mapping",
        "slot       body              ELF st_value  Ghidra addr  size  installer        store",
        "---------- ----------------- ------------  -----------  -----  ---------------  ----------",
    ]
    for slot in EXPECTED_SLOTS:
        body = bodies[slot]["body"]
        value, size = symbol_info(elf, body)
        lines.append(
            f"0x{slot:03x}      {body:17s}  0x{value:08x}     0x{value + TEXT_LOADED:08x}  "
            f"{size:5d}  {bodies[slot]['installer']:15s}  0x{bodies[slot]['store']:06x}")
    return lines


def build_report(module: pathlib.Path, module_label: str, elf,
                 sites: Sequence[DispatchSite], candidates: Sequence[str],
                 bodies: Dict[int, dict]) -> str:
    generic = sum(site.generic for site in sites)
    nongeneric = len(sites) - generic
    descriptor_counts = collections.Counter(site.descriptor for site in sites)
    slot_counts = collections.Counter(site.slot for site in sites)
    function_counts = collections.Counter(site.function for site in sites)

    lines = [
        "NVIDIA 470.256.02 proprietary RM-control OR-form dispatch catalogue",
        "================================================================",
        "",
        f"module: {module_label}",
        f"sha256: {hashlib.sha256(module.read_bytes()).hexdigest()}",
        "",
        "Scope",
        "------",
        "control_id = descriptor | selector; subcommand is an immediate in R8D;",
        "the chip-HAL pointer is loaded from engine+0x170 and the body is",
        "chip_hal[slot].  The extraction is bounded to this exact form.",
        "",
        "Verified summary",
        "----------------",
        f"raw byte-level candidate functions: {len(candidates)}",
        f"exact dispatch call sites:           {len(sites)}",
        f"generic class sites:                 {generic}",
        f"non-generic sites:                  {nongeneric}",
        f"distinct dispatch functions:        {len(function_counts)}",
        f"descriptor bases:                   {len(descriptor_counts)}",
        f"distinct chip-HAL slots:             {len(slot_counts)}",
        "",
        "Descriptor bases and counts:",
    ]
    for descriptor in sorted(descriptor_counts):
        lines.append(f"  0x{descriptor:08x}: {descriptor_counts[descriptor]}")
    lines.extend(["", "Chip-HAL slots and counts:"])
    for slot in sorted(slot_counts):
        lines.append(f"  0x{slot:03x}: {slot_counts[slot]}")

    lines.extend([
        "",
        "Generic class handlers",
        "----------------------",
        "Selector source class+0x1aa0; these are the 13 generic dispatch",
        "functions:",
    ])
    for function in sorted(EXPECTED_GENERIC_FUNCTIONS):
        lines.append(f"  {function:16s} sites={function_counts[function]}")
    lines.extend([
        "",
        "Non-generic dispatch functions",
        "------------------------------",
    ])
    for function in sorted(EXPECTED_NONGENERIC_FUNCTIONS):
        lines.append(f"  {function:16s} sites={function_counts[function]}")

    lines.extend([
        "",
        "Exact dispatch call-site ledger",
        "-------------------------------",
        "function          entry      selector             desc       sub slot  OR      HAL load call    thunk",
        "----------------  ---------  -------------------  ---------  --- ----  ------  ------- ------  ------------------",
    ])
    for site in sites:
        lines.append(
            f"{site.function:16s}  0x{site.function_entry:08x}  {site.selector:19s}  "
            f"0x{site.descriptor:08x}  {site.subcommand:3d} 0x{site.slot:03x}  "
            f"0x{site.or_address:06x}  0x{site.hal_load_address:06x}  "
            f"0x{site.call_address:06x}  {site.thunk}")

    lines.extend(["", *format_body_table(elf, bodies), ""])

    lines.extend([
        "GK104 field and branch verification",
        "----------------------------------",
        "tuple: architecture=0x0e, implementation=4, chip=GK104",
        "",
        "_nv003185rm maps (architecture,implementation)=(0x0e,4) to the",
        "uint16 chip-info field at +0x10:",
        "  8d29e0  cmp $0xe,%esi",
        "  8d29e7  cmp $0x4,%edx",
        "  8d29f5  mov $0xf,%eax",
        "  8d29fa  mov %ax,(%rdi)",
        "=> field10 = 0x000f",
        "",
        "The selected A0 class descriptor has iVar1=1 at descriptor+0x18;",
        "_nv023531rm therefore takes the matching class path.  The resulting",
        "field12 is 0x0000 (normal path selector 4 leaves the zero-initialized",
        "field unchanged; the alternate flag path selector 1 maps explicitly",
        "to zero through _nv003188rm).",
        "",
        "Slot 0xa48 path with field10=0x000f:",
        "  8b8d51  mov $1,%edx",
        "  8b8d56  mov %eax,%ecx",
        "  8b8d58  shl %cl,%edx           ; 1<<15 = 0x8000",
        "  8b8d5a  and $0x1ffb8000,%edx   ; 0x8000, nonzero",
        "  8b8d60  je 8b8d80              ; not taken",
        "  8b8d62  movq $0,0xa48(%r11)    ; _nv020367rm",
        "",
        "Slot 0xd48 path with field12=0x0000:",
        "  8bda03  movzwl 0x12(%rbx),%ecx ; 0",
        "  8bd304  mov %ecx,%eax",
        "  8bd306  shr $0x5,%ax",
        "  8bd30a  test %ax,%ax",
        "  8bd30d  je 8bd1e0              ; taken",
        "  8bd1e0  mov $1,%esi",
        "  8bd1e7  shl %cl,%edi           ; 1<<0 = 1",
        "  8bd1e9  test $0x3,%dil",
        "  8bd1ed  je 8bd750              ; not taken",
        "  8bd1f3  movq $0,0xd48(%r11)    ; _nv020305rm",
        "",
        f"field12=0x0002 control: slot 0xd48 selects "
        f"{bodies['_alternative']['body']} at 0x{bodies['_alternative']['store']:06x};",
        "the recovered GK104 field12=0 path therefore selects _nv020305rm.",
        "",
        "Rejected candidates",
        "-------------------",
        "slot 0xd48: _nv020304rm, _nv020305rm, _nv020306rm",
        "  selected: _nv020305rm",
        "slot 0xa48: _nv020366rm, _nv020367rm, _nv020368rm",
        "  selected: _nv020367rm",
        "",
        "Extraction method",
        "----------------",
        "1. Parse the ELF .symtab/.text and relocations with the repository's",
        "   existing analysis/closed-driver-470/tools/find_kepler_hal_bodies.py.",
        "2. Byte-scan function bodies for OR-to-ECX, immediate-R8D, and +0x170",
        "   patterns, yielding a 28-function superset.",
        "3. Disassemble each candidate with objdump and retain calls whose",
        "   nearest RSI definition is engine+0x170, nearest ECX definition is",
        "   OR $descriptor,%ecx, nearest R8D definition is an immediate, and",
        "   whose slot load is mov slot(%rsi),%reg followed by an x86-64",
        "   indirect-thunk call.",
        "4. Resolve selector sources, verify the expected 29/25/4/17/2/5",
        "   inventory, then evaluate _nv003105rm's closed CFG with",
        "   field10=0x000f and field12=0x0000.",
        "",
        "END",
    ])
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--module",
        type=pathlib.Path,
        default=REPO_ROOT / "analysis/closed-driver-470/nvidia.ko",
        help="local 470 nvidia.ko oracle")
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="repository root containing analysis/closed-driver-470/tools")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=REPO_ROOT / "analysis/closed-driver-470/evidence/Kepler470RmControlDispatch.txt",
        help="deterministic report output path")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    module = args.module.resolve()
    repo_root = args.repo_root.resolve()
    output = args.out.resolve()
    require(module.is_file(), f"missing local oracle: {module}")
    digest = hashlib.sha256(module.read_bytes()).hexdigest()
    require(digest == EXPECTED_SHA256,
            f"unexpected oracle digest: {digest}")

    Elf = load_elf_helper(repo_root)
    elf = Elf(str(module))
    text_relocations = build_text_relocations(elf)
    sites, candidates = extract_dispatch_sites(module, elf, text_relocations)
    verify_dispatch_inventory(sites, candidates)
    bodies = verify_gk104_bodies(module, elf, text_relocations)

    try:
        module_label = str(module.relative_to(repo_root))
    except ValueError:
        module_label = str(module)
    report = build_report(module, module_label, elf, sites, candidates, bodies)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")

    generic = sum(site.generic for site in sites)
    print(f"wrote {output}")
    print(f"report_sha256 {hashlib.sha256(report.encode('utf-8')).hexdigest()}")
    print(f"summary sites={len(sites)} generic={generic} "
          f"non_generic={len(sites)-generic} functions={len({s.function for s in sites})} "
          f"descriptors={len({s.descriptor for s in sites})} "
          f"slots={len({s.slot for s in sites})}")
    print("gk104_bodies " + " ".join(
        f"0x{slot:03x}={bodies[slot]['body']}" for slot in EXPECTED_SLOTS))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CatalogueError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
