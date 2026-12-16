#!/usr/bin/env python3
"""Unicorn Basic-Block & Instruction Coverage Profiler for binary oracles.

Disassembles target `_nvxxxxxxrm` functions from `nv-kernel.o_binary` (via `objdump -d`),
partitions each function into static basic blocks, runs a `tools/check_*_binary.py` or
`tools/oracle_*.py` script with `Emulator.enable_coverage()` active, and reports:
  - instruction coverage % per function
  - basic-block coverage % per function
  - uncovered basic blocks (address range + branch context) so RE agents see untested arms

Also exports pure helpers (`parse_objdump_functions`, `compute_function_coverage`) so the
CFG partitioning & coverage accounting are unit-tested without requiring `nv-kernel.o_binary`.
"""
from __future__ import annotations

import argparse
import json
import re
import runpy
import subprocess
import sys
from bisect import bisect_left
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

HEADER_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2}\s+)+\t(.+?)\s*$")
BRANCH_TARGET_RE = re.compile(r"\b([0-9a-fA-F]+)\s+<([^>]+)>")

UNCOND_TERMINATORS = ("ret", "retq", "jmp", "jmpq", "ud2", "int3")
COND_JUMPS = (
    "je", "jne", "jz", "jnz", "ja", "jae", "jb", "jbe",
    "jg", "jge", "jl", "jle", "jo", "jno", "js", "jns",
    "jp", "jnp", "jrcxz", "jecxz",
)


def parse_objdump_functions(asm_text: str, *, base_addr: int = 0) -> dict[str, list[tuple[int, str]]]:
    """Parse `objdump -d` output into `{fn_name: [(addr, mnemonic_and_ops), ...]}`."""
    funcs: dict[str, list[tuple[int, str]]] = {}
    cur_fn: str | None = None
    for line in asm_text.splitlines():
        hm = HEADER_RE.match(line)
        if hm:
            cur_fn = hm.group(2)
            funcs.setdefault(cur_fn, [])
            continue
        if cur_fn is None:
            continue
        im = INSN_RE.match(line)
        if im:
            addr = base_addr + int(im.group(1), 16)
            insn_text = im.group(2).split("#", 1)[0].strip()
            if base_addr:
                insn_text = BRANCH_TARGET_RE.sub(
                    lambda m: f"{base_addr + int(m.group(1), 16):x} <{m.group(2)}>",
                    insn_text,
                )
            funcs[cur_fn].append((addr, insn_text))
    return funcs


def build_basic_blocks(insns: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    """Split a function's ordered instruction list into basic blocks."""
    if not insns:
        return []
    addr_set = {addr for addr, _ in insns}
    leaders: set[int] = {insns[0][0]}
    for idx, (_addr, text) in enumerate(insns):
        op = text.split()[0].lower()
        is_cond = op in COND_JUMPS
        is_uncond = op in UNCOND_TERMINATORS
        if is_cond or is_uncond:
            m = BRANCH_TARGET_RE.search(text)
            if m:
                tgt = int(m.group(1), 16)
                # Keep relative offset targets inside this function's address space.
                if tgt in addr_set:
                    leaders.add(tgt)
            if idx + 1 < len(insns):
                leaders.add(insns[idx + 1][0])

    blocks: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    for addr, text in insns:
        if addr in leaders and cur:
            blocks.append(cur)
            cur = []
        cur.append((addr, text))
    if cur:
        blocks.append(cur)
    return blocks


def compute_function_coverage(
    fn_name: str,
    insns: list[tuple[int, str]],
    executed_addrs: set[int],
) -> dict[str, Any]:
    """Compute instruction & basic-block coverage for a single function."""
    blocks = build_basic_blocks(insns)
    total_insns = len(insns)
    covered_insns = sum(1 for addr, _ in insns if addr in executed_addrs)

    covered_bbs = 0
    uncovered_blocks: list[dict[str, Any]] = []
    for blk in blocks:
        blk_addrs = [a for a, _ in blk]
        if any(a in executed_addrs for a in blk_addrs):
            covered_bbs += 1
        else:
            uncovered_blocks.append(
                {
                    "start": hex(blk[0][0]),
                    "end": hex(blk[-1][0]),
                    "insns": len(blk),
                    "head": blk[0][1],
                    "tail": blk[-1][1],
                }
            )
    total_bbs = len(blocks)
    return {
        "function": fn_name,
        "total_insns": total_insns,
        "covered_insns": covered_insns,
        "insn_coverage_pct": round(100.0 * covered_insns / total_insns, 2) if total_insns else 0.0,
        "total_bbs": total_bbs,
        "covered_bbs": covered_bbs,
        "bb_coverage_pct": round(100.0 * covered_bbs / total_bbs, 2) if total_bbs else 0.0,
        "uncovered_blocks": uncovered_blocks,
    }


def disassemble_binary(obj_path: Path, symbols: list[str] | None = None) -> dict[str, list[tuple[int, str]]]:
    """Disassemble `.text` of `obj_path` with `objdump -d` relocated by `BASES['.text']`."""
    from rmapi_binary_emulator import BASES  # noqa: E402

    out = subprocess.check_output(["objdump", "-dw", str(obj_path)], text=True)
    all_fns = parse_objdump_functions(out, base_addr=BASES[".text"])
    if symbols:
        wanted = set(symbols)
        return {k: v for k, v in all_fns.items() if k in wanted}
    return all_fns


def executed_functions(functions, executed_addrs):
    addresses = sorted(executed_addrs)
    touched = set()
    for start, size, name in functions:
        idx = bisect_left(addresses, start)
        if idx < len(addresses) and addresses[idx] < start + max(size, 1):
            touched.add(name)
    return sorted(touched)


def profile_oracle_script(script_path: Path, *, symbols: list[str] | None = None) -> dict[str, Any]:
    """Run an oracle script in-process with `Emulator.enable_coverage()` patched on."""
    import rmapi_binary_emulator as rbe  # noqa: E402

    all_executed: set[int] = set()
    orig_init = rbe.Emulator.__init__

    def tracked_init(self):
        orig_init(self)
        self.enable_coverage()

    orig_reset = rbe.Emulator.reset

    def tracked_reset(self):
        all_executed.update(self.executed_addresses())
        orig_reset(self)

    rbe.Emulator.__init__ = tracked_init  # type: ignore[method-assign]
    rbe.Emulator.reset = tracked_reset  # type: ignore[method-assign]
    instances: list[Any] = []
    orig_call = rbe.Emulator.call

    def tracked_call(self, *a, **kw):
        if self not in instances:
            instances.append(self)
        return orig_call(self, *a, **kw)

    rbe.Emulator.call = tracked_call  # type: ignore[method-assign]
    exit_code: int | str = 0
    try:
        saved_argv = sys.argv[:]
        sys.argv = [str(script_path)]
        try:
            runpy.run_path(str(script_path), run_name="__main__")
        except SystemExit as exc:
            if exc.code is None:
                exit_code = 0
            elif isinstance(exc.code, int):
                exit_code = exc.code
            else:
                exit_code = str(exc.code)
        finally:
            sys.argv = saved_argv
    finally:
        for inst in instances:
            all_executed.update(inst.executed_addresses())
        rbe.Emulator.__init__ = orig_init  # type: ignore[method-assign]
        rbe.Emulator.reset = orig_reset  # type: ignore[method-assign]
        rbe.Emulator.call = orig_call  # type: ignore[method-assign]

    if not instances:
        report: dict[str, Any] = {"script": str(script_path), "functions": [], "error": "no Emulator calls observed"}
        if exit_code != 0:
            report["exit_code"] = exit_code
        return report

    emu = instances[0]
    target_syms = symbols or executed_functions(emu.functions, all_executed)
    disasm = disassemble_binary(rbe.ORIGINAL, target_syms)
    reports = [
        compute_function_coverage(sym, disasm[sym], all_executed)
        for sym in target_syms
        if sym in disasm
    ]
    report = {
        "script": str(script_path),
        "binary": str(rbe.ORIGINAL),
        "executed_unique_addresses": len(all_executed),
        "functions_profiled": len(reports),
        "functions": reports,
    }
    if exit_code != 0:
        report["exit_code"] = exit_code
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Profile Unicorn basic-block/instruction coverage of binary oracles")
    ap.add_argument("script", help="Path to oracle Python script (e.g. tools/check_rmapi_binary.py)")
    ap.add_argument("--symbol", action="append", default=None, help="Restrict coverage report to specific symbol(s)")
    ap.add_argument("-o", "--output", default=None, help="Write JSON coverage report to file")
    args = ap.parse_args(argv)

    report = profile_oracle_script(Path(args.script), symbols=args.symbol)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    exit_code = report.get("exit_code", 0)
    if isinstance(exit_code, int) and exit_code != 0:
        return exit_code
    if exit_code or report.get("error"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
