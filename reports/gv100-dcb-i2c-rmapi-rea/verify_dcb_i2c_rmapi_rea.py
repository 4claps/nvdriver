#!/usr/bin/env python3
"""Verify Volta GV100 DCB 4.1 / PMGR I2C / Pre-GSP Display RMAPI REA derivations.

Checks [D] static disassembly provenance only against canonical stock R580.178.04
nv-kernel.o_binary (no live hardware access):
  1. Exact file size (112,677,456 B) and SHA-256 (5269a23f...).
  2. Exact ELF .text VA (st_value) and byte size (st_size) of all 26 verified symbols.
  3. Key disassembly immediates/masks/shifts in objdump -d output, plus .rodata Volta
     display class IDs (0xc370/0xc371/0xc372/0xc373/0xc37d/0xc37e/0xc37b/0xc37a) and
     ContextDMA control IDs (0x00020102/0x00020103).

Exits 0 with a skip notice when the stock binary is absent unless --require-binary is set,
so offline CI environments without proprietary binaries remain green.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys

EXPECTED_SIZE = 112_677_456
EXPECTED_SHA256 = "5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b"

DEFAULT_BINARY_CANDIDATES = (
    pathlib.Path("target/stock-580.178.04/nv-kernel.o_binary"),
)

# (580.178.04 symbol, VA, size, required regex patterns in objdump -d)
SYMBOL_CHECKS: tuple[tuple[str, int, int, tuple[str, ...]], ...] = (
    # 4.1 VBIOS DCB 4.x / CCB 4.0-4.1 / Connector / GPIO Hotplug
    ("_nv059933rm", 0x0025D670, 4335, ()),
    ("_nv000071rm", 0x0024DA80, 158, (r"0x4edcbdcb",)),
    ("_nv000066rm", 0x0024D740, 829, (r"\$0x42", r"\$0x43", r"\$0x34")),
    ("_nv000057rm", 0x0024DB20, 2620, (r"0x4edcbdcb",)),
    ("_nv021849rm", 0x0024F350, 2263, (r"cmpl\s+\$0x40", r"shr\s+\$0x5", r"\$0x1f", r"\$0x3e0")),
    ("_nv060138rm", 0x0025F480, 835, (r"and\s+\$0xf", r"shr\s+\$0xc")),
    ("_nv059910rm", 0x002B6AB0, 1225, (r"cmp\s+\$0x40", r"cmp\s+\$0x41", r"and\s+\$0x1f")),
    ("_nv013101rm", 0x0028A390, 3261, (r"\$0x7\b", r"\$0x8\b", r"\$0x51\b", r"\$0x52\b", r"\$0x5e\b", r"\$0x5f\b", r"\$0x60\b")),
    # 4.2 PMGR HW I2C & Bit-Bang Override
    ("_nv036810rm", 0x009B1780, 384, (r"cmp\s+\$0x9", r"shl\s+\$0x5", r"0xd004", r"0xd008", r"0xd00c", r"0xd010", r"0xd014")),
    ("_nv036630rm", 0x009B5100, 1107, (r"shl\s+\$0x5", r"0xd000", r"0xd004", r"0xd010", r"0xd014", r"0x60000000")),
    ("_nv036690rm", 0x009B1900, 67, (r"shl\s+\$0x5", r"0xd014")),
    ("_nv036809rm", 0x009B60F0, 352, (r"shl\s+\$0x5", r"0xd004", r"0xd00c")),
    ("_nv036779rm", 0x009B5560, 476, (r"0xd010",)),
    # 4.3 Display Fuse & VRAM Display Instance Memory Placement
    ("_nv030372rm", 0x005F13E0, 42, (r"0x21c04", r"not\s+%eax", r"and\s+\$0x1,%eax")),
    ("_nv028946rm", 0x0058DB30, 146, (r"0xff00003b", r"sete")),
    ("_nv039060rm", 0x00615440, 46, (r"0x1373a0", r"shr\s+\$0x3", r"xor\s+\$0x1")),
    ("_nv044065rm", 0x004EA8C0, 598, (r"0x10000", r"0xffff")),
    ("_nv043815rm", 0x004EA140, 1920, ()),
    ("_nv037477rm", 0x002CE380, 27, (r"0x10000", r"0x2000")),
    ("_nv060397rm", 0x003C10A0, 10, (r"0x625f04",)),
    # 4.4 Pre-GSP Volta Display RM Classes, BAR0 Windows, NISO/SMMU & ContextDMA Bind
    ("_nv040096rm", 0x002D14C0, 27, (r"0x640000", r"0x1000")),
    ("_nv040103rm", 0x002D14E0, 27, (r"0x6f0000", r"0x1000")),
    ("_nv040104rm", 0x002C60A0, 749, (r"0xc37d", r"0xc37e", r"0xc37b", r"0xc37a")),
    ("_nv040094rm", 0x002D1350, 358, ()),
    ("_nv000738rm", 0x000EEA60, 131, (r"cmpl\s+\$0x70", r"0x20102")),
    ("_nv058782rm", 0x0006D660, 3135, (r"shr\s+\$0x8,%edx", r"and\s+\$0x3,%edx", r"cmp\s+\$0x2,%edx", r"\$0x56,%r10d")),
)

RODATA_U32_IDS = (
    0xC370,
    0xC371,
    0xC372,
    0xC373,
    0xC37D,
    0xC37E,
    0xC37B,
    0xC37A,
    0x00020102,
    0x00020103,
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_binary(explicit: str | None) -> pathlib.Path | None:
    if explicit:
        p = pathlib.Path(explicit)
        return p if p.is_file() else None
    env_root = os.environ.get("NV_RS_ANALYSIS_ROOT")
    if env_root:
        p = pathlib.Path(env_root) / "nv-kernel.o_binary"
        if p.is_file():
            return p
    for cand in DEFAULT_BINARY_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def load_elf_symbols(binary: pathlib.Path) -> dict[str, tuple[int, int]]:
    out = subprocess.check_output(["readelf", "-Ws", str(binary)], text=True)
    syms: dict[str, tuple[int, int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] == "FUNC" and parts[6] == "1":
            syms[parts[7]] = (int(parts[1], 16), int(parts[2], 0))
    return syms


def load_rodata(binary: pathlib.Path) -> bytes:
    sec = subprocess.check_output(["readelf", "-SW", str(binary)], text=True)
    for line in sec.splitlines():
        m = re.match(
            r"^\s*\[\s*\d+\]\s+\.rodata\s+\S+\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)",
            line,
        )
        if m:
            off = int(m.group(1), 16)
            size = int(m.group(2), 16)
            with binary.open("rb") as f:
                f.seek(off)
                return f.read(size)
    raise RuntimeError(".rodata section not found")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Volta GV100 DCB/I2C/Display-RMAPI REA derivation against stock R580.178.04 nv-kernel.o_binary."
    )
    parser.add_argument(
        "--binary",
        help="Path to stock R580.178.04 nv-kernel.o_binary (defaults to target/stock-580.178.04/nv-kernel.o_binary).",
    )
    parser.add_argument(
        "--require-binary",
        action="store_true",
        help="Fail with non-zero exit code if the stock binary is not available on disk.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    args = parser.parse_args(argv)

    binary = resolve_binary(args.binary)
    if binary is None:
        msg = "stock R580.178.04 nv-kernel.o_binary not present; skipping binary REA check"
        if args.json:
            print(json.dumps({"status": "skipped", "reason": msg, "symbols_defined": len(SYMBOL_CHECKS)}))
        else:
            print(f"SKIP: {msg}")
        return 1 if args.require_binary else 0

    for tool in ("readelf", "objdump"):
        if shutil.which(tool) is None:
            print(f"ERROR: required tool {tool!r} not found in PATH", file=sys.stderr)
            return 1

    failures: list[str] = []
    size = binary.stat().st_size
    digest = sha256_file(binary)
    if size != EXPECTED_SIZE:
        failures.append(f"size mismatch: got {size}, expected {EXPECTED_SIZE}")
    if digest != EXPECTED_SHA256:
        failures.append(f"sha256 mismatch: got {digest}, expected {EXPECTED_SHA256}")

    syms = load_elf_symbols(binary)
    checked_patterns = 0
    for name, exp_va, exp_sz, patterns in SYMBOL_CHECKS:
        got = syms.get(name)
        if got is None:
            failures.append(f"missing symbol {name} (expected VA 0x{exp_va:08x}, size {exp_sz})")
            continue
        va, sz = got
        if va != exp_va or sz != exp_sz:
            failures.append(
                f"{name}: got (VA=0x{va:08x}, size={sz}), expected (VA=0x{exp_va:08x}, size={exp_sz})"
            )
            continue
        if patterns:
            dis = subprocess.check_output(
                ["objdump", "-d", f"--start-address={va}", f"--stop-address={va + sz}", str(binary)],
                text=True,
            )
            for pat in patterns:
                checked_patterns += 1
                if re.search(pat, dis) is None:
                    failures.append(f"{name}@0x{va:08x}: expected disassembly pattern /{pat}/ not found")

    rodata = load_rodata(binary)
    for cid in RODATA_U32_IDS:
        checked_patterns += 1
        if rodata.find(struct.pack("<I", cid)) == -1:
            failures.append(f".rodata missing class/control ID 0x{cid:08x}")

    summary = {
        "status": "passed" if not failures else "failed",
        "evidence": "[D] static disassembly of nv-kernel.o_binary only",
        "binary": str(binary),
        "size": size,
        "sha256": digest,
        "symbols_verified": len(SYMBOL_CHECKS),
        "patterns_verified": checked_patterns,
        "failures": failures,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"{summary['status'].upper()}: {summary['symbols_verified']} symbols, "
            f"{summary['patterns_verified']} disassembly/rodata checks against "
            f"{binary.name} ({digest[:16]}...)"
        )
        for f in failures:
            print(f"  FAIL: {f}", file=sys.stderr)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
