#!/usr/bin/env python3
"""Verify GV100 dynamic BAR1 [D] REA derivations against stock 580.178.04 nv-kernel.o_binary.

Checks:
1. Exact SHA-256 of stock 580.178.04 nv-kernel.o_binary.
2. Exact ELF symbol offsets and byte sizes (readelf -sW) for all 24 cited BAR1/MMU/FB symbols.
3. Key disassembly instructions, register offsets, bitmasks, status codes, and call relocations
   (objdump -dr --no-show-raw-insn) cited in reports/gv100-dynamic-bar1-rea/README.md.

By default, if the closed stock binary is absent (e.g. offline CI), exits 0 with a skip notice.
Pass --require-binary to enforce verification against a local stock binary.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import subprocess
import sys

EXPECTED_SHA256 = "5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b"

EXPECTED_SYMBOLS: dict[str, tuple[int, int]] = {
    "_nv039375rm": (0x00143790, 226),
    "_nv039440rm": (0x00143650, 58),
    "_nv039462rm": (0x001500F0, 2015),
    "_nv039280rm": (0x0015AC70, 301),
    "_nv054078rm": (0x005E7DF0, 104),
    "_nv054079rm": (0x005E8080, 1140),
    "_nv054080rm": (0x005E7E90, 484),
    "_nv039502rm": (0x00153390, 1525),
    "_nv039501rm": (0x00144310, 158),
    "_nv013915rm": (0x00153130, 600),
    "_nv013917rm": (0x00153070, 192),
    "_nv026096rm": (0x0044DA20, 9455),
    "_nv039630rm": (0x00152B20, 737),
    "_nv039629rm": (0x001443B0, 57),
    "_nv013916rm": (0x0014D6D0, 223),
    "_nv026107rm": (0x0044FF10, 1917),
    "_nv039290rm": (0x001588C0, 398),
    "_nv039617rm": (0x0014FE00, 63),
    "_nv039357rm": (0x0014FF40, 330),
    "_nv018613rm": (0x001372E0, 563),
    "_nv040941rm": (0x005B02A0, 104),
    "_nv040663rm": (0x005AFE90, 257),
    "_nv057667rm": (0x004BF190, 6489),
    "_nv057680rm": (0x004C1060, 285),
}

DISASM_PATTERNS: dict[str, list[str]] = {
    "_nv039375rm": [
        "0x558(%rbx)",
        "0x5d0(%rbx)",
        "shl    $0x14,%rax",
    ],
    "_nv039462rm": [
        "cmpq   $0x0,0x5e0(%rax)",
        "mov    $0x90f1,%esi",
        "sub    $0x7bf7ff7f,%eax",
        "_nv060601rm-0x4",
        ".text+0x14d6d0",
        ".text+0x153130",
        "_nv054078rm-0x4",
        "sub    $0x1001,%rax",
        "0x5d8(%r14)",
        "cmp    $0x56,%eax",
        "0x1f0(%r12)",
    ],
    "_nv039280rm": [
        "movq   $0x80000,0xab78(%rbx)",
        "mov    $0x80000,%esi",
        "mov    $0x10000,%edx",
    ],
    "_nv039502rm": [
        "and    $0x200,%eax",
        "_nv054079rm-0x4",
        "_nv013917rm-0x4",
        "mov    $0x51,%r15d",
    ],
    "_nv013915rm": [
        "_nv013917rm-0x4",
        "mov    $0x51,%r15d",
        "_nv026107rm-0x4",
        "shr    $1,%r10",
        "neg    %rax",
        "and    %r10,%rax",
    ],
    "_nv013917rm": [
        "_nv026096rm-0x4",
    ],
    "_nv039630rm": [
        "and    $0x200,%r15d",
        "_nv054080rm-0x4",
        "_nv026107rm-0x4",
        "_nv039639rm-0x4",
    ],
    "_nv013916rm": [
        "_nv026107rm-0x4",
    ],
    "_nv039290rm": [
        "mov    $0x1704,%ecx",
        "and    $0xfffffff,%r8d",
        "or     $0x80000000,%r8d",
        "mov    $0x1710,%ecx",
        "test   $0x3,%al",
        "cmp    $0x65,%r12d",
    ],
    "_nv039617rm": [
        "mov    $0x1704,%ecx",
        "and    $0x4fffffff,%eax",
    ],
    "_nv018613rm": [
        "mov    $0x1,%r8d",
        "mov    $0x70000,%ecx",
        "test   $0x3,%al",
        "cmp    $0x65,%r13d",
    ],
    "_nv040941rm": [
        "mov    $0x100cb8,%ecx",
        "shr    $0xc,%r8",
        "and    $0x2,%eax",
        "shl    $0x4,%r8d",
        "mov    $0x100cec,%ecx",
        "shr    $0x28,%r8",
        "and    $0xfffff,%r8d",
    ],
    "_nv040663rm": [
        "mov    $0x100cbc,%ecx",
        "mov    $0x100c80,%ecx",
        "test   $0x80,%ah",
    ],
    "_nv057667rm": [
        "cmp    $0x1f,%eax",
        "cmp    $0x1d,%eax",
        "cmove  0xa0(%rbp),%eax",
        "cmove  0xa4(%rbp),%eax",
        "cmove  0xac(%rbp),%eax",
    ],
    "_nv057680rm": [
        "movq   $0x0,0x8(%rbx)",
        "movq   $0x0,0x10(%rbx)",
    ],
}


def resolve_binary(explicit: str | None) -> pathlib.Path | None:
    if explicit:
        path = pathlib.Path(explicit)
        return path if path.is_file() else None
    candidates: list[pathlib.Path] = []
    env_path = os.environ.get("NV_RS_STOCK_KERNEL_O")
    if env_path:
        candidates.append(pathlib.Path(env_path))
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "target/stock-580.178.04/nv-kernel.o_binary",
            repo_root.parent / "nvdriver/target/stock-580.178.04/nv-kernel.o_binary",
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_symbols(binary: pathlib.Path) -> list[str]:
    errors: list[str] = []
    out = subprocess.check_output(["readelf", "-sW", str(binary)], text=True)
    observed: dict[str, tuple[int, int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[7] in EXPECTED_SYMBOLS:
            observed[parts[7]] = (int(parts[1], 16), int(parts[2], 0))
    for sym, (exp_addr, exp_size) in EXPECTED_SYMBOLS.items():
        if sym not in observed:
            errors.append(f"missing symbol {sym}")
            continue
        got_addr, got_size = observed[sym]
        if (got_addr, got_size) != (exp_addr, exp_size):
            errors.append(
                f"symbol {sym}: expected (0x{exp_addr:08x}, {exp_size}), "
                f"got (0x{got_addr:08x}, {got_size})"
            )
    return errors


def verify_disassembly(binary: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for sym, patterns in DISASM_PATTERNS.items():
        out = subprocess.check_output(
            ["objdump", "-dr", "--no-show-raw-insn", f"--disassemble={sym}", str(binary)],
            text=True,
        )
        for pat in patterns:
            if pat not in out:
                errors.append(f"{sym}: missing expected pattern {pat!r}")
    data = binary.read_bytes()
    if b"RMBar1ApertureSizeMB" not in data:
        errors.append("rodata: missing 'RMBar1ApertureSizeMB'")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", help="Path to stock 580.178.04 nv-kernel.o_binary")
    parser.add_argument(
        "--require-binary",
        action="store_true",
        help="Fail instead of skipping if nv-kernel.o_binary is not present",
    )
    args = parser.parse_args(argv)

    binary = resolve_binary(args.binary)
    if binary is None:
        if args.require_binary:
            print(
                "FAIL: stock 580.178.04 nv-kernel.o_binary not found (--require-binary set)",
                file=sys.stderr,
            )
            return 1
        print("SKIP: stock 580.178.04 nv-kernel.o_binary not present; skipping binary checks")
        return 0

    digest = sha256_file(binary)
    if digest != EXPECTED_SHA256:
        print(
            f"FAIL: SHA-256 mismatch for {binary}: expected {EXPECTED_SHA256}, got {digest}",
            file=sys.stderr,
        )
        return 1

    errors = verify_symbols(binary) + verify_disassembly(binary)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    total_patterns = sum(len(v) for v in DISASM_PATTERNS.values()) + 1
    print(
        f"PASS: verified {binary} (SHA-256 {digest[:16]}...): "
        f"{len(EXPECTED_SYMBOLS)}/24 symbols and {total_patterns}/{total_patterns} [D] disassembly checks matched"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
