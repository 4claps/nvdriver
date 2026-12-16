#!/usr/bin/env python3
"""Run the original 580.178.04 `_nv054096rm` (rmControlValidateClientPrivilegeAccess) under Unicorn.

`_nv054096rm(hClient, hObject, cmd, flags, pSecInfo)` decides from an exported control's flags
and the caller's privilege level (the first u32 of `API_SECURITY_INFO`) whether the control
prologue `_nv056312rm` lets the request through. This tool executes the original instructions
for every distinct flags word of the 580.178.04 export table (`src/nvidia/src/rmapi/
control_table.rs`) plus every combination of the three privilege flag bits with other bits set,
at privilege levels 0 (user), 1 (user with administrator rights), 2 (kernel) and 3, and writes
the statuses to `src/nvidia/src/rmapi/control_access_vectors.rs`, which `control_access_tests`
replays against `ControlMethod::privilege_allows`.

The function's only callee is a log call on the refusal path; it is answered with a plain
return and counted. Nothing else is scripted.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import struct
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fifo_oracle_elf import (  # noqa: E402
    DIGEST,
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
DATA = 0x30000000
STACK = 0x40000000
STUB = 0x50000000
STOP = 0x60000000

NAME = "_nv054096rm"
LEVELS = (0, 1, 2, 3)
PRIVILEGE_BITS = (0x4, 0x8, 0x80)
# Other flag bits seen in the export table, alone and together, so a test of them would show.
OTHER_BITS = (0, 0x1, 0x2, 0x10, 0x20, 0x40, 0x100, 0x400, 0x10000, 0x20000, 0xFFFFFF73)
VECTORS = ROOT / "src/nvidia/src/rmapi/control_access_vectors.rs"


def table_flags() -> list[int]:
    text = (ROOT / "src/nvidia/src/rmapi/control_table.rs").read_text()
    pattern = r"m\(0x[0-9a-f]+, 0x[0-9a-f]+, (0x[0-9a-f]+), \d+, \d+, \d+\)"
    flags = {int(m.group(1), 16) for m in re.finditer(pattern, text)}
    require(len(flags) > 10, "no flags found in control_table.rs")
    return sorted(flags)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify the vectors without writing.")
    p.add_argument("--rm-object", default=None, help="Path to 580.178.04 nv-kernel.o_binary.")
    options = p.parse_args(argv)
    unicorn, x86 = require_unicorn()

    parsed = parse_elf64_rm_object(discover_rm_object(options.rm_object))
    sym = parsed["defined"][NAME]
    text, ro, external = link_selected_text(
        parsed, [NAME], text_base=TEXT, ro_base=RO, stub_base=STUB
    )
    start = TEXT + sym["st_value"]
    end = start + sym["st_size"]

    u = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    for addr, size in ((TEXT, len(text)), (RO, len(ro)), (DATA, 0x1000), (STACK, 0x10000),
                       (STUB, 0x1000), (STOP, 0x1000)):
        u.mem_map(addr, (size + 4095) & ~4095)
    u.mem_write(TEXT, bytes(text))
    u.mem_write(RO, ro)
    state = {"logs": 0}

    def hook(_emu, pc, _size, _user):
        if start <= pc < end or pc == STOP:
            return
        # Any other address is the refusal path's log call (in .text or an external stub).
        state["logs"] += 1
        rsp = u.reg_read(x86.UC_X86_REG_RSP)
        rip = int.from_bytes(u.mem_read(rsp, 8), "little")
        u.reg_write(x86.UC_X86_REG_RSP, rsp + 8)
        u.reg_write(x86.UC_X86_REG_RAX, 0)
        u.reg_write(x86.UC_X86_REG_RIP, rip)

    u.hook_add(unicorn.UC_HOOK_CODE, hook)
    args = (x86.UC_X86_REG_RDI, x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDX, x86.UC_X86_REG_RCX,
            x86.UC_X86_REG_R8)
    sec_info = DATA + 0x100

    def run(flags: int, level: int) -> tuple[int, int]:
        before = state["logs"]
        u.mem_write(sec_info, struct.pack("<I", level) + bytes(60))
        for reg, value in zip(args, (0xC1D00001, 0x5C000001, 0x2080E61E, flags, sec_info)):
            u.reg_write(reg, value)
        u.reg_write(x86.UC_X86_REG_RAX, 0xDEADBEEF)
        u.mem_write(STACK + 0xFF00, struct.pack("<Q", STOP))
        u.reg_write(x86.UC_X86_REG_RSP, STACK + 0xFF00)
        u.emu_start(start, STOP, count=10000)
        require(u.reg_read(x86.UC_X86_REG_RIP) == STOP, f"{NAME} did not return")
        return u.reg_read(x86.UC_X86_REG_RAX) & 0xFFFFFFFF, state["logs"] - before

    flags_set = set(table_flags())
    for mask in range(8):
        base = sum(bit for i, bit in enumerate(PRIVILEGE_BITS) if mask >> i & 1)
        for other in OTHER_BITS:
            flags_set.add(base | other)
    cases = []
    for flags in sorted(flags_set):
        for level in LEVELS:
            status, logs = run(flags, level)
            require(status in (0, 0x1B), f"unexpected status {status:#x}")
            require(logs == (status != 0), f"log count {logs} for status {status:#x}")
            cases.append((flags, level, status))

    lines = [
        "// Generated by tools/generate_control_privilege_oracle.py; do not edit.",
        f"// Original 580.178.04 `{NAME}` (nv-kernel.o_binary sha256 {DIGEST})",
        "// executed under Unicorn: (flags, privilege level, status).",
        "const CASES: &[(u32, u32, u32)] = &[",
    ]
    lines += [f"    ({f:#x}, {lv}, {st:#x})," for f, lv, st in cases]
    lines.append("];")
    write_or_check_text(VECTORS, "\n".join(lines) + "\n", options.check, "control privilege vectors")
    print(f"{len(cases)} original {NAME} cases ({len(flags_set)} flags words x {len(LEVELS)} levels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
