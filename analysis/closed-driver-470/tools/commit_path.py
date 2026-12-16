#!/usr/bin/env python3
"""Extract and resolve the 470 Kepler engine-context commit path.

The module is a relocatable ELF, so every call has a relocation.  A call
through a function pointer is still represented as a relocation to an
x86-64 indirect thunk (`__x86_indirect_thunk_rax`, `..._rcx`, or `..._r10`),
not to the function stored in the table.  A relocation-only call graph
therefore cannot answer whether a HAL body reaches a particular target: it
stops at the thunk.

This script prints both sides of that distinction for
`fifoCommitEngineContext_GK104`:

  * the direct call targets, from the relocation table;
  * every indirect call site, the register used by its thunk, and the
    displacement of the function-pointer load immediately before it;
  * the bodies installed at those displacements by the constructors relevant
    to the device and FIFO HALs;
  * the resolved device and chip-HAL owners of the binding path; and
  * the exact GRAPHICS context-pointer writes, including their encoding and
    store order.

The last part is checked against the instruction stream before the report is
written.  An offset alone is not a global function identity.  The commit path
calls through more than one object, so the same displacement can denote
different bodies in different objects; the constructor table and the explicit
owner chain keep that distinction visible.

Usage:
    commit_path.py <nvidia.ko> [--out evidence/Kepler470CommitPath.txt]
"""

import argparse
import bisect
import collections
import hashlib
import pathlib
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from find_kepler_hal_bodies import Elf  # noqa: E402

TARGET = "_nv020303rm"
THUNK_RE = re.compile(r"__x86_indirect_thunk_(r(?:ax|cx|10))")
LOAD_RE = re.compile(
    r"mov\s+0x([0-9a-f]+)\(%r([a-z0-9]+)\),%(r(?:ax|cx|10))")

# The constructors whose stores are relevant to the slots the commit path
# calls.  `_nv036857rm` is the common map; `_nv003106rm` and `_nv003107rm`
# fill the core FIFO slots; `_nv003085rm` is the bus installer;
# `_nv003105rm` continues the per-chip layout; and `_nv003116rm` fills the
# device object's own function table.
CONSTRUCTORS = (
    "_nv036857rm",
    "_nv003106rm",
    "_nv003107rm",
    "_nv003085rm",
    "_nv003105rm",
    "_nv003116rm",
)

DEVICE_SELF_INITIALIZER = "_nv002882rm"
DEVICE_SLOT_CONSTRUCTOR = "_nv003116rm"
DEVICE_SLOT_GETTER = "_nv023017rm"
DEVICE_CONTROL_INITIALIZER = "_nv015167rm"
CHIP_HAL_CONSTRUCTOR = "_nv003584rm"
OFFSET_MAP = "_nv020226rm"
OFFSET_MAP_WITH_SEC = "_nv020227rm"
POINTER_ENCODER = "_nv020225rm"
KEPLER_D40_BODY = "_nv020876rm"
GRAPHICS_COMMIT_SLOT = 0x5e8
GRAPHICS_COMMIT_BODY = "_nv020303rm"


def disassemble(module, symbol):
    result = subprocess.run(
        ["objdump", "-dr", f"--disassemble={symbol}", str(module)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.splitlines()


def require_regex(lines, pattern, description, count=1):
    """Require an instruction-stream fact before emitting the report."""
    expression = re.compile(pattern)
    matches = sum(1 for line in lines if expression.search(line))
    if matches != count:
        raise SystemExit(
            f"unexpected {description}: expected {count} match(es) for "
            f"{pattern!r}, found {matches}"
        )


def direct_calls(elf, symbol):
    """Direct call relocations inside `symbol`, with target names."""
    entry = next(item for item in elf.symbols if item[0] == symbol)
    _, _, _, start, size = entry
    funcs = elf.functions()
    starts = [item[0] for item in funcs]
    text_index = elf.by_name[".text"]
    text_offset = elf.section(".text")[4]
    calls = collections.Counter()
    for target, entries in elf.relocations().items():
        if target != text_index:
            continue
        for offset, (rtype, sym_index, _addend) in entries.items():
            if not start <= offset < start + size:
                continue
            if sym_index >= len(elf.symbols):
                continue
            name, stype, _sshndx, _value, _size = elf.symbols[sym_index]
            # Local functions have STT_FUNC (2); the compiler's x86-64
            # indirect thunks are undefined symbols (STT_NOTYPE, 0), but
            # their relocations are still the call's relocation.
            if stype not in (0, 2) or not name:
                continue
            # Keep the call site's owning function as a sanity check even
            # though the symbol's byte range already establishes it.
            index = bisect.bisect_right(starts, offset) - 1
            if index < 0:
                continue
            owner = funcs[index][2]
            if owner != symbol:
                continue
            calls[name] += 1
    return calls


def indirect_calls(lines):
    """Indirect call sites and the function-pointer load before each."""
    out = []
    for index, line in enumerate(lines):
        thunk = THUNK_RE.search(line)
        if thunk is None:
            continue
        register = thunk.group(1)
        load = None
        # The load feeding the thunk is normally the immediately preceding
        # memory load into that register.  Keep a small window because the
        # compiler may spill unrelated values between the load and call.
        for previous in range(index - 1, max(-1, index - 9), -1):
            match = LOAD_RE.search(lines[previous])
            if match and match.group(3) == register:
                load = (int(match.group(1), 16), match.group(2),
                        lines[previous].strip())
                break
        site = line.strip().split(":", 1)[0]
        out.append((site, register, load))
    return out


def stores_by_constructor(elf):
    """(constructor, slot) -> body, from function-pointer stores."""
    funcs = elf.functions()
    starts = [item[0] for item in funcs]
    text_index = elf.by_name[".text"]
    text_offset = elf.section(".text")[4]
    out = collections.defaultdict(set)
    for target, entries in elf.relocations().items():
        if target != text_index:
            continue
        for offset, (rtype, sym_index, _addend) in entries.items():
            if rtype not in (10, 11) or sym_index >= len(elf.symbols):
                continue
            window = elf.data[text_offset + offset - 7:text_offset + offset]
            # REX.W C7 /0 r/m64, imm32.  REX 0x48 covers the low
            # registers and REX.B (0x49) covers r8..r15.  The common
            # per-chip constructor stores through r8, so accepting only
            # 0x48 would silently omit its conditional slots.
            if len(window) != 7 or window[0] not in (0x48, 0x49) or window[1] != 0xc7:
                continue
            if (window[2] & 0xc0) != 0x80 or (window[2] & 0x07) == 0x04:
                continue
            displacement = struct.unpack_from("<i", window, 3)[0]
            index = bisect.bisect_right(starts, offset) - 1
            if index < 0:
                continue
            start, size, owner = funcs[index]
            if not start <= offset < start + size:
                continue
            name, stype, sshndx, value, _size = elf.symbols[sym_index]
            body = name if stype == 2 and name else None
            if body is None and 0 <= sshndx < len(elf.sections):
                # A section-relative relocation has no function symbol.
                # Resolve its addend to the containing text function.
                candidate = elf.sections[sshndx][1][3] + _addend
                index = bisect.bisect_right(starts, candidate) - 1
                if index >= 0:
                    start, size, function = funcs[index]
                    if start <= candidate < start + size:
                        body = function
            if body is not None:
                out[(owner, displacement)].add(body)
    return out


def graphics_commit_handlers(elf):
    """Class handlers that enter the GRAPHICS commit slot.

    The 470 forms the GRAPHICS control identifier by ORing 0xd334df00 into
    an engine-specific value, passes subcommand 10, and calls chip-HAL slot
    +0x5e8.  These three instruction patterns are distinctive in this
    module and avoid treating every use of the +0x5e8 displacement as an
    engine-context call.
    """
    text = elf.section(".text")
    data = elf.data[text[4]:text[4] + text[5]]
    base = text[3]
    control_ids = (
        bytes.fromhex("81c900df34d3"),  # or $0xd334df00,%ecx
        bytes.fromhex("b900df34d3"),    # mov $0xd334df00,%ecx
    )
    subcommand_10 = bytes.fromhex("41b80a000000")  # mov $0xa,%r8d
    commit_slot = bytes.fromhex("e8050000")          # +0x5e8 displacement
    handlers = []
    for start, size, name in elf.functions():
        body = data[start - base:start - base + size]
        if (any(pattern in body for pattern in control_ids)
                and subcommand_10 in body and commit_slot in body):
            handlers.append(name)
    return sorted(handlers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built 470 nvidia.ko")
    parser.add_argument("--out", default="evidence/Kepler470CommitPath.txt")
    args = parser.parse_args(argv)

    elf = Elf(args.module)
    entry = next(item for item in elf.symbols if item[0] == TARGET)
    _, _, _, start, size = entry
    lines = disassemble(args.module, TARGET)
    direct = direct_calls(elf, TARGET)
    indirect = indirect_calls(lines)
    stores = stores_by_constructor(elf)
    graphics_handlers = graphics_commit_handlers(elf)

    device_self = disassemble(args.module, DEVICE_SELF_INITIALIZER)
    device_slot = disassemble(args.module, DEVICE_SLOT_GETTER)
    device_control = disassemble(args.module, DEVICE_CONTROL_INITIALIZER)
    chip_hal = disassemble(args.module, CHIP_HAL_CONSTRUCTOR)
    offset_map = disassemble(args.module, OFFSET_MAP)
    offset_map_with_sec = disassemble(args.module, OFFSET_MAP_WITH_SEC)
    pointer_encoder = disassemble(args.module, POINTER_ENCODER)
    kepler_d40 = disassemble(args.module, KEPLER_D40_BODY)

    require_regex(
        device_self,
        r"mov\s+%rdi,0xa0\(%rbx\)",
        "the device self pointer at +0xa0",
    )
    require_regex(
        chip_hal,
        r"mov\s+%rbx,0x170\(%rbx\)",
        "the chip-HAL self pointer at +0x170",
    )
    require_regex(
        device_slot,
        r"mov\s+0x21b0\(%rbx\),%rax",
        "the device's control-block pointer at +0x21b0",
        count=2,
    )
    require_regex(
        device_control,
        r"mov\s+%rdi,%r15",
        "the HAL argument preserved by the device-control initializer",
    )
    require_regex(
        device_control,
        r"lea\s+0x2130\(%rbx\),%rax",
        "the embedded device-control block",
    )
    require_regex(
        device_control,
        r"mov\s+%rax,0x21b0\(%rbx\)",
        "the device-control pointer at +0x21b0",
    )
    require_regex(
        device_control,
        r"mov\s+%r15,0x22a0\(%rbx\)",
        "the HAL pointer in the device-control block",
        count=2,
    )
    require_regex(
        offset_map,
        r"cmp\s+\$0xd334df00,%edx",
        "the GRAPHICS descriptor in the offset map",
    )
    require_regex(
        offset_map,
        r"movl\s+\$0x210,\(%rcx\)",
        "the GRAPHICS low context offset",
    )
    require_regex(
        offset_map,
        r"movl\s+\$0x214,\(%r8\)",
        "the GRAPHICS high context offset",
    )
    for descriptor in (
        "0x793ceb01",
        "0x718b3d00",
        "0x793ceb00",
        "0x40446900",
        "0xe97b6c00",
    ):
        require_regex(
            offset_map,
            rf"cmp\s+\${descriptor},%edx",
            f"the {descriptor} descriptor in the offset map",
        )
    require_regex(
        offset_map,
        r"lea\s+0x70661f00\(%rdx\),%eax",
        "the 0x70661f00 descriptor range in the offset map",
    )
    for offset in ("0x220", "0x224"):
        require_regex(
            offset_map_with_sec,
            rf"movl\s+\${offset},",
            f"the {offset} instance offset in the SEC offset map",
        )
    require_regex(
        offset_map_with_sec,
        rf"{re.escape(OFFSET_MAP)}",
        "the SEC offset map's delegation to the common offset map",
    )
    for offset in (
        "0x230", "0x234", "0x240", "0x244", "0x250", "0x254",
        "0x260", "0x264", "0x270", "0x274", "0x290", "0x294",
    ):
        require_regex(
            offset_map,
            rf"movl\s+\${offset},",
            f"the {offset} instance offset in the offset map",
        )
    require_regex(
        pointer_encoder,
        r"and\s+\$0xfffff000,%edx",
        "the context-pointer page mask",
    )
    require_regex(
        pointer_encoder,
        r"and\s+\$0xff,%eax",
        "the context-pointer high-word mask",
    )
    require_regex(
        pointer_encoder,
        r"or\s+\$0x4,%edx",
        "the context-pointer mode bit",
    )
    require_regex(
        kepler_d40,
        r"xor\s+%eax,%eax",
        "the Kepler slot-0xd40 zero return",
    )
    require_regex(
        lines,
        r"mov\s+0x888\(%rsi\),%rax",
        "the offset-map calls in the commit body",
        count=2,
    )
    require_regex(
        lines,
        r"mov\s+0x890\(%rsi\),%rax",
        "the pointer-encoder calls in the commit body",
        count=2,
    )
    require_regex(
        lines,
        r"mov\s+0xd40\(%rsi\),%rax",
        "the slot-0xd40 call in the commit body",
    )
    require_regex(
        lines,
        r"mov\s+\$0xd334df00,%edx",
        "the forced GRAPHICS mapping in the commit body",
    )
    require_regex(
        lines,
        r"add\s+%r13,%rax",
        "the mapped-instance address calculations",
        count=4,
    )
    require_regex(
        lines,
        r"mov\s+%edx,\(%rax\)",
        "the low/high context-pointer stores",
        count=4,
    )

    if stores.get((DEVICE_SLOT_CONSTRUCTOR, 0x338)) != {DEVICE_SLOT_GETTER}:
        raise SystemExit(
            "unexpected device slot +0x338 installer: "
            f"{sorted(stores.get((DEVICE_SLOT_CONSTRUCTOR, 0x338), ()))}"
        )
    if stores.get(("_nv003107rm", 0x890)) != {POINTER_ENCODER}:
        raise SystemExit("unexpected chip-HAL slot +0x890 installer")
    offset_bodies = stores.get(("_nv003107rm", 0x888), set())
    if not {OFFSET_MAP, OFFSET_MAP_WITH_SEC}.issubset(offset_bodies):
        raise SystemExit("the chip-HAL slot +0x888 offset maps were not recovered")
    if KEPLER_D40_BODY not in stores.get(("_nv003105rm", 0xd40), set()):
        raise SystemExit("the Kepler slot-0xd40 body was not recovered")
    if not graphics_handlers:
        raise SystemExit("the GRAPHICS commit control handlers were not recovered")
    if stores.get(("_nv003106rm", GRAPHICS_COMMIT_SLOT)) != {GRAPHICS_COMMIT_BODY}:
        raise SystemExit("the Kepler GRAPHICS commit-slot body was not recovered")

    slots = sorted({load[0] for _, _, load in indirect if load is not None})
    thunks = sum(count for name, count in direct.items()
                 if name.startswith("__x86_indirect_thunk_"))
    direct_names = [name for name in direct
                    if not name.startswith("__x86_indirect_thunk_")]

    out = []
    out.append("The 470's Kepler engine-context commit path")
    out.append("")
    out.append(f"module: {args.module}")
    out.append(f"  sha256: {hashlib.sha256(elf.data).hexdigest()}")
    out.append(f"  target: {TARGET} @ 0x{start:x}, {size} bytes")
    out.append("")
    out.append("=== 1. direct calls ===")
    out.append(f"  direct relocation targets: {len(direct_names)}")
    out.append(f"  indirect-thunk relocation targets: {thunks}")
    out.append("  direct calls:")
    for name, count in sorted(direct.items()):
        if name.startswith("__x86_indirect_thunk_"):
            continue
        out.append(f"    {name:20s} x{count}")
    out.append("")
    out.append("=== 2. indirect calls through function pointers ===")
    out.append("  The target register is loaded from the listed displacement")
    out.append("  immediately before the indirect-thunk call.")
    for site, register, load in indirect:
        if load is None:
            out.append(f"    {site}: thunk {register}, preceding load not recovered")
            continue
        displacement, base, instruction = load
        out.append(f"    {site}: slot +0x{displacement:03x} "
                   f"base %{base}, thunk {register}")
    out.append("")
    out.append("  distinct function-pointer displacements called by this body:")
    out.append("    " + " ".join(f"0x{slot:03x}" for slot in slots))
    out.append("")
    out.append("=== 3. relevant constructor stores at those displacements ===")
    out.append("  constructor         slot    body")
    for constructor in CONSTRUCTORS:
        for slot in slots:
            for body in sorted(stores.get((constructor, slot), ())):
                out.append(f"  {constructor:20s} 0x{slot:03x}  {body}")
    out.append("")
    out.append("=== 4. the owning objects are resolved ===")
    out.append("  device +0xa0")
    out.append(f"    {DEVICE_SELF_INITIALIZER} stores the device pointer in the")
    out.append("    device's own +0xa0 field.  The commit body's first")
    out.append("    `device + 0xa0` load therefore selects the device itself.")
    out.append("")
    out.append("  device slot +0x338")
    out.append(f"    {DEVICE_SLOT_CONSTRUCTOR} installs {DEVICE_SLOT_GETTER} at")
    out.append("    device-table slot +0x338.  That body returns")
    out.append("    `*(device + 0x21b0)`.  Its exceptional fallback uses the")
    out.append("    canonical device's +0x21b0 field when this device is not")
    out.append("    canonical and device +0xac0 is clear.")
    out.append("")
    out.append("  device +0x21b0")
    out.append(f"    {DEVICE_CONTROL_INITIALIZER} sets device +0x21b0 to the")
    out.append("    embedded device-control block at device +0x2130, and")
    out.append("    stores the HAL pointer at device +0x22a0 (control +0x170).")
    out.append("    The commit path therefore reaches the chip HAL as")
    out.append("    `*(device + 0x21b0) + 0x170`.")
    out.append("")
    out.append(f"    {CHIP_HAL_CONSTRUCTOR} constructs the 0x1218-byte chip HAL and")
    out.append("    stores its own pointer at HAL +0x170.  This is the HAL whose")
    out.append("    slots +0x888, +0x890 and +0xd40 the binding path calls.")
    out.append("")
    out.append("=== 5. the exact GRAPHICS context binding ===")
    out.append("  The context-pointer pair is a mapped-instance-memory write,")
    out.append("  not a direct BAR2/RAMIN/RAMFC register write.")
    out.append("")
    out.append("  1. Select the engine-context state and obtain its CPU mapping.")
    out.append("     The chip-HAL slot +0x7f8 body (_nv020410rm) selects the")
    out.append("     per-device state; _nv029593rm maps its backing instance")
    out.append("     memory and returns the mapped address.")
    out.append("")
    out.append("  2. Map the descriptor to the two instance-block offsets.")
    out.append("     For Kepler, chip-HAL slot +0x888 is _nv020226rm.  The")
    out.append("     SEC-capable _nv020227rm variant handles 0x28c40800 itself")
    out.append("     and delegates GRAPHICS to _nv020226rm, so both variants")
    out.append("     give the same GRAPHICS result.  The recovered table is:")
    out.append("")
    out.append("       descriptor    low     high")
    out.append("       0xd334df00    0x210   0x214    GRAPHICS")
    out.append("       0x28c40800    0x220   0x224    (SEC branch)")
    out.append("       0x793ceb00    0x230   0x234")
    out.append("       0x793ceb01    0x240   0x244")
    out.append("       0x718b3d00    0x250   0x254")
    out.append("       0x40446900    0x260   0x264")
    out.append("       0x70661f00..02 0x270   0x274")
    out.append("       0xe97b6c00    0x290   0x294")
    out.append("")
    out.append("  3. Encode the context virtual address.  Chip-HAL slot +0x890")
    out.append("     (_nv020225rm) writes:")
    out.append("")
    out.append("       low  = (va & 0xfffff000) | 0x4")
    out.append("       high = (va >> 32) & 0xff")
    out.append("")
    out.append("  4. Store low, then high, at mapped-instance + offset0 and")
    out.append("     mapped-instance + offset4.  For GRAPHICS those are the")
    out.append("     two 32-bit stores at instance +0x210 and instance +0x214.")
    out.append("     If chip-HAL +0xf6e is nonzero, the body repeats the same")
    out.append("     pair after forcing the 0xd334df00 mapping.")
    out.append("")
    out.append("  5. Invoke the final slot-0xd40 hook.  For Kepler's branch the")
    out.append(f"     installed body is {KEPLER_D40_BODY}: xor eax,eax; ret.")
    out.append("     It performs no register write.")
    out.append("")
    out.append("  The instruction stream contains four low/high stores in this")
    out.append("  body: the descriptor-selected pair and the conditional forced")
    out.append("  GRAPHICS pair.  The two context-pointer words therefore have")
    out.append("  no direct BAR2/RAMIN/RAMFC MMIO store, and the final +0xd40")
    out.append("  hook performs no register write.  This conclusion is bounded")
    out.append("  to the GRAPHICS context-pointer pair and that final hook; it")
    out.append("  does not claim that the complete commit body or all binding")
    out.append("  setup is free of MMIO.")
    out.append("")
    out.append("  Nouveau 6.18.58 corroborates the ownership, offsets and tag")
    out.append("  independently: nvkm/engine/fifo/gk104.c:gk104_ectx_bind writes")
    out.append("  chan->inst at 0x210/0x214 with the context address ORed with 4.")
    out.append("  Nouveau writes the full upper word; the proprietary body's")
    out.append("  explicit 0xff high-word mask is read from the 470 binary.")
    out.append("")
    out.append("=== 6. the RM-control entry into the commit handler ===")
    out.append("  The generic class handlers recovered by the control-id,")
    out.append("  subcommand-10 and chip-HAL slot-+0x5e8 instruction patterns are:")
    for handler in graphics_handlers:
        out.append(f"    {handler}")
    out.append("")
    out.append("  Each forms a GRAPHICS control identifier by ORing")
    out.append("  0xd334df00 into an engine-specific value, passes subcommand 10,")
    out.append(f"  and calls chip-HAL slot +0x{GRAPHICS_COMMIT_SLOT:03x}.  For Kepler")
    out.append(f"  that slot contains {GRAPHICS_COMMIT_BODY}, the body carrying the")
    out.append("  diagnostic name fifoCommitEngineContext_GK104.  This is the")
    out.append("  relevant control entry and handler.  The complete exported")
    out.append("  470 RM-control catalogue is recovered separately in")
    out.append("  evidence/Kepler470RmControlCatalogue.txt.")
    out.append("")
    out.append("=== 7. what this establishes ===")
    out.append("  The relocation-only call graph cannot resolve the indirect")
    out.append("  calls: their relocations name an x86-64 thunk, not the HAL")
    out.append(
        "  body.  The relocation-only graph therefore does not establish "
        "that the path performs no MMIO."
    )
    out.append("  The owner chain and the resolved helper bodies now supply")
    out.append("  the information that the relocation graph lacks.")
    out.append("")
    out.append("  Kepler's GRAPHICS engine-context binding is now exact:")
    out.append("  descriptor 0xd334df00 selects instance offsets 0x210/0x214;")
    out.append("  the context address is encoded as ((va & 0xfffff000) | 4,")
    out.append("  (va >> 32) & 0xff); low is stored before high; and Kepler's")
    out.append("  final slot-0xd40 body is a no-op.  The port must write the")
    out.append("  mapped channel-instance block and cannot substitute a")
    out.append("  RAMIN/RAMFC register sequence for the context-pointer pair.")
    out.append("")

    destination = pathlib.Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(out) + "\n")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
