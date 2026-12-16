#!/usr/bin/env python3
"""Extract the R470 Kepler NV_USERMODE_TIME_0/1 BAR0 offsets.

The proprietary path recovered from NVIDIA 470.256.02 is:

    nvUvmInterfaceAddressSpaceCreate
      -> rm_gpu_ops_address_space_create
      -> _nv031530rm
      -> _nv021754rm

_nv021754rm selects one of three timer layouts.  This extractor proves the
call chain, recovers the two architecture comparisons and their branch
order, and extracts all three offset pairs from the module bytes.  The
Kepler conclusion uses the established 470 UVM source's RM architecture
values (GK100=0xe0, GK110=0xf0, GK200=0x100).

The expected module digest is checked by default.  A mismatch can only be
continued with both --allow-unexpected-sha256 and a non-empty
--unexpected-sha256-reason; the exception and its reason are recorded in
the report.

Usage:
    extract_470_usermode_time.py <nvidia.ko> --out <evidence.txt>
"""

import argparse
import hashlib
import pathlib
import re
import struct
import sys


TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

# Reuse the repository's ELF reader rather than duplicating ELF parsing.
from find_kepler_hal_bodies import Elf  # noqa: E402


EXPECTED_SHA256 = "4cb77d9dfb3ce96d9d134bce21fe33007e636c5fae96a13e2d1e12f5d7ba20ac"
R_X86_64_PC32 = 2
R_X86_64_PLT32 = 4

# [S] Established NVIDIA 470 UVM source context (ctrl2080mc.h).  These are
# inputs to the branch conclusion, not values claimed to have been recovered
# from nvidia.ko.
KEPLER_ARCHITECTURES = (
    ("GK100", 0xE0),
    ("GK110", 0xF0),
    ("GK200", 0x100),
)


class ExtractionError(RuntimeError):
    """The module does not contain the exact evidence required."""


def fail(message):
    raise ExtractionError(message)


def require(condition, message):
    if not condition:
        fail(message)


def find_all(blob, needle):
    offsets = []
    start = 0
    while True:
        offset = blob.find(needle, start)
        if offset < 0:
            return offsets
        offsets.append(offset)
        start = offset + 1


def function_bytes(elf, symbol):
    name, stype, shndx, value, size = symbol
    require(stype == 2 and size > 0, f"{name}: required function symbol is missing or has no size")
    require(0 <= shndx < len(elf.sections), f"{name}: invalid section index")
    section_name, header = elf.sections[shndx]
    require(section_name == ".text", f"{name}: expected .text, found {section_name}")
    start = header[4] + value
    blob = elf.data[start:start + size]
    require(len(blob) == size, f"{name}: truncated function bytes")
    return blob


def require_symbol(elf, name):
    matches = [symbol for symbol in elf.symbols
               if symbol[0] == name and symbol[1] == 2 and symbol[4] > 0]
    require(len(matches) == 1,
            f"required function symbol {name}: expected one sized definition, found {len(matches)}")
    return matches[0]


def direct_calls(elf, function, relocations):
    name, _stype, shndx, value, size = function
    blob = function_bytes(elf, function)
    calls = []
    for offset, (rtype, sym_index, addend) in relocations.get(shndx, {}).items():
        if not (value <= offset < value + size):
            continue
        if rtype not in (R_X86_64_PC32, R_X86_64_PLT32):
            continue
        relative = offset - value
        if relative < 1 or blob[relative - 1:relative] != b"\xe8":
            continue
        require(0 <= sym_index < len(elf.symbols), f"{name}: invalid relocation symbol index")
        symbol = elf.symbols[sym_index]
        # For an ET_REL direct call, S + A + 4 is the linked symbol address:
        # named function relocations use (S, -4), while section-relative
        # relocations use (0, target-4).
        target = symbol[3] + addend + 4
        calls.append({
            "offset": relative - 1,
            "relocation_offset": offset,
            "target": target,
            "relocation_symbol": symbol[0],
            "relocation_type": rtype,
        })
    return sorted(calls, key=lambda call: call["offset"])


def require_call_to(caller_name, caller, callee_name, callee, calls):
    matches = [call for call in calls if call["target"] == callee[3]]
    require(len(matches) == 1,
            f"{caller_name}: expected one direct call to {callee_name}, found {len(matches)}")
    return matches[0]


def extract_predicate(elf, symbol):
    """Recover `return architecture > threshold` from the two compare/seta paths."""
    name = symbol[0]
    blob = function_bytes(elf, symbol)
    compare_offsets = find_all(blob, b"\x81\x78\x54")
    seta_offsets = find_all(blob, b"\x0f\x97\xc0")
    require(len(compare_offsets) == 2,
            f"{name}: expected two architecture compares, found {len(compare_offsets)}")
    require(len(seta_offsets) == 2,
            f"{name}: expected two SETA instructions, found {len(seta_offsets)}")

    thresholds = []
    for offset in compare_offsets:
        require(offset + 7 <= len(blob), f"{name}: truncated CMP instruction")
        thresholds.append(struct.unpack_from("<I", blob, offset + 3)[0])
    require(thresholds[0] == thresholds[1],
            f"{name}: fast and fallback paths disagree on the architecture threshold")

    for seta_offset in seta_offsets:
        preceding = [offset for offset in compare_offsets
                     if offset < seta_offset and seta_offset - offset <= 16]
        require(len(preceding) == 1,
                f"{name}: SETA at +0x{seta_offset:x} is not paired with one CMP")

    threshold = thresholds[0]
    encoded = blob[compare_offsets[0]:compare_offsets[0] + 7].hex(" ")
    return {
        "threshold": threshold,
        "field_displacement": 0x54,
        "encoded_compare": encoded,
        "compare_offsets": compare_offsets,
        "seta_offsets": seta_offsets,
    }


def branch_after_predicate(blob, call_offset, caller_name):
    """Decode TEST AL,AL; JE rel after a predicate call."""
    test_offset = call_offset + 5
    require(blob[test_offset:test_offset + 2] == b"\x84\xc0",
            f"{caller_name}: predicate result is not tested with TEST AL,AL")
    require(blob[test_offset + 2:test_offset + 5] == b"\x8b\x55\x18",
            f"{caller_name}: unexpected instructions between predicate result and branch")
    branch_offset = test_offset + 5
    if blob[branch_offset:branch_offset + 2] == b"\x0f\x84":
        displacement = struct.unpack_from("<i", blob, branch_offset + 2)[0]
        branch_size = 6
        encoding = "0f 84"
    elif blob[branch_offset:branch_offset + 1] == b"\x74":
        displacement = struct.unpack_from("<b", blob, branch_offset + 1)[0]
        branch_size = 2
        encoding = "74"
    else:
        fail(f"{caller_name}: expected JE after predicate result, found {blob[branch_offset:branch_offset + 2].hex(' ')}")
    target = branch_offset + branch_size + displacement
    require(0 <= target < len(blob), f"{caller_name}: predicate branch target is outside the function")
    return {
        "test_offset": test_offset,
        "branch_offset": branch_offset,
        "branch_end": branch_offset + branch_size,
        "target": target,
        "encoding": encoding,
    }


def one_pattern(blob, pattern, start, end, description):
    offsets = [offset for offset in find_all(blob, pattern) if start <= offset < end]
    require(len(offsets) == 1,
            f"{description}: expected one matching instruction in +0x{start:x}..+0x{end:x}, found {len(offsets)}")
    return offsets[0]


def extract_layouts(selector_blob, high_branch, low_branch):
    """Extract the three offset pairs from their recovered branch regions."""
    # High predicate true path: virtual-function layout.
    vf_start = high_branch["branch_end"]
    vf_end = high_branch["target"]
    vf_offsets = find_all(selector_blob, b"\x81\xc1")
    vf_offsets = [offset for offset in vf_offsets if vf_start <= offset < vf_end]
    require(len(vf_offsets) == 2,
            f"virtual-function layout: expected two ADD ECX instructions, found {len(vf_offsets)}")
    vf_pair = tuple(struct.unpack_from("<I", selector_blob, offset + 2)[0]
                    for offset in vf_offsets)

    # Low predicate true path: Volta-usermode layout.
    volta_start = low_branch["branch_end"]
    volta_end = low_branch["target"]
    volta0_offset = one_pattern(selector_blob, b"\x48\x83\xe8", volta_start, volta_end,
                                 "Volta-usermode time0")
    volta1_offset = one_pattern(selector_blob, b"\x48\x05", volta_start, volta_end,
                                 "Volta-usermode time1")
    # SUB RAX, imm8 with a negative imm8 is an addition of -imm8.
    volta0 = -struct.unpack_from("<b", selector_blob, volta0_offset + 3)[0]
    volta1 = struct.unpack_from("<I", selector_blob, volta1_offset + 2)[0]
    volta_pair = (volta0, volta1)

    # Low predicate false path: legacy layout.
    legacy_start = low_branch["target"]
    legacy_end = len(selector_blob)
    legacy0_offset = one_pattern(selector_blob, b"\x48\x8d\x88", legacy_start, legacy_end,
                                 "legacy time0")
    legacy1_offset = one_pattern(selector_blob, b"\x48\x05", legacy_start, legacy_end,
                                 "legacy time1")
    legacy0 = struct.unpack_from("<I", selector_blob, legacy0_offset + 3)[0]
    legacy1 = struct.unpack_from("<I", selector_blob, legacy1_offset + 2)[0]
    legacy_pair = (legacy0, legacy1)

    require(vf_pair == (0x30080, 0x30084),
            f"virtual-function layout: extracted unexpected pair {vf_pair!r}")
    require(volta_pair == (0x80, 0x84),
            f"Volta-usermode layout: extracted unexpected pair {volta_pair!r}")
    require(legacy_pair == (0x9400, 0x9410),
            f"legacy layout: extracted unexpected pair {legacy_pair!r}")

    return {
        "vf": {"pair": vf_pair, "offsets": vf_offsets},
        "volta": {"pair": volta_pair, "offsets": (volta0_offset, volta1_offset)},
        "legacy": {"pair": legacy_pair, "offsets": (legacy0_offset, legacy1_offset)},
    }


def modinfo_entries(elf):
    header = elf.section(".modinfo")
    blob = elf.data[header[4]:header[4] + header[5]]
    entries = {}
    for item in blob.split(b"\0"):
        if b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        entries[key.decode("ascii", "replace")] = value.decode("ascii", "replace").strip()
    return entries


def nouveau_corroboration():
    """Check local Nouveau source for GK104's independent legacy timer mapping."""
    roots = sorted(pathlib.Path("/usr/src").glob(
        "linux-*/drivers/gpu/drm/nouveau"))
    for root in roots:
        reg_path = root / "nvkm/subdev/timer/regsnv04.h"
        nv41_path = root / "nvkm/subdev/timer/nv41.c"
        base_path = root / "nvkm/engine/device/base.c"
        try:
            reg_text = reg_path.read_text(encoding="utf-8", errors="replace")
            nv41_text = nv41_path.read_text(encoding="utf-8", errors="replace")
            base_text = base_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not re.search(r"#define\s+NV04_PTIMER_TIME_0\s+0x009400\b", reg_text):
            continue
        if not re.search(r"#define\s+NV04_PTIMER_TIME_1\s+0x009410\b", reg_text):
            continue
        if not re.search(r"\.read\s*=\s*nv04_timer_read\b", nv41_text):
            continue
        if not re.search(r"\.name\s*=\s*\"GK104\"", base_text):
            continue
        if not re.search(r"\.timer\s*=\s*\{[^}]*nv41_timer_new\b", base_text, re.DOTALL):
            continue
        return {
            "registers": reg_path,
            "timer": nv41_path,
            "chipset": base_path,
        }
    return None


def function_line(symbol):
    name, _stype, _shndx, value, size = symbol
    return f"{name} @ 0x{value:x} (size {size}, 0x{size:x})"


def build_report(elf, module_path, digest, digest_state, opt_out_reason, extracted):
    chain = extracted["chain"]
    high = extracted["high_predicate"]
    low = extracted["low_predicate"]
    layouts = extracted["layouts"]
    selector = extracted["selector"]
    selector_blob = extracted["selector_blob"]
    high_branch = extracted["high_branch"]
    low_branch = extracted["low_branch"]

    out = []
    out.append("Kepler 470.256.02 NV_USERMODE_TIME_0/1 BAR0 offsets")
    out.append("=" * 72)
    out.append("")

    out.append("[Target identity]")
    out.append(f"  module path: {module_path}")
    out.append(f"  size: {len(elf.data)} bytes")
    out.append(f"  sha256: {digest}")
    out.append(f"  expected sha256: {EXPECTED_SHA256}")
    out.append(f"  sha256 check: {digest_state}")
    if opt_out_reason:
        out.append(f"  unexpected-digest opt-out reason: {opt_out_reason}")
    modinfo = extracted["modinfo"]
    out.append(f"  .modinfo version: {modinfo.get('version', '(absent)')}")
    out.append(f"  .modinfo srcversion: {modinfo.get('srcversion', '(absent)')}")
    out.append(f"  .modinfo vermagic: {modinfo.get('vermagic', '(absent)')}")
    out.append("")

    out.append("[A] Proprietary call chain recovered from symbols and relocations")
    for label, symbol, call in (
        ("entry", chain["export"], chain["export_call"]),
        ("RM thunk", chain["rm"], chain["rm_call"]),
        ("RM worker", chain["worker"], chain["worker_call"]),
    ):
        out.append(f"  {label:8s} {function_line(symbol)}")
        out.append(f"           direct call at +0x{call['offset']:x} -> 0x{call['target']:x}")
    out.append(f"  selector {function_line(selector)}")
    out.append("")

    out.append("[A] Exact architecture predicates used by _nv021754rm")
    out.append(f"  {chain['high'][0]} @ 0x{chain['high'][3]:x} (size {chain['high'][4]})")
    out.append(f"    CMP dword ptr [RAX+0x{high['field_displacement']:x}], 0x{high['threshold']:x}"
               f"  ({high['encoded_compare']})")
    out.append("    SETA AL; therefore: architecture > 0x%X" % high["threshold"])
    out.append(f"  {chain['low'][0]} @ 0x{chain['low'][3]:x} (size {chain['low'][4]})")
    out.append(f"    CMP dword ptr [RAX+0x{low['field_displacement']:x}], 0x{low['threshold']:x}"
               f"  ({low['encoded_compare']})")
    out.append("    SETA AL; therefore: architecture > 0x%X" % low["threshold"])
    out.append("")

    out.append("[A] Recovered selection order and all three layouts")
    out.append(f"  high predicate call: _nv021754rm+0x{chain['high_call']['offset']:x}")
    out.append(f"    TEST AL,AL; JE ({high_branch['encoding']}) -> +0x{high_branch['target']:x}"
               " (false path)")
    out.append(f"  low predicate call:  _nv021754rm+0x{chain['low_call']['offset']:x}")
    out.append(f"    TEST AL,AL; JE ({low_branch['encoding']}) -> +0x{low_branch['target']:x}"
               " (false path)")
    vf0, vf1 = layouts["vf"]["pair"]
    out.append(f"    if architecture > 0x{high['threshold']:x}: virtual-function timer"
               f" offsets 0x{vf0:x}, 0x{vf1:x}")
    volta0, volta1 = layouts["volta"]["pair"]
    out.append(f"    else if architecture > 0x{low['threshold']:x}: Volta-usermode timer"
               f" offsets +0x{volta0:x}, +0x{volta1:x}")
    legacy0, legacy1 = layouts["legacy"]["pair"]
    out.append(f"    else: legacy BAR0 timer offsets 0x{legacy0:x}, 0x{legacy1:x}")
    out.append("  legacy instruction evidence:")
    out.append(f"    +0x{layouts['legacy']['offsets'][0]:x}: 48 8d 88"
               f" {selector_blob[layouts['legacy']['offsets'][0] + 3:layouts['legacy']['offsets'][0] + 7].hex(' ')}"
               "  (LEA RCX,[RAX+0x9400])")
    out.append(f"    +0x{layouts['legacy']['offsets'][1]:x}: 48 05"
               f" {selector_blob[layouts['legacy']['offsets'][1] + 2:layouts['legacy']['offsets'][1] + 6].hex(' ')}"
               "  (ADD RAX,0x9410)")
    out.append("")

    out.append("[S] Kepler architecture inputs and branch conclusion")
    out.append("  Established NVIDIA 470 UVM source (ctrl2080mc.h):")
    for name, architecture in KEPLER_ARCHITECTURES:
        out.append(f"    {name}: 0x{architecture:x}")
    out.append(f"  Every listed Kepler architecture is <= 0x{low['threshold']:x}; therefore")
    out.append(f"  architecture > 0x{high['threshold']:x} is false and")
    out.append(f"  architecture > 0x{low['threshold']:x} is false.")
    out.append("  Selected branch: legacy.")
    out.append(f"  Kepler NV_USERMODE_TIME_0: BAR0 base + 0x{legacy0:x}")
    out.append(f"  Kepler NV_USERMODE_TIME_1: BAR0 base + 0x{legacy1:x}")
    out.append("")

    out.append("[S-independent] Corroboration only (not the proprietary oracle)")
    nouveau = nouveau_corroboration()
    if nouveau is None:
        out.append("  No local Nouveau GK104 legacy-timer mapping was found;")
        out.append("  no independent Nouveau corroboration is asserted.")
    else:
        out.append(f"  GK104 chipset: {nouveau['chipset']}")
        out.append(f"  timer body:   {nouveau['timer']}")
        out.append(f"  registers:    {nouveau['registers']}")
        out.append("  Nouveau's GK104 chipset selects nv41_timer_new; its read path uses")
        out.append("  nv04_timer_read, whose NV04_PTIMER_TIME_0/1 constants are 0x9400/0x9410.")
        out.append("  This independently corroborates the legacy BAR0 pair, but the proprietary")
        out.append("  470 branch above remains the parity oracle.")
    out.append("")

    out.append("[Extraction method]")
    out.append("  ELF symbols, relocations, sections, and bytes: imported Elf helper from")
    out.append("  analysis/closed-driver-470/tools/find_kepler_hal_bodies.py")
    out.append("  Static extraction only: no network, module loading, GPU access, or hardware run.")
    return "\n".join(out) + "\n"


def extract(elf):
    relocations = elf.relocations()
    symbols = {
        "export": require_symbol(elf, "nvUvmInterfaceAddressSpaceCreate"),
        "rm": require_symbol(elf, "rm_gpu_ops_address_space_create"),
        "worker": require_symbol(elf, "_nv031530rm"),
        "selector": require_symbol(elf, "_nv021754rm"),
        "high": require_symbol(elf, "_nv028464rm"),
        "low": require_symbol(elf, "_nv028465rm"),
    }

    export_calls = direct_calls(elf, symbols["export"], relocations)
    rm_calls = direct_calls(elf, symbols["rm"], relocations)
    worker_calls = direct_calls(elf, symbols["worker"], relocations)
    selector_calls = direct_calls(elf, symbols["selector"], relocations)

    export_call = require_call_to("nvUvmInterfaceAddressSpaceCreate", symbols["export"],
                                  "rm_gpu_ops_address_space_create", symbols["rm"], export_calls)
    rm_call = require_call_to("rm_gpu_ops_address_space_create", symbols["rm"],
                              "_nv031530rm", symbols["worker"], rm_calls)
    worker_call = require_call_to("_nv031530rm", symbols["worker"],
                                 "_nv021754rm", symbols["selector"], worker_calls)
    high_call = require_call_to("_nv021754rm", symbols["selector"],
                                "_nv028464rm", symbols["high"], selector_calls)
    low_call = require_call_to("_nv021754rm", symbols["selector"],
                               "_nv028465rm", symbols["low"], selector_calls)
    require(high_call["offset"] < low_call["offset"],
            "_nv021754rm: expected the >0x15f predicate to be evaluated first")

    high_predicate = extract_predicate(elf, symbols["high"])
    low_predicate = extract_predicate(elf, symbols["low"])
    require(high_predicate["threshold"] == 0x15F,
            f"_nv028464rm: extracted threshold 0x{high_predicate['threshold']:x}, expected 0x15f")
    require(low_predicate["threshold"] == 0x13F,
            f"_nv028465rm: extracted threshold 0x{low_predicate['threshold']:x}, expected 0x13f")

    selector_blob = function_bytes(elf, symbols["selector"])
    high_branch = branch_after_predicate(selector_blob, high_call["offset"], "_nv021754rm")
    low_branch = branch_after_predicate(selector_blob, low_call["offset"], "_nv021754rm")
    require(high_branch["target"] <= low_call["offset"] <= high_branch["target"] + 16,
            "_nv021754rm: high-predicate false branch does not lead to the low predicate")
    require(low_branch["target"] > low_call["offset"],
            "_nv021754rm: low-predicate false branch is not a later legacy block")

    layouts = extract_layouts(selector_blob, high_branch, low_branch)
    require(all(architecture <= low_predicate["threshold"]
                for _name, architecture in KEPLER_ARCHITECTURES),
            "established Kepler architecture constants do not select the legacy branch")

    return {
        "chain": {
            "export": symbols["export"],
            "rm": symbols["rm"],
            "worker": symbols["worker"],
            "selector": symbols["selector"],
            "high": symbols["high"],
            "low": symbols["low"],
            "export_call": export_call,
            "rm_call": rm_call,
            "worker_call": worker_call,
            "high_call": high_call,
            "low_call": low_call,
        },
        "high_predicate": high_predicate,
        "low_predicate": low_predicate,
        "high_branch": high_branch,
        "low_branch": low_branch,
        "layouts": layouts,
        "selector": symbols["selector"],
        "selector_blob": selector_blob,
        "modinfo": modinfo_entries(elf),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="the built NVIDIA 470.256.02 nvidia.ko")
    parser.add_argument("--out", required=True, help="evidence report to write")
    parser.add_argument("--allow-unexpected-sha256", action="store_true",
                        help="continue after a digest mismatch (also requires a reason)")
    parser.add_argument("--unexpected-sha256-reason",
                        help="non-empty justification for an unexpected digest")
    args = parser.parse_args(argv)

    try:
        module_path = pathlib.Path(args.module)
        require(module_path.is_file(), f"module not found: {module_path}")
        try:
            elf = Elf(module_path)
        except SystemExit as error:
            fail(str(error))

        digest = hashlib.sha256(elf.data).hexdigest()
        opt_out_reason = (args.unexpected_sha256_reason or "").strip()
        if args.unexpected_sha256_reason and not args.allow_unexpected_sha256:
            fail("--unexpected-sha256-reason requires --allow-unexpected-sha256")
        if digest != EXPECTED_SHA256:
            require(args.allow_unexpected_sha256,
                    f"sha256 mismatch: expected {EXPECTED_SHA256}, got {digest}; "
                    "use --allow-unexpected-sha256 with --unexpected-sha256-reason to continue")
            require(opt_out_reason,
                    "--allow-unexpected-sha256 requires a non-empty --unexpected-sha256-reason")
            digest_state = "MISMATCH (explicitly allowed; see reason below)"
        else:
            digest_state = "MATCH"
            if args.allow_unexpected_sha256 and not opt_out_reason:
                fail("--allow-unexpected-sha256 was supplied without --unexpected-sha256-reason")
            opt_out_reason = ""

        extracted = extract(elf)
        report = build_report(elf, args.module, digest, digest_state, opt_out_reason, extracted)
        destination = pathlib.Path(args.out)
        require(destination.resolve() != module_path.resolve(),
                "--out must not overwrite the input module")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
        print(f"wrote {destination}")
        return 0
    except ExtractionError as error:
        print(f"extract_470_usermode_time.py: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
