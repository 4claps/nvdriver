#!/usr/bin/env python3
"""Summarize an mmiotrace capture of the original driver for one GPU.

Input is the text written by tools/capture_original_mmiotrace.py. The tracer
logs mappings and every access through them:

  MAP <time> <id> <phys> <virt> <len> <pc> <pid>
  R|W <width> <time> <id> <phys> <value> <pc> <pid>
  UNKNOWN <time> <id> <phys> <b0>,<b1>,<b2> <pc> <pid>
  UNMAP <time> <id> <pc> <pid>
  MARK <time> <text>

This tool attributes each access to a BAR of the given PCI function, splits
BAR0 into register blocks and reports, per phase between the capture's
markers: access counts, the order in which blocks were first written, and the
first writes of each block. Accesses the tracer could not decode (UNKNOWN: an
address and three opcode bytes but no width or value, e.g. `rep movsb` copies on
CPUs with FSRM/ERMS) and malformed records are counted per phase and BAR under
"incomplete" and in total under "incomplete_accesses", next to the kernel's own
lost-event count: a phase with such accesses is not a complete record of what the
driver did. With --find it looks for a register sequence such
as "r:200 w:200:fffffffe" in BAR0 order. Pass --resource-file with the PCI resource map saved alongside
the trace to analyze it away from the capture host.
"""
import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path
import re

# BAR0 blocks by first offset. Three labels are kept for continuity with earlier
# reports but are wrong for a GV100: 0x9a0000 is FBPA and the FB Falcon,
# 0x120000 is the PRI hub, and 0x140000-0x17ffff is LTC. See
# reports/original-trace-b3-segment-map.json (block_label_notes).
BLOCKS = ((0x000000, "PMC"), (0x001000, "PBUS"), (0x002000, "PFIFO"), (0x009000, "PTIMER"),
          (0x00a000, "PCOUNTER"), (0x00d000, "PGPIO"), (0x00e000, "PPWR/I2C"), (0x010000, "PRM"),
          (0x020000, "PTHERM"), (0x021000, "PFUSE"), (0x022000, "PTOP"), (0x040000, "PPBDMA"),
          (0x070000, "PFLUSH"), (0x084000, "PNVDEC"), (0x087000, "PSEC"), (0x088000, "PCFG"),
          (0x08a000, "PXVE"), (0x100000, "PFB"), (0x101000, "PSTRAPS"), (0x104000, "PCOPY"),
          (0x10a000, "PPMU"), (0x10f000, "PFBPA"), (0x110000, "PFBPA"), (0x120000, "PLTCG"),
          (0x130000, "PCLOCK/PTRIM"), (0x180000, "PPERF"), (0x1c0000, "PNVENC"),
          (0x300000, "PROM"), (0x400000, "PGRAPH"), (0x409000, "FECS"), (0x40a000, "PGRAPH"),
          (0x41a000, "GPCCS"), (0x41b000, "PGRAPH"), (0x600000, "PDISP"), (0x700000, "PRAMIN"),
          (0x800000, "USERD/PFIFO-CH"), (0x9a0000, "PNVLINK"), (0xa00000, "IOCTRL"),
          (0xb80000, "PMMU-FAULT"))


def block(offset):
    name = "?"
    for first, label in BLOCKS:
        if offset >= first:
            name = label
    return name


def bars(pci, *, resource_file=None):
    # linux/ioport.h: the resource type lives in bits 8..12 of the flags.
    type_mask, memory = 0x1f00, 0x0200
    disabled, unset = 0x10000000, 0x20000000
    ranges = []
    path = resource_file if resource_file is not None else Path("/sys/bus/pci/devices") / pci / "resource"
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise SystemExit(f"cannot read PCI resource map {path}: {error}")
    for index, line in enumerate(lines[:6]):
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            start, end, flags = (int(field, 16) for field in parts[:3])
        except ValueError:
            continue
        if end > start and flags & type_mask == memory and not flags & (disabled | unset):
            ranges.append((index, start, end))
    return ranges


def bar_of(ranges, address):
    """(BAR index, offset) of an address inside one of the function's BARs, else None."""
    for index, start, end in ranges:
        if start <= address <= end:
            return index, address - start
    return None


def parse(path, ranges):
    """Yield (phase, kind, bar, offset, width, value) for accesses to the function.

    For an UNKNOWN access, width is None and value is the opcode-byte text.
    """
    phase = "before-first-marker"
    try:
        stream = open(path, errors="replace")
    except OSError as error:
        raise SystemExit(f"cannot open trace {path}: {error}")
    with stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "MARK":
                message = " ".join(fields[2:])
                loss = re.fullmatch(r"Lost ([0-9]+) events\.", message)
                if fields[1:2] == ["0.000000"] and loss:
                    yield phase, "LOST", None, None, None, int(loss[1])
                    continue
                phase = message
                yield phase, "MARK", None, None, None, None
            elif fields[0] == "UNKNOWN":
                # UNKNOWN <time> <id> <phys> <b0>,<b1>,<b2> <pc> <pid>: an access the tracer
                # could not decode; the address is known, the width and value are not.
                try:
                    address = int(fields[3], 16)
                except (IndexError, ValueError):
                    yield phase, "MALFORMED", None, None, None, None
                    continue
                matched_bar = bar_of(ranges, address)
                if matched_bar is not None:
                    opcode = fields[4] if len(fields) > 4 else "?"
                    yield phase, "UNKNOWN", matched_bar[0], matched_bar[1], None, opcode
            elif fields[0] in ("R", "W"):
                if len(fields) < 5:
                    yield phase, "MALFORMED", None, None, None, None
                    continue
                try:
                    address = int(fields[4], 16)
                except ValueError:
                    yield phase, "MALFORMED", None, None, None, None
                    continue
                matched_bar = bar_of(ranges, address)
                if matched_bar is None:
                    continue
                bar_idx, bar_off = matched_bar
                if len(fields) < 6:
                    yield phase, "MALFORMED", bar_idx, bar_off, None, None
                    continue
                try:
                    width = int(fields[1])
                    value = int(fields[5], 16)
                except ValueError:
                    yield phase, "MALFORMED", bar_idx, bar_off, None, None
                    continue
                yield (phase, fields[0], bar_idx, bar_off, width, value)


def summarize(path, pci, first_writes, *, resource_file=None):
    ranges = bars(pci, resource_file=resource_file)
    phases = OrderedDict()
    lost_events = 0
    incomplete = Counter()
    unknown_opcodes = Counter()
    for phase, kind, bar, offset, _width, value in parse(path, ranges):
        if kind == "LOST":
            lost_events += value
            continue
        entry = phases.setdefault(phase, {"reads": Counter(), "writes": Counter(),
                                          "write_order": [], "first_writes": OrderedDict(),
                                          "other_bars": Counter(), "incomplete": Counter()})
        if kind in ("MALFORMED", "UNKNOWN"):
            where = "unattributed" if bar is None else f"BAR{bar}"
            entry["incomplete"][f"{where} {kind}"] += 1
            incomplete["malformed" if kind == "MALFORMED" else "unknown_opcode"] += 1
            if kind == "UNKNOWN":
                unknown_opcodes[value] += 1
            continue
        if kind == "MARK":
            continue
        if bar != 0:
            entry["other_bars"][f"BAR{bar} {kind}"] += 1
            continue
        name = block(offset)
        entry["reads" if kind == "R" else "writes"][name] += 1
        if kind == "W":
            if name not in entry["write_order"]:
                entry["write_order"].append(name)
            kept = entry["first_writes"].setdefault(name, [])
            if len(kept) < first_writes:
                kept.append(f"{offset:06x}={value:08x}")
    return {"pci": pci, "trace": str(path), "reported_lost_events": lost_events,
            "incomplete_accesses": {"unknown_opcode": incomplete["unknown_opcode"],
                                    "malformed": incomplete["malformed"]},
            "unknown_opcodes": dict(unknown_opcodes),
            "bars": [f"BAR{i} {s:#x}-{e:#x}" for i, s, e in ranges],
            "phases": {phase: {"reads": dict(entry["reads"]), "writes": dict(entry["writes"]),
                               "block_first_write_order": entry["write_order"],
                               "first_writes": entry["first_writes"],
                               "other_bars": dict(entry["other_bars"]),
                               "incomplete": dict(entry["incomplete"])}
                       for phase, entry in phases.items()}}


def find(path, pci, pattern, *, resource_file=None):
    """Positions where consecutive BAR0 accesses match tokens like r:200 or w:200:fffffffe."""
    wanted = []
    for token in pattern.split():
        match = re.fullmatch(r"([rw]):([0-9a-f]+)(?::([0-9a-f]+))?", token, re.IGNORECASE)
        if not match:
            raise SystemExit(f"bad token {token}")
        wanted.append((match[1].upper(), int(match[2], 16),
                       None if match[3] is None else int(match[3], 16)))
    if not wanted:
        raise SystemExit("empty --find pattern")
    window, hits, position = [], [], 0
    for phase, kind, bar, offset, _width, value in parse(path, bars(pci, resource_file=resource_file)):
        if kind in ("MALFORMED", "LOST", "UNKNOWN"):
            if bar in (None, 0):
                window.clear()
            continue
        if kind == "MARK" or bar != 0:
            continue
        window.append((kind, offset, value, phase, position))
        position += 1
        if len(window) > len(wanted):
            window.pop(0)
        if len(window) == len(wanted) and all(
                kind == want[0] and offset == want[1] and (want[2] is None or value == want[2])
                for (kind, offset, value, _phase, _index), want in zip(window, wanted)):
            hits.append({"bar0_access_index": window[0][4], "phase": window[0][3],
                         "values": [f"{entry[2]:08x}" for entry in window]})
    return hits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--pci", required=True)
    parser.add_argument("--resource-file", type=Path,
                        help="PCI resource map saved on the capture host; defaults to the local map")
    parser.add_argument("--first-writes", type=int, default=16)
    parser.add_argument("--find")
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.first_writes < 0:
        parser.error("--first-writes must be non-negative")
    if arguments.find is not None:
        result = {"pattern": arguments.find, "hits": find(
            arguments.trace, arguments.pci, arguments.find, resource_file=arguments.resource_file,
        )}
    else:
        result = summarize(arguments.trace, arguments.pci, arguments.first_writes,
                           resource_file=arguments.resource_file)
    text = json.dumps(result, indent=1) + "\n"
    if arguments.out:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
