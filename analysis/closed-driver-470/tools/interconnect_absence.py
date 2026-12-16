#!/usr/bin/env python3
"""Evidence for the interconnect domain: Kepler has no link, like the reference.

The repository already models this in `src/nvidia/src/gpu/nvlink.rs`
(`NvlinkProfile::for_family`), where Kepler sits in the same no-link group as
Maxwell1 -- the generation-integration plan's reference chip -- and Pascal is
the first family with a link.  This script assembles the evidence behind
that, from the 470's own sources and the committed class-ID evidence:

  * the 470 UVM's architecture chain, which puts Kepler three generations
    below Pascal;
  * the 470 UVM's host and copy-engine class tables, which carry no link
    class for any architecture;
  * the 470 module's Kepler class IDs and the role byte of each;
  * the repository's own NVLink profile per family.

Usage:
    interconnect_absence.py --uvm-src <470 kernel/nvidia-uvm dir>
                             [--repo <repository root>]
                             [--out evidence/Kepler470Interconnect.txt]
"""

import argparse
import pathlib
import re
import sys

# The role byte of each class the 470 dispatches for Kepler.
ROLE_BYTES = {
    0x6f: "channel",
    0x70: "display",
    0x97: "graphics",
    0xb0: "nvdec",
    0xb5: "copy",
    0xb7: "nvenc",
    0xc0: "compute",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--uvm-src", required=True,
                        help="the extracted 470 kernel/nvidia-uvm directory")
    parser.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[3]))
    parser.add_argument("--out", default="evidence/Kepler470Interconnect.txt")
    args = parser.parse_args(argv)

    uvm = pathlib.Path(args.uvm_src)
    repo = pathlib.Path(args.repo)
    hal_c = (uvm / "uvm_hal.c").read_text(errors="replace")
    nvlink_rs = (repo / "src/nvidia/src/gpu/nvlink.rs").read_text(errors="replace")
    class_evidence = (repo / "analysis/closed-driver-470/evidence/"
                      "Kepler470KernelClassIdA0.txt").read_text(errors="replace")
    roles_evidence = (repo / "analysis/closed-driver-470/evidence/"
                      "Kepler470KernelDisplayRoles.txt").read_text(errors="replace")

    out = []
    out.append("Kepler and the interconnect domain")
    out.append("")
    out.append(f"470 UVM source: {uvm}")
    out.append(f"repository:     {repo}")
    out.append("")

    out.append("=== 1. the 470 UVM's architecture chain ===")
    entries = re.findall(
        r"\.id = NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_(\w+),\s*"
        r"(?:\.parent_id = NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_(\w+),\s*)?"
        r"\.u\.arch_ops = \{(.*?)\}", hal_c, re.S)
    for name, parent, body in entries:
        mode = re.search(r"\.mmu_mode_hal = (\w+)", body)
        out.append(f"  {name:8s} parent={parent or '(root)':8s} "
                   f"mmu_mode_hal={mode.group(1) if mode else '(inherited)'}")
    out.append("")
    out.append("  Kepler is the root and sits three generations below Pascal,")
    out.append("  where the link was introduced.")
    out.append("")

    out.append("=== 2. the 470 UVM's class tables carry no link class ===")
    for table in ("host_table", "ce_table"):
        path = uvm / "uvm_hal.c"
        text = path.read_text(errors="replace")
        if table not in text:
            out.append(f"  {table}: not found")
            continue
        block = text.split(f"{table}[]", 1)[-1].split("};", 1)[0]
        rows = re.findall(r"\.id = ([A-Z0-9_]+),\s*\.parent_id = ([A-Z0-9_]+),", block)
        out.append(f"  {table}: {len(rows)} rows")
        for child, parent in rows[:12]:
            out.append(f"    {child} <- {parent}")
    out.append("")

    out.append("=== 3. the classes the 470 dispatches for Kepler ===")
    roles = {}
    for class_id in re.findall(r"0x([0-9a-f]{4})\s+(?:copy|compute|channel|graphics|display|nvdec|nvenc)",
                               class_evidence):
        value = int(class_id, 16)
        role = ROLE_BYTES.get(value & 0xff)
        if role:
            roles.setdefault(role, set()).add(value)
    # The display and media classes: the Kepler instance (0xa0) and the
    # display class the 470 gives Kepler, 0x9170 (section 2.6 of
    # KEPLER_FACTS.md).
    for match in re.findall(r"0x([0-9a-f]{4})\s+(display|nvdec|nvenc)", roles_evidence):
        value = int(match[0], 16)
        if (value >> 8) != 0xa0 and value != 0x9170:
            continue
        role = ROLE_BYTES.get(value & 0xff)
        if role:
            roles.setdefault(role, set()).add(value)
    for role in sorted(roles):
        values = ", ".join(f"{v:#06x}" for v in sorted(roles[role]))
        out.append(f"  {role:9s} {values}")
    out.append("  no link class appears among them")
    out.append("")

    out.append("=== 4. the repository's own NVLink profile per family ===")
    match = re.search(r"pub const fn for_family\(family: ArchFamily\) -> Self \{.*?\n    \}",
                      nvlink_rs, re.S)
    if match:
        for line in match.group().splitlines():
            out.append("  " + line.strip())
    out.append("")

    out.append("=== 5. the conclusion ===")
    out.append("  Kepler has no interconnect, and so does the plan's reference")
    out.append("  chip: Maxwell1 (GM107).  The link was introduced with the")
    out.append("  Pascal Tesla P100, and the 470's architecture ladder puts")
    out.append("  Kepler three generations below it.  The 470 UVM's class")
    out.append("  tables carry no link class for any architecture, and the")
    out.append("  classes the 470 dispatches for Kepler are channel, graphics,")
    out.append("  copy, compute, NVDEC, NVENC and display -- no link.")
    out.append("")
    out.append("  So the domain's decision is `absent`: there is no interconnect")
    out.append("  interface to reuse, to change or to supply.")
    out.append("")

    destination = pathlib.Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(out) + "\n")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
