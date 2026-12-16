#!/usr/bin/env python3
"""Check that every class ID claimed for Kepler is present in the evidence.

The Kepler class IDs are the load-bearing numbers of the whole Kepler effort:
they decide what the driver constructs.  This script re-reads the committed
evidence files and confirms that each claimed ID really occurs there, and
that the controlled comparison against the 580 table holds for the
architectures both drivers support.

Usage:
    verify_kepler_claims.py [evidence-dir]
"""

import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"

# The Kepler primary class quad, and where each value must appear.
KEPLER = {
    "compute": ("0xa0c0", "Kepler470KernelClassIdA0.txt"),
    "graphics": ("0xa097", "Kepler470KernelClassIdA0.txt"),
    "channel": ("0xa06f", "Kepler470KernelClassIdA0.txt"),
    "copy": ("0xa0b5", "Kepler470KernelClassIdA0.txt"),
}

# The controlled comparison: the architectures 470 and 580 share, with the
# class quad the 470 kernel module yields and the quad the 580 repository
# already records.
SHARED = {
    "b0": ("0xb0c0", "0xb097", "0xb06f", "0xb0b5"),
    "c0": ("0xc0c0", "0xc097", "0xc06f", "0xc0b5"),
    "c3": ("0xc3c0", "0xc397", "0xc36f", "0xc3b5"),
}

# The 580 table in src/nvidia/src/gpu/chip_arch.rs.  Pascal has two rows
# (GP100 on implementation 0, GP102+ otherwise), so the check names the
# match-arm discriminator as well.
REPO_580 = {
    "Maxwell1": ("0xb0c0", "0xb097", "0xb06f", "0xb0b5"),
    "Pascal:0": ("0xc0c0", "0xc097", "0xc06f", "0xc0b5"),
    "Pascal:!0": ("0xc1c0", "0xc197", "0xc06f", "0xc1b5"),
    "Volta": ("0xc3c0", "0xc397", "0xc36f", "0xc3b5"),
}

# The shared MMU V1 conclusion.  The forbidden strings are the old, false
# synthesis which claimed that Kepler had one level and Maxwell had 16-byte
# entries.  The verifier must reject that claim rather than merely accepting
# whatever the current generator happens to emit.
MMU_REQUIRED = (
    "geometry:   the same.",
    "two-level (depth 0 PDE, depth 1 PTE)",
    "use 8-byte entries, and have a 40-bit VA",
    "PDE construction:  the same.",
    "PTE construction:  the same.",
    "GM000 (Maxwell1) and GM200 (Maxwell2) inherit",
    "Kepler's mmu_mode_hal",
    "repository format tag: MmuFormat::Ver1",
    "it is not a claim about a separate formal NVIDIA GMMU",
    "plan decision:     `reuse`, with interface [1, 0]",
    "normalized source bodies match: yes",
)
MMU_FORBIDDEN = (
    "geometry:   different.",
    "one level with 8-byte entries",
    "two levels with 16-byte entries",
    "different implementation.",
    "MmuFormat::Ver0",
)


def read(name):
    path = EVIDENCE / name
    if not path.is_file():
        return ""
    return path.read_text(errors="replace")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    evidence_dir = pathlib.Path(argv[0]) if argv else EVIDENCE

    failures = []

    # 1. Every Kepler class ID must occur in the committed evidence.
    for role, (value, filename) in KEPLER.items():
        text = read(filename)
        if value not in text:
            failures.append(f"Kepler {role} {value} not found in {filename}")
        else:
            print(f"ok  Kepler {role:<9} {value}  <- {filename}")

    # The channel class must also appear in the UVM's own host_table and in
    # the symbol name that spells it.
    uvm = read("Kepler470UvmHalTables.txt")
    for value in ("0xa06f", "0xa0b5"):
        if value not in uvm:
            failures.append(f"{value} not found in Kepler470UvmHalTables.txt")
        else:
            print(f"ok  UVM tables   {value}")

    arch = read("Kepler470UvmArchTable.txt")
    if "uvm_hal_kepler_host_wait_for_idle_a06f" not in arch:
        failures.append("symbol-name evidence for the Kepler channel class is missing")
    else:
        print("ok  UVM symbol   uvm_hal_kepler_host_wait_for_idle_a06f")

    # 2. The controlled comparison must hold: the 470 kernel module's quads
    #    for the shared architectures have to equal the 580 repository's.
    for instance, quad in SHARED.items():
        filename = f"Kepler470KernelClassId{instance}.txt"
        text = read(filename)
        for value in quad:
            if value not in text:
                failures.append(f"{value} (470 {instance}) not found in {filename}")
        print(f"ok  470 {instance:<3} quad {' '.join(quad)}")

    repo = (ROOT.parents[1] / "src/nvidia/src/gpu/chip_arch.rs").read_text()

    def primary_row(family):
        """The `PrimaryClasses::new(...)` arguments of a family's match arm.

        A family may have more than one row (Pascal splits GP100 from
        GP102+), so the caller names the implementation discriminator as
        `Family:0` or `Family:!0`.
        """
        if ":" in family:
            family, impl = family.split(":", 1)
            disc = "0" if impl == "0" else "_"
            pattern = (
                rf"\(ArchFamily::{family},\s*{disc}\)\s*=>\s*PrimaryClasses::new\(([^)]*)\)"
            )
        else:
            pattern = (
                rf"\(ArchFamily::{family},\s*_\)\s*=>\s*PrimaryClasses::new\(([^)]*)\)"
            )
        match = re.search(pattern, repo)
        if match is None:
            return None
        return tuple(
            f"0x{int(x, 0):04x}"
            for x in re.findall(r"0x[0-9a-fA-F]+", match.group(1))
        )

    for family, quad in REPO_580.items():
        found = primary_row(family)
        if found is None:
            failures.append(f"no primary_classes row for {family} in chip_arch.rs")
            continue
        if found != quad:
            failures.append(f"{family} in chip_arch.rs is {found}, expected {quad}")
        else:
            print(f"ok  580 {family:<9} quad {' '.join(quad)}")

    # 3. The Kepler class sets must preserve the per-chip 470 IDs.
    kepler_rows = {
        "GenerationA": ("0xa0c0", "0xa097", "0xa06f", "0xa0b5"),
        "GenerationB": ("0xa1c0", "0xa197", "0xa16f", "0xa0b5"),
        "GenerationBWithGenerationAChannel": ("0xa1c0", "0xa197", "0xa06f", "0xa0b5"),
    }
    for class_set, expected in kepler_rows.items():
        match = re.search(
            rf"KeplerClassSet::{class_set}\s*=>\s*"
            r"(?:\{\s*)?PrimaryClasses::new\(([^)]*)\)",
            repo,
        )
        if match is None:
            failures.append(f"no {class_set} Kepler class row in chip_arch.rs")
            continue
        found = tuple(
            f"0x{int(x, 0):04x}"
            for x in re.findall(r"0x[0-9a-fA-F]+", match.group(1))
        )
        if found != expected:
            failures.append(
                f"{class_set} Kepler class row in chip_arch.rs is {found}, expected {expected}"
            )
        else:
            print(f"ok  repo Kepler {class_set:<34} quad {' '.join(expected)}")

    per_chip_classes = read("Kepler470PerChipClasses.txt")
    for expected in (
        "B with A channel   GK208B    0xa1c0  0xa197   0xa06f   0xa0b5",
        "B (GK110):         compute 0xa1c0, graphics 0xa197, channel 0xa16f, copy 0xa0b5",
        "B/A-channel (GK208B/GK208):",
        "A:                 compute 0xa0c0, graphics 0xa097, channel 0xa06f, copy 0xa0b5",
        "DISP021X: display 0x9170, base 0x917c, core 0x917d",
        "DISP022X: display 0x9270, base 0x927c, core 0x927d",
        "0f4e7318f75010da2a1c7a257813775245e1072ff8800c825f8dee0edeab5784",
        "0b542b02e17d6cd59e3676ce270ed6bbefdea6fc33d9ff041f268ac26f13e65d",
    ):
        if expected not in per_chip_classes:
            failures.append(f"the per-chip Kepler class evidence is missing: {expected}")
    if not failures:
        print("ok  per-chip classes A/B/GK208 and DISP021X/DISP022X")

    # 4. The 470's per-chip HAL table.  It has 142 populated 8-byte slots at
    #    irregular displacements; the displacement is NOT the legacy
    #    PMC_BOOT_0 architecture value (an earlier version of this file
    #    asserted that it was, and the evidence refutes it).
    tables = read("Kepler470HalBodies.txt")
    slots = re.findall(r"slot 0x([0-9a-f]{3}) \(index\s+\d+\)\s+->\s+(_nv\d+rm)", tables)
    if len(slots) != 142:
        failures.append(f"the per-chip table has {len(slots)} populated slots, expected 142")
    else:
        print("ok  470 per-chip table  142 populated 8-byte slots")
    irregular = [slot for slot in slots if int(slot[0], 16) % 0x10]
    if len(irregular) < 50:
        failures.append(
            "the per-chip table's slot displacements are all multiples of 0x10, "
            "so this evidence cannot refute the architecture-value reading"
        )
    else:
        print(f"ok  470 per-chip table  {len(irregular)} slots are not architecture values")

    # 5. Kepler's HAL surface: every per-chip name resolves to exactly one
    #    body function, with its address and size.
    names = re.findall(r"^  (_?[A-Za-z][A-Za-z0-9_]*_(?:GK104|GK110))$", tables, re.M)
    if len(names) != 46:
        failures.append(f"the Kepler HAL surface has {len(names)} names, expected 46")
    else:
        print("ok  Kepler HAL surface  46 names (41 GK104, 5 GK110)")
    bodies = re.findall(r"^    (_nv\d+rm) @ 0x([0-9a-f]+) \(size (\d+)\)", tables, re.M)
    if len(bodies) != len(names):
        failures.append(
            f"{len(bodies)} HAL bodies for {len(names)} Kepler names; each name must "
            "resolve to exactly one body"
        )
    else:
        print(f"ok  Kepler HAL bodies   {len(bodies)} bodies, one per name")
    for expected in ("busCreateFbSegment_GK104", "flcnLoadUcode_GK104",
                     "rcWatchdog_GK104", "lpwrInitializeDoublePrecisionState_GK110"):
        if expected not in names:
            failures.append(f"{expected} is missing from the Kepler HAL surface")
    print("ok  Kepler HAL surface  bus / flcn / rc / lpwr representatives present")

    # 5b. The chip HAL structure's slot map: the module writes 880 slots, the
    #     common table fills 142 of them, and Kepler overrides 32.
    offsets = re.search(
        r"offsets the module writes a function pointer at, in total: (\d+)", tables)
    common = re.search(r"offsets the common table fills: (\d+)", tables)
    unwritten = re.search(r"common-table offsets no code writes: (\d+)", tables)
    kepler = re.search(r"offsets Kepler installs a body into: (\d+)", tables)
    replaced = re.search(r"of which replace a common implementation: (\d+)", tables)
    own = re.search(r"of which are Kepler's own: (\d+)", tables)
    if not all((offsets, common, unwritten, kepler, replaced, own)):
        failures.append("the HAL slot map is missing from the evidence")
    else:
        if int(offsets.group(1)) != 880:
            failures.append(
                f"the module writes function pointers at {offsets.group(1)} offsets, "
                "expected 880")
        if int(common.group(1)) != 142:
            failures.append(
                f"the common table fills {common.group(1)} slots, expected 142")
        if int(unwritten.group(1)) != 0:
            failures.append(
                f"{unwritten.group(1)} common-table offsets are never written by code")
        if int(kepler.group(1)) != 32:
            failures.append(
                f"Kepler installs {kepler.group(1)} bodies, expected 32")
        if int(replaced.group(1)) != 19 or int(own.group(1)) != 13:
            failures.append(
                f"Kepler's split is {replaced.group(1)} replacing and {own.group(1)} "
                "its own, expected 19 and 13")
        if not failures:
            print("ok  HAL layout          142 common slots, 32 Kepler bodies "
                  "(19 replacing, 13 its own)")

    # 6. The 470 supported-chip table: Kepler at boot42 architecture 0x10,
    #    implementation 8 (GK208) and 6 (GK208B).
    chip_table = read("Kepler470ChipTable.txt")
    kepler_rows = re.findall(r"row\s+\d+:\s+arch=0x10\s+impl=0x([0-9a-f]+)", chip_table)
    if sorted(kepler_rows) != ["6", "8"]:
        failures.append(
            f"the 470 chip table's Kepler rows are {kepler_rows}, expected ['6', '8']"
        )
    else:
        print("ok  470 chip table  arch 0x10 impl 6, 8 (GK208B, GK208)")

    # 7. The three Kepler architecture values: GK100, GK110 and GK200 sit at
    #    chip-tuple architectures 0x0e, 0x0f and 0x10, and the legacy boot0
    #    field carries the same family value scaled by 16.
    if "0x0e..=0x10 => Some(Self::Kepler)" not in repo:
        failures.append(
            "the repository's boot42 decoder does not map 0x0e..=0x10 to Kepler"
        )
    else:
        print("ok  repo boot42  0x0e..=0x10 => Kepler (GK100/GK110/GK200)")

    if "0x0e0..=0x10f => Some(Self::Kepler)" not in repo:
        failures.append("the repository's boot0 decoder does not map 0x0e0..=0x10f to Kepler")
    else:
        print("ok  repo boot0   0x0e0..=0x10f => Kepler")

    # 8. The firmware consumers: the open stack's per-chip firmware names
    #    must be exactly the eight images the directory provides.
    consumers = read("Kepler470FirmwareConsumers.txt")
    for name in ("fecs_inst", "fecs_data", "gpccs_inst", "gpccs_data",
                 "sw_bundle_init", "sw_ctx", "sw_method_init", "sw_nonctx"):
        if f"    {name}  <-- per-chip firmware" not in consumers:
            failures.append(f"{name} is missing from the firmware consumers evidence")
    if "the two sets are the same" not in consumers:
        failures.append(
            "the open stack's firmware names and the provided images are not the same set")
    if not failures:
        print("ok  firmware       the open stack's 8 names match the directory")

    # 9. The 470's own chip-tuple fixture, with its own provenance.  It is a
    #    separate table from a separate driver vintage, so it does not go into
    #    the 580's `abi/hardware/chip-tuples.json`.
    fixture = ROOT / "chip-tuples.json"
    provenance_path = ROOT / "provenance.json"
    if not fixture.is_file() or not provenance_path.is_file():
        failures.append("the 470 chip-tuple fixture or its provenance is missing")
    else:
        data = json.loads(fixture.read_text())
        rows = data["tuples"]
        if len(rows) != 82 or data["size"] != 82 * 12:
            failures.append(
                f"the 470 chip-tuple fixture has {len(rows)} rows and size "
                f"{data['size']}, expected 82 rows and 984 bytes")
        kepler_rows = [(row["index"], row["architecture"], row["implementation"])
                       for row in rows if row["architecture"] == 0x10]
        if kepler_rows != [(24, 0x10, 8), (25, 0x10, 6)]:
            failures.append(
                f"the fixture's Kepler rows are {kepler_rows}, expected "
                "[(24, 0x10, 8), (25, 0x10, 6)]")
        provenance = json.loads(provenance_path.read_text())
        digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
        if provenance["fixtures"].get("chip-tuples.json") != digest:
            failures.append("the provenance's chip-tuples.json digest does not match")
        if provenance["table"]["count"] != 82 or provenance["table"]["stride"] != 12:
            failures.append("the provenance's table geometry is wrong")
        if not re.fullmatch(r"[0-9a-f]{64}", provenance["original_elf_sha256"]):
            failures.append("the provenance's original ELF digest is malformed")
        if not failures:
            print("ok  470 fixture  chip-tuples.json (82 rows) with matching provenance")

    # 9b. The chip HAL layout: the common map, the installers, and the
    #     cross-vintage slot-numbering finding.
    layout = read("Kepler470HalLayout.txt")
    if "_nv036857rm fills 142 slots, 0x080..0x520" not in layout:
        failures.append("the HAL layout's common map is missing from the evidence")
    if "busInitInstBlk" not in layout or "same slot" not in layout:
        failures.append("the shared-layout evidence is missing")
    if "the 580's HAL slot numbering does not carry over" not in layout:
        failures.append("the cross-vintage slot-numbering finding is missing")
    for slot, sender in (("0x160", "_nv036622rm"), ("0x168", "_nv036377rm")):
        if f"slot {slot}: 580" not in layout or sender not in layout:
            failures.append(f"the cross-vintage check for slot {slot} is missing")
    if not failures:
        print("ok  HAL layout        142 common slots, shared layout, "
              "slot numbering does not carry over")

    # 9c. The scheduler bodies: the old direct-only absence claim is
    #     withdrawn, and the commit path's indirect calls are recorded.
    bodies = read("Kepler470SchedulerBodies.txt")
    for expected in ("reachability correction: indirect calls make the old result invalid",
                     "22 such calls",
                     "The old direct-only graph is retained only as a statement about direct",
                     "The owner chain is now exact",
                     "For GRAPHICS descriptor 0xd334df00",
                     "There is therefore no direct context-pointer MMIO store",
                     "The relevant RM-control entry is also recovered",
                     "_nv009899rm",
                     "This recovered sub-operation does not make"):
        if expected not in bodies:
            failures.append(f"the scheduler-body evidence is missing: {expected}")
    if not failures:
        print("ok  scheduler       direct-only reachability withdrawn; exact GRAPHICS binding recorded")

    # 9d. The class discovery loop: how the 470 picks a chip's class.
    discovery = read("Kepler470ClassDiscovery.txt")
    for expected in ("the global class table is at +0x890",
                     "the device's capability mask is at +0xcf4",
                     "the selected class index is stored at +0xd04",
                     "the not-found error code is 0xe3bb2f1",
                     "The object identity is now established",
                     "not-found sentinel test"):
        if expected not in discovery:
            failures.append(f"the class discovery evidence is missing: {expected}")
    if not failures:
        print("ok  class discovery 32 class slots, capability mask, index, "
              "object identity and not-found error")

    # 9e. The commit path: indirect-thunk calls and their displacements.
    commit = read("Kepler470CommitPath.txt")
    for expected in ("indirect-thunk relocation targets: 22",
                     "0x040 0x108 0x110 0x120 0x2b8 0x2c0 0x2e8 0x338 0x3e8 0x410",
                     "0x440 0x7f8 0x888 0x890 0xcb8 0xcc0 0xd40 0xd98 0xec0",
                     "does not establish that the path performs no MMIO",
                     "the owning objects are resolved",
                     "_nv023017rm",
                     "device +0x21b0",
                     "the exact GRAPHICS context binding",
                     "low  = (va & 0xfffff000) | 0x4",
                     "no direct BAR2/RAMIN/RAMFC MMIO store",
                     "_nv020876rm: xor eax,eax; ret",
                     "the RM-control entry into the commit handler",
                     "_nv009899rm",
                     "passes subcommand 10",
                     "RAMIN/RAMFC register sequence"):
        if expected not in commit:
            failures.append(f"the commit-path evidence is missing: {expected}")
    if not failures:
        print("ok  commit path     owners and exact GRAPHICS binding recorded")

    # 9f. The complete exported RM-control catalogue.  This is binary
    #     metadata: it does not admit a Kepler class or establish hardware
    #     support.
    catalogue_path = EVIDENCE / "Kepler470RmControlCatalogue.json"
    catalogue_text = read("Kepler470RmControlCatalogue.txt")
    if not catalogue_path.is_file():
        failures.append("the 470 RM-control catalogue JSON is missing")
    else:
        catalogue = json.loads(catalogue_path.read_text())
        expected_counts = {
            "resource_records": 216,
            "internal_class_definitions": 108,
            "exporting_class_definitions": 49,
            "exported_methods": 1633,
            "distinct_method_ids": 1633,
        }
        if catalogue.get("counts") != expected_counts:
            failures.append(
                f"the 470 RM-control catalogue counts are {catalogue.get('counts')}, "
                f"expected {expected_counts}")
        source = catalogue.get("source", {})
        if source.get("sha256") != (
                "4cb77d9dfb3ce96d9d134bce21fe33007e636c5fae96a13e2d1e12f5d7ba20ac"):
            failures.append("the 470 RM-control catalogue has the wrong source digest")
        resource_list = catalogue.get("resource_list", {})
        if (resource_list.get("section"), resource_list.get("offset"),
                resource_list.get("count")) != (".data", 0x2AEA0, 216):
            failures.append("the 470 RM-control catalogue has the wrong resource-list geometry")
        classes = catalogue.get("classes", [])
        if len(classes) != 108:
            failures.append(
                f"the 470 RM-control catalogue has {len(classes)} classes, expected 108")
        methods = [
            method
            for item in classes
            for method in item.get("exported_methods", [])
        ]
        if len(methods) != 1633:
            failures.append(
                f"the 470 RM-control catalogue has {len(methods)} methods, expected 1,633")
        method_ids = [method.get("id") for method in methods]
        if len(set(method_ids)) != 1633 or 0 in method_ids:
            failures.append("the 470 RM-control method IDs are not 1,633 distinct nonzero IDs")
        if any(not method.get("handler") for method in methods):
            failures.append("an exported 470 RM-control method has no handler")
        by_internal_id = {item["internal_class_id"]: item for item in classes}
        ancestor_only = {
            0x4789F2: 7,
            0x999839: 33,
            0x4976FC: 18,
        }
        for class_id, method_count in ancestor_only.items():
            item = by_internal_id.get(class_id)
            if item is None:
                failures.append(f"ancestor-only 470 class {class_id:#x} is missing")
            elif item.get("external_class_ids"):
                failures.append(
                    f"ancestor-only 470 class {class_id:#x} unexpectedly has external aliases")
            elif len(item.get("exported_methods", [])) != method_count:
                failures.append(
                    f"ancestor-only 470 class {class_id:#x} has the wrong method count")
        expected_aliases = {
            0x097648: (0xA0C0, 0xA097),
            0x5D8D70: (0xA06F, 0xA16F),
            0x56CA55: (0xA0B5, 0xB0B5),
            0x6DE38F: (0x9170, 0x9270, 0x9470),
            0x4B01B3: (0x2080,),
        }
        for class_id, aliases in expected_aliases.items():
            item = by_internal_id.get(class_id, {})
            found = set(item.get("external_class_ids", ()))
            if not set(aliases).issubset(found):
                failures.append(
                    f"470 class {class_id:#x} is missing external aliases "
                    f"{[value for value in aliases if value not in found]}")
    for expected in (
            "resource-list rows:            216",
            "internal class definitions:     108",
            "classes with exported methods: 49",
            "exported methods:               1633",
            "distinct method IDs:            1633"):
        if expected not in catalogue_text:
            failures.append(f"the RM-control catalogue text is missing: {expected}")
    if not failures:
        print("ok  RM catalogue    216 resources, 108 classes, 49 exporters, "
              "1,633 exported methods")

    # 9g. The bounded OR-form dispatch inventory and all five exact GK104
    #     chip-HAL body selections.
    dispatch = read("Kepler470RmControlDispatch.txt")
    for expected in (
            "exact dispatch call sites:           29",
            "generic class sites:                 25",
            "non-generic sites:                  4",
            "distinct dispatch functions:        17",
            "descriptor bases:                   2",
            "distinct chip-HAL slots:             5",
            "0x268      _nv020512rm",
            "0x5e8      _nv020303rm",
            "0x618      _nv020866rm",
            "0xa48      _nv020367rm",
            "0xd48      _nv020305rm",
            "=> field10 = 0x000f",
            "field12=0x0002 control: slot 0xd48 selects _nv020306rm"):
        if expected not in dispatch:
            failures.append(f"the RM-control dispatch evidence is missing: {expected}")
    if not failures:
        print("ok  RM dispatch    29 exact sites; all five GK104 HAL bodies resolved")

    # 10. The shared MMU V1 conclusion.  The committed evidence must state
    #     the source-backed geometry and must not retain the old false
    #     "one level vs two / 16-byte Maxwell entries" synthesis.
    mmu_failure_start = len(failures)
    geometry = read("Kepler470MmuGeometry.txt")
    for expected in MMU_REQUIRED:
        if expected not in geometry:
            failures.append(f"the shared-V1 MMU evidence is missing: {expected}")
    for forbidden in MMU_FORBIDDEN:
        if forbidden in geometry:
            failures.append(f"the shared-V1 MMU evidence retains the false claim: {forbidden}")

    # Check the generators and the narrative too: otherwise a later edit could
    # emit or restore the old conclusion while the currently committed evidence
    # still passes.
    for source in (
        ROOT / "tools/compare_kepler_mmu_geometry.py",
        ROOT / "tools/build_kepler_plan.py",
        ROOT / "KEPLER_FACTS.md",
    ):
        text = source.read_text(errors="replace")
        for forbidden in MMU_FORBIDDEN:
            if forbidden in text:
                failures.append(
                    f"{source.name} retains the false MMU claim: {forbidden}"
                )
    if len(failures) == mmu_failure_start:
        print("ok  MMU geometry    shared two-level V1; old false synthesis rejected")

    # 11. The plan: the memory domain reuses the shared MMU V1 interface, and
    #     the upstream checker must accept the plan.
    plan_failure_start = len(failures)
    plan_path = ROOT.parents[1] / "analysis/generation-review/kepler-gk208-plan.json"
    if not plan_path.is_file():
        failures.append("the Kepler generation-integration plan is missing")
    else:
        plan = json.loads(plan_path.read_text())
        decisions = {c["kind"]: c for c in plan["components"]}
        memory = decisions.get("memory", {})
        if memory.get("decision") != "reuse":
            failures.append(
                f"the plan's memory decision is {memory.get('decision')}, expected reuse")
        if memory.get("interface") != [1, 0]:
            failures.append(
                f"the plan's memory interface is {memory.get('interface')}, expected [1, 0]")
        if memory.get("reference_interface") != [1, 0]:
            failures.append(
                "the plan's memory reference interface is not [1, 0] (shared MMU V1)")
        memory_note = memory.get("note", "")
        for expected in (
            "same two-level, 8-byte-entry, 40-bit V1 page-table format",
            "not a claim about a separate formal NVIDIA GMMU version number",
        ):
            if expected not in memory_note:
                failures.append(f"the plan's memory note is missing: {expected}")
        for forbidden in MMU_FORBIDDEN:
            if forbidden in memory_note:
                failures.append(f"the plan's memory note retains the false claim: {forbidden}")
        for evidence in memory.get("evidence", []):
            path = ROOT.parents[1] / evidence["path"]
            if not path.is_file():
                failures.append(f"memory evidence file is missing: {evidence['path']}")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != evidence.get("sha256"):
                failures.append(
                    f"memory evidence digest is stale for {evidence['path']}")
        interconnect = decisions.get("interconnect", {})
        if interconnect.get("decision") != "absent":
            failures.append(
                f"the plan's interconnect decision is {interconnect.get('decision')}, "
                "expected absent")
        if interconnect.get("interface") is not None:
            failures.append("an absent interconnect component must not supply an interface")
        unknown = [kind for kind, c in decisions.items() if c["decision"] == "unknown"]
        if unknown:
            failures.append(
                f"the plan still has {len(unknown)} unknown domains: {unknown}")
        counts = {
            decision: sum(c["decision"] == decision for c in decisions.values())
            for decision in ("reuse", "changed", "absent", "unknown")
        }
        if counts != {"reuse": 4, "changed": 6, "absent": 1, "unknown": 0}:
            failures.append(f"the plan's decision counts are {counts}, expected "
                            "4 reuse, 6 changed, 1 absent")
        expected = {
            "memory": ("reuse", [1, 0], [1, 0]),
            "scheduler": ("changed", [2, 0], [1, 0]),
            "graphics": ("changed", [2, 0], [1, 0]),
            "copy": ("changed", [2, 0], [1, 0]),
            "power_thermal": ("changed", [2, 0], [1, 0]),
            "firmware": ("changed", [2, 0], [1, 0]),
            "interrupt_reset": ("changed", [2, 0], [1, 0]),
            "compute": ("reuse", [1, 0], [1, 0]),
            "media": ("reuse", [1, 0], [1, 0]),
            "display": ("reuse", [1, 0], [1, 0]),
            "interconnect": ("absent", None, None),
        }
        for kind, (decision, interface, reference) in expected.items():
            component = decisions.get(kind, {})
            if component.get("decision") != decision:
                failures.append(
                    f"the plan's {kind} decision is {component.get('decision')}, "
                    f"expected {decision}")
            if component.get("interface") != interface:
                failures.append(
                    f"the plan's {kind} interface is {component.get('interface')}, "
                    f"expected {interface}")
            if component.get("reference_interface") != reference:
                failures.append(
                    f"the plan's {kind} reference interface is "
                    f"{component.get('reference_interface')}, expected {reference}")
        if len(failures) == plan_failure_start:
            print("ok  plan           all 11 domains decided; 4 reuse, 6 changed, "
                  "1 absent")

    print()
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    print("all Kepler claims are backed by the committed evidence")
    return 0


if __name__ == "__main__":
    sys.exit(main())
