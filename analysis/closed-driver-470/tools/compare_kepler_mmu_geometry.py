#!/usr/bin/env python3
"""Compare Kepler's MMU geometry with the repository's Maxwell1 MMU V1.

NVIDIA's 470 UVM source carries the per-architecture MMU as a vtable,
`uvm_mmu_mode_hal_t`, and the generic MMU walk in `uvm_mmu.c` uses it.  Kepler
and Maxwell1 both reach it.  This script shows that they use the **same
interface and the same page-table format**.

It reads the 470 UVM source for Kepler's implementation, the shipped 580
Maxwell source in `abi/mmu/maxwell_mmu.c`, and the repository's
`src/nvidia/src/uvm/mmu_v1.rs`.  It prints the function bodies that carry the
format and fails if the paired Kepler and Maxwell encoders diverge, so the
comparison is against the sources rather than against a summary of them.

Usage:
    compare_kepler_mmu_geometry.py --uvm-src <470 kernel/nvidia-uvm dir>
                                   [--repo <repository root>]
                                   [--out evidence/Kepler470MmuGeometry.txt]
"""

import argparse
import hashlib
import pathlib
import re
import sys

# The per-architecture MMU vtable's operations, in the order the 470's
# `uvm_mmu.h` declares them.
VTABLE = "uvm_mmu_mode_hal_struct"

# The 470 Kepler functions that carry the geometry.
KEPLER_FUNCTIONS = (
    "entries_per_index_kepler",
    "entry_offset_kepler",
    "entry_size_kepler",
    "index_bits_kepler_64",
    "index_bits_kepler_128",
    "num_va_bits_kepler",
    "allocation_size_kepler_64",
    "allocation_size_kepler_128",
    "page_table_depth_kepler",
    "page_sizes_kepler_64",
    "page_sizes_kepler_128",
)

# The shipped 580 Maxwell functions paired with the 470 Kepler functions.
# These pairs cover the complete MMU vtable plus the PDE/PTE encoders.  The
# comparison below normalizes only generation names, page-size integer width,
# and the 580 `make_pde` callback's extra API arguments.
EQUIVALENT_FUNCTIONS = (
    ("entries_per_index_kepler", "entries_per_index_maxwell"),
    ("entry_offset_kepler", "entry_offset_maxwell"),
    ("big_half_pde_kepler", "big_half_pde_maxwell"),
    ("small_half_pde_kepler", "small_half_pde_maxwell"),
    ("make_pde_kepler", "make_pde_maxwell"),
    ("entry_size_kepler", "entry_size_maxwell"),
    ("index_bits_kepler_64", "index_bits_maxwell_64"),
    ("index_bits_kepler_128", "index_bits_maxwell_128"),
    ("num_va_bits_kepler", "num_va_bits_maxwell"),
    ("allocation_size_kepler_64", "allocation_size_maxwell_64"),
    ("allocation_size_kepler_128", "allocation_size_maxwell_128"),
    ("page_table_depth_kepler", "page_table_depth_maxwell"),
    ("page_sizes_kepler_128", "page_sizes_maxwell_128"),
    ("page_sizes_kepler_64", "page_sizes_maxwell_64"),
    ("unmapped_pte_kepler", "unmapped_pte_maxwell"),
    ("make_pte_kepler", "make_pte_maxwell"),
    ("make_sked_reflected_pte_kepler", "make_sked_reflected_pte_maxwell"),
    ("poisoned_pte_kepler", "poisoned_pte_maxwell"),
    ("make_sparse_pte_kepler_unsupported", "make_sparse_pte_maxwell_unsupported"),
)


def function_body(text, name):
    """The body of the C function `name`, by brace matching."""
    match = re.search(r"\b" + re.escape(name) + r"\s*\([^;{]*\)\s*\{", text)
    if match is None:
        return None
    start = match.end() - 1
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start():index + 1]
    return None


def struct_body(text, name):
    """The body of the C struct `name`, by brace matching."""
    match = re.search(r"struct\s+" + re.escape(name) + r"\s*\{", text)
    if match is None:
        return None
    start = match.end() - 1
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start():index + 1]
    return None


def rust_block(text, marker):
    """The Rust item starting at `marker`, up to the next blank-line break."""
    index = text.find(marker)
    if index < 0:
        return None
    end = text.find("\n}\n", index)
    if end < 0:
        return None
    return text[index:end + 3]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_source(body):
    """Normalize only source-vintage differences between the two encoders.

    The 470 Kepler and 580 Maxwell sources use different generation names and
    integer widths for page-size arguments.  The 580 `make_pde` callback also
    receives `dir` and `child_index` instead of `depth`.  None of those changes
    touches a PDE/PTE field, mask, shift, or geometry value.
    """
    body = body.replace("_kepler", "_arch").replace("_maxwell", "_arch")
    body = body.replace("Kepler", "Arch").replace("Maxwell", "Arch")
    body = body.replace("NvU32 page_size", "NvU64 page_size")
    body = body.replace("NvU32 page_sizes", "NvU64 page_sizes")
    body = body.replace("NvU32 big_page_size", "NvU64 big_page_size")
    if body.startswith("make_pde_arch"):
        body = re.sub(
            r"make_pde_arch\([^)]*\)",
            "make_pde_arch(...)",
            body,
            count=1,
        )
        body = body.replace("    UVM_ASSERT(dir);\n", "")
        body = body.replace("    UVM_ASSERT(dir->depth == 0);\n", "")
        body = body.replace("    UVM_ASSERT(depth == 0);\n", "")
    return re.sub(r"\s+", " ", body).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--uvm-src", required=True,
                        help="the extracted 470 kernel/nvidia-uvm directory")
    parser.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[3]))
    parser.add_argument("--out", default="evidence/Kepler470MmuGeometry.txt")
    args = parser.parse_args(argv)

    uvm = pathlib.Path(args.uvm_src)
    repo = pathlib.Path(args.repo)
    mmu_h_path = uvm / "uvm_mmu.h"
    kepler_c_path = uvm / "uvm_kepler_mmu.c"
    hal_c_path = uvm / "uvm_hal.c"
    maxwell_c_path = repo / "abi/mmu/maxwell_mmu.c"
    mmu_v1_path = repo / "src/nvidia/src/uvm/mmu_v1.rs"
    for path in (mmu_h_path, kepler_c_path, hal_c_path, maxwell_c_path, mmu_v1_path):
        if not path.is_file():
            raise SystemExit(f"required source is missing: {path}")

    mmu_h = mmu_h_path.read_text(errors="replace")
    kepler_c = kepler_c_path.read_text(errors="replace")
    hal_c = hal_c_path.read_text(errors="replace")
    maxwell_c = maxwell_c_path.read_text(errors="replace")
    mmu_v1 = mmu_v1_path.read_text(errors="replace")

    # Fail the generator if either shipped encoder is absent or if the paired
    # implementations have diverged.  This keeps the corrected synthesis tied
    # to the sources instead of merely replacing one hard-coded conclusion
    # with another.
    equivalence = []
    for kepler_name, maxwell_name in EQUIVALENT_FUNCTIONS:
        kepler_body = function_body(kepler_c, kepler_name)
        maxwell_body = function_body(maxwell_c, maxwell_name)
        if kepler_body is None or maxwell_body is None:
            missing = kepler_name if kepler_body is None else maxwell_name
            raise SystemExit(f"required MMU encoder is missing: {missing}")
        matches = canonical_source(kepler_body) == canonical_source(maxwell_body)
        equivalence.append((kepler_name, maxwell_name, matches))
        if not matches:
            raise SystemExit(
                f"Kepler and Maxwell MMU encoders differ: {kepler_name} vs {maxwell_name}"
            )

    for marker in (
        "pub const NUM_VA_BITS: u32 = 40;",
        "pub const fn index_bits(",
        "pub const fn make_pde(",
        "pub const fn make_pte(",
    ):
        if marker not in mmu_v1:
            raise SystemExit(f"repository Maxwell1 MMU V1 is missing: {marker}")

    out = []
    out.append("Kepler's MMU against the repository's Maxwell1 MMU V1")
    out.append("")
    out.append(f"470 UVM source: {uvm}")
    out.append(f"repository:     {repo}")
    out.append("")
    out.append("=== 0. source identity ===")
    for path in (kepler_c_path, hal_c_path, maxwell_c_path, mmu_v1_path):
        out.append(f"  {sha256(path)}  {path}")
    out.append("")

    out.append("=== 1. the interface both architectures use ===")
    out.append(f"  the 470 UVM's per-architecture MMU vtable: {VTABLE}")
    body = struct_body(mmu_h, VTABLE)
    if body:
        for line in body.splitlines():
            match = re.search(r"\(\*(\w+)\)", line)
            if match:
                out.append(f"    {match.group(1)}")
    out.append("")

    out.append("=== 2. the architecture chain the 470 UVM builds ===")
    out.append("  uvm_hal.c's arch_table, and uvm_hal.c's ops_init_from_parent,")
    out.append("  which copies each architecture's unset operations from its parent.")
    out.append("  The chain is a *parent* chain, so an architecture that does not")
    out.append("  set an operation inherits it.")
    entries = re.findall(
        r"\.id = NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_(\w+),\s*"
        r"(?:\.parent_id = NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_(\w+),\s*)?"
        r"\.u\.arch_ops = \{(.*?)\}", hal_c, re.S)
    for name, parent, body in entries:
        mode = re.search(r"\.mmu_mode_hal = (\w+)", body)
        out.append(f"    {name:8s} parent={parent or '(root)':8s} "
                   f"mmu_mode_hal={mode.group(1) if mode else '(inherited)'}")
    inherited = {name: (parent, body) for name, parent, body in entries}
    for name, expected_parent in (("GM000", "GK200"), ("GM200", "GM000")):
        if name not in inherited:
            raise SystemExit(f"470 architecture chain is missing {name}")
        parent, body = inherited[name]
        if parent != expected_parent or re.search(r"\.mmu_mode_hal = (\w+)", body):
            raise SystemExit(f"470 architecture chain no longer makes {name} inherit Kepler's MMU")
    out.append("")

    out.append("=== 3. Kepler's two instances of that vtable ===")
    for instance in ("kepler_64_mmu_mode_hal", "kepler_128_mmu_mode_hal"):
        match = re.search(r"static uvm_mmu_mode_hal_t " + instance + r"\s*=\s*\{(.*?)\};",
                          kepler_c, re.S)
        out.append(f"  {instance}:")
        if match:
            for member in re.findall(r"\.(\w+)\s*=", match.group(1)):
                out.append(f"    {member}")
    out.append("")

    out.append("=== 4. Kepler's geometry (uvm_kepler_mmu.c) ===")
    for name in KEPLER_FUNCTIONS:
        body = function_body(kepler_c, name)
        out.append(f"  --- {name} ---")
        out.append("    " + (body.replace("\n", "\n    ") if body else "(not found)"))
    out.append("")

    out.append("=== 5. the shipped 580 Maxwell counterparts (abi/mmu/maxwell_mmu.c) ===")
    for kepler_name, maxwell_name, matches in equivalence:
        body = function_body(maxwell_c, maxwell_name)
        out.append(f"  --- {kepler_name} == {maxwell_name} ---")
        out.append(f"    normalized source bodies match: {'yes' if matches else 'no'}")
        out.append("    " + (body.replace("\n", "\n    ") if body else "(not found)"))
    out.append("")

    out.append("=== 6. the repository's Maxwell1 MMU V1 (src/nvidia/src/uvm/mmu_v1.rs) ===")
    implementation = mmu_v1.split("#[cfg(test)]", 1)[0]
    for line in implementation.splitlines():
        out.append("    " + line)
    out.append("")

    out.append("=== 7. the comparison ===")
    out.append("  interface:  the same.  Both architectures fill the 470 UVM's")
    out.append("              uvm_mmu_mode_hal_t, and the generic walk in uvm_mmu.c")
    out.append("              uses it; the repository's mmu_v1.rs is Maxwell1's")
    out.append("              instance of that same interface.")
    out.append("  geometry:   the same.  Both are two-level (depth 0 PDE, depth 1 PTE),")
    out.append("              use 8-byte entries, and have a 40-bit VA.  The 64 KiB")
    out.append("              index widths are 14/14/10 and the 128 KiB widths are")
    out.append("              13/15/10 in both; both support 64 KiB / 128 KiB big")
    out.append("              pages plus 4 KiB pages.")
    out.append("  PDE construction:  the same.  The paired big-half, small-half, and")
    out.append("              make_pde source bodies match after generation names and")
    out.append("              the 580 callback's API-only arguments are normalized.")
    out.append("  PTE construction:  the same.  The paired make_pte, unmapped-pte,")
    out.append("              reflected-pte, poisoned-pte, and sparse-pte source bodies")
    out.append("              match after the same limited normalization.")
    out.append("  470 inheritance:   GM000 (Maxwell1) and GM200 (Maxwell2) inherit")
    out.append("              Kepler's mmu_mode_hal,")
    out.append("              so the 470 driver itself uses Kepler's implementation")
    out.append("              for Maxwell1 as well as Kepler.")
    out.append("  repository format tag: MmuFormat::Ver1 for both Kepler and Maxwell1.")
    out.append("              This is the repository's page-table format classification;")
    out.append("              it is not a claim about a separate formal NVIDIA GMMU")
    out.append("              version number for Kepler.")
    out.append("  plan decision:     `reuse`, with interface [1, 0] matching the")
    out.append("              Maxwell1 reference interface [1, 0].")
    out.append("")

    # Generated source excerpts retain blank lines, but not indentation on
    # those blank lines.  Some excerpt elements contain embedded newlines.
    out = [line.rstrip() for item in out for line in item.split("\n")]

    destination = pathlib.Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(out) + "\n")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
