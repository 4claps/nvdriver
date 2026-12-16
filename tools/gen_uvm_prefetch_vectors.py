#!/usr/bin/env python3
"""Generate (or with --check, verify) src/nvidia/src/uvm/prefetch_vectors.rs: the pages stock nvidia-uvm 620.73.04
prefetches for a fault batch (uvm_perf_prefetch_compute_ats: the bitmap-tree heuristic with the 51% threshold), as
NVIDIA's own code computes them, for `nv_rs_core::uvm::managed::prefetch_compute`.

The stock code is not transcribed. This script extracts, verbatim from kernel-open/nvidia-uvm of
open-gpu-kernel-modules 620.73.04, the page index / region / page mask types (uvm_va_block_types.h), the region and
page-mask helpers (uvm_va_block.h), the perf-tree iterator macros (uvm_perf_utils.h), the bitmap-tree types and
traversal macro (uvm_perf_prefetch.h) and the heuristic itself (uvm_perf_prefetch.c), compiles
tools/gen_uvm_prefetch_vectors.c (the Linux bitmap library and the asserts as recording stubs, plus the cases) against
them, runs it, and writes its output. The sha256 of every stock file used is recorded in the generated file, so
--check fails when the tree differs as well as when the vectors do.

usage: gen_uvm_prefetch_vectors.py [--check] [--run-oracle] [--tree OGKM_620]
Requires explicit execution opt-in (`--run-oracle` or `NV_RS_RUN_STOCK_ORACLE=1`) AND an explicit
`--tree` or `$NV_RS_OGKM_620` path (never auto-discovers sibling directories, and never treats
`$NV_RS_OGKM_620` alone as permission to compile/execute external C). Without execution opt-in and
without `--tree`, `--check` prints SKIP without inspecting `$NV_RS_OGKM_620`; when opted in (or
when `--tree` is explicitly passed), missing/modified inputs fail non-zero and every stock input
is read once and verified against its pinned 620.73.04 SHA-256 BEFORE extracting, compiling, or
running C code.
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/nvidia/src/uvm/prefetch_vectors.rs"
ORACLE = ROOT / "tools/gen_uvm_prefetch_vectors.c"

UVM = "kernel-open/nvidia-uvm"
TYPES_H = f"{UVM}/uvm_va_block_types.h"
BLOCK_H = f"{UVM}/uvm_va_block.h"
UTILS_H = f"{UVM}/uvm_perf_utils.h"
PREFETCH_H = f"{UVM}/uvm_perf_prefetch.h"
PREFETCH_C = f"{UVM}/uvm_perf_prefetch.c"

# Pinned SHA-256 digests of the unmodified open-gpu-kernel-modules 620.73.04 files.
# Verified in memory once before any extraction, compilation, or execution.
EXPECTED_SHA256 = {
    TYPES_H: "513b9d3dc75b5376cbe85594f93e44dc46eb7308f7056fe94bdca59a0da90f43",
    BLOCK_H: "2af1be64447085cf4ae05881d75ed2973860bd0103db0d89729930628dbe796c",
    UTILS_H: "975610edc6739fea35486c9d1c59c21013c54a3da88b17cf3f27f26238833d5e",
    PREFETCH_H: "cfc4f49f47d627ef6c0be96b7bebf98e2df45679e2e5806111dcc54898b00593",
    PREFETCH_C: "d23889b923955f5f9aa9d3c1e7ffbe739995c41097055a8658575ca32b2647bc",
}


def one(pattern, text, what, flags=re.M | re.S):
    found = re.findall(pattern, text, flags)
    if len(found) != 1:
        sys.exit(f"{what}: {len(found)} matches for {pattern!r}, expected 1")
    return found[0] if isinstance(found[0], str) else found[0][0]


def matching_brace(text, start):
    """Index of the brace closing the one at `start`, skipping comments, strings and chars."""
    depth, i, n = 0, start, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            i = text.index("\n", i)
        elif text.startswith("/*", i):
            i = text.index("*/", i) + 1
        elif c in "\"'":
            i += 1
            while text[i] != c:
                i += 2 if text[i] == "\\" else 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    sys.exit("unbalanced braces")


def function(text, name, where):
    """A definition in nvidia-uvm style: `[static ]type name(` at the start of a line, then its body."""
    hits = list(re.finditer(r"^(?:static\s+)?[A-Za-z_][\w \t*]*?\b" + re.escape(name) + r"\(", text, re.M))
    hits = [h for h in hits if text.index(";", h.end()) > text.index("{", h.end())]
    if len(hits) != 1:
        sys.exit(f"{where}: {len(hits)} definitions of {name}, expected 1")
    start = hits[0].start()
    body = text.index("{", hits[0].end())
    return text[start:matching_brace(text, body) + 1] + "\n\n"


def macro(text, name, where):
    """A `#define name` with its continuation lines."""
    return one(r"^(#define " + re.escape(name) + r"\b(?:[^\n]*\\\n)*[^\n]*\n)", text, where)


def load_verified_sources(tree):
    """Read each stock 620.73.04 input once and verify its pinned SHA-256 before any C extraction or build."""
    sources = {}
    hashes = []
    for rel, want in EXPECTED_SHA256.items():
        path = tree / rel
        if not path.is_file():
            sys.exit(f"missing stock 620.73.04 input: {path}")
        raw = path.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            sys.exit(
                f"refusing modified stock input {rel}: sha256 {got} != expected 620.73.04 {want}"
            )
        sources[rel] = raw.decode("utf-8")
        hashes.append((got, rel))
    return sources, hashes


def extract(sources):
    types_h, block_h, utils_h = sources[TYPES_H], sources[BLOCK_H], sources[UTILS_H]
    prefetch_h, prefetch_c = sources[PREFETCH_H], sources[PREFETCH_C]
    out = ["/* Extracted verbatim from open-gpu-kernel-modules 620.73.04 by gen_uvm_prefetch_vectors.py. */\n"]
    # uvm_va_block_types.h: uvm_page_index_t, uvm_va_block_region_t, uvm_page_mask_t
    out.append(one(r"^(#if \(2 \* PAGES_PER_UVM_VA_BLOCK\) <= NV_U8_MAX\n.*?^#endif\n)", types_h, TYPES_H))
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_va_block_region_t;\n)", types_h, TYPES_H))
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_page_mask_t;\n)", types_h, TYPES_H))
    # uvm_perf_prefetch.h: the bitmap tree, its iterator and the traversal
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_perf_prefetch_bitmap_tree_t;\n)", prefetch_h, PREFETCH_H))
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_perf_prefetch_bitmap_tree_iter_t;\n)", prefetch_h, PREFETCH_H))
    out.append(macro(prefetch_h, "uvm_perf_prefetch_bitmap_tree_traverse_counters", PREFETCH_H))
    # uvm_perf_utils.h: the leaf range of a traversal step
    for name in ("uvm_perf_tree_iter_max_leaves", "uvm_perf_tree_iter_leaf_range_start",
                 "uvm_perf_tree_iter_leaf_range"):
        out.append(macro(utils_h, name, UTILS_H))
    # uvm_va_block.h: regions and page masks
    for name in ("uvm_va_block_region", "uvm_va_block_region_num_pages", "uvm_page_mask_region_weight",
                 "uvm_page_mask_region_empty", "uvm_page_mask_region_fill", "uvm_page_mask_zero", "uvm_page_mask_or",
                 "uvm_page_mask_copy", "uvm_page_mask_shift_right", "uvm_page_mask_shift_left",
                 "uvm_va_block_first_page_in_mask", "uvm_va_block_next_page_in_mask"):
        out.append(function(block_h, name, BLOCK_H))
    out.append(macro(block_h, "for_each_va_block_page_in_region_mask", BLOCK_H))
    # uvm_perf_prefetch.c: the default threshold and the heuristic
    out.append(macro(prefetch_c, "UVM_PREFETCH_THRESHOLD_DEFAULT", PREFETCH_C))
    for name in ("uvm_perf_prefetch_bitmap_tree_iter_init", "uvm_perf_prefetch_bitmap_tree_iter_get_range",
                 "uvm_perf_prefetch_bitmap_tree_iter_get_count", "compute_prefetch_region",
                 "grow_fault_granularity_if_no_thrashing", "grow_fault_granularity", "init_bitmap_tree_from_region",
                 "compute_prefetch_mask", "uvm_perf_prefetch_enabled", "uvm_perf_prefetch_compute_ats"):
        out.append(function(prefetch_c, name, PREFETCH_C))
    return "".join(out)


def generate(tree):
    sources, hashes = load_verified_sources(tree)
    extract_h = extract(sources)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "prefetch_stock_extract.h").write_text(extract_h)
        # Copy the harness into `tmp` so the quoted `#include "prefetch_stock_extract.h"` resolves
        # strictly to the freshly verified extract rather than any local file under `tools/`.
        oracle_c = tmp / ORACLE.name
        oracle_c.write_bytes(ORACLE.read_bytes())
        exe = tmp / "oracle"
        subprocess.run(["cc", "-std=gnu11", "-O0", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-I" + str(tmp), str(oracle_c), "-o", str(exe)], check=True)
        body = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    header = ["// Generated by tools/gen_uvm_prefetch_vectors.py (tools/gen_uvm_prefetch_vectors.c over the stock",
              "// open-gpu-kernel-modules 620.73.04 nvidia-uvm functions it extracts); do not edit.",
              "// Stock files (sha256):"]
    for digest, rel in hashes:
        header.append(f"//   {digest}  {rel}")
    return "\n".join(header) + "\n\n" + body


def atomic_write_text(path, text):
    """Write complete text to a sibling temporary file and atomically replace `path`."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--run-oracle", action="store_true",
                   help="Explicitly opt in to compiling and executing the stock 620.73.04 C oracle")
    p.add_argument("--tree", type=Path, default=None)
    a = p.parse_args()
    run_oracle = a.run_oracle or os.environ.get("NV_RS_RUN_STOCK_ORACLE") == "1"
    if a.check and not run_oracle and a.tree is None:
        print(
            "SKIP: set NV_RS_RUN_STOCK_ORACLE=1 with NV_RS_OGKM_620 (or pass --run-oracle --tree <dir>) "
            "to compile and verify prefetch_vectors.rs against stock 620.73.04"
        )
        return
    env_tree = os.environ.get("NV_RS_OGKM_620")
    tree = a.tree if a.tree is not None else (Path(env_tree) if env_tree else None)
    if tree is not None and not (tree / PREFETCH_C).is_file():
        sys.exit(f"no open-gpu-kernel-modules 620 tree at {tree}")
    if tree is None:
        sys.exit("set NV_RS_OGKM_620 or --tree to an unmodified open-gpu-kernel-modules 620.73.04 checkout")
    if not run_oracle:
        sys.exit(
            "refusing to compile/execute external C without explicit opt-in "
            "(pass --run-oracle or set NV_RS_RUN_STOCK_ORACLE=1)"
        )
    text = generate(tree)
    if a.check:
        if not OUT.is_file() or OUT.read_text() != text:
            sys.exit(
                f"{OUT.relative_to(ROOT)} differs from the stock C oracle; "
                "rerun the same tools/gen_uvm_prefetch_vectors.py invocation without --check "
                "(keeping --run-oracle/NV_RS_RUN_STOCK_ORACLE=1 and --tree/NV_RS_OGKM_620 unchanged)"
            )
        print("prefetch_vectors.rs matches the stock C oracle")
    else:
        atomic_write_text(OUT, text)
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
