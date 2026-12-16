#!/usr/bin/env python3
"""Generate (or with --check, verify) src/nvidia/src/uvm/r620_nonreplay_vectors.rs: the layout of the non-replayable
client shadow fault buffer's queue and registration parameters, the CHRAM clear's register values, and traces of the
stock circular queue (a GSP-RM-side push with `circularQueuePushNonManaged_IMPL` copying through a
`_kgmmuClientShadowBufferQueueCopyData`-shaped context, interleaved with UVM's pops through
`circularQueuePopAndCopyNonManaged_IMPL`), for `nv_rs_core::uvm::r620_nonreplay` (managed plan stage S4a).

The stock code is not transcribed. This script extracts, verbatim from open-gpu-kernel-modules 620.73.04, the
`QueueContext` and `Queue` types (src/nvidia/inc/libraries/containers/queue.h), the queue functions it uses
(src/nvidia/src/libraries/containers/queue.c), the REGISTER/UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER parameter types
(ctrl2080internal.h) and the CHRAM / runlist doorbell fields (kernel-open/nvidia-uvm/hwref/ampere/ga100/dev_runlist.h),
compiles tools/gen_uvm_nr_queue_vectors.c against them, runs it and writes its output. The sha256 of every stock file
used is recorded in the generated file, so --check fails when the tree differs as well as when the vectors do.

usage: gen_uvm_nr_queue_vectors.py [--check] [--run-oracle] [--tree OGKM_620]
Requires explicit execution opt-in (`--run-oracle` or `NV_RS_RUN_STOCK_ORACLE=1`) AND an explicit
`--tree` or `$NV_RS_OGKM_620` path (never auto-discovers sibling directories, and never treats
`$NV_RS_OGKM_620` alone as permission to compile/execute external C). Without execution opt-in,
`--check` prints SKIP; when opted in (or when `--tree` is explicitly passed), missing/modified
inputs fail non-zero and every stock input is verified against its pinned 620.73.04 SHA-256 BEFORE
extracting, compiling, or running C code.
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
OUT = ROOT / "src/nvidia/src/uvm/r620_nonreplay_vectors.rs"
ORACLE = ROOT / "tools/gen_uvm_nr_queue_vectors.c"

QUEUE_H = "src/nvidia/inc/libraries/containers/queue.h"
QUEUE_C = "src/nvidia/src/libraries/containers/queue.c"
CTRL_H = "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080internal.h"
RUNLIST_H = "kernel-open/nvidia-uvm/hwref/ampere/ga100/dev_runlist.h"

# Pinned SHA-256 digests of the unmodified open-gpu-kernel-modules 620.73.04 files.
# Verified in memory before any extraction, compilation, or execution.
EXPECTED_SHA256 = {
    QUEUE_H: "46d0427b16406d00fb2db30d5f67c31d3f14ce49ad0ac272fd334cb7065be4ff",
    QUEUE_C: "c1e6ee44c95c39a3923034b473e32a1acf25727e55edd1976ead84a82d86a161",
    CTRL_H: "f41f319d236acb958f491021ef9a878fbf36dbf1fe605ce478efb2c119857f73",
    RUNLIST_H: "9e0b8a5c6fce15df5948fe3e2efb537c089ae2f9846e3a15a61ee8ef7eda2645",
}


def one(pattern, text, what, flags=re.M | re.S):
    found = re.findall(pattern, text, flags)
    if len(found) != 1:
        sys.exit(f"{what}: {len(found)} matches for {pattern!r}, expected 1")
    return found[0] if isinstance(found[0], str) else found[0][0]


def matching_brace(text, start):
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
    """A queue.c-style definition: optional `static` line, `type name` line, the parameter list, then the body."""
    hits = [m for m in re.finditer(r"^[A-Za-z_][\w \t*]*\b" + re.escape(name) + r"\s*\(", text, re.M)
            if text.index(";", m.end()) > text.index("{", m.end())]
    if len(hits) != 1:
        sys.exit(f"{where}: {len(hits)} definitions of {name}, expected 1")
    start = hits[0].start()
    prev = text.rfind("\n", 0, start - 1)
    if text[prev + 1:start].strip() == "static":
        start = prev + 1
    body = text.index("{", hits[0].end())
    return text[start:matching_brace(text, body) + 1] + "\n\n"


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
    queue_h, queue_c, ctrl_h, runlist_h = (
        sources[QUEUE_H],
        sources[QUEUE_C],
        sources[CTRL_H],
        sources[RUNLIST_H],
    )
    out = ["/* Extracted verbatim from open-gpu-kernel-modules 620.73.04 by gen_uvm_nr_queue_vectors.py. */\n"]
    out.append(one(r"^(struct Queue;\nstruct QueueContext;\n)", queue_h, QUEUE_H))
    out.append(one(r"^(typedef void QueueCopyData\(.*?\);\n)", queue_h, QUEUE_H))
    out.append(one(r"^(typedef struct QueueContext \{.*?\} QueueContext;\n)", queue_h, QUEUE_H))
    out.append(one(r"^(typedef struct Queue \{.*?\} Queue;\n)", queue_h, QUEUE_H))
    out.append(one(r"^(#define MEM_WR\(a, d\)[^\n]*\n)", queue_c, QUEUE_C))
    out.append(one(r"^(#define MEM_RD\(v, a\)[^\n]*\n)", queue_c, QUEUE_C))
    for name in ("circularQueueInitCommon", "queueGetCount", "circularQueueInitNonManaged_IMPL",
                 "circularQueuePushNonManaged_IMPL", "circularQueuePopAndCopyNonManaged_IMPL"):
        out.append(function(queue_c, name, QUEUE_C))
    out.append(one(r"^(#define NV2080_CTRL_INTERNAL_GMMU_CLIENT_SHADOW_FAULT_BUFFER_MAX_PAGES[^\n]*\n)", ctrl_h,
                   CTRL_H))
    out.append(one(r"^(#define NV2080_CTRL_FAULT_BUFFER_NON_REPLAYABLE\s[^\n]*\n)", ctrl_h, CTRL_H))
    out.append(one(r"^(#define NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER\s[^\n]*\n)", ctrl_h,
                   CTRL_H))
    out.append(one(r"^(#define NV2080_CTRL_CMD_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER\s[^\n]*\n)", ctrl_h,
                   CTRL_H))
    out.append(one(r"^(typedef struct NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS \{.*?\} "
                   r"NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS;\n)", ctrl_h, CTRL_H))
    out.append(one(r"^(typedef struct NV2080_CTRL_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS \{.*?\} "
                   r"NV2080_CTRL_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS;\n)", ctrl_h, CTRL_H))
    for name in ("NV_CHRAM_CHANNEL", "NV_CHRAM_CHANNEL_PBDMA_FAULTED", "NV_CHRAM_CHANNEL_PBDMA_FAULTED_TRUE",
                 "NV_CHRAM_CHANNEL_ENG_FAULTED", "NV_CHRAM_CHANNEL_ENG_FAULTED_TRUE",
                 "NV_CHRAM_CHANNEL_UPDATE_RESET_PBDMA_FAULTED", "NV_CHRAM_CHANNEL_UPDATE_RESET_ENG_FAULTED",
                 "NV_RUNLIST_INTERNAL_DOORBELL", "NV_RUNLIST_INTERNAL_DOORBELL_CHID"):
        out.append(one(r"^(#define " + re.escape(name) + r"(?:\(i\))?\s[^\n]*\n)", runlist_h, RUNLIST_H))
    return "".join(out)


def generate(tree):
    sources, hashes = load_verified_sources(tree)
    extract_h = extract(sources)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "nr_stock_extract.h").write_text(extract_h)
        exe = tmp / "oracle"
        subprocess.run(["cc", "-std=gnu11", "-O0", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-Wno-unused-parameter", "-I" + str(tmp), str(ORACLE), "-o", str(exe)], check=True)
        body = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    header = ["// Generated by tools/gen_uvm_nr_queue_vectors.py (tools/gen_uvm_nr_queue_vectors.c over the stock",
              "// open-gpu-kernel-modules 620.73.04 code and headers it extracts); do not edit.",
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
    env_tree = os.environ.get("NV_RS_OGKM_620")
    tree = a.tree if a.tree is not None else (Path(env_tree) if env_tree else None)
    if a.check and not run_oracle and a.tree is None:
        print(
            "SKIP: set NV_RS_RUN_STOCK_ORACLE=1 with NV_RS_OGKM_620 (or pass --run-oracle --tree <dir>) "
            "to compile and verify r620_nonreplay_vectors.rs against stock 620.73.04"
        )
        return
    if tree is None:
        sys.exit("set NV_RS_OGKM_620 or --tree to an unmodified open-gpu-kernel-modules 620.73.04 checkout")
    if not (tree / QUEUE_C).is_file():
        sys.exit(f"no open-gpu-kernel-modules 620 tree at {tree}")
    if not run_oracle:
        sys.exit(
            "refusing to compile/execute external C without explicit opt-in "
            "(pass --run-oracle or set NV_RS_RUN_STOCK_ORACLE=1)"
        )
    text = generate(tree)
    if a.check:
        if not OUT.is_file() or OUT.read_text() != text:
            sys.exit(
                f"{OUT.relative_to(ROOT)} differs from the stock C oracle; repeat the same invocation "
                "without --check (preserving --tree / NV_RS_OGKM_620 and --run-oracle / NV_RS_RUN_STOCK_ORACLE=1)"
            )
        print("r620_nonreplay_vectors.rs matches the stock C oracle")
    else:
        atomic_write_text(OUT, text)
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
