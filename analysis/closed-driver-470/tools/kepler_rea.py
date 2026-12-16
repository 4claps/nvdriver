#!/usr/bin/env python3
"""Run the Kepler REA scripts against the 470 Ghidra project and save the output.

The project is created once with:

    analyzeHeadless <proj> kepler470 -import .../nvidia.ko

and then queried repeatedly with -postScript. This wrapper keeps the invocation
in one place so the evidence in this directory can be regenerated.

Usage:
    python3 tools/kepler_rea.py --project /path/to/proj [--out DIR]

Environment:
    GHIDRA_INSTALL_DIR  must point at Ghidra >= 12.2 (REA's provider requires it)
    JAVA_HOME           a 64-bit JDK 21+
"""
import argparse
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
PROJECTS = HERE.parent / "projects"

SCRIPT_NAMES = [
    "KeplerProbe.java",
    "KeplerHalSurface.java",
    "KeplerArchMap.java",
    "KeplerBoot42.java",
]

# The UVM module is a separate Ghidra program in the same project: the kernel
# module carries only UVM interface stubs, while the page-table implementation
# lives in nvidia-uvm.ko.
UVM_SCRIPT_NAMES = [
    "KeplerUvmShape.java",
    "KeplerPageGeom.java",
]


def ghidra_headless():
    install = os.environ.get("GHIDRA_INSTALL_DIR")
    if not install:
        sys.exit("GHIDRA_INSTALL_DIR is not set")
    headless = pathlib.Path(install) / "support" / "analyzeHeadless"
    if not headless.is_file():
        sys.exit(f"analyzeHeadless not found under {install}")
    return str(headless)


def run(headless, project, script, out_dir, program="nvidia.ko"):
    cmd = [
        headless, str(project), pathlib.Path(project).name,
        "-process", program,
        "-scriptPath", str(SCRIPTS),
        "-postScript", script,
        "-noanalysis",
    ]
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    out = proc.stdout + proc.stderr
    dest = out_dir / (script.replace(".java", "") + ".out")
    dest.write_text(out)
    # Strip the Ghidra log prefix so the output is readable as evidence.
    # The line format is: "INFO  <Script>.java> <body> (GhidraScript)".
    lines = []
    for line in out.splitlines():
        if f"{script}>" not in line:
            continue
        body = line.split(f"{script}>", 1)[1]
        if "(GhidraScript)" in body:
            body = body.split("(GhidraScript)", 1)[0]
        lines.append(body.rstrip())
    (out_dir / (script.replace(".java", "") + ".txt")).write_text("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(PROJECTS / "kepler470"))
    ap.add_argument("--out", default=str(HERE.parent / "evidence"))
    args = ap.parse_args()

    project = pathlib.Path(args.project)
    if not (project / (project.name + ".gpr")).is_file():
        sys.exit(f"no Ghidra project at {project}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    headless = ghidra_headless()

    for script in SCRIPT_NAMES:
        run(headless, project, script, out_dir)
    for script in UVM_SCRIPT_NAMES:
        run(headless, project, script, out_dir, program="nvidia-uvm.ko")
    print(f"evidence written to {out_dir}")


if __name__ == "__main__":
    main()
