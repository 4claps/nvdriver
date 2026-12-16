#!/usr/bin/env python3
"""Exercise the actual BAR metadata collector with ordinary-RAM boundaries.

This extracts the thin collector, retained PCI identity and current dynamic BAR
index function verbatim. It does not exercise kernel locking, PCI/MMIO access or
physical decoding. The actual mapping getter is covered by pci-fixtures.c.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def function(text, name):
    match = re.search(r"^(?:static )?int " + re.escape(name) + r"\([^;]*?\)\n\{", text, re.M)
    if match is None:
        raise ValueError("Missing actual method: " + name)
    depth, at = 1, match.end()
    while depth:
        depth += (text[at] == "{") - (text[at] == "}")
        at += 1
    return text[match.start():at] + "\n"


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "target/bar-resources")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = root / "kernel-open/nvidia/ga10x_adapter.c"
    pci = root / "kernel-open/nvidia/pci_adapter.c"
    fixture = root / "tests/pci-mock/bar_resources_fixture.c"
    text = source.read_text()
    structs = []
    for name in ("nv_rs_bar_range", "nv_rs_bar_resources"):
        match = re.search(r"^struct " + name + r" \{.*?\};", text, re.M | re.S)
        if match is None:
            raise ValueError("Missing actual struct: " + name)
        structs.append(match.group() + "\n")
    names = ["nv_rs_ga10x_pci_identity", "nv_rs_ga10x_bar_resources"]
    generated = "".join(structs) + function(pci.read_text(), "nv_rs_pci_bar_index")
    generated += "".join(function(text, name) for name in names)
    (out / "bar_resources_production.inc").write_text(generated)
    cmd = [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
           "-MMD", "-MF", str(out / "fixture.d"), "-I" + str(out), str(fixture),
           "-o", str(out / "fixture")]
    inputs = [source, pci, fixture, Path(__file__).resolve()]
    receipt = {"commands": [cmd], "inputs": {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "actual_methods": names + ["nv_rs_pci_bar_index"],
        "extracted_sha256": hashlib.sha256(generated.encode()).hexdigest(),
        "scope": __doc__}
    version = subprocess.run([cmd[0], "--version"], capture_output=True, text=True, check=True)
    receipt["compiler_version"] = version.stdout
    build = subprocess.run(cmd, capture_output=True, text=True)
    receipt["build"] = {"exit_code": build.returncode, "stdout": build.stdout, "stderr": build.stderr}
    result = build
    if build.returncode == 0:
        run_cmd = [str(out / "fixture")]
        receipt["commands"].append(run_cmd)
        result = subprocess.run(run_cmd, capture_output=True, text=True)
        receipt["run"] = {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    receipt["passed"] = result.returncode == 0
    (out / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(build.stdout, end="")
    print(build.stderr, end="", file=sys.stderr)
    if result is not build:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
