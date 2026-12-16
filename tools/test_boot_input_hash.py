#!/usr/bin/env python3
"""Check the actual owned-input digest wrapper with ordinary-RAM boundaries.

The crypto transform is a counted fake, including partial output on error.
These checks do not validate SHA-256 math, firmware application or hardware.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from test_bar_resources import function


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "target/boot-input-hash"
    out.mkdir(parents=True, exist_ok=True)
    source = root / "kernel-open/nvidia/gpu_owner.c"
    fixture = root / "tests/firmware-store/boot_input_hash.c"
    text = source.read_text()
    start = text.index("static bool preserve_tu106_bar1;")
    end = text.index("\n", text.index("bool nv_rs_preserve_tu106_bar1(void)", start))
    generated = text[start:end] + "\n"
    generated += function(text, "provenance_hash")
    generated += function(text, "nv_rs_boot_input_sha256")
    (out / "boot_input_hash_production.inc").write_text(generated)
    inputs = [source, fixture, Path(__file__).resolve(),
              root / "kernel-open/nvidia/gpu_owner.h",
              root / "kernel-open/nvidia/clock_store_adapter.c",
              root / "kernel-open/nvidia/clock_store_adapter.h",
              root / "tools/test_bar_resources.py"]
    cc = os.environ.get("CC", "cc")
    receipt = {"inputs": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in inputs},
               "extracted_sha256": hashlib.sha256(generated.encode()).hexdigest(),
               "compiler_version": subprocess.check_output([cc, "--version"], text=True),
               "cases": [], "scope": __doc__}
    result = 0
    for enabled in (1, 0):
        executable = out / ("fixture-" + str(enabled))
        cmd = [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
               "-DCONFIG_CRYPTO_HASH=" + str(enabled), "-MMD", "-MF", str(executable) + ".d",
               "-I" + str(out), str(fixture), "-o", str(executable)]
        build = subprocess.run(cmd, capture_output=True, text=True)
        case = {"crypto_hash_reachable": bool(enabled), "build_command": cmd,
                "build": {"exit_code": build.returncode, "stdout": build.stdout, "stderr": build.stderr}}
        receipt["cases"].append(case)
        print(build.stdout, end="")
        print(build.stderr, end="", file=sys.stderr)
        result = build.returncode
        if result == 0:
            case["binary_sha256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
            case["dependency_sha256"] = hashlib.sha256(Path(str(executable) + ".d").read_bytes()).hexdigest()
            run = subprocess.run([str(executable)], capture_output=True, text=True)
            case["run_command"] = [str(executable)]
            case["run"] = {"exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr}
            print(run.stdout, end="")
            print(run.stderr, end="", file=sys.stderr)
            result = run.returncode
        if result:
            break
    receipt["passed"] = result == 0 and len(receipt["cases"]) == 2
    (out / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return result


if __name__ == "__main__":
    sys.exit(main())
