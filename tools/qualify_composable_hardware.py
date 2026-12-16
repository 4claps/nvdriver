#!/usr/bin/env python3
"""Check composable-driver qualification evidence without running a GPU.

Uses the existing architecture identity and paired performance gates. A pass
means consistency of caller-attested artifacts, not independent physical
attestation, kernel safety, or whole-driver qualification.
"""
import argparse
import hashlib
import json
from evidence_json import loads as load_evidence
from pathlib import Path
import re

from arch_gate import from_inventory
from capture_build_receipt import validate as validate_build
from compare_performance_evidence import compare, verify_artifacts

HEX = re.compile(r"[0-9a-f]{64}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def checked_report(root, ref):
    name, digest = ref["path"], ref["sha256"]
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("expected a relative report path")
    if not isinstance(digest, str) or not HEX.fullmatch(digest):
        raise ValueError("report SHA256 required")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("report outside evidence directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{name}: digest mismatch")
    obj = load_evidence(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"{name}: expected object")
    return obj


def qualify(matrix, directory):
    root = directory.resolve(strict=True)
    commit = matrix["candidate_commit"]
    if matrix.get("schema") not in (1, 2) or type(matrix.get("schema")) is not int or not isinstance(commit, str) or not COMMIT.fullmatch(commit):
        raise ValueError("schema 1 or 2 and exact candidate commit required")
    rows = matrix["architectures"]
    if not isinstance(rows, list):
        raise ValueError("architectures must be an array")
    if matrix["schema"] == 1 and any("build_receipt" in row for row in rows):
        raise ValueError("build receipts require matrix schema 2")
    results, passed_families, seen_arches, seen_artifacts = [], set(), set(), set()
    build_checked = 0
    contents_checked = 0
    seen_parity = set()
    for row in rows:
        arch, impl = row["arch"], row["implementation"]
        if type(arch) is not int or type(impl) is not int or not 0 <= arch <= 0x3f or not 0 <= impl <= 0xf:
            raise ValueError("invalid architecture tuple")
        reasons = []
        if arch in seen_arches:
            reasons.append("architecture repeated")
        seen_arches.add(arch)
        try:
            first = checked_report(root, row["first_open"])
            parity = checked_report(root, row["parity"])
            parity_digest = row["parity"]["sha256"]
            if parity_digest in seen_parity:
                reasons.append("parity report reused across architecture rows")
            seen_parity.add(parity_digest)
            perf = checked_report(root, row["performance"])
            ident = from_inventory(first.get("inventory"), expect_arch=arch, expect_impl=impl)
            if not ident["passed"] or not ident.get("family"):
                reasons.append("identity gate did not establish known architecture")
            module = first.get("module_sha256")
            if not isinstance(module, str) or not HEX.fullmatch(module):
                reasons.append("missing module digest")
            if matrix["schema"] == 2:
                if "build_receipt" not in row:
                    raise ValueError("build receipt required for schema 2")
                receipt = checked_report(root, row["build_receipt"])
                validate_build(receipt, root, commit, module, first.get("kernel"))
                build_checked += 1
            # A diagnostic run that expected ENOTSUP can legitimately have passed=true.
            if (first.get("evidence_category") != "replacement hardware execution"
                or first.get("passed") is not True
                or first.get("first_open") != "succeeded"
                or first.get("first_open_errno", 0) != 0
                or first.get("driver_after_load") != "nvidia_rs"
                or first.get("effective_runtime_engines") is not True):
                reasons.append("successful replacement-driver first open not observed")
            if (first.get("driver_final") != "nvidia"
                or first.get("module_loaded_final") is not False
                or first.get("error") is not None):
                reasons.append("first-open cleanup or restoration not verified")
            # The existing parity report is not source-attested; require an
            # explicit capture-owner binding in the matrix, not an inferred one.
            if row.get("first_open_candidate_commit") != commit:
                reasons.append("first-open source revision binding missing or mismatched")
            if row.get("parity_candidate_commit") != commit or row.get("parity_module_sha256") != module:
                reasons.append("parity revision/module binding missing or mismatched")
            if (any(parity.get(k) is not True for k in ("passed", "clean_unload", "cleanup_ok", "healthy_after", "no_new_oops"))
                or parity.get("diffs") != []
                or not isinstance(parity.get("rust_result"), dict)
                or parity["rust_result"].get("passed") is not True
                or not first.get("pci") or parity.get("rust_bdf") != first["pci"]):
                reasons.append("parity/lifecycle/identity gate failed")
            comparison = compare(perf)
            verify_artifacts(perf, root)
            contents_checked += int(perf["schema"] == 2)
            if not comparison["passes_declared_checks"]:
                reasons.extend(comparison["blockers"])
            environment = comparison["environment"]
            if (environment.get("chip") != f"0x{arch << 4 | impl:03x}"
                or environment.get("gpu_id") != first.get("pci")
                or environment.get("kernel") != first.get("kernel")
                or comparison["driver_versions"][1] != commit):
                reasons.append("performance chip/device/kernel/revision mismatch")
            # BDFs and kernel releases can recur on different hosts. The
            # capture owner must explicitly bind both diagnostic reports to
            # the same sanitized host and firmware identity as performance.
            for prefix in ("first_open", "parity"):
                if (row.get(prefix + "_host_id") != environment.get("host_id")
                    or row.get(prefix + "_firmware") != environment.get("firmware")):
                    reasons.append(prefix + " host/firmware binding missing or mismatched")
            for metric, summary in comparison["metrics"].items():
                if summary["adverse_pairs"]:
                    reasons.append(f"{metric}: adverse pair needs resolution before promotion")
            for pair in perf["pairs"]:
                for role in ("stock", "candidate"):
                    capture = pair[role]
                    digest = capture["artifact_sha256"]
                    if digest in seen_artifacts:
                        reasons.append("raw artifact reused across architecture rows")
                    seen_artifacts.add(digest)
                    if role == "candidate" and capture.get("module_sha256") != module:
                        reasons.append("candidate performance module digest mismatch")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reasons.append(str(exc))
        if not reasons:
            passed_families.add(arch)
        results.append({"arch": arch, "implementation": impl, "blockers": sorted(set(reasons))})
    declared = len(passed_families) >= 2 and all(not r["blockers"] for r in results)
    contents = bool(rows) and contents_checked == len(rows)
    builds = matrix["schema"] == 2 and bool(rows) and build_checked == len(rows)
    content_blockers = []
    if not declared:
        content_blockers.append("declared matrix checks did not pass")
    if not contents:
        content_blockers.append("structured performance contents not checked for every architecture")
    if not builds:
        content_blockers.append("build receipts not checked for every architecture")
    return {"schema": matrix["schema"], "candidate_commit": commit, "rows": results,
            "all_performance_capture_contents_checked": contents,
            "all_build_receipts_checked": builds,
            "architectures_passing": len(passed_families),
            "passes_declared_checks": declared,
            "passes_content_checked_gate": not content_blockers,
            "content_checked_gate_blockers": content_blockers,
            "scope": "Artifact integrity and caller-attested consistency only. Independent physical evidence and maintainer review remain required."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--require-content-checked", action="store_true",
                        help="also require verified build receipts and structured performance contents for every row")
    args = parser.parse_args()
    try:
        result = qualify(load_evidence(args.matrix.read_text()), args.artifact_dir)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    gate = "passes_content_checked_gate" if args.require_content_checked else "passes_declared_checks"
    return 0 if result[gate] else 1


if __name__ == "__main__":
    raise SystemExit(main())
