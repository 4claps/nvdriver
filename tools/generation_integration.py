#!/usr/bin/env python3
"""Create and validate additive GPU-generation integration plans (no hardware I/O)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import os
import tempfile
from collections import Counter
from evidence_json import loads as load_evidence

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("memory", "scheduler", "compute", "graphics", "media", "display",
           "copy", "power_thermal", "firmware", "interrupt_reset", "interconnect")
DECISIONS = {"unknown", "reuse", "changed", "new", "absent"}
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
IDENT = re.compile(r"[0-9a-f]{2}:[0-9a-f]\Z")
TABLES = {"abi/hardware/chip-tuples.json": "tuples",
          "abi/hardware/product-matrix.json": "rows",
          "abi/hardware/pci-blacklist.json": None}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def identity(value):
    require(isinstance(value, str) and IDENT.fullmatch(value), "expected lowercase ARCH:IMPL")
    a, i = (int(x, 16) for x in value.split(":"))
    require(0 < a <= 0x3f and i <= 0xf, "invalid discrete BOOT42 tuple")
    return a, i


def table(raw, key):
    obj = json.loads(raw)
    return obj[key] if key else obj


def baseline(root, commit):
    require(isinstance(commit, str) and COMMIT.fullmatch(commit), "exact baseline commit required")
    require(git(root, "rev-parse", "--verify", commit + "^{commit}").decode().strip() == commit,
            "baseline commit not found")
    result = {path: hashlib.sha256(git(root, "show", commit + ":" + path)).hexdigest()
              for path in TABLES}
    for path in git(root, "ls-tree", "-r", "--name-only", commit, "analysis/driver-profiles").decode().splitlines():
        if path.endswith("/class-db.json"):
            result[path] = hashlib.sha256(git(root, "show", commit + ":" + path)).hexdigest()
    return result


def create(root, commit, source, target):
    a, i = identity(source)
    identity(target)
    require(source != target, "source and target must differ")
    chips = table(git(root, "show", commit + ":abi/hardware/chip-tuples.json"), "tuples") if COMMIT.fullmatch(commit) else []
    require(any(c["architecture"] == a and c["implementation"] == i and c["soc_combined"] == 0
                for c in chips), "source not in baseline discrete chip inventory")
    return {"schema": 1, "baseline_commit": commit, "baseline_sha256": baseline(root, commit),
            "reference_chip": source, "target_chip": target,
            "components": [{"kind": k, "instance": 0, "decision": "unknown",
                            "interface": None, "requires": [], "evidence": [], "note": ""}
                           for k in DOMAINS]}


def version(v):
    return (isinstance(v, list) and len(v) == 2
            and all(type(n) is int and 0 <= n <= 65535 for n in v))


def component_id(c):
    kind, instance = c["kind"], c["instance"]
    require(kind in DOMAINS or (isinstance(kind, str) and re.fullmatch(r"extension:[1-9][0-9]{0,9}:[1-9][0-9]{0,9}", kind)),
            "unknown component kind; use explicit extension namespace:kind")
    if kind.startswith("extension:"):
        require(all(int(n) <= 0xffffffff for n in kind.split(":")[1:]), "extension ID out of range")
    require(type(instance) is int and 0 <= instance <= 0xffffffff, "invalid component instance")
    return kind, instance


def evidence(root, ref):
    name, sha = ref["path"], ref["sha256"]
    require(isinstance(name, str) and name and not Path(name).is_absolute(), "relative evidence path required")
    require(isinstance(sha, str) and DIGEST.fullmatch(sha), "invalid evidence digest")
    p = (root / name).resolve(strict=True)
    require(p.is_relative_to(root) and p.is_file(), "evidence outside repository")
    raw = p.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, "evidence digest mismatch")
    return raw


def class_database(root, ref):
    """Validate exact identity mapping and parse the same pinned bytes."""
    data = load_evidence(evidence(root, ref))
    # Historical Ada profiles predate the explicit source-derived ID field.
    from gmc_class_db import CHIPS
    ids = data.get("chip_ids")
    if ids is None:
        ids = {name: CHIPS[name] for name in data["chips"]}
    require(set(ids) == set(data["chips"]), "chip identity coverage mismatch")
    require(all(type(v) is int and 0x10 <= v <= 0x3ff for v in ids.values())
            and len(set(ids.values())) == len(ids), "invalid or ambiguous chip identities")
    require(all(n not in CHIPS or CHIPS[n] == v for n, v in ids.items()),
            "historical chip identity changed")
    require(all(isinstance(rows, list) for rows in data["chips"].values()), "invalid class database rows")
    return data, ids


def row_counts(rows):
    return Counter(json.dumps(row, sort_keys=True, allow_nan=False) for row in rows)


def observation(root, plan, ref):
    """Compare ordered extracted metadata; never infer interface compatibility."""
    data, ids = class_database(root, ref)
    by_id = {v: n for n, v in ids.items()}
    def rows_for(key):
        a, i = identity(plan[key])
        name = by_id.get(a << 4 | i)
        require(name is not None, f"{key}: chip not in extracted class database")
        rows = data["chips"][name]
        require(isinstance(rows, list), "invalid class database rows")
        return name, rows
    source, old = rows_for("reference_chip")
    target, new = rows_for("target_chip")
    a, b = row_counts(old), row_counts(new)
    return {"evidence": ref, "source_version": data["source_version"],
            "reference_name": source, "target_name": target,
            "reference_rows": len(old), "target_rows": len(new),
            "added_rows": [json.loads(x) for x in sorted((b - a).elements())],
            "removed_rows": [json.loads(x) for x in sorted((a - b).elements())],
            "same_ordered_metadata": json.dumps(old, allow_nan=False) == json.dumps(new, allow_nan=False),
            "unknown_engine_kinds": sorted(k for chip, k in data.get("unknown_engine_kinds", []) if chip == target),
            "scope": "Extracted metadata only; matching rows do not prove reusable implementations."}


def rank_references(root, commit, target, database):
    """Compare extracted metadata with baseline identities; never select a provider."""
    root = root.resolve()
    a, i = identity(target)
    pins = baseline(root, commit)
    path = database.resolve(strict=True)
    require(path.is_relative_to(root), "class database must be retained inside repository")
    ref = {"path": path.relative_to(root).as_posix(),
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    data, ids = class_database(root, ref)
    by_id = {v: n for n, v in ids.items()}
    target_id = a << 4 | i
    require(target_id in by_id, "target chip not in extracted class database")
    target_name = by_id[target_id]
    target_rows = data["chips"][target_name]
    target_counts = row_counts(target_rows)
    known = {c["architecture"] << 4 | c["implementation"]
             for c in table(git(root, "show", commit + ":abi/hardware/chip-tuples.json"), "tuples")
             if c["soc_combined"] == 0 and 0 < c["architecture"] <= 0x3f
             and 0 <= c["implementation"] <= 0xf}
    unknown = {}
    for name, kind in data.get("unknown_engine_kinds", []):
        unknown.setdefault(name, set()).add(kind)
    candidates = []
    for cid in sorted((known & by_id.keys()) - {target_id}):
        name = by_id[cid]
        rows = data["chips"][name]
        counts = row_counts(rows)
        added = sum((target_counts - counts).values())
        removed = sum((counts - target_counts).values())
        candidates.append({
            "reference_chip": f"{cid >> 4:02x}:{cid & 15:x}",
            "name": name, "reference_rows": len(rows),
            "shared_rows": sum((counts & target_counts).values()),
            "added_rows": added, "removed_rows": removed,
            "same_ordered_metadata": json.dumps(rows, allow_nan=False) == json.dumps(target_rows, allow_nan=False),
            "unknown_engine_kinds": sorted(unknown.get(name, ())),
        })
    candidates.sort(key=lambda c: (c["added_rows"] + c["removed_rows"],
                                   not c["same_ordered_metadata"], c["reference_chip"]))
    return {"schema": 1, "baseline_commit": commit, "baseline_sha256": pins,
            "source_version": data["source_version"], "evidence": ref,
            "target_chip": target, "target_name": target_name,
            "target_rows": len(target_rows),
            "target_unknown_engine_kinds": sorted(unknown.get(target_name, ())),
            "references": candidates,
            "baseline_discrete_identities_not_in_database": len(known - by_id.keys()),
            "scope": "Ranked extracted metadata differences only; baseline inventory is not admission, no reuse decision or hardware support inferred."}


def observe(root, plan, database):
    path = database.resolve(strict=True)
    require(path.is_relative_to(root.resolve()), "class database must be retained inside repository")
    ref = {"path": str(path.relative_to(root.resolve())), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result = dict(plan, class_observation=observation(root.resolve(), plan, ref))
    # Validate the updated plan without converting any unknown decisions.
    check(root, result)
    return result


def check(root, plan):
    root = root.resolve()
    require(type(plan.get("schema")) is int and plan["schema"] == 1, "unsupported plan schema")
    expected = create(root, plan["baseline_commit"], plan["reference_chip"], plan["target_chip"])
    require(plan["baseline_sha256"] == expected["baseline_sha256"], "baseline digest mismatch")
    if "class_observation" in plan:
        supplied = plan["class_observation"]
        require(json.dumps(supplied, sort_keys=True, allow_nan=False) ==
                json.dumps(observation(root, plan, supplied["evidence"]), sort_keys=True, allow_nan=False),
                "class observation mismatch")
    entries = {}
    for c in plan["components"]:
        key = component_id(c)
        require(key not in entries, "duplicate component")
        require(c["decision"] in DECISIONS, "invalid decision")
        require(isinstance(c["requires"], list) and isinstance(c["evidence"], list) and isinstance(c["note"], str),
                "invalid component fields")
        if c["decision"] == "unknown":
            require(c["interface"] is None and not c["requires"], "unknown component cannot assert an interface")
        elif c["decision"] == "absent":
            require(c["interface"] is None and not c["requires"], "absent component cannot supply an interface")
        else:
            require(version(c["interface"]), "exact component interface version required")
        if c["decision"] != "unknown":
            require(c["evidence"] and c["note"].strip(), "non-unknown decision requires evidence and rationale")
        for ref in c["evidence"]:
            evidence(root, ref)
        if c["decision"] == "reuse":
            require(version(c.get("reference_interface")) and c["reference_interface"] == c["interface"],
                    "reuse requires matching reference interface")
        entries[key] = c
    require(all((k, 0) in entries for k in DOMAINS), "missing core component domain")
    edges = {}
    for key, c in entries.items():
        deps = set()
        for dep in c["requires"]:
            provider = component_id(dep)
            require(provider in entries and entries[provider]["decision"] in {"reuse", "changed", "new"},
                    "dependency missing, unknown or absent")
            require(version(dep["interface"]) and dep["interface"] == entries[provider]["interface"],
                    "dependency interface mismatch")
            require(provider not in deps, "duplicate dependency")
            deps.add(provider)
        edges[key] = deps
    # Deterministic topological order; no recursive traversal or guessed ordering.
    remaining = dict(edges)
    order = []
    while remaining:
        ready = sorted(k for k, deps in remaining.items() if not deps)
        require(bool(ready), "dependency cycle")
        order.extend(ready)
        remaining = {k: deps.difference(ready) for k, deps in remaining.items() if k not in ready}
    changes = []
    for path, key in TABLES.items():
        old = table(git(root, "show", plan["baseline_commit"] + ":" + path), key)
        new = table((root / path).read_bytes(), key)
        # Retain ordered baseline prefix, including duplicates and precedence.
        # JSON numbers and booleans compare equal in Python (0 == False).
        # Compare canonical JSON so types, order and values all remain exact.
        if json.dumps(new[:len(old)], sort_keys=True, allow_nan=False) != json.dumps(old, sort_keys=True, allow_nan=False):
            changes.append(path + ": historical rows changed; explicit review required")
        else:
            # A more specific new product row can change an old generic match
            # even when every historical row is preserved verbatim.
            if key == "rows":
                old_ids = {int(r["devid"], 0) for r in old}
                collision = any(int(r["devid"], 0) in old_ids for r in new[len(old):])
            elif key == "tuples":
                old_ids = {(r["architecture"], r["implementation"], r["soc_combined"]) for r in old}
                collision = any((r["architecture"], r["implementation"], r["soc_combined"]) in old_ids
                                for r in new[len(old):])
            else:
                old_ids = {r["device"] for r in old}
                collision = any(r["device"] in old_ids for r in new[len(old):])
            if collision:
                changes.append(path + ": appended row overlaps a historical identity; explicit review required")
    for path, digest in expected["baseline_sha256"].items():
        if path not in TABLES:
            p = root / path
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                changes.append(path + ": historical release class database changed; explicit review required")
    counts = {d: sum(c["decision"] == d for c in entries.values()) for d in sorted(DECISIONS)}
    return {"decisions": counts, "dependency_order": [list(k) for k in order],
            "baseline_review_required": changes,
            "planning_complete": counts["unknown"] == 0 and not changes,
            "scope": "Planning and evidence integrity only; no hardware admission, runtime compatibility or physical qualification."}


RUST_KIND = dict(zip(DOMAINS, ("Memory", "Scheduler", "Compute", "Graphics", "Media",
                 "Display", "Copy", "PowerThermal", "Firmware", "InterruptReset", "Interconnect")))


def rust_id(c):
    kind, instance = component_id(c)
    if kind.startswith("extension:"):
        _, ns, value = kind.split(":")
        variant = f"Extension {{ namespace: {int(ns)}, kind: {int(value)} }}"
    else:
        variant = RUST_KIND[kind]
    return f"ComponentId {{ kind: ComponentKind::{variant}, instance: {instance} }}"


def rust_version(v):
    return f"InterfaceVersion {{ major: {v[0]}, minor: {v[1]} }}"


def render(root, plan):
    report = check(root, plan)
    require(report["planning_complete"], "incomplete or non-additive integration plan")
    entries = {component_id(c): c for c in plan["components"]}
    lines = [
        "// Generated proposed contracts. No capability or hardware activation is asserted.",
        "use nv_rs_core::gpu::capability_contract::{ComponentId, ComponentKind, Contract, InterfaceVersion, Requirement};",
        "pub const CONTRACTS: &[Contract<'static>] = &[",
    ]
    for key in report["dependency_order"]:
        c = entries[tuple(key)]
        if c["decision"] == "absent":
            continue
        deps = ", ".join(f"Requirement {{ component: {rust_id(d)}, version: {rust_version(d['interface'])} }}"
                         for d in sorted(c["requires"], key=component_id))
        lines.append(f"    Contract {{ component: {rust_id(c)}, version: {rust_version(c['interface'])}, requires: &[{deps}] }},")
    lines.extend(["];", "", "pub const ORDER: &[Requirement] = &["])
    for key in report["dependency_order"]:
        c = entries[tuple(key)]
        if c["decision"] != "absent":
            lines.append(f"    Requirement {{ component: {rust_id(c)}, version: {rust_version(c['interface'])} }},")
    a, i = identity(plan["target_chip"])
    lines.extend(["];", "", f"pub const TARGET_BOOT42: u32 = {a << 24 | i << 20:#010x};", ""])
    # No caller-provided strings are inserted into Rust source.
    return "\n".join(lines)


VERIFY_RS = r"""use std::num::NonZeroU64;
use nv_rs_core::gpu::{
    capability_contract::{Activation, Capability, Qualification},
    chip_arch::BootId,
    component_manifest::{Candidate, DeviceScope, Error, Firmware, Manifest, Policy},
    gv100::load::access::PciAddress,
};
include!("contracts.rs");
fn main() {
    // Deliberately synthetic context. Do not use it for hardware operations.
    let scope = DeviceScope {
        pci: PciAddress { domain: 0, bus: 1, slot: 1, function: 0 },
        generation: NonZeroU64::new(1).unwrap(),
        chip: BootId::decode(0, TARGET_BOOT42),
        product: 0xffff, subsystem_vendor: 0xffff, subsystem_device: 0xffff,
        firmware: Firmware::VerifiedNoFirmware,
        topology_digest: [1; 32], board_limits_digest: [2; 32],
    };
    assert_eq!(CONTRACTS.len(), ORDER.len());
    assert!(!ORDER.is_empty());
    let candidates = CONTRACTS.iter().map(|contract| Candidate {
        scope, contract: *contract,
        capability: Capability::Compatible {
            activation: Activation::Disabled, qualification: Qualification::Offline,
        },
    }).collect::<Vec<_>>();
    let manifest = Manifest::new(scope, &candidates).unwrap();
    manifest.validate_plan(scope, ORDER, ORDER, Policy::CompatibilityOnly).unwrap();
    assert!(matches!(manifest.validate_plan(scope, ORDER, ORDER, Policy::PhysicallyQualified),
        Err(Error::Unqualified(_))));
    let stale = DeviceScope { generation: NonZeroU64::new(2).unwrap(), ..scope };
    assert_eq!(manifest.validate_plan(stale, ORDER, ORDER, Policy::CompatibilityOnly),
        Err(Error::ForeignScope));
    println!("verified {} generated contracts and exact ordered requirements", CONTRACTS.len());
}
"""


def verify(root, plan):
    root = root.resolve()
    generated = render(root, plan)
    require(any(c["decision"] in {"reuse", "changed", "new"} for c in plan["components"]),
            "no selected component contracts")
    # Keep generated project and build outputs under the repository or the
    # caller's existing target directory; never modify tracked driver sources.
    target = Path(os.environ.get("CARGO_TARGET_DIR", str(root / "target"))).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="generation-verify-", dir=target) as tmp:
        path = Path(tmp)
        (path / "src").mkdir()
        (path / "Cargo.toml").write_text(
            '[package]\nname = "nvdriver-generation-verify"\nversion = "0.0.0"\nedition = "2024"\n'
            '[dependencies]\nnv-rs-core = { path = ' + json.dumps(str(root / "src/nvidia")) + ' }\n[workspace]\n')
        (path / "src/contracts.rs").write_text(generated)
        (path / "src/main.rs").write_text(VERIFY_RS)
        env = dict(os.environ, CARGO_TARGET_DIR=str(target))
        run = subprocess.run([os.environ.get("CARGO", "cargo"), "run", "--offline", "--quiet",
                              "--manifest-path", str(path / "Cargo.toml")], env=env,
                             cwd=root, check=True, text=True, capture_output=True)
    return {"passed": True, "target_chip": plan["target_chip"],
            "contract_source_sha256": hashlib.sha256(generated.encode()).hexdigest(),
            "verification": run.stdout.strip(),
            "scope": "Compiled generated contracts and synthetic Manifest preflight only; no physical or production qualification."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("init")
    a.add_argument("--base", required=True)
    a.add_argument("--reference", required=True)
    a.add_argument("--target", required=True)
    rank = sub.add_parser("rank", help="compare target class metadata with baseline identities")
    rank.add_argument("--base", required=True)
    rank.add_argument("--target", required=True)
    rank.add_argument("--database", type=Path, required=True)
    for action in ("check", "render", "verify", "observe"):
        b = sub.add_parser(action)
        b.add_argument("plan", type=Path)
        if action == "observe":
            b.add_argument("--database", type=Path, required=True)
    try:
        args = p.parse_args()
        if args.action == "rank":
            print(json.dumps(rank_references(ROOT, args.base, args.target, args.database), indent=2))
            return 0
        if args.action in ("verify", "observe"):
            plan = json.loads(args.plan.read_text())
            result = verify(ROOT, plan) if args.action == "verify" else observe(ROOT, plan, args.database)
            print(json.dumps(result, indent=2))
            return 0
        if args.action == "render":
            print(render(ROOT, json.loads(args.plan.read_text())), end="")
            return 0
        result = create(ROOT, args.base, args.reference, args.target) if args.action == "init" else check(ROOT, json.loads(args.plan.read_text()))
        print(json.dumps(result, indent=2))
        return 1 if args.action == "check" and not result["planning_complete"] else 0
    except subprocess.CalledProcessError as exc:
        p.error(f"{exc}: {exc.stderr or ''}")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
