#!/usr/bin/env python3
"""Normalise, summarise and diff NVIDIA ioctl captures made by nv_ioctl_capture.so.

  replay_diff.py golden RAW.jsonl [RAW2.jsonl ...] -o captures/golden/stock-620.73.04.json [--keep-payload]
      Reduce raw captures of the stock driver to a handle-free, committed golden transcript.
  replay_diff.py diff GOLDEN.json WORKLOAD CANDIDATE.jsonl [--baseline ...] [--require-verdict] [--diff-payload] [--json-report OUT.json]
      Compare a candidate capture (nvidia_rs) with the golden transcript (or raw stock JSONL
      via --gold-raw), per workload step, with optional masked pout byte-level diffing and
      quantitative status/payload/latency parity metrics.
  replay_diff.py controls GOLDEN.json
      Print a deterministic control/size/status/count table.
  replay_diff.py score GOLDEN.json WORKLOAD:CANDIDATE.jsonl ... [--json-report OUT.json]
      Compute quantitative parity metrics across one or more captured workloads.

A step is (kind, key, status): RM_CONTROL keyed by command and params size, RM_ALLOC by class
and params size, RM_FREE, and every other ioctl keyed by node kind and request number.
Opaque handles, addresses and pids are never compared unless explicitly inspected via pout masks.
"""
import argparse
import difflib
from collections import Counter
import json
import os
import re
import struct
import sys
from pathlib import Path

NODE = {
    "nvidiactl": "ctl", "nvidia-rs-rmapi-ctl": "ctl",
    "nvidia-uvm": "uvm", "nvidia-rs-uvm": "uvm",
    "nvidia-uvm-tools": "uvmtools",
}
# GET_INFOROM_OBJECT_VERSION: objectType[3], major, minor.
INFOROM_OBJECT_VERSION = 0x2080014B
GPU_NODE_RE = re.compile(r"^(?:nvidia|nvidia-rs-rmapi-gpu)\d+$")
DEFAULT_MASKS_PATH = Path(__file__).resolve().parent / "field_masks.json"


def node_kind(dev):
    base = dev.rsplit("/", 1)[-1]
    if base in NODE:
        return NODE[base]
    if GPU_NODE_RE.match(base):
        return "gpu"
    return base


def u32(b, off):
    return struct.unpack_from("<I", b, off)[0] if len(b) >= off + 4 else None


def load_field_masks(path=None):
    if path is None:
        target = DEFAULT_MASKS_PATH
        if not target.is_file():
            return {"controls": {}, "allocs": {}}
    else:
        if not str(path).strip():
            raise FileNotFoundError("field masks path must not be empty")
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"field masks file not found: {target}")
    data = json.loads(target.read_text())
    return {
        kind: {int(k, 16): v for k, v in data.get(kind, {}).items()}
        for kind in ("controls", "allocs")
    }


def step_of(rec, *, keep_payload=False):
    top = bytes.fromhex(rec["out"])
    nr = int(rec["nr"], 16)
    kind = node_kind(rec["dev"])
    dur_ns = rec.get("dur_ns")
    if rec["rc"] < 0:
        step = {"kind": "ioctl", "node": kind, "nr": nr, "status": f"errno{rec['errno']}"}
    elif kind in ("ctl", "gpu") and int(rec["request"], 16) >> 8 & 0xFF == 0x46:
        if nr == 0x2A:
            step = {"kind": "control", "cmd": u32(top, 8), "size": u32(top, 24), "status": u32(top, 28)}
            if is_inforom_object(step):
                # Older or truncated captures may have no complete input buffer.
                try:
                    raw_input = bytes.fromhex(rec.get("pin", ""))
                except (TypeError, ValueError):
                    raw_input = b""
                if len(raw_input) == 5:
                    step["inforom_object"] = raw_input[:3].hex()
        elif nr == 0x2B:
            sz_off, st_off = (32, 40) if len(top) >= 48 else (24, 28)
            step = {"kind": "alloc", "class": u32(top, 12), "size": u32(top, sz_off), "status": u32(top, st_off)}
        elif nr == 0x29:
            step = {"kind": "free", "status": u32(top, 12)}
        else:
            step = {"kind": "ioctl", "node": kind, "nr": nr, "status": "ok"}
    else:
        step = {"kind": "ioctl", "node": kind, "nr": nr, "status": "ok"}
    # Linux ioctl success does not imply UVM's embedded RM status is successful.
    if kind == "uvm" and rec["rc"] >= 0 and "rm_status" in rec:
        step["rm_status"] = rec["rm_status"]
    if dur_ns is not None:
        step["dur_ns"] = int(dur_ns)
    if keep_payload and "pout" in rec and step["kind"] in ("control", "alloc"):
        step["pout"] = rec["pout"]
    return step


def is_inforom_object(step):
    return (step["kind"] == "control" and step.get("cmd") == INFOROM_OBJECT_VERSION
            and step.get("size") == 5)


def has_inforom_selector(step):
    selector = step.get("inforom_object")
    return isinstance(selector, str) and re.fullmatch(r"[0-9a-f]{6}", selector) is not None


def key(step, use_inforom_object=False):
    k = [step["kind"]]
    for f in ("node", "nr", "cmd", "class"):
        if f in step:
            k.append(f"{f}={step[f]:#x}" if isinstance(step[f], int) and f in ("cmd", "class") else f"{f}={step[f]}")
    if use_inforom_object and is_inforom_object(step):
        k.append(f"inforom_object={step['inforom_object']}")
    return " ".join(k)


def load_raw(path, *, keep_payload=False):
    with open(path) as f:
        return [step_of(json.loads(line), keep_payload=keep_payload) for line in f if line.strip()]


def cmd_golden(a):
    workloads = {}
    for p in a.raw:
        name = p.rsplit("/", 1)[-1].removesuffix(".jsonl")
        workloads[name] = load_raw(p, keep_payload=a.keep_payload)
    with open(a.output, "w") as fh:
        json.dump({"driver": a.driver, "workloads": workloads}, fh, indent=0)
    print(a.output, {k: len(v) for k, v in workloads.items()})


def control_table(golden):
    counts = Counter()
    for workload, steps in golden["workloads"].items():
        for step in steps:
            if step["kind"] != "control":
                continue
            fields = (step.get("cmd"), step.get("size"), step.get("status"))
            if any(type(field) is not int or field < 0 for field in fields):
                raise ValueError(f"{workload}: incomplete RM control record")
            counts[fields] += 1
    rows = ["# cmd\tparams_size\tstatus\tcount"]
    rows.extend(
        f"{cmd:#x}\t{size}\t{status:#x}\t{count}"
        for (cmd, size, status), count in sorted(counts.items())
    )
    return "\n".join(rows) + "\n"


def cmd_controls(a):
    try:
        with open(a.golden) as fh:
            table = control_table(json.load(fh))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {a.golden}: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(table)
    return 0


def has_uvm_status(step):
    return step.get("node") == "uvm" and step["status"] == "ok" and "rm_status" in step


def sig(step, use_inforom_object=False):
    return key(step, use_inforom_object) + f" status={step['status']}"


def _mask_rule_for(step, masks):
    if step["kind"] == "control" and step.get("cmd") is not None:
        return masks["controls"].get(step["cmd"], {})
    if step["kind"] == "alloc" and step.get("class") is not None:
        return masks["allocs"].get(step["class"], {})
    return {}


def _apply_ignore_ranges(buf: bytearray, ranges):
    masked = [False] * len(buf)
    for pair in ranges:
        off, length = int(pair[0]), int(pair[1])
        for idx in range(max(0, off), min(len(buf), off + length)):
            buf[idx] = 0
            masked[idx] = True
    return masked


def compare_step_payload(gs, cs, masks):
    """Compare masked `pout` buffers between golden and candidate steps.

    Returns `(compared_bytes, matching_bytes, strict_byte_diffs, volatile_byte_diffs)`.
    """
    gp_hex = gs.get("pout")
    cp_hex = cs.get("pout")
    if not gp_hex or not cp_hex or gs.get("status") != 0 or cs.get("status") != 0:
        return 0, 0, [], []
    gb = bytearray.fromhex(gp_hex)
    cb = bytearray.fromhex(cp_hex)
    n = min(len(gb), len(cb))
    if n == 0 and len(gb) == len(cb):
        return 0, 0, [], []
    rule = _mask_rule_for(gs, masks)
    ignored = _apply_ignore_ranges(gb, rule.get("ignore_ranges", []))
    _apply_ignore_ranges(cb, rule.get("ignore_ranges", []))
    volatile_mask = [False] * n
    for pair in rule.get("volatile_ranges", []):
        off, length = int(pair[0]), int(pair[1])
        for idx in range(max(0, off), min(n, off + length)):
            volatile_mask[idx] = True

    compared = 0
    matched = 0
    strict_diffs = []
    vol_diffs = []
    for idx in range(n):
        if ignored[idx]:
            continue
        if volatile_mask[idx]:
            if gb[idx] != cb[idx]:
                vol_diffs.append({"offset": idx, "stock": f"{gb[idx]:02x}", "ours": f"{cb[idx]:02x}"})
            continue
        compared += 1
        if gb[idx] == cb[idx]:
            matched += 1
        else:
            strict_diffs.append({"offset": idx, "stock": f"{gb[idx]:02x}", "ours": f"{cb[idx]:02x}"})
    if len(gb) != len(cb):
        strict_diffs.append({"offset": n, "stock_len": len(gb), "ours_len": len(cb)})
    return compared, matched, strict_diffs, vol_diffs


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def analyze_workload(name, gold, cand, *, masks=None, diff_payload=False):
    """Diff two workloads and return `(issues, metrics)`."""
    masks = masks or {"controls": {}, "allocs": {}}
    # Preserve legacy alignment and divergence labels if either trace lacks
    # complete selectors for any of its InfoROM object queries.
    use_inforom_object = all(
        has_inforom_selector(step)
        for steps in (gold, cand)
        for step in steps
        if is_inforom_object(step)
    )
    # Parameter size is part of the RM control/alloc identity.
    def alignment_key(step):
        return key(step, use_inforom_object), step.get("size")

    gk = [alignment_key(s) for s in gold]
    ck = [alignment_key(s) for s in cand]
    def unmatched_sig(step):
        signature = sig(step, use_inforom_object)
        # An accepted divergence must keep its identity even when another
        # size disappears, and must never accept an unrecorded size.
        if step["kind"] in ("control", "alloc"):
            signature += f" size={step.get('size')}"
        if has_uvm_status(step):
            signature += f" rm_status={step['rm_status']}"
        return signature

    sm = difflib.SequenceMatcher(None, gk, ck, autojunk=False)
    issues = []
    payload_issues = []
    payload_mismatches = []

    matched_steps = 0
    status_matches = 0
    not_supported_fallbacks = 0
    payload_checked_steps = 0
    payload_exact_matches = 0
    payload_bytes_compared = 0
    payload_bytes_matched = 0
    volatile_payload_steps = 0

    for op, g0, g1, c0, c1 in sm.get_opcodes():
        if op == "equal":
            for gs, cs, (label, _) in zip(gold[g0:g1], cand[c0:c1], gk[g0:g1]):
                matched_steps += 1
                if gs["status"] == cs["status"]:
                    if has_uvm_status(gs) and gs["rm_status"] != cs.get("rm_status"):
                        issues.append(f"{name}: {key(gs)}: stock UVM rm_status={gs['rm_status']} "
                                      f"ours rm_status={cs.get('rm_status', 'unrecorded')}")
                    else:
                        status_matches += 1
                elif gs["status"] == 0 and cs["status"] == 0x56:
                    not_supported_fallbacks += 1
                if gs["status"] != cs["status"] or gs.get("size") != cs.get("size"):
                    issues.append(f"{name}: {label}: stock status={gs['status']} size={gs.get('size')} "
                                  f"ours status={cs['status']} size={cs.get('size')}")
                elif diff_payload:
                    if gs.get("status") == 0 and cs.get("status") == 0 and gs.get("pout") and not cs.get("pout"):
                        payload_checked_steps += 1
                        issue = f"{name}: {label}: missing candidate payload"
                        payload_issues.append(issue)
                        payload_mismatches.append({
                            "issue": issue,
                            "first_diff": {"offset": 0, "stock_len": len(gs["pout"]) // 2, "ours_len": 0},
                            "differing_bytes": len(gs["pout"]) // 2,
                            "compared_bytes": 0,
                        })
                        continue
                    cmp_b, mat_b, s_diffs, v_diffs = compare_step_payload(gs, cs, masks)
                    if cmp_b > 0 or s_diffs:
                        payload_checked_steps += 1
                        payload_bytes_compared += cmp_b
                        payload_bytes_matched += mat_b
                        if not s_diffs:
                            payload_exact_matches += 1
                        else:
                            issue = f"{name}: {label}: payload mismatch"
                            payload_issues.append(issue)
                            payload_mismatches.append({
                                "issue": issue,
                                "first_diff": s_diffs[0],
                                "differing_bytes": len(s_diffs),
                                "compared_bytes": cmp_b,
                            })
                    if v_diffs:
                        volatile_payload_steps += 1
        else:
            for gs in gold[g0:g1]:
                issues.append(f"{name}: missing in ours: {unmatched_sig(gs)}")
            for cs in cand[c0:c1]:
                issues.append(f"{name}: extra in ours: {unmatched_sig(cs)}")

    gold_durs = sorted(s["dur_ns"] for s in gold if "dur_ns" in s)
    cand_durs = sorted(s["dur_ns"] for s in cand if "dur_ns" in s)
    metrics = {
        "workload": name,
        "stock_steps": len(gold),
        "ours_steps": len(cand),
        "matched_steps": matched_steps,
        "status_matches": status_matches,
        "status_match_rate_pct": round(100.0 * status_matches / matched_steps, 2) if matched_steps else 100.0,
        "not_supported_fallbacks": not_supported_fallbacks,
        "payload_checked_steps": payload_checked_steps,
        "payload_exact_matches": payload_exact_matches,
        "payload_step_match_rate_pct": (
            round(100.0 * payload_exact_matches / payload_checked_steps, 2) if payload_checked_steps else None
        ),
        "payload_byte_match_rate_pct": (
            round(100.0 * payload_bytes_matched / payload_bytes_compared, 2) if payload_bytes_compared else None
        ),
        "volatile_payload_steps": volatile_payload_steps,
        "payload_mismatches": payload_mismatches,
        "latency_ns": {
            "stock_p50": _percentile(gold_durs, 50),
            "stock_p99": _percentile(gold_durs, 99),
            "ours_p50": _percentile(cand_durs, 50),
            "ours_p99": _percentile(cand_durs, 99),
        },
    }
    return issues + payload_issues, metrics


def cmd_diff(a):
    if a.update_baseline and not a.baseline:
        print("error: --update-baseline requires --baseline", file=sys.stderr)
        return 2
    if a.require_verdict:
        candidate_path = Path(a.candidate)
        verdict_path = candidate_path.with_suffix(".verdict")
        try:
            verdict_line = next(
                (line.strip() for line in verdict_path.read_text().splitlines() if line.strip()),
                "",
            )
        except OSError as exc:
            print(f"error: cannot read companion verdict {verdict_path}: {exc}", file=sys.stderr)
            return 2
        if not re.match(r"^exit=0(?:\s|$)", verdict_line):
            print(
                f"error: companion verdict {verdict_path} does not report exit=0",
                file=sys.stderr,
            )
            return 2
        if not candidate_path.is_file() or candidate_path.stat().st_size == 0:
            print(f"error: candidate capture is missing or empty: {candidate_path}", file=sys.stderr)
            return 2
    masks = load_field_masks(a.masks)
    if a.gold_raw:
        gold = load_raw(a.golden, keep_payload=True)
    else:
        with open(a.golden) as fh:
            golden = json.load(fh)["workloads"]
        if a.workload not in golden:
            print(f"error: workload {a.workload!r} not found in golden (available: {sorted(golden)})", file=sys.stderr)
            return 1
        gold = golden[a.workload]

    name = a.workload
    has_gold_payload = any("pout" in s for s in gold)
    diff_payload = bool(a.diff_payload or (a.gold_raw and has_gold_payload))
    cand = load_raw(a.candidate, keep_payload=diff_payload or has_gold_payload)
    issues, metrics = analyze_workload(name, gold, cand, masks=masks, diff_payload=diff_payload)

    if a.baseline and not a.update_baseline and os.path.exists(a.baseline):
        with open(a.baseline) as fh:
            baseline = {i.split(": payload mismatch at +", 1)[0] + ": payload mismatch"
                        if ": payload mismatch at +" in i else i for i in json.load(fh)}
    else:
        baseline = set()
    new = [i for i in issues if i not in baseline]
    fixed = baseline - set(issues)
    payload_info = ""
    if metrics["payload_checked_steps"]:
        payload_info = (
            f", payload {metrics['payload_exact_matches']}/{metrics['payload_checked_steps']} "
            f"({metrics['payload_byte_match_rate_pct']}% bytes)"
        )
    print(f"{name}: stock {len(gold)} steps, ours {len(cand)}, status {metrics['status_match_rate_pct']}%{payload_info}, "
          f"divergences {len(issues)} (new {len(new)}, fixed {len(fixed)})")
    for i in new[: a.limit]:
        print("  NEW", i)
    if a.json_report:
        mask_target = (DEFAULT_MASKS_PATH if a.masks is None else Path(a.masks)).resolve()
        if Path(a.json_report).resolve() == mask_target:
            print(f"error: refusing to overwrite masks file {mask_target} with --json-report", file=sys.stderr)
            return 2
        report = {"metrics": metrics, "divergences": issues, "new": new, "fixed": sorted(fixed)}
        Path(a.json_report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_report).write_text(json.dumps(report, indent=2) + "\n")
    if a.update_baseline:
        mask_target = (DEFAULT_MASKS_PATH if a.masks is None else Path(a.masks)).resolve()
        if Path(a.baseline).resolve() == mask_target:
            print(f"error: refusing to overwrite masks file {mask_target} with --baseline", file=sys.stderr)
            return 2
        with open(a.baseline, "w") as fh:
            json.dump(sorted(issues), fh, indent=0)
        print("baseline written", a.baseline)
        return 0
    return 1 if new else 0


def cmd_score(a):
    with open(a.golden) as fh:
        golden = json.load(fh)["workloads"]
    masks = load_field_masks(a.masks)
    results = []
    for spec in a.pairs:
        if ":" not in spec:
            print(f"error: expected WORKLOAD:CANDIDATE.jsonl, got {spec!r}", file=sys.stderr)
            return 2
        wname, cpath = spec.split(":", 1)
        if wname not in golden:
            print(f"error: workload {wname!r} not in golden", file=sys.stderr)
            return 1
        gold = golden[wname]
        has_payload = any("pout" in s for s in gold)
        cand = load_raw(cpath, keep_payload=a.diff_payload or has_payload)
        issues, metrics = analyze_workload(wname, gold, cand, masks=masks, diff_payload=a.diff_payload or has_payload)
        results.append({"metrics": metrics, "divergence_count": len(issues)})
    summary = {"workloads": results}
    if a.json_report:
        mask_target = (DEFAULT_MASKS_PATH if a.masks is None else Path(a.masks)).resolve()
        if Path(a.json_report).resolve() == mask_target:
            print(f"error: refusing to overwrite masks file {mask_target} with --json-report", file=sys.stderr)
            return 2
        Path(a.json_report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_report).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("golden")
    g.add_argument("raw", nargs="+")
    g.add_argument("-o", "--output", required=True)
    g.add_argument("--driver", default="stock 620.73.04 (open modules, kernel 7.3.6, RTX 4060 Laptop)")
    g.add_argument("--keep-payload", action="store_true", help="Include pout hex payloads on control/alloc steps")
    g.set_defaults(fn=cmd_golden)
    c = sub.add_parser("controls", help="Summarize RM control counts as TSV")
    c.add_argument("golden")
    c.set_defaults(fn=cmd_controls)
    d = sub.add_parser("diff")
    d.add_argument("golden")
    d.add_argument("workload")
    d.add_argument("candidate")
    d.add_argument("--baseline")
    d.add_argument("--update-baseline", action="store_true")
    d.add_argument(
        "--require-verdict",
        action="store_true",
        help="Require the candidate's companion .verdict to report exit=0",
    )
    d.add_argument("--limit", type=int, default=40)
    d.add_argument("--gold-raw", action="store_true", help="Treat GOLDEN argument as a raw .jsonl capture instead of golden JSON")
    d.add_argument("--diff-payload", action="store_true", help="Compare masked pout byte payloads for matched OK steps")
    d.add_argument("--masks", default=None, help="Path to field_masks.json")
    d.add_argument("--json-report", default=None, help="Write structured metrics & divergence report JSON")
    d.set_defaults(fn=cmd_diff)
    s = sub.add_parser("score")
    s.add_argument("golden")
    s.add_argument("pairs", nargs="+", metavar="WORKLOAD:CANDIDATE.jsonl")
    s.add_argument("--diff-payload", action="store_true")
    s.add_argument("--masks", default=None)
    s.add_argument("--json-report", default=None)
    s.set_defaults(fn=cmd_score)
    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
