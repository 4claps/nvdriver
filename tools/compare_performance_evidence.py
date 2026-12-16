#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare explicitly matched performance captures without running GPU workloads.

Input is a caller-supplied JSON manifest. This checks internal consistency,
not the authenticity of hardware observations or correctness attestations.
"""
import argparse
import hashlib
import json
from evidence_json import loads as load_evidence
import math
from pathlib import Path

# Required common metadata; driver implementation/version are recorded separately.
MATCH = ("gpu_id", "chip", "host_id", "kernel", "firmware", "userspace",
         "workload", "workload_version", "settings", "clock_policy", "power_policy",
         "capture_method", "quality_policy", "display", "metric_units")
METRICS = {
    "fps": "higher", "fps_1pct_low": "higher", "frame_p95_ms": "lower",
    "frame_p99_ms": "lower", "throughput": "higher", "latency_ms": "lower",
    "energy_j": "lower", "peak_vram_bytes": "lower", "cpu_time_s": "lower",
    "transfer_GBps": "higher", "startup_ms": "lower",
}


def number(value, name, *, positive=True):
    if type(value) not in (int, float):
        raise ValueError(f"invalid {name}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"invalid {name}") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"invalid {name}")
    return result


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _exact_float_mean(samples):
    """Mean of nonempty, finite float samples with one final rounding.

    Binary float denominators are powers of two, so their largest value
    is a common denominator. Group integer numerators by denominator and
    combine exactly, avoiding Fraction reduction and float-sum overflow.
    This preserves statistics.mean's rounding, including subnormal inputs.
    """
    groups = {}
    for sample in samples:
        numerator, denominator = sample.as_integer_ratio()
        groups[denominator] = groups.get(denominator, 0) + numerator
    common = max(groups)
    total = sum(n * (common // d) for d, n in groups.items())
    return total / (common * len(samples))


def frame_metrics(frames):
    if not isinstance(frames, list) or len(frames) < 100:
        raise ValueError("at least 100 frame intervals required")
    samples = sorted(number(x, "frame interval") for x in frames)
    n = len(samples)
    slow = samples[-math.ceil(n / 100):]
    return {"fps": number(1000 / _exact_float_mean(samples), "fps"),
            "fps_1pct_low": number(1000 / _exact_float_mean(slow), "fps_1pct_low"),
            "frame_p95_ms": samples[math.ceil(.95 * n) - 1],
            "frame_p99_ms": samples[math.ceil(.99 * n) - 1]}


def capture_metrics(capture, required):
    data = capture.get("metrics", {})
    if not isinstance(data, dict):
        raise ValueError("metrics must be an object")
    if "frame_ms" in capture:
        derived = frame_metrics(capture["frame_ms"])
        if set(derived) & set(data):
            raise ValueError("do not supply precomputed frame metrics with raw frames")
        data = {**data, **derived}
    elif set(required) & {"fps", "fps_1pct_low", "frame_p95_ms", "frame_p99_ms"}:
        raise ValueError("gaming metrics require raw frame intervals")
    if not set(required) <= set(data):
        raise ValueError("required metric missing")
    return {key: number(data[key], key) for key in required}


def compare(manifest):
    if type(manifest.get("schema")) is not int or manifest["schema"] not in (1, 2):
        raise ValueError("unsupported schema")
    required = manifest.get("required_metrics")
    if not isinstance(required, list) or not required or not all(isinstance(k, str) and k in METRICS for k in required) or len(set(required)) != len(required):
        raise ValueError("invalid required metrics")
    gaming = {"fps", "fps_1pct_low", "frame_p95_ms", "frame_p99_ms"}
    if set(required) & gaming and not gaming <= set(required):
        raise ValueError("gaming comparisons require FPS, 1% lows, p95 and p99 together")
    tolerance = number(manifest.get("regression_tolerance_pct", 0), "tolerance", positive=False)
    if not 0 <= tolerance <= 5:
        raise ValueError("tolerance must be in [0,5]")
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or len(pairs) < 5:
        raise ValueError("at least five paired captures required")
    metadata = None
    versions = None
    features_by_driver = {}
    ids = set()
    artifacts = set()
    orders = []
    ratios = {key: [] for key in required}
    raw_pairs = []
    blockers = []
    for pair in pairs:
        ident = pair.get("id")
        if not nonempty(ident) or ident in ids:
            raise ValueError("pair IDs must be unique")
        ids.add(ident)
        order = pair.get("order")
        if order not in ("stock-first", "candidate-first"):
            raise ValueError("missing run order")
        orders.append(order)
        stock, cand = pair["stock"], pair["candidate"]
        if stock.get("driver") != "nvidia-proprietary" or cand.get("driver") != "nvdriver":
            raise ValueError("incorrect driver roles")
        current = (stock.get("driver_version"), cand.get("driver_version"))
        if not all(nonempty(v) for v in current) or (versions is not None and current != versions):
            raise ValueError("driver revision mismatch")
        versions = current
        for capture in (stock, cand):
            m = capture.get("environment")
            if not isinstance(m, dict) or any(not nonempty(m.get(k)) for k in MATCH):
                raise ValueError("missing matched metadata")
            if metadata is None:
                metadata = m
            if m != metadata:
                raise ValueError("unmatched environments")
            if capture.get("evidence") != "physical":
                blockers.append(f"{ident}: nonphysical evidence")
            if capture.get("completed") is not True or capture.get("correctness_verified") is not True or capture.get("visual_quality_verified") is not True:
                blockers.append(f"{ident}: completion, correctness or quality not verified")
            if type(capture.get("errors")) is not int or capture["errors"] != 0:
                blockers.append(f"{ident}: errors or missing error count")
            if not nonempty(capture.get("artifact_sha256")) or len(capture["artifact_sha256"]) != 64 or any(ch not in "0123456789abcdef" for ch in capture["artifact_sha256"]):
                raise ValueError("capture artifact SHA256 required")
        for capture in (stock, cand):
            digest = capture["artifact_sha256"]
            if digest in artifacts:
                raise ValueError("capture artifact reused across runs")
            artifacts.add(digest)
        for capture in (stock, cand):
            features = capture.get("features")
            if not isinstance(features, list) or not features or not all(nonempty(x) for x in features) or len(set(features)) != len(features):
                raise ValueError("explicit unique tested features required")
            driver = capture["driver"]
            exercised = set(features)
            if features_by_driver.setdefault(driver, exercised) != exercised:
                blockers.append(f"{ident}: tested features changed across {driver} runs")
        if not set(stock["features"]) <= set(cand["features"]):
            blockers.append(f"{ident}: candidate missing tested stock capabilities")
        # Failures may have no metrics. Keep those pairs and prohibit qualification.
        if stock.get("completed") is not True or cand.get("completed") is not True:
            raw_pairs.append({"id": ident, "order": order, "completed": False})
            continue
        a, b = capture_metrics(stock, required), capture_metrics(cand, required)
        for key in required:
            ratio = b[key] / a[key] if METRICS[key] == "higher" else a[key] / b[key]
            ratios[key].append(number(ratio, "paired ratio"))
        raw_pairs.append({"id": ident, "order": order, "stock": a, "candidate": b})
    if abs(orders.count("stock-first") - orders.count("candidate-first")) > 1 or any(a == b for a, b in zip(orders, orders[1:])):
        blockers.append("run order not alternating and balanced")
    summaries = {}
    for key, values in ratios.items():
        if not values:
            blockers.append(f"{key}: no completed pairs")
            continue
        ordered = sorted(values)
        mid = len(ordered) // 2
        # All ratios are finite and positive. Difference-first averaging
        # avoids overflowing when the two middle ratios are near float max.
        med = ordered[mid] if len(ordered) % 2 else (
            ordered[mid - 1] + (ordered[mid] - ordered[mid - 1]) / 2
        )
        # A ratio below 1 means worse in either direction. Report all adverse
        # pairs and require a majority improvement for a positive claim.
        threshold = 1 - tolerance / 100
        adverse = sum(v < threshold for v in values)
        if med < threshold or adverse > len(values) / 2:
            blockers.append(f"{key}: material regression")
        summaries[key] = {"direction": METRICS[key], "median_ratio": med,
                          "min_ratio": min(values), "max_ratio": max(values),
                          "improved_pairs": sum(v > 1 for v in values),
                          "adverse_pairs": adverse, "pair_ratios": values}
    # No statistical significance or whole-driver claim from a small manifest.
    any_improvement = any(s["median_ratio"] > 1 and s["improved_pairs"] > len(s["pair_ratios"]) / 2 for s in summaries.values())
    return {"schema": manifest["schema"], "capture_contents_checked": False,
            "environment": metadata, "driver_versions": versions,
            "pair_count": len(pairs), "tolerance_pct": tolerance,
            "metrics": summaries, "pairs": raw_pairs, "blockers": sorted(set(blockers)),
            "passes_declared_checks": not blockers, "observed_median_improvement": any_improvement,
            "scope": "Caller-attested evidence consistency only; no authenticity, significance or whole-driver qualification claim. Investigate individual adverse pairs."}


def verify_artifacts(manifest, directory):
    root = directory.resolve(strict=True)
    verified = 0
    for pair in manifest["pairs"]:
        for role in ("stock", "candidate"):
            capture = pair[role]
            name = capture.get("artifact_path")
            if not nonempty(name) or Path(name).is_absolute():
                raise ValueError(f"{pair['id']} {role}: expected a relative artifact_path")
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"{name}: expected an artifact file inside {root}")
            # For structured evidence, verify and parse the SAME bytes.
            # Legacy raw logs retain streaming hashes and no content claim.
            if manifest["schema"] == 2:
                raw = path.read_bytes()
                digest = hashlib.sha256(raw)
            else:
                with path.open("rb") as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
            if digest.hexdigest() != capture["artifact_sha256"]:
                raise ValueError(f"{name}: artifact digest differs from the manifest")
            if manifest["schema"] == 2:
                actual = load_evidence(raw)
                expected = {"schema": 1, "pair_id": pair["id"], "order": pair["order"],
                            "role": role, "capture": {k:v for k,v in capture.items()
                                if k not in ("artifact_path", "artifact_sha256")}}
                # Type-sensitive canonical comparison avoids bool/int equality
                # and does not depend on JSON key order or whitespace.
                def canonical(value):
                    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False)
                if canonical(actual) != canonical(expected):
                    raise ValueError(f"{name}: capture contents differ from manifest")
            verified += 1
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--artifact-dir", type=Path, help="verify each capture's artifact_path and SHA256 under this directory")
    args = parser.parse_args()
    try:
        manifest = load_evidence(args.manifest.read_text())
        result = compare(manifest)
        if manifest["schema"] == 2 and args.artifact_dir is None:
            raise ValueError("schema 2 requires --artifact-dir")
        if args.artifact_dir is not None:
            result["verified_artifact_count"] = verify_artifacts(manifest, args.artifact_dir)
            result["capture_contents_checked"] = manifest["schema"] == 2
        serialized = json.dumps(result, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(serialized)
    return 0 if result["passes_declared_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
