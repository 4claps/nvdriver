#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Collect one isolated run; validate complete raw data before summarising."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import signal
import subprocess
import time
from identity import binding, normalize_bdf, reported_bdf

FIELDS = ("sample", "waiter", "host_batch_ns", "process_cpu_ns",
          "voluntary_context_switches", "producer_end_to_consumer_end_ns", "correct")


def percentile(values, q):
    if not values:
        raise ValueError("no samples")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def analyse(raw, rounds, waiters):
    reader = csv.DictReader(io.StringIO(raw))
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("unexpected CSV schema")
    batches = {}
    latencies = []
    for row in reader:
        if None in row or any(v is None for v in row.values()):
            raise ValueError("malformed sample")
        s, w = int(row["sample"]), int(row["waiter"])
        host = tuple(float(row[k]) for k in FIELDS[2:5])
        latency = float(row[FIELDS[5]])
        if not 0 <= s < rounds or not 0 <= w < waiters or row["correct"] != "1":
            raise ValueError("invalid sample identity or correctness")
        if not all(math.isfinite(v) and v >= 0 for v in (*host, latency)):
            raise ValueError("invalid metric")
        batch = batches.setdefault(s, (host, set()))
        if batch[0] != host or w in batch[1]:
            raise ValueError("duplicate sample or inconsistent batch counters")
        batch[1].add(w)
        latencies.append(latency)
    if len(batches) != rounds or any(len(b[1]) != waiters for b in batches.values()):
        raise ValueError("missing samples")
    return {"rounds": rounds, "waiters_per_round": waiters,
            "completion_interval_ns": {f"p{int(q*100)}": percentile(latencies, q) for q in (.5,.95,.99)},
            "median_host_batch_ns": statistics.median(b[0][0] for b in batches.values()),
            "median_process_cpu_ns": statistics.median(b[0][1] for b in batches.values()),
            "voluntary_context_switches_total": sum(b[0][2] for b in batches.values()),
            "true_wakeups": None, "gpu_idle_gaps": None, "consumer_start_latency": None,
            "correctness": "all consumer outputs verified",
            "note": "Within-run descriptive percentiles; correlated waiters are not independent trials."}


def run_child(cmd, *, timeout, check=False, **kwargs):
    """Retain the direct child before propagating catchable cancellation."""
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    cancelled = None
    child = None

    def interrupted(signum, _frame):
        nonlocal cancelled
        # Never raise inside Popen: the child may exist without a handle.
        if cancelled is None:
            cancelled = signum

    try:
        for sig in signals:
            signal.signal(sig, interrupted)
        if cancelled is not None:
            raise InterruptedError(f"benchmark interrupted by signal {cancelled}")
        child = subprocess.Popen(cmd, **kwargs)
        deadline = time.monotonic() + timeout
        while cancelled is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(cmd, timeout)
            try:
                child.wait(timeout=min(remaining, 0.1))
                break
            except subprocess.TimeoutExpired:
                pass
        if cancelled is not None:
            raise InterruptedError(f"benchmark interrupted by signal {cancelled}")
        result = subprocess.CompletedProcess(cmd, child.returncode)
        if check:
            result.check_returncode()
        return result
    finally:
        try:
            if child is not None:
                if child.poll() is None:
                    child.kill()
                child.wait()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("stream", "event", "timeline"), required=True)
    parser.add_argument("--waiters", type=int, choices=(1,8,64,512), required=True)
    parser.add_argument("--pattern", choices=("idle","sparse","dense"), required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--label", required=True, help="Exact driver/configuration label")
    parser.add_argument("--pci-bdf", required=True)
    parser.add_argument("--expect-pci-driver", required=True)
    parser.add_argument("--dedicated-no-nvml", action="store_true",
                        help="Dedicated idle test host only, when nvidia-smi is unavailable; no utilization evidence")
    parser.add_argument("--pair-id", type=int)
    parser.add_argument("--arm", choices=("stock","nvdriver"))
    parser.add_argument("--matched-config", type=Path,
                        help="JSON declaration of common clocks, toolkit, OS, workload and instrumentation")
    parser.add_argument("--max-start-utilisation", type=int, default=20)
    a = parser.parse_args()
    if not 1 <= a.rounds <= 10000 or a.timeout <= 0 or not 0 <= a.max_start_utilisation <= 100:
        parser.error("invalid rounds, timeout or utilisation threshold")
    if any(x is not None for x in (a.pair_id,a.arm,a.matched_config)) and not all(x is not None for x in (a.pair_id,a.arm,a.matched_config)):
        parser.error("pair-id, arm and matched-config must be supplied together")
    if a.pair_id is not None and a.pair_id < 0:
        parser.error("invalid pair-id")
    config = None
    if a.matched_config is not None:
        try:
            config = json.loads(a.matched_config.read_text())
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read matched-config: {exc}")
        if not isinstance(config, dict) or any(
            not isinstance(config.get(k), str) or not config[k].strip()
            for k in ("clock_policy", "toolkit", "userspace", "workload", "instrumentation", "stock_version")
        ):
            parser.error("matched-config must declare clock_policy, toolkit, userspace, workload, instrumentation, stock_version")
    bdf = normalize_bdf(a.pci_bdf)
    before = binding(bdf)
    if a.arm and a.expect_pci_driver != ("nvidia" if a.arm=="stock" else "nvidia_rs"):
        parser.error("paired arm requires its exact PCI driver")
    if before["pci_driver"] != a.expect_pci_driver:
        raise SystemExit("unexpected PCI driver; no benchmark launched")
    base = Path(__file__).resolve().parent
    exe = base / ("vulkan_wait" if a.mode == "timeline" else "cuda_wait")
    source = base / ("vulkan_wait.cpp" if a.mode == "timeline" else "cuda_wait.cu")
    # Refuse to overwrite prior evidence.
    a.output.mkdir(parents=True, exist_ok=False)
    gpu = None
    try:
        query = subprocess.run(["nvidia-smi","--query-gpu=pci.bus_id,uuid,name,driver_version,utilization.gpu,clocks.gr,clocks.mem,temperature.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True,text=True,timeout=10,check=True)
        rows = list(csv.reader(io.StringIO(query.stdout)))
        if any(len(row) != 8 for row in rows):
            raise ValueError("unexpected NVML rows")
        candidates = [[v.strip() for v in row] for row in rows if normalize_bdf(row[0]) == bdf]
        if len(candidates) != 1:
            raise ValueError("no unique matching NVML device")
        gpu = candidates[0]
    except (OSError, ValueError, subprocess.SubprocessError):
        if not a.dedicated_no_nvml:
            raise
    if a.arm=="stock" and (gpu is None or gpu[3] != config["stock_version"]):
        raise SystemExit("stock version not independently observed; no benchmark launched")
    version_file = Path("/sys/bus/pci/devices") / bdf / "driver/module/version"
    module_version = version_file.read_text().strip() if version_file.is_file() else None
    # No driver changes. Match the device reported by the actual executable.
    cmd = [str(exe), a.mode, str(a.waiters), a.pattern, str(a.rounds)]
    meta = {"label": a.label, "utc_epoch": time.time(), "kernel": platform.release(),
            "gpu_bdf_uuid_name_driver_util_clocks_temp": gpu, "binding_before": before,
            "module_version": module_version, "pair_id": a.pair_id, "arm": a.arm, "matched_config": config,
            "mode": a.mode, "pattern": a.pattern, "rounds": a.rounds, "waiters": a.waiters, "command": cmd,
            "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "vulkan_driver_files": os.environ.get("VK_DRIVER_FILES"),
            "shader_sha256": hashlib.sha256((base/"dependency.spv").read_bytes()).hexdigest() if a.mode == "timeline" else None,
            "status": "not_started"}
    def save():
        (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    if gpu is not None and not gpu[4].isdigit():
        meta["status"] = "unavailable_utilisation_not_run"
        save()
        raise SystemExit("GPU utilisation unavailable; no benchmark launched")
    if gpu is not None and int(gpu[4]) > a.max_start_utilisation:
        meta["status"] = "busy_gpu_not_run"
        save()
        raise SystemExit("GPU busy; no benchmark launched")
    try:
        with (a.output/"raw.csv").open("w") as raw, (a.output/"stderr.log").open("w") as err:
            result = run_child(cmd,cwd=base,stdout=raw,stderr=err,timeout=a.timeout,check=False)
        meta["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError("benchmark failed; inspect raw evidence")
        after = binding(bdf)
        meta["binding_after"] = after
        if after != before or reported_bdf((a.output/"stderr.log").read_text()) != bdf:
            raise RuntimeError("actual physical device or PCI binding mismatch")
        raw_data = (a.output/"raw.csv").read_bytes()
        meta["raw_sha256"] = hashlib.sha256(raw_data).hexdigest()
        summary = analyse(raw_data.decode(),a.rounds,a.waiters)
        (a.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        meta["status"] = "validated"
    except Exception as exc:
        meta["status"] = "failed"
        meta["failure_type"] = type(exc).__name__
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
