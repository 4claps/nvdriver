#!/usr/bin/env python3
"""Stock-vs-Rust VFIO Parity & Telemetry Diff Bench.

Runs the exact same workload inside disposable QEMU/KVM VFIO VMs on the same GPU
under `--driver stock` and `--driver rust` via `tools/vm/run_vfio_guest.py`,
collects `nvidia-smi -q -x`, `/sys/class/hwmon`, VRAM overhead, power, and workload
results, and diffs the fields into a JSON report. `gsp_init_ms` is read from the
Rust driver's `ga10x: GSP-RM up` line only (first GPU, and only on the code path
that prints it); no stock figure is compared.

Supports `--compare-only` to diff previously captured VFIO guest logs/reports
offline without touching any GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import stat
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUN_VFIO = ROOT / "tools/vm/run_vfio_guest.py"

SMI_XML_START = "NV_PARITY_SMI_XML_START"
HWMON_TO_RE = re.compile(r"^NV_PARITY_HWMON_TIMEOUTS=(\d+)\s*$", re.MULTILINE)
SMI_RC_RE = re.compile(r"^NV_PARITY_SMI_RC=(\d+)\s*$", re.MULTILINE)
SMI_XML_END = "NV_PARITY_SMI_XML_END"
HWMON_START = "NV_PARITY_HWMON_START"
HWMON_END = "NV_PARITY_HWMON_END"

# ga10x_cuda_smoke.py output: `NAME: OK ...`, `GA10X_CUDA_SMOKE_PASS`, `GA10X_CUDA_SMOKE_FAIL: <why>`.
SMOKE_LINE_RE = re.compile(r"^(?:([A-Z][A-Z0-9_]*):\s+(OK)\b|(GA10X_CUDA_SMOKE_PASS)$|(GA10X_CUDA_SMOKE_FAIL)\b:?)\s*(.*)$")
BASELINE_STOCK_VERSION = "580.178.04"  # the only stock driver this parity baseline is defined against
GSP_UP_RE = re.compile(r"ga10x:\s*GSP-RM up:.*?result\s+([0-9a-fA-F]+)\s+")
DEVICE_LINE_RE = re.compile(r"^DEVICE:\s+(.+)$")  # name, compute capability, VRAM: must be the same device
PARITY_LINE_RE = re.compile(r"^\s*(PASS|FAIL|SKIP)\s+([A-Za-z0-9_.:-]+)(?:\s+(.*))?$")

# driver_version / cuda_version are NOT here: both arms run the same host userspace (580.178.04), so any difference is real.
VOLATILE_SMI_FIELDS = {
    "timestamp",
    "temperature.gpu_temp",
    "temperature.gpu_temp_tlimit",
    "temperature.memory_temp",
    "gpu_power_readings.power_draw",
    "gpu_power_readings.instant_power_draw",
    "gpu_power_readings.average_power_draw",
    "power_readings.power_draw",
    "gpu_memory_power_readings.average_power_draw",
    "gpu_memory_power_readings.instant_power_draw",
    "module_power_readings.power_state",
    "module_power_readings.average_power_draw",
    "module_power_readings.instant_power_draw",
    "utilization.gpu_util",
    "utilization.memory_util",
    "fb_memory_usage.reserved",
    "fb_memory_usage.used",
    "fb_memory_usage.free",
    # Change between two runs of the same driver (load, power state, link power saving).
    "clocks",
    "clocks_event_reasons",
    "clocks_event_reasons_counters",
    "clocks_throttle_reasons",
    "performance_state",
    "gpu_power_readings.power_state",
    "power_readings.power_state",
    "voltage",
    "fan_speed",
    "pci.rx_util",
    "pci.tx_util",
    "pci.pci_gpu_link_info.pcie_gen.device_current_link_gen",
    "pci.pci_gpu_link_info.pcie_gen.current_link_gen",
    "pci.pci_gpu_link_info.link_widths.current_link_width",
}

# A volatile field that is not a "<number>[ unit]" reading may differ only between the values listed here
# (whole-value match); any other text, however it is spelled, stays strict. Every ignored difference is
# listed in the output (`volatile_deltas`, `volatile_check_details`).
VOLATILE_VALUE_PATTERNS = {
    "timestamp": r"\w{3} \w{3}\s+\d{1,2} \d{2}:\d{2}:\d{2} \d{4}",
    "performance_state": r"P(?:1[0-5]|[0-9])",
    "gpu_power_readings.power_state": r"P(?:1[0-5]|[0-9])",
    "power_readings.power_state": r"P(?:1[0-5]|[0-9])",
    "module_power_readings.power_state": r"P(?:1[0-5]|[0-9])",
    "clocks_event_reasons": r"(?:Not )?Active",
    "clocks_throttle_reasons": r"(?:Not )?Active",
}


def extract_block(text: str, start_marker: str, end_marker: str) -> str | None:
    """The text between the markers; None when neither marker is present; ValueError when the block is not exactly
    one well-formed pair (a repeated or unpaired marker would let a stale or forged block stand for the probe)."""
    n_start, n_end = text.count(start_marker), text.count(end_marker)
    if n_start == 0 and n_end == 0:
        return None
    if n_start != 1 or n_end != 1:
        raise ValueError(f"{n_start} start and {n_end} end markers; exactly one well-formed pair is required")
    s_idx = text.index(start_marker) + len(start_marker)
    e_idx = text.index(end_marker)
    if e_idx < s_idx:
        raise ValueError("the end marker comes before the start marker")
    return text[s_idx:e_idx].strip()


def _xml_to_dict(elem: ET.Element) -> Any:
    children = list(elem)
    if not children:
        text = (elem.text or "").strip()
        return text
    out: dict[str, Any] = {}
    for ch in children:
        val = _xml_to_dict(ch)
        if ch.tag in out:
            existing = out[ch.tag]
            if isinstance(existing, list):
                existing.append(val)
            else:
                out[ch.tag] = [existing, val]
        else:
            out[ch.tag] = val
    return out


def parse_nvidia_smi_xml(xml_text: str) -> dict[str, Any]:
    """Parse `nvidia-smi -q -x` output into a normalized dictionary."""
    if not xml_text or "<nvidia_smi_log>" not in xml_text:
        return {}
    start = xml_text.index("<nvidia_smi_log>")
    end = xml_text.rfind("</nvidia_smi_log>")
    if end < 0:
        return {}
    try:
        root = ET.fromstring(xml_text[start : end + len("</nvidia_smi_log>")])
    except ET.ParseError:
        return {}
    gpus = [{**_xml_to_dict(gpu), "gpu_id": gpu.get("id")} for gpu in root.findall("gpu") if len(gpu)]  # the attribute names the device
    if not gpus:
        return {}
    ts = root.findtext("timestamp")
    return {
        **({"timestamp": ts} if ts is not None else {}),  # kept when present: drift is volatile, absence stays strict
        "driver_version": root.findtext("driver_version"),
        "cuda_version": root.findtext("cuda_version"),
        "attached_gpus": root.findtext("attached_gpus"),
        "gpus": gpus,
    }


def parse_hwmon_block(block: str) -> dict[str, dict[str, str]]:
    """Parse `hwmon_name[@gpu_id]:channel=value` lines emitted inside the guest."""
    devices: dict[str, dict[str, str]] = {}
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line or ":" not in line:
            continue
        lhs, val = line.split("=", 1)
        if ":" not in lhs:
            continue
        dev_key, chan = lhs.rsplit(":", 1)
        devices.setdefault(dev_key.strip(), {})[chan.strip()] = val.strip()
    return devices


def parse_workload_summary(log_text: str) -> dict[str, Any]:
    """Extract JSON suite results and PASS/FAIL/SKIP status lines from a guest serial log."""
    rvg = _rvg()
    suite_jsons = rvg.parse_suite_summaries(log_text)
    suite_json = suite_jsons[-1] if suite_jsons else None
    checks: dict[str, dict[str, str]] = {}
    for raw_line in log_text.splitlines():
        s = raw_line.strip()
        m = PARITY_LINE_RE.match(s)
        sm = None if m else SMOKE_LINE_RE.match(s)
        if sm:
            name = sm.group(1) or sm.group(3) or sm.group(4)
            status, detail = ("FAIL" if sm.group(4) else "PASS"), sm.group(5).strip()
            m = None
        unparsed = not (m or sm) and re.match(r"FAIL\b", s) is not None  # a FAIL line of any other shape is still a failure
        dm = DEVICE_LINE_RE.match(s)
        if dm and not (m or sm):
            m, sm = None, None
            checks["DEVICE" if "DEVICE" not in checks else f"DEVICE#{sum(k.startswith('DEVICE') for k in checks) + 1}"] = {
                "status": "INFO", "detail": dm.group(1).strip()}
            continue
        if m or sm or unparsed:
            # Every occurrence is its own instance (per-GPU repeats of one check name must not
            # overwrite each other): name, name#2, name#3 ... in log order.
            if m:
                name, status, detail = m.group(2), m.group(1), (m.group(3) or "").strip()
            elif unparsed:
                name, status, detail = "FAIL_UNPARSED", "FAIL", s
            key = name
            n = 1
            while key in checks:
                n += 1
                key = f"{name}#{n}"
            checks[key] = {"status": status, "detail": detail}
    gsp_match = GSP_UP_RE.search(log_text)
    gsp_init_ms = int(gsp_match.group(1), 16) if gsp_match else None
    return {
        "suite_json": suite_json,
        "suite_jsons": suite_jsons,
        # Any retained summary with passed=false fails parity (a later suite must not hide it).
        "suite_failed": not rvg.suites_passed(suite_jsons),
        "checks": checks,
        "gsp_init_ms": gsp_init_ms,
        "counts": {
            "pass": sum(1 for v in checks.values() if v["status"] == "PASS"),
            "fail": sum(1 for v in checks.values() if v["status"] == "FAIL"),
            "skip": sum(1 for v in checks.values() if v["status"] == "SKIP"),
        },
    }


def _as_dict(v: Any) -> dict[str, Any]:
    """A repeated XML element arrives as a list; use its first mapping, never call .get() on a list."""
    if isinstance(v, list):
        v = next((x for x in v if isinstance(x, dict)), {})
    return v if isinstance(v, dict) else {}


def _parse_num_unit(val: Any) -> float | None:
    if not isinstance(val, str):
        return None
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:MiB|GiB|W|C|MHz|%)?\s*$", val)
    return float(m.group(1)) if m else None


POWER_KEYS = ("power_draw", "average_power_draw", "instant_power_draw")

def _power_fields(pwr: dict[str, Any]) -> dict[str, float]:
    """Every numeric power reading by its field name (a delta is taken from one field both arms report)."""
    return {k: v for k in POWER_KEYS if (v := _parse_num_unit(pwr.get(k))) is not None}

def _power_diff(a: dict[str, float], b: dict[str, float]) -> float | None:
    """Delta of the first field both arms report; None when they share none (never average minus instantaneous)."""
    return next((round(b[k] - a[k], 2) for k in POWER_KEYS if k in a and k in b), None)

def _power_w(pwr: dict[str, Any]) -> float | None:
    """First numeric power reading; a key that says N/A falls through to the next (older drivers print only `power_draw`)."""
    for key in POWER_KEYS:
        v = _parse_num_unit(pwr.get(key))
        if v is not None:
            return v
    return None


def _gpu_hwmon(hwmon: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """Only the GPU driver's hwmon devices: nvdriver (rust) if any, else nvidia (stock). Other devices
    (CPU, NVMe) the probe also emits never decide channel naming."""
    for name in ("nvdriver", "nvidia"):
        dev = {k: v for k, v in hwmon.items() if k == name or k.startswith(name + "@")}
        if dev:
            return dev
    return {}


def _gpu_metrics(gpu: Any) -> dict[str, Any]:
    gpu = _as_dict(gpu)
    fb = _as_dict(gpu.get("fb_memory_usage"))
    pwr = _as_dict(gpu.get("gpu_power_readings")) or _as_dict(gpu.get("power_readings"))
    return {"reserved_vram_mib": _parse_num_unit(fb.get("reserved")), "total_vram_mib": _parse_num_unit(fb.get("total")),
            "power_draw_w": _power_w(pwr), "power_fields": _power_fields(pwr)}


def _diff(a: Any, b: Any, digits: int) -> float | None:
    def num(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    return round(b - a, digits) if num(a) and num(b) else None


def extract_telemetry_metrics(
    smi: dict[str, Any],
    hwmon: dict[str, dict[str, str]],
    report: dict[str, Any],
    log_text: str,
    prefix_gpu_id: bool | None = None,
) -> dict[str, Any]:
    summary = parse_workload_summary(log_text)
    gpus = smi.get("gpus") or []
    gpu0 = gpus[0] if gpus else {}
    gpu0 = _as_dict(gpu0)
    fb = _as_dict(gpu0.get("fb_memory_usage"))
    pwr = _as_dict(gpu0.get("gpu_power_readings")) or _as_dict(gpu0.get("power_readings"))
    matched_devs = sorted(_gpu_hwmon(hwmon).items())
    nv_hwmon: dict[str, str] = {}
    if prefix_gpu_id is None:
        prefix_gpu_id = len(matched_devs) > 1 or any("@" in k for k, _ in matched_devs)
    for dev_key, chans in matched_devs:
        gpu_id = dev_key.split("@", 1)[1] if "@" in dev_key else dev_key
        for chan, val in chans.items():
            full_chan = f"{gpu_id}/{chan}" if prefix_gpu_id else chan
            nv_hwmon[full_chan] = val
    return {
        "elapsed_ms": report.get("elapsed_ms"),
        "gsp_init_ms": summary["gsp_init_ms"],
        "reserved_vram_mib": _parse_num_unit(fb.get("reserved")),
        "total_vram_mib": _parse_num_unit(fb.get("total")),
        "power_draw_w": _power_w(pwr),
        "power_fields": _power_fields(pwr),
        "gpu_id": gpu0.get("gpu_id"),
        "per_gpu": {str(_as_dict(g).get("gpu_id")): _gpu_metrics(g) for g in gpus if _as_dict(g).get("gpu_id")},
        "hwmon_channels": sorted(nv_hwmon.keys()),
        "hwmon_values": {k: nv_hwmon[k] for k in sorted(nv_hwmon.keys())},
        "hwmon_channel_count": len(nv_hwmon),
        "workload_counts": summary["counts"],
    }


_READING_RE = re.compile(r"^\s*-?\d+(\.\d+)?(?:\s*([A-Za-z%/]+))?\s*$")
_SENTINEL_RE = re.compile(r"n/a|unknown|error|not supported|unavailable|\[.*\]", re.IGNORECASE)


def _value_class(v: Any) -> tuple[str, str]:
    """('num', unit) for "<number>[ unit]", ('sentinel', '') for N/A / error markers, else ('text', '')."""
    if isinstance(v, bool):
        return ("bool", "")  # never numeric: true vs 2 is a change, not drift
    if isinstance(v, (int, float)):
        return ("num", "")
    text = str(v)
    m = _READING_RE.match(text)
    if m:
        return ("num", (m.group(2) or "").lower())
    return ("sentinel", "") if _SENTINEL_RE.search(text) else ("text", "")


def diff_nested(
    stock: Any,
    rust: Any,
    *,
    prefix: str = "",
    volatile_fields: set[str] | None = None,
    leaf_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Diff two nested dicts/lists, separating strict mismatches from volatile telemetry deltas."""
    volatile = volatile_fields if volatile_fields is not None else VOLATILE_SMI_FIELDS
    strict: list[dict[str, Any]] = []
    vol_deltas: list[dict[str, Any]] = []

    def vol_entry(path: str) -> str | None:
        # A volatile entry names a field or a whole subtree, matched on whole path segments.
        normalized = re.sub(r"\[\d+\]", "", path)  # list indices are not part of a field name
        dotted = f".{normalized}."
        if leaf_only:  # a timing field itself, never a count below it (`elapsed_ms.iterations`)
            return next((vf for vf in sorted(volatile) if prefix == vf or prefix.endswith(f".{vf}")), None)
        return next((vf for vf in sorted(volatile) if f".{vf}." in dotted), None)

    def text_allowed(entry: str, *values: Any) -> bool:
        pat = VOLATILE_VALUE_PATTERNS.get(entry)
        return pat is not None and all(re.fullmatch(pat, str(v)) for v in values)

    if isinstance(stock, dict) and isinstance(rust, dict):
        for k in sorted(set(stock.keys()) | set(rust.keys())):
            path = f"{prefix}.{k}" if prefix else k
            if k not in stock:
                strict.append({"field": path, "stock": None, "rust": rust[k]})  # presence is never volatile
            elif k not in rust:
                strict.append({"field": path, "stock": stock[k], "rust": None})
            else:
                s_sub, v_sub = diff_nested(stock[k], rust[k], prefix=path, volatile_fields=volatile, leaf_only=leaf_only)
                strict.extend(s_sub)
                vol_deltas.extend(v_sub)
    elif isinstance(stock, list) and isinstance(rust, list):
        if len(stock) != len(rust):
            strict.append({"field": f"{prefix}.length", "stock": len(stock), "rust": len(rust)})
        for idx, (s_item, r_item) in enumerate(zip(stock, rust, strict=False)):  # length mismatch already recorded above
            s_sub, v_sub = diff_nested(s_item, r_item, prefix=f"{prefix}[{idx}]", volatile_fields=volatile, leaf_only=leaf_only)
            strict.extend(s_sub)
            vol_deltas.extend(v_sub)
    elif stock != rust or isinstance(stock, bool) != isinstance(rust, bool):  # True == 1 in Python
        entry = {"field": prefix, "stock": stock, "rust": rust}
        # Only value drift is exempt: both sides scalar and of the same class, where a reading is
        # numeric only if the whole value is "<number>[ unit]" ("41 C"), not merely contains digits.
        both_scalar = not isinstance(stock, (dict, list)) and not isinstance(rust, (dict, list))
        s_cls = _value_class(stock) if both_scalar else None
        entry_name = vol_entry(prefix)
        # numeric: same unit; text: both values on the field's allowed list; sentinels and anything else: strict
        ok = entry_name is not None and s_cls is not None and s_cls == _value_class(rust) and (
            s_cls[0] == "num" or (s_cls[0] == "text" and text_allowed(entry_name, stock, rust)))
        (vol_deltas if ok else strict).append(entry)
    return strict, vol_deltas


def _rvg() -> Any:
    sys.path.insert(0, str(RUN_VFIO.parent))
    try:
        import run_vfio_guest as rvg
    finally:
        sys.path.pop(0)
    return rvg


def verdict_problem(report: Any) -> str | None:
    """Why `report` carries no usable verdict, or None. `state` must be a final state, `passed` a real bool,
    and the two must agree (passed <=> state "passed"); any other shape is refused, never read as truthy."""
    if not isinstance(report, dict):
        return "the report is not a JSON object"
    state, passed = report.get("state"), report.get("passed")
    if not isinstance(state, str) or state not in _rvg().FINAL_STATES:
        return f"report state is {state!r}, not a final verdict (passed/failed): {report.get('error') or 'run not finished'}"
    if report.get("live_children"):
        return "report lists live children: the run did not end cleanly"
    if type(passed) is not bool:
        return f"report `passed` is {passed!r}, not a boolean"
    if passed != (state == "passed"):
        return f"report `passed` ({passed}) disagrees with its state {state!r}"
    return None


def check_report_binding(report: Any, log_bytes: bytes, driver: str, allow_stock_version: bool = False) -> None:
    """Refuse a report that is not this arm's: wrong/missing driver, or a log it was not derived from."""
    import hashlib
    if isinstance(report, dict) and (why := verdict_problem(report)):
        raise ValueError(why)
    if not isinstance(report, dict) or report.get("driver") != driver:
        raise ValueError(f"report does not declare driver={driver!r} (got {report.get('driver') if isinstance(report, dict) else None!r})")
    if driver == "stock" and not (isinstance(report.get("stock_module_version"), str) and report["stock_module_version"]):
        raise ValueError("stock report records no stock_module_version (read from the staged module, not the running driver)")
    if driver == "stock" and report["stock_module_version"] != BASELINE_STOCK_VERSION and not allow_stock_version:
        raise ValueError(f"stock baseline is {report['stock_module_version']}, not {BASELINE_STOCK_VERSION} "
                         "(pass --allow-stock-version to compare against it knowingly)")
    want = report.get("log_sha256")
    if not isinstance(want, str) or hashlib.sha256(log_bytes).hexdigest() != want:
        raise ValueError("log does not match the report's log_sha256 (stale, replaced or foreign log)")


def build_guest_probe_command(workload_cmd: str) -> str:
    """Wrap `workload_cmd` inside a guest shell snippet that also captures nvidia-smi XML & hwmon."""
    hwmon_probe = (
        f'echo "{HWMON_START}"; '
        'for h in /sys/class/hwmon/hwmon*; do '
        '[ -r "$h/name" ] || continue; '
        'hn=$(cat "$h/name" 2>/dev/null); '
        'dev_id=$(basename "$(readlink -f "$h/device" 2>/dev/null)" 2>/dev/null || basename "$h"); '
        'for f in "$h"/*_input "$h"/*_average "$h"/*_mhz "$h"/*_pct "$h"/*_cap; do '
        '[ -r "$f" ] || continue; '
        'val=$(timeout 5 cat "$f" 2>/dev/null); rc=$?; '
        '[ $rc = 0 ] && [ -n "$val" ] || { case $rc in 0|124|137|143) hw_to=$((hw_to+1));; esac; continue; }; '
        'echo "$hn@$dev_id:${f##*/}=$val"; '
        'done; '
        'done; '
        f'echo "{HWMON_END}"; '
        'echo "NV_PARITY_HWMON_TIMEOUTS=${hw_to:-0}"'
    )
    smi_probe = (
        f'echo "{SMI_XML_START}"; '
        'timeout 30 nvidia-smi -q -x 2>/dev/null && smi_rc=0 || smi_rc=$?; '
        f'echo "{SMI_XML_END}"; '
        'echo "NV_PARITY_SMI_RC=$smi_rc"'
    )
    # Newlines (not ';') delimit the workload so a trailing ';' or '# comment' cannot swallow the probes.
    # dmesg -n 1 + leading newline keep kernel console lines out of the captured XML/hwmon blocks.
    return f"(\n(\n{workload_cmd}\n)\nWL_RC=$?\nPK=$(cut -f1 /proc/sys/kernel/printk 2>/dev/null)\ndmesg -n 1 2>/dev/null\necho\n{smi_probe}\n{hwmon_probe}\n[ -n \"$PK\" ] && dmesg -n \"$PK\" 2>/dev/null\nexit $WL_RC\n)"


def resolve_default_workload_cmd() -> str:
    cuda_smoke = ROOT / "tools/vm/ga10x_cuda_smoke.py"
    if cuda_smoke.is_file():
        return (
            "LD_LIBRARY_PATH=/repo/target/stock-580.178.04/userspace:/usr/lib/x86_64-linux-gnu "
            "python3 /repo/tools/vm/ga10x_cuda_smoke.py"
        )
    return '/repo/target/hardware-hello/cuda-parity-suite /repo/target/hardware-hello/native_hello.sm70.cubin "$GPU_BDF"'


REQUIRED_CONFIG = ("cmd", "kernel_sha256", "ignored_inputs", "host_firmware", "guest_devices")


def _has_unknown(v: Any) -> bool:
    """True when `v` is None or a dict or list holding a None anywhere below."""
    if isinstance(v, (dict, list)):
        return any(_has_unknown(x) for x in (v.values() if isinstance(v, dict) else v))
    return v is None


# The identity run_vfio_guest.tree_identity() writes: every field must be present for the checkout to be known.
TREE_FIELDS = ("head", "diff_sha256", "tracked_sha256", "untracked_sha256")


def config_problems(stock_report: Any, rust_report: Any, *, same_invocation: bool = False) -> list[dict[str, Any]]:
    """The one place both arms are checked for having run the same experiment: same GPUs, same recorded
    configuration (command text, kernel and ROM hashes, the checkout's `tree` identity, the ignored workload
    directories, host userspace and firmware digests, the guest device layout ...), every one of them known, a known tree, and no host-side input whose contents are not hashed (--home-mount,
    --extra-blk) unless both arms ran in this one invocation (then path, size and mtime must match, which
    the equality below enforces). Used by the live run and --compare-only alike; any doubt refuses."""
    out: list[dict[str, Any]] = []
    s_cfg, r_cfg = (r.get("config") if isinstance(r, dict) else None for r in (stock_report, rust_report))
    if not isinstance(s_cfg, dict) or not isinstance(r_cfg, dict):
        return [{"field": "config", "problem": "an arm records no configuration; use run directories written by run_vfio_guest.py"}]
    s_bdfs, r_bdfs = (r.get("bdfs") for r in (stock_report, rust_report))
    if not s_bdfs or s_bdfs != r_bdfs:
        out.append({"field": "bdfs", "stock": s_bdfs, "rust": r_bdfs})
    for k in sorted(set(s_cfg) | set(r_cfg)):
        if s_cfg.get(k) != r_cfg.get(k):
            out.append({"field": f"config.{k}", "stock": s_cfg.get(k), "rust": r_cfg.get(k)})
    for arm, rep, cfg in (("stock", stock_report, s_cfg), ("rust", rust_report, r_cfg)):
        for where, holder in (("report", rep), ("config", cfg)):
            if "repo_rw" in holder and holder["repo_rw"] is not False:  # an old runner exported the checkout writable
                out.append({"field": f"{where}.repo_rw.{arm}", "problem": "the guest may have had a writable checkout (repo_rw present and not false)"})
        for k in REQUIRED_CONFIG:  # equal-but-unknown (None, missing, empty) in both arms is not "the same experiment"
            v = cfg.get(k)
            if v in (None, "", {}, []) or _has_unknown(v):
                out.append({"field": f"config.{k}.{arm}", "problem": "missing or unknown in the recorded configuration"})
        if not isinstance(cfg.get("cmd"), str) and cfg.get("cmd") is not None:  # the runner writes the command as one string
            out.append({"field": f"config.cmd.{arm}", "problem": "not a string (the runner never writes this)"})
        rom, rom_hash = cfg.get("romfile"), cfg.get("romfile_sha256")
        if type(rom) is not bool:  # the runner always writes it: absent means an older or foreign report
            out.append({"field": f"config.romfile.{arm}", "problem": "the report does not say whether a ROM file was used"})
        elif rom and not (isinstance(rom_hash, str) and re.fullmatch(r"[0-9a-f]{64}", rom_hash)):
            out.append({"field": f"config.romfile_sha256.{arm}", "problem": "a ROM file was used but its hash is unknown"})
        elif not rom and rom_hash is not None:
            out.append({"field": f"config.romfile_sha256.{arm}", "problem": "a hash is recorded although no ROM file was used"})
        if not isinstance(cfg.get("host_userspace"), dict) or not cfg.get("host_userspace") or _has_unknown(cfg.get("host_userspace")):
            out.append({"field": f"config.host_userspace.{arm}", "problem": "missing, or a host userspace file could not be hashed"})
        tree = cfg.get("tree")
        if not isinstance(tree, dict) or not all(isinstance(tree.get(k), str) and tree.get(k) not in ("", "unknown") for k in TREE_FIELDS):
            out.append({"field": f"config.tree.{arm}", "problem": "the checkout's identity is unknown (git failed or the report predates it)"})
        if (cfg.get("home_mount") or cfg.get("extra_blk")) and not same_invocation:
            out.append({"field": f"config.host_inputs.{arm}", "problem": (
                "--home-mount/--extra-blk contents are not hashed, so such reports are refused; only the two arms of one "
                "parity invocation (which passes neither option) are accepted")})
    return out


# A check detail is compared as text, except what may legitimately differ between two runs of one workload:
# a number with a clock/power/temperature/time unit (sizes and percentages are not volatile), and the existing volatile fields (elapsed_ms, duration_ms). Hex digests, integers
# without a unit and all words must be equal.
_VOLATILE_DETAIL = re.compile(
    r"\b(?P<key>elapsed_ms|duration_ms)=-?\d+(?:\.\d+)?"
    r"|(?<![\w.])-?\d+(?:\.\d+)?\s*(?P<unit>W|C|MHz|GHz|ms|us)(?!\w)")


def uvm_problem(stock_report: Any) -> tuple[bool | None, dict[str, Any] | None]:
    """(uvm_loaded, strict_diff) for the stock arm. The default suite needs UVM and a custom command may use it,
    so a stock arm without nvidia-uvm.ko is never a plain pass; a report that does not say is refused."""
    rec = stock_report.get("stock") if isinstance(stock_report, dict) else None
    loaded = rec.get("uvm_loaded") if isinstance(rec, dict) else None
    if not isinstance(loaded, bool):
        return None, {"field": "stock.uvm_loaded", "problem": "the stock report does not record whether nvidia-uvm.ko was loaded"}
    if loaded:
        return True, None
    cfg = stock_report.get("config")
    cmd = cfg.get("cmd") if isinstance(cfg, dict) else ""
    cmd = cmd if isinstance(cmd, str) else ""  # a malformed field is just "not the default suite"
    if resolve_default_workload_cmd() in cmd:
        return False, {"field": "stock.uvm_loaded", "problem": "the default suite needs UVM and the stock arm ran without nvidia-uvm.ko: refused"}
    return False, {"field": "stock.uvm_loaded", "problem": (
        "custom command: the stock arm ran WITHOUT UVM (nvidia-uvm.ko missing from its module directory), "
        "so the rust arm was not compared against a stock baseline that could serve UVM: not a pass")}


def _detail_signature(detail: str) -> str:
    """The detail with each volatile number replaced by a marker that keeps its key or unit (`5 ms` != `5 us`)."""
    return _VOLATILE_DETAIL.sub(lambda m: f"<volatile:{m.group('key') or m.group('unit')}>", detail)


def compare_artifacts(
    stock_report: dict[str, Any],
    stock_log: str,
    rust_report: dict[str, Any],
    rust_log: str,
    *,
    same_invocation: bool = False,
) -> dict[str, Any]:
    """Compare stock vs rust VFIO guest reports and serial logs into a structured diff."""
    # Only the dedicated probe block counts: an empty or missing probe is missing telemetry, never a reason to
    # scan the whole log (XML the workload printed earlier would stand in for the probe).
    block_strict: list[dict[str, Any]] = []

    def block(arm: str, log: str, what: str, start: str, end: str, required: bool = False) -> str:
        try:
            got = extract_block(log, start, end)
            if got is None and required:
                block_strict.append({"field": f"{what}.block.{arm}", "problem": "the probe block is missing"})
            return got or ""
        except ValueError as exc:  # treated as missing telemetry AND named
            block_strict.append({"field": f"{what}.block.{arm}", "problem": str(exc)})
            return ""
    stock_smi = parse_nvidia_smi_xml(block("stock", stock_log, "smi", SMI_XML_START, SMI_XML_END))
    rust_smi = parse_nvidia_smi_xml(block("rust", rust_log, "smi", SMI_XML_START, SMI_XML_END))
    stock_hwmon = parse_hwmon_block(block("stock", stock_log, "hwmon", HWMON_START, HWMON_END, True))
    rust_hwmon = parse_hwmon_block(block("rust", rust_log, "hwmon", HWMON_START, HWMON_END, True))
    for arm, log in (("stock", stock_log), ("rust", rust_log)):
        h = next(iter(HWMON_TO_RE.findall(log[log.rfind(HWMON_END) + 1:] if HWMON_END in log else "")[-1:]), None)  # the record after the probe block, never one the workload printed  # the probe runs after the workload: its record is the last
        if h is None:  # the probe always prints it: a missing or garbled record is not "no timeouts"
            block_strict.append({"field": f"hwmon.timeouts.{arm}", "problem": "the NV_PARITY_HWMON_TIMEOUTS record is missing or malformed"})
        elif int(h) != 0:  # a hung read is dropped from the block: name it, never read it as a missing channel
            block_strict.append({"field": f"hwmon.timeouts.{arm}", "problem": f"{h} hwmon read(s) timed out in the guest"})
        m = next(iter(SMI_RC_RE.findall(log[log.rfind(SMI_XML_END) + 1:] if SMI_XML_END in log else "")[-1:]), None)
        if m is None:
            block_strict.append({"field": f"smi.rc.{arm}", "problem": "the NV_PARITY_SMI_RC record is missing or malformed"})
        elif int(m) != 0:  # nvidia-smi failed or timed out in the guest: say why the XML is empty
            block_strict.append({"field": f"smi.rc.{arm}", "problem": f"nvidia-smi -q -x exited {m} in the guest"})

    stock_wl = parse_workload_summary(stock_log)
    rust_wl = parse_workload_summary(rust_log)

    smi_strict: list[dict[str, Any]] = []
    smi_volatile: list[dict[str, Any]] = []
    if stock_smi and rust_smi:
        ids_ok = True
        for arm, smi, rep in (("stock", stock_smi, stock_report), ("rust", rust_smi, rust_report)):
            ids = [g.get("gpu_id") for g in smi["gpus"]]
            if None in ids or "" in ids or len(set(ids)) != len(ids):
                ids_ok = False
                smi_strict.append({"field": f"smi.gpu_id.{arm}", "problem": f"GPU ids missing or duplicated: {ids}"})
            want = len(rep.get("bdfs") or [])
            if len(ids) != want or not want:  # one SMI GPU per selected card, in every arm
                smi_strict.append({"field": f"smi.coverage.{arm}", "problem": f"{len(ids)} GPU(s) in nvidia-smi for {want} selected card(s)"})
        for arm, smi in (("stock", stock_smi), ("rust", rust_smi)):
            dv = smi.get("driver_version")  # "missing in both", or "N/A" in both, must not read as "equal"
            if not isinstance(dv, str) or not re.fullmatch(r"\d+(?:\.\d+)+", dv.strip()):
                smi_strict.append({"field": f"smi.driver_version.{arm}", "problem": f"nvidia-smi reported no driver version number ({dv!r})"})
        if ids_ok:
            # The ids are guest PCI addresses; config.guest_devices (compared in config_problems) says both arms gave
            # the same slot to the same card, so GPUs are matched by id, not by their order in the XML.
            def by_id(smi: dict[str, Any]) -> dict[str, Any]:
                return {**smi, "gpus": {str(g["gpu_id"]).replace(".", "-"): g for g in smi["gpus"]}}
            smi_strict_d, smi_volatile = diff_nested(by_id(stock_smi), by_id(rust_smi), prefix="smi")
            smi_strict += smi_strict_d
        else:
            smi_strict_d, smi_volatile = diff_nested({**stock_smi, "gpus": None}, {**rust_smi, "gpus": None}, prefix="smi")
            smi_strict += smi_strict_d
    else:
        smi_strict = [{"field": "smi", "stock": bool(stock_smi), "rust": bool(rust_smi)}]
    suite_strict: list[dict[str, Any]] = []
    suite_volatile: list[dict[str, Any]] = []
    multi = len(stock_wl["suite_jsons"]) > 1 or len(rust_wl["suite_jsons"]) > 1
    if stock_wl["suite_json"] is not None or rust_wl["suite_json"] is not None:
        suite_strict, suite_volatile = diff_nested(
            (stock_wl["suite_jsons"] if multi else stock_wl["suite_json"]) or {},
            (rust_wl["suite_jsons"] if multi else rust_wl["suite_json"]) or {},
            prefix="suite",
            volatile_fields={"elapsed_ms", "duration_ms"},
            leaf_only=True,
        )

    # Strict: both arms ran the same checks with the same status. A check present in one arm only, or
    # SKIP against PASS, fails and is named; SKIP/SKIP is listed as not exercised (never counted as evidence).
    check_regressions: list[dict[str, Any]] = []
    not_exercised: list[str] = []
    volatile_details: list[dict[str, Any]] = []
    all_checks = sorted(set(stock_wl["checks"].keys()) | set(rust_wl["checks"].keys()))
    for chk in all_checks:
        s_st = stock_wl["checks"].get(chk, {}).get("status")
        r_st = rust_wl["checks"].get(chk, {}).get("status")
        s_d = stock_wl["checks"].get(chk, {}).get("detail", "")
        r_d = rust_wl["checks"].get(chk, {}).get("detail", "")
        if s_st != r_st or "FAIL" in (s_st, r_st):
            check_regressions.append({"check": chk, "stock": s_st, "rust": r_st})
        elif _detail_signature(s_d) != _detail_signature(r_d):
            check_regressions.append({"check": chk, "stock": s_st, "rust": r_st, "stock_detail": s_d, "rust_detail": r_d})
        elif s_st == "SKIP":
            not_exercised.append(chk)
        elif s_d != r_d:
            volatile_details.append({"check": chk, "stock_detail": s_d, "rust_detail": r_d})

    # An arm must have exercised something: a PASS check or a passing suite summary. SKIP-only or
    # empty output proves nothing, so the comparison fails rather than passing on nothing.
    def _exercised(wl: dict[str, Any]) -> bool:
        return any(c["status"] == "PASS" for c in wl["checks"].values()) or (
            bool(wl["suite_jsons"]) and not wl["suite_failed"])

    config_strict = config_problems(stock_report, rust_report, same_invocation=same_invocation)
    evidence_strict = [
        {"field": f"workload_evidence.{arm}", "problem": "nothing was exercised"}
        for arm, wl in (("stock", stock_wl), ("rust", rust_wl))
        if not _exercised(wl)
    ]

    stock_gpu_hw, rust_gpu_hw = _gpu_hwmon(stock_hwmon), _gpu_hwmon(rust_hwmon)
    if stock_gpu_hw and rust_gpu_hw:
        s_tagged = any("@" in k for k in stock_gpu_hw)
        r_tagged = any("@" in k for k in rust_gpu_hw)
        if s_tagged and r_tagged:
            s_prefix: bool | None = True
            r_prefix: bool | None = True
        elif len(stock_report.get("bdfs") or []) > 1:  # several cards: an untagged channel cannot be matched to one
            s_prefix = r_prefix = None
        else:
            s_prefix = None if len(stock_gpu_hw) > 1 else False
            r_prefix = None if len(rust_gpu_hw) > 1 else False
    else:
        s_prefix = None
        r_prefix = None
    stock_metrics = extract_telemetry_metrics(stock_smi, stock_hwmon, stock_report, stock_log, prefix_gpu_id=s_prefix)
    rust_metrics = extract_telemetry_metrics(rust_smi, rust_hwmon, rust_report, rust_log, prefix_gpu_id=r_prefix)
    missing_hw = sorted(set(stock_metrics["hwmon_channels"]) - set(rust_metrics["hwmon_channels"]))
    hwmon_strict = [{"field": "hwmon.missing_in_rust", "channels": missing_hw}] if missing_hw else []  # a gap, not telemetry
    s_vals, r_vals = stock_metrics["hwmon_values"], rust_metrics["hwmon_values"]
    odd = sorted(c for c in set(s_vals) & set(r_vals) if _value_class(s_vals[c]) != _value_class(r_vals[c]))
    if odd:  # a numeric channel that reads as text or N/A in one arm is a difference, not telemetry
        hwmon_strict.append({"field": "hwmon.value_class", "channels": odd})

    if len(stock_report.get("bdfs") or []) > 1:  # several GPUs: an untagged reading cannot be tied to one of them
        for arm, gh in (("stock", stock_gpu_hw), ("rust", rust_gpu_hw)):
            if any("@" not in k for k in gh):
                hwmon_strict.append({"field": f"hwmon.identity.{arm}", "problem": "hwmon readings carry no GPU id with several GPUs selected"})

    same_first_gpu = stock_metrics["gpu_id"] == rust_metrics["gpu_id"]
    verdict_strict = [{"field": f"report.{arm}", "problem": why} for arm, rep in (("stock", stock_report), ("rust", rust_report))
                      if (why := verdict_problem(rep))]
    uvm_loaded, uvm_strict = uvm_problem(stock_report)
    if uvm_strict:
        verdict_strict.append(uvm_strict)
    passed = (
        stock_report.get("passed") is True
        and rust_report.get("passed") is True
        and not verdict_strict
        and not block_strict
        and len(smi_strict) == 0
        and len(suite_strict) == 0
        and len(check_regressions) == 0
        and len(evidence_strict) == 0
        and len(config_strict) == 0
        and len(hwmon_strict) == 0
        and not stock_wl["suite_failed"]
        and not rust_wl["suite_failed"]
    )
    return {
        "passed": passed,
        "stock_uvm_loaded": uvm_loaded,
        "stock": {
            "passed": stock_report.get("passed") is True,
            "clean_unload": stock_report.get("clean_unload"),
            "metrics": stock_metrics,
        },
        "rust": {
            "passed": rust_report.get("passed") is True,
            "clean_unload": rust_report.get("clean_unload"),
            "metrics": rust_metrics,
        },
        "perf_delta": {
            "elapsed_ms_diff": _diff(stock_metrics["elapsed_ms"], rust_metrics["elapsed_ms"], 1),
            # The single-GPU figures compare the same card: the first GPU of each arm only when both carry one id.
            **{f"{k}_diff": (_diff(stock_metrics[k], rust_metrics[k], d) if same_first_gpu else None)
               for k, d in (("reserved_vram_mib", 2),)},
            "power_draw_w_diff": (_power_diff(stock_metrics["power_fields"], rust_metrics["power_fields"]) if same_first_gpu else None),
            # Every GPU by its id (the same id names the same card in both arms), not by position in the XML.
            "per_gpu": {gid: {"reserved_vram_mib_diff": _diff(stock_metrics["per_gpu"][gid]["reserved_vram_mib"],
                                                              rust_metrics["per_gpu"][gid]["reserved_vram_mib"], 2),
                              "power_draw_w_diff": _power_diff(stock_metrics["per_gpu"][gid]["power_fields"],
                                                               rust_metrics["per_gpu"][gid]["power_fields"])}
                        for gid in sorted(set(stock_metrics["per_gpu"]) & set(rust_metrics["per_gpu"]))},
        },
        "strict_diffs": block_strict + smi_strict + suite_strict + evidence_strict + config_strict + hwmon_strict + verdict_strict,
        "check_regressions": check_regressions,
        "not_exercised": not_exercised,
        "volatile_check_details": volatile_details,
        "volatile_deltas": smi_volatile + suite_volatile,
        "hwmon_diff": {
            "stock_channels": stock_metrics["hwmon_channels"],
            "rust_channels": rust_metrics["hwmon_channels"],
            "stock_values": stock_metrics["hwmon_values"],
            "rust_values": rust_metrics["hwmon_values"],
            "value_diffs": [
                {
                    "channel": ch,
                    "stock": stock_metrics["hwmon_values"][ch],
                    "rust": rust_metrics["hwmon_values"][ch],
                }
                for ch in sorted(set(stock_metrics["hwmon_values"]) & set(rust_metrics["hwmon_values"]))
                if stock_metrics["hwmon_values"][ch] != rust_metrics["hwmon_values"][ch]
            ],
            "missing_in_rust": sorted(set(stock_metrics["hwmon_channels"]) - set(rust_metrics["hwmon_channels"])),
            "extra_in_rust": sorted(set(rust_metrics["hwmon_channels"]) - set(stock_metrics["hwmon_channels"])),
        },
    }


def _read_in(dir_fd: int, name: str) -> bytes:
    """Read the regular file `name` of an already-open directory: no link followed, no wait on a FIFO."""
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd)
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise OSError(f"{name}: not a regular file")
        return fh.read()


def read_run_dir(d: Path) -> tuple[bytes, bytes]:
    """report.json and serial.log bytes of run directory `d`, both read through ONE open of the directory
    (the name is never resolved twice). Raises OSError."""
    dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        return _read_in(dfd, "report.json"), _read_in(dfd, "serial.log")
    finally:
        os.close(dfd)


def _read_report(path: Path) -> dict[str, Any] | None:
    try:
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            rep = json.loads(_read_in(dfd, path.name))
        finally:
            os.close(dfd)
    except (OSError, ValueError):
        return None
    return rep if isinstance(rep, dict) else None

def _stop_runner(proc: subprocess.Popen[str], signum: int) -> tuple[str, str]:
    """Forward `signum` and wait RUNNER_STOP_MAX_S (the runner's QEMU stop time, not a bound for a runner
    stuck in a host step). The parent never KILLs the runner: it owns QEMU and, once it has locked the card,
    the GPU lock, so a runner that is still alive keeps both. Returns its (stdout, stderr); raises
    QemuStillRunning naming the runner PID when it is still alive."""
    rvg = _rvg()
    try:
        proc.send_signal(signum)
    except OSError:
        pass
    try:
        return proc.communicate(timeout=rvg.RUNNER_STOP_MAX_S)
    except subprocess.TimeoutExpired:
        raise rvg.QemuStillRunning(
            proc.pid, f"runner PID {proc.pid} is still running (it may hold the GPU lock and QEMU)",
            [rvg.live_child("runner", proc.pid, True)]) from None


def runner_outcome(report: Any, returncode: int | None, signum: int | None) -> str:
    """What the runner's last word means (pure; decided from structured fields and the exit status only,
    never from message text). `report` is this run's report or None; `signum` is the signal this parent
    forwarded, if any. Returns:
      live          a child is listed in live_children (QEMU or a stuck host step may be running)
      live_unknown  last state is `started` in the hardware phase: the runner died, so QEMU or a host
                    step may be running and nobody listed it
      final         a verdict (passed/failed) and no live child
      interrupted   the runner reports interrupted, or it left no hardware-phase trace (no report, or
                    started in "prepare") and exited with the status of the signal we forwarded
      error         anything else (nothing is known to be running)"""
    if not isinstance(report, dict):
        report = {}
    children = report.get("live_children")
    state, phase = report.get("state"), report.get("phase")
    if isinstance(children, list) and children:
        return "live"
    if report.get("teardown_unconfirmed") is True:
        return "live_unknown"  # the runner could not confirm its children gone and had no PID to list
    if state in _rvg().FINAL_STATES:
        return "final" if verdict_problem(report) is None else "error"  # a verdict that contradicts itself is no verdict
    if state == "interrupted":
        return "interrupted"
    if state == "started" and phase == "hardware":
        return "live_unknown"
    if state in (None, "started") and signum is not None and returncode == 128 + signum:
        return "interrupted"
    return "error"


def _runner_error(outcome: str, driver: str, proc: subprocess.Popen[str], runner: Any, err_text: str) -> Exception:
    """The exception for a runner outcome other than final/interrupted. The text is for humans only."""
    rvg = _rvg()
    state = runner.get("state") if isinstance(runner, dict) else None
    text = f"{driver} runner exited (rc={proc.returncode}) with report state {state!r}" + (
        "" if isinstance(runner, dict) else " (no report for this run)")
    if isinstance(runner, dict) and runner.get("error"):
        text += f": {runner['error']}"
    elif isinstance(runner, dict) and runner.get("state") in rvg.FINAL_STATES and (why := verdict_problem(runner)):
        text += f": {why}"
    tail = (err_text or "").strip()
    text += f"\nrunner stderr: {tail}" if tail else ""
    if outcome == "live":
        kids = [k for k in runner["live_children"] if isinstance(k, dict) and isinstance(k.get("pid"), int)]
        text += "; live children: " + ", ".join(f"{k.get('role')} PID {k['pid']} (holds lock: {k.get('holds_lock')})" for k in kids)
        return rvg.QemuStillRunning(kids[0]["pid"] if kids else proc.pid, text, kids or None)
    if outcome == "live_unknown":
        text += "; teardown was not confirmed (the runner died in the hardware phase or could not name a child), so its QEMU or a host step may still be running"
        if isinstance(runner, dict) and runner.get("qemu_pidfile"):
            text += f" (QEMU's PID file: {runner['qemu_pidfile']})"
        return rvg.QemuStillRunning(proc.pid, text, [])  # the runner is reaped (its PID is no live child) and QEMU's is unknown
    return RuntimeError(text)


def run_vfio_arm(
    driver: str,
    bdfs: list[str],
    guest_cmd: str,
    *,
    timeout: int,
    rombar_off: bool,
    romfile: str | None,
    stock_kmods_dir: str | None,
    acpi_pr3: bool,
    with_companions: bool,
    modparams: str,
    pass_audio: bool = False,
    arm_dir: Path,
    allow_stock_version: bool = False,
    flag: Any = None,
    phase: dict[str, bool] | None = None,
    require_uvm: bool = False,
) -> tuple[dict[str, Any], str]:
    cmd = [
        sys.executable,
        str(RUN_VFIO),
        "--driver",
        driver,
        "--timeout",
        str(timeout),
        "--out-dir",
        str(arm_dir),
        "--cmd",
        guest_cmd,
    ]
    for b in bdfs:
        cmd += ["--bdf", b]
    if rombar_off:
        cmd.append("--rombar-off")
    if romfile:
        cmd += ["--romfile", romfile]
    if stock_kmods_dir and driver == "stock":
        cmd += ["--stock-kmods-dir", stock_kmods_dir]
    if require_uvm and driver == "stock":  # the default suite loads UVM: a stock source without it must not pass
        cmd.append("--require-uvm")
    if acpi_pr3:
        cmd.append("--acpi-pr3")
    if with_companions:
        cmd.append("--with-companions")
    if pass_audio:
        cmd.append("--pass-audio")
    if modparams:
        cmd += ["--modparams", modparams]

    # The child publishes "started" before its first unbind and a final state last, each atomically;
    # the parent reads only its own fresh per-arm directory (the runner refuses an existing one), so a stale
    # or foreign report never counts.
    if driver == "stock" and not allow_stock_version:
        cmd += ["--expect-stock-version", BASELINE_STOCK_VERSION]  # refused in the runner's host phase
    report_out = arm_dir / "report.json"
    # Own session: a terminal Ctrl-C then reaches only this parent, which forwards the first signal and
    # gives the runner its full stop time (it stops QEMU and publishes its own state); it never KILLs the runner.
    # The flag is read right before Popen and once per 0.25 s wait pass; the stop path never reads it.
    rvg = _rvg()
    proc: subprocess.Popen[str] | None = None
    stopped = False  # the stop wait is spent once; a runner that outlived it is reported, not re-signalled
    try:
        if flag is not None:
            flag.check()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
        if phase is not None:
            phase["guest"] = True  # a runner exists from here on: later problems are errored, never refused
        while True:
            if flag is not None:
                flag.check()
            try:
                out_text, err_text = proc.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                continue
    except rvg.Interrupted as exc:
        if proc is None:
            raise
        stopped = True
        _out, err_text = _stop_runner(proc, exc.signum)
        runner = _read_report(report_out)
        outcome = runner_outcome(runner, proc.returncode, exc.signum)
        if outcome == "interrupted":
            raise
        raise _runner_error(outcome, driver, proc, runner, err_text) from None
    finally:
        if proc is not None and not stopped and (proc.poll() is None or sys.exc_info()[0] is not None):
            stop_err = ""  # any other way out: ask a running runner to stop, never KILL it; an exited one is read as it is
            if proc.poll() is None:
                _out, stop_err = _stop_runner(proc, signal.SIGTERM)
            runner = _read_report(report_out)  # what the runner says about its teardown outranks the error in flight
            outcome = runner_outcome(runner, proc.returncode, signal.SIGTERM)
            if outcome in ("live", "live_unknown"):
                raise _runner_error(outcome, driver, proc, runner, stop_err)
    for line in (out_text or "").splitlines():  # the runner's NOTE lines (e.g. no UVM) are for the user, not only the log
        if line.startswith("NOTE:"):
            print(f"{driver} runner {line}", file=sys.stderr, flush=True)
    report = _read_report(report_out)
    outcome = runner_outcome(report, proc.returncode, None)
    if outcome != "final":
        if report is None:
            raise RuntimeError(
                f"run_vfio_guest.py ({driver}) produced no report in {arm_dir} "
                f"(rc={proc.returncode}):\n{out_text}\n{err_text}")
        raise _runner_error(outcome, driver, proc, report, err_text)
    if report.get("passed") is True and proc.returncode != 0:  # the runner exits 0 exactly when it published a pass
        raise RuntimeError(f"{driver} runner exited {proc.returncode} although its report says passed: "
                           "the verdict was not cleanly published")
    try:
        _, log_bytes = read_run_dir(arm_dir)
    except OSError:
        log_bytes = b""
    try:
        check_report_binding(report, log_bytes, driver, allow_stock_version)
    except ValueError as exc:
        raise RuntimeError(f"{driver} arm: {exc}") from exc
    return report, log_bytes.decode(errors="replace")


def main(argv: list[str] | None = None) -> int:
    flag = _rvg().SignalFlag()
    try:
        return _main(argv, flag)
    except _rvg().Interrupted as exc:  # before any report was started: nothing to publish
        print(f"interrupted by signal {exc.signum} before the run started", file=sys.stderr)
        return 128 + exc.signum
    finally:
        flag.restore()


def _main(argv: list[str] | None, flag: Any) -> int:
    ap = argparse.ArgumentParser(description="Run or diff stock vs rust VFIO parity & telemetry")
    ap.add_argument("--bdf", action="append", default=None, help="PCI BDF to test (default: 0000:b3:00.0)")
    ap.add_argument("--cmd", default=None, help="Guest workload command (auto-detects ga10x_cuda_smoke or cuda-parity-suite)")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--rombar-off", action="store_true")
    ap.add_argument("--romfile", default=None)
    ap.add_argument("--stock-kmods-dir", default=None)
    ap.add_argument("--acpi-pr3", action="store_true")
    ap.add_argument("--with-companions", action="store_true")
    ap.add_argument("--pass-audio", action="store_true", help="also pass each GPU's NVIDIA HD Audio (.1) function (recorded as config.pass_audio, so both arms must agree)")
    ap.add_argument("--modparams", default="")
    ap.add_argument("--compare-only", action="store_true",
                    help="Diff two existing run directories (--stock-dir, --rust-dir) without running QEMU")
    ap.add_argument("--stock-dir", default=None, help="the stock run directory (report.json + serial.log)")
    ap.add_argument("--rust-dir", default=None, help="the rust run directory (report.json + serial.log)")
    ap.add_argument("--allow-stock-version", action="store_true",
                    help=f"accept a stock baseline other than {BASELINE_STOCK_VERSION} (recorded in the report)")
    ap.add_argument("--out-dir", default=None, metavar="DIR",
                    help="this run's own directory: parity.json, and stock/ and rust/ run directories for a live run; "
                    "it must not exist yet, outside the checkout and every shared directory (default: a fresh mkdtemp under /var/tmp)")
    args = ap.parse_args(argv)
    flag.install()  # record-only; read at fixed points

    def stock_fields(s_rep: dict[str, Any]) -> dict[str, Any]:
        v = s_rep.get("stock_module_version")
        return {"stock_module_version": v, "stock_version_override": v != BASELINE_STOCK_VERSION}

    def bdf_ok(b: Any) -> bool:
        return isinstance(b, str) and _rvg()._BDF_RE.fullmatch(b) is not None

    for opt, val in (("--cmd", args.cmd), ("--romfile", args.romfile), ("--stock-kmods-dir", args.stock_kmods_dir),
                     ("--out-dir", args.out_dir), ("--stock-dir", args.stock_dir), ("--rust-dir", args.rust_dir)):
        if val == "":
            ap.error(f"{opt} is empty; omit it when not needed")
    if args.bdf and not all(bdf_ok(b) for b in args.bdf):
        ap.error(f"--bdf must be domain:bus:device.function, got {list(args.bdf)}")
    bdfs = list(args.bdf) if args.bdf else ["0000:b3:00.0"]
    phase: dict[str, bool] = {}

    if not args.compare_only and (args.stock_dir or args.rust_dir):
        ap.error("--stock-dir/--rust-dir require --compare-only")
    if args.compare_only:
        ignored = [o for o, v in (("--cmd", args.cmd), ("--romfile", args.romfile), ("--stock-kmods-dir", args.stock_kmods_dir),
                                  ("--modparams", args.modparams), ("--acpi-pr3", args.acpi_pr3),
                                  ("--with-companions", args.with_companions), ("--pass-audio", args.pass_audio), ("--rombar-off", args.rombar_off)) if v]
        if ignored:
            ap.error(f"{', '.join(ignored)} only apply to a live run; --compare-only reads the recorded reports")
        if not (args.stock_dir and args.rust_dir):
            ap.error("--compare-only requires --stock-dir and --rust-dir")
        s_dir, r_dir = Path(args.stock_dir), Path(args.rust_dir)
        if s_dir.resolve() == r_dir.resolve():
            ap.error("--stock-dir and --rust-dir name the same directory")
        loaded = []
        for d in (s_dir, r_dir):
            try:
                rb, lb = read_run_dir(d)
                loaded.append((json.loads(rb), lb))
            except (OSError, ValueError) as exc:
                ap.error(f"{d}: cannot read report.json and serial.log ({exc})")
        (s_rep, s_logb), (r_rep, r_logb) = loaded
        for rep_, drv_ in ((s_rep, "stock"), (r_rep, "rust")):
            b_ = rep_.get("bdfs") if isinstance(rep_, dict) else None
            if not isinstance(b_, list) or not b_ or not all(bdf_ok(b) for b in b_):
                ap.error(f"{drv_} report carries no valid bdfs list; use a run directory written by run_vfio_guest.py")
        if s_rep["bdfs"] != r_rep["bdfs"]:
            ap.error(f"stock and rust reports cover different GPUs: {s_rep['bdfs']} vs {r_rep['bdfs']}")
        captured_bdfs = r_rep["bdfs"]
        if args.bdf and list(args.bdf) != captured_bdfs:
            ap.error(f"--bdf {list(args.bdf)} does not match the captured bdfs {captured_bdfs}")
        bdfs = list(captured_bdfs)
        for rep_, logb_, drv_ in ((s_rep, s_logb, "stock"), (r_rep, r_logb, "rust")):
            try:
                check_report_binding(rep_, logb_, drv_, args.allow_stock_version)
            except ValueError as exc:
                ap.error(f"{drv_} side: {exc}")
        if probs := config_problems(s_rep, r_rep):  # same_invocation stays False: separate runs
            ap.error(f"stock and rust arms did not run the same experiment: {probs}")
        s_log, r_log = s_logb.decode(errors="replace"), r_logb.decode(errors="replace")

        def do_run() -> dict[str, Any]:
            return {**compare_artifacts(s_rep, s_log, r_rep, r_log), **stock_fields(s_rep)}
    else:
        if args.romfile and not Path(args.romfile).is_file():
            ap.error(f"--romfile not found: {args.romfile}")
        if args.stock_kmods_dir and not Path(args.stock_kmods_dir).is_dir():
            ap.error(f"--stock-kmods-dir not a directory: {args.stock_kmods_dir}")
        if args.cmd is None and len(bdfs) > 1:
            ap.error("the default workload exercises only the first GPU; pass --cmd for several --bdf")
        why = _rvg().root_refusal()
        if why:
            ap.error(why)
        workload_cmd = resolve_default_workload_cmd() if args.cmd is None else args.cmd
        probe_cmd = build_guest_probe_command(workload_cmd)
        if args.cmd is None and _rvg().USERSPACE_DIR in workload_cmd and not (ROOT / _rvg().USERSPACE_DIR).is_dir():
            ap.error(f"the default workload needs {ROOT / _rvg().USERSPACE_DIR} (the stock 580.178.04 userspace libraries), "
                     "which is missing; install it there or pass --cmd")

        def do_run() -> dict[str, Any]:
            arms = {}
            for driver in ("stock", "rust"):
                flag.check()
                arms[driver] = run_vfio_arm(
                    driver, bdfs, probe_cmd, timeout=args.timeout, rombar_off=args.rombar_off, romfile=args.romfile,
                    stock_kmods_dir=args.stock_kmods_dir if driver == "stock" else None, acpi_pr3=args.acpi_pr3,
                    with_companions=args.with_companions, modparams=args.modparams, pass_audio=args.pass_audio, arm_dir=run_dir / driver,
                    allow_stock_version=args.allow_stock_version if driver == "stock" else False, flag=flag, phase=phase,
                    require_uvm=args.cmd is None)
            (s_rep, s_log), (r_rep, r_log) = arms["stock"], arms["rust"]
            return {**compare_artifacts(s_rep, s_log, r_rep, r_log, same_invocation=True), **stock_fields(s_rep)}

    tag = "-".join(b.replace(":", "_").replace(".", "_") for b in bdfs)
    try:
        run_dir = _rvg().make_out_dir(args.out_dir, f"parity-{tag}")
    except ValueError as exc:
        ap.error(str(exc))
    print(f"run directory: {run_dir}", flush=True)
    out_path = run_dir / "parity.json"
    run_id = uuid.uuid4().hex
    flag.check()
    phase_name = "compare_only" if args.compare_only else "hardware"  # a comparison of recorded runs touches no hardware
    _rvg().publish_json(out_path, {"run_id": run_id, "bdfs": bdfs, "phase": phase_name, "state": "started",
                                   "passed": False, "live_children": []})
    diff_report = _rvg().run_lifecycle(
        out_path, run_id, {"bdfs": bdfs}, lambda: {**do_run(), "bdfs": bdfs},
        flag=flag, phase=phase, tool="vfio_parity_diff", phase_name=phase_name)
    print(json.dumps(diff_report, indent=2))
    return 0 if diff_report["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
