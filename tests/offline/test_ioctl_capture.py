#!/usr/bin/env python3
"""Offline unit and C-build tests for tools/ioctl_capture/{nv_ioctl_capture.c,replay_diff.py}."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ioctl_capture"))

import replay_diff  # noqa: E402


def _group_capture_controls(json_path: Path) -> Counter[tuple[int, int, int]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    counts: Counter[tuple[int, int, int]] = Counter()
    for steps in data["workloads"].values():
        for step in steps:
            if step.get("kind") == "control":
                counts[(int(step["cmd"]), int(step["size"]), int(step["status"]))] += 1
    return counts


def _diff_controls_tsv(json_path: Path, tsv_path: Path) -> list[str]:
    expected = _group_capture_controls(json_path)
    actual: dict[tuple[int, int, int], int] = {}
    mismatches: list[str] = []

    for lineno, raw in enumerate(tsv_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 4:
            mismatches.append(f"line {lineno}: expected 4 tab-separated columns, got {len(cols)}: {raw!r}")
            continue
        cmd = int(cols[0], 0)
        size = int(cols[1], 0)
        status = int(cols[2], 0)
        count = int(cols[3], 0)
        key = (cmd, size, status)
        if key in actual:
            mismatches.append(
                f"duplicate row at line {lineno}: cmd=0x{cmd:x} size={size} status=0x{status:x}"
            )
            continue
        actual[key] = count

    for key in sorted(set(expected) | set(actual)):
        exp_count = expected.get(key, 0)
        act_count = actual.get(key, 0)
        if exp_count != act_count:
            cmd, size, status = key
            mismatches.append(
                f"cmd=0x{cmd:x} size={size} status=0x{status:x}: expected count={exp_count}, actual count={act_count}"
            )
    return mismatches


def _make_rm_control_record(dev: str, cmd: int, size: int, status: int) -> dict:
    # NVOS54_PARAMETERS: hClient(0), hObject(4), cmd(8), flags(12), params(16..24), paramsSize(24), status(28)
    buf = struct.pack("<IIIIQII", 1, 2, cmd, 0, 0, size, status)
    req = (3 << 30) | (len(buf) << 16) | (0x46 << 8) | 0x2A
    return {
        "seq": 0,
        "tid": 1,
        "dev": dev,
        "request": hex(req),
        "nr": "0x2a",
        "rc": 0,
        "errno": 0,
        "in": buf.hex(),
        "out": buf.hex(),
    }


def _make_rm_alloc_48_record(dev: str, cls: int, size: int, status: int) -> dict:
    # NVOS64_PARAMETERS (48 bytes): hRoot, hParent, hNew, hClass, pAllocParms, pRights, paramsSize, flags, status, pad
    buf = struct.pack("<IIIIQQIIII", 1, 2, 3, cls, 0, 0, size, 0, status, 0)
    req = (3 << 30) | (len(buf) << 16) | (0x46 << 8) | 0x2B
    return {
        "seq": 1,
        "tid": 1,
        "dev": dev,
        "request": hex(req),
        "nr": "0x2b",
        "rc": 0,
        "errno": 0,
        "in": buf.hex(),
        "out": buf.hex(),
    }


class IoctlCaptureTests(unittest.TestCase):
    def test_multi_gpu_node_kind_and_step_decoding(self) -> None:
        self.assertEqual(replay_diff.node_kind("/dev/nvidiactl"), "ctl")
        self.assertEqual(replay_diff.node_kind("/dev/nvidia0"), "gpu")
        self.assertEqual(replay_diff.node_kind("/dev/nvidia7"), "gpu")
        self.assertEqual(replay_diff.node_kind("/dev/nvidia-rs-rmapi-gpu3"), "gpu")
        self.assertEqual(replay_diff.node_kind("/dev/nvidia-uvm"), "uvm")
        self.assertEqual(replay_diff.node_kind("/dev/nvidia-rs-uvm"), "uvm")

        ctrl = replay_diff.step_of(_make_rm_control_record("/dev/nvidia3", 0x20800101, 16, 0))
        self.assertEqual(ctrl, {"kind": "control", "cmd": 0x20800101, "size": 16, "status": 0})

        alloc = replay_diff.step_of(_make_rm_alloc_48_record("/dev/nvidia-rs-rmapi-gpu5", 0x40, 128, 0))
        self.assertEqual(alloc, {"kind": "alloc", "class": 0x40, "size": 128, "status": 0})

    def test_cli_golden_diff_and_error_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "sample.jsonl"
            recs = [
                _make_rm_control_record("/dev/nvidia1", 0x20800101, 16, 0),
                _make_rm_alloc_48_record("/dev/nvidia1", 0x40, 128, 0),
            ]
            raw.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
            golden = root / "golden.json"
            baseline = root / "baseline.json"

            with redirect_stdout(io.StringIO()):
                rc = replay_diff.main(["golden", str(raw), "-o", str(golden)])
            self.assertEqual(rc, 0)

            with redirect_stdout(io.StringIO()):
                rc = replay_diff.main(["diff", str(golden), "sample", str(raw)])
            self.assertEqual(rc, 0)

            # --update-baseline without --baseline fails cleanly with exit 2.
            err = io.StringIO()
            with redirect_stderr(err):
                rc = replay_diff.main(["diff", str(golden), "sample", str(raw), "--update-baseline"])
            self.assertEqual(rc, 2)
            self.assertIn("--baseline", err.getvalue())

            # Unknown workload fails cleanly with exit 1 instead of KeyError.
            err = io.StringIO()
            with redirect_stderr(err):
                rc = replay_diff.main(["diff", str(golden), "missing", str(raw)])
            self.assertEqual(rc, 1)
            self.assertIn("not found", err.getvalue())

            # Baseline write/read round-trip.
            with redirect_stdout(io.StringIO()):
                rc = replay_diff.main(
                    ["diff", str(golden), "sample", str(raw), "--baseline", str(baseline), "--update-baseline"]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(baseline.read_text()), [])

    def test_alignment_distinguishes_rm_parameter_sizes(self) -> None:
        for kind, field, identifier in (("control", "cmd", 0x20800101),
                                        ("alloc", "class", 0x40)):
            with self.subTest(kind=kind):
                first = {"kind": kind, field: identifier, "size": 16, "status": 0}
                last = dict(first, size=32, status=0x57)
                extra = dict(first, size=48)
                issues, metrics = replay_diff.analyze_workload(
                    "sample", [first, last], [first, extra, last])
                self.assertEqual(metrics["matched_steps"], 2)
                self.assertEqual(metrics["status_matches"], 2)
                self.assertEqual(issues, [
                    f"sample: extra in ours: {kind} {field}={identifier:#x} status=0 size=48",
                ])

                issues, metrics = replay_diff.analyze_workload(
                    "sample", [first], [dict(first, size=32)])
                self.assertEqual(metrics["matched_steps"], 0)
                self.assertEqual(issues, [
                    f"sample: missing in ours: {kind} {field}={identifier:#x} status=0 size=16",
                    f"sample: extra in ours: {kind} {field}={identifier:#x} status=0 size=32",
                ])

                # A single-size divergence also carries its stable size.
                issues, _ = replay_diff.analyze_workload(
                    "sample", [first], [first, first])
                self.assertEqual(issues, [
                    f"sample: extra in ours: {kind} {field}={identifier:#x} status=0 size=16",
                ])

    def test_baseline_keeps_size_identity_after_other_size_disappears(self) -> None:
        for kind, make, identifier in (
            ("control", _make_rm_control_record, 0x20800101),
            ("alloc", _make_rm_alloc_48_record, 0x40),
        ):
            for direction in ("extra", "missing"):
                with self.subTest(kind=kind, direction=direction), tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    golden, candidate, baseline, report = (
                        root / name for name in ("gold.json", "cand.jsonl", "base.json", "report.json")
                    )
                    records = [make("/dev/nvidia1", identifier, size, 0) for size in (16, 32, 48)]
                    def compare(gold, cand, update=False):
                        golden.write_text(json.dumps({"workloads": {"sample": [
                            replay_diff.step_of(r) for r in gold
                        ]}}))
                        candidate.write_text("".join(json.dumps(r) + "\n" for r in cand))
                        args = ["diff", str(golden), "sample", str(candidate),
                                "--baseline", str(baseline), "--json-report", str(report)]
                        with redirect_stdout(io.StringIO()):
                            rc = replay_diff.main(args + (["--update-baseline"] if update else []))
                        return rc, json.loads(report.read_text())

                    gold, cand = ([], records[:2]) if direction == "extra" else (records[:2], [])
                    self.assertEqual(compare(gold, cand, update=True)[0], 0)
                    accepted = json.loads(baseline.read_text())
                    self.assertEqual(len(accepted), 2)
                    # Keep the same golden transcript for both comparisons.
                    reduced = (gold, records[:1]) if direction == "extra" else (gold, records[1:2])
                    rc, result = compare(*reduced)
                    self.assertEqual(rc, 0)
                    self.assertEqual(result["new"], [])
                    self.assertEqual(len(result["fixed"]), 1)
                    self.assertTrue(result["fixed"][0].endswith("size=32"))
                    self.assertEqual(len(result["divergences"]), 1)
                    self.assertTrue(result["divergences"][0].endswith("size=16"))
                    # A different size is never accepted by a prior entry.
                    if direction == "extra":
                        rc, result = compare(gold, records[2:])
                    else:
                        rc, result = compare([*gold, records[2]], records[:2])
                    self.assertEqual(rc, 1)
                    self.assertEqual(len(result["new"]), 1)
                    self.assertTrue(result["new"][0].endswith("size=48"))
                    # A size-free legacy entry cannot identify the accepted size.
                    baseline.write_text(json.dumps([s.rsplit(" size=", 1)[0] for s in accepted]))
                    self.assertEqual(compare(*reduced)[0], 1)

    def test_inforom_object_input_selector(self) -> None:
        for pin, expected in (
            ("4543430000", "454343"),
            ("454343ffff", "454343"),
            ("454343", None),
            ("bad hex", None),
            (None, None),
        ):
            with self.subTest(pin=pin):
                record = _make_rm_control_record("/dev/nvidiactl", 0x2080014b, 5, 0)
                record["pin"] = pin
                self.assertEqual(replay_diff.step_of(record).get("inforom_object"), expected)

    def test_inforom_alignment_distinguishes_objects_and_preserves_legacy_labels(self) -> None:
        def query(tag, status):
            record = _make_rm_control_record("/dev/nvidiactl", 0x2080014b, 5, status)
            record["pin"] = (tag + bytes(2)).hex()
            return replay_diff.step_of(record)

        obd, pwr, ecc = query(b"OBD", 0), query(b"PWR", 0x57), query(b"ECC", 0)
        gold = [obd, pwr]
        issues, metrics = replay_diff.analyze_workload("smi", gold, [obd, ecc, pwr])
        self.assertEqual(issues, [
            "smi: extra in ours: control cmd=0x2080014b inforom_object=454343 status=0 size=5",
        ])
        self.assertEqual(metrics["status_matches"], 2)
        changed = dict(pwr, status=0)
        issues, _ = replay_diff.analyze_workload("smi", gold, [obd, changed])
        self.assertEqual(issues, [
            "smi: control cmd=0x2080014b inforom_object=505752: stock status=87 size=5 ours status=0 size=5",
        ])
        legacy = [{k: v for k, v in step.items() if k != "inforom_object"} for step in gold]
        for left, right in ((legacy, gold), (gold, legacy)):
            with self.subTest(left=left, right=right):
                self.assertEqual(replay_diff.analyze_workload("smi", left, right)[0], [])
        # A partial trace must retain the legacy label rather than split a query
        # whose selector was not recorded.
        issues, _ = replay_diff.analyze_workload("smi", gold, [legacy[0], changed])
        self.assertEqual(issues, [
            "smi: control cmd=0x2080014b: stock status=87 size=5 ours status=0 size=5",
        ])

    def test_shim_compiles_cleanly_and_preserves_errno_on_non_nvidia_fd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            so_path = root / "nv_ioctl_capture.so"
            next_so = root / "next_ioctl.so"
            next_c = root / "next_ioctl.c"
            probe_c = root / "probe.c"
            probe_bin = root / "probe"

            subprocess.run(
                [
                    "gcc",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-o",
                    str(so_path),
                    str(ROOT / "tools" / "ioctl_capture" / "nv_ioctl_capture.c"),
                    "-ldl",
                    "-pthread",
                ],
                check=True,
            )

            # Second LD_PRELOAD shim standing in for libc ioctl(): verifies incoming errno
            # was restored after readlink("/proc/self/fd/-1") failed with ENOENT, and returns
            # 0 without modifying errno so a missing restore after real_ioctl() would fail too.
            next_c.write_text(
                """
#include <errno.h>
#include <stdio.h>

int ioctl(int fd, unsigned long req, ...) {
    (void)fd;
    if (req == 0x1234UL) {
        if (errno != EACCES) {
            fprintf(stderr, "incoming errno clobbered before real_ioctl: got %d expected %d\\n", errno, EACCES);
            errno = EIO;
            return -1;
        }
        return 0;
    }
    errno = ENOTTY;
    return -1;
}
"""
            )
            subprocess.run(
                ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(next_so), str(next_c)],
                check=True,
            )

            probe_c.write_text(
                """
#include <errno.h>
#include <stdio.h>
#include <sys/ioctl.h>

int main(void) {
    errno = EACCES;
    int rc = ioctl(-1, 0x1234UL, (void *)0);
    if (rc != 0 || errno != EACCES) {
        fprintf(stderr, "sentinel errno not preserved: rc=%d errno=%d\\n", rc, errno);
        return 1;
    }
    errno = 0;
    rc = ioctl(-1, 0x5678UL, (void *)0);
    if (rc != -1 || errno != ENOTTY) {
        fprintf(stderr, "real_ioctl errno not preserved: rc=%d errno=%d\\n", rc, errno);
        return 2;
    }
    return 0;
}
"""
            )
            subprocess.run(["gcc", "-O2", "-o", str(probe_bin), str(probe_c)], check=True)
            env = dict(
                os.environ,
                LD_PRELOAD=f"{so_path}:{next_so}",
                NV_CAPTURE_OUT=str(root / "out.jsonl"),
            )
            subprocess.run([str(probe_bin)], env=env, check=True)
            self.assertFalse((root / "out.jsonl").exists())

    def test_controls_cli_reproduces_stock_table(self) -> None:
        capture = ROOT / "captures" / "golden" / "stock-620.73.04.json"
        expected = (ROOT / "captures" / "golden" / "controls.tsv").read_text()
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools/ioctl_capture/replay_diff.py"),
             "controls", str(capture)], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], "# cmd\tparams_size\tstatus\tcount")
        self.assertEqual(
            result.stdout.splitlines()[1:],
            [line for line in expected.splitlines() if line and not line.startswith("#")],
        )

    def test_controls_cli_rejects_malformed_input_without_partial_output(self) -> None:
        good = {"kind": "control", "cmd": 1, "size": 4, "status": 0}
        for bad in [dict(good, size=None), dict(good, cmd=True), dict(good, status=-1),
                    {"kind": "control", "cmd": 1, "size": 4}]:
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as td:
                path = Path(td) / "golden.json"
                path.write_text(json.dumps({"workloads": {"sample": [good, bad]}}))
                result = subprocess.run(
                    [sys.executable, str(ROOT / "tools/ioctl_capture/replay_diff.py"),
                     "controls", str(path)], capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("sample: incomplete RM control record", result.stderr)

    def test_golden_controls_tsv_matches_stock_capture(self) -> None:
        capture = ROOT / "captures" / "golden" / "stock-620.73.04.json"
        tsv = ROOT / "captures" / "golden" / "controls.tsv"
        expected = _group_capture_controls(capture)
        self.assertGreater(len(expected), 0)
        mismatches = _diff_controls_tsv(capture, tsv)
        self.assertEqual(mismatches, [], "\n".join(mismatches))

    def test_controls_tsv_detects_missing_or_altered_counts(self) -> None:
        capture = ROOT / "captures" / "golden" / "stock-620.73.04.json"
        tsv = ROOT / "captures" / "golden" / "controls.tsv"
        lines = tsv.read_text(encoding="utf-8").splitlines()
        first_data_idx = next(i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#"))
        first_cols = lines[first_data_idx].split("\t")
        first_cmd = first_cols[0]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Dropping a row from controls.tsv must fail and identify the missing command.
            dropped = root / "dropped.tsv"
            dropped.write_text(
                "\n".join(lines[:first_data_idx] + lines[first_data_idx + 1 :]) + "\n",
                encoding="utf-8",
            )
            mismatches = _diff_controls_tsv(capture, dropped)
            self.assertEqual(len(mismatches), 1)
            self.assertIn(f"cmd={first_cmd}", mismatches[0])
            self.assertIn("actual count=0", mismatches[0])

            # Changing a count by one must fail and report both expected and actual counts.
            altered = root / "altered.tsv"
            orig_count = int(first_cols[3], 0)
            altered_cols = [*first_cols[:3], str(orig_count + 1)]
            altered_lines = list(lines)
            altered_lines[first_data_idx] = "\t".join(altered_cols)
            altered.write_text("\n".join(altered_lines) + "\n", encoding="utf-8")
            mismatches = _diff_controls_tsv(capture, altered)
            self.assertEqual(len(mismatches), 1)
            self.assertIn(f"cmd={first_cmd}", mismatches[0])
            self.assertIn(f"expected count={orig_count}", mismatches[0])
            self.assertIn(f"actual count={orig_count + 1}", mismatches[0])


if __name__ == "__main__":
    unittest.main()
