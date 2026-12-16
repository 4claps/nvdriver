#!/usr/bin/env python3
"""Offline regression tests for explicit UVM status in replay transcripts."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ioctl_capture"))
import replay_diff


def record(dev="/dev/nvidia-uvm", **fields):
    return dict(dev=dev, nr="0x19", request="0x19", rc=0, errno=0,
                out="", **fields)


class UvmReplayStatusTests(unittest.TestCase):
    def test_normalize_only_successful_uvm_ioctl_status(self):
        for dev in ("/dev/nvidia-uvm", "/dev/nvidia-rs-uvm"):
            with self.subTest(dev=dev):
                step = replay_diff.step_of(record(dev, rm_status=0))
                self.assertEqual(step["rm_status"], 0)
                self.assertEqual(step["status"], "ok")
        self.assertNotIn("rm_status", replay_diff.step_of(record()))
        self.assertNotIn("rm_status", replay_diff.step_of(record("/dev/nvidia-uvm-tools", rm_status=4)))
        failed = record(rm_status=4)
        failed.update(rc=-1, errno=22)
        self.assertNotIn("rm_status", replay_diff.step_of(failed))

    def test_status_metrics_and_legacy_reference(self):
        base = dict(kind="ioctl", node="uvm", nr=25, status="ok")
        for gold, candidate, expected in (
            (dict(base, rm_status=0), dict(base, rm_status=0), 1),
            (dict(base, rm_status=0), dict(base, rm_status=4), 0),
            (dict(base, rm_status=0), base, 0),
            (base, dict(base, rm_status=4), 1),
            (base, base, 1),
            (dict(base, rm_status=4), dict(base, rm_status=4), 1),
        ):
            with self.subTest(gold=gold, candidate=candidate):
                issues, metrics = replay_diff.analyze_workload("sample", [gold], [candidate])
                self.assertEqual(metrics["matched_steps"], 1)
                self.assertEqual(metrics["status_matches"], expected)
                self.assertEqual(metrics["status_match_rate_pct"], 100.0 * expected)
                self.assertEqual(len(issues), 1 - expected)
                if not expected:
                    self.assertIn("UVM rm_status=", issues[0])

    def test_unmatched_uvm_baseline_preserves_explicit_rm_status(self):
        anchor = dict(record(), nr="0x20", request="0x20")
        for direction in ("extra", "missing"):
            with (self.subTest(direction=direction), tempfile.TemporaryDirectory() as td,
                  contextlib.redirect_stdout(io.StringIO())):
                root = Path(td)
                golden, raw, baseline = (root / name for name in ("gold.json", "ours.jsonl", "base.json"))

                def compare(step, *options):
                    pair = [anchor, step]
                    gold, ours = ([anchor], pair) if direction == "extra" else (pair, [anchor])
                    steps = [replay_diff.step_of(r) for r in gold]
                    golden.write_text(json.dumps({"workloads": {"sample": steps}}))
                    raw.write_text("".join(json.dumps(r) + "\n" for r in ours))
                    return replay_diff.main(["diff", str(golden), "sample", str(raw),
                                             "--baseline", str(baseline), *options])

                self.assertEqual(compare(record(rm_status=0), "--update-baseline"), 0)
                self.assertEqual(compare(record(rm_status=0)), 0)
                self.assertEqual(compare(record(rm_status=4)), 1)
                self.assertEqual(compare(record()), 1)
                self.assertEqual(compare(record(), "--update-baseline"), 0)
                self.assertEqual(compare(record()), 0)
                self.assertEqual(compare(record(rm_status=0)), 1)

    def test_cli_golden_diff_and_score(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            raw, candidate, golden, report = (
                root / name for name in ("sample.jsonl", "candidate.jsonl", "golden.json", "report.json")
            )
            raw.write_text(json.dumps(record(rm_status=0)) + "\n")
            candidate.write_text(json.dumps(record("/dev/nvidia-rs-uvm", rm_status=4)) + "\n")
            self.assertEqual(replay_diff.main(["golden", str(raw), "-o", str(golden)]), 0)
            self.assertEqual(json.loads(golden.read_text())["workloads"]["sample"][0]["rm_status"], 0)
            self.assertEqual(replay_diff.main(["diff", str(golden), "sample", str(candidate)]), 1)
            self.assertEqual(replay_diff.main(["score", str(golden), f"sample:{candidate}",
                                               "--json-report", str(report)]), 0)
            result = json.loads(report.read_text())["workloads"][0]
            self.assertEqual(result["metrics"]["status_matches"], 0)
            self.assertEqual(result["divergence_count"], 1)


if __name__ == "__main__":
    unittest.main()
