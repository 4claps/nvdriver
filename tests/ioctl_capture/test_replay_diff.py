#!/usr/bin/env python3
"""Unit tests for tools/ioctl_capture/replay_diff.py and nv_ioctl_capture.c."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/ioctl_capture"))

import replay_diff as rd  # noqa: E402


def _rm_control_rec(cmd: int, size: int, status: int, pout: bytes, dur_ns: int = 1000) -> dict:
    # NVOS54_PARAMETERS: hClient(0), hObject(4), cmd(8), flags(12), params(16), paramsSize(24), status(28)
    top = bytearray(32)
    struct.pack_into("<IIIIQII", top, 0, 0xC1D00001, 0x20800001, cmd, 0, 0x7FFF00001000, size, status)
    return {
        "seq": 1,
        "tid": 100,
        "dur_ns": dur_ns,
        "dev": "/dev/nvidiactl",
        "request": "0xc020462a",
        "nr": "0x2a",
        "rc": 0,
        "errno": 0,
        "in": top.hex(),
        "out": top.hex(),
        "pin": (b"\x00" * len(pout)).hex(),
        "pout": pout.hex(),
    }


class ReplayDiffTests(unittest.TestCase):
    def test_payload_diff_respects_field_masks_and_detects_real_mismatches(self) -> None:
        masks = rd.load_field_masks()
        # 0x2080014a masks bytes [0..4]; bytes [4..16] must match.
        s1 = rd.step_of(_rm_control_rec(0x2080014A, 16, 0, b"\x01\x02\x03\x04" + b"\xAA" * 12, dur_ns=2000), keep_payload=True)
        s2 = rd.step_of(_rm_control_rec(0x2080014A, 16, 0, b"\xFF\xEE\xDD\xCC" + b"\xAA" * 12, dur_ns=1500), keep_payload=True)
        issues, metrics = rd.analyze_workload("gid", [s1], [s2], masks=masks, diff_payload=True)
        self.assertEqual(issues, [])
        self.assertEqual(metrics["payload_exact_matches"], 1)
        self.assertEqual(metrics["payload_byte_match_rate_pct"], 100.0)
        self.assertEqual(metrics["latency_ns"]["stock_p50"], 2000)
        self.assertEqual(metrics["latency_ns"]["ours_p50"], 1500)

        # Now alter byte +8 (outside the mask) -> must report offset mismatch.
        s3 = rd.step_of(_rm_control_rec(0x2080014A, 16, 0, b"\xFF\xEE\xDD\xCC" + b"\xAA" * 4 + b"\xBB" + b"\xAA" * 7), keep_payload=True)
        issues2, metrics2 = rd.analyze_workload("gid", [s1], [s3], masks=masks, diff_payload=True)
        self.assertEqual(len(issues2), 1)
        self.assertEqual(issues2[0], "gid: control cmd=0x2080014a: payload mismatch")
        self.assertEqual(metrics2["payload_mismatches"][0]["first_diff"], {"offset": 8, "stock": "aa", "ours": "bb"})
        self.assertEqual(metrics2["payload_exact_matches"], 0)
        self.assertLess(metrics2["payload_byte_match_rate_pct"], 100.0)

    def test_timer_and_root_client_masks_only_hide_dynamic_bytes(self) -> None:
        masks = rd.load_field_masks()
        for kind, field, ident, size, offset, expected in (
            ("control", "cmd", 0x20800403, 8, 7, []),
            ("control", "cmd", 0x20800406, 264, 263, []),
            ("control", "cmd", 0x20800406, 264, 1, [1]),
            ("control", "cmd", 0x2080200A, 8, 0, [0]),
            ("alloc", "class", 0x41, 120, 4, []),
            ("alloc", "class", 0x41, 120, 112, []),
            ("alloc", "class", 0x41, 120, 8, [8]),
        ):
            with self.subTest(ident=hex(ident), offset=offset):
                gold = {"kind": kind, field: ident, "status": 0, "pout": "00" * size}
                ours = dict(gold, pout="00" * offset + "ff" + "00" * (size - offset - 1))
                _, _, diffs, _ = rd.compare_step_payload(gold, ours, masks)
                self.assertEqual([d["offset"] for d in diffs], expected)

    def test_payload_baseline_survives_fewer_mismatched_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gold, ours, baseline, report = (Path(td) / name for name in ("g", "o", "b", "r"))
            gold.write_text(json.dumps(_rm_control_rec(0x20800102, 2, 0, b"\x00\x00")))
            ours.write_text(json.dumps(_rm_control_rec(0x20800102, 2, 0, b"\xff\xff")))
            args = ["diff", str(gold), "test", str(ours), "--gold-raw", "--baseline", str(baseline), "--json-report", str(report)]
            self.assertEqual(rd.main([*args, "--update-baseline"]), 0)
            ours.write_text(json.dumps(_rm_control_rec(0x20800102, 2, 0, b"\x00\xff")))
            self.assertEqual(rd.main(args), 0)
            data = json.loads(report.read_text())
            self.assertEqual(data["new"], [])
            self.assertEqual(data["fixed"], [])
            self.assertEqual(data["metrics"]["payload_mismatches"][0]["differing_bytes"], 1)
            baseline.write_text(json.dumps([data["divergences"][0] + " at +0x0 (stock=0x00 ours=0xff, 2/2 bytes differ)"]))
            self.assertEqual(rd.main(args), 0)
            ours.write_text(gold.read_text())
            self.assertEqual(rd.main(args), 0)
            self.assertEqual(json.loads(report.read_text())["fixed"], data["divergences"])

    def test_update_baseline_requires_success_companion_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gold, ours, baseline = (Path(td) / name for name in ("g", "o", "b"))
            record = json.dumps(_rm_control_rec(0x20800102, 2, 0, b"\x00\x00"))
            gold.write_text(record)
            ours.write_text(record)
            verdict = ours.with_suffix(".verdict")
            args = [
                "diff", str(gold), "test", str(ours), "--gold-raw",
                "--require-verdict", "--baseline", str(baseline),
            ]

            self.assertEqual(rd.main([*args, "--update-baseline"]), 2)
            self.assertFalse(baseline.exists())

            verdict.write_text("exit=7 records=1\n")
            self.assertEqual(rd.main([*args, "--update-baseline"]), 2)
            self.assertFalse(baseline.exists())

            verdict.write_text("exit=0 records=1\n")
            self.assertEqual(rd.main([*args, "--update-baseline"]), 0)
            self.assertTrue(baseline.exists())

    def test_status_and_not_supported_metrics(self) -> None:
        s1 = rd.step_of(_rm_control_rec(0x20800102, 588, 0, b"\x00" * 16), keep_payload=True)
        s2 = rd.step_of(_rm_control_rec(0x20800102, 588, 0x56, b"\x00" * 16), keep_payload=True)
        issues, metrics = rd.analyze_workload("info", [s1], [s2], diff_payload=True)
        self.assertEqual(len(issues), 1)
        self.assertEqual(metrics["status_match_rate_pct"], 0.0)
        self.assertEqual(metrics["not_supported_fallbacks"], 1)

    def test_existing_golden_format_stays_compatible(self) -> None:
        golden_path = ROOT / "captures/golden/stock-620.73.04.json"
        golden = json.loads(golden_path.read_text())["workloads"]
        self.assertIn("nvidia-smi-L", golden)
        issues, metrics = rd.analyze_workload("nvidia-smi-L", golden["nvidia-smi-L"], golden["nvidia-smi-L"])
        self.assertEqual(issues, [])
        self.assertEqual(metrics["status_match_rate_pct"], 100.0)

    def test_unequal_and_missing_pout_and_util_v2_slots(self) -> None:
        # Prefix candidate pout must not count as an exact match.
        g = rd.step_of(_rm_control_rec(0x20800102, 4, 0, b"\x01\x02\x03\x04"), keep_payload=True)
        c_short = rd.step_of(_rm_control_rec(0x20800102, 4, 0, b"\x01\x02"), keep_payload=True)
        issues, metrics = rd.analyze_workload("short", [g], [c_short], diff_payload=True)
        self.assertEqual(len(issues), 1)
        self.assertEqual(metrics["payload_exact_matches"], 0)

        # Missing candidate pout must be reported and counted in payload_checked_steps.
        c_missing = rd.step_of(_rm_control_rec(0x20800102, 4, 0, b""), keep_payload=True)
        c_missing.pop("pout", None)
        issues_m, metrics_m = rd.analyze_workload("missing", [g, g], [g, c_missing], diff_payload=True)
        self.assertEqual(len(issues_m), 1)
        self.assertEqual(metrics_m["payload_checked_steps"], 2)
        self.assertEqual(metrics_m["payload_exact_matches"], 1)
        self.assertEqual(metrics_m["payload_step_match_rate_pct"], 50.0)

        # 0x2080a097 slot 4: percentage at +72..+76 is volatile, domain ID at +68..+72 is strict.
        masks = rd.load_field_masks(ROOT / "tools/ioctl_capture/field_masks.json")
        buf1 = bytearray(520)
        buf2 = bytearray(520)
        buf1[72] = 10
        buf2[72] = 90
        s1 = rd.step_of(_rm_control_rec(0x2080a097, 520, 0, bytes(buf1)), keep_payload=True)
        s2 = rd.step_of(_rm_control_rec(0x2080a097, 520, 0, bytes(buf2)), keep_payload=True)
        issues_u, metrics_u = rd.analyze_workload("util", [s1], [s2], masks=masks, diff_payload=True)
        self.assertEqual(issues_u, [])
        self.assertEqual(metrics_u["volatile_payload_steps"], 1)
        buf2[68] = 1
        s3 = rd.step_of(_rm_control_rec(0x2080a097, 520, 0, bytes(buf2)), keep_payload=True)
        issues_u2, _ = rd.analyze_workload("util_id", [s1], [s3], masks=masks, diff_payload=True)
        self.assertEqual(len(issues_u2), 1)
        with self.assertRaises(FileNotFoundError):
            rd.load_field_masks("/nonexistent/field_masks.json")
        with self.assertRaises(FileNotFoundError):
            rd.load_field_masks("")

    def test_nv_ioctl_capture_c_compiles_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = Path(td) / "nv_ioctl_capture.so"
            res = subprocess.run(
                [
                    "gcc", "-shared", "-fPIC", "-O1", "-pthread",
                    "-Wall", "-Wextra", "-Werror",
                    "-o", str(so),
                    str(ROOT / "tools/ioctl_capture/nv_ioctl_capture.c"),
                    "-ldl",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"gcc failed: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
