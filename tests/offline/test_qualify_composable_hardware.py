"""Synthetic negative/positive controls; no physical evidence claimed."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from qualify_composable_hardware import qualify
from test_compare_performance_evidence import fixture, structured_captures

COMMIT = "a" * 40
MODULE = "b" * 64


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def report(self, name, data):
        raw = json.dumps(data).encode()
        (self.root / name).write_bytes(raw)
        return {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}

    def row(self, arch, impl=2, first_open="succeeded", bdf=None):
        bdf = bdf or f"0000:{arch:02x}:00.0"
        first = {"evidence_category": "replacement hardware execution", "passed": True,
                 "first_open": first_open, "driver_after_load": "nvidia_rs",
                 "effective_runtime_engines": True, "driver_final": "nvidia",
                 "module_loaded_final": False, "error": None,
                 "module_sha256": MODULE, "pci": bdf, "kernel": "fixture",
                 "inventory": {"000a00": f"{(arch << 24) | (impl << 20):08x}"}}
        parity = {k: True for k in ("passed", "clean_unload", "cleanup_ok", "healthy_after", "no_new_oops")}
        parity.update(diffs=[], rust_result={"passed": True}, rust_bdf=bdf)
        perf = fixture()
        for pair in perf["pairs"]:
            for role in ("stock", "candidate"):
                capture = pair[role]
                capture["environment"].update(chip=f"0x{arch << 4 | impl:03x}", gpu_id=bdf, kernel="fixture")
                path = f"{arch}-{impl}-{pair['id']}-{role}.txt"
                raw = path.encode()
                (self.root / path).write_bytes(raw)
                capture.update(artifact_path=path, artifact_sha256=hashlib.sha256(raw).hexdigest())
                if role == "candidate":
                    capture.update(driver_version=COMMIT, module_sha256=MODULE)
        return {"arch": arch, "implementation": impl,
                "first_open": self.report(f"{arch}-{impl}-first.json", first),
                "parity": self.report(f"{arch}-{impl}-parity.json", parity),
                "performance": self.report(f"{arch}-{impl}-perf.json", perf),
                "first_open_candidate_commit": COMMIT,
                "first_open_host_id": "fixture-host_id", "first_open_firmware": "fixture-firmware",
                "parity_host_id": "fixture-host_id", "parity_firmware": "fixture-firmware",
                "parity_candidate_commit": COMMIT, "parity_module_sha256": MODULE}

    def check(self, rows):
        return qualify({"schema": 1, "candidate_commit": COMMIT, "architectures": rows}, self.root)

    def test_ambiguous_pinned_report_refused(self):
        a, b = self.row(0x17), self.row(0x19)
        for suffix in (b',"passed":true}', b',"extra":{"x":1,"x":2}}',
                       b',"extra":NaN}', b',"extra":1e999}'):
            with self.subTest(suffix=suffix):
                row = copy.deepcopy(b)
                original = (self.root / b["first_open"]["path"]).read_bytes()
                raw = original[:-1] + suffix
                path = self.root / "ambiguous.json"
                path.write_bytes(raw)
                row["first_open"] = {"path": path.name,
                                     "sha256": hashlib.sha256(raw).hexdigest()}
                self.assertFalse(self.check([a, row])["passes_declared_checks"])

    def test_structured_performance_coverage_and_mismatch(self):
        rows = [self.row(0x17), self.row(0x19)]
        self.assertFalse(self.check(rows)["all_performance_capture_contents_checked"])
        for row in rows:
            name = row["performance"]["path"]
            data = json.loads((self.root / name).read_bytes())
            row["performance"] = self.report(name, structured_captures(data, self.root))
        result = self.check(rows)
        self.assertTrue(result["passes_declared_checks"])
        self.assertTrue(result["all_performance_capture_contents_checked"])
        name = rows[0]["performance"]["path"]
        data = json.loads((self.root / name).read_bytes())
        data["pairs"][0]["candidate"]["frame_ms"][0] = 1.0
        rows[0]["performance"] = self.report(name, data)
        result = self.check(rows)
        self.assertFalse(result["passes_declared_checks"])
        self.assertFalse(result["all_performance_capture_contents_checked"])

    def test_legacy_pass_is_not_content_checked_pass(self):
        rows = [self.row(0x17), self.row(0x19)]
        matrix = {"schema": 1, "candidate_commit": COMMIT, "architectures": rows}
        path = self.root / "matrix.json"
        path.write_text(json.dumps(matrix))
        script = Path(__file__).resolve().parents[2] / "tools/qualify_composable_hardware.py"
        command = [sys.executable, "-OB", str(script), str(path), "--artifact-dir", str(self.root)]
        normal = subprocess.run(command, capture_output=True, text=True)
        strict = subprocess.run(command + ["--require-content-checked"], capture_output=True, text=True)
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(strict.returncode, 1, strict.stderr)
        self.assertEqual(json.loads(normal.stdout), json.loads(strict.stdout))
        result = json.loads(strict.stdout)
        self.assertTrue(result["passes_declared_checks"])
        self.assertFalse(result["passes_content_checked_gate"])
        self.assertEqual(len(result["content_checked_gate_blockers"]), 2)
        for row in rows:
            name = row["performance"]["path"]
            data = json.loads((self.root / name).read_bytes())
            row["performance"] = self.report(name, structured_captures(data, self.root))
        result = self.check(rows)
        self.assertTrue(result["all_performance_capture_contents_checked"])
        self.assertFalse(result["passes_content_checked_gate"])
        self.assertEqual(result["content_checked_gate_blockers"],
                         ["build receipts not checked for every architecture"])

    def test_two_architectures_required(self):
        a, b = self.row(0x17), self.row(0x19)
        self.assertFalse(self.check([])["passes_declared_checks"])
        self.assertFalse(self.check([a])["passes_declared_checks"])
        self.assertTrue(self.check([a, b])["passes_declared_checks"])
        self.assertFalse(self.check([a, self.row(0x17, 3)])["passes_declared_checks"])

    def test_parity_report_reuse_rejected_even_with_matching_bdf(self):
        a = self.row(0x17, bdf="0000:01:00.0")
        b = self.row(0x19, bdf="0000:01:00.0")
        # Identical bytes under different filenames must not count twice.
        self.assertEqual(a["parity"]["sha256"], b["parity"]["sha256"])
        self.assertNotEqual(a["parity"]["path"], b["parity"]["path"])
        out = self.check([a, b])
        self.assertFalse(out["passes_declared_checks"])
        self.assertIn("parity report reused across architecture rows", out["rows"][1]["blockers"])
        b["parity"] = a["parity"]
        self.assertFalse(self.check([a, b])["passes_declared_checks"])
        # Distinct captures may have the same PCI address on different hosts.
        b = self.modify_report(b, "parity", lambda d: d.update(capture_id="other-run"))
        self.assertTrue(self.check([a, b])["passes_declared_checks"])

    def test_expected_diagnostic_failure_is_not_success(self):
        out = self.check([self.row(0x17), self.row(0x19, first_open="ENOTSUP")])
        self.assertFalse(out["passes_declared_checks"])
        self.assertIn("successful replacement-driver first open not observed", out["rows"][1]["blockers"])

    def test_tampered_raw_file_and_revision_rejected(self):
        a, b = self.row(0x17), self.row(0x19)
        bad = copy.deepcopy(b)
        bad["parity_candidate_commit"] = "c" * 40
        self.assertFalse(self.check([a, bad])["passes_declared_checks"])
        (self.root / "25-2-0-stock.txt").write_text("tampered")
        self.assertFalse(self.check([a, b])["passes_declared_checks"])

    def test_mismatched_architecture_and_report_digest_rejected(self):
        a, b = self.row(0x17), self.row(0x19)
        bad = copy.deepcopy(b)
        bad["implementation"] = 3
        self.assertFalse(self.check([a, bad])["passes_declared_checks"])
        bad = copy.deepcopy(b)
        bad["first_open"]["sha256"] = "0" * 64
        self.assertFalse(self.check([a, bad])["passes_declared_checks"])

    def modify_report(self, row, key, update):
        changed = copy.deepcopy(row)
        data = json.loads((self.root / row[key]["path"]).read_text())
        update(data)
        changed[key] = self.report("modified-" + row[key]["path"], data)
        return changed

    def test_runtime_and_cleanup_required(self):
        a, b = self.row(0x17), self.row(0x19)
        for field, value in [("effective_runtime_engines", False), ("driver_final", "nvidia_rs"),
                             ("module_loaded_final", True), ("error", "cleanup failed")]:
            with self.subTest(field=field):
                bad = self.modify_report(b, "first_open", lambda d: d.update({field: value}))
                self.assertFalse(self.check([a, bad])["passes_declared_checks"])

    def test_host_firmware_and_revision_attestations_required(self):
        a, b = self.row(0x17), self.row(0x19)
        for field in ("first_open_candidate_commit", "first_open_host_id",
                      "first_open_firmware", "parity_host_id", "parity_firmware"):
            with self.subTest(field=field):
                bad = copy.deepcopy(b)
                bad.pop(field)
                self.assertFalse(self.check([a, bad])["passes_declared_checks"])

    def test_individual_adverse_pair_blocks_even_when_median_improves(self):
        a, b = self.row(0x17), self.row(0x19)
        bad = self.modify_report(b, "performance",
                                 lambda d: d["pairs"][0]["candidate"].update(frame_ms=[20.] * 100))
        out = self.check([a, bad])
        self.assertFalse(out["passes_declared_checks"])
        self.assertTrue(any("adverse pair" in reason for reason in out["rows"][1]["blockers"]))



if __name__ == "__main__":
    unittest.main()
