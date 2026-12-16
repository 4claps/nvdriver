import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

spec = importlib.util.spec_from_file_location("compare_performance_evidence", Path(__file__).resolve().parents[2] / "tools/compare_performance_evidence.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def fixture():
    env = {k: "fixture-" + k for k in p.MATCH}
    stock = {"driver": "nvidia-proprietary", "driver_version": "stock-1", "environment": env,
             "evidence": "physical", "completed": True, "correctness_verified": True,
             "visual_quality_verified": True, "errors": 0, "features": ["Vulkan", "RT"],
             "artifact_sha256": "a" * 64, "frame_ms": [10.] * 100}
    cand = copy.deepcopy(stock)
    cand.update(driver="nvdriver", driver_version="candidate-1", artifact_sha256="b" * 64, frame_ms=[8.] * 100)
    pairs = [copy.deepcopy({"id": str(i), "order": "stock-first" if i % 2 == 0 else "candidate-first", "stock": stock, "candidate": cand}) for i in range(5)]
    for i, pair in enumerate(pairs):
        pair["stock"]["artifact_sha256"] = f"{i*2:064x}"
        pair["candidate"]["artifact_sha256"] = f"{i*2+1:064x}"
    return {"schema": 1, "required_metrics": ["fps", "fps_1pct_low", "frame_p95_ms", "frame_p99_ms"], "pairs": pairs}


def structured_captures(manifest, root):
    manifest["schema"] = 2
    for pair in manifest["pairs"]:
        for role in ("stock", "candidate"):
            c = pair[role]
            record = {"schema": 1, "pair_id": pair["id"], "order": pair["order"],
                      "role": role, "capture": {k:v for k,v in c.items()
                          if k not in ("artifact_path", "artifact_sha256")}}
            raw = json.dumps(record).encode()
            # Reuse the existing unique name when adapting matrix fixtures.
            name = c.get("artifact_path", f"{pair['id']}-{role}.json")
            (root / name).write_bytes(raw)
            c.update(artifact_path=name, artifact_sha256=hashlib.sha256(raw).hexdigest())
    return manifest


class EvidenceTest(unittest.TestCase):
    def test_frame_math_and_paired_directions(self):
        f = p.frame_metrics([10.] * 99 + [100.])
        self.assertAlmostEqual(f["fps"], 1000/10.9)
        self.assertEqual(f["fps_1pct_low"], 10.)
        self.assertEqual(f["frame_p99_ms"], 10.)
        out = p.compare(fixture())
        self.assertTrue(out["passes_declared_checks"])
        self.assertTrue(out["observed_median_improvement"])
        self.assertTrue(all(x["median_ratio"] == 1.25 for x in out["metrics"].values()))

    def test_optional_artifact_verification_reads_the_raw_captures(self):
        manifest = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pair in manifest["pairs"]:
                for role in ("stock", "candidate"):
                    capture = pair[role]
                    name = f"{pair['id']}-{role}.log"
                    raw = f"{role} capture {pair['id']}\n".encode()
                    (root / name).write_bytes(raw)
                    capture.update(artifact_path=name, artifact_sha256=hashlib.sha256(raw).hexdigest())
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            cmd = [sys.executable, p.__file__, str(path), "--artifact-dir", str(root)]
            good = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["verified_artifact_count"], 10)
            (root / "2-stock.log").write_bytes(b"changed")
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("2-stock.log", bad.stderr)
            self.assertIn("digest", bad.stderr)
            (root / "2-stock.log").unlink()
            missing = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("2-stock.log", missing.stderr)

    def test_structured_contents_and_cli_require_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = structured_captures(fixture(), root)
            self.assertFalse(p.compare(f)["capture_contents_checked"])
            self.assertEqual(p.verify_artifacts(f, root), 10)
            path = root / "manifest.json"
            path.write_text(json.dumps(f))
            cmd = [sys.executable, p.__file__, str(path)]
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            result = subprocess.run(cmd + ["--artifact-dir", str(root)], check=True, capture_output=True)
            self.assertTrue(json.loads(result.stdout)["capture_contents_checked"])
            # Valid unchanged digest, but falsified manifest timing.
            f["pairs"][0]["candidate"]["frame_ms"][0] = 1.0
            with self.assertRaisesRegex(ValueError, "contents differ"):
                p.verify_artifacts(f, root)

    def test_structured_identity_and_ambiguous_json_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key,value in (("role","stock"),("pair_id","wrong"),("order","candidate-first"),("schema",True)):
                f = structured_captures(fixture(), root)
                c = f["pairs"][0]["candidate"]
                path = root / c["artifact_path"]
                doc = json.loads(path.read_bytes())
                doc[key] = value
                raw = json.dumps(doc).encode()
                path.write_bytes(raw)
                c["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
                with self.assertRaisesRegex(ValueError, "contents differ"):
                    p.verify_artifacts(f, root)
            f = structured_captures(fixture(), root)
            c = f["pairs"][0]["candidate"]
            path = root / c["artifact_path"]
            raw = path.read_bytes()[:-1] + b',"schema":1}'
            path.write_bytes(raw)
            c["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
            with self.assertRaisesRegex(ValueError, "duplicate"):
                p.verify_artifacts(f, root)

    def test_stutter_not_hidden_by_average(self):
        f = fixture()
        for pair in f["pairs"]:
            pair["candidate"]["frame_ms"] = [5.] * 98 + [70., 90.]
        out = p.compare(f)
        self.assertFalse(out["passes_declared_checks"])
        self.assertGreater(out["metrics"]["fps"]["median_ratio"], 1)
        self.assertTrue(any("fps_1pct_low" in x for x in out["blockers"]))

    def test_missing_feature_and_failure_not_ignored(self):
        f = fixture()
        f["pairs"][0]["candidate"]["features"] = ["Vulkan"]
        f["pairs"][1]["candidate"].update(completed=False, errors=1)
        del f["pairs"][1]["candidate"]["frame_ms"]
        out = p.compare(f)
        self.assertFalse(out["passes_declared_checks"])
        self.assertEqual(len(out["pairs"]), 5)
        self.assertEqual(len(out["metrics"]["fps"]["pair_ratios"]), 4)

    def test_feature_coverage_is_repeatable_for_each_driver(self):
        for roles in (("stock", "candidate"), ("candidate",)):
            with self.subTest(roles=roles):
                f = fixture()
                for role in roles:
                    f["pairs"][2][role]["features"].append("different workload feature")
                out = p.compare(f)
                self.assertFalse(out["passes_declared_checks"])
                self.assertEqual(len(out["pairs"]), 5)
                self.assertTrue(any("features changed" in reason for reason in out["blockers"]))

    def test_consistent_candidate_superset_and_feature_order_are_allowed(self):
        f = fixture()
        for pair in f["pairs"]:
            pair["candidate"]["features"].append("mesh shaders")
        f["pairs"][1]["stock"]["features"].reverse()
        f["pairs"][2]["candidate"]["features"].reverse()
        self.assertTrue(p.compare(f)["passes_declared_checks"])

    def test_no_physical_claim_for_mock_or_quality_failure(self):
        f = fixture()
        f["pairs"][0]["candidate"].update(evidence="simulation", visual_quality_verified=False)
        self.assertFalse(p.compare(f)["passes_declared_checks"])

    def test_mismatch_and_malformed_rejected(self):
        for key, value in [("gpu_id", "other"), ("settings", "lower quality"), ("firmware", "other")]:
            f = fixture()
            f["pairs"][0]["candidate"]["environment"][key] = value
            with self.assertRaises(ValueError):
                p.compare(f)
        for value in (0, -1, True, float("nan"), float("inf")):
            f = fixture()
            f["pairs"][0]["candidate"]["frame_ms"][0] = value
            with self.assertRaises(ValueError):
                p.compare(f)
        f = fixture()
        f["required_metrics"] = ["fps"]
        with self.assertRaises(ValueError):
            p.compare(f)

    def test_order_and_duplicates(self):
        f = fixture()
        f["pairs"][1]["order"] = "stock-first"
        self.assertFalse(p.compare(f)["passes_declared_checks"])
        f["pairs"][1]["id"] = f["pairs"][0]["id"]
        with self.assertRaises(ValueError):
            p.compare(f)

    def test_reused_capture_and_changed_revision_rejected(self):
        f = fixture()
        f["pairs"][1]["stock"]["artifact_sha256"] = f["pairs"][0]["stock"]["artifact_sha256"]
        with self.assertRaisesRegex(ValueError, "artifact reused"):
            p.compare(f)
        f = fixture()
        f["pairs"][1]["candidate"]["driver_version"] = "different"
        with self.assertRaisesRegex(ValueError, "revision mismatch"):
            p.compare(f)

    def test_even_count_median_remains_serializable(self):
        import json
        f = fixture()
        extra = copy.deepcopy(f["pairs"][-1])
        extra.update(id="5", order="candidate-first")
        extra["stock"]["artifact_sha256"] = f"{10:064x}"
        extra["candidate"]["artifact_sha256"] = f"{11:064x}"
        f["pairs"].append(extra)
        f["required_metrics"] = ["throughput"]
        for pair in f["pairs"]:
            pair["stock"]["metrics"] = {"throughput": 1.0}
            pair["candidate"]["metrics"] = {"throughput": 1e308}
        out = p.compare(f)
        self.assertEqual(out["metrics"]["throughput"]["median_ratio"], 1e308)
        json.dumps(out, allow_nan=False)

    def test_exact_mean_matches_reference(self):
        import math
        import random
        import statistics
        rng = random.Random(1034)
        cases = [[5e-324], [5e-324, 1e308], [1e308] * 100,
                 [1.0, math.nextafter(1.0, 2.0)], [3.0, 3.0]]
        for _ in range(1000):
            cases.append([math.ldexp(rng.random() + 0.5, rng.randint(-1070, 1020))
                          for _ in range(rng.randint(1, 100))])
        for values in cases:
            self.assertEqual(p._exact_float_mean(values), statistics.mean(values))
        for size in (100, 101, 999, 1000, 10001):
            values = [rng.uniform(4.0, 40.0) for _ in range(size)]
            ordered = sorted(values)
            self.assertEqual(p.frame_metrics(values), {
                "fps": 1000 / statistics.mean(ordered),
                "fps_1pct_low": 1000 / statistics.mean(ordered[-math.ceil(size / 100):]),
                "frame_p95_ms": ordered[math.ceil(.95 * size) - 1],
                "frame_p99_ms": ordered[math.ceil(.99 * size) - 1],
            })

    def test_unrepresentable_numbers_rejected_cleanly(self):
        with self.assertRaisesRegex(ValueError, "invalid frame interval"):
            p.frame_metrics([10**400] * 100)
        with self.assertRaisesRegex(ValueError, "invalid fps"):
            p.frame_metrics([5e-324] * 100)
        self.assertEqual(p.frame_metrics([1e308] * 100)["fps"], 1000 / 1e308)

    def test_general_workload(self):
        f = fixture()
        f["required_metrics"] = ["throughput", "energy_j"]
        for pair in f["pairs"]:
            pair["stock"]["metrics"] = {"throughput": 100, "energy_j": 10}
            pair["candidate"]["metrics"] = {"throughput": 120, "energy_j": 9}
        self.assertTrue(p.compare(f)["passes_declared_checks"])
