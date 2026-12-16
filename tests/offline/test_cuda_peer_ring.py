"""Check the ring workloads against CPU implementations of their CUDA calls."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def build_probe(directory, name):
    probe = Path(directory) / name
    source = ROOT / "tools" / (name + ".c")
    stub = Path(__file__).with_name("cuda_peer_ring_stub.c")
    cc = os.environ.get("CC", "cc")
    subprocess.run(
        [cc, "-O2", "-rdynamic", "-Wl,--wrap=dlopen", str(source), str(stub),
         "-ldl", "-o", str(probe)],
        check=True,
    )
    return probe


class PeerRingTests(unittest.TestCase):
    def test_capability_is_distinct_from_driver_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            probe = build_probe(directory, "cuda_p2p_cyclic_read_stress")
            for flag, code in ((None, 0), ("MISSING_RETURN_LINK", 217), ("MISSING_FORWARD_LINK", 217),
                               ("QUERY_ERROR", 101), ("ENABLE_ERROR", 704)):
                with self.subTest(flag=flag):
                    env = {}
                    if flag:
                        env[flag] = "1"
                    result = subprocess.run([str(probe)], capture_output=True, text=True, env=env, timeout=10)
                    report = json.loads(result.stdout)
                    self.assertEqual(report["rc"], code)
                    self.assertEqual(report["passed"], code == 0)
                    self.assertEqual(result.returncode, int(code != 0))
                    self.assertEqual(result.stderr.count("ring kernel launched"), 16 if code == 0 else 0)
                    if code == 217:
                        source = 1 if flag == "MISSING_RETURN_LINK" else 0
                        peer = 1 - source
                        self.assertEqual(report.get("unsupported_peer_access"), {"source_gpu": source, "peer_gpu": peer})
                        self.assertIn(f"GPU {source} to GPU {peer}", result.stderr)
                    else:
                        self.assertNotIn("unsupported_peer_access", report)

    def test_multigpu_ring_reports_the_failing_call_in_each_direction(self):
        errors = {"ctx": 201, "alloc": 2, "memcpy": 217, "sync": 719, "dtoh": 1, "free": 1}
        with tempfile.TemporaryDirectory() as directory:
            probe = build_probe(directory, "cuda_multigpu_parity")

            def run(fault="", at=0):
                result = subprocess.run([str(probe)], capture_output=True, text=True, timeout=10,
                                        env={"FAULT": fault, "AT": str(at)})
                report = json.loads(result.stdout)
                self.assertEqual(result.returncode, int(bool(fault)), result.stderr)
                self.assertEqual(report["passed"], not fault)
                self.assertTrue(report["p2p"]["all_peer_enabled"])
                self.assertEqual(report["p2p"]["all_ring_memcpy_ok"], not fault)
                return report["p2p"]["ring_links"]

            baseline = run()
            self.assertEqual(len(baseline), 2)
            for fault in (*errors, "data"):
                for at in range(1, 5):
                    with self.subTest(fault=fault, at=at):
                        links = run(fault, at)
                        index, back = divmod(at - 1, 2)
                        direction = "bwd" if back else "fwd"
                        self.assertEqual(links[1 - index], baseline[1 - index])
                        link = links[index]
                        self.assertFalse(link[f"ok_{direction}"])
                        self.assertTrue(link["ok_fwd" if back else "ok_bwd"])
                        # Cleanup must still run after a successful allocation.
                        skipped = False
                        for step, code in errors.items():
                            if step == "free":
                                skipped = fault in ("ctx", "alloc")
                            expected = -1 if skipped else code if step == fault else 0
                            self.assertEqual(link.get(f"rc_{step}_{direction}"), expected)
                            skipped = skipped or step == fault

            for link in baseline:
                for direction in ("fwd", "bwd"):
                    self.assertTrue(link[f"ok_{direction}"])
                    self.assertNotEqual(link[f"digest_{direction}"], "0x0000000000000000")
                    for step in errors:
                        self.assertEqual(link.get(f"rc_{step}_{direction}"), 0)
