"""tools/gpu_load.py: argument refusals and the health gate, on a fake /proc (GPU_LOAD_PROC). Only refusing cases run:
a passing gate would go on to open libcuda, and nothing here may touch a GPU."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "tools/gpu_load.py"


def run(*args, proc=None):
    env = {k: v for k, v in os.environ.items() if k != "GPU_LOAD_PROC"}
    if proc is not None:
        env["GPU_LOAD_PROC"] = str(proc)
    return subprocess.run([sys.executable, str(SCRIPT), *args], env=env, capture_output=True, timeout=30)


def fake_proc(root, taint="0", mounts="proc /proc proc rw,nosuid 0 0\n", tasks=()):
    (root / "sys/kernel").mkdir(parents=True)
    (root / "sys/kernel/tainted").write_text(taint)
    (root / "self").mkdir()
    (root / "self/mounts").write_text(mounts)
    for pid, comm, state in tasks:
        (root / str(pid)).mkdir()
        (root / str(pid) / "stat").write_bytes(b"%d (" % pid + comm + b") " + state + b" 1 1 1\n")
    return root


class GpuLoadGateTests(unittest.TestCase):
    def refused(self, run_result, text):
        err = run_result.stderr.decode(errors="replace")
        self.assertNotEqual(run_result.returncode, 0, err)
        self.assertNotIn("Traceback", err)
        self.assertIn(text, err)

    def test_argument_refusals(self):
        """Every row runs on a sick fake /proc: even if the argument check regressed, nothing reaches libcuda."""
        rows = {(): "usage: gpu_load.py SECONDS", ("abc",): "usage: gpu_load.py SECONDS", ("nan",): "finite number",
                ("inf",): "finite number", ("0",): "finite number", ("-5",): "finite number"}
        for args, text in rows.items():
            with self.subTest(args=args), tempfile.TemporaryDirectory() as d:
                self.refused(run(*args, proc=fake_proc(Path(d) / "proc", taint="128")), text)

    def test_healthy_gate_stops_at_the_hook_before_cuda(self):
        self.refused(self.gate(), "not loading CUDA")

    def gate(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            return run("5", proc=fake_proc(Path(d) / "proc", **kw))

    def test_oops_taint(self):
        self.refused(self.gate(taint="128"), "kernel oops taint (128): stop")

    def test_non_numeric_taint(self):
        self.refused(self.gate(taint="abc"), "failed to read /proc/sys/kernel/tainted")

    def test_d_state_nvidia_task(self):
        self.refused(self.gate(tasks=[(10, b"nv_open_q", b"D")]), "D-state nv_open_q task")

    def test_non_utf8_comm_is_not_a_crash(self):
        self.refused(self.gate(tasks=[(11, b"nvidia\xff", b"D")]), "D-state nvidia")

    @unittest.skipIf(os.geteuid() == 0, "root passes the hidepid check")
    def test_hidepid_refused_for_a_non_root_user(self):
        self.refused(self.gate(mounts="proc /proc proc rw,hidepid=2 0 0\n"), "hidepid")


if __name__ == "__main__":
    unittest.main()
