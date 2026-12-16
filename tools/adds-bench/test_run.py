# SPDX-License-Identifier: MIT
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run
from run import analyse, percentile, FIELDS
HEADER = ",".join(FIELDS)+"\n"
RAW = HEADER+"0,0,100,50,2,5,1\n0,1,100,50,2,15,1\n1,0,300,90,3,20,1\n1,1,300,90,3,30,1\n"


class Tests(unittest.TestCase):
    def test_supervised_child_termination(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp) / "pid"
            code = ("import run,sys; run.run_child([sys.executable, '-c', "
                    "'import os,time,sys; open(sys.argv[1], \"w\").write(str(os.getpid())); "
                    "time.sleep(60)', sys.argv[1]], timeout=65, check=True)")
            with subprocess.Popen([sys.executable, "-B", "-c", code, str(ready)],
                                  cwd=Path(__file__).parent,
                                  stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL) as parent:
                child_pid = None
                try:
                    deadline = time.monotonic() + 5
                    while not ready.exists() or not ready.read_text():
                        if time.monotonic() >= deadline:
                            self.fail("child did not start")
                        time.sleep(.02)
                    child_pid = int(ready.read_text())
                    parent.send_signal(signal.SIGTERM)
                    self.assertNotEqual(parent.wait(timeout=5), 0)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(child_pid, 0)
                finally:
                    if parent.poll() is None:
                        parent.send_signal(signal.SIGTERM)
                        parent.wait(timeout=5)
                    if child_pid is not None:
                        # Only check the known child PID; do not kill by name.
                        self.assertFalse(Path(f"/proc/{child_pid}").exists())

    def test_cancel_during_popen_retains_and_reaps_child(self):
        real_popen = subprocess.Popen
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(signum=signum):
                children = []
                def launch(*args, **kwargs):
                    child = real_popen(*args, **kwargs)
                    children.append(child)
                    os.kill(os.getpid(), signum)
                    return child
                previous = signal.getsignal(signum)
                try:
                    with patch("run.subprocess.Popen", side_effect=launch):
                        with self.assertRaises(InterruptedError):
                            run.run_child([sys.executable, "-c", "import time; time.sleep(60)"],
                                          timeout=5, check=True)
                    self.assertEqual(len(children), 1)
                    self.assertIsNotNone(children[0].returncode)
                    self.assertEqual(signal.getsignal(signum), previous)
                finally:
                    for child in children:
                        if child.poll() is None:
                            child.kill()
                        child.wait()

    def test_supervised_child_timeout_and_exit(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            run.run_child([sys.executable, "-c", "import time; time.sleep(60)"], timeout=.05)
        result = run.run_child([sys.executable, "-c", "raise SystemExit(7)"], timeout=5)
        self.assertEqual(result.returncode, 7)
        with self.assertRaises(subprocess.CalledProcessError):
            run.run_child([sys.executable, "-c", "raise SystemExit(7)"], timeout=5, check=True)

    def test_complete(self):
        s=analyse(RAW,2,2)
        self.assertEqual(s["completion_interval_ns"],{"p50":15,"p95":30,"p99":30})
        self.assertEqual(s["median_process_cpu_ns"],70)
        self.assertEqual(s["voluntary_context_switches_total"],5)
        self.assertIsNone(s["true_wakeups"])

    def test_missing(self):
        with self.assertRaises(ValueError): analyse(RAW,3,2)

    def test_duplicate(self):
        with self.assertRaises(ValueError): analyse(RAW+"0,0,100,50,2,5,1\n",2,2)

    def test_wrong_output(self):
        with self.assertRaises(ValueError): analyse(RAW.replace("5,1\n","5,0\n"),2,2)

    def test_nan(self):
        with self.assertRaises(ValueError): analyse(RAW.replace(",5,1\n",",nan,1\n"),2,2)

    def test_inconsistent_cpu(self):
        with self.assertRaises(ValueError): analyse(RAW.replace("0,1,100,50","0,1,100,60"),2,2)

    def test_percentile(self):
        self.assertEqual(percentile([100,1,2],.95),100)

    def test_bad_header(self):
        with self.assertRaises(ValueError): analyse("oops\n",1,1)

    def test_invalid_matched_config_rejected_before_device_access(self):
        valid = dict.fromkeys(("clock_policy", "toolkit", "userspace", "workload",
                               "instrumentation", "stock_version"), "matched")
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            output = Path(tmp) / "evidence"
            args = ["run.py", "--mode", "stream", "--waiters", "1",
                    "--pattern", "idle", "--label", "test", "--pci-bdf", "0000:01:00.0",
                    "--expect-pci-driver", "nvidia_rs", "--pair-id", "0",
                    "--arm", "nvdriver", "--matched-config", str(config),
                    "--output", str(output)]
            for raw in ("null", "[]", "{}", "false", "{",
                        json.dumps(dict(valid, clock_policy=" ")),
                        json.dumps(dict(valid, toolkit=3))):
                with self.subTest(raw=raw):
                    config.write_text(raw)
                    with patch("sys.argv", args), patch("run.binding") as binding, \
                         patch("run.subprocess.run") as launch, contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as error:
                            run.main()
                        self.assertEqual(error.exception.code, 2)
                        binding.assert_not_called()
                        launch.assert_not_called()
                        self.assertFalse(output.exists())
            config.write_text(json.dumps(valid))
            with patch("sys.argv", args), patch("run.binding", side_effect=RuntimeError("device reached")):
                with self.assertRaisesRegex(RuntimeError, "device reached"):
                    run.main()

    def test_native_round_order(self):
        # Structural regression check; does not claim physical GPU idle.
        for name, setup, producer, following in (
            ("cuda_wait.cu", "CUDA(cudaDeviceSynchronize());", "produce<<<", "CUDA(cudaEventDestroy"),
            ("vulkan_wait.cpp", "VK(vkResetFences(dev, 1, &fence));", "VK(vkQueueSubmit(queue, 1, &submit", "VK(vkResetFences(dev, 1, &fence));"),
        ):
            with self.subTest(source=name):
                source = Path(__file__).with_name(name).read_text()
                loop = source[source.index("for (int r = -1;"): ]
                for delay in ("milliseconds(20)", "milliseconds(1)"):
                    self.assertLess(loop.index(setup), loop.index(delay))
                    self.assertLess(loop.index(delay), loop.index("auto start = Clock::now();"))
                self.assertLess(loop.index("auto start = Clock::now();"), loop.index(producer))
                row = loop.index('printf("%d,%d,')
                flush = loop.index("fflush(stdout)", row)
                self.assertLess(loop.index("auto end = Clock::now();"), row)
                self.assertLess(flush, loop.index(following, row))
