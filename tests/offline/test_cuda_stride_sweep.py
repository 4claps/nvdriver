"""tools/cuda_stride_sweep.c against a fake libcuda that runs its kernels on the CPU.

No GPU and no CUDA toolkit: the tool and tests/offline/cuda_stride_sweep_fake.c are compiled
with the host C compiler.
"""
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20


class StrideSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.tool = cls.dir / "cuda-stride-sweep"
        cls.fake = cls.dir / "libcuda-fake.so"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "tools/cuda_stride_sweep.c"),
                        "-ldl", "-lm", "-o", str(cls.tool)], check=True)
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-shared", "-fPIC",
                        str(Path(__file__).with_name("cuda_stride_sweep_fake.c")), "-o", str(cls.fake)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_tool(self, *args, env=None, fake=True, timeout=300, **kwargs):
        command = [str(self.tool), *args]
        if fake:
            command += ["--libcuda", str(self.fake)]
        # The fake's settings come from the test only, never from the caller's shell.
        clean = {key: value for key, value in os.environ.items() if not key.startswith("FAKE_")}
        clean.update(env or {})
        if "FAKE_VIRTUAL_MS_STEP" in clean:
            clean["LD_PRELOAD"] = str(self.fake)     # the fake's clock_gettime replaces the tool's
        kwargs.setdefault("stdout", subprocess.PIPE)
        return subprocess.run(command, stderr=subprocess.PIPE, text=True, timeout=timeout, env=clean, **kwargs)

    @staticmethod
    def parse(text):
        header = {}
        rows = []
        lines = [line for line in text.splitlines() if line]
        for line in lines:
            if line.startswith("# "):
                for item in line[2:].split():
                    if "=" in item:
                        key, value = item.split("=", 1)
                        header[key] = value
        data = [line for line in lines if not line.startswith("#")]
        rows = list(csv.DictReader(data))
        return header, rows

    def test_default_matrix(self):
        done = self.run_tool("--print-matrix", fake=False)
        self.assertEqual(done.returncode, 0)
        rows = list(csv.DictReader(done.stdout.splitlines()))
        self.assertEqual(len(rows), 139)
        spans = sorted({int(row["span_bytes"]) for row in rows})
        strides = sorted({int(row["stride_bytes"]) for row in rows})
        self.assertEqual(spans, [MIB << i for i in range(11)])
        self.assertEqual(strides, [256 << i for i in range(14)])
        self.assertIn(4096, strides)
        self.assertIn(131072, strides)
        for row in rows:
            span, stride, slots = (int(row[k]) for k in ("span_bytes", "stride_bytes", "slots"))
            self.assertEqual(slots * stride, span)
            self.assertGreaterEqual(slots, 16)          # no degenerate pair
            self.assertEqual(int(row["distinct_addresses"]), slots)
            # The working set is not the span: the words read are slots, the regions follow.
            self.assertEqual(int(row["pages_4k"]), slots if stride >= 4096 else span // 4096)
            self.assertEqual(int(row["pages_128k"]), slots if stride >= 131072 else max(1, span // 131072))
        # The four points of the GM107 big-page report are in the matrix too.
        pairs = {(int(row["span_bytes"]), int(row["stride_bytes"])) for row in rows}
        for point in ((64 * MIB, 4096), (64 * MIB, 131072), (1024 * MIB, 4096), (1024 * MIB, 131072)):
            self.assertIn(point, pairs)

    def test_invalid_arguments(self):
        for args in (["--max-span", "3M"], ["--min-stride", "2"], ["--reps", "0"], ["--bogus"],
                     ["--min-span", "64M", "--max-span", "1M"], ["--label", "a,b"],
                     ["--min-span", "1M", "--max-span", "1M", "--min-stride", "1M"]):
            with self.subTest(args=args):
                self.assertEqual(self.run_tool(*args, fake=False).returncode, 2)

    def test_numeric_arguments_are_parsed_strictly(self):
        bad = (["--device", "bogus"], ["--device", "-1"], ["--device", "1x"], ["--device", "99999999999999999999"],
               ["--reps", "3junk"], ["--reps", "65"], ["--reps", "-3"], ["--reps", "4294967299"], ["--reps", ""],
               ["--max-seconds", "nan"], ["--max-seconds", "inf"], ["--max-seconds", "10x"],
               ["--max-seconds", "-1"], ["--max-seconds", "0"], ["--max-seconds", "1e999"], ["--max-seconds", ""],
               ["--min-stride", "256.5"], ["--max-span", "inf"], ["--max-span", "nan"], ["--max-span", "1e30"],
               ["--max-span", "64Mx"], ["--loads", "-65536"], ["--min-slots", "0"])
        for args in bad:
            with self.subTest(args=args):
                done = self.run_tool(*args, "--print-matrix", fake=False, timeout=20)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertEqual(done.stdout, "")
        good = (["--device", "0"], ["--reps", "64"], ["--max-seconds", "0.5"], ["--min-stride", "256K"],
                ["--min-span", "0.5M"], ["--max-span", "1GiB"])
        for args in good:
            with self.subTest(args=args):
                self.assertEqual(self.run_tool(*args, "--print-matrix", fake=False, timeout=20).returncode, 0)

    def test_stride_range_is_bounded(self):
        # 2^63 made `stride <<= 1` wrap to zero (an endless loop); 4096G needed a 41st summary column.
        for stride in ("9223372036854775808", "4096G", "16G"):
            with self.subTest(stride=stride):
                done = self.run_tool("--min-stride", "4", "--max-stride", stride, "--print-matrix", fake=False,
                                     timeout=20)
                self.assertEqual(done.returncode, 2)
        # The widest ranges the tool accepts enumerate, measure and summarise.
        done = self.run_tool("--min-span", "1", "--max-span", "8G", "--min-stride", "4", "--max-stride", "8G",
                             "--min-slots", "1", "--print-matrix", fake=False, timeout=20)
        self.assertEqual(done.returncode, 0)
        self.assertEqual(len(done.stdout.splitlines()) - 1, sum(32 - i for i in range(32)))
        done = self.run_tool("--min-span", "1", "--max-span", "1M", "--min-stride", "4", "--max-stride", "8G",
                             "--loads", "65536", "--reps", "1", "--no-legacy")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.parse(done.stdout)[0]["complete"], "1")

    def test_documented_build_commands_work_in_a_fresh_checkout(self):
        source = (ROOT / "tools/cuda_stride_sweep.c").read_text()
        header = source[:source.index("*/")]
        commands = [line.strip(" *") for line in header.splitlines()
                    if line.strip(" *").startswith(("mkdir ", "cc "))]
        self.assertEqual(len(commands), 2, commands)
        checkout = self.dir / "fresh-checkout"
        (checkout / "tools").mkdir(parents=True)
        for name in ("cuda_stride_sweep.c", "cuda_ptx_target.h"):
            shutil.copy(ROOT / "tools" / name, checkout / "tools" / name)
        for command in commands:
            subprocess.run(command.split(), cwd=checkout, check=True)
        self.assertTrue(os.access(checkout / "target/hardware-hello/cuda-stride-sweep", os.X_OK))

    def test_legacy_section_does_not_claim_the_report_method(self):
        source = (ROOT / "tools/cuda_stride_sweep.c").read_text()
        header = " ".join(source[:source.index("*/")].replace("*", " ").split())
        self.assertNotIn("the way it measured them", header)
        self.assertIn("not a reproduction of the report's method", header)
        self.assertIn("median of five samples where this section takes --reps (default 3)", header)

    def test_small_sweep_end_to_end(self):
        log = self.dir / "launches.log"
        log.unlink(missing_ok=True)
        done = self.run_tool("--max-span", "64M", "--loads", "65536", "--label", "fake-run",
                             env={"FAKE_LOG": str(log)})
        self.assertEqual(done.returncode, 0, done.stderr)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["label"], "fake-run")
        self.assertEqual(header["compute_capability"], "5.0")
        self.assertEqual(header["attribute_clock_rate_khz"], "1084500")
        self.assertEqual(header["attribute_memory_clock_rate_khz"], "2700000")
        self.assertEqual(header["complete"], "1")
        self.assertIn("sm_mhz_before", header)
        self.assertIn("sm_mhz_after", header)
        legacy = [row for row in rows if row["section"] == "legacy"]
        sweep = [row for row in rows if row["section"] == "sweep"]
        # 1 GiB is above --max-span, so only the 64 MiB legacy span runs: 2 strides x 3 reps.
        self.assertEqual(len(legacy), 6)
        for row in legacy:
            self.assertEqual(int(row["span_bytes"]), 64 * MIB)
            self.assertEqual(int(row["loads_per_launch"]), int(row["slots"]))   # every slot once
            self.assertEqual(int(row["launches"]), 64)
        pairs = {(int(row["span_bytes"]), int(row["stride_bytes"])) for row in sweep}
        expected = {(MIB << i, 256 << j) for i in range(7) for j in range(14) if (MIB << i) // (256 << j) >= 16}
        self.assertEqual(pairs, expected)
        for pair in pairs:
            self.assertEqual(sum(1 for row in sweep
                                 if (int(row["span_bytes"]), int(row["stride_bytes"])) == pair), 3)
        for row in sweep:
            slots, loads = int(row["slots"]), int(row["loads_per_launch"])
            self.assertEqual(loads, max(65536, slots))
            self.assertEqual(loads % slots, 0)                                   # whole passes over the slots
            self.assertTrue(1 <= int(row["launches"]) <= 64)
            self.assertGreater(float(row["mreads_per_s"]), 0)
            self.assertAlmostEqual(float(row["mreads_per_s"]),
                                   loads / float(row["seconds_per_launch"]) / 1e6, delta=float(row["mreads_per_s"]) * 1e-3)
        # The kernel got the report's access pattern: mask = slots - 1, stride in words.
        launches = {tuple(int(x) for x in line.split()) for line in log.read_text().splitlines()}
        self.assertIn((16384, 16383, 1024), launches)      # legacy 64 MiB at 4 KiB: 16384 slots, once each
        self.assertIn((512, 511, 32768), launches)         # legacy 64 MiB at 128 KiB
        self.assertIn((65536, 4095, 64), launches)         # sweep 1 MiB at 256 B
        # Human summary on stderr.
        self.assertIn("summary of the sweep: median Mreads/s", done.stderr)
        self.assertIn("summary of the legacy points", done.stderr)
        # No line of the summary can be taken for a CSV row when stdout and stderr share a log.
        for line in done.stderr.splitlines():
            self.assertFalse(line.startswith(("sweep,", "legacy,", "section,", "# ")), line)

    def launch_mode(self, *extra, env=None):
        return self.run_tool("--launch-counts", "1,4", "--reps", "2", "--launch-span", "1M",
                             "--launch-stride", "4K", "--label", "fake-launch", *extra, env=env)

    def test_launch_count_mode_end_to_end(self):
        log = self.dir / "launch-mode.log"
        log.unlink(missing_ok=True)
        done = self.launch_mode(env={"FAKE_LOG": str(log)})
        self.assertEqual(done.returncode, 0, done.stderr)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["format"], "launch-count/1")
        self.assertEqual(header["grid"], "64x128")
        self.assertEqual(header["launch_counts"], "1,4")
        self.assertEqual((header["span"], header["stride"], header["slots"]), (str(MIB), "4096", "256"))
        self.assertEqual(header["complete"], "1")
        self.assertEqual({row["section"] for row in rows}, {"launch_count"})
        self.assertEqual([(int(r["launches"]), int(r["rep"])) for r in rows], [(1, 0), (1, 1), (4, 0), (4, 1)])
        for row in rows:
            self.assertEqual(int(row["loads_per_launch"]), 256)            # every slot once per launch
            self.assertEqual((int(row["lanes"]), int(row["active_lanes"])), (8192, 256))
            loop, sync, total = (float(row[k]) for k in ("loop_seconds", "sync_seconds", "total_seconds"))
            self.assertAlmostEqual(total, loop + sync, delta=1e-6)
            self.assertAlmostEqual(float(row["us_per_launch"]), total / int(row["launches"]) * 1e6,
                                   delta=float(row["us_per_launch"]) * 1e-3)
        # Per count: one warm-up launch, then launches x reps; no legacy or sweep launches.
        self.assertEqual(len(log.read_text().splitlines()), (1 + 2) + (1 + 4 * 2))
        self.assertIn("summary of the launch counts", done.stderr)
        self.assertNotIn("summary of the sweep", done.stderr)

    def test_launch_count_mode_times_the_loop_and_the_synchronise_apart(self):
        # Virtual clock: launch n costs n x 1 ms, every synchronise 5 ms, every clock read 1 us.
        done = self.launch_mode(env={"FAKE_VIRTUAL_MS_STEP": "1", "FAKE_VIRTUAL_SYNC_MS": "5"})
        self.assertEqual(done.returncode, 0, done.stderr)
        _, rows = self.parse(done.stdout)
        for row in rows:
            self.assertAlmostEqual(float(row["sync_seconds"]), 0.005, delta=1e-5)
        # Count 4, rep 0: launches 4..7 after one warm-up launch at count 1, two reps and one warm-up at 4.
        four = [row for row in rows if row["launches"] == "4"]
        self.assertAlmostEqual(float(four[0]["loop_seconds"]), (5 + 6 + 7 + 8) * 1e-3, delta=1e-4)

    def test_launch_count_mode_with_excess_threads(self):
        log = self.dir / "launch-grid.log"
        log.unlink(missing_ok=True)
        done = self.launch_mode("--launch-grid", "160x256", env={"FAKE_LOG": str(log)})
        self.assertEqual(done.returncode, 0, done.stderr)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["grid"], "160x256")
        for row in rows:
            self.assertEqual((int(row["lanes"]), int(row["active_lanes"])), (40960, 256))
        self.assertEqual(header["complete"], "1")

    def test_launch_count_mode_checks_the_checksum(self):
        done = self.launch_mode(env={"FAKE_CORRUPT_WORD": "1024"})
        self.assertEqual(done.returncode, 1)
        self.assertIn("checksum", done.stderr)
        header, _ = self.parse(done.stdout)
        self.assertEqual(header["complete"], "0")

    def test_launch_count_mode_stops_at_the_deadline(self):
        done = self.run_tool("--launch-counts", "1,64,64", "--reps", "3", "--launch-span", "1M",
                             "--launch-stride", "4K", "--max-seconds", "1",
                             env={"FAKE_VIRTUAL_MS_STEP": "10"})
        self.assertEqual(done.returncode, 3, done.stderr)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["complete"], "0")
        self.assertTrue(rows)

    def test_launch_count_allocation_that_ends_past_the_deadline_starts_no_fill(self):
        log, trace = self.dir / "launch-late.log", self.dir / "launch-late.trace"
        log.unlink(missing_ok=True)
        trace.unlink(missing_ok=True)
        done = self.run_tool("--launch-counts", "1", "--launch-span", "1M", "--launch-stride", "4K",
                             "--max-seconds", "0.5",
                             env={"FAKE_VIRTUAL_MS_STEP": "1", "FAKE_VIRTUAL_ALLOC_MS": "1000",
                                  "FAKE_LOG": str(log), "FAKE_TRACE": str(trace)})
        self.assertEqual(done.returncode, 3, done.stderr)
        header, rows = self.parse(done.stdout)
        self.assertEqual((header["complete"], rows), ("0", []))
        self.assertNotIn("launch-count allocation", done.stdout)      # no fill was started
        self.assertFalse(log.exists())                                  # no read kernel was launched
        calls = [line.split()[0] for line in trace.read_text().splitlines()]
        self.assertEqual(calls.count("mem_alloc"), calls.count("mem_free"))   # the late buffer was released

    def test_launch_count_arguments_are_checked(self):
        for args in (["--launch-counts", "0"], ["--launch-counts", "1,,2"], ["--launch-counts", "65537"],
                     ["--launch-counts", ",".join(["1"] * 17)], ["--launch-counts", "1,"], ["--launch-counts", "x"],
                     ["--launch-counts", "1", "--launch-grid", "0x128"], ["--launch-counts", "1", "--launch-grid", "1x2048"],
                     ["--launch-counts", "1", "--launch-grid", "2048x1024"], ["--launch-counts", "1", "--launch-grid", "64"],
                     ["--launch-counts", "1", "--launch-stride", "2M", "--launch-span", "1M"],
                     ["--launch-counts", "1", "--launch-span", "1M", "--launch-stride", "128K"],
                     ["--launch-counts", "1", "--print-matrix"]):
            with self.subTest(args=args):
                self.assertEqual(self.run_tool(*args, fake=False).returncode, 2)

    def test_compare_tool_refuses_a_launch_count_csv(self):
        done = self.launch_mode()
        self.assertEqual(done.returncode, 0, done.stderr)
        path = self.dir / "launch.csv"
        path.write_text(done.stdout)
        compare = subprocess.run(["python3", str(ROOT / "tools/compare_stride_sweeps.py"), str(path), str(path)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertNotEqual(compare.returncode, 0)
        self.assertIn("no sweep rows", compare.stderr)

    def test_one_allocation_and_one_context_serve_the_whole_sweep(self):
        done = self.run_tool("--max-span", "16M", "--loads", "65536", "--no-legacy")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.count("sweep allocation span=16777216"), 1)
        self.assertNotIn("legacy allocation", done.stdout)
        # The fake refuses a second context and reports leaks at destroy, so exit 0 means one
        # context, every allocation freed and the module unloaded.

    def test_checksum_mismatch_is_an_error(self):
        # Word 0 is read by every pair: flip one bit of it after the fill.
        done = self.run_tool("--max-span", "4M", "--loads", "65536", "--no-legacy", env={"FAKE_CORRUPT_WORD": "0"})
        self.assertEqual(done.returncode, 1)
        self.assertIn("read checksum", done.stderr)
        header, _ = self.parse(done.stdout)
        self.assertEqual(header["complete"], "0")

    def test_ptx_is_retargeted_per_device(self):
        for cc in ("5.0", "5.2", "6.1", "7.0", "8.6"):
            with self.subTest(cc=cc):
                done = self.run_tool("--max-span", "1M", "--loads", "65536", "--no-legacy", env={"FAKE_CC": cc})
                self.assertEqual(done.returncode, 0, done.stderr)

    def test_span_shrinks_when_the_allocation_does_not_fit(self):
        done = self.run_tool("--max-span", "64M", "--loads", "65536", "--no-legacy",
                             env={"FAKE_FREE_BYTES": str(20 * MIB)})
        self.assertEqual(done.returncode, 0, done.stderr)
        _, rows = self.parse(done.stdout)
        self.assertEqual(max(int(row["span_bytes"]) for row in rows), 16 * MIB)
        self.assertIn("largest span halved", done.stdout)

    def test_fake_settings_in_the_callers_shell_do_not_reach_the_tests(self):
        with mock.patch.dict(os.environ, {"FAKE_CORRUPT_WORD": "0", "FAKE_FREE_BYTES": "1", "FAKE_CC": "9.9",
                                          "FAKE_FAIL_DESTROY": "1"}):
            done = self.run_tool("--max-span", "1M", "--loads", "65536", "--no-legacy")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(self.parse(done.stdout)[0]["compute_capability"], "5.0")
            # A setting the test passes itself still applies.
            done = self.run_tool("--max-span", "1M", "--loads", "65536", "--no-legacy",
                                 env={"FAKE_CORRUPT_WORD": "0"})
            self.assertEqual(done.returncode, 1)

    def test_unwritable_launch_log_fails_the_launch(self):
        done = self.run_tool("--max-span", "1M", "--loads", "65536", "--no-legacy", env={"FAKE_LOG": str(self.dir)})
        self.assertEqual(done.returncode, 1)
        self.assertIn("fake libcuda: cannot write FAKE_LOG " + str(self.dir), done.stderr)
        self.assertNotIn("complete=", done.stdout)

    def test_completion_record_needs_a_successful_teardown(self):
        done = self.run_tool("--max-span", "1M", "--loads", "65536", "--no-legacy", env={"FAKE_FAIL_DESTROY": "1"})
        self.assertEqual(done.returncode, 1)
        self.assertIn("ctx_destroy", done.stderr)
        self.assertIn("sweep,", done.stdout)                 # the measurements ran
        self.assertNotIn("complete=", done.stdout)
        # And on success it is the last line of the CSV.
        done = self.run_tool("--max-span", "1M", "--loads", "65536", "--no-legacy")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(done.stdout.splitlines()[-1].startswith("# complete=1 "))

    SMALL = ("--max-span", "1M", "--loads", "65536", "--no-legacy")
    ACQUIRE = ["ctx_create 0 0", "module_load 0 0", "mem_alloc 32768 0", f"mem_alloc {MIB} 0"]
    RELEASE = ["mem_free 0 0", "mem_free 0 0", "module_unload 0 0", "ctx_destroy 0 0"]

    def traced(self, *args, env=None, **kwargs):
        trace = self.dir / "resources.trace"
        trace.unlink(missing_ok=True)
        done = self.run_tool(*args, env=dict(env or {}, FAKE_TRACE=str(trace)), **kwargs)
        return done, trace.read_text().splitlines()

    def test_successful_run_releases_in_the_same_order_as_before(self):
        done, trace = self.traced(*self.SMALL)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(trace, self.ACQUIRE + self.RELEASE)

    def test_fatal_exits_release_what_the_run_holds(self):
        cases = (
            # A read launch fails in the middle of the sweep.
            ("launch", self.SMALL, {"FAKE_FAIL_READ_AT": "3"}, None, self.ACQUIRE + self.RELEASE),
            # The same in the legacy section, which holds its own allocation at that time.
            ("legacy launch", ("--max-span", "64M", "--loads", "65536"), {"FAKE_FAIL_READ_AT": "1"}, None,
             self.ACQUIRE[:3] + [f"mem_alloc {64 * MIB} 0"] + self.RELEASE),
            # The CSV cannot be written.
            ("csv", self.SMALL + ("--csv", "/dev/full"), {}, None, self.ACQUIRE + self.RELEASE),
            # Partial initialisation: the module does not load, so only the context is held.
            ("module load", self.SMALL, {"FAKE_FAIL_MODULE_LOAD": "1"}, None,
             ["ctx_create 0 0", "module_load 0 218", "ctx_destroy 0 0"]),
        )
        for name, args, env, _unused, expected in cases:
            with self.subTest(name):
                done, trace = self.traced(*args, env=env)
                self.assertEqual(done.returncode, 1)
                self.assertNotIn("complete=", done.stdout)
                self.assertEqual(trace, expected)

    def test_a_failing_release_is_tried_once_and_the_rest_still_run(self):
        failed = ["mem_free 0 1", "mem_free 0 1", "module_unload 0 1", "ctx_destroy 0 0"]
        # Releases fail on the fatal path: each is tried once, none is repeated.
        done, trace = self.traced(*self.SMALL, env={"FAKE_FAIL_READ_AT": "3", "FAKE_FAIL_FREE": "1"})
        self.assertEqual(done.returncode, 1)
        self.assertEqual(trace, self.ACQUIRE + failed)
        # The first release of the normal teardown fails: it is not tried again, the others are.
        done, trace = self.traced(*self.SMALL, env={"FAKE_FAIL_FREE": "1"})
        self.assertEqual(done.returncode, 1)
        self.assertNotIn("complete=", done.stdout)
        self.assertEqual(trace, self.ACQUIRE + failed)
        # The last release fails: nothing is left to release, and it is not tried again.
        done, trace = self.traced(*self.SMALL, env={"FAKE_FAIL_DESTROY": "1"})
        self.assertEqual(done.returncode, 1)
        self.assertEqual(trace, self.ACQUIRE + self.RELEASE[:3] + ["ctx_destroy 0 1"])

    def test_csv_write_failure_is_an_error(self):
        args = ("--max-span", "1M", "--loads", "65536", "--no-legacy")
        done = self.run_tool(*args, "--csv", "/dev/full")
        self.assertEqual(done.returncode, 1)
        self.assertIn("cannot write the CSV output", done.stderr)
        with open("/dev/full", "w") as full:
            done = self.run_tool(*args, stdout=full)
        self.assertEqual(done.returncode, 1)
        self.assertIn("cannot write the CSV output", done.stderr)
        # A file that takes the writes still gives exit 0 and the whole CSV.
        path = self.dir / "written.csv"
        done = self.run_tool(*args, "--csv", str(path))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.parse(path.read_text())[0]["complete"], "1")

    def test_even_repetition_count_takes_the_mean_of_the_two_middle_samples(self):
        # Virtual clock: each launch takes longer than the one before, so the two samples differ.
        # Warm-up 60 ms gives 4 launches; they take 840 ms in repetition 0 and 1,800 ms in 1.
        done = self.run_tool("--min-span", "1M", "--max-span", "1M", "--min-stride", "256", "--max-stride", "256",
                             "--reps", "2", "--no-legacy", env={"FAKE_VIRTUAL_MS_STEP": "60"})
        self.assertEqual(done.returncode, 0, done.stderr)
        _, rows = self.parse(done.stdout)
        self.assertEqual([row["launches"] for row in rows], ["4", "4"])
        rates = sorted(float(row["mreads_per_s"]) for row in rows)
        self.assertAlmostEqual(rates[0], 1048576 / 0.45 / 1e6, places=3)
        self.assertAlmostEqual(rates[1], 1048576 / 0.21 / 1e6, places=3)
        shown = float(re.search(r"^\s*1MiB\s+([0-9.]+)\s*$", done.stderr, re.M).group(1))
        self.assertAlmostEqual(shown, (rates[0] + rates[1]) / 2, delta=0.051)
        self.assertGreater(abs(shown - rates[1]), 0.2)

    def test_allocation_fallback_without_a_valid_pair_is_an_error(self):
        # Stride 2 MiB and 16 slots need a span of 32 MiB; only 16 MiB can be allocated.
        args = ("--max-span", "64M", "--min-stride", "2M", "--loads", "65536", "--no-legacy")
        trace = self.dir / "fallback.trace"
        trace.unlink(missing_ok=True)
        done = self.run_tool(*args, env={"FAKE_FREE_BYTES": str(20 * MIB), "FAKE_TRACE": str(trace)})
        self.assertEqual(done.returncode, 1)
        self.assertIn("no device allocation fits", done.stderr)
        self.assertNotIn("sweep,", done.stdout)
        self.assertEqual(self.parse(done.stdout)[0]["complete"], "0")
        self.assertTrue(done.stdout.splitlines()[-1].startswith("# complete=0 "))
        # The error path releases what the run acquired, in the normal order: the 64 and 32 MiB
        # allocations failed, the 16 MiB one was not tried (no pair fits it), and the output
        # buffer, the module and the context were released, each with status 0.
        self.assertEqual(trace.read_text().splitlines(), [
            "ctx_create 0 0", "module_load 0 0", "mem_alloc 32768 0",
            f"mem_alloc {64 * MIB} 2", f"mem_alloc {32 * MIB} 2",
            "mem_free 0 0", "module_unload 0 0", "ctx_destroy 0 0"])
        # The fallback still works when a pair remains: 32 MiB fits.
        done = self.run_tool(*args, env={"FAKE_FREE_BYTES": str(40 * MIB)})
        self.assertEqual(done.returncode, 0, done.stderr)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["complete"], "1")
        self.assertEqual({int(row["span_bytes"]) for row in rows}, {32 * MIB})

    def test_deadline_passed_during_setup_starts_no_measurement(self):
        log = self.dir / "deadline-setup.log"
        log.unlink(missing_ok=True)
        done = self.run_tool("--max-span", "64M", "--loads", "65536", "--max-seconds", "1e-9",
                             env={"FAKE_LOG": str(log), "FAKE_VIRTUAL_MS_STEP": "60"})
        self.assertEqual(done.returncode, 3)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["complete"], "0")
        self.assertEqual(rows, [])
        self.assertNotIn("allocation", done.stdout)          # neither legacy nor sweep memory was allocated
        self.assertFalse(log.exists())                        # no read kernel was launched

    def test_deadline_is_checked_before_each_repetition(self):
        # Virtual clock, so the timeline is exact and does not depend on scheduling.
        # Sweep: warm-up 60 ms, so 4 launches; repetition 0 runs from 0.06 s to 0.90 s.
        # Legacy: warm-up 1 ms, 64 launches; repetition 0 runs from 0.001 s to 2.145 s.
        # Either way repetition 0 starts before the 0.5 s deadline and ends after it.
        args = ("--min-span", "1M", "--max-span", "1M", "--min-stride", "256", "--max-stride", "256",
                "--max-seconds", "0.5")
        for section in ("sweep", "legacy"):
            with self.subTest(section=section):
                extra = ("--no-legacy",) if section == "sweep" else ("--max-span", "64M", "--max-stride", "256")
                done = self.run_tool(*args, *extra, "--reps", "3",
                                     env={"FAKE_VIRTUAL_MS_STEP": "60" if section == "sweep" else "1"})
                self.assertEqual(done.returncode, 3)
                header, rows = self.parse(done.stdout)
                self.assertEqual(header["complete"], "0")
                self.assertEqual([(row["section"], row["rep"]) for row in rows], [(section, "0")])
                self.assertEqual(rows[0]["launches"], "4" if section == "sweep" else "64")

    def test_run_that_ends_past_the_deadline_is_not_complete(self):
        # One pair, one repetition: nothing is left to skip, but the run crossed the deadline.
        done = self.run_tool("--min-span", "1M", "--max-span", "1M", "--min-stride", "256", "--max-stride", "256",
                             "--reps", "1", "--no-legacy", "--max-seconds", "0.5", env={"FAKE_VIRTUAL_MS_STEP": "60"})
        self.assertEqual(done.returncode, 3)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["complete"], "0")
        self.assertEqual(len(rows), 1)
        self.assertIn("stopped by --max-seconds", done.stderr)

    def test_time_budget_stops_cleanly_with_valid_rows(self):
        # Virtual clock: the first pair takes 60 + 840 + 1,800 + 2,760 ms, which passes the 5 s
        # deadline, so the second pair is not started.
        done = self.run_tool("--max-span", "64M", "--loads", "1048576", "--no-legacy", "--max-seconds", "5",
                             env={"FAKE_VIRTUAL_MS_STEP": "60"})
        self.assertEqual(done.returncode, 3)
        header, rows = self.parse(done.stdout)
        self.assertEqual(header["complete"], "0")
        self.assertIn("stopped by --max-seconds", done.stderr)
        self.assertEqual([(row["section"], row["span_bytes"], row["stride_bytes"], row["rep"]) for row in rows],
                         [("sweep", "1048576", "256", str(rep)) for rep in range(3)])


if __name__ == "__main__":
    unittest.main()
