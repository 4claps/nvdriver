"""Run the transfer benchmark against a CPU library with the CUDA ABI."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import ctypes
import io
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from cuda_transfer_bench import bench_pcie_and_d2d, drained_scope
from ioctl_capture.cuda_basic import main as capture_cuda_basic
from perf_bench import parse_llama_bench


class Transfers(unittest.TestCase):
    def test_failure_before_submission_frees_allocations_without_draining(self):
        synchronize = Mock(return_value=17)
        free = Mock()
        cuda = SimpleNamespace(cuCtxSynchronize=synchronize)
        with self.assertRaisesRegex(RuntimeError, "allocation failed"), ExitStack() as source:
            source.callback(free)
            with drained_scope(cuda, source):
                raise RuntimeError("allocation failed")
        synchronize.assert_not_called()
        free.assert_called_once_with()

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        library = Path(temp.name) / "fake_cuda.so"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        str(Path(__file__).with_name("fake_cuda.c")), "-o", str(library)], check=True)
        cls.cuda = ctypes.CDLL(str(library))

    def setUp(self):
        self.cuda.fake_reset(0)
        self.addCleanup(self.cuda.fake_reset, 0)
        call = patch("cuda_transfer_bench.C.CDLL", return_value=self.cuda)
        self.addCleanup(call.stop)
        call.start()

    def check_released(self):
        self.assertEqual([self.cuda.fake_count(i) for i in range(4)], [0, 0, 0, 0])

    def bench(self, fault=0, queued=False):
        self.cuda.fake_reset(fault)
        return bench_pcie_and_d2d(include_queued=queued, d2d_bytes=4096, pcie_bytes=2048)

    def test_default_metrics_and_queued_copies(self):
        default = self.bench()
        self.assertEqual(set(default), {"hbm_d2d_gbps", "pcie_h2d_gbps", "pcie_d2h_gbps"})
        self.assertEqual(self.cuda.fake_count(4), 0)
        self.check_released()
        queued = self.bench(queued=True)
        self.assertEqual(set(queued) - set(default), {"pcie_h2d_queued_gbps", "pcie_d2h_queued_gbps"})
        self.assertEqual([self.cuda.fake_count(i) for i in (4, 5)], [12, 12])
        self.assertEqual(self.cuda.fake_count(6), 1)  # Device allocations when host pinning starts.
        self.check_released()

    def test_allocation_and_queued_submission_failures_release_owned_buffers(self):
        cases = ((1, "cuMemAlloc_v2"), (2, "cuMemAllocHost_v2"), (4, "cuMemcpyHtoDAsync_v2"))
        for fault, operation in cases:
            with self.subTest(fault=fault):
                with self.assertRaisesRegex(RuntimeError, operation):
                    self.bench(fault=fault, queued=True)
                self.check_released()

    def test_rejects_wrong_transfer_result_even_if_cuda_returns_success(self):
        with self.assertRaisesRegex(RuntimeError, "incorrect device data"):
            self.bench(fault=3)
        self.check_released()

    def test_final_bytes_reject_timed_noops_and_interior_corruption(self):
        cases = (
            (13, False, "D2D"), (14, False, "H2D"), (15, False, "D2H"),
            (16, False, "D2D"), (17, False, "H2D"), (18, False, "D2H"),
            (19, True, "H2D"), (20, True, "D2H"), (21, False, "D2D"),
        )
        for fault, queued, label in cases:
            with self.subTest(fault=fault), patch("cuda_transfer_bench.VERIFY_BLOCK_BYTES", 512):
                with self.assertRaisesRegex(RuntimeError, label + ".*incorrect"):
                    self.bench(fault=fault, queued=queued)
                self.check_released()

    def test_small_equal_and_nondividing_validation_blocks(self):
        for size, pcie in ((4, 4), (12, 8), (4096, 4096), (4096, 2048)):
            with self.subTest(size=size, pcie=pcie), patch("cuda_transfer_bench.VERIFY_BLOCK_BYTES", 13):
                self.cuda.fake_reset(0)
                report = bench_pcie_and_d2d(include_queued=True, d2d_bytes=size, pcie_bytes=pcie)
                self.assertEqual(len(report), 5)
                self.check_released()

    def test_failed_context_drain_preserves_buffers_used_by_pending_copies(self):
        with self.assertRaisesRegex(RuntimeError, "cuCtxSynchronize"):
            self.bench(fault=5, queued=True)
        self.assertEqual([self.cuda.fake_count(i) for i in range(3)], [1, 1, 1])
        self.assertGreater(self.cuda.fake_count(3), 0)
        self.assertEqual(self.cuda.fake_count(7), 0)  # Attempts to release memory while copies are pending.

    def test_completed_host_copies_release_buffers_without_another_context_drain(self):
        self.assertIn("pcie_d2h_gbps", self.bench(fault=9))
        self.check_released()

    def test_failed_queued_reset_retains_only_the_device_buffer(self):
        with self.assertRaisesRegex(RuntimeError, "cuCtxSynchronize"):
            self.bench(fault=10, queued=True)
        self.assertEqual([self.cuda.fake_count(i) for i in range(4)], [1, 0, 0, 0])
        self.assertEqual(self.cuda.fake_count(7), 0)

    def test_failed_d2d_fill_retains_only_the_buffer_being_filled(self):
        for fault in (11, 12, 22):
            with self.subTest(fault=fault), self.assertRaisesRegex(RuntimeError, "cuCtxSynchronize"):
                self.bench(fault=fault)
            self.assertEqual([self.cuda.fake_count(i) for i in range(4)], [1, 0, 0, 0])
            self.assertEqual(self.cuda.fake_count(7), 0)

    def test_capture_keeps_the_successful_api_sequence(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(capture_cuda_basic(), 0)
        self.assertEqual(out.getvalue().splitlines(), [
            "cuInit: 0", "cuDeviceGet: 0", "cuCtxCreate_v2: 0", "cuMemAlloc_v2: 0",
            "cuMemcpyHtoD_v2: 0", "cuMemcpyDtoH_v2: 0", "cuCtxSynchronize: 0",
            "roundtrip_match True", "cuMemFree_v2: 0", "cuCtxDestroy_v2: 0",
        ])
        self.check_released()
        self.assertEqual(self.cuda.fake_count(8), 0)

    def test_capture_fails_on_bad_bytes_allocation_or_context_destroy(self):
        cases = (
            (6, "different bytes", "cuCtxDestroy_v2: 0", 0),
            (7, "cuCtxDestroy_v2 failed", "cuMemFree_v2: 0", 1),
            (8, "cuMemAlloc_v2 failed", "cuCtxDestroy_v2: 0", 0),
        )
        for fault, cause, cleanup, live_context in cases:
            with self.subTest(fault=fault):
                self.cuda.fake_reset(fault)
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    self.assertEqual(capture_cuda_basic(), 1)
                self.assertIn(cause, err.getvalue())
                self.assertIn(cleanup, out.getvalue())
                self.check_released()
                self.assertEqual(self.cuda.fake_count(8), live_context)


class LlamaBenchResults(unittest.TestCase):
    def test_requires_both_exact_workloads_and_positive_finite_rates(self):
        prompt = {"n_prompt": 512, "n_gen": 0, "avg_ts": 4.53}
        generate = {"n_prompt": 0, "n_gen": 128, "avg_ts": 7.18}
        self.assertEqual(parse_llama_bench([prompt, generate]), {
            "llama_pp512_tps": 4.53, "llama_tg128_tps": 7.18,
        })
        for rows in ([], [prompt], [prompt, generate, generate], [dict(prompt, n_prompt=256), generate],
                     [prompt, dict(generate, avg_ts=0)], [prompt, dict(generate, avg_ts=float("nan"))]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                parse_llama_bench(rows)


class NativeTraining(unittest.TestCase):
    def test_scatter_probe_accepts_versioned_cuda_13_runtime(self):
        driver = Mock()
        driver.cuInit.return_value = 37
        libraries = {"libcuda.so.1": driver, "libcublas.so.13": Mock()}
        def load(name):
            if name in libraries:
                return libraries[name]
            raise OSError(name)
        probe = runpy.run_path(str(ROOT / "tools/vm/vram_scatter_probe.py"))
        with patch("ctypes.CDLL", side_effect=load), self.assertRaisesRegex(RuntimeError, "cuInit.*37"):
            probe["main"]()

    def test_parity_probes_find_runtime_only_math_libraries(self):
        fixture = Path(__file__).with_name("parity_math_loader.c")
        with tempfile.TemporaryDirectory() as directory:
            for probe in ("cuda_ddp_training_parity", "cuda_ml_training_parity", "cuda_large_vram_parity"):
                executable = Path(directory) / probe
                subprocess.run(["cc", "-O2", str(ROOT / "tools" / (probe + ".c")), str(fixture),
                                "-Wl,--wrap=dlopen,--wrap=dlsym", "-ldl", "-lm", "-o", str(executable)], check=True)
                for toolkit in (11, 12, 13):
                    names = ["libcuda.so.1", f"libcublas.so.{toolkit}"]
                    if probe == "cuda_large_vram_parity":
                        names.append(f"libcufft.so.{toolkit - 1}")
                    else:
                        names += ["libnvrtc.so.11.2" if toolkit == 11 else f"libnvrtc.so.{toolkit}", "libcurand.so.10"]
                    with self.subTest(probe=probe, toolkit=toolkit):
                        result = subprocess.run([str(executable)], env={"FIXTURE_LIBS": ":" + ":".join(names) + ":"},
                                                text=True, capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(set(result.stdout.splitlines()), set(names))

    def test_each_training_step_launches_into_a_distinct_loss_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "loss-slots"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror",
                            str(Path(__file__).with_name("ddp_loss_slots.c")), "-ldl", "-lm",
                            "-o", str(executable)], check=True, timeout=30)
            subprocess.run([str(executable)], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
