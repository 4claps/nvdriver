import ctypes
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import gddr5x_vram_gate as gate


def _set_ref(ref, value):
    target = getattr(ref, "_obj", ref)
    target.value = value


class FakeCuda:
    def __init__(self, corrupt_d2h=False):
        self.next_ptr = 0x10000000
        self.mem = {}
        self.next_ctx = 1
        self.d2d_calls = []
        self.sync_calls = 0
        self.corrupt_d2h = corrupt_d2h

    def cuInit(self, flags):
        return 0

    def cuDeviceGet(self, ref, index):
        _set_ref(ref, index)
        return 0

    def cuDeviceGetName(self, buf, length, dev):
        buf.value = b"NVIDIA GeForce GTX 1080"
        return 0

    def cuDeviceTotalMem_v2(self, ref, dev):
        _set_ref(ref, 8192 * 1024 * 1024)
        return 0

    def cuDeviceGetPCIBusId(self, buf, length, dev):
        buf.value = b"0000:01:00.0"
        return 0

    def cuCtxCreate_v2(self, ref, flags, dev):
        ctx = self.next_ctx
        self.next_ctx += 1
        _set_ref(ref, ctx)
        return 0

    def cuCtxDestroy_v2(self, ctx):
        return 0

    def cuMemAlloc_v2(self, ref, size):
        ptr = self.next_ptr
        self.next_ptr += ((size + 0xFFFFF) // 0x100000) * 0x100000
        self.mem[ptr] = bytearray(size)
        _set_ref(ref, ptr)
        return 0

    def cuMemFree_v2(self, ptr):
        self.mem.pop(ptr, None)
        return 0

    def cuMemcpyHtoD_v2(self, dst, src_addr, nbytes):
        self.mem[dst][:] = ctypes.string_at(src_addr, nbytes)
        return 0

    def cuMemcpyDtoH_v2(self, dst_addr, src, nbytes):
        data = bytearray(self.mem[src])
        if self.corrupt_d2h:
            data[0] ^= 0x01
            self.corrupt_d2h = False
        buf = (ctypes.c_ubyte * nbytes).from_buffer(data)
        ctypes.memmove(dst_addr, ctypes.addressof(buf), nbytes)
        return 0

    def cuMemcpyDtoD_v2(self, dst, src, nbytes):
        self.d2d_calls.append((dst, src, nbytes))
        if dst in self.mem and src in self.mem:
            self.mem[dst][:] = self.mem[src]
        return 0

    def cuCtxSynchronize(self):
        self.sync_calls += 1
        return 0


class FakePinnedCuda(FakeCuda):
    def __init__(self, corrupt_d2h=False, host_alloc_rc=0):
        super().__init__(corrupt_d2h=corrupt_d2h)
        self.host_alloc_rc = host_alloc_rc
        self.host_alloc_calls = 0
        self.host_free_calls = 0
        self.host_mem = {}

    def cuMemHostAlloc(self, ref, size, flags):
        self.host_alloc_calls += 1
        if self.host_alloc_rc != 0:
            return self.host_alloc_rc
        backing = (ctypes.c_ubyte * size)()
        addr = ctypes.addressof(backing)
        self.host_mem[addr] = backing
        _set_ref(ref, addr)
        return 0

    def cuMemFreeHost(self, ptr):
        self.host_free_calls += 1
        self.host_mem.pop(int(ptr), None)
        return 0


class PatternTests(unittest.TestCase):
    def test_fixed_patterns(self):
        for pattern, expected in [
            ("zero", b"\x00" * 16),
            ("ones", b"\xff" * 16),
            ("aa55", b"\xaa\x55" * 8),
            ("55aa", b"\x55\xaa" * 8),
        ]:
            buf = bytearray(16)
            gate.fill_pattern(buf, pattern, 5, 7)
            self.assertEqual(bytes(buf), expected)

    def test_odd_length_does_not_resize(self):
        buf = bytearray(5)
        gate.fill_pattern(buf, "aa55", 0, 0)
        self.assertEqual(len(buf), 5)
        self.assertEqual(bytes(buf), b"\xaa\x55\xaa\x55\xaa")

    def test_addr_xor_matches_formula_and_parameters(self):
        size = 4096 + 24
        buf = bytearray(size)
        gate.fill_pattern(buf, "addr_xor", 3, 2)
        self.assertEqual(len(buf), size)
        seed = ((2 & 0xFFFF) << 48) | ((3 & 0xFFFF) << 32) | 0x9E3779B9
        words = struct.unpack_from("<QQ", buf, 0)
        for i, word in enumerate(words):
            self.assertEqual(word, (seed ^ (i * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF)
        page1 = struct.unpack_from("<Q", buf, 4096)[0]
        tag = 0x94D049BB133111EB
        expected = ((seed ^ (0 * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF) ^ tag
        self.assertEqual(page1, expected)

        other_chunk = bytearray(size)
        other_pass = bytearray(size)
        gate.fill_pattern(other_chunk, "addr_xor", 4, 2)
        gate.fill_pattern(other_pass, "addr_xor", 3, 3)
        self.assertNotEqual(buf, other_chunk)
        self.assertNotEqual(buf, other_pass)

    def test_unsupported_pattern(self):
        with self.assertRaises(ValueError):
            gate.fill_pattern(bytearray(8), "bogus", 0, 0)

    def test_verify_none_and_first_mismatch(self):
        expected = bytearray(131080)
        observed = bytearray(131080)
        gate.fill_pattern(expected, "aa55", 1, 1)
        observed[:] = expected
        self.assertIsNone(
            gate.verify_pattern(memoryview(observed), memoryview(expected), 1, 1, "aa55")
        )
        observed[70000] ^= 0x10
        observed[100] ^= 0x01
        mismatch = gate.verify_pattern(
            memoryview(observed), memoryview(expected), 4, 2, "aa55"
        )
        self.assertEqual(
            mismatch,
            {
                "chunk": 4,
                "pass": 2,
                "pattern": "aa55",
                "byte_offset": 100,
                "expected_hex": "0xaa",
                "observed_hex": "0xab",
                "xor_hex": "0x01",
            },
        )

    def test_verify_last_block_mismatch(self):
        expected = bytearray(70000)
        observed = bytearray(70000)
        gate.fill_pattern(expected, "addr_xor", 0, 0)
        observed[:] = expected
        observed[-1] ^= 0x80
        mismatch = gate.verify_pattern(memoryview(observed), memoryview(expected), 0, 0, "addr_xor")
        self.assertIsNotNone(mismatch)
        self.assertEqual(mismatch["byte_offset"], 69999)
        self.assertEqual(mismatch["xor_hex"], "0x80")

    def test_verify_readonly_buffers_match_and_mismatch(self):
        raw_exp = bytes([0xAA, 0x55] * 4096)
        raw_obs_bad = raw_exp[:5001] + b"\xaa" + raw_exp[5002:]
        self.assertIsNone(
            gate.verify_pattern(memoryview(raw_exp), memoryview(raw_exp), 0, 0, "aa55")
        )
        mismatch = gate.verify_pattern(
            memoryview(raw_obs_bad), memoryview(raw_exp), 1, 2, "aa55"
        )
        self.assertIsNotNone(mismatch)
        self.assertEqual(mismatch["byte_offset"], 5001)
        self.assertEqual(mismatch["expected_hex"], "0x55")
        self.assertEqual(mismatch["observed_hex"], "0xaa")

    def test_retarget_addr_xor_matches_fill_on_bytearray_and_ctypes(self):
        for size in (4096 + 13, 19, 5):
            for c0, p0, c1, p1 in ((0, 0, 27, 2), (27, 2, 0, 1), (0x1234, 0x5678, 0x9ABC, 0xDEF0)):
                expected = bytearray(size)
                gate.fill_pattern(expected, "addr_xor", c1, p1)

                ba = bytearray(size)
                gate.fill_pattern(ba, "addr_xor", c0, p0)
                gate._retarget_addr_xor(ba, c0, p0, c1, p1)
                self.assertEqual(ba, expected)

                arr = (ctypes.c_ubyte * size)()
                gate.fill_pattern(arr, "addr_xor", c0, p0)
                gate._retarget_addr_xor(arr, c0, p0, c1, p1)
                self.assertEqual(bytes(arr), bytes(expected))

    def test_verify_non_byte_memoryview_compares_full_buffer(self):
        expected = bytearray(64)
        observed = bytearray(64)
        gate.fill_pattern(expected, "addr_xor", 0, 0)
        observed[:] = expected
        self.assertIsNone(
            gate.verify_pattern(
                memoryview(observed).cast("Q"),
                memoryview(expected).cast("Q"),
                0,
                0,
                "addr_xor",
            )
        )
        observed[63] ^= 0x40
        mismatch = gate.verify_pattern(
            memoryview(observed).cast("Q"),
            memoryview(expected).cast("Q"),
            2,
            1,
            "addr_xor",
        )
        self.assertIsNotNone(mismatch)
        self.assertEqual(mismatch["byte_offset"], 63)
        self.assertEqual(mismatch["xor_hex"], "0x40")


class HwmonTests(unittest.TestCase):
    def test_snapshot_reads_sensors_without_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            hw = Path(tmp) / "hwmon0"
            hw.mkdir()
            (hw / "name").write_text("nvdriver\n", encoding="ascii")
            (hw / "temp1_input").write_text("33000\n", encoding="ascii")
            (hw / "power1_average").write_text("50000000\n", encoding="ascii")
            (hw / "in0_input").write_text("825\n", encoding="ascii")
            (hw / "gpc_clock_mhz").write_text("1607\n", encoding="ascii")
            (hw / "mem_clock_mhz").write_text("5005\n", encoding="ascii")
            (hw / "gpu_util_pct").write_text("42\n", encoding="ascii")
            (hw / "mem_util_pct").write_text("17\n", encoding="ascii")
            (hw / "pstate").write_text("P0\n", encoding="ascii")
            old = gate.HWMON_DIR
            gate.HWMON_DIR = tmp
            try:
                snap = gate.read_hwmon_snapshot("0000:01:00.0")
            finally:
                gate.HWMON_DIR = old
            self.assertEqual(
                snap,
                {
                    "temp1_input": 33000,
                    "power1_average": 50000000,
                    "in0_input": 825,
                    "gpc_clock_mhz": 1607,
                    "mem_clock_mhz": 5005,
                    "gpu_util_pct": 42,
                    "mem_util_pct": 17,
                    "pstate": "P0",
                },
            )
            self.assertNotIn("/", json.dumps(snap))
            self.assertNotIn("GPU-", json.dumps(snap))

    def test_explicit_hwmon_dir_without_temp1_or_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            hw = Path(tmp) / "custom_hwmon"
            hw.mkdir()
            (hw / "gpc_clock_mhz").write_text("1733\n", encoding="ascii")
            snap = gate._read_hwmon_snapshot("0000:01:00.0", str(hw))
            self.assertEqual(snap, {"gpc_clock_mhz": 1733})

    def test_pci_bus_id_case_insensitive_part_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev0 = root / "pci" / "0000:0a:00.0" / "hwmon" / "hwmon0"
            dev1 = root / "pci" / "0000:0a:00.00" / "hwmon" / "hwmon1"
            dev0.mkdir(parents=True)
            dev1.mkdir(parents=True)
            (dev0 / "name").write_text("nvdriver\n", encoding="ascii")
            (dev0 / "temp1_input").write_text("41000\n", encoding="ascii")
            (dev1 / "name").write_text("nvdriver\n", encoding="ascii")
            (dev1 / "temp1_input").write_text("99000\n", encoding="ascii")

            sys_class = root / "class"
            sys_class.mkdir()
            os.symlink(dev0, sys_class / "hwmon0")
            os.symlink(dev1, sys_class / "hwmon1")

            real_path = gate.Path

            def fake_path(value):
                if str(value) == "/sys/class/hwmon":
                    return sys_class
                return real_path(value)

            with mock.patch.object(gate, "Path", side_effect=fake_path):
                snap = gate._read_hwmon_snapshot("0000:0A:00.0", "auto")
            self.assertEqual(snap, {"temp1_input": 41000})

    def test_ambiguous_name_only_hwmon_does_not_mix_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw0 = root / "hwmon0"
            hw1 = root / "hwmon1"
            hw0.mkdir()
            hw1.mkdir()
            (hw0 / "name").write_text("nvdriver\n", encoding="ascii")
            (hw0 / "temp1_input").write_text("37000\n", encoding="ascii")
            (hw1 / "name").write_text("nvdriver\n", encoding="ascii")
            (hw1 / "power1_average").write_text("65000000\n", encoding="ascii")

            real_path = gate.Path

            def fake_path(value):
                if str(value) == "/sys/class/hwmon":
                    return root
                return real_path(value)

            with mock.patch.object(gate, "Path", side_effect=fake_path):
                snap = gate._read_hwmon_snapshot("0000:01:00.0", "auto")
            self.assertEqual(snap, {})


class D2DTests(unittest.TestCase):
    def test_measure_d2d_gbps_median_and_p10(self):
        cu = FakeCuda()
        times = iter([0.0, 1.0, 1.0, 3.0, 3.0, 6.0, 6.0, 10.0, 10.0, 15.0])
        with mock.patch.object(gate.time, "perf_counter", side_effect=lambda: next(times)):
            median, p10 = gate.measure_d2d_gbps(cu, 0x1000, 0x2000, 1_000_000_000, 5)
        self.assertTrue(math.isclose(median, 2.0 / 3.0, rel_tol=1e-9))
        self.assertTrue(math.isclose(p10, 0.44, rel_tol=1e-9))
        self.assertEqual(len(cu.d2d_calls), 5)
        self.assertEqual(cu.d2d_calls[0], (0x2000, 0x1000, 1_000_000_000))
        self.assertEqual(cu.sync_calls, 5)

    def test_measure_d2d_rejects_bad_arguments(self):
        cu = FakeCuda()
        with self.assertRaises(ValueError):
            gate.measure_d2d_gbps(cu, 1, 2, 0, 1)
        with self.assertRaises(ValueError):
            gate.measure_d2d_gbps(cu, 1, 2, 8, 0)


class GateTests(unittest.TestCase):
    def _args(self, hwmon_dir, **overrides):
        values = dict(
            device=0,
            size_mib=2,
            chunk_mib=1,
            passes=1,
            patterns="zero,addr_xor",
            d2d_iters=2,
            hwmon_dir=hwmon_dir,
            json_out=None,
            check_multi_ctx=False,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_run_gate_schema_and_clean_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = gate.run_gate(FakeCuda(), self._args(tmp))
        expected_keys = {
            "passed",
            "device_name",
            "pci_bus_id",
            "total_vram_mib",
            "tested_mib",
            "chunk_mib",
            "passes",
            "patterns",
            "alloc_ms",
            "h2d_gbps",
            "d2h_gbps",
            "d2d_gbps_median",
            "d2d_gbps_p10",
            "d2d_payload_gbps_median",
            "d2d_bandwidth_convention",
            "d2d_chunks_covered",
            "bit_flips_detected",
            "first_mismatch",
            "hwmon_before",
            "hwmon_after",
        }
        self.assertEqual(set(summary), expected_keys)
        self.assertIs(summary["passed"], True)
        self.assertEqual(summary["device_name"], "NVIDIA GeForce GTX 1080")
        self.assertEqual(summary["pci_bus_id"], "0000:01:00.0")
        self.assertEqual(summary["total_vram_mib"], 8192)
        self.assertEqual(summary["tested_mib"], 2)
        self.assertEqual(summary["patterns"], ["zero", "addr_xor"])
        self.assertEqual(summary["d2d_bandwidth_convention"], "2x_read_plus_write_decimal_gbps")
        self.assertEqual(summary["d2d_chunks_covered"], 2)
        self.assertTrue(
            math.isclose(summary["d2d_payload_gbps_median"], summary["d2d_gbps_median"] / 2.0, rel_tol=1e-9)
        )
        self.assertEqual(summary["bit_flips_detected"], 0)
        self.assertIsNone(summary["first_mismatch"])
        self.assertIsInstance(summary["alloc_ms"], float)
        self.assertIsInstance(summary["h2d_gbps"], float)
        self.assertIsInstance(summary["d2h_gbps"], float)
        self.assertIsInstance(summary["d2d_gbps_median"], float)
        self.assertIsInstance(summary["d2d_gbps_p10"], float)
        json.dumps(summary)

    def test_run_gate_covers_all_chunks_d2d_and_multi_ctx(self):
        cu = FakePinnedCuda()
        with tempfile.TemporaryDirectory() as tmp:
            summary = gate.run_gate(
                cu,
                self._args(
                    tmp,
                    size_mib=4,
                    chunk_mib=1,
                    passes=2,
                    patterns="zero,addr_xor",
                    d2d_iters=2,
                    check_multi_ctx=True,
                ),
            )
        self.assertIs(summary["passed"], True)
        self.assertEqual(summary["d2d_chunks_covered"], 4)
        self.assertEqual(len(cu.d2d_calls), 8)  # 2 pairs * 2 iters * 2 passes
        self.assertEqual(cu.host_alloc_calls, 2)
        self.assertEqual(cu.host_free_calls, 2)
        self.assertEqual(cu.host_mem, {})
        self.assertEqual(cu.next_ctx, 4)  # 1 main ctx + 2 multi-ctx checks

    def test_run_gate_addr_xor_only_d2d_restores_dst_and_pinned_fallback(self):
        cu = FakePinnedCuda(host_alloc_rc=2)
        with tempfile.TemporaryDirectory() as tmp:
            summary = gate.run_gate(
                cu,
                self._args(
                    tmp,
                    size_mib=3,
                    chunk_mib=1,
                    passes=1,
                    patterns="addr_xor",
                    d2d_iters=1,
                ),
            )
        self.assertIs(summary["passed"], True)
        self.assertEqual(summary["bit_flips_detected"], 0)
        self.assertEqual(summary["d2d_chunks_covered"], 3)
        self.assertEqual(cu.host_alloc_calls, 2)
        self.assertEqual(cu.host_free_calls, 0)

    def test_run_gate_detects_bit_flip(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = gate.run_gate(FakeCuda(corrupt_d2h=True), self._args(tmp, patterns="zero"))
        self.assertIs(summary["passed"], False)
        self.assertEqual(summary["bit_flips_detected"], 1)
        self.assertIsNotNone(summary["first_mismatch"])
        self.assertEqual(summary["first_mismatch"]["chunk"], 0)
        self.assertEqual(summary["first_mismatch"]["byte_offset"], 0)
        self.assertEqual(summary["first_mismatch"]["xor_hex"], "0x01")

    def test_run_gate_rejects_invalid_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(gate.GateError):
                gate.run_gate(FakeCuda(), self._args(tmp, size_mib=1, chunk_mib=2))
            with self.assertRaises(gate.GateError):
                gate.run_gate(FakeCuda(), self._args(tmp, patterns="zero,bogus"))

    def test_check_multi_context_does_not_mask_original_error(self):
        class FailingCleanupCuda(FakeCuda):
            def __init__(self):
                super().__init__()
                self.free_calls = 0
                self.destroy_calls = 0

            def cuMemcpyDtoH_v2(self, dst_addr, src, nbytes):
                return 700

            def cuMemFree_v2(self, ptr):
                self.free_calls += 1
                return 999

            def cuCtxDestroy_v2(self, ctx):
                self.destroy_calls += 1
                return 999

        cu = FailingCleanupCuda()
        with self.assertRaisesRegex(gate.GateError, "cuMemcpyDtoH_v2"):
            gate._check_multi_context(cu, 0)
        self.assertEqual(cu.free_calls, 1)
        self.assertEqual(cu.destroy_calls, 1)

    def test_run_gate_detects_noop_d2d_on_fixed_pattern(self):
        class NoopD2DCuda(FakeCuda):
            def cuMemcpyDtoD_v2(self, dst, src, nbytes):
                self.d2d_calls.append((dst, src, nbytes))
                return 0

        for patterns in ("zero", "zero,addr_xor"):
            with tempfile.TemporaryDirectory() as tmp:
                summary = gate.run_gate(
                    NoopD2DCuda(),
                    self._args(tmp, size_mib=2, chunk_mib=1, passes=1, patterns=patterns, d2d_iters=1),
                )
            self.assertIs(summary["passed"], False)
            self.assertGreaterEqual(summary["bit_flips_detected"], 1)
            self.assertEqual(summary["first_mismatch"]["chunk"], 1)

    def test_run_gate_detects_corrupt_d2d_on_addr_xor_only(self):
        class CorruptD2DCuda(FakeCuda):
            def cuMemcpyDtoD_v2(self, dst, src, nbytes):
                super().cuMemcpyDtoD_v2(dst, src, nbytes)
                self.mem[dst][0] ^= 0x80
                return 0

        for size_mib in (2, 3):
            with tempfile.TemporaryDirectory() as tmp:
                summary = gate.run_gate(
                    CorruptD2DCuda(),
                    self._args(
                        tmp,
                        size_mib=size_mib,
                        chunk_mib=1,
                        passes=1,
                        patterns="addr_xor",
                        d2d_iters=1,
                    ),
                )
            self.assertIs(summary["passed"], False)
            self.assertEqual(summary["bit_flips_detected"], size_mib - 1)
            self.assertEqual(summary["first_mismatch"]["xor_hex"], "0x80")

    def test_run_gate_surfaces_cleanup_errors_after_clean_run(self):
        class CleanBodyFailingCleanupCuda(FakePinnedCuda):
            def __init__(self):
                super().__init__()
                self.free_calls = 0
                self.host_free_rc = 901
                self.free_rc = 902
                self.destroy_rc = 903

            def cuMemFreeHost(self, ptr):
                super().cuMemFreeHost(ptr)
                return self.host_free_rc

            def cuMemFree_v2(self, ptr):
                self.free_calls += 1
                super().cuMemFree_v2(ptr)
                return self.free_rc

            def cuCtxDestroy_v2(self, ctx):
                return self.destroy_rc

        cu = CleanBodyFailingCleanupCuda()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(gate.GateError, "cuMemFree_v2.*cuMemFreeHost.*cuCtxDestroy_v2"):
                gate.run_gate(cu, self._args(tmp, size_mib=2, chunk_mib=1, passes=1, patterns="zero", d2d_iters=1))
        self.assertEqual(cu.free_calls, 2)
        self.assertEqual(cu.host_free_calls, 2)

        class EarlierErrorFailingCleanupCuda(CleanBodyFailingCleanupCuda):
            def cuMemcpyDtoH_v2(self, dst_addr, src, nbytes):
                return 700

        cu2 = EarlierErrorFailingCleanupCuda()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(gate.GateError, "cuMemcpyDtoH_v2"):
                gate.run_gate(cu2, self._args(tmp, size_mib=2, chunk_mib=1, passes=1, patterns="zero", d2d_iters=1))
        self.assertEqual(cu2.free_calls, 2)
        self.assertEqual(cu2.host_free_calls, 2)

    def test_run_gate_detects_source_corruption_during_d2d(self):
        class CorruptSourceD2DCuda(FakeCuda):
            def __init__(self):
                super().__init__()
                self.flipped = False

            def cuMemcpyDtoD_v2(self, dst, src, nbytes):
                super().cuMemcpyDtoD_v2(dst, src, nbytes)
                if not self.flipped:
                    self.mem[src][0] ^= 0x04
                    self.flipped = True
                return 0

        for patterns in ("zero", "addr_xor"):
            with tempfile.TemporaryDirectory() as tmp:
                summary = gate.run_gate(
                    CorruptSourceD2DCuda(),
                    self._args(
                        tmp,
                        size_mib=2,
                        chunk_mib=1,
                        passes=1,
                        patterns=patterns,
                        d2d_iters=1,
                    ),
                )
            self.assertIs(summary["passed"], False)
            self.assertEqual(summary["bit_flips_detected"], 1)
            self.assertEqual(summary["first_mismatch"]["chunk"], 0)
            self.assertEqual(summary["first_mismatch"]["xor_hex"], "0x04")

    def test_cli_exit_codes_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            fake = FakeCuda()
            with mock.patch.object(gate, "_load_cuda", return_value=fake):
                rc = gate.main(
                    [
                        "--size-mib",
                        "1",
                        "--chunk-mib",
                        "1",
                        "--passes",
                        "1",
                        "--patterns",
                        "zero",
                        "--d2d-iters",
                        "1",
                        "--hwmon-dir",
                        tmp,
                        "--json-out",
                        str(out),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text())
            self.assertIs(data["passed"], True)

            corrupt = FakeCuda(corrupt_d2h=True)
            out2 = Path(tmp) / "corrupt.json"
            with mock.patch.object(gate, "_load_cuda", return_value=corrupt):
                rc = gate.main(
                    [
                        "--size-mib",
                        "1",
                        "--chunk-mib",
                        "1",
                        "--passes",
                        "1",
                        "--patterns",
                        "zero",
                        "--d2d-iters",
                        "1",
                        "--hwmon-dir",
                        tmp,
                        "--json-out",
                        str(out2),
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIs(json.loads(out2.read_text())["passed"], False)

            self.assertEqual(gate.main(["--size-mib", "2", "--chunk-mib", "1", "--patterns", "bogus"]), 1)
            self.assertEqual(gate.main(["--size-mib", "1", "--chunk-mib", "2"]), 1)

    def test_self_test(self):
        self.assertEqual(gate.main(["--self-test"]), 0)


if __name__ == "__main__":
    unittest.main()
