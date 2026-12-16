#!/usr/bin/env python3
"""Offline unit tests for tools/vm/vfio_parity_diff.py."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/vm"))

import vfio_parity_diff as vdiff

SAMPLE_SMI_XML = """<?xml version="1.0" ?>
<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v12.dtd">
<nvidia_smi_log>
  <timestamp>Sun Dec 6 18:00:00 2026</timestamp>
  <driver_version>{driver_version}</driver_version>
  <cuda_version>12.9</cuda_version>
  <attached_gpus>1</attached_gpus>
  <gpu id="00000000:01:00.0">
    <product_name>NVIDIA GeForce RTX 4060 Laptop GPU</product_name>
    <vbios_version>95.07.31.00.85</vbios_version>
    <fb_memory_usage>
      <total>8188 MiB</total>
      <reserved>{reserved}</reserved>
      <used>12 MiB</used>
      <free>8000 MiB</free>
    </fb_memory_usage>
    <temperature>
      <gpu_temp>{temp}</gpu_temp>
    </temperature>
    <gpu_power_readings>
      <power_draw>N/A</power_draw>
      <average_power_draw>{power}</average_power_draw>
      <instant_power_draw>N/A</instant_power_draw>
      <current_power_limit>115.00 W</current_power_limit>
    </gpu_power_readings>
  </gpu>
</nvidia_smi_log>
"""


class _FakePopen:
    pid = 4242

    def __init__(self, rc, out, err):
        self.returncode, self._out, self._err = rc, out, err

    def communicate(self, timeout=None):
        return self._out, self._err

    def poll(self):
        return self.returncode

    def send_signal(self, n):
        pass

    def kill(self):
        pass


_TREE = {"head": "h" * 40, "diff_sha256": "d" * 64, "tracked_sha256": "t" * 64, "untracked_sha256": "u" * 64}
_CFG = {"cmd": "w", "romfile": False, "romfile_sha256": None, "tree": _TREE, "kernel_sha256": "k", "ignored_inputs": {"a": "absent"}, "host_userspace": {"/usr/bin/nvidia-smi": "h"},
        "host_firmware": {"/usr/lib/firmware/nvidia": "absent"}, "guest_devices": ["q35"], "userspace": None, "home_mount": None, "extra_blk": [],
        "home_mount_stat": None, "extra_blk_stat": []}


def _no_host(cmd: str, td: str) -> str:
    """The probe command reading `td`/hwmon* instead of the machine's /sys/class/hwmon."""
    return cmd.replace("/sys/class/hwmon/hwmon*", f"{shlex.quote(td)}/hwmon*")


_HW = f"{vdiff.HWMON_START}\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"


def _ca(s_rep, s_log, r_rep, r_log, **kw):
    """compare_artifacts with a probe hwmon block added to a log that has none (a probe always prints one);
    tests of a missing block call vdiff.compare_artifacts directly."""
    def with_hw(log):
        return log if vdiff.HWMON_START in log else log.rstrip("\n") + "\n" + _HW
    return vdiff.compare_artifacts(s_rep, with_hw(s_log), r_rep, with_hw(r_log), **kw)


def _compare(stock_report, stock_log, rust_report, rust_log):
    """compare_artifacts with the recorded experiment both arms of a real run carry."""
    def full(r):
        return {"bdfs": ["0000:01:00.0"], "config": dict(_CFG), "stock": {"uvm_loaded": True}, **r}
    stock_report = {"stock": {"uvm_loaded": True}, **stock_report}
    return _ca(full(stock_report), stock_log, full(rust_report), rust_log)


class VfioParityDiffTests(unittest.TestCase):
    def test_compare_artifacts_ignores_volatile_fields_and_passes(self) -> None:
        stock_log = "\n".join([
            "PASS nvml_identity RTX 4060",
            "PASS cuda_vec_add ok",
            vdiff.SMI_XML_START,
            SAMPLE_SMI_XML.format(driver_version="580.178.04", reserved="260 MiB", temp="41 C", power="12.50 W"),
            vdiff.SMI_XML_END,
            "NV_PARITY_SMI_RC=0",
            vdiff.HWMON_START,
            "nvidia:temp1_input=41000",
            "nvidia:power1_average=12500000",
            vdiff.HWMON_END,
            "NV_PARITY_HWMON_TIMEOUTS=0",
        ])
        rust_log = "\n".join([
            "ga10x: GSP-RM up: ms after booter-load, result 2a 0 0 0",
            "PASS nvml_identity RTX 4060",
            "PASS cuda_vec_add ok",
            vdiff.SMI_XML_START,
            SAMPLE_SMI_XML.format(driver_version="580.178.04", reserved="240 MiB", temp="44 C", power="11.20 W"),
            vdiff.SMI_XML_END,
            "NV_PARITY_SMI_RC=0",
            vdiff.HWMON_START,
            "nvdriver:temp1_input=44000",
            "nvdriver:power1_average=11200000",
            "nvdriver:gpc_clock_mhz=210",
            vdiff.HWMON_END,
            "NV_PARITY_HWMON_TIMEOUTS=0",
        ])
        res = _compare(
            {"state": "passed", "passed": True, "elapsed_ms": 4200.0, "clean_unload": True},
            stock_log,
            {"state": "passed", "passed": True, "elapsed_ms": 4050.0, "clean_unload": True},
            rust_log,
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["strict_diffs"], [])
        self.assertEqual(res["check_regressions"], [])
        self.assertEqual(res["rust"]["metrics"]["gsp_init_ms"], 42)
        self.assertEqual(res["perf_delta"]["elapsed_ms_diff"], -150.0)
        self.assertEqual(res["perf_delta"]["reserved_vram_mib_diff"], -20.0)
        self.assertEqual(res["hwmon_diff"]["extra_in_rust"], ["gpc_clock_mhz"])

    def test_compare_artifacts_fails_on_strict_smi_mismatch_or_check_regression(self) -> None:
        stock_log = "\n".join([
            "PASS cuda_graph ok",
            vdiff.SMI_XML_START,
            SAMPLE_SMI_XML.format(driver_version="580.178.04", reserved="260 MiB", temp="41 C", power="12.50 W"),
            vdiff.SMI_XML_END,
            "NV_PARITY_SMI_RC=0",
        ])
        rust_log = "\n".join([
            "FAIL cuda_graph error 700",
            vdiff.SMI_XML_START,
            SAMPLE_SMI_XML.format(driver_version="580.178.04", reserved="260 MiB", temp="41 C", power="12.50 W").replace(
                "115.00 W", "300.00 W"
            ),
            vdiff.SMI_XML_END,
            "NV_PARITY_SMI_RC=0",
        ])
        res = _compare(
            {"state": "passed", "passed": True, "elapsed_ms": 1000.0, "clean_unload": True},
            stock_log,
            {"state": "passed", "passed": True, "elapsed_ms": 1000.0, "clean_unload": True},
            rust_log,
        )
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["check_regressions"]), 1)
        self.assertEqual(res["check_regressions"][0]["check"], "cuda_graph")
        self.assertTrue(any("current_power_limit" in d["field"] for d in res["strict_diffs"]))

    def test_multi_gpu_hwmon_preserves_identity(self) -> None:
        s_log = (
            "PASS smoke ok\n" + _smi_block("1530 MHz")
            + f"{vdiff.HWMON_START}\n"
            + "nvidia@0000:00:04.0:power1_average=12500000\n"
            + "nvidia@0000:00:05.0:power1_average=14000000\n"
            + f"{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        )
        r_log = (
            "PASS smoke ok\n" + _smi_block("1530 MHz")
            + f"{vdiff.HWMON_START}\n"
            + "nvdriver@0000:00:04.0:power1_average=11200000\n"
            + "nvdriver@0000:00:05.0:power1_average=14000000\n"
            + f"{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        )
        ok = {"state": "passed", "passed": True, "elapsed_ms": 100.0}
        res = _compare(ok, s_log, ok, r_log)
        self.assertTrue(res["passed"])
        self.assertEqual(
            res["hwmon_diff"]["value_diffs"],
            [{"channel": "0000:00:04.0/power1_average", "stock": "12500000", "rust": "11200000"}],
        )

    def test_other_hwmon_devices_do_not_change_channel_naming(self) -> None:
        def log(gpu: str, extra: str) -> str:
            return ("PASS smoke ok\n" + _smi_block("1530 MHz") + f"{vdiff.HWMON_START}\n{gpu}\n{extra}\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n")
        ok = {"state": "passed", "passed": True, "elapsed_ms": 100.0}
        s_log = log("nvidia@0000:00:04.0:power1_average=12500000", "coretemp@0000:00:18.3:temp1_input=40000")
        r_log = log("nvdriver:power1_average=11200000", "k10temp:temp1_input=41000")  # untagged GPU + a CPU device
        res = _compare(ok, s_log, ok, r_log)
        self.assertEqual(res["hwmon_diff"]["value_diffs"],
                         [{"channel": "power1_average", "stock": "12500000", "rust": "11200000"}])
        self.assertEqual((res["hwmon_diff"]["missing_in_rust"], res["hwmon_diff"]["extra_in_rust"]), ([], []))

    def test_partial_multi_gpu_hwmon_keeps_consistent_keys(self) -> None:
        s_log = (
            "PASS smoke ok\n" + _smi_block("1530 MHz")
            + f"{vdiff.HWMON_START}\n"
            + "nvidia@0000:00:04.0:power1_average=12500000\n"
            + "nvidia@0000:00:05.0:power1_average=14000000\n"
            + f"{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        )
        r_log = (
            "PASS smoke ok\n" + _smi_block("1530 MHz")
            + f"{vdiff.HWMON_START}\n"
            + "nvdriver@0000:00:04.0:power1_average=11200000\n"
            + f"{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        )
        ok = {"state": "passed", "passed": True, "elapsed_ms": 100.0}
        res = _compare(ok, s_log, ok, r_log)
        self.assertEqual(
            res["hwmon_diff"]["value_diffs"],
            [{"channel": "0000:00:04.0/power1_average", "stock": "12500000", "rust": "11200000"}],
        )
        self.assertEqual(res["hwmon_diff"]["missing_in_rust"], ["0000:00:05.0/power1_average"])
        self.assertEqual(res["hwmon_diff"]["extra_in_rust"], [])

        # When Rust emits no hwmon block at all, stock multi-GPU keys remain distinct.
        r_empty = "PASS smoke ok\n" + _smi_block("1530 MHz")
        res_empty = vdiff.compare_artifacts({**ok, "bdfs": ["0000:00:04.0", "0000:00:05.0"], "config": dict(_CFG), "stock": {"uvm_loaded": True}},
                                            s_log, {**ok, "bdfs": ["0000:00:04.0", "0000:00:05.0"], "config": dict(_CFG)}, r_empty)
        self.assertIn("hwmon.block.rust", [d["field"] for d in res_empty["strict_diffs"]])
        self.assertEqual(
            res_empty["hwmon_diff"]["missing_in_rust"],
            ["0000:00:04.0/power1_average", "0000:00:05.0/power1_average"],
        )

    def test_missing_smi_output_fails(self) -> None:
        ok = {"state": "passed", "passed": True, "elapsed_ms": 100.0}
        wrap = lambda body: f"PASS smoke ok\n{vdiff.SMI_XML_START}\n{body}\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"  # noqa: E731
        for log in ("PASS smoke ok\n", wrap(""), wrap("<nvidia_smi_log><attached_gpus>0</attached_gpus></nvidia_smi_log>"),
                    wrap("<nvidia_smi_log><broken></nvidia_smi_log>")):
            with self.subTest(log=log):
                res = _compare(ok, log, ok, log)
                self.assertFalse(res["passed"])
                self.assertIn({"field": "smi", "stock": False, "rust": False}, res["strict_diffs"])

    def test_missing_explicit_overrides_are_hard_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for flag in ("--romfile", "--stock-kmods-dir"):
                with mock.patch.object(vdiff, "run_vfio_arm") as arm:
                    msg = self._cli([flag, str(Path(td) / "gone")])
                arm.assert_not_called()
                self.assertIn(f"{flag} not found" if flag == "--romfile" else f"{flag} not a directory", msg)
    def test_diff_nested_unequal_lists_do_not_crash(self) -> None:
        strict, _ = vdiff.diff_nested({"a": [1, 2, 3]}, {"a": [1, 2]})
        self.assertIn("a.length", [d["field"] for d in strict])

    def test_probe_command_survives_trailing_semicolon_and_comment(self) -> None:
        for wl in ("true;", "true # note"):
            cmd = vdiff.build_guest_probe_command(wl)
            self.assertIn(f"\n{wl}\n)\nWL_RC=$?\n", cmd)
            with tempfile.TemporaryDirectory() as td:
                # Stub dmesg so the guest snippet never changes the host console log level.
                stub = Path(td) / "dmesg"
                stub.write_text("#!/bin/sh\nexit 0\n")
                stub.chmod(0o755)
                env = {**os.environ, "PATH": f"{td}:{os.environ['PATH']}"}
                r = subprocess.run(["sh", "-c", _no_host(cmd.replace("nvidia-smi -q -x", "true"), td)], capture_output=True, text=True, check=False, env=env, timeout=60)
            self.assertIn(vdiff.HWMON_END, r.stdout)

    def test_failed_check_is_sticky(self) -> None:
        log = "PASS x\nFAIL x\nPASS x\n"
        sts = sorted(c["status"] for c in vdiff.parse_workload_summary(log)["checks"].values())
        self.assertEqual(sts, ["FAIL", "PASS", "PASS"])

    def test_repeated_check_instances_are_compared_independently(self) -> None:
        stock = vdiff.parse_workload_summary("PASS c gpu0\nPASS c gpu1\n")["checks"]
        rust = vdiff.parse_workload_summary("SKIP c gpu0\nPASS c gpu1\n")["checks"]
        self.assertEqual((stock["c"]["status"], rust["c"]["status"]), ("PASS", "SKIP"))
        self.assertEqual(set(stock), {"c", "c#2"})

    def test_default_workload_refuses_several_bdfs(self) -> None:
        with mock.patch.object(vdiff, "run_vfio_arm") as arm:
            msg = self._cli(["--bdf", "0000:01:00.0", "--bdf", "0000:02:00.0"])
        arm.assert_not_called()
        self.assertIn("default workload exercises only the first GPU", msg)

    def test_the_default_suite_makes_the_stock_arm_require_uvm_a_custom_command_does_not(self) -> None:
        rvg = vdiff._rvg()
        for extra, want in (([], True), (["--cmd", "true"], False)):
            with tempfile.TemporaryDirectory() as td:
                seen = {}

                def arm(driver, *a, seen=seen, **k):
                    seen[driver] = k.get("require_uvm")
                    raise RuntimeError("stop")
                with mock.patch.object(vdiff, "run_vfio_arm", arm), mock.patch.object(rvg, "root_refusal", return_value=None), \
                     mock.patch.object(vdiff, "resolve_default_workload_cmd", return_value="x"), \
                     mock.patch.object(vdiff, "ROOT", Path(td)):
                    (Path(td) / rvg.USERSPACE_DIR).mkdir(parents=True)
                    with self.assertRaises(RuntimeError):
                        vdiff.main(["--bdf", "0000:fe:00.0", *extra, "--out-dir", str(Path(td) / "o")])
                self.assertIs(seen["stock"], want)

    def test_run_vfio_arm_passes_require_uvm_only_to_the_stock_runner(self) -> None:
        seen = {}

        def pop(cmd, **k):
            seen["cmd"] = cmd
            raise OSError("stop here")
        for driver, want in (("stock", True), ("rust", False)):
            with mock.patch.object(vdiff.subprocess, "Popen", pop), self.assertRaises(OSError):
                vdiff.run_vfio_arm(driver, ["0000:01:00.0"], "true", timeout=1, rombar_off=False, romfile=None,
                                   stock_kmods_dir=None, acpi_pr3=False, with_companions=False, modparams="",
                                   arm_dir=Path("/nonexistent/arm"), require_uvm=True)
            self.assertEqual("--require-uvm" in seen["cmd"], want)

    def test_live_mode_runs_each_arm_in_its_own_directory_inside_the_parity_directory(self) -> None:
        rvg = vdiff._rvg()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o"
            seen = []

            def arm(driver, *a, **k):
                seen.append((driver, k["arm_dir"]))
                raise RuntimeError("child refused")
            with mock.patch.object(vdiff, "run_vfio_arm", arm), mock.patch.object(rvg, "root_refusal", return_value=None):
                with self.assertRaises(RuntimeError):
                    vdiff.main(["--bdf", "0000:fe:00.0", "--cmd", "true", "--out-dir", str(out)])
                self.assertEqual(seen, [("stock", out / "stock")])
                r = json.loads((out / "parity.json").read_text())
                self.assertEqual((r["state"], r["passed"], r["error"]), ("refused", False, "child refused"))
                with self.assertRaises(SystemExit):  # a second run can never reuse or overwrite the first one's files
                    vdiff.main(["--bdf", "0000:fe:00.0", "--cmd", "true", "--out-dir", str(out)])
                self.assertEqual(len(seen), 1)
    def test_parity_publishes_started_before_the_first_arm(self) -> None:
        rvg = vdiff._rvg()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o"
            seen = {}

            def arm(driver, *a, **k):
                seen["report"] = json.loads((out / "parity.json").read_text())
                raise RuntimeError("stop")
            with mock.patch.object(vdiff, "run_vfio_arm", arm), mock.patch.object(rvg, "root_refusal", return_value=None):
                with self.assertRaises(RuntimeError):
                    vdiff.main(["--bdf", "0000:fe:00.0", "--cmd", "true", "--out-dir", str(out)])
                self.assertEqual((seen["report"]["state"], seen["report"]["passed"]), ("started", False))

    def test_live_arms_with_different_recorded_inputs_fail_the_verdict(self) -> None:
        rvg = vdiff._rvg()
        log = "PASS smoke ok\n" + _smi_block("1530 MHz")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o"

            def arm(driver, *a, **k):
                cfg = {**_CFG, "kernel_sha256": "a" * 64 if driver == "stock" else "b" * 64}
                return ({"passed": True, "state": "passed", "driver": driver, "bdfs": ["0000:fe:00.0"], "config": cfg}, log)
            with mock.patch.object(vdiff, "run_vfio_arm", arm), mock.patch.object(rvg, "root_refusal", return_value=None), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(vdiff.main(["--bdf", "0000:fe:00.0", "--cmd", "true", "--out-dir", str(out)]), 1)
            rep = json.loads((out / "parity.json").read_text())
            self.assertFalse(rep["passed"])
            self.assertIn("config.kernel_sha256", [d["field"] for d in rep["strict_diffs"]])

    def test_checks_must_match_in_both_arms_strictly(self) -> None:
        tele = _smi_block("1530 MHz")
        one = "PASS a\n" + tele
        three = "PASS a\nPASS b\nPASS c\n" + tele
        res = _compare({"state": "passed", "passed": True}, one, {"state": "passed", "passed": True}, three)
        self.assertFalse(res["passed"])
        self.assertEqual(sorted(c["check"] for c in res["check_regressions"]), ["b", "c"])
        res = _compare({"state": "passed", "passed": True}, "SKIP a x\nPASS b\n" + tele, {"state": "passed", "passed": True}, "PASS a\nPASS b\n" + tele)
        self.assertFalse(res["passed"])
        self.assertEqual([c["check"] for c in res["check_regressions"]], ["a"])
        res = _compare({"state": "passed", "passed": True}, "SKIP a x\nPASS b\n" + tele, {"state": "passed", "passed": True}, "SKIP a x\nPASS b\n" + tele)
        self.assertTrue(res["passed"])
        self.assertEqual(res["not_exercised"], ["a"])
        self.assertEqual(_compare({"state": "passed", "passed": True}, "PASS a\n" + tele, {"state": "passed", "passed": True}, "PASS a\n" + tele)["not_exercised"], [])

    def test_unknown_tree_and_unhashed_host_inputs_are_refused(self) -> None:
        tele = "PASS a\n" + _smi_block("1 MHz")
        for cfg, why in (({**_CFG, "tree": "unknown"}, "unknown"), (_CFG, None),
                         ({**_CFG, "home_mount": "/h", "home_mount_stat": {"size": 1, "mtime_ns": 2}}, "not hashed"),
                         ({**_CFG, "extra_blk": ["/d:/m"], "extra_blk_stat": [{"size": 1, "mtime_ns": 2}]}, "not hashed")):
            res = _compare({"state": "passed", "passed": True, "config": cfg}, tele, {"state": "passed", "passed": True, "config": cfg}, tele)
            if why is None:
                self.assertTrue(res["passed"])
                continue
            self.assertFalse(res["passed"], cfg)
            self.assertIn(why, json.dumps(res["strict_diffs"]))
        cfg = {**_CFG, "home_mount": "/h", "home_mount_stat": {"size": 1, "mtime_ns": 2}}
        full = lambda c: {"state": "passed", "passed": True, "bdfs": ["0000:01:00.0"], "config": c, "stock": {"uvm_loaded": True}}  # noqa: E731
        res = _ca(full(cfg), tele, full(cfg), tele, same_invocation=True)
        self.assertTrue(res["passed"])  # one invocation: path, size and mtime equal
        res = _ca(full(cfg), tele, full({**cfg, "home_mount_stat": {"size": 1, "mtime_ns": 3}}), tele,
                                      same_invocation=True)
        self.assertFalse(res["passed"])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(p, s=dict(config={"tree": "unknown"}), r=dict(config={"tree": "unknown"}))
            self.assertIn("identity is unknown", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))

    def test_default_workload_names_the_missing_userspace_directory(self) -> None:
        rvg = vdiff._rvg()
        with tempfile.TemporaryDirectory() as td, mock.patch.object(vdiff, "ROOT", Path(td)), \
                mock.patch.object(vdiff, "resolve_default_workload_cmd", lambda: f"LD_LIBRARY_PATH=/repo/{rvg.USERSPACE_DIR} x"), \
                mock.patch.object(rvg, "root_refusal", return_value=None):
            err = self._cli(["--bdf", "0000:fe:00.0", "--out-dir", str(Path(td) / "o")])
            self.assertIn("stock 580.178.04 userspace libraries", err)
            self.assertIn("missing", err)

    def test_check_details_must_agree_except_numbers_with_a_unit_and_volatile_fields(self) -> None:
        tele = _smi_block("1 MHz")
        # a real output sample of ga10x_cuda_smoke.py (reports/vfio-guest-0000_01_00_0-rust.log)
        smoke = ("VEC_ADD_D2D_EVENT: OK elapsed_ms={ms}\nATOMIC_SUM: OK count=16384\nPINNED_HOST_ASYNC: OK\n"
                 "UVM_MANAGED: OK count=1024\nCUDA_GRAPH: OK count=2048\nCUDA_VMM: OK gran_kib=2048\n"
                 "MULTIPROC_2X: OK [(1, 'OK'), (2, 'OK')]\nGA10X_CUDA_SMOKE_PASS\n")
        ok = _compare({"state": "passed", "passed": True}, smoke.format(ms="1.328") + tele, {"state": "passed", "passed": True}, smoke.format(ms="2.001") + tele)
        self.assertTrue(ok["passed"], ok["check_regressions"])
        self.assertEqual([d["check"] for d in ok["volatile_check_details"]], ["VEC_ADD_D2D_EVENT"])
        for mut in (("count=16384", "count=16383"), ("gran_kib=2048", "gran_kib=4096"), ("(2, 'OK')", "(2, 'BAD')")):
            bad = _compare({"state": "passed", "passed": True}, smoke.format(ms="1") + tele, {"state": "passed", "passed": True},
                           smoke.format(ms="1").replace(*mut) + tele)
            self.assertFalse(bad["passed"], mut)
            self.assertEqual(len(bad["check_regressions"]), 1)
        unit = "PASS clocks gpc 1530 MHz temp 41 C power 12.5 W digest deadbeef01 n 7\n"
        self.assertTrue(_compare({"state": "passed", "passed": True}, unit + tele, {"state": "passed", "passed": True},
                                 unit.replace("1530 MHz", "1380 MHz").replace("12.5 W", "11.0 W") + tele)["passed"])
        for mut in (("deadbeef01", "deadbeef02"), ("n 7", "n 8")):
            self.assertFalse(_compare({"state": "passed", "passed": True}, unit + tele, {"state": "passed", "passed": True}, unit.replace(*mut) + tele)["passed"], mut)

    def test_device_identity_and_hwmon_gaps_decide_the_verdict(self) -> None:
        tele = _smi_block("1 MHz")
        dev = "DEVICE: NVIDIA GeForce RTX 4070 Laptop GPU sm_89 vram_mib=7621\nPASS a\n"
        self.assertTrue(_compare({"state": "passed", "passed": True}, dev + tele, {"state": "passed", "passed": True}, dev + tele)["passed"])
        for other in ("sm_86", "vram_mib=3000", "4060"):
            alt = dev.replace("sm_89", other) if other.startswith("sm") else dev.replace(
                "vram_mib=7621", other) if other.startswith("vram") else dev.replace("4070", other)
            res = _compare({"state": "passed", "passed": True}, dev + tele, {"state": "passed", "passed": True}, alt + tele)
            self.assertFalse(res["passed"], other)
        only_device = "DEVICE: x sm_89 vram_mib=1\n"
        self.assertFalse(_compare({"state": "passed", "passed": True}, only_device + tele, {"state": "passed", "passed": True}, only_device + tele)["passed"])  # not evidence
        hw = f"{vdiff.HWMON_START}\nnvidia:power1_average=12500000\nnvidia:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        hw_rust = f"{vdiff.HWMON_START}\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        res = _compare({"state": "passed", "passed": True}, "PASS a\n" + tele + hw, {"state": "passed", "passed": True}, "PASS a\n" + tele + hw_rust)
        self.assertFalse(res["passed"])
        self.assertIn("hwmon.missing_in_rust", [d["field"] for d in res["strict_diffs"]])

    def test_sizes_and_percentages_are_not_volatile(self) -> None:
        tele = _smi_block("1 MHz")
        for a, b in (("PASS m 1024 MiB verified 100%\n", "PASS m 0 MiB verified 0%\n"),):
            self.assertFalse(_compare({"state": "passed", "passed": True}, a + tele, {"state": "passed", "passed": True}, b + tele)["passed"])

    def test_compare_inputs_without_compare_only_are_rejected(self) -> None:
        with mock.patch.object(vdiff, "run_vfio_arm") as arm:
            self.assertIn("require --compare-only", self._cli(["--stock-dir", "a"]))
        arm.assert_not_called()
    def test_probe_restores_console_loglevel(self) -> None:
        cmd = vdiff.build_guest_probe_command("true")
        self.assertIn("PK=$(cut -f1 /proc/sys/kernel/printk", cmd)
        self.assertLess(cmd.index("dmesg -n 1"), cmd.index('dmesg -n "$PK"'))

    def test_workload_exit_does_not_skip_probes(self) -> None:
        cmd = vdiff.build_guest_probe_command("exit 7")
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "dmesg"
            stub.write_text("#!/bin/sh\nexit 0\n")
            stub.chmod(0o755)
            env = {**os.environ, "PATH": f"{td}:{os.environ['PATH']}"}
            r = subprocess.run(["sh", "-c", _no_host(cmd.replace("nvidia-smi -q -x", "true"), td)], capture_output=True, text=True, check=False, env=env, timeout=60)
        self.assertIn(vdiff.HWMON_END, r.stdout)
        self.assertEqual(r.returncode, 7)

    def test_volatile_type_and_class_changes_stay_strict(self) -> None:
        vol = {"gpu_temp"}
        for stock, rust in (("41 C", ["41 C", "42 C"]), ("41 C", "error 999")):
            strict, _ = vdiff.diff_nested({"gpu_temp": stock}, {"gpu_temp": rust}, volatile_fields=vol)
            self.assertTrue(strict, (stock, rust))
        strict, volv = vdiff.diff_nested({"gpu_temp": "41 C"}, {"gpu_temp": "44 C"}, volatile_fields=vol)
        self.assertEqual((strict, len(volv)), ([], 1))

    def test_volatile_sentinels_and_unit_changes_stay_strict(self) -> None:
        vol = {"x"}
        for stock, rust in (("Active", "N/A"), ("P0", "Unknown Error"), ("41 C", "41 W")):
            strict, _ = vdiff.diff_nested({"x": stock}, {"x": rust}, volatile_fields=vol)
            self.assertTrue(strict, (stock, rust))

    def test_suite_summary_whitespace_variants_are_parsed(self) -> None:
        wl = vdiff.parse_workload_summary('{ "passed" : false }\n')
        self.assertTrue(wl["suite_failed"])

    def test_volatile_field_must_still_be_present_and_numeric(self) -> None:
        strict, _ = vdiff.diff_nested({"temperature": {"gpu_temp": "41 C"}}, {"temperature": {"gpu_temp": "N/A"}})
        self.assertTrue(strict)
        strict, _ = vdiff.diff_nested({"temperature": {"gpu_temp": "41 C"}}, {"temperature": {}})
        self.assertTrue(strict)
        strict, vol = vdiff.diff_nested({"temperature": {"gpu_temp": "41 C"}}, {"temperature": {"gpu_temp": "44 C"}})
        self.assertEqual((strict, len(vol)), ([], 1))

    def test_indexed_volatile_readings_keep_the_rule_and_shape_stays_strict(self) -> None:
        vol = {"gpu_temp"}
        two = lambda a, b: {"gpu_temp": [a, b]}  # noqa: E731
        strict, v = vdiff.diff_nested(two("41 C", "42 C"), two("43 C", "42 C"), volatile_fields=vol)
        self.assertEqual((strict, [d["field"] for d in v]), ([], ["gpu_temp[0]"]))
        for rust in ({"gpu_temp": ["41 C"]}, two("41 C", "42 W"), two("41 C", "N/A")):
            strict, _ = vdiff.diff_nested(two("41 C", "42 C"), rust, volatile_fields=vol)
            self.assertTrue(strict, rust)

    def test_smi_timestamp_is_kept_drift_volatile_absence_strict(self) -> None:
        def parse(ts):
            x = SAMPLE_SMI_XML.format(driver_version="580", reserved="1 MiB", temp="1 C", power="1 W")
            return vdiff.parse_nvidia_smi_xml(x.replace("<timestamp>Sun Dec 6 18:00:00 2026</timestamp>", ts, 1))
        a, b = parse("<timestamp>Mon Dec 1 10:00:00 2026</timestamp>"), parse("<timestamp>Mon Dec 1 10:00:09 2026</timestamp>")
        strict, vol = vdiff.diff_nested(a, b)
        self.assertEqual((strict, [d["field"] for d in vol]), ([], ["timestamp"]))
        strict, _ = vdiff.diff_nested(a, parse(""))
        self.assertEqual([d["field"] for d in strict], ["timestamp"])

    def test_non_numeric_volatile_state_change_is_not_strict(self) -> None:
        strict, vol = vdiff.diff_nested({"clocks_event_reasons": {"x": "Active"}}, {"clocks_event_reasons": {"x": "Not Active"}},
                                        volatile_fields={"clocks_event_reasons"})
        self.assertEqual((strict, len(vol)), ([], 1))

    # ---- strict versions, listed volatile values, unit-keeping detail signature, stock UVM ----
    def _smi_tele(self, **kw) -> str:
        args = {"driver_version": "580.178.04", "reserved": "1 MiB", "temp": "1 C", "power": "1 W", **kw}
        return f"{vdiff.SMI_XML_START}\n{SAMPLE_SMI_XML.format(**args)}\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"

    def test_driver_version_must_be_equal_and_ignored_differences_stay_listed(self) -> None:
        ok = {"state": "passed", "passed": True}
        same = _compare(ok, "PASS a\n" + self._smi_tele(), ok, "PASS a\n" + self._smi_tele(temp="9 C"))
        self.assertTrue(same["passed"])
        self.assertTrue(any("temp" in d["field"] for d in same["volatile_deltas"]), same["volatile_deltas"])  # ignored, but listed
        bad = _compare(ok, "PASS a\n" + self._smi_tele(), ok, "PASS a\n" + self._smi_tele(driver_version="999.1.2"))
        self.assertFalse(bad["passed"])
        self.assertIn("smi.driver_version", [d["field"] for d in bad["strict_diffs"]])

    def test_cuda_version_and_missing_driver_version_are_not_equal_by_default(self) -> None:
        ok = {"state": "passed", "passed": True}
        a = "PASS a\n" + self._smi_tele()
        res = _compare(ok, a, ok, a.replace("<cuda_version>12.9", "<cuda_version>13.0"))
        self.assertFalse(res["passed"])
        self.assertIn("smi.cuda_version", [d["field"] for d in res["strict_diffs"]])
        gone = a.replace("<driver_version>580.178.04</driver_version>", "")
        res = _compare(ok, gone, ok, gone)  # missing in both arms is unknown, not equal
        self.assertFalse(res["passed"])
        self.assertIn("smi.driver_version.stock", [d["field"] for d in res["strict_diffs"]])

    def test_power_state_timestamp_and_pstate_range_value_lists(self) -> None:
        for group in ("gpu_power_readings", "power_readings"):
            def mk(n, group=group):
                return {group: {"power_state": f"P{n}"}}
            self.assertEqual(vdiff.diff_nested(mk("0"), mk("8"))[0], [])
            self.assertTrue(vdiff.diff_nested(mk("0"), mk("garbage"))[0])
        for bad in ("P16", "P32", "P99"):  # only P0..P15 exist
            self.assertTrue(vdiff.diff_nested({"performance_state": "P0"}, {"performance_state": bad})[0], bad)
        self.assertTrue(vdiff.diff_nested({"timestamp": "Sun Dec 6 18:00:00 2026"}, {"timestamp": "whenever"})[0])
        self.assertEqual(vdiff.diff_nested({"timestamp": "Sun Dec 6 18:00:00 2026"}, {"timestamp": "Mon Dec 7 09:10:11 2026"})[0], [])

    def test_detail_key_is_part_of_the_signature_and_the_runner_note_is_shown(self) -> None:
        self.assertNotEqual(vdiff._detail_signature("elapsed_ms=5"), vdiff._detail_signature("duration_ms=5"))
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "runner.py"
            stub.write_text("print('NOTE: nvidia-uvm.ko is not in the chosen stock module directory')\n")
            err = io.StringIO()
            with mock.patch.object(vdiff, "RUN_VFIO", stub), contextlib.redirect_stderr(err):
                with self.assertRaises(RuntimeError):  # no report: the run fails, but the note was already shown
                    vdiff.run_vfio_arm("stock", ["0000:01:00.0"], "w", timeout=5, rombar_off=False, romfile=None,
                                       stock_kmods_dir=None, acpi_pr3=False, with_companions=False, modparams="",
                                       arm_dir=Path(td) / "arm")
        self.assertIn("NOTE: nvidia-uvm.ko", err.getvalue())

    def test_volatile_text_must_be_on_the_fields_value_list(self) -> None:
        vol = {"performance_state", "clocks_event_reasons"}
        for stock, rust in (("P0", "P8"), ("P12", "P0")):
            strict, v = vdiff.diff_nested({"performance_state": stock}, {"performance_state": rust}, volatile_fields=vol)
            self.assertEqual((strict, len(v)), ([], 1), (stock, rust))
        for rust in ("garbage", "P", "PX", "p0 ", "Not Active"):
            strict, v = vdiff.diff_nested({"performance_state": "P0"}, {"performance_state": rust}, volatile_fields=vol)
            self.assertTrue(strict and not v, rust)
        strict, v = vdiff.diff_nested({"clocks_event_reasons": {"x": "Active"}}, {"clocks_event_reasons": {"x": "Not Active"}}, volatile_fields=vol)
        self.assertEqual((strict, len(v)), ([], 1))
        strict, _ = vdiff.diff_nested({"clocks_event_reasons": {"x": "Active"}}, {"clocks_event_reasons": {"x": "weird"}}, volatile_fields=vol)
        self.assertTrue(strict)
        strict, _ = vdiff.diff_nested({"other": "a"}, {"other": "b"}, volatile_fields={"other"})  # no value list: strict
        self.assertTrue(strict)

    def test_detail_units_are_part_of_the_signature(self) -> None:
        ok = {"state": "passed", "passed": True}
        tele = self._smi_tele()
        for a, b in (("5 ms", "5 us"), ("12 W", "12 MHz"), ("1 C", "1 W")):
            res = _compare(ok, f"PASS t took {a}\n" + tele, ok, f"PASS t took {b}\n" + tele)
            self.assertFalse(res["passed"], (a, b))
        res = _compare(ok, "PASS t took 5 ms\n" + tele, ok, "PASS t took 9 ms\n" + tele)
        self.assertTrue(res["passed"])
        self.assertEqual([d["check"] for d in res["volatile_check_details"]], ["t"])

    def test_stock_uvm_missing_or_unknown_is_never_a_plain_pass(self) -> None:
        ok = {"state": "passed", "passed": True}
        log = "PASS a\n" + self._smi_tele()

        def run(stock_rec, cmd="w"):
            cfg = {**_CFG, "cmd": cmd}
            rep = {"bdfs": ["0000:01:00.0"], "config": cfg, **ok}
            return _ca({**rep, "stock": stock_rec}, log, rep, log)
        self.assertTrue(run({"uvm_loaded": True})["passed"])
        suite = run({"uvm_loaded": False}, cmd=vdiff.build_guest_probe_command(vdiff.resolve_default_workload_cmd()))  # as recorded
        custom = run({"uvm_loaded": False})
        for res, word in ((suite, "default suite"), (custom, "WITHOUT UVM")):
            self.assertFalse(res["passed"])
            self.assertIs(res["stock_uvm_loaded"], False)
            self.assertTrue(any(d["field"] == "stock.uvm_loaded" and word in d["problem"] for d in res["strict_diffs"]), res["strict_diffs"])
        for rec in (None, {}, {"uvm_loaded": None}, {"uvm_loaded": "yes"}, {"uvm_loaded": 1}):
            res = run(rec)
            self.assertFalse(res["passed"], rec)
            self.assertIsNone(res["stock_uvm_loaded"])

    def test_compare_only_refuses_a_stock_run_without_uvm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(p, s=dict(report_extra={"stock": {"uvm_loaded": False}}))
            out = p / "o"
            self.assertEqual(vdiff.main(self._co(s, r, "--out-dir", str(out))), 1)
            rep = json.loads((out / "parity.json").read_text())
            self.assertFalse(rep["passed"])
            self.assertIs(rep["stock_uvm_loaded"], False)

    def test_runner_notes_reach_the_user_and_a_dead_runner_names_the_pidfile(self) -> None:
        err = vdiff._runner_error("live_unknown", "stock", mock.Mock(returncode=-9, pid=7),
                                  {"state": "started", "phase": "hardware", "qemu_pidfile": "/var/tmp/x/qemu.pid"}, "")
        self.assertIn("/var/tmp/x/qemu.pid", str(err))

    def test_an_arm_that_died_in_the_hardware_phase_leaves_the_parity_run_errored_with_or_without_a_signal(self) -> None:
        rvg = vdiff._rvg()
        dead = {"state": "started", "phase": "hardware", "qemu_pidfile": "/var/tmp/x/qemu.pid"}

        def run(do_run, signum=None):
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "parity.json"
                flag = rvg.SignalFlag()
                flag.signum = signum
                try:
                    rvg.run_lifecycle(out, "i", {}, do_run, flag=flag, phase={"guest": True}, tool="vfio_parity_diff")
                except BaseException as exc:  # noqa: BLE001 - the exception type is part of what is checked
                    return json.loads(out.read_text()), exc
                return json.loads(out.read_text()), None

        def arm_died():
            raise vdiff._runner_error("live_unknown", "stock", mock.Mock(returncode=-9, pid=7), dead, "")
        for signum in (None, 15):  # no PID is known either way: never `failed`, never `interrupted`
            rep, exc = run(arm_died, signum)
            self.assertEqual((rep["state"], rep["passed"], rep["live_children"]), ("errored", False, []), (signum, rep))
            self.assertIn("/var/tmp/x/qemu.pid", rep["error"])  # the PID-file path stays in the report
            self.assertIsInstance(exc, rvg.QemuStillRunning)

        def confirmed():  # the runner confirmed that it stopped: that is still an interruption
            raise rvg.Interrupted(15)
        rep, exc = run(confirmed, 15)
        self.assertEqual(rep["state"], "interrupted", rep)
        self.assertIsInstance(exc, SystemExit)

    def test_an_unexpected_error_does_not_drop_a_child_the_runner_still_lists(self) -> None:
        import time
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "runner.py"
            stub.write_text(  # on TERM it reports a QEMU it could not stop, like a runner whose guest ignores the signal
                "import json, os, signal, sys, time\n"
                "d = sys.argv[sys.argv.index('--out-dir') + 1]\n"
                "os.makedirs(d, exist_ok=True)\n"
                "def term(*a):\n"
                "    open(d + '/report.json', 'w').write(json.dumps({'state': 'errored', 'phase': 'hardware', 'passed': False,\n"
                "        'live_children': [{'role': 'qemu', 'pid': 4242, 'holds_lock': True}]}))\n"
                "    sys.stdout.buffer.write(b'\\xff not utf-8\\n'); sys.stdout.flush()\n"
                "    sys.exit(1)\n"
                "signal.signal(signal.SIGTERM, term)\n"
                "open(d + '/up', 'w').write('1')\n"
                "time.sleep(300)\n")
            arm = Path(td) / "arm"

            class Boom:
                n = 0

                def check(self):
                    self.n += 1
                    if self.n >= 2:
                        deadline = time.monotonic() + 10
                        while not (arm / "up").exists() and time.monotonic() < deadline:
                            time.sleep(0.02)
                        raise ValueError("boom")
            with mock.patch.object(vdiff, "RUN_VFIO", stub), \
                    self.assertRaises(vdiff._rvg().QemuStillRunning) as cm:
                vdiff.run_vfio_arm("rust", ["0000:01:00.0"], "w", timeout=5, rombar_off=False, romfile=None,
                                   stock_kmods_dir=None, acpi_pr3=False, with_companions=False, modparams="",
                                   arm_dir=arm, flag=Boom())
            self.assertEqual([k["pid"] for k in cm.exception.children], [4242])  # not the ValueError: the live child wins

    def test_an_unexpected_exception_leaves_no_runner_process_group_behind(self) -> None:
        import signal
        import time
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "runner.py"
            stub.write_text(
                "import os, signal, sys, time\n"
                "d = sys.argv[sys.argv.index('--out-dir') + 1]\n"
                "os.makedirs(d, exist_ok=True)\n"
                "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
                "open(d + '/pid.tmp', 'w').write(str(os.getpid())); os.rename(d + '/pid.tmp', d + '/pid')\n"
                "time.sleep(300)\n")
            arm = Path(td) / "arm"

            class Boom:
                n = 0

                def check(self):  # fine before Popen; after the runner announced itself, an unrelated error
                    self.n += 1
                    if self.n >= 2:
                        deadline = time.monotonic() + 10
                        while not (arm / "pid").exists() and time.monotonic() < deadline:
                            time.sleep(0.02)
                        raise ValueError("boom")
            pgid, gone = None, False
            try:
                with mock.patch.object(vdiff, "RUN_VFIO", stub):
                    with self.assertRaises(ValueError):
                        vdiff.run_vfio_arm("rust", ["0000:01:00.0"], "w", timeout=5, rombar_off=False, romfile=None,
                                           stock_kmods_dir=None, acpi_pr3=False, with_companions=False, modparams="",
                                           arm_dir=arm, flag=Boom())
                pgid = int((arm / "pid").read_text())
                with self.assertRaises(ProcessLookupError):  # the runner was its own session leader: its group is gone
                    os.killpg(pgid, 0)
                gone = True  # confirmed gone: its number may be reused by now, so nothing is signalled
            finally:
                if pgid is None:  # the assertion above failed before the pid was read: kill the group anyway
                    try:
                        pgid = int((arm / "pid").read_text())
                    except (OSError, ValueError):
                        pass
                if pgid and not gone:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_suite_verdict_alone_decides_with_identical_arms(self) -> None:
        # Both arms carry the same valid telemetry and the SAME summaries, so only `suite_failed` can fail the result.
        base = ("PASS smoke ok\n" + _smi_block("1530 MHz")
                + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n")
        ok = {"state": "passed", "passed": True}
        for name, tail, want in (("all true", '{"passed": true}\n{"passed": true}\n', True),
                                 ("false then true", '{"passed": false}\n{"passed": true}\n', False),
                                 ("null", '{"passed": null}\n', False)):
            with self.subTest(name):
                res = _compare(ok, base + tail, ok, base + tail)
                self.assertEqual(res["passed"], want)
                self.assertEqual(res["strict_diffs"], [])  # equal arms: the verdict is not a diff

    # ---- CLI guards: every test builds two valid, distinct arm captures and breaks exactly one thing ----
    def _arm(self, p: Path, name: str, driver: str, *, bdfs=("0000:01:00.0",), log_text=None, config=None, report_extra=None,
             log_sha=None):
        """A run directory as the runner writes it: report.json + serial.log. Returns (directory, log path)."""
        import hashlib
        d = p / name
        d.mkdir()
        log = d / "serial.log"
        log.write_text(log_text if log_text is not None else f"PASS smoke ok\n{name}\n")
        body = {"passed": True, "state": "passed", "driver": driver,
                "stock_module_version": "580.178.04" if driver == "stock" else None, "bdfs": list(bdfs),
        "stock": {"uvm_loaded": True} if driver == "stock" else None,
                "log_sha256": log_sha or hashlib.sha256(log.read_bytes()).hexdigest(),
                "config": {**_CFG, "modparams": "", **(config or {})}}
        body.update(report_extra or {})
        (d / "report.json").write_text(json.dumps(body))
        return d, log
    def _cli(self, args: list[str]) -> str:
        """Run main(); return stderr when it exits through ap.error / SystemExit, else ''."""
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                vdiff.main(args)
            except SystemExit as exc:
                return err.getvalue() or str(exc)
        return ""

    def _pair(self, p: Path, **kw):
        return self._arm(p, "s", "stock", **kw.get("s", {})), self._arm(p, "r", "rust", **kw.get("r", {}))

    def _co(self, s, r, *extra: str) -> list[str]:
        return ["--compare-only", "--stock-dir", str(s), "--rust-dir", str(r), *extra]
    def test_compare_only_cli_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(
                p,
                s=dict(log_text="PASS smoke ok\n" + _smi_block("1530 MHz")
                       + f"{vdiff.HWMON_START}\nnvidia:power1_average=12500000\nnvidia:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"),
                r=dict(log_text="PASS smoke ok\n" + _smi_block("1380 MHz")
                       + f"{vdiff.HWMON_START}\nnvdriver:power1_average=11200000\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"),
            )
            out = p / "o"
            self.assertEqual(vdiff.main(self._co(s, r, "--out-dir", str(out))), 0)
            rep = json.loads((out / "parity.json").read_text())
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["bdfs"], ["0000:01:00.0"])
            self.assertEqual(rep["hwmon_diff"]["value_diffs"],
                             [{"channel": "power1_average", "stock": "12500000", "rust": "11200000"}])
            self.assertEqual(out.stat().st_mode & 0o777, 0o700)
            self.assertIn("already exists", self._cli(self._co(s, r, "--out-dir", str(out))))  # every run is fresh
    def test_cli_missing_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, rl) = self._pair(p)
            rl.unlink()
            self.assertIn("cannot read report.json and serial.log", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))
    def test_cli_same_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(p)
            self.assertIn("same directory", self._cli(self._co(s, s, "--out-dir", str(p / "o"))))
            (p / "alias").symlink_to(s)
            self.assertIn("same directory", self._cli(self._co(s, p / "alias", "--out-dir", str(p / "o"))))
    def test_cli_different_gpus_and_explicit_bdf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(p, r=dict(bdfs=("0000:02:00.0",)))
            self.assertIn("different GPUs", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(p)
            self.assertIn("does not match the captured bdfs",
                          self._cli(self._co(s, r, "--bdf", "0000:09:00.0", "--out-dir", str(p / "o"))))

    def test_cli_driver_roles_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            s, _ = self._arm(p, "s", "stock")
            r, _ = self._arm(p, "r", "stock")
            self.assertIn("driver='rust'", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))
            r2, _ = self._arm(p, "r2", "rust")
            body = json.loads((r2 / "report.json").read_text())
            body.pop("driver")
            (r2 / "report.json").write_text(json.dumps(body))
            self.assertIn("driver='rust'", self._cli(self._co(s, r2, "--out-dir", str(p / "o"))))
    def test_cli_log_must_match_report_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, rl) = self._pair(p)
            rl.write_text("PASS replaced\n")  # a different run's log under the report's name
            self.assertIn("log_sha256", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))

    def test_cli_arms_must_share_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(p, r=dict(config={"cmd": "other", "modparams": ""}))
            self.assertIn("same experiment", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))

    def test_run_vfio_arm_accepts_only_its_own_final_report(self) -> None:
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref, _ = self._arm(p, "ref", "stock")
            args = dict(timeout=1, rombar_off=False, romfile=None, stock_kmods_dir=None, acpi_pr3=False,
                        with_companions=False, modparams="")

            def child(state, *, driver="stock"):
                def run(cmd, **k):
                    d = Path(cmd[cmd.index("--out-dir") + 1])
                    d.mkdir()
                    log = d / "serial.log"
                    log.write_text("PASS smoke ok\n")
                    body = {**json.loads((ref / "report.json").read_text()), "state": state, "driver": driver,
                            "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
                    (d / "report.json").write_text(json.dumps(body))
                    return _FakePopen(0 if state == "passed" else 3, "child out", "child err")
                return run

            def untouched(cmd, **k):
                return _FakePopen(2, "", "refused at validation")
            for i, (name, side) in enumerate((("the runner wrote nothing", untouched),
                                              ("refused state", child("refused")),
                                              ("wrong driver", child("passed", driver="rust")))):
                with self.subTest(name), mock.patch.object(vdiff.subprocess, "Popen", side_effect=side):
                    with self.assertRaises(RuntimeError) as cm:
                        vdiff.run_vfio_arm("stock", ["0000:01:00.0"], "true", arm_dir=p / f"arm{i}", **args)
                if side is untouched:
                    self.assertIn("refused at validation", str(cm.exception))
                    self.assertIn("rc=2", str(cm.exception))
            with mock.patch.object(vdiff.subprocess, "Popen", side_effect=child("passed")):
                got, _ = vdiff.run_vfio_arm("stock", ["0000:01:00.0"], "true", arm_dir=p / "ok", **args)
            self.assertEqual(got["state"], "passed")
    def test_cli_refuses_non_final_and_missing_stock_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            kw = dict(report_extra={"state": "refused", "error": "unbind refused"})
            (s, _), (r, _) = self._pair(p, s=kw, r=kw)
            self.assertIn("unbind refused", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))
            s2, _ = self._arm(p, "s2", "stock", report_extra={"stock_module_version": None})
            r2, _ = self._arm(p, "r2", "rust")
            self.assertIn("stock_module_version", self._cli(self._co(s2, r2, "--out-dir", str(p / "o"))))

    def test_every_recorded_input_must_match_between_the_arms(self) -> None:
        base = {"cmd": "w", "modparams": "", "romfile": True, "romfile_sha256": "a" * 64, "kernel_sha256": "b" * 64, "userspace": "f" * 64,
                "tree": {**_TREE, "diff_sha256": "c" * 64}, "cpu_effective": "host", "hole64_gb": 64, "pcie_switch": False}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            s, _ = self._arm(p, "s", "stock", config=base)
            same, _ = self._arm(p, "same", "rust", config=base)
            self.assertEqual(self._cli(self._co(s, same, "--out-dir", str(p / "o0"))), "")  # the baseline itself is valid
            for i, (key, other) in enumerate((("romfile_sha256", "d" * 64), ("kernel_sha256", "d" * 64),
                                              ("tree", {**_TREE, "diff_sha256": "e" * 64}), ("userspace", "e" * 64), ("cpu_effective", "max"),
                                              ("hole64_gb", 128), ("pcie_switch", True))):
                r, _ = self._arm(p, f"r{i}", "rust", config={**base, key: other})
                err = self._cli(self._co(s, r, "--out-dir", str(p / "o")))
                self.assertIn("same experiment", err, key)
                self.assertIn(f"'config.{key}'", err, key)  # the difference named, not some other problem with the baseline
    def test_comparison_with_no_recognised_workload_evidence_fails(self) -> None:
        base = (f"{vdiff.SMI_XML_START}\n<nvidia_smi_log><driver_version>580.178.04</driver_version><gpu id=\"g0\"><x>1</x></gpu></nvidia_smi_log>\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"
                f"{vdiff.HWMON_START}\nnvdriver:temp1_input=1\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n")
        ok = {"state": "passed", "passed": True}
        res = _compare(ok, base, ok, base)  # nothing but telemetry: proves nothing
        self.assertFalse(res["passed"])
        self.assertTrue(any(d["field"].startswith("workload_evidence") for d in res["strict_diffs"]))
        with_checks = base + "PASS stage_a ok\n"
        self.assertFalse(_compare(ok, with_checks, ok, base)["passed"])  # one side has none
        self.assertTrue(_compare(ok, with_checks, ok, with_checks)["passed"])

    def test_smoke_script_output_forms_are_recognised(self) -> None:
        # The literal statements printed by tools/vm/ga10x_cuda_smoke.py.
        ok = ("DEVICE: NVIDIA RTX sm_89 vram_mib=8188\nVEC_ADD_D2D_EVENT: OK elapsed_ms=0.123\nATOMIC_SUM: OK count=4096\n"
              "PINNED_HOST_ASYNC: OK\nMULTIPROC_2X: OK [(1, 'OK'), (2, 'OK')]\nGA10X_CUDA_SMOKE_PASS\n")
        got = vdiff.parse_workload_summary(ok)
        self.assertEqual(got["counts"], {"pass": 4 + 1, "fail": 0, "skip": 0})
        self.assertEqual(got["checks"]["ATOMIC_SUM"], {"status": "PASS", "detail": "count=4096"})
        bad = vdiff.parse_workload_summary("ATOMIC_SUM: OK count=1\nGA10X_CUDA_SMOKE_FAIL: multiproc failed: []\n")
        self.assertEqual(bad["checks"]["GA10X_CUDA_SMOKE_FAIL"]["status"], "FAIL")
        tele = _smi_block("1530 MHz") + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        okt = ok + tele
        self.assertTrue(_compare({"state": "passed", "passed": True}, okt, {"state": "passed", "passed": True}, okt)["passed"])
        self.assertFalse(_compare({"state": "passed", "passed": True}, okt, {"state": "passed", "passed": True}, okt + "GA10X_CUDA_SMOKE_FAIL: x\n")["passed"])

    def test_stock_baseline_must_be_580_178_04_unless_overridden(self) -> None:
        rep = {"state": "passed", "passed": True, "driver": "stock", "stock_module_version": "610.1", "log_sha256": __import__("hashlib").sha256(b"").hexdigest()}
        with self.assertRaises(ValueError) as cm:
            vdiff.check_report_binding(rep, b"", "stock")
        self.assertIn("--allow-stock-version", str(cm.exception))
        vdiff.check_report_binding(rep, b"", "stock", allow_stock_version=True)
        vdiff.check_report_binding({**rep, "stock_module_version": "580.178.04"}, b"", "stock")

    def test_override_and_version_are_recorded_in_the_diff_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _sl), (r, _rl) = self._pair(p, s={"report_extra": {"stock_module_version": "610.1"}})
            self.assertIn("--allow-stock-version", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))
            self.assertEqual(self._cli(self._co(s, r, "--allow-stock-version", "--out-dir", str(p / "o"))), "")
            out = json.loads((p / "o/parity.json").read_text())
            self.assertEqual((out["stock_module_version"], out["stock_version_override"]), ("610.1", True))
    def test_runner_outcome_table_over_state_phase_children_exit_and_signal(self) -> None:
        import itertools
        kid = [{"role": "qemu", "pid": 5, "holds_lock": True}]
        n = 0
        for state, phase, kids, rc, sig in itertools.product(
                (None, "started", "errored", "interrupted", "passed", "failed", "refused", "timed_out"),
                (None, "prepare", "hardware"), ([], kid), (None, 0, 1, 130, -9), (None, 2)):
            rep = None if state is None else {"state": state, "passed": state == "passed", "phase": phase, "live_children": kids}
            if rep is None:
                want = "interrupted" if sig is not None and rc == 128 + sig else "error"
            elif kids:
                want = "live"
            elif state in ("passed", "failed"):
                want = "final"
            elif state == "interrupted":
                want = "interrupted"
            elif state == "started" and phase == "hardware":
                want = "live_unknown"
            elif state == "started" and sig is not None and rc == 128 + sig:
                want = "interrupted"
            else:
                want = "error"
            self.assertEqual(vdiff.runner_outcome(rep, rc, sig), want, (rep, rc, sig))
            n += 1
        self.assertEqual(n, 8 * 3 * 2 * 5 * 2)
        # a message can never change the decision
        rep = {"state": "errored", "phase": "hardware", "live_children": [], "error": "QEMU may still be running, PID 1"}
        self.assertEqual(vdiff.runner_outcome(rep, 1, None), "error")

    def test_interrupt_is_injected_at_each_point_and_the_runner_answer_decides(self) -> None:
        import signal as sg
        rvg = vdiff._rvg()
        with tempfile.TemporaryDirectory() as td:
            arm = Path(td) / "arm"
            rep = arm / "report.json"
            args = dict(timeout=1, rombar_off=False, romfile=None, stock_kmods_dir=None, acpi_pr3=False,
                        with_companions=False, modparams="", arm_dir=arm)
            calls: list = []

            def make(answer, stuck=False, rc=130):
                class Child:
                    pid = 7
                    returncode = None

                    def __init__(self, cmd, **k):
                        self.n = 0
                        self.k = k

                    def communicate(self, timeout=None):
                        self.n += 1
                        if self.n == 1:  # first poll pass: nothing yet, the flag is set meanwhile
                            flag.signum = sg.SIGINT
                            raise vdiff.subprocess.TimeoutExpired("x", timeout)
                        if self.n == 2 and timeout == rvg.RUNNER_STOP_MAX_S:  # the post-forward wait
                            if stuck:
                                raise vdiff.subprocess.TimeoutExpired("x", timeout)
                            if answer:
                                arm.mkdir(exist_ok=True)
                                rep.write_text(json.dumps(answer))
                            self.returncode = rc
                        return "", "runner stderr: boom"

                    def poll(self):
                        return self.returncode

                    def send_signal(self, n):
                        calls.append(("sig", n))

                    def kill(self):
                        calls.append(("kill",))  # the parent must never call this
                return Child
            ph: dict[str, bool] = {}
            qemu99 = [{"role": "qemu", "pid": 99, "holds_lock": True}]
            for name, answer, stuck, rc, exc_type, needle in (
                ("runner says interrupted", {"state": "interrupted", "phase": "hardware", "live_children": []}, False, 130,
                 rvg.Interrupted, ""),
                ("final state with a live child: the field decides", {"state": "errored", "phase": "hardware", "live_children": qemu99},
                 False, 1, rvg.QemuStillRunning, "qemu PID 99"),
                ("a stuck host step is a live child: errored with its PID, never relabelled interrupted",
                 {"state": "errored", "phase": "hardware", "live_children": [{"role": "host_step", "pid": 55, "holds_lock": True}],
                  "error": "host step stuck in the kernel, PIDs [55] (echo x > unbind)"},
                 False, 1, rvg.QemuStillRunning, "host_step PID 55"),
                ("text says QEMU is alive but no field does: not decided by text",
                 {"state": "errored", "phase": "hardware", "live_children": [], "error": "QEMU may still be running, PID 99"},
                 False, 1, RuntimeError, "PID 99"),
                ("no report and the forwarded signal's exit status (F2)", None, False, 130, rvg.Interrupted, ""),
                ("started in prepare and the forwarded signal's exit status", {"state": "started", "phase": "prepare",
                 "live_children": []}, False, 130, rvg.Interrupted, ""),
                ("no report, other exit status", None, False, 1, RuntimeError, "no report"),
                ("runner still alive after the wait", None, True, None, rvg.QemuStillRunning,
                 "runner PID 7 is still running (it may hold the GPU lock and QEMU)"),
                ("runner died in the hardware phase with only started", {"state": "started", "phase": "hardware",
                 "live_children": []}, False, -9, rvg.QemuStillRunning, "may still be running"),
                ("runner died after listing its QEMU", {"state": "started", "phase": "hardware", "live_children": qemu99},
                 False, -9, rvg.QemuStillRunning, "qemu PID 99"),
                ("runner message and stderr are carried over", {"state": "errored", "phase": "hardware", "live_children": [],
                 "error": "bind failed"}, False, 1, RuntimeError, "bind failed"),
            ):
                with self.subTest(name):
                    calls.clear()
                    ph.clear()
                    shutil.rmtree(arm, ignore_errors=True)
                    flag = rvg.SignalFlag()
                    child = make(answer, stuck, rc)
                    with mock.patch.object(vdiff.subprocess, "Popen", child):
                        with self.assertRaises(exc_type) as cm:
                            vdiff.run_vfio_arm("rust", ["0000:01:00.0"], "true", flag=flag, phase=ph, **args)
                    self.assertEqual(calls[0], ("sig", sg.SIGINT))
                    self.assertNotIn(("kill",), calls)  # no parent KILL, ever
                    self.assertEqual(calls.count(("sig", sg.SIGINT)), 1)
                    self.assertEqual(len(calls), 1)  # and no second signal after a spent stop wait
                    if not stuck and not isinstance(cm.exception, rvg.Interrupted):
                        self.assertIn("boom", str(cm.exception))  # the runner's stderr is carried over
                    if exc_type is rvg.QemuStillRunning and not stuck:
                        self.assertEqual(cm.exception.pid, 99 if "99" in needle else 55 if "55" in needle else 7)
                    self.assertTrue(ph["guest"])
                    self.assertIn(needle, str(cm.exception))
            # a signal already recorded before the runner exists: no runner is started at all
            flag = rvg.SignalFlag()
            flag.signum = sg.SIGTERM
            with mock.patch.object(vdiff.subprocess, "Popen") as popen:
                with self.assertRaises(rvg.Interrupted):
                    vdiff.run_vfio_arm("rust", ["0000:01:00.0"], "true", flag=flag, phase={}, **args)
            popen.assert_not_called()
        self.assertGreater(rvg.RUNNER_STOP_MAX_S, rvg.QEMU_TERM_WAIT_S + rvg.QEMU_KILL_WAIT_S)

    def test_stock_arm_asks_the_runner_to_check_the_version_in_its_host_phase(self) -> None:
        seen = {}

        def pop(cmd, **k):
            seen["cmd"] = cmd
            raise OSError("stop here")
        for allow in (False, True):
            with mock.patch.object(vdiff.subprocess, "Popen", pop), self.assertRaises(OSError):
                vdiff.run_vfio_arm("stock", ["0000:01:00.0"], "true", timeout=1, rombar_off=False, romfile=None,
                                   stock_kmods_dir=None, acpi_pr3=False, with_companions=False, modparams="",
                                   arm_dir=Path("/nonexistent/arm"), allow_stock_version=allow)
            self.assertEqual("--expect-stock-version" in seen["cmd"], not allow)
            self.assertNotIn("--require-uvm", seen["cmd"])  # custom workload: a source without UVM is allowed
            self.assertEqual(seen["cmd"][seen["cmd"].index("--out-dir") + 1], "/nonexistent/arm")
            for gone in ("--run-id", "--report-out", "--log-out"):
                self.assertNotIn(gone, seen["cmd"])

    def test_parity_report_states_after_the_first_arm(self) -> None:
        rvg = vdiff._rvg()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o.json"

            def after_arm_one():
                raise RuntimeError("second arm failed")
            ph = {"guest": True}
            with self.assertRaises(RuntimeError):
                rvg.run_lifecycle(out, "i", {}, after_arm_one, phase=ph, tool="vfio_parity_diff")
            self.assertEqual(json.loads(out.read_text())["state"], "errored")  # never refused once an arm ran

    def test_arm_with_only_skips_proves_nothing(self) -> None:
        tele = _smi_block("1530 MHz") + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        skip = "SKIP everything no cubin\n" + tele
        good = "PASS smoke ok\n" + tele
        ok = {"state": "passed", "passed": True}
        res = _compare(ok, skip, ok, skip)
        self.assertFalse(res["passed"])
        self.assertIn("nothing was exercised", json.dumps(res))
        self.assertFalse(_compare(ok, good, ok, skip)["passed"])
        self.assertTrue(_compare(ok, good, ok, good)["passed"])

    def test_smi_gpu_ids_name_the_devices_and_must_match_be_present_and_unique(self) -> None:
        ok = {"state": "passed", "passed": True}
        def log(attr: str, n: int = 1) -> str:
            blk = _smi_block("1530 MHz")
            gpu = blk[blk.index("<gpu"):blk.index("</gpu>") + len("</gpu>")]
            gpu = gpu.replace(gpu[:gpu.index(">") + 1], f"<gpu{attr}>", 1)
            return "PASS a\n" + blk.replace(blk[blk.index("<gpu"):blk.index("</gpu>") + 6], gpu * n)
        base = log(' id="00000000:00:04.0"')
        self.assertTrue(_compare(ok, base, ok, base)["passed"])
        other = _compare(ok, base, ok, log(' id="00000000:00:05.0"'))      # same child fields, different device
        self.assertFalse(other["passed"])
        self.assertTrue(any(d["field"].startswith("smi.gpus.00000000:00:0") for d in other["strict_diffs"]))
        for bad in (log(""), log(' id=""'), log(' id="00000000:00:04.0"', 2)):    # missing, empty, duplicated: refused even if equal
            res = _compare(ok, bad, ok, bad)
            self.assertFalse(res["passed"])
            self.assertTrue(any(d["field"].startswith("smi.gpu_id.") for d in res["strict_diffs"]))

    @staticmethod
    def _two_gpu_log(entries, *, before: str = "") -> str:
        xml = "<nvidia_smi_log><driver_version>580.178.04</driver_version>" + "".join(
            f'<gpu id="{i}"><product_name>{n}</product_name></gpu>' for i, n in entries) + "</nvidia_smi_log>"
        return f"PASS a ok\n{before}{vdiff.SMI_XML_START}\n{xml}\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"

    def _cmp2(self, stock_log, rust_log, *, bdfs=("0000:01:00.0", "0000:02:00.0")):
        rep = {"state": "passed", "passed": True, "bdfs": list(bdfs), "config": dict(_CFG), "stock": {"uvm_loaded": True}}
        hw = (f"{vdiff.HWMON_START}\n" + "".join(f"nvdriver@{b}:temp1_input=1\n" for b in bdfs)
              + f"{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n")  # a probe tags each reading with its GPU
        return _ca(dict(rep), stock_log.rstrip("\n") + "\n" + hw, dict(rep), rust_log.rstrip("\n") + "\n" + hw)

    def test_smi_gpus_are_matched_by_id_one_per_selected_card_and_only_from_the_probe_block(self) -> None:
        a, b = ("00000000:01:00.0", "A"), ("00000000:02:00.0", "B")
        base = self._two_gpu_log([a, b])
        self.assertTrue(self._cmp2(base, base)["passed"])
        reordered = self._two_gpu_log([b, a])  # same cards, XML order differs: still the same experiment
        self.assertTrue(self._cmp2(base, reordered)["passed"])
        swapped_names = self._two_gpu_log([("00000000:01:00.0", "B"), ("00000000:02:00.0", "A")])
        self.assertFalse(self._cmp2(base, swapped_names)["passed"])  # ids pair up the cards: their contents differ
        other_id = self._two_gpu_log([a, ("00000000:03:00.0", "B")])
        res = self._cmp2(base, other_id)
        self.assertFalse(res["passed"])
        self.assertTrue(any(d["field"].startswith("smi.gpus.00000000:0") for d in res["strict_diffs"]))
        one = self._two_gpu_log([a])  # one SMI GPU for two selected cards, in BOTH arms
        res = self._cmp2(one, one)
        self.assertFalse(res["passed"])
        self.assertTrue({"smi.coverage.stock", "smi.coverage.rust"} <= {d["field"] for d in res["strict_diffs"]})
        dup = self._two_gpu_log([a, a])
        self.assertFalse(self._cmp2(dup, dup)["passed"])
        # an empty probe block must not fall back to XML the workload printed earlier
        printed = base.split(vdiff.SMI_XML_START)[1].split(vdiff.SMI_XML_END)[0]  # valid XML, but printed by the workload
        empty = f"PASS a ok\n{printed}\n{vdiff.SMI_XML_START}\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"
        res = self._cmp2(empty, empty)
        self.assertFalse(res["passed"])
        self.assertTrue(any(d["field"] == "smi" for d in res["strict_diffs"]))
        no_markers = self._two_gpu_log([a, b]).replace(vdiff.SMI_XML_START, "").replace(vdiff.SMI_XML_END, "")
        self.assertFalse(self._cmp2(no_markers, no_markers)["passed"])

    def test_a_report_with_repo_rw_present_and_not_false_is_refused_everywhere(self) -> None:
        ok = {"state": "passed", "passed": True}
        log = "PASS a ok\n" + _smi_block("1 MHz")
        for where in ("report", "config"):
            for val in (True, None, 0, "false", 1):
                def full(r, where=where, val=val):
                    rep = {"bdfs": ["0000:01:00.0"], "config": dict(_CFG), "stock": {"uvm_loaded": True}, **r}
                    (rep if where == "report" else rep["config"])["repo_rw"] = val
                    return rep
                res = _ca(full(ok), log, {"bdfs": ["0000:01:00.0"], "config": dict(_CFG), "stock": {"uvm_loaded": True}, **ok}, log)
                self.assertFalse(res["passed"], (where, val))
                self.assertTrue(any("repo_rw" in d["field"] for d in res["strict_diffs"]), (where, val))
        both = {"bdfs": ["0000:01:00.0"], "config": {**_CFG, "repo_rw": True}, "stock": {"uvm_loaded": True}, **ok}  # identical, so only the rule itself can refuse
        res = _ca(both, log, both, log)
        self.assertFalse(res["passed"])
        self.assertTrue(any(d["field"].startswith("config.repo_rw.") for d in res["strict_diffs"]))
        clean = {"bdfs": ["0000:01:00.0"], "config": {**_CFG, "repo_rw": False}, "stock": {"uvm_loaded": True}, **ok}  # an explicit false is the old read-only run
        self.assertTrue(_ca(clean, log, clean, log)["passed"])
        with tempfile.TemporaryDirectory() as td:  # --compare-only goes through the same function
            p = Path(td)
            (s, _sl), (r, _rl) = self._pair(p)
            rep = json.loads((s / "report.json").read_text())
            rep["config"]["repo_rw"] = True
            (s / "report.json").write_text(json.dumps(rep))
            self.assertIn("repo_rw", self._cli(self._co(s, r, "--out-dir", str(p / "o"))))

    def test_a_value_unknown_or_missing_in_both_arms_is_not_the_same_experiment(self) -> None:
        ok = {"state": "passed", "passed": True}
        log = "PASS a ok\n" + _smi_block("1 MHz")
        def cmp_with(**cfg):
            c = {**_CFG, **cfg}
            rep = {"bdfs": ["0000:01:00.0"], "config": c, "stock": {"uvm_loaded": True}, **ok}
            return _ca(dict(rep), log, dict(rep), log)
        self.assertTrue(cmp_with()["passed"])
        for k, bad in (("kernel_sha256", None), ("ignored_inputs", {"a": None}), ("host_userspace", {"/usr/bin/nvidia-smi": None}),
                       ("host_firmware", {"x": None}), ("guest_devices", []), ("cmd", ""), ("tree", {}), ("romfile", "/r.rom")):
            res = cmp_with(**{k: bad})
            self.assertFalse(res["passed"], k)
            self.assertTrue(any(k in d["field"] for d in res["strict_diffs"]), k)
        for k in ("kernel_sha256", "host_firmware", "guest_devices", "ignored_inputs", "host_userspace"):  # key absent in both
            c = {x: v for x, v in _CFG.items() if x != k}
            rep = {"bdfs": ["0000:01:00.0"], "config": c, "stock": {"uvm_loaded": True}, **ok}
            self.assertFalse(_ca(dict(rep), log, dict(rep), log)["passed"], k)

    def test_arms_that_differ_in_pass_audio_are_not_the_same_experiment(self) -> None:
        log = "PASS a ok\n" + _smi_block("1 MHz")
        mk = lambda audio: {"bdfs": ["0000:01:00.0"], "config": {**_CFG, "pass_audio": audio}, "stock": {"uvm_loaded": True},  # noqa: E731
                            "state": "passed", "passed": True}
        self.assertTrue(_ca(mk(True), log, mk(True), log)["passed"])
        res = _ca(mk(True), log, mk(False), log)
        self.assertFalse(res["passed"])
        self.assertIn("config.pass_audio", [d["field"] for d in res["strict_diffs"]])

    def test_a_failed_check_is_never_masked_by_a_later_pass_of_the_same_name_in_either_order(self) -> None:
        for order in (("FAIL cuda_vec_add GPU0", "PASS cuda_vec_add GPU1"), ("PASS cuda_vec_add GPU0", "FAIL cuda_vec_add GPU1")):
            log = "\n".join(order) + "\n" + _smi_block("1 MHz")  # equal SMI data, both reports say passed
            res = _compare({"state": "passed", "passed": True}, log, {"state": "passed", "passed": True}, log)
            self.assertFalse(res["passed"], order)

    def test_run_vfio_arm_forwards_every_experiment_flag_and_starts_its_own_session(self) -> None:
        seen = {}

        def pop(cmd, **k):
            seen["cmd"], seen["kw"] = cmd, k
            raise OSError("stop here")
        with mock.patch.object(vdiff.subprocess, "Popen", pop), self.assertRaises(OSError):
            vdiff.run_vfio_arm("stock", ["0000:01:00.0", "0000:02:00.0"], "WL", timeout=7, rombar_off=True, romfile="/r.rom",
                               stock_kmods_dir="/k", acpi_pr3=True, with_companions=True, modparams="a=1", pass_audio=True,
                               arm_dir=Path("/nonexistent/arm"))
        c = seen["cmd"]
        for flag in ("--rombar-off", "--acpi-pr3", "--with-companions", "--pass-audio"):
            self.assertIn(flag, c)
        for flag, val in (("--romfile", "/r.rom"), ("--stock-kmods-dir", "/k"), ("--modparams", "a=1"), ("--timeout", "7"),
                          ("--cmd", "WL"), ("--driver", "stock")):
            self.assertEqual(c[c.index(flag) + 1], val, flag)
        self.assertEqual([c[i + 1] for i, x in enumerate(c) if x == "--bdf"], ["0000:01:00.0", "0000:02:00.0"])
        self.assertIs(seen["kw"].get("start_new_session"), True)

    def test_run_dir_reads_refuse_fifos_and_links_without_waiting(self) -> None:
        import signal as sg
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            os.mkfifo(d / "report.json")
            (d / "real").write_text("{}")
            (d / "serial.log").symlink_to(d / "real")
            old = sg.signal(sg.SIGALRM, lambda *a: (_ for _ in ()).throw(AssertionError("blocked on a FIFO")))
            sg.alarm(10)
            try:
                with self.assertRaises(OSError):
                    vdiff.read_run_dir(d)
                self.assertIsNone(vdiff._read_report(d / "report.json"))
                (d / "report.json").unlink()
                (d / "report.json").write_text("{}")
                with self.assertRaises(OSError):  # a symlinked serial.log is not followed
                    vdiff.read_run_dir(d)
            finally:
                sg.alarm(0)
                sg.signal(sg.SIGALRM, old)

    def test_compare_only_refuses_a_report_that_is_not_an_object(self) -> None:
        for junk in ("[]", "null", "7", '"x"', "[{}]"):
            for side in ("stock", "rust"):
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td)
                    (s, _sl), (r, _rl) = self._pair(p)
                    (s if side == "stock" else r).joinpath("report.json").write_text(junk)
                    msg = self._cli(self._co(s, r, "--out-dir", str(p / "o")))
                    self.assertNotIn("Traceback", msg)
                    self.assertTrue(msg, (junk, side))  # argparse refusal (exit 2), not an AttributeError

    def test_a_verdict_must_be_final_boolean_and_agree_with_its_state(self) -> None:
        import hashlib
        bad = [{"state": "failed", "passed": True}, {"state": "passed", "passed": False},   # both mismatch directions
               {"state": "passed", "passed": "false"}, {"state": "passed", "passed": 1}, {"state": "failed", "passed": 0},
               {"state": "passed"}, {"passed": True}, {"state": "failed"}, {"state": None, "passed": True},
               {"state": 7, "passed": True}, {"state": ["passed"], "passed": True}]
        good = {"state": "passed", "passed": True}
        self.assertIsNone(vdiff.verdict_problem(good))
        self.assertIsNone(vdiff.verdict_problem({"state": "failed", "passed": False}))
        self.assertIsNotNone(vdiff.verdict_problem([]))
        tele = "PASS a\n" + _smi_block("1530 MHz")  # otherwise equal arms with telemetry: only the verdict can fail them
        self.assertTrue(_compare(good, tele, good, tele)["passed"])
        for rep in bad:
            self.assertIsNotNone(vdiff.verdict_problem(rep), rep)
            full = {**rep, "driver": "rust", "log_sha256": hashlib.sha256(b"").hexdigest()}
            with self.assertRaises(ValueError, msg=rep):                # reader 1: the --compare-only / live binding
                vdiff.check_report_binding(full, b"", "rust")
            res = _compare(rep, tele, good, tele)                       # reader 2: the verdict arithmetic, either arm
            self.assertFalse(res["passed"], rep)
            self.assertTrue(any(d["field"] == "report.stock" for d in res["strict_diffs"]), rep)
            self.assertFalse(_compare(good, tele, rep, tele)["passed"], rep)
            self.assertEqual(vdiff.runner_outcome({**rep, "phase": "hardware", "live_children": []}, 0, None)   # reader 3
                             if rep.get("state") in ("passed", "failed") else "error", "error", rep)
        for st, ps in (("passed", True), ("failed", False)):            # a failed verdict stays readable but never passes
            self.assertEqual(vdiff.runner_outcome({"state": st, "passed": ps, "live_children": []}, 0, None), "final")
        failed = _compare({"state": "failed", "passed": False}, tele, good, tele)
        self.assertFalse(failed["passed"])

    def test_non_verdict_states_are_refused(self) -> None:
        import hashlib
        for st in ("errored", "timed_out", "interrupted", "refused", "started"):
            rep = {"state": st, "driver": "rust", "log_sha256": hashlib.sha256(b"").hexdigest()}
            with self.assertRaises(ValueError, msg=st):
                vdiff.check_report_binding(rep, b"", "rust")

    def test_explicit_fail_in_either_arm_invalidates_result(self) -> None:
        tele = _smi_block("1530 MHz") + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        ok = {"state": "passed", "passed": True}
        self.assertTrue(_compare(ok, "PASS c ok\n" + tele, ok, "PASS c ok\n" + tele)["passed"])  # control
        for stock, rust in (("FAIL c bad\n", "PASS c ok\n"), ("PASS c ok\n", "FAIL c bad\n"),
                            ("FAIL c bad\n", "FAIL c bad\n")):  # both arms failing the same check is not parity
            with self.subTest(stock=stock):
                res = _compare(ok, stock + tele, ok, rust + tele)
                self.assertFalse(res["passed"])
                self.assertTrue(res["check_regressions"])  # the workload verdict, not missing telemetry

    def test_every_failed_suite_summary_fails_with_otherwise_passing_artifacts(self) -> None:
        base = ("PASS smoke ok\n" + _smi_block("1530 MHz")
                + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=41000\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n")
        good = base + '{"passed": true, "n": 1}\n{"passed": true, "n": 2}\n'
        bad = base + '{"passed": false, "n": 1}\n{"passed": true, "n": 2}\n'
        ok = {"state": "passed", "passed": True}
        self.assertTrue(_compare(ok, good, ok, good)["passed"])
        self.assertFalse(_compare(ok, good, ok, bad)["passed"])
        self.assertFalse(_compare(ok, bad, ok, good)["passed"])

    def test_repeated_smi_elements_do_not_crash_telemetry(self) -> None:
        xml = SAMPLE_SMI_XML.format(driver_version="580", reserved="1 MiB", temp="1 C", power="1 W")
        xml = xml.replace("</gpu>", "<fb_memory_usage><total>1 MiB</total></fb_memory_usage>"
                          "<gpu_power_readings><power_draw>2 W</power_draw></gpu_power_readings></gpu>")
        smi = vdiff.parse_nvidia_smi_xml(xml)
        m = vdiff.extract_telemetry_metrics(smi, {}, {}, "")
        self.assertEqual(m["total_vram_mib"], 8188.0)

    def test_failed_hwmon_read_is_not_a_captured_value(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dir with space ") as td:
            hw = Path(td) / "hwmon0"
            hw.mkdir()
            (hw / "name").write_text("nvdriver\n")
            (hw / "temp1_input").mkdir()  # readable path whose cat fails (EISDIR), like ENODATA
            (hw / "temp2_input").write_text("41000\n")
            stub = Path(td) / "dmesg"
            stub.write_text("#!/bin/sh\nexit 0\n")
            stub.chmod(0o755)
            cmd = _no_host(vdiff.build_guest_probe_command("true").replace("nvidia-smi -q -x", "true"), td)
            env = {**os.environ, "PATH": f"{td}:{os.environ['PATH']}"}
            r = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, env=env, timeout=60)
            chans = vdiff.parse_hwmon_block(vdiff.extract_block(r.stdout, vdiff.HWMON_START, vdiff.HWMON_END) or "")
            (dev,) = chans.values()
            self.assertEqual(list(dev), ["temp2_input"])


def _smi_block(sm_clock: str) -> str:
    xml = SAMPLE_SMI_XML.format(driver_version="580.178.04", reserved="260 MiB", temp="41 C", power="12.50 W")
    xml = xml.replace("</gpu>", f"  <clocks><sm_clock>{sm_clock}</sm_clock></clocks>\n  </gpu>")
    return f"{vdiff.SMI_XML_START}\n{xml}\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"


class ReviewRoundTests(unittest.TestCase):
    """Reviewer round of PR 1016: power fallbacks, volatile siblings, probe failure reasons, input refusals."""
    _cli = VfioParityDiffTests._cli
    _arm = VfioParityDiffTests._arm
    _pair = VfioParityDiffTests._pair
    _co = VfioParityDiffTests._co
    OK = {"state": "passed", "passed": True}

    def test_power_reading_falls_through_na_and_reads_the_dtd_tags(self) -> None:
        self.assertEqual(vdiff._power_w({"power_draw": "N/A", "average_power_draw": "12.50 W"}), 12.5)
        self.assertEqual(vdiff._power_w({"power_draw": "N/A", "average_power_draw": "N/A", "instant_power_draw": "9 W"}), 9.0)
        self.assertIsNone(vdiff._power_w({"power_draw": "N/A", "average_power_draw": "N/A"}))
        xml = SAMPLE_SMI_XML.format(driver_version="580", reserved="1 MiB", temp="1 C", power="1 W").replace(
            "<average_power_draw>1 W</average_power_draw>", "<average_power_draw>N/A</average_power_draw>").replace(
            "<instant_power_draw>N/A</instant_power_draw>", "<instant_power_draw>7.25 W</instant_power_draw>")
        m = vdiff.extract_telemetry_metrics(vdiff.parse_nvidia_smi_xml(xml), {}, {}, "")
        self.assertEqual(m["power_draw_w"], 7.25)

    def test_module_and_memory_power_readings_are_volatile_siblings(self) -> None:
        def log(state: str, w: str) -> str:
            xml = SAMPLE_SMI_XML.format(driver_version="580.178.04", reserved="260 MiB", temp="41 C", power="12 W").replace(
                "</gpu>", f"<module_power_readings><power_state>{state}</power_state><average_power_draw>{w}"
                f"</average_power_draw><instant_power_draw>{w}</instant_power_draw></module_power_readings>"
                f"<gpu_memory_power_readings><average_power_draw>{w}</average_power_draw>"
                f"<instant_power_draw>{w}</instant_power_draw></gpu_memory_power_readings></gpu>")
            return f"PASS a ok\n{vdiff.SMI_XML_START}\n{xml}\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"
        res = _compare(self.OK, log("P0", "30 W"), self.OK, log("P8", "11 W"))
        self.assertTrue(res["passed"], res["strict_diffs"])
        self.assertTrue(any(d["field"].startswith("module_power_readings") or "module_power_readings" in str(d)
                            for d in res["volatile_deltas"]))
        res = _compare(self.OK, log("P0", "30 W"), self.OK, log("garbage", "11 W"))
        self.assertFalse(res["passed"])  # a non-P-state text is not a listed value

    def test_probe_bounds_its_reads_and_records_why_smi_is_empty(self) -> None:
        cmd = vdiff.build_guest_probe_command("true")
        self.assertIn("timeout 30 nvidia-smi -q -x", cmd)
        self.assertIn("timeout 5 cat", cmd)
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "dmesg"
            stub.write_text("#!/bin/sh\nexit 0\n")
            stub.chmod(0o755)
            env = {**os.environ, "PATH": f"{td}:{os.environ['PATH']}"}
            r = subprocess.run(["sh", "-c", _no_host(cmd.replace("nvidia-smi -q -x", "false"), td)], capture_output=True,
                               text=True, env=env, timeout=60)
        self.assertIn("NV_PARITY_SMI_RC=1", r.stdout)
        self.assertNotIn("NV_PARITY_SMI_RC", vdiff.extract_block(r.stdout, vdiff.SMI_XML_START, vdiff.SMI_XML_END))
        log = "PASS a ok\n" + _smi_block("1 MHz") + "NV_PARITY_SMI_RC=124\n"
        res = _compare(self.OK, log, self.OK, log)
        self.assertFalse(res["passed"])
        self.assertTrue(any(d["field"] == "smi.rc.stock" and "124" in d["problem"] for d in res["strict_diffs"]))

    def test_a_hung_hwmon_read_is_named_not_dropped(self) -> None:
        # whatever a staged `timeout` returns for an expired read (124, 143 from a TERM, or 0 with nothing printed),
        # a read that gave no complete value is counted; the quote in the directory name must not matter either
        for how in ("exit 124", "exit 143", "exit 0", "exit 1"):
            with self.subTest(how=how), tempfile.TemporaryDirectory(prefix='q"x') as td:
                hw = Path(td) / "hwmon0"
                hw.mkdir()
                (hw / "name").write_text("nvdriver\n")
                os.mkfifo(hw / "temp1_input")  # a read that blocks
                (hw / "temp2_input").write_text("41000\n")
                stub = Path(td) / "timeout"  # the real one would wait 5 s
                stub.write_text(f'#!/bin/sh\ncase "$3" in *temp1_input) {how};; esac\nshift\nexec "$@"\n')
                stub.chmod(0o755)
                (Path(td) / "dmesg").write_text("#!/bin/sh\nexit 0\n")  # never change the host console log level
                (Path(td) / "dmesg").chmod(0o755)
                env = {**os.environ, "PATH": f"{td}:{os.environ['PATH']}"}
                cmd = _no_host(vdiff.build_guest_probe_command("true").replace("nvidia-smi -q -x", "true"), td)
                r = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, env=env, timeout=60)
                # a read that fails at once (a channel answering -ENODATA) is no timeout: dropped, not counted
                self.assertIn(f"NV_PARITY_HWMON_TIMEOUTS={0 if how == 'exit 1' else 1}", r.stdout, how)
                self.assertIn("temp2_input=41000", r.stdout)  # the other channel is still captured
        log = "PASS a ok\n" + _smi_block("1 MHz") + _HW + "NV_PARITY_HWMON_TIMEOUTS=1\n"
        res = _compare(self.OK, log, self.OK, log)
        self.assertFalse(res["passed"])
        self.assertIn("hwmon.timeouts.stock", [d["field"] for d in res["strict_diffs"]])

    def test_power_deltas_use_one_field_both_arms_report(self) -> None:
        def xml(**p):
            return {"gpus": [{"gpu_id": "g", "gpu_power_readings": p}]}
        s_m = vdiff.extract_telemetry_metrics(xml(average_power_draw="12 W", instant_power_draw="20 W"), {}, {}, "")
        r_m = vdiff.extract_telemetry_metrics(xml(average_power_draw="N/A", instant_power_draw="20 W"), {}, {}, "")
        self.assertEqual((s_m["power_draw_w"], r_m["power_draw_w"]), (12.0, 20.0))  # each arm still shows its own reading
        self.assertEqual(vdiff._power_diff(s_m["power_fields"], r_m["power_fields"]), 0.0)  # not +8 W: instantaneous vs instantaneous
        self.assertIsNone(vdiff._power_diff({"average_power_draw": 12.0}, {"instant_power_draw": 20.0}))

    def test_a_config_of_the_wrong_type_is_refused(self) -> None:
        good = {"bdfs": ["0000:01:00.0"], "config": dict(_CFG)}
        for k, bad in (("cmd", ["x"]), ("host_userspace", "unknown")):
            rep = {**good, "config": {**_CFG, k: bad}}
            probs = vdiff.config_problems(rep, rep)  # equal malformed values in both arms must not pass
            self.assertIn(f"config.{k}.stock", [p["field"] for p in probs], k)
        self.assertEqual(vdiff.config_problems(good, good), [])

    def test_the_probe_status_is_the_last_record_and_booleans_stay_strict(self) -> None:
        log = "NV_PARITY_SMI_RC=0\nPASS a ok\n" + _smi_block("1 MHz") + _HW + "NV_PARITY_SMI_RC=3\n"  # a workload printed the first
        res = _compare(self.OK, log, self.OK, log)
        self.assertIn("smi.rc.stock", [d["field"] for d in res["strict_diffs"]])
        strict, vol = vdiff.diff_nested({"verified": True}, {"verified": 1}, prefix="x", volatile_fields={"verified"})
        self.assertEqual((len(strict), len(vol)), (1, 0))
        strict, vol = vdiff.diff_nested({"t_ms": True}, {"t_ms": 2}, prefix="x", volatile_fields={"t_ms"})
        self.assertEqual((len(strict), len(vol)), (1, 0))
        strict, vol = vdiff.diff_nested({"t_ms": 10}, {"t_ms": 12}, prefix="x", volatile_fields={"t_ms"})
        self.assertEqual((len(strict), len(vol)), (0, 1))

    def test_cr_cli_false_pass_classes_are_refused(self) -> None:
        self.assertIn("live children", vdiff.verdict_problem({**self.OK, "live_children": [{"role": "qemu", "pid": 5}]}))
        self.assertIsNone(vdiff.verdict_problem({**self.OK, "live_children": []}))
        self.assertEqual(vdiff.parse_workload_summary("GA10X_CUDA_SMOKE_PASS_COUNT=0\n")["checks"], {})
        self.assertTrue(vdiff.parse_workload_summary("GA10X_CUDA_SMOKE_PASS\n")["checks"])
        self.assertTrue(vdiff._has_unknown(["q35", None]))
        self.assertFalse(vdiff._has_unknown(["q35", "absent"]))
        log = "PASS a ok\n" + _smi_block("1 MHz") + _HW
        bad = {**_CFG, "host_userspace": {}}
        res = vdiff.compare_artifacts({**self.OK, "bdfs": ["0000:01:00.0"], "config": bad, "stock": {"uvm_loaded": True}}, log,
                                      {**self.OK, "bdfs": ["0000:01:00.0"], "config": bad}, log)
        self.assertIn("config.host_userspace.stock", [d["field"] for d in res["strict_diffs"]])
        err = vdiff._runner_error("live_unknown", "stock", mock.Mock(returncode=-9, pid=7), {"state": "started"}, "")
        self.assertEqual(err.children, [])  # the reaped runner is no live child

    def test_an_untagged_hwmon_channel_never_matches_one_of_several_cards(self) -> None:
        two = {**self.OK, "bdfs": ["0000:01:00.0", "0000:02:00.0"], "config": dict(_CFG), "stock": {"uvm_loaded": True}}
        smi = _smi_block("1 MHz")
        stock = "PASS a ok\n" + smi + f"{vdiff.HWMON_START}\nnvidia@0000:01:00.0:temp1_input=1\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        rust = "PASS a ok\n" + smi + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=1\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        res = vdiff.compare_artifacts(two, stock, {k: v for k, v in two.items() if k != "stock"}, rust)
        self.assertIn("hwmon.missing_in_rust", [d["field"] for d in res["strict_diffs"]])

    def test_a_missing_hwmon_block_or_a_class_change_is_not_a_pass(self) -> None:
        with_hw = "PASS a ok\n" + _smi_block("1 MHz") + _HW
        no_hw = "PASS a ok\n" + _smi_block("1 MHz")
        res = vdiff.compare_artifacts({**self.OK, "bdfs": ["0000:01:00.0"], "config": dict(_CFG), "stock": {"uvm_loaded": True}},
                                      no_hw, {**self.OK, "bdfs": ["0000:01:00.0"], "config": dict(_CFG)}, with_hw)
        self.assertFalse(res["passed"])
        self.assertIn("hwmon.block.stock", [d["field"] for d in res["strict_diffs"]])
        text = with_hw.replace("temp1_input=41000", "temp1_input=N/A")
        res = _compare(self.OK, with_hw, self.OK, text)
        self.assertFalse(res["passed"])
        self.assertIn("hwmon.value_class", [d["field"] for d in res["strict_diffs"]])

    def test_malformed_report_fields_are_refused_not_tracebacks(self) -> None:
        for extra in ({"bdfs": 5}, {"bdfs": ["../../x"]}, {"bdfs": [7]}, {"bdfs": []}):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                (s, _), (r, _) = self._pair(p, s=dict(report_extra=extra), r=dict(report_extra=extra))
                msg = self._cli(self._co(s, r, "--out-dir", str(p / "o")))
                self.assertIn("bdfs", msg)
                self.assertNotIn("Traceback", msg)
        self.assertIsNone(vdiff._diff("x", 1.0, 1))
        self.assertIsNone(vdiff._diff(True, 1.0, 1))
        res = _compare({**self.OK, "elapsed_ms": "slow"}, "PASS a ok\n" + _smi_block("1 MHz"), self.OK,
                       "PASS a ok\n" + _smi_block("1 MHz"))
        self.assertIsNone(res["perf_delta"]["elapsed_ms_diff"])
        rep = {**self.OK, "bdfs": ["0000:01:00.0"], "config": {**_CFG, "cmd": ["x"]}, "stock": {"uvm_loaded": False}}
        self.assertFalse(vdiff.uvm_problem(rep)[1] is None)

    def test_cli_refuses_an_empty_cmd_bad_bdf_and_options_a_comparison_ignores(self) -> None:
        self.assertIn("--cmd is empty", self._cli(["--cmd", ""]))
        for opt in ("--romfile", "--stock-kmods-dir", "--out-dir"):
            self.assertIn(f"{opt} is empty", self._cli([opt, "", "--cmd", "true"]))
        self.assertIn("--bdf", self._cli(["--bdf", "../../x", "--cmd", "true"]))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (s, _), (r, _) = self._pair(p)
            msg = self._cli(self._co(s, r, "--cmd", "true", "--acpi-pr3", "--out-dir", str(p / "o")))
            self.assertIn("--cmd, --acpi-pr3", msg)


class FinalRoundTests(unittest.TestCase):
    def test_an_unknown_tree_field_is_refused_even_when_both_arms_say_the_same(self) -> None:
        for field in vdiff.TREE_FIELDS:
            tree = {**_TREE, field: "unknown"}
            rep = {"bdfs": ["0000:01:00.0"], "config": {**_CFG, "tree": tree}}
            problems = vdiff.config_problems(rep, rep, same_invocation=True)
            self.assertTrue(any(p["field"].startswith("config.tree.") for p in problems), (field, problems))

    def test_arms_built_in_different_run_directories_with_one_rom_compare_equal(self) -> None:
        import run_vfio_guest as vfio

        def arm(rom_bytes: bytes) -> dict:
            d = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, d, True)
            src = d / "src.rom"
            src.write_bytes(rom_bytes)
            copy = d / "work" / "vbios.rom"  # a different run directory every time
            copy.parent.mkdir()
            sha = vfio.stage_rom(str(src), copy)
            cmd = vfio.build_qemu_cmd(["0000:01:00.0"], ram_mb=4096, hole64_gb=64, root=Path("/r"), extra_args=[],
                                      vmlinuz=d / "k", initramfs=d / "i", cpu="host", romfile=str(copy),
                                      acpi_ssdt=d / "work" / "pr3.aml", pidfile=d / "qemu.pid")
            cfg = {**_CFG, "romfile": True, "romfile_sha256": sha, "guest_devices": vfio.guest_devices(cmd, str(copy)),
                   "cmd": vfio.DEFAULT_GUEST_CMD}
            return {"bdfs": ["0000:01:00.0"], "config": cfg}
        a, b, other = arm(b"ROM"), arm(b"ROM"), arm(b"OTHER")
        self.assertEqual(vdiff.config_problems(a, b), [])
        self.assertEqual([p["field"] for p in vdiff.config_problems(a, other)], ["config.romfile_sha256"])

    OK = {"state": "passed", "passed": True}

    @staticmethod
    def _smi(gpus, driver="580.178.04"):
        body = "".join(f'<gpu id="{i}"><fb_memory_usage><reserved>{r}</reserved><total>8188 MiB</total></fb_memory_usage>'
                       f"<gpu_power_readings><power_draw>N/A</power_draw><average_power_draw>{w}</average_power_draw></gpu_power_readings></gpu>" for i, r, w in gpus)
        return f"{vdiff.SMI_XML_START}\n<nvidia_smi_log><driver_version>{driver}</driver_version>{body}</nvidia_smi_log>\n{vdiff.SMI_XML_END}\nNV_PARITY_SMI_RC=0\n"

    def _cmp(self, s_log, r_log, *, bdfs=("0000:01:00.0",), s_cfg=None, r_cfg=None):
        def rep(cfg):
            return {**self.OK, "bdfs": list(bdfs), "config": {**_CFG, **(cfg or {})}, "stock": {"uvm_loaded": True}}
        return _ca(rep(s_cfg), s_log, rep(r_cfg), r_log)

    def test_a_repeated_or_unpaired_probe_marker_is_refused_not_read(self) -> None:
        good = "PASS a ok\n" + self._smi([("g0", "1 MiB", "1 W")]) + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=1\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        self.assertTrue(self._cmp(good, good)["passed"])
        for name, bad in (("duplicate smi", good + self._smi([("g0", "1 MiB", "1 W")])),
                          ("unpaired smi end", good + vdiff.SMI_XML_END + "\n"),
                          ("duplicate hwmon", good + f"{vdiff.HWMON_START}\nnvdriver:temp1_input=2\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"),
                          ("hwmon start only", good.replace(vdiff.HWMON_END, "")),
                          ("end before start", good.replace(vdiff.HWMON_START, "@@").replace(vdiff.HWMON_END, vdiff.HWMON_START)
                           .replace("@@", vdiff.HWMON_END))):
            res = self._cmp(bad, bad)
            self.assertFalse(res["passed"], name)
            self.assertTrue(any(".block." in d["field"] for d in res["strict_diffs"]), name)
        with self.assertRaises(ValueError):
            vdiff.extract_block("a START b START c END", "START", "END")
        self.assertIsNone(vdiff.extract_block("nothing here", "START", "END"))

    def test_a_driver_version_that_is_not_a_number_is_refused_in_both_arms(self) -> None:
        for bad in ("N/A", "", "abc", "580", "580.178.04 beta"):
            log = "PASS a ok\n" + self._smi([("g0", "1 MiB", "1 W")], driver=bad)
            res = self._cmp(log, log)
            self.assertFalse(res["passed"], bad)
            self.assertTrue(any(d["field"] == "smi.driver_version.stock" for d in res["strict_diffs"]), bad)
            self.assertTrue(any(d["field"] == "smi.driver_version.rust" for d in res["strict_diffs"]), bad)

    def test_a_tree_identity_missing_any_runner_field_is_refused(self) -> None:
        log = "PASS a ok\n" + self._smi([("g0", "1 MiB", "1 W")])
        for field in vdiff.TREE_FIELDS:
            tree = {k: v for k, v in _TREE.items() if k != field}
            res = self._cmp(log, log, s_cfg={"tree": tree}, r_cfg={"tree": tree})  # equal in both arms, still incomplete
            self.assertFalse(res["passed"], field)
            self.assertTrue(any(d["field"] == "config.tree.stock" for d in res["strict_diffs"]), field)
        res = self._cmp(log, log, s_cfg={"tree": {**_TREE, "head": ""}}, r_cfg={"tree": {**_TREE, "head": ""}})
        self.assertFalse(res["passed"])

    def test_volatile_suite_differences_are_listed_in_the_report(self) -> None:
        def log(ms):
            return "PASS a ok\n" + self._smi([("g0", "1 MiB", "1 W")]) + json.dumps({"passed": True, "elapsed_ms": ms}) + "\n"
        res = self._cmp(log(10.0), log(12.0))
        self.assertTrue(res["passed"], res["strict_diffs"])
        self.assertEqual([d for d in res["volatile_deltas"] if d["field"].startswith("suite")][0]["field"], "suite.elapsed_ms")

    def test_performance_deltas_are_computed_per_gpu_id_not_by_xml_position(self) -> None:
        a, b = ("00000000:01:00.0", "100 MiB", "10 W"), ("00000000:02:00.0", "300 MiB", "30 W")
        stock = "PASS a ok\n" + self._smi([a, b])
        rust = "PASS a ok\n" + self._smi([("00000000:02:00.0", "310 MiB", "33 W"), ("00000000:01:00.0", "105 MiB", "11 W")])  # reordered
        res = self._cmp(stock, rust, bdfs=("0000:01:00.0", "0000:02:00.0"))
        per = res["perf_delta"]["per_gpu"]
        self.assertEqual(per["00000000:01:00.0"], {"reserved_vram_mib_diff": 5.0, "power_draw_w_diff": 1.0})
        self.assertEqual(per["00000000:02:00.0"], {"reserved_vram_mib_diff": 10.0, "power_draw_w_diff": 3.0})
        # first GPU of each arm is a different card here: the single figure is withheld, not a cross-card difference
        self.assertIsNone(res["perf_delta"]["reserved_vram_mib_diff"])

    def test_compare_only_never_reports_the_hardware_phase(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            t = VfioParityDiffTests()
            (s, _), (r, _) = t._pair(p)
            seen = []
            real = vdiff._rvg().run_lifecycle

            def spy(out_path, *a, **k):
                seen.append(json.loads(Path(out_path).read_text())["phase"])  # the initial report
                return real(out_path, *a, **k)
            out = p / "o"
            with mock.patch.object(vdiff._rvg(), "run_lifecycle", spy):
                vdiff.main(t._co(s, r, "--out-dir", str(out)))
            self.assertEqual(seen, ["compare_only"])
            self.assertEqual(json.loads((out / "parity.json").read_text())["phase"], "compare_only")


class LastRoundTests(unittest.TestCase):
    """Review fixes before the final push: each case fails without its fix."""
    OK = {"state": "passed", "passed": True}

    def _cmp(self, s_log, r_log, **kw):
        return _compare({**self.OK, **kw.get("s", {})}, s_log, {**self.OK, **kw.get("r", {})}, r_log)

    def test_a_smoke_pass_marker_must_stand_alone(self) -> None:
        self.assertEqual(vdiff.parse_workload_summary("GA10X_CUDA_SMOKE_PASS=0\n")["checks"], {})
        self.assertEqual(vdiff.parse_workload_summary("GA10X_CUDA_SMOKE_PASS\n")["counts"]["pass"], 1)
        for line in ("GA10X_CUDA_SMOKE_PASS ok", "GA10X_CUDA_SMOKE_PASS pending"):  # a suffix is not the bare marker
            self.assertEqual(vdiff.parse_workload_summary(line + "\n")["checks"], {}, line)
        for text in ("GA10X_CUDA_SMOKE_PASS   \r\n", "  GA10X_CUDA_SMOKE_PASS\t\n", "GA10X_CUDA_SMOKE_PASS"):  # serial log CR/blanks
            self.assertEqual(vdiff.parse_workload_summary(text)["counts"]["pass"], 1, repr(text))

    def test_a_malformed_fail_line_is_a_failure_not_nothing(self) -> None:
        for line in ("FAIL mem/copy bad", "FAIL: copy", "FAIL"):
            wl = vdiff.parse_workload_summary(f"PASS a ok\n{line}\n")
            self.assertEqual(wl["counts"]["fail"], 1, line)
            log = f"PASS a ok\n{line}\n" + _smi_block("1 MHz")
            self.assertFalse(self._cmp(log, log)["passed"], line)
        self.assertEqual(vdiff.parse_workload_summary("FAILED to open\n")["counts"]["fail"], 0)  # not a result line

    def test_the_smi_gpu_attribute_is_not_overwritten_by_a_child_of_that_name(self) -> None:
        xml = '<nvidia_smi_log><gpu id="{}"><gpu_id>same</gpu_id><x>1</x></gpu></nvidia_smi_log>'
        ids = [vdiff.parse_nvidia_smi_xml(xml.format(i))["gpus"][0]["gpu_id"] for i in ("00:04.0", "00:05.0")]
        self.assertEqual(ids, ["00:04.0", "00:05.0"])

    def test_a_report_must_say_whether_a_rom_was_used(self) -> None:
        good, bad = {**_CFG}, {**_CFG}
        rep = lambda cfg: {"bdfs": ["0000:01:00.0"], "config": cfg}  # noqa: E731
        self.assertEqual(vdiff.config_problems(rep(good), rep(good)), [])
        for mutate in (lambda c: c.pop("romfile"), lambda c: c.update(romfile="yes"), lambda c: c.update(romfile=True),
                       lambda c: c.update(romfile=True, romfile_sha256="zz"), lambda c: c.update(romfile_sha256="a" * 64)):
            bad = {**_CFG}
            mutate(bad)
            self.assertTrue(vdiff.config_problems(rep(bad), rep(bad)), bad)
        both = {**_CFG, "romfile": True, "romfile_sha256": "a" * 64}
        self.assertEqual(vdiff.config_problems(rep(both), rep(both)), [])

    def test_only_a_timing_field_itself_is_exempt_in_suite_summaries(self) -> None:
        def suite(elapsed):
            return "PASS a ok\n" + json.dumps({"passed": True, "elapsed_ms": elapsed}) + "\n"
        res = self._cmp(suite(5.0) + _smi_block("1 MHz"), suite(7.0) + _smi_block("1 MHz"))
        self.assertTrue(res["passed"], res["strict_diffs"])  # a scalar timing difference is drift
        res = self._cmp(suite({"iterations": 1}) + _smi_block("1 MHz"), suite({"iterations": 2}) + _smi_block("1 MHz"))
        self.assertFalse(res["passed"])  # a count below elapsed_ms is not
        res = self._cmp(suite([5]) + _smi_block("1 MHz"), suite([7]) + _smi_block("1 MHz"))
        self.assertFalse(res["passed"])  # nor a value inside a timing array

    def test_untagged_hwmon_readings_are_refused_with_several_gpus_in_either_arm(self) -> None:
        a, b = ("00000000:01:00.0", "A"), ("00000000:02:00.0", "B")
        log = VfioParityDiffTests._two_gpu_log([a, b])
        untagged = f"{vdiff.HWMON_START}\nnvdriver:temp1_input=1\n{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n"
        stock_untagged = untagged.replace("nvdriver", "nvidia")
        tagged = (f"{vdiff.HWMON_START}\nnvdriver@0000:01:00.0:temp1_input=1\nnvdriver@0000:02:00.0:temp1_input=1\n"
                  f"{vdiff.HWMON_END}\nNV_PARITY_HWMON_TIMEOUTS=0\n")
        rep = {**self.OK, "bdfs": ["0000:01:00.0", "0000:02:00.0"], "config": dict(_CFG), "stock": {"uvm_loaded": True}}
        res = vdiff.compare_artifacts(dict(rep), log + stock_untagged, dict(rep), log + untagged)
        self.assertFalse(res["passed"])  # both arms untagged: the old naming found no difference
        self.assertTrue({"hwmon.identity.stock", "hwmon.identity.rust"} <= {d["field"] for d in res["strict_diffs"]})
        res = vdiff.compare_artifacts(dict(rep), log + tagged, dict(rep), log + tagged)
        self.assertTrue(res["passed"], res["strict_diffs"])

    def test_a_missing_or_garbled_probe_record_is_a_problem_not_zero(self) -> None:
        log = "PASS a ok\n" + _smi_block("1 MHz") + _HW
        self.assertTrue(self._cmp(log, log)["passed"])
        for what, bad in (("smi", log.replace("NV_PARITY_SMI_RC=0\n", "")), ("smi garbled", log.replace("SMI_RC=0", "SMI_RC=")),
                          ("hwmon", log.replace("NV_PARITY_HWMON_TIMEOUTS=0\n", "")),
                          ("hwmon garbled", log.replace("TIMEOUTS=0", "TIMEOUTS=x"))):
            res = self._cmp(bad, bad)
            self.assertFalse(res["passed"], what)
            self.assertTrue(any("missing or malformed" in d.get("problem", "") for d in res["strict_diffs"]), what)

    def test_a_record_the_workload_printed_does_not_stand_in_for_the_probe_record(self) -> None:
        log = "NV_PARITY_SMI_RC=0\nNV_PARITY_HWMON_TIMEOUTS=0\nPASS a ok\n" + _smi_block("1 MHz").replace("NV_PARITY_SMI_RC=0\n", "") + _HW.replace(
            "NV_PARITY_HWMON_TIMEOUTS=0\n", "")
        res = self._cmp(log, log)
        self.assertFalse(res["passed"])
        self.assertEqual(sum("missing or malformed" in d.get("problem", "") for d in res["strict_diffs"]), 4)

    def test_a_passed_report_from_a_runner_that_exited_nonzero_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref, _ = VfioParityDiffTests._arm(self, p, "ref", "stock")
            args = dict(timeout=1, rombar_off=False, romfile=None, stock_kmods_dir=None, acpi_pr3=False,
                        with_companions=False, modparams="")

            def run(cmd, **k):
                d = Path(cmd[cmd.index("--out-dir") + 1])
                d.mkdir()
                (d / "serial.log").write_text("PASS smoke ok\n")
                import hashlib
                body = {**json.loads((ref / "report.json").read_text()),
                        "log_sha256": hashlib.sha256(b"PASS smoke ok\n").hexdigest()}
                (d / "report.json").write_text(json.dumps(body))
                return _FakePopen(1, "", "fsync failed")  # the verdict was renamed into place, then the runner failed
            with mock.patch.object(vdiff.subprocess, "Popen", side_effect=run), self.assertRaisesRegex(
                    RuntimeError, "exited 1 although its report says passed"):
                vdiff.run_vfio_arm("stock", ["0000:01:00.0"], "true", arm_dir=p / "a", **args)

    def test_a_runner_that_could_not_confirm_teardown_is_not_read_as_an_ordinary_error(self) -> None:
        rep = {"state": "errored", "phase": "hardware", "passed": False, "live_children": [], "teardown_unconfirmed": True}
        self.assertEqual(vdiff.runner_outcome(rep, 1, 2), "live_unknown")  # not "interrupted" nor "error", even after SIGINT
        self.assertEqual(vdiff.runner_outcome({**rep, "teardown_unconfirmed": None}, 1, 2), "error")

    def test_an_error_after_the_runner_exited_keeps_the_live_children_it_reported(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "runner.py"
            stub.write_text(
                "import json, os, sys\n"
                "d = sys.argv[sys.argv.index('--out-dir') + 1]\n"
                "os.makedirs(d, exist_ok=True)\n"
                "open(d + '/report.json', 'w').write(json.dumps({'state': 'errored', 'phase': 'hardware', 'passed': False,\n"
                "    'live_children': [{'role': 'qemu', 'pid': 4242, 'holds_lock': True}]}))\n"
                "open(d + '/pid', 'w').write(str(os.getpid()))\n"
                "open(d + '/up', 'w').write('1')\n")
            arm = Path(td) / "arm"

            class Boom:
                n = 0

                def check(self):
                    self.n += 1
                    if self.n >= 2:
                        import time
                        end = time.monotonic() + 10
                        while not (arm / "up").exists() and time.monotonic() < end:
                            time.sleep(0.02)
                        pid = int((arm / "pid").read_text())
                        while time.monotonic() < end:  # exited: gone, or a zombie waiting for the parent's wait()
                            try:
                                state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                            except OSError:
                                break
                            if state in "ZX":
                                break
                            time.sleep(0.02)
                        else:
                            raise AssertionError("the runner stub did not exit")
                        raise ValueError("boom")
            with mock.patch.object(vdiff, "RUN_VFIO", stub), mock.patch.object(vdiff, "_stop_runner", return_value=("", "")) as stop, \
                    self.assertRaises(vdiff._rvg().QemuStillRunning) as cm:
                vdiff.run_vfio_arm("rust", ["0000:01:00.0"], "w", timeout=5, rombar_off=False, romfile=None,
                                   stock_kmods_dir=None, acpi_pr3=False, with_companions=False, modparams="",
                                   arm_dir=arm, flag=Boom())
            self.assertEqual([k["pid"] for k in cm.exception.children], [4242])
            stop.assert_not_called()  # the runner had exited: the already-exited branch ran, nothing was signalled


if __name__ == "__main__":
    unittest.main()
