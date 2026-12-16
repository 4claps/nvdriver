"""Exercise the EDU runner's reporting with simulated subprocess outcomes."""

import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "tools/vm/run_guest.py"
sys.path.insert(0, str(MODULE.parent))


class MarkerChannelTests(unittest.TestCase):
    """Result markers must not travel through the tty shared with kernel messages (they get split mid-line)."""

    def test_guest_boots_with_unlimited_kmsg_and_markers_use_it(self):
        self.assertIn("printk.devkmsg=on", MODULE.read_text(encoding="utf-8"))
        init = (ROOT / "tools/vm/build_initramfs.sh").read_text(encoding="utf-8")
        script = init[init.index("cat > \"$FS/init\" <<'INIT'"):init.index("\nINIT\n")]
        self.assertIn("mark() { echo \"$*\" > /dev/kmsg; }", script)
        for line in script.splitlines():
            if "NV_RS_VM_" in line and "mark" not in line and not line.lstrip().startswith("#"):
                self.fail("init writes a marker through the tty: " + line)
        user = (ROOT / "tests/vm/rmapi_user_test.c").read_text(encoding="utf-8")
        self.assertNotRegex(user, r'(?:puts|printf)\(\s*"NV_RS_VM_')


class GuestReportTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.runner = self.root / "tools/vm/run_guest.py"
        self.runner.parent.mkdir(parents=True)
        shutil.copyfile(MODULE, self.runner)
        for name in ("vm/vmlinuz", "vm/initramfs.cpio.gz", "vm-module/nv_rs_edu_test.ko"):
            artifact = self.root / "target" / name
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"synthetic image")
        self.report = self.root / "reports/vm-adapter-validation.json"
        self.report.parent.mkdir()
        self.report.write_text('{"passed": true, "from_previous_run": true}\n', encoding="utf-8")

    def run_fixture(self, launch):
        with (
            patch.object(sys, "argv", [str(self.runner)]),
            patch.object(os, "access", return_value=True),
            patch.object(subprocess, "run", launch),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_status:
                runpy.run_path(str(self.runner), run_name="__main__")

        self.assertEqual(exit_status.exception.code, 1)
        result = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertIs(result["passed"], False)
        self.assertNotIn("from_previous_run", result)
        return result["validation_errors"]

    def test_malformed_serial_result_writes_a_failed_report(self):
        outcome = subprocess.CompletedProcess([], 0, '[timestamp] NV_RS_VM_PASS {"checks":wrong}\n', "")
        errors = self.run_fixture(lambda *args, outcome=outcome, **kwargs: outcome)
        self.assertIn("unreadable EDU guest result", errors)

    def test_tcg_uses_a_software_cpu_without_the_kvm_group_helper(self):
        def launch(command, **kwargs):
            self.assertEqual(command[0], "qemu-system-x86_64")
            self.assertEqual(command[command.index("-machine") + 1], "q35,accel=tcg")
            self.assertEqual(command[command.index("-cpu") + 1], "max")
            raise OSError("fixture stopped after checking the command")

        with patch.dict(os.environ, NV_RS_VM_ACCEL="tcg"):
            self.run_fixture(launch)

    def test_launch_failure_writes_a_failed_report(self):
        def no_qemu(*args, **kwargs):
            raise FileNotFoundError("synthetic qemu command unavailable")

        errors = self.run_fixture(no_qemu)
        self.assertTrue(any(error.startswith("cannot launch EDU guest:") for error in errors))

    def test_nonzero_exit_without_guest_results_reports_process_diagnostics(self):
        for stderr in ("sudo: interactive authentication is required\n", ""):
            with self.subTest(stderr=stderr):
                outcome = subprocess.CompletedProcess([], 1, "", stderr)
                errors = self.run_fixture(lambda *args, outcome=outcome, **kwargs: outcome)
                message = "EDU guest command exited with status 1 without a valid guest result"
                expected = f"{message}: {stderr.strip()}" if stderr else message
                self.assertIn(expected, errors)
                self.assertIn("expected one MSI and one INTx result", errors)
                report = json.loads(self.report.read_text())
                self.assertEqual(report["exit_code"], 1)
                self.assertEqual(report["guest_results"], [])
                serial = self.report.with_name("vm-adapter-serial.log").read_text()
                self.assertEqual(serial, stderr)

    def test_zero_exit_without_guest_results_is_only_a_validation_failure(self):
        outcome = subprocess.CompletedProcess([], 0, "", "guest diagnostic")
        errors = self.run_fixture(lambda *args, outcome=outcome, **kwargs: outcome)
        self.assertEqual(errors, ["expected one MSI and one INTx result"])

    def test_non_utf8_diagnostics_replace_the_previous_report(self):
        run = subprocess.run

        def noisy_guest(_args, **kwargs):
            return run(
                [sys.executable, "-c",
                 r"import os; os.write(1, b'guest:\xff\n'); os.write(2, b'qemu:\xfe\n')"],
                **kwargs,
            )

        self.run_fixture(noisy_guest)
        serial = self.report.with_name("vm-adapter-serial.log").read_text(encoding="utf-8")
        self.assertIn("guest:\ufffd", serial)
        self.assertIn("qemu:\ufffd", serial)

    def test_missing_build_artifact_writes_a_failed_report(self):
        (self.root / "target/vm/vmlinuz").unlink()
        outcome = subprocess.CompletedProcess([], 1, "", "synthetic missing kernel")
        errors = self.run_fixture(lambda *args, outcome=outcome, **kwargs: outcome)
        self.assertTrue(any(
            error.startswith("cannot hash EDU guest input target/vm/vmlinuz:")
            for error in errors
        ))

    def assert_boots_and_hashes(self, kernel):
        launch = Mock(return_value=subprocess.CompletedProcess([], 1, "", ""))
        self.run_fixture(launch)
        launch.assert_called_once()
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index("-kernel") + 1], str(kernel))
        inputs = json.loads(self.report.read_text(encoding="utf-8"))["inputs"]
        hashes = {path: value for path, value in inputs.items() if path.endswith("vmlinuz")}
        self.assertEqual(hashes, {
            str(kernel.relative_to(self.root)): hashlib.sha256(kernel.read_bytes()).hexdigest(),
        })

    def test_boots_and_hashes_the_edu_kernel_with_a_legacy_fallback(self):
        legacy = self.root / "target/vm/vmlinuz"
        edu = legacy.with_name("edu-vmlinuz")
        archive = legacy.with_name("initramfs.cpio.gz")
        marker = legacy.with_name("edu-initramfs.cpio.gz")
        for expected, keep_legacy in ((legacy, True), (edu, True), (edu, False)):
            with self.subTest(kernel=expected.name, legacy=keep_legacy):
                expected.write_bytes(expected.name.encode())
                if expected == edu and not marker.exists():
                    marker.hardlink_to(archive)
                if not keep_legacy:
                    legacy.unlink()
                self.assert_boots_and_hashes(expected)

    def test_legacy_rebuild_selects_its_kernel_when_the_archive_is_replaced(self):
        legacy = self.root / "target/vm/vmlinuz"
        legacy.with_name("edu-vmlinuz").write_bytes(b"alternate kernel")
        archive = legacy.with_name("initramfs.cpio.gz")
        legacy.with_name("edu-initramfs.cpio.gz").hardlink_to(archive)
        # A legacy publisher renames new files over both paths. Even an archive
        # with identical contents belongs to the kernel from the later build.
        staged = self.root / "staged"
        staged.write_bytes(b"rebuilt legacy kernel")
        staged.replace(legacy)
        staged.write_bytes(archive.read_bytes())
        staged.replace(archive)
        self.assert_boots_and_hashes(legacy)

    def test_guest_holds_the_build_lock_while_it_boots_and_hashes_its_inputs(self):
        lock_path = self.root / "target/vm/.build.lock"
        with lock_path.open("w") as writer:
            def assert_build_excluded():
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def boot(*args, **kwargs):
                assert_build_excluded()
                return subprocess.CompletedProcess([], 1, "", "")

            read_bytes = Path.read_bytes

            def read_artifact(artifact):
                assert_build_excluded()
                return read_bytes(artifact)

            with patch.object(Path, "read_bytes", read_artifact):
                self.run_fixture(boot)
            fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_active_build_produces_a_failed_report_without_waiting(self):
        with (self.root / "target/vm/.build.lock").open("w") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            result = subprocess.run(
                [sys.executable, self.runner], capture_output=True, timeout=3,
                env={**os.environ, "PYTHONPATH": str(MODULE.parent), "PATH": str(self.root),
                     "NV_RS_VM_ACCEL": "tcg"},
            )
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(self.report.read_text())
        self.assertFalse(report["passed"])
        self.assertIn("EDU guest artifacts are being built", report["validation_errors"])
        self.assertEqual(report["inputs"], {})

    def test_result_gate_reads_utf8_logs_in_an_ascii_locale(self):
        gate = self.root / "tests/vm/test_result_gate.py"
        gate.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "tests/vm/test_result_gate.py", gate)
        shutil.copyfile(MODULE.with_name("guest_results.py"), self.runner.with_name("guest_results.py"))
        for suffix in ("", "-iommu"):
            stem = f"vm-adapter{suffix}"
            saved = ROOT / "reports" / f"{stem}-serial.log"
            serial = self.report.parent / saved.name
            serial.write_bytes(saved.read_bytes() + "\ndiagnostic: \ufffd\n".encode("utf-8"))
            report_name = f"{stem}-validation.json"
            shutil.copyfile(ROOT / "reports" / report_name, self.report.parent / report_name)

        result = subprocess.run(
            [sys.executable, gate, "-q"], capture_output=True,
            env={**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
