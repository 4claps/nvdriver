#!/usr/bin/env python3
"""Offline tests for development scripts and the GV100 firmware extractor."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
STOCK_OBJ = Path("/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary")


class TestDevLoopScripts(unittest.TestCase):
    def test_shell_syntax_valid(self):
        for rel in ("tools/dev_mode.sh", "tools/dev_health.sh", "tools/dev_reload.sh"):
            proc = subprocess.run(["sh", "-n", str(REPO / rel)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{rel} syntax error: {proc.stderr}")

    def test_dev_mode_and_health_reject_bad_args(self):
        for cmd in (
            ["sh", str(REPO / "tools/dev_mode.sh"), "bogus"],
            ["sh", str(REPO / "tools/dev_mode.sh"), "status", "extra"],
            ["sh", str(REPO / "tools/dev_health.sh"), "bogus"],
            ["sh", str(REPO / "tools/dev_health.sh"), "pre", "extra"],
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, f"expected exit 2 for {cmd}, got {proc.returncode}")

    def test_dev_reload_rejects_malformed_and_missing_bdf(self):
        for bad_bdf in ("", "0000:01:00.0/../../x", "ZZZZ:01:00.0", "0000:ff:1f.7"):
            env = os.environ.copy()
            env["NV_RS_DEV_RELOAD_BDF"] = bad_bdf
            proc = subprocess.run(
                ["sh", str(REPO / "tools/dev_reload.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2, f"expected exit 2 for BDF={bad_bdf!r}")

    def exercise_reload(self, aliases="nvidia-uvm", snapshot_status=0, unbind_status=0,
                        display_failure=None, persisted=False, bind_status=0, health_status=0,
                        start_status=0, verify_status=0, insmod_status=0,
                        fresh=False, display_status=None, restore_health_status=0,
                        start_timeout=False, settle_status=0, restore_state="live",
                        load_state="loaded", activity=None, stop_status=0):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tools = root / "tools"
            tools.mkdir()
            bin_dir = root / "bin"
            bin_dir.mkdir()
            (root / "dev").mkdir()
            bdf = "0000:01:00.0"
            (root / "sys/bus/pci/devices" / bdf).mkdir(parents=True)
            params = root / "sys/module/nvidia_rs/parameters"
            if not fresh:
                params.mkdir(parents=True)
                (params / "uvm_sysfs_compat").write_text("Y\n")
                (params.parent / "initstate").write_text("live\n")
            if display_status is not None:
                (root / "sys/module/nvidia_rs_modeset").mkdir(parents=True)
                (root / "nvidia_rs_modeset.ko").touch()
            if display_failure:
                module, status = display_failure
                (root / "sys/module" / module).mkdir()
                (root / f"{module}.ko").touch()
            (root / "driver.ko").touch()
            (tools / "dev_health.sh").write_text(
                'printf "health:%s\\n" "$1" >> "$TEST_ROOT/services.log"\n'
                'if [ "$1" = pre ] && [ -e "$TEST_ROOT/inserted" ]; then\n'
                '  module="$TEST_ROOT/sys/module/nvidia_rs"\n'
                '  if [ "$TEST_RESTORE_STATE" = missing ]; then rm -r "$module";\n'
                '  else printf "%s\\n" "$TEST_RESTORE_STATE" > "$module/initstate"; fi\n'
                '  exit "$TEST_RESTORE_HEALTH_STATUS"\n'
                'fi\n'
                '[ "$1" != post ] || exit "$TEST_HEALTH_STATUS"\n')
            source = (REPO / "tools/dev_reload.sh").read_text()
            for name in ("sys", "proc", "dev"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            if display_failure:
                # Inject a wait result without unloading modules or delaying the test.
                source = source.replace("SAVED_ALIASES=\n",
                    'rmmod_wait() { echo "fixture-rmmod:$1" >&2; return "$TEST_DISPLAY_RC"; }\n'
                    'SAVED_ALIASES=\n', 1)
            script = tools / "dev_reload.sh"
            script.write_text(source)
            commands = {
                "sudo": 'printf "sudo:%s\\n" "$*" >&2\ncase "$1" in\n'
                'rmmod) rm -r "$TEST_ROOT/sys/module/$2" ;;\n'
                'insmod) printf "%s\\n" "$*"; case "$2" in\n'
                '*nvidia_rs_modeset.ko) exit "$TEST_DISPLAY_STATUS" ;; esac\n'
                '[ "$TEST_INSMOD_STATUS" -eq 0 ] || exit "$TEST_INSMOD_STATUS"\n'
                'mkdir -p "$TEST_ROOT/sys/module/nvidia_rs" && touch "$TEST_ROOT/inserted" ;;\n'
                'bash) case "$3" in\n'
                '--list-bound) printf "%s\\n" $TEST_ALIASES; exit "$TEST_SNAPSHOT_STATUS" ;;\n'
                '--unbind) printf "%s\\n" "$*"; exit "$TEST_UNBIND_STATUS" ;;\n'
                '--bind) printf "%s\\n" "$*"; exit "$TEST_BIND_STATUS" ;;\n'
                '*) exit 97 ;; esac ;;\n'
                'systemctl|timeout) exec "$@" ;;\n'
                'udevadm) exit "$TEST_SETTLE_STATUS" ;;\n'
                'esac\n',
                "mountpoint": '[ "$2" = "$TEST_ROOT/dev/nvidia-uvm" ]\n',
                "systemctl": 'printf "service:%s\\n" "$*" >> "$TEST_ROOT/services.log"\n'
                'case "$1" in\n'
                'show) case "$3" in\n'
                '  LoadState) echo "$TEST_LOAD_STATE" ;; ActiveState) echo "$TEST_ACTIVITY" ;;\n'
                '  *) exit 97 ;; esac ;;\n'
                'is-active) if [ -e "$TEST_ROOT/restarted" ]; then exit "$TEST_VERIFY_STATUS"; fi\n'
                '  [ "$TEST_PERSISTED" = 1 ] ;;\n'
                'start) touch "$TEST_ROOT/restarted"; exit "$TEST_START_STATUS" ;;\n'
                'stop) exit "$TEST_STOP_STATUS" ;;\nesac\n',
                "timeout": 'printf "timeout:%s %s\\n" "$1" "$2" >> "$TEST_ROOT/services.log"\n'
                'if [ "$*" = "--kill-after=5s 30s systemctl stop nvidia-persistenced" ]; then shift 2; exec "$@"; fi\n'
                '[ "$*" = "--kill-after=5s 30s systemctl start nvidia-persistenced" ] || exit 2\n'
                'shift 2\n'
                'if [ "$TEST_START_TIMEOUT" = 1 ]; then exit 124; fi\n'
                'exec "$@"\n',
                "ls": "exit 0\n",
            }
            for name, body in commands.items():
                command = bin_dir / name
                command.write_text("#!/bin/sh\n" + body)
                command.chmod(0o755)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.defpath}", TEST_ROOT=td,
                       NV_RS_DEV_RELOAD_BDF=bdf, TEST_PERSISTED=str(int(persisted)),
                       TEST_BIND_STATUS=str(bind_status), TEST_HEALTH_STATUS=str(health_status),
                       TEST_START_STATUS=str(start_status), TEST_VERIFY_STATUS=str(verify_status),
                       TEST_INSMOD_STATUS=str(insmod_status),
                       TEST_ALIASES=aliases, TEST_SNAPSHOT_STATUS=str(snapshot_status),
                       TEST_UNBIND_STATUS=str(unbind_status),
                       TEST_DISPLAY_RC=str(display_failure[1]) if display_failure else "",
                       TEST_DISPLAY_STATUS=str(display_status or 0),
                       TEST_RESTORE_HEALTH_STATUS=str(restore_health_status),
                       TEST_RESTORE_STATE=restore_state, TEST_LOAD_STATE=load_state,
                       TEST_ACTIVITY=activity or ("active" if persisted else "inactive"),
                       TEST_STOP_STATUS=str(stop_status),
                       TEST_START_TIMEOUT=str(int(start_timeout)), TEST_SETTLE_STATUS=str(settle_status))
            proc = subprocess.run(
                ["sh", str(script), "driver.ko", "uvm_sysfs_compat=0"],
                env=env, capture_output=True, text=True, timeout=5,
            )
            return proc, (root / "services.log").read_text()

    def test_dev_reload_keeps_builtin_uvm_discovery(self):
        proc, calls = self.exercise_reload()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("start nvidia-persistenced", calls)
        insmod = next(line for line in proc.stdout.splitlines() if line.startswith("insmod "))
        self.assertEqual([arg for arg in insmod.split() if arg.startswith("uvm_sysfs_compat=")],
                         ["uvm_sysfs_compat=1", "uvm_sysfs_compat=0"])
        self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
        self.assertIn("health:post", calls)

    def test_persistence_must_be_stoppable_before_teardown(self):
        for options in ({"load_state": "masked"}, {"load_state": "not-found"}, {"load_state": "error"},
                        {"activity": "activating"}, {"activity": "deactivating"},
                        {"stop_status": 1}, {"stop_status": 124}, {"stop_status": 137}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, **options)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("nvidia-persistenced", proc.stderr)
                self.assertEqual(calls.count("service:stop nvidia-persistenced"), int("stop_status" in options))
                if "stop_status" in options:
                    self.assertIn("nvidia-persistenced was active", proc.stderr)
                    self.assertIn("Wait for the stop job to finish", proc.stderr)
                    self.assertIn("restore and verify the service before retrying", proc.stderr)
                else:
                    self.assertNotIn("was active", proc.stderr)
                for action in ("--unbind", "sudo:rmmod", "sudo:insmod", "service:start", "health:post"):
                    self.assertNotIn(action, proc.stdout + proc.stderr + calls)

    def test_absent_or_inactive_persistence_needs_no_service_change(self):
        for options in ({"load_state": "not-found"}, {"load_state": "masked"}, {}, {"activity": "failed"}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(**options)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn("service:stop", calls)
                self.assertNotIn("service:start", calls)

    def test_restores_original_persistence_after_core_load(self):
        for options, expected in (
            ({}, 0), ({"bind_status": 1}, 1), ({"display_status": 1}, 1),
            ({"health_status": 7}, 7),
            ({"start_status": 1}, 1), ({"verify_status": 1}, 1),
            ({"bind_status": 1, "start_status": 1}, 1),
        ):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, **options)
                self.assertEqual(proc.returncode, expected, proc.stderr)
                self.assertEqual(calls.count("start nvidia-persistenced"), 1, calls)
                if not options.get("start_status"):
                    self.assertEqual(calls.count("is-active --quiet nvidia-persistenced"), 1)
                if not any(options.get(key) for key in ("bind_status", "display_status", "start_status", "verify_status")):
                    self.assertLess(calls.index("start nvidia-persistenced"), calls.index("health:post"))
                else:
                    self.assertNotIn("health:post", calls)
                if options.get("start_status") or options.get("verify_status"):
                    self.assertIn("failed to restore nvidia-persistenced", proc.stderr)

    def test_unsafe_replacement_does_not_restart_persistence(self):
        for options in ({}, {"bind_status": 1}, {"display_status": 1}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, restore_health_status=1, **options)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(calls.count("health:pre"), 2, calls)
                self.assertNotIn("start nvidia-persistenced", calls)
                self.assertNotIn("health:post", calls)

    def test_persistence_needs_live_core_after_passive_check(self):
        for state, options in (("missing", {}), ("going", {"bind_status": 1}),
                               ("missing", {"display_status": 1}), ("coming", {"settle_status": 1})):
            with self.subTest(state=state, options=options):
                proc, calls = self.exercise_reload(persisted=True, restore_state=state, **options)
                self.assertNotIn("start nvidia-persistenced", calls)
                self.assertNotIn("health:post", calls)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("nvidia_rs is not live", proc.stderr)

    def test_persistence_start_timeout_stops_reload_without_gpu_probe(self):
        for options in ({}, {"bind_status": 1}, {"display_status": 1}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, start_timeout=True, **options)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertEqual(calls.count("timeout:--kill-after=5s 30s"), 2, calls)
                self.assertEqual(calls.count("is-active --quiet nvidia-persistenced"), 0, calls)
                self.assertNotIn("health:post", calls)
                self.assertIn("systemd job may still be running", proc.stderr)

    def test_settle_failure_restores_persistence_before_reporting_exit_three(self):
        for options, expected in (({}, 3), ({"start_status": 1}, 1),
                                  ({"start_timeout": True}, 1), ({"bind_status": 1}, 1)):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, settle_status=1, **options)
                self.assertEqual(proc.returncode, expected, proc.stderr)
                self.assertEqual(calls.count("timeout:--kill-after=5s 30s"), 2, calls)
                if not options.get("start_timeout"):
                    self.assertIn("start nvidia-persistenced", calls)
                self.assertNotIn("health:post", calls)

    def test_fresh_load_does_not_restart_persistence(self):
        proc, calls = self.exercise_reload(fresh=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("start nvidia-persistenced", calls)

    def test_does_not_start_persistence_when_new_core_insertion_fails(self):
        proc, calls = self.exercise_reload(persisted=True, insmod_status=1)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("start nvidia-persistenced", calls)


    def test_dev_reload_reports_settle_failure_after_alias_restore(self):
        for status in (1, 124):
            with self.subTest(status=status):
                proc, calls = self.exercise_reload(settle_status=status)
                self.assertEqual(proc.returncode, 3)
                self.assertIn("udev settle failed", proc.stderr)
                self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
                self.assertNotIn("health:post", calls)

    def test_capture_run_library_path_survives_sudo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tools = root / "tools/ioctl_capture"
            tools.mkdir(parents=True)
            for name in ("capture_stock.sh", "nv_ioctl_capture.c"):
                shutil.copyfile(REPO / "tools/ioctl_capture" / name, tools / name)
            fake_sudo = root / "fake-sudo"
            # Model sudo's environment filtering without gaining privileges.
            fake_sudo.write_text('#!/bin/sh\nunset LD_LIBRARY_PATH\nexec "$@"\n')
            fake_sudo.chmod(0o755)
            env = dict(os.environ, CAPTURE_SUDO=str(fake_sudo),
                       CAPTURE_TIMEOUT="10", LD_LIBRARY_PATH="/inherited")
            env.pop("LD_PRELOAD", None)
            env.pop("NV_CAPTURE_ALLOW_WORKLOAD_FAIL", None)
            env.pop("NV_CAPTURE_ROOT", None)
            env.pop("NV_CAPTURE_BUILD_DIR", None)
            explicit = str(root / "versioned libs") + ":/another"
            for value, sudo, expected, status in (
                (None, True, "", 0),
                ("", True, "", 0),
                (explicit, True, explicit, 0),
                (explicit, False, explicit, 0),
                (explicit, True, explicit, 7),
                (None, False, "/inherited", 0),
            ):
                with self.subTest(value=value, sudo=sudo, status=status):
                    run_env = env.copy()
                    run_env.pop("NV_CAPTURE_LIBRARY_PATH", None)
                    if value is not None:
                        run_env["NV_CAPTURE_LIBRARY_PATH"] = value
                    if not sudo:
                        run_env.pop("CAPTURE_SUDO")
                    proc = subprocess.run(
                        ["sh", str(tools / "capture_stock.sh"), "run", "library-path", "--",
                         "sh", "-c", 'printf "%s\\n%s\\n" "${LD_LIBRARY_PATH:-}" "$1"; exit "$2"',
                         "_", "argument with spaces", str(status)],
                        env=run_env, capture_output=True, text=True, timeout=20,
                    )
                    self.assertEqual(proc.returncode, status, proc.stdout + proc.stderr)
                    self.assertEqual((root / "captures/library-path.stdout").read_text(),
                                     expected + "\nargument with spaces\n")

    def test_capture_run_library_path_preserves_equals_in_executable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tools = root / "tools/ioctl_capture"
            tools.mkdir(parents=True)
            for name in ("capture_stock.sh", "nv_ioctl_capture.c"):
                shutil.copyfile(REPO / "tools/ioctl_capture" / name, tools / name)
            fake_sudo = root / "fake-sudo"
            fake_sudo.write_text('#!/bin/sh\nunset LD_LIBRARY_PATH\nexec "$@"\n')
            fake_sudo.chmod(0o755)
            workload = root / "work=load"
            workload.write_text('#!/bin/sh\nprintf "%s\\n" "$LD_LIBRARY_PATH"\nprintf "<%s>\\n" "$@"\n')
            workload.chmod(0o755)
            explicit = str(root / "versioned libs")
            env = {"PATH": os.environ["PATH"], "LC_ALL": "C",
                   "CAPTURE_SUDO": str(fake_sudo), "CAPTURE_TIMEOUT": "10",
                   "NV_CAPTURE_LIBRARY_PATH": explicit}
            for args in ([], ["key=value", "argument with spaces"]):
                with self.subTest(args=args):
                    proc = subprocess.run(
                        ["sh", str(tools / "capture_stock.sh"), "run", "equals", "--",
                         str(workload), *args], env=env, capture_output=True, text=True,
                        timeout=20,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    expected = explicit + "\n" + ("".join(f"<{arg}>\n" for arg in args) or "<>\n")
                    self.assertEqual((root / "captures/equals.stdout").read_text(), expected)

    def test_capture_restore_finalizes_live_core_without_hiding_reload_failure(self):
        for reload_rc, state, trigger_rc, health_rc in (
            (0, "live", 0, 0), (3, "live", 0, 0), (3, "live", 9, 0),
            (0, "live", 9, 0), (2, None, 0, 0), (1, "live", 0, 0),
            (7, "live", 0, 0), (3, None, 0, 0), (3, "coming", 0, 0), (3, "going", 0, 0),
            (3, "live", 0, 1),
        ):
            with self.subTest(reload=reload_rc, state=state, trigger=trigger_rc, health=health_rc):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "tools/ioctl_capture").mkdir(parents=True)
                    (root / "bin").mkdir()
                    (root / "dev").mkdir()
                    (root / "dev/nvidia0").touch()
                    if state is not None:
                        (root / "sys/module/nvidia").mkdir(parents=True)
                        module = root / "sys/module/nvidia_rs"
                        module.mkdir(parents=True)
                        (module / "initstate").write_text(state + "\n")
                    source = (REPO / "tools/ioctl_capture/capture_stock.sh").read_text()
                    for name in ("sys", "proc", "dev"):
                        source = source.replace(f"/{name}/", f"{root}/{name}/")
                    script = root / "tools/ioctl_capture/capture_stock.sh"
                    script.write_text(source)
                    (root / "tools/dev_reload.sh").write_text(f"exit {reload_rc}\n")
                    (root / "tools/dev_health.sh").write_text(
                        f'printf "health:%s\\n" "$1"\nexit {health_rc}\n')
                    for name, body in {
                        "sync": "exit 0\n",
                        "sudo": 'case "$1" in\n'
                        'udevadm) printf "misc-replay\\n"; exit "$TRIGGER_STATUS" ;;\n'
                        'sh) printf "prepare-memory\\n"; exit 0 ;;\n'
                        'rm|rmmod) echo "cleanup:$*" ;;\n'
                        '*) exit 97 ;;\nesac\n',
                    }.items():
                        path = root / "bin" / name
                        path.write_text("#!/bin/sh\n" + body)
                        path.chmod(0o755)
                    env = dict(os.environ, PATH=f"{root / 'bin'}:{os.defpath}",
                               NV_RS_CAPTURE_BDF="0000:01:00.0",
                               TRIGGER_STATUS=str(trigger_rc))
                    proc = subprocess.run(["sh", str(script), "restore"], env=env,
                                          capture_output=True, text=True, timeout=5)
                    self.assertEqual(proc.returncode, reload_rc or trigger_rc, proc.stderr)
                    self.assertIn("prepare-memory", proc.stdout)
                    if state is None:
                        self.assertIn("cleanup:rm", proc.stdout)
                        self.assertIn(str(root / "dev/nvidia0"), proc.stdout)
                    else:
                        self.assertNotIn("cleanup:", proc.stdout)
                    self.assertEqual("misc-replay" in proc.stdout,
                                     reload_rc == 0 or (reload_rc == 3 and state == "live" and health_rc == 0))
                    self.assertEqual("health:pre" in proc.stdout, reload_rc == 3 and state == "live")
                    self.assertNotIn("health:post", proc.stdout)

    def test_snapshot_failure_stops_reload_before_teardown(self):
        for status in (1, 126):
            with self.subTest(status=status):
                proc, calls = self.exercise_reload("nvidia12", snapshot_status=status, persisted=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("cannot snapshot device aliases; no reload attempted", proc.stderr)
                self.assertIn("sudo:bash tools/bind_dev_nodes.sh --list-bound", proc.stderr)
                self.assertNotIn("service:", calls)
                for action in ("sudo:rmmod", "sudo:insmod", "--unbind"):
                    self.assertNotIn(action, proc.stdout + proc.stderr)

    def test_failed_unbind_restores_saved_aliases_without_unloading(self):
        proc, calls = self.exercise_reload("nvidiactl nvidia-uvm", unbind_status=1)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("bash tools/bind_dev_nodes.sh --bind --only nvidiactl nvidia-uvm", proc.stdout)
        self.assertNotIn("sudo:rmmod", proc.stderr)
        self.assertNotIn("sudo:insmod", proc.stderr)

    def test_failed_unbind_restores_persistence_without_unloading(self):
        for options in ({}, {"bind_status": 1}, {"start_status": 1},
                        {"verify_status": 1}, {"start_timeout": True}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload("nvidiactl nvidia-uvm",
                    unbind_status=1, persisted=True, **options)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("failed to unbind", proc.stderr)
                self.assertIn("bash tools/bind_dev_nodes.sh --bind --only", proc.stdout)
                self.assertNotIn("sudo:rmmod", proc.stderr)
                self.assertNotIn("sudo:insmod", proc.stderr)
                self.assertNotIn("health:post", calls)
                self.assertEqual(calls.count("timeout:--kill-after=5s 30s"), 2, calls)
                self.assertEqual(calls.count("health:pre"), 2, calls)
                if options.get("start_timeout"):
                    self.assertIn("systemd job may still be running", proc.stderr)
                    self.assertNotIn("is-active --quiet", calls)
                else:
                    self.assertEqual(calls.count("start nvidia-persistenced"), 1, calls)

    def test_display_timeout_does_not_restore_aliases_or_persistence(self):
        for module in ("nvidia_rs_modeset", "nvidia_rs_drm"):
            for status in (124, 1):
                with self.subTest(module=module, status=status):
                    proc, calls = self.exercise_reload("nvidia-modeset", persisted=True,
                                                       display_failure=(module, status))
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(f"fixture-rmmod:{module}", proc.stderr)
                    self.assertIn("service:stop nvidia-persistenced", calls)
                    self.assertNotIn("sudo:insmod", proc.stderr)
                    output = proc.stdout + proc.stderr + calls
                    for action in ("--bind --only", "service:start nvidia-persistenced"):
                        if status == 124:
                            self.assertNotIn(action, output)
                        else:
                            self.assertIn(action, output)

    def test_reload_restores_only_saved_mounts_including_gpu_only(self):
        for aliases in ("", "nvidia12", "nvidia-uvm nvidia12 nvidia-modeset"):
            with self.subTest(aliases=aliases):
                proc, calls = self.exercise_reload(aliases)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                calls = [line for line in proc.stdout.splitlines()
                         if line.startswith("bash tools/bind_dev_nodes.sh")]
                expected = ["bash tools/bind_dev_nodes.sh --unbind --only".split() + aliases.split()]
                if aliases:
                    expected.append(["bash", "tools/bind_dev_nodes.sh", "--bind", "--only"] + aliases.split())
                self.assertEqual([line.split() for line in calls], expected)


class TestBindDevNodesArguments(unittest.TestCase):
    def run_script(self, args, uvm_entry=None, node_names=(), unbind_success=False,
                   foreign_mount_ns=False, extra_env=None, container_marker=False):
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("bash not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dev", "sys", "proc", "bin"):
                (root / name).mkdir()
            modules = root / "sys/module"
            (modules / "nvidia_rs").mkdir(parents=True)
            if uvm_entry == "stock":
                (modules / "nvidia_uvm").mkdir()
            elif uvm_entry:
                (modules / uvm_entry).mkdir(exist_ok=True)
                (modules / "nvidia_uvm").symlink_to(uvm_entry)
            # Redirect fixed device paths and trap commands so regressions cannot
            # touch host devices. The stub makes an accidental --unbind observable.
            source = (REPO / "tools/bind_dev_nodes.sh").read_text()
            for name in ("dev", "sys", "proc"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            source = source.replace("/.dockerenv", f"{root}/.dockerenv").replace(
                "/run/.containerenv", f"{root}/run/.containerenv")
            script = root / "bind_dev_nodes.sh"
            script.write_text(source)
            for name in ("nvidiactl", *node_names):
                (root / "dev" / name).touch()
            if container_marker:
                (root / ".dockerenv").touch()
            if foreign_mount_ns:
                for pid in ("1", "self"):
                    (root / "proc" / pid / "ns").mkdir(parents=True)
                    (root / "proc" / pid / "ns" / "mnt").touch()
            log = root / "commands.log"
            for name in ("mountpoint", "mount", "umount", "mknod", "chmod", "rm", "rmdir",
                         "mkdir", "touch", "stat", "grep", "awk", "cat"):
                command = root / "bin" / name
                status = {"mountpoint": 1, "rm": 0}.get(name, 97) if unbind_success else 97
                command.write_text(
                    '#!/bin/sh\n'
                    'printf "%s\\n" "${0##*/} $*" >> "$NODE_COMMAND_LOG"\n'
                    f'exit {status}\n'
                )
                command.chmod(0o755)
            env = os.environ.copy()
            env.pop("NV_RS_BIND_ALLOW_NONHOST_NS", None)
            env.update(PATH=str(root / "bin"), NODE_COMMAND_LOG=str(log))
            env.update(extra_env or {})
            proc = subprocess.run(
                [bash, str(script), *args],
                env=env, capture_output=True, text=True, timeout=5,
            )
            return proc, log.read_text() if log.exists() else ""

    def test_unbind_ignores_noncanonical_gpu_names(self):
        valid = ("nvidia0", "nvidia12", "nvidia-uvm", "nvidia-modeset")
        foreign = ("nvidia0-backup", "nvidia1old", "nvidia01", "nvidia00", "nvidia12.bak")
        proc, calls = self.run_script(["--unbind"], node_names=valid + foreign,
                                      unbind_success=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        removals = [Path(line.split()[-1]).name for line in calls.splitlines()
                    if line.startswith("rm ")]
        self.assertCountEqual(removals, ("nvidiactl", *valid))
        for name in foreign:
            self.assertNotIn(f"/{name}", calls)

    def test_rejects_invalid_arguments_before_device_operations(self):
        for args in (
            ["--bind", "extra"], ["--unbind", "--help"], ["--unbind", "extra"],
            ["--help", "extra"], ["-h", "extra"], ["--bogus"], [""],
            ["--bind", "--only", "../nvidia0"], ["--unbind", "--only", "nvidia01"],
            ["--bind", "--only", "nvidia0", "nvidia0"], ["--list-bound", "--only"],
        ):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("Usage:", proc.stderr)
                self.assertEqual(calls, "")

    def test_help_exits_before_device_checks(self):
        for args in (["--help"], ["-h"]):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("Usage:", proc.stdout)
                self.assertEqual(proc.stderr, "")
                self.assertEqual(calls, "")

    def test_default_mode_remains_bind(self):
        for args in ([], ["--bind"]):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("nvidia-rs-rmapi-ctl not found", proc.stderr)
                self.assertEqual(calls, "")

    def test_bind_refuses_a_foreign_mount_namespace(self):
        proc, calls = self.run_script(["--bind"], foreign_mount_ns=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("not in the host mount namespace", proc.stderr)
        self.assertEqual(calls, "")
        proc, _ = self.run_script(["--bind"], foreign_mount_ns=True,
                                  extra_env={"NV_RS_BIND_ALLOW_NONHOST_NS": "1"})
        self.assertNotIn("not in the host mount namespace", proc.stderr)

    def test_bind_refuses_a_container_marker(self):
        proc, calls = self.run_script(["--bind"], container_marker=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("not in the host mount namespace", proc.stderr)
        self.assertEqual(calls, "")

    def test_builtin_uvm_sysfs_alias_allows_binding(self):
        proc, calls = self.run_script(["--bind"], uvm_entry="nvidia_rs")
        self.assertIn("nvidia-rs-rmapi-ctl not found", proc.stderr)
        self.assertEqual(calls, "")

    def test_stock_or_foreign_uvm_entry_blocks_binding(self):
        for entry in ("stock", "other_module"):
            with self.subTest(entry=entry):
                proc, calls = self.run_script(["--bind"], uvm_entry=entry)
                self.assertIn("stock NVIDIA kernel module", proc.stderr)
                self.assertEqual(calls, "")

    def test_bind_enforces_nvidia_caps_modes(self):
        bash = shutil.which("bash")
        if bash is None or not Path("/dev/null").is_char_device():
            self.skipTest("bash or /dev/null char device not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dev", "sys/module/nvidia_rs", "proc", "bin"):
                (root / name).mkdir(parents=True)
            (root / "dev/nvidia-rs-rmapi-ctl").symlink_to("/dev/null")
            (root / "proc/devices").write_text(
                "Character devices:\n195 nvidia-ctl\n195 nvidia-gpu\n235 nvidia-caps\n"
                "Block devices:\n"
            )
            source = (REPO / "tools/bind_dev_nodes.sh").read_text()
            for name in ("dev", "sys", "proc"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            script = root / "bind_dev_nodes.sh"
            script.write_text(source)
            log = root / "commands.log"
            for name in ("mknod", "chmod", "mountpoint", "mount", "umount", "rm", "mkdir"):
                cmd = root / "bin" / name
                status = 1 if name == "mountpoint" else 0
                cmd.write_text(
                    '#!/bin/sh\n'
                    'printf "%s\\n" "${0##*/} $*" >> "$NODE_COMMAND_LOG"\n'
                    f'exit {status}\n'
                )
                cmd.chmod(0o755)
            for name in ("grep", "awk", "stat"):
                real = shutil.which(name)
                if real is None:
                    self.skipTest(f"{name} not available")
                (root / "bin" / name).symlink_to(real)
            env = os.environ.copy()
            env.update(PATH=str(root / "bin"), NODE_COMMAND_LOG=str(log))
            proc = subprocess.run(
                [bash, str(script), "--bind"],
                env=env, capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = log.read_text().splitlines()
            caps = f"{root}/dev/nvidia-caps"
            self.assertIn(f"mknod -m 400 {caps}/nvidia-cap1 c 235 1", lines)
            self.assertIn(f"chmod 400 {caps}/nvidia-cap1", lines)
            self.assertIn(f"mknod -m 444 {caps}/nvidia-cap2 c 235 2", lines)
            self.assertIn(f"chmod 444 {caps}/nvidia-cap2", lines)
            self.assertIn(f"mknod -m 400 {caps}/nvidia-cap4323 c 235 4323", lines)
            self.assertIn(f"chmod 400 {caps}/nvidia-cap4323", lines)


class TestSelectedDeviceAliases(unittest.TestCase):
    def exercise(self, args, mounted=(), missing=(), foreign=(), caps=False,
                 symlink_sources=(), mount_error=0, unmount_error=False, vanish_after_ctl=False,
                 modeset_entry=None, stale=None, stale_fs="0:5", rdev=None):
        real_stat = shutil.which("stat")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dev", "sys", "proc", "bin"):
                (root / name).mkdir()
            if modeset_entry is not None:
                modules = root / "sys/module"
                (modules / "nvidia_rs_modeset").mkdir(parents=True)
                if modeset_entry == "stock":
                    (modules / "nvidia_modeset").mkdir()
                else:
                    (modules / modeset_entry).mkdir(exist_ok=True)
                    (modules / "nvidia_modeset").symlink_to(modeset_entry)
            (root / "proc/devices").write_text("Character devices:\n246 nvidia-caps\n" if caps else "")
            sources = {"nvidiactl": "nvidia-rs-rmapi-ctl", "nvidia12": "nvidia-rs-rmapi-gpu12",
                       "nvidia-uvm": "nvidia-rs-uvm", "nvidia-modeset": "nvidia-rs-modeset"}
            for alias, src in sources.items():
                if alias not in missing:
                    (root / "dev" / src).write_text("source")
                dest = root / "dev" / alias
                if alias in mounted and alias not in foreign and alias not in (stale or {}):
                    dest.hardlink_to(root / "dev" / src)
                else:
                    dest.write_text("unrelated")
                if alias in symlink_sources:
                    source_path = root / "dev" / src
                    actual = source_path.with_name(src + ".real")
                    source_path.rename(actual)
                    source_path.symlink_to(actual.name)
            (root / "dev/nvidia0-backup").write_text("unrelated")
            # Stale aliases: the mount on the alias names its root (source) as the kernel prints it.
            if stale is not None:
                lines = [f"22 1 0:5 / {root}/dev rw,nosuid shared:2 - devtmpfs udev rw"]
                # A tuple of roots gives several records at one alias, in that order (an overmount).
                records = [(alias, mount_root) for alias, roots in stale.items()
                           for mount_root in ((roots,) if isinstance(roots, str) else roots)]
                for mount_id, (alias, mount_root) in enumerate(records, 30):
                    lines.append(f"{mount_id} 22 {stale_fs} {mount_root} {root}/dev/{alias} "
                                 "rw,nosuid shared:2 - devtmpfs udev rw")
                (root / "proc/self").mkdir()
                (root / "proc/self/mountinfo").write_text("\n".join(lines) + "\n")
            source = (REPO / "tools/bind_dev_nodes.sh").read_text()
            for name in ("dev", "sys", "proc"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            # Regular files stand in for devices; actual inode comparisons remain unchanged.
            source = source.replace(" -c ", " -f ")
            script = root / "bind.sh"
            script.write_text(source)
            for name in ("mountpoint", "mount", "umount", "mknod", "chmod"):
                command = root / "bin" / name
                command.write_text(
                    "#!/bin/sh\n"
                    'printf "%s\\n" "${0##*/} $*" >> "$TEST_ROOT/calls"\n'
                    'if [ "${0##*/}" = mountpoint ]; then\n'
                    '  [ "$TEST_MOUNT_ERROR" -eq 0 ] || exit "$TEST_MOUNT_ERROR"\n'
                    '  for path do :; done\n'
                    '  case " $TEST_MOUNTS " in *" ${path##*/} "*) exit 0;; *) exit 32;; esac\n'
                    'fi\n'
                    'if [ "${0##*/}" = umount ] && [ "$TEST_UNMOUNT_ERROR" = 1 ]; then exit 1; fi\n'
                    'if [ "$TEST_VANISH" = 1 ] && [ "$0" = "$TEST_ROOT/bin/mount" ]; then\n'
                    '  case "$*" in */dev/nvidiactl) rm -f "$TEST_ROOT/dev/nvidia-rs-rmapi-gpu12" "$TEST_ROOT/dev/nvidia-rs-modeset";; esac\n'
                    'fi\n'
                )
                command.chmod(0o755)
            if rdev:
                # Regular files all report device 0:0; rdev gives an alias another "%t:%T" for stat.
                cases = "".join(f'  {alias}) echo {value}; exit 0;;\n' for alias, value in rdev.items())
                (root / "bin/stat").write_text("#!/bin/sh\nfor path do :; done\ncase \"${path##*/}\" in\n"
                                               f"{cases}esac\nexec {real_stat} \"$@\"\n")
                (root / "bin/stat").chmod(0o755)
            env = dict(os.environ, PATH=f"{root}/bin:{os.defpath}", TEST_ROOT=td,
                       TEST_MOUNTS=" ".join(mounted), TEST_MOUNT_ERROR=str(mount_error),
                       TEST_UNMOUNT_ERROR=str(int(unmount_error)), TEST_VANISH=str(int(vanish_after_ctl)))
            proc = subprocess.run(["bash", str(script), *args], env=env,
                                  capture_output=True, text=True, timeout=5)
            log = root / "calls"
            return proc, log.read_text().splitlines() if log.exists() else []

    def test_snapshot_ignores_unmounted_and_noncanonical_names(self):
        proc, calls = self.exercise(["--list-bound"], mounted=("nvidia12", "nvidia-modeset", "nvidia0-backup"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(set(proc.stdout.split()), {"nvidia12", "nvidia-modeset"})
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_refuses_foreign_mount_before_mutation(self):
        proc, calls = self.exercise(["--list-bound"], mounted=("nvidia12",), foreign=("nvidia12",))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing unrelated mount", proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_refuses_symlinked_source_even_with_matching_inode(self):
        proc, calls = self.exercise(["--list-bound"], mounted=("nvidia12",), symlink_sources=("nvidia12",))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing unrelated mount", proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_lists_alias_whose_own_source_was_deleted(self):
        # A raw rmmod deletes /dev/nvidia-rs-uvm but leaves the bind mount; after a reload udev makes a new node.
        for missing in (("nvidia-uvm",), ()):
            with self.subTest(source_missing=bool(missing)):
                proc, calls = self.exercise(["--list-bound"], mounted=("nvidia-uvm",), missing=missing,
                                            stale={"nvidia-uvm": "/nvidia-rs-uvm//deleted"})
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stdout.split(), ["nvidia-uvm"])
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_still_refuses_other_deleted_or_live_sources(self):
        for mount_root, fs in (("/nvidia-rs-rmapi-gpu12//deleted", "0:5"), ("/nvidia-uvm//deleted", "0:5"),
                               ("/nvidia-rs-uvm", "0:5"), ("/nvidia-rs-uvm//deleted", "0:99")):
            with self.subTest(root=mount_root, fs=fs):
                proc, calls = self.exercise(["--list-bound"], mounted=("nvidia-uvm",),
                                            stale={"nvidia-uvm": mount_root}, stale_fs=fs)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("refusing unrelated mount", proc.stderr)
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_refuses_stale_record_hidden_by_another_mount(self):
        # Two records at the alias (an unrelated mount over or under our deleted node's bind): ambiguous, refused.
        for roots in (("/nvidia-rs-uvm//deleted", "/nvidia-uvm"), ("/nvidia-uvm", "/nvidia-rs-uvm//deleted"),
                      ("/nvidia-rs-uvm//deleted", "/nvidia-rs-uvm//deleted")):
            with self.subTest(roots=roots):
                proc, calls = self.exercise(["--list-bound"], mounted=("nvidia-uvm",),
                                            stale={"nvidia-uvm": roots})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("refusing unrelated mount", proc.stderr)
                self.assertEqual(proc.stdout, "")
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_stale_alias_with_the_live_device_number_is_kept_on_bind(self):
        # The stale mount still opens the live device: --bind leaves it, so a failed rebind cannot drop the alias.
        stale = {"nvidia-uvm": "/nvidia-rs-uvm//deleted"}
        proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls), calls)

    def test_stale_alias_is_replaced_on_bind_and_dropped_on_unbind(self):
        stale = {"nvidia-uvm": "/nvidia-rs-uvm//deleted"}
        proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale,
                                    rdev={"nvidia-uvm": "c3:1"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        mutations = [line for line in calls if not line.startswith("mountpoint ")]
        self.assertEqual(len(mutations), 2, calls)
        self.assertTrue(mutations[0].startswith("umount ") and mutations[0].endswith("/dev/nvidia-uvm"), calls)
        command, src, dst = mutations[1].rsplit(" ", 2)
        self.assertEqual(command, "mount --bind", calls)
        self.assertTrue(src.endswith("/dev/nvidia-rs-uvm") and dst.endswith("/dev/nvidia-uvm"), calls)
        # A deleted node of the same name on another filesystem is not ours: --bind keeps today's handling.
        proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale,
                                    stale_fs="0:99")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls), calls)
        proc, calls = self.exercise(["--unbind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(any(line.startswith("umount ") and line.endswith("/dev/nvidia-uvm") for line in calls),
                        calls)

    def test_snapshot_reports_mountpoint_errors_without_mutation(self):
        for status in (1, 126):
            with self.subTest(status=status):
                proc, calls = self.exercise(["--list-bound"], mount_error=status)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(f"mountpoint exit {status}", proc.stderr)
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_selection_limits_bind_and_unbind(self):
        for mode in ("--bind", "--unbind"):
            with self.subTest(mode=mode):
                mounted = ("nvidia12", "nvidia-uvm") if mode == "--unbind" else ()
                proc, calls = self.exercise([mode, "--only", "nvidia12"], mounted=mounted)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                mutations = [line for line in calls if not line.startswith("mountpoint ")]
                self.assertEqual(len(mutations), 1, calls)
                self.assertTrue(mutations[0].endswith("/dev/nvidia12"), calls)
                self.assertNotIn("/dev/nvidia-uvm", "\n".join(calls))

    def test_selective_unbind_stops_at_first_failure(self):
        proc, calls = self.exercise(["--unbind", "--only", "nvidiactl", "nvidia-uvm"],
                                    mounted=("nvidiactl", "nvidia-uvm"), unmount_error=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any(line.startswith("umount ") and line.endswith("/dev/nvidiactl") for line in calls))
        self.assertNotIn("/dev/nvidia-uvm", "\n".join(calls))

    def test_missing_selected_source_does_not_skip_healthy_alias(self):
        proc, calls = self.exercise(["--bind", "--only", "nvidiactl", "nvidia12"], missing=("nvidiactl",))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot restore selected alias nvidiactl", proc.stderr)
        self.assertTrue(any(line.startswith("mount --bind ") and line.endswith("/dev/nvidia12")
                            for line in calls), calls)

    def test_selected_source_disappearing_after_preflight_is_failure(self):
        for alias in ("nvidia12", "nvidia-modeset"):
            with self.subTest(alias=alias):
                proc, calls = self.exercise(["--bind", "--only", "nvidiactl", alias],
                                            vanish_after_ctl=True)
                self.assertNotEqual(proc.returncode, 0, calls)
                self.assertTrue(any(line.startswith("mount --bind ") and
                                    line.endswith("/dev/nvidiactl") for line in calls), calls)
                self.assertFalse(any(line.startswith("mount --bind ") and
                                     line.endswith("/dev/" + alias) for line in calls), calls)

    def test_selection_preserves_legacy_capability_provisioning(self):
        for aliases, count in (([], 0), (["nvidia12"], 0), (["nvidia-modeset"], 0),
                               (["nvidiactl"], 3), (["nvidia-uvm"], 3)):
            with self.subTest(aliases=aliases):
                proc, calls = self.exercise(["--bind", "--only", *aliases], caps=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                created = [line for line in calls if line.startswith("mknod ")]
                self.assertEqual(len(created), count, calls)
                self.assertTrue(all("/dev/nvidia-caps/nvidia-cap" in line for line in created), calls)

    def test_empty_selection_leaves_standard_aliases_untouched(self):
        for mode in ("--bind", "--unbind"):
            proc, calls = self.exercise([mode, "--only"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(calls, [])

    def test_modeset_sysfs_compat_allows_bind_while_stock_blocks(self):
        for args in (["--bind", "--only", "nvidia-modeset"], ["--bind"]):
            with self.subTest(args=args, modeset_entry="nvidia_rs_modeset"):
                proc, calls = self.exercise(args, modeset_entry="nvidia_rs_modeset")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue(any(line.startswith("mount --bind ") and
                                    line.endswith("/dev/nvidia-modeset") for line in calls), calls)
        proc, calls = self.exercise(["--bind", "--only", "nvidia-modeset"], modeset_entry="stock")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot restore selected alias nvidia-modeset", proc.stderr)
        self.assertFalse(any(line.endswith("/dev/nvidia-modeset") for line in calls), calls)

        proc, calls = self.exercise(["--bind"], modeset_entry="stock")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(any(line.endswith("/dev/nvidia-modeset") for line in calls), calls)


class TestExtractGv100Firmware(unittest.TestCase):
    def test_atomic_write_sets_readable_mode_and_preserves_existing_metadata(self):
        spec = importlib.util.spec_from_file_location(
            "extract_gv100_firmware", REPO / "tools/extract_gv100_firmware.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "manifest.json"
            mod._atomic_write_bytes(p, b"first\n")
            self.assertEqual(p.read_bytes(), b"first\n")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)

            p.chmod(0o640)
            st_before = p.stat()
            with mock.patch.object(mod.os, "chown", wraps=mod.os.chown) as chown_mock:
                mod._atomic_write_bytes(p, b"second\n")
            self.assertEqual(p.read_bytes(), b"second\n")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o640)
            chown_mock.assert_called_once()
            self.assertEqual(chown_mock.call_args.args[1:], (st_before.st_uid, st_before.st_gid))

    def test_missing_rm_object_gives_clean_error(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
             "--rm-object", "/nonexistent/nv-kernel.o_binary"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("kernel object not found", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_legacy_family_check_mode_does_not_write_and_detects_staleness(self):
        if not STOCK_OBJ.is_file():
            self.skipTest("580.178.04 nv-kernel.o_binary not present on host")
        with tempfile.TemporaryDirectory() as td:
            out_gv = Path(td) / "gv100.fw"
            out_gm = Path(td) / "gm20x.fw"
            manifest = Path(td) / "gv100.json"

            # --check on missing gm20x.fw must fail and NOT create gm20x.fw
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_gm.exists(), "--check must never write gm20x.fw")

            # Extract gm20x.fw, then --check must pass
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_gm.is_file())

            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # Corrupt one byte -> --check must fail
            data = bytearray(out_gm.read_bytes())
            data[-1] ^= 0xff
            out_gm.write_bytes(bytes(data))
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
