#!/usr/bin/env python3
"""Offline unit tests for capture_stock.sh, replay_live.sh, run_native_hello.py, and bringup_verdict.py."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
CAPTURE_ENV_KEYS = {
    "CAPTURE_ALLOW_WORKLOAD_FAIL",
    "CAPTURE_BUILD_DIR",
    "CAPTURE_ROOT",
    "CAPTURE_SUDO",
    "CAPTURE_TIMEOUT",
    "NV_CAPTURE_ALLOW_WORKLOAD_FAIL",
    "NV_CAPTURE_BUILD_DIR",
    "NV_CAPTURE_LIBRARY_PATH",
    "NV_CAPTURE_PCI_BUS_ID",
    "NV_CAPTURE_ROOT",
    "NV_RS_CAPTURE_BDF",
    "STOCK_SRC",
}


def capture_env(**overrides: str) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in CAPTURE_ENV_KEYS}
    env.update(overrides)
    return env


def load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBringupVerdict(unittest.TestCase):
    def test_pri_error_words_cannot_confirm_register_state(self):
        mod = load_module("bringup_verdict", "tools/bringup_verdict.py")
        # The low bits of these error words happen to match the success masks.
        bar1 = {"result": "00000000", "block_1704_after_bind": "badf0000",
                "bind_status_1710": "badf1000"}
        reasons = mod.bar1_failures(True, bar1)
        self.assertTrue(any("0x1704 AFTER THE BIND" in reason for reason in reasons))
        self.assertTrue(any("BIND STATUS 0x1710" in reason for reason in reasons))
        reasons = mod.failures(8, {"sec2_stop": "bad00005"}, {}, None)
        self.assertTrue(any("SEC2 NOT CONFIRMED STOPPED" in reason for reason in reasons))

    def test_builtin_check_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools/bringup_verdict.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("cases passed", res.stdout)

    def test_malformed_and_bus_error_values(self) -> None:
        mod = load_module("bringup_verdict", "tools/bringup_verdict.py")
        self.assertEqual(mod.outcome({"stage": None}, mod.ACR_COMPLETED), "invalid")
        self.assertEqual(mod.outcome({"stage": "-1"}, mod.ACR_COMPLETED), "invalid")
        self.assertEqual(mod.outcome({"stage": "100000000"}, mod.ACR_COMPLETED), "invalid")
        self.assertEqual(mod.outcome({"stage": "00080000"}, mod.ACR_COMPLETED), "completed")


class TestRunNativeHello(unittest.TestCase):
    def test_import_has_no_side_effects_and_helpers_handle_missing(self) -> None:
        mod = load_module("run_native_hello", "tools/run_native_hello.py")
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(mod.binding(Path(td)))
        self.assertIsNone(mod.resolve_libcuda("\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n"))
        self.assertIsNone(mod.resolve_libcuda("\tlibcuda.so.1 => not found\n"))

    def test_main_refuses_unbound_device_cleanly(self) -> None:
        mod = load_module("run_native_hello", "tools/run_native_hello.py")
        with self.assertRaises(SystemExit) as ctx:
            mod.main(["--pci", "ffff:ff:ff.0", "--expect-pci-driver", "nvidia_rs", "--label", "test"])
        self.assertIn("refusing mismatched PCI driver: None", str(ctx.exception))


class TestCaptureAndReplayScripts(unittest.TestCase):
    def test_shell_syntax_clean(self) -> None:
        for script in ("tools/ioctl_capture/capture_stock.sh", "tools/ioctl_capture/replay_live.sh"):
            res = subprocess.run(["sh", "-n", str(ROOT / script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"{script}: {res.stderr}")

    def test_capture_stock_rejects_bad_bdf_and_path_traversal(self) -> None:
        script = str(ROOT / "tools/ioctl_capture/capture_stock.sh")
        for bad_bdf in ("", "0000:01:00.0;id", "0000:01:00.8", "0000:01:00.A", "ffff:ff:ff.0"):
            env = capture_env(NV_RS_CAPTURE_BDF=bad_bdf)
            res = subprocess.run(["sh", script, "swap"], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 2, f"bdf={bad_bdf!r}: {res.stdout}{res.stderr}")

        for bad_name in ("../escape", "/abs", "a/../b", "bad name", "trailing/"):
            res = subprocess.run(
                ["sh", script, "run", bad_name, "--", "true"],
                env=capture_env(), capture_output=True, text=True)
            self.assertEqual(res.returncode, 2, f"name={bad_name!r}: {res.stdout}{res.stderr}")

        res_nocmd = subprocess.run(
            ["sh", script, "run", "okname", "--"],
            env=capture_env(), capture_output=True, text=True)
        self.assertEqual(res_nocmd.returncode, 2, res_nocmd.stdout + res_nocmd.stderr)

        res_extra = subprocess.run(
            ["sh", script, "restore", "extra"],
            env=capture_env(), capture_output=True, text=True)
        self.assertEqual(res_extra.returncode, 2, res_extra.stdout + res_extra.stderr)

    def test_capture_stock_run_propagates_exit_code_and_creates_subdir(self) -> None:
        script = str(ROOT / "tools/ioctl_capture/capture_stock.sh")
        with tempfile.TemporaryDirectory() as td:
            # Run inside a temporary copy layout so repo captures/ stays clean.
            tmp_root = Path(td)
            (tmp_root / "tools/ioctl_capture").mkdir(parents=True)
            for name in ("capture_stock.sh", "nv_ioctl_capture.c"):
                (tmp_root / "tools/ioctl_capture" / name).write_text(
                    (ROOT / "tools/ioctl_capture" / name).read_text()
                )
            tmp_script = str(tmp_root / "tools/ioctl_capture/capture_stock.sh")
            # Existing permissive capture artifacts must be tightened before use.
            (tmp_root / "captures/sub").mkdir(parents=True)
            for suffix in ("jsonl", "stdout", "stderr", "verdict"):
                artifact = tmp_root / f"captures/sub/ok_case.{suffix}"
                artifact.write_text("old private data\n")
                artifact.chmod(0o644)
            ok = subprocess.run(
                ["sh", tmp_script, "run", "sub/ok_case", "--", "sh", "-c", "echo hi"],
                env=capture_env(),
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertTrue((tmp_root / "captures/sub/ok_case.jsonl").is_file())
            self.assertEqual((tmp_root / "captures/sub/ok_case.stdout").read_text(), "hi\n")
            self.assertEqual(
                (tmp_root / "captures/sub/ok_case.verdict").read_text(),
                "exit=0 records=0\n")
            for suffix in ("jsonl", "stdout", "stderr", "verdict"):
                mode = (tmp_root / f"captures/sub/ok_case.{suffix}").stat().st_mode & 0o777
                self.assertEqual(mode, 0o600, f"ok_case.{suffix} mode={mode:o}")

            # A caller can isolate one invocation's artifacts.  The preload
            # library stays under the trusted checkout and is removed afterward.
            private_root = tmp_root / "private-run"
            isolated = subprocess.run(
                ["sh", tmp_script, "run", "isolated", "--", "sh", "-c", "echo isolated"],
                env=capture_env(NV_CAPTURE_ROOT=str(private_root)),
                capture_output=True,
                text=True,
            )
            self.assertEqual(isolated.returncode, 0, isolated.stdout + isolated.stderr)
            self.assertFalse((tmp_root / "captures" / "isolated.jsonl").exists())
            for suffix in ("jsonl", "stdout", "stderr", "verdict"):
                artifact = private_root / f"isolated.{suffix}"
                self.assertTrue(artifact.is_file(), artifact)
                self.assertEqual(artifact.stat().st_mode & 0o777, 0o600)
            self.assertFalse((private_root / ".build").exists())
            self.assertEqual(list((tmp_root / "captures/.build").glob("run.*")), [])

            # Artifact-root names are ordinary file-system paths, not LD_PRELOAD
            # values.  Spaces, colons, dollar tokens, and a trailing newline are
            # therefore preserved rather than interpreted or trimmed.
            for index, special_root in enumerate((
                tmp_root / "private run",
                tmp_root / "private:root",
                tmp_root / "$ORIGIN",
                tmp_root / "${LIB}",
                tmp_root / "$PLATFORM",
                Path(str(tmp_root / "trailing\nroot")),
            )):
                name = f"special-{index}"
                special = subprocess.run(
                    ["sh", tmp_script, "run", name, "--", "true"],
                    env=capture_env(NV_CAPTURE_ROOT=str(special_root)),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    special.returncode, 0,
                    special.stdout + special.stderr,
                )
                self.assertTrue((special_root / f"{name}.jsonl").is_file())

            # The checkout's build path is the LD_PRELOAD value, so it remains
            # subject to loader delimiter and token restrictions.
            space_checkout = tmp_root / "checkout with space"
            space_tools = space_checkout / "tools/ioctl_capture"
            space_tools.mkdir(parents=True)
            for name in ("capture_stock.sh", "nv_ioctl_capture.c"):
                (space_tools / name).write_text(
                    (tmp_root / "tools/ioctl_capture" / name).read_text()
                )
            unsafe_build = subprocess.run(
                ["sh", str(space_tools / "capture_stock.sh"), "run", "unsafe", "--", "true"],
                env=capture_env(),
                capture_output=True,
                text=True,
            )
            self.assertEqual(unsafe_build.returncode, 2, unsafe_build.stdout + unsafe_build.stderr)
            self.assertIn("loader-incompatible capture build path", unsafe_build.stderr)

            # A refused rerun must preserve the previous capture diagnostics.
            for suffix in ("jsonl", "stdout", "stderr", "verdict"):
                artifact = tmp_root / f"captures/sub/preflight_case.{suffix}"
                artifact.write_text("previous diagnostics\n")
                artifact.chmod(0o644)
            refused = subprocess.run(
                ["sh", tmp_script, "run", "sub/preflight_case", "--", "true"],
                env=capture_env(CAPTURE_TIMEOUT="0"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
            for suffix in ("jsonl", "stdout", "stderr", "verdict"):
                artifact = tmp_root / f"captures/sub/preflight_case.{suffix}"
                self.assertEqual(artifact.read_text(), "previous diagnostics\n")
                self.assertEqual(artifact.stat().st_mode & 0o777, 0o600)

            fail = subprocess.run(
                ["sh", tmp_script, "run", "sub/fail_case", "--", "sh", "-c", "exit 7"],
                env=capture_env(),
                capture_output=True,
                text=True,
            )
            self.assertEqual(fail.returncode, 7, fail.stdout + fail.stderr)
            self.assertIn("exit=7", fail.stdout)
            self.assertEqual(
                (tmp_root / "captures/sub/fail_case.verdict").read_text(),
                "exit=7 records=0\n")

            # NV_CAPTURE_ALLOW_WORKLOAD_FAIL=1 permits ordinary non-zero workload exits when
            # ioctl records were captured, but keeps sudo failures, empty captures (0 records),
            # launch errors (126/127), and timeouts (124) fatal.
            allow_env = capture_env(NV_CAPTURE_ALLOW_WORKLOAD_FAIL="1")
            allowed = subprocess.run(
                [
                    "sh",
                    tmp_script,
                    "run",
                    "sub/allowed_fail",
                    "--",
                    "sh",
                    "-c",
                    'printf "{}\\n" >> "$NV_CAPTURE_OUT"; exit 7',
                ],
                env=allow_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(allowed.returncode, 0, allowed.stdout + allowed.stderr)
            self.assertEqual(
                (tmp_root / "captures/sub/allowed_fail.verdict").read_text(),
                "exit=7 records=1\n")

            empty_fail = subprocess.run(
                ["sh", tmp_script, "run", "sub/empty_fail", "--", "sh", "-c", "exit 7"],
                env=allow_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(empty_fail.returncode, 7, empty_fail.stdout + empty_fail.stderr)

            sudo_fail = subprocess.run(
                ["sh", tmp_script, "run", "sub/sudo_fail", "--", "true"],
                env=capture_env(
                    NV_CAPTURE_ALLOW_WORKLOAD_FAIL="1", CAPTURE_SUDO="false"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(sudo_fail.returncode, 1, sudo_fail.stdout + sudo_fail.stderr)

            missing = subprocess.run(
                ["sh", tmp_script, "run", "sub/missing_bin", "--", "/nonexistent/capture_bin"],
                env=allow_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(missing.returncode, 127, missing.stdout + missing.stderr)

            timed = subprocess.run(
                ["sh", tmp_script, "run", "sub/timeout_case", "--", "sleep", "5"],
                env={**allow_env, "CAPTURE_TIMEOUT": "1"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(timed.returncode, 124, timed.stdout + timed.stderr)
            self.assertEqual(
                (tmp_root / "captures/sub/timeout_case.verdict").read_text(),
                "exit=124 records=0\n")

            # A verdict-persistence failure must not replace a timeout status:
            # the caller still needs the timeout to gate module restoration.
            fake_bin = tmp_root / "fake-bin"
            fake_bin.mkdir()
            real_chmod = shutil.which("chmod")
            self.assertIsNotNone(real_chmod)
            fake_chmod = fake_bin / "chmod"
            fake_chmod.write_text(
                "#!/bin/sh\n"
                "if [ -n \"${FAKE_CHMOD_FAIL_MARKER:-}\" ] && "
                "[ -e \"$FAKE_CHMOD_FAIL_MARKER\" ]; then\n"
                "  for arg in \"$@\"; do\n"
                "    case \"$arg\" in\n"
                "    */status_verdict.verdict) exit 1 ;;\n"
                "    esac\n"
                "  done\n"
                "fi\n"
                f"exec {real_chmod} \"$@\"\n"
            )
            fake_chmod.chmod(0o755)
            chmod_marker = tmp_root / "chmod-failure.enabled"
            status_preserved = subprocess.run(
                [
                    "sh",
                    tmp_script,
                    "run",
                    "sub/status_verdict",
                    "--",
                    "sh",
                    "-c",
                    'touch "$FAKE_CHMOD_FAIL_MARKER"; exec sleep 5',
                ],
                env=capture_env(
                    PATH=f"{fake_bin}:{os.environ['PATH']}",
                    CAPTURE_TIMEOUT="1",
                    FAKE_CHMOD_FAIL_MARKER=str(chmod_marker),
                    NV_CAPTURE_ALLOW_WORKLOAD_FAIL="1",
                ),
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                status_preserved.returncode, 124,
                status_preserved.stdout + status_preserved.stderr,
            )
            self.assertIn("could not persist the capture verdict", status_preserved.stderr)

            for bad_timeout in ("--help", "0", "00", "000", "-5", "abc"):
                bad_to = subprocess.run(
                    ["sh", tmp_script, "run", "sub/bad_timeout", "--", "true"],
                    env={**allow_env, "CAPTURE_TIMEOUT": bad_timeout},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(bad_to.returncode, 2, f"timeout={bad_timeout!r}: {bad_to.stdout}{bad_to.stderr}")

    def test_capture_signal_traps_preserve_signal_status(self) -> None:
        source = (ROOT / "tools/ioctl_capture/capture_stock.sh").read_text()
        self.assertIn("trap 'exit 129' 1", source)
        self.assertIn("trap 'exit 130' 2", source)
        self.assertIn("trap 'exit 143' 15", source)
        self.assertNotIn("trap 'exit 2' 1 2 15", source)

    def test_replay_live_uses_run_specific_artifacts_and_lock(self) -> None:
        source = (ROOT / "tools/ioctl_capture/replay_live.sh").read_text()
        self.assertIn('flock -n 9', source)
        self.assertIn('mktemp -d "$PWD/captures/ours/replay.XXXXXX"', source)
        self.assertIn('NV_CAPTURE_ROOT="$run_dir"', source)
        self.assertNotIn('NV_CAPTURE_BUILD_DIR', source)
        self.assertNotIn('captures/ours/$name.jsonl', source)

    def test_replay_live_serializes_handoff_and_survives_parent_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tool_dir = root / "tools/ioctl_capture"
            tool_dir.mkdir(parents=True)
            (root / "captures/golden").mkdir(parents=True)
            (root / "captures/golden/stock-620.73.04.json").write_text("{}\n")
            (root / "tools/fake-nvidia-rs").write_text("")
            (root / "tools/dev_health.sh").write_text("#!/bin/sh\nexit 0\n")

            source = (ROOT / "tools/ioctl_capture/replay_live.sh").read_text()
            module_check = (
                '[ -d /sys/module/nvidia_rs ] || '
                '{ echo "nvidia_rs is not loaded"; exit 1; }'
            )
            self.assertIn(module_check, source)
            source = source.replace(
                module_check,
                '[ -f tools/fake-nvidia-rs ] || '
                '{ echo "nvidia_rs is not loaded"; exit 1; }',
            )
            script = tool_dir / "replay_live.sh"
            script.write_text(source)

            (tool_dir / "capture_stock.sh").write_text(textwrap.dedent("""\
                #!/bin/sh
                set -eu
                [ "$1" = "run" ] || exit 2
                name=$2
                shift 2
                [ "$1" = "--" ] && shift
                capture_root=${NV_CAPTURE_ROOT:?}
                mkdir -p "$capture_root"
                printf '{}\\n' > "$capture_root/$name.jsonl"
                : > "$capture_root/$name.stdout"
                : > "$capture_root/$name.stderr"
                printf 'exit=0 records=1\\n' > "$capture_root/$name.verdict"
                if [ -n "${FAKE_CAPTURE_RELEASE:-}" ]; then
                    trap '' HUP TERM INT
                    : > "$FAKE_CAPTURE_MARKER"
                    waited=0
                    while [ ! -e "$FAKE_CAPTURE_RELEASE" ]; do
                        waited=$((waited + 1))
                        if [ "$waited" -gt 10 ]; then
                            echo "fake capture release watchdog expired" >&2
                            exit 99
                        fi
                        sleep 1
                    done
                    : > "$FAKE_CAPTURE_DONE"
                fi
                """))
            (tool_dir / "replay_diff.py").write_text(textwrap.dedent("""\
                #!/usr/bin/env python3
                import json
                import os
                from pathlib import Path
                import sys

                candidate = Path(sys.argv[4])
                verdict = candidate.with_suffix(".verdict")
                if not verdict.is_file():
                    raise SystemExit(f"missing verdict for {candidate}")
                baseline = Path(sys.argv[sys.argv.index("--baseline") + 1])
                update = "--update-baseline" in sys.argv
                if update:
                    baseline.parent.mkdir(parents=True, exist_ok=True)
                    baseline.write_text("[]\\n")
                record = {
                    "candidate": str(candidate),
                    "verdict": str(verdict),
                    "baseline": str(baseline),
                    "update": update,
                }
                with open(os.environ["FAKE_DIFF_LOG"], "a") as log:
                    log.write(json.dumps(record) + "\\n")
                """))

            diff_log = root / "diff.jsonl"
            normal = subprocess.run(
                ["sh", str(script), "--update"],
                cwd=root,
                env=capture_env(FAKE_DIFF_LOG=str(diff_log)),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(normal.returncode, 0, normal.stdout + normal.stderr)
            records = [json.loads(line) for line in diff_log.read_text().splitlines()]
            self.assertEqual(len(records), 3)
            for record in records:
                candidate = Path(record["candidate"])
                verdict = Path(record["verdict"])
                self.assertTrue(candidate.is_file())
                self.assertTrue(verdict.is_file())
                self.assertEqual(candidate.parent, verdict.parent)
                self.assertTrue(candidate.parent.name.startswith("replay."))
                self.assertTrue(record["update"])

            marker = root / "capture.started"
            done = root / "capture.done"
            release = root / "capture.release"
            block_env = capture_env(
                FAKE_CAPTURE_RELEASE=str(release),
                FAKE_CAPTURE_MARKER=str(marker),
                FAKE_CAPTURE_DONE=str(done),
                FAKE_DIFF_LOG=str(root / "blocked-diff.jsonl"),
            )
            first = None
            try:
                with (root / "first.stdout").open("w") as stdout, \
                        (root / "first.stderr").open("w") as stderr:
                    first = subprocess.Popen(
                        ["sh", str(script)],
                        cwd=root,
                        env=block_env,
                        stdout=stdout,
                        stderr=stderr,
                    )
                    deadline = time.monotonic() + 5
                    while not marker.exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(marker.exists(), "fake capture did not start")

                    overlap = subprocess.run(
                        ["sh", str(script)], cwd=root, env=block_env,
                        capture_output=True, text=True, timeout=5)
                    self.assertEqual(overlap.returncode, 2, overlap.stdout + overlap.stderr)
                    self.assertIn("another live replay", overlap.stderr)

                    first.terminate()
                    first.wait(timeout=5)
                    after_parent = subprocess.run(
                        ["sh", str(script)], cwd=root, env=block_env,
                        capture_output=True, text=True, timeout=5)
                    self.assertEqual(
                        after_parent.returncode, 2,
                        after_parent.stdout + after_parent.stderr,
                    )
                    self.assertIn("another live replay", after_parent.stderr)

                    release.touch()
                    deadline = time.monotonic() + 6
                    while not done.exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(done.exists(), "surviving capture child did not finish")
            finally:
                release.touch()
                if first is not None and first.poll() is None:
                    first.terminate()
                    first.wait(timeout=5)

            deadline = time.monotonic() + 6
            while True:
                released = subprocess.run(
                    ["sh", str(script)], cwd=root,
                    env=capture_env(FAKE_DIFF_LOG=str(root / "released-diff.jsonl")),
                    capture_output=True, text=True, timeout=10)
                if released.returncode == 0:
                    break
                self.assertEqual(
                    released.returncode, 2,
                    released.stdout + released.stderr,
                )
                self.assertIn("another live replay", released.stderr)
                if time.monotonic() >= deadline:
                    self.fail("surviving capture child did not release the replay lock")
                time.sleep(0.02)

    def test_replay_live_arguments_without_golden(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "tools/ioctl_capture/replay_live.sh"
            script.parent.mkdir(parents=True)
            script.write_text((ROOT / "tools/ioctl_capture/replay_live.sh").read_text())

            def run(*args):
                return subprocess.run(
                    ["sh", script, *args], env=capture_env(),
                    capture_output=True, text=True, timeout=5)

            for flag in ("-h", "--help"):
                result = run(flag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--update", result.stdout)
                self.assertIn("baseline", result.stdout)
                self.assertEqual(result.stderr, "")
            self.assertFalse((root / "captures").exists())

            for args in (("--bogus",), ("--update", "extra"), ("--help", "--update"), ("--update", "-h")):
                result = run(*args)
                self.assertEqual(result.returncode, 2, args)
                self.assertIn("usage:", result.stderr)

            pinned_env = capture_env(NV_CAPTURE_PCI_BUS_ID="0000:b3:00.0")
            for args in ((), ("--update",)):
                result = subprocess.run(
                    ["sh", script, *args],
                    env=pinned_env,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(result.returncode, 2, args)
                self.assertIn("refusing PCI-pinned live replay", result.stderr)
            self.assertFalse((root / "captures").exists())

            for args in ((), ("--update",)):
                result = run(*args)
                self.assertEqual(result.returncode, 2, args)
                self.assertIn("missing golden capture", result.stderr)


if __name__ == "__main__":
    unittest.main()
