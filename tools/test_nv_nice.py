#!/usr/bin/env python3
"""Offline unit tests for tools/nv-nice CLI parsing, procfs parsing, and renice/launch logic."""

import importlib.machinery
import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
NV_NICE_PATH = ROOT / "tools" / "nv-nice"
loader = importlib.machinery.SourceFileLoader("nv_nice_mod", str(NV_NICE_PATH))
spec = importlib.util.spec_from_loader("nv_nice_mod", loader)
nv_nice = importlib.util.module_from_spec(spec)
loader.exec_module(nv_nice)

SAMPLE_PROC = """\
# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=2 active_tsgs=4
# desktop_comms: builtin=kwin_wayland,kwin_x11,gnome-shell,mutter,Hyprland,sway,Xorg,Xwayland,gamescope,weston,niri,river,labwc,wayfire,picom,compiz,cage,cosmic-comp custom=mycomp
PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP
1842    1000    kwin_wayland     0          -5       auto     desktop  HIGH       4000         1       1       0        GFXP/CILP  yes
9412    1000    blender          19         19       auto     idle     LOW        256          1       1       0        GFXP/CILP  no
"""


class TestNvNice(unittest.TestCase):
    def test_parse_gpu_prio_text(self) -> None:
        parsed = nv_nice.parse_gpu_prio_text(SAMPLE_PROC)
        self.assertEqual(parsed["policy"]["auto"], 1)
        self.assertEqual(parsed["policy"]["desktop_boost"], 1)
        self.assertEqual(parsed["policy"]["tracked_pids"], 2)
        self.assertEqual(parsed["policy"]["active_tsgs"], 4)
        self.assertIn("kwin_wayland", parsed["desktop_comms"]["builtin"])
        self.assertEqual(parsed["desktop_comms"]["custom"], ["mycomp"])
        self.assertEqual(len(parsed["rows"]), 2)
        r0, r1 = parsed["rows"]
        self.assertEqual((r0["pid"], r0["gpu_nice"], r0["interleave"], r0["desktop"]), (1842, -5, "HIGH", True))
        self.assertEqual((r1["pid"], r1["comm"], r1["timeslice_us"], r1["class"]), (9412, "blender", 256, "idle"))

    def test_list_and_json_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = nv_nice.run(["--list"], read_fn=lambda _: nv_nice.parse_gpu_prio_text(SAMPLE_PROC))
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("kwin_wayland", out)
        self.assertIn("blender", out)
        self.assertIn("4000", out)
        self.assertIn("256", out)

        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            rc = nv_nice.run(["--json"], read_fn=lambda _: nv_nice.parse_gpu_prio_text(SAMPLE_PROC))
        self.assertEqual(rc, 0)
        j = json.loads(jbuf.getvalue())
        self.assertEqual(len(j["rows"]), 2)

    def test_live_renice_pid_and_gpu_only(self) -> None:
        writes = []
        prios = []
        rc = nv_nice.run(
            ["-p", "9412", "19"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(9412, 19)])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 9412 19")])

        writes.clear()
        prios.clear()
        rc = nv_nice.run(
            ["--desktop", "--gpu-only", "-p", "1842"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 1842 desktop")])

        writes.clear()
        prios.clear()
        rc = nv_nice.run(
            ["--desktop", "-p", "1842"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(1842, -5)])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 1842 desktop")])

        writes.clear()
        rc = nv_nice.run(
            ["--auto", "-p", "9412"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 9412 auto")])

    def test_pgid_renice(self) -> None:
        writes = []
        prios = []
        rc = nv_nice.run(
            ["-g", "9400", "--bg"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=lambda _: nv_nice.parse_gpu_prio_text(SAMPLE_PROC),
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            pgid_resolver=lambda pgid: [9400, 9412] if pgid == 9400 else [],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(9412, 10)])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 9412 10")])

    def test_launch_with_nice_and_gpu_only(self) -> None:
        writes = []
        prios = []
        execs = []
        sample_read = lambda _: nv_nice.parse_gpu_prio_text(SAMPLE_PROC)
        rc = nv_nice.run(
            ["-n", "19", "--", "blender", "-b", "scene.blend", "-a"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=sample_read,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 5555,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(0, 19)])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 5555 auto")])
        self.assertEqual(execs, [("blender", ["blender", "-b", "scene.blend", "-a"])])

        writes.clear()
        prios.clear()
        execs.clear()
        rc = nv_nice.run(
            ["--gpu-only", "--bg", "python3", "train.py"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=sample_read,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 5556,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 5556 10")])
        self.assertEqual(execs, [("python3", ["python3", "train.py"])])

    def test_invalid_policy_batch_does_not_write(self) -> None:
        for invalid in (
            ["--policy", "preempt=2"],
            ["--desktop-comm", "add", "name with space"],
        ):
            with self.subTest(invalid=invalid):
                write = mock.Mock()
                with self.assertRaises(ValueError):
                    nv_nice.run(["--policy", "auto=0", *invalid, "--sync"], write_fn=write)
                write.assert_not_called()

    def test_invalid_target_does_not_apply_policy(self) -> None:
        for invalid in (["-p", "0", "1"], ["-g", ",", "2"], ["-p", "7"],
                        ["-p", "7", "20"], ["-p", "7", "1", "extra"],
                        ["--auto", "command"], ["-n", "20", "command"]):
            with self.subTest(invalid=invalid):
                write = mock.Mock()
                with self.assertRaises(ValueError):
                    nv_nice.run(["--policy", "auto=0", "--sync", *invalid], write_fn=write)
                write.assert_not_called()

    def test_policy_precedes_valid_pid_update(self) -> None:
        write = mock.Mock()
        nv_nice.run(["--policy", "auto=0", "--sync", "--gpu-only", "-p", "7", "4"], write_fn=write)
        self.assertEqual([call.args[1] for call in write.call_args_list], ["auto 0", "sync", "pid 7 4"])

    def test_policy_and_desktop_comm(self) -> None:
        writes = []
        rc = nv_nice.run(
            ["--policy", "auto=1", "--policy", "desktop_boost=1", "--desktop-comm", "add", "weston", "--sync"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            writes,
            [
                (nv_nice.DEFAULT_PROC_PATH, "auto 1"),
                (nv_nice.DEFAULT_PROC_PATH, "desktop_boost 1"),
                (nv_nice.DEFAULT_PROC_PATH, "desktop_comm add weston"),
                (nv_nice.DEFAULT_PROC_PATH, "sync"),
            ],
        )

    def test_parse_escaped_and_spaced_comm(self) -> None:
        proc_with_spaces = """\
# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=2 active_tsgs=2
PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP
2201    1000    Web\\x20Content   0          0        auto     normal   MED        1024         1       0       0        GFXP/CILP  no
2202    1000    Web Content      10         10       override bg       LOW        512          0       1       0        GFXP/CILP  no
"""
        parsed = nv_nice.parse_gpu_prio_text(proc_with_spaces)
        self.assertEqual(len(parsed["rows"]), 2)
        self.assertEqual(parsed["rows"][0]["comm"], "Web Content")
        self.assertEqual(parsed["rows"][0]["interleave"], "MED")
        self.assertEqual(parsed["rows"][1]["comm"], "Web Content")
        self.assertEqual(parsed["rows"][1]["gpu_nice"], 10)

        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            rc = nv_nice.run(["--json"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        j = json.loads(jbuf.getvalue())
        self.assertEqual([r["comm"] for r in j["rows"]], ["Web Content", "Web Content"])

        tbuf = io.StringIO()
        with redirect_stdout(tbuf):
            rc = nv_nice.run(["--list"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        self.assertIn("Web Content", tbuf.getvalue())

    def test_launch_default_increment_over_inherited_nice(self) -> None:
        writes = []
        prios = []
        execs = []
        sample_read = lambda _: nv_nice.parse_gpu_prio_text(SAMPLE_PROC)
        rc = nv_nice.run(
            ["blender", "-b"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=sample_read,
            getpriority_fn=lambda _: 5,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 7001,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(0, 15)])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 7001 auto")])
        self.assertEqual(execs, [("blender", ["blender", "-b"])])

        # Clamps at +19 when inherited + 10 exceeds 19
        writes.clear()
        prios.clear()
        execs.clear()
        rc = nv_nice.run(
            ["--gpu-only", "python3", "train.py"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=sample_read,
            getpriority_fn=lambda _: 15,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 7002,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 7002 19")])

        # Explicit -n stays absolute regardless of inherited nice
        writes.clear()
        prios.clear()
        execs.clear()
        rc = nv_nice.run(
            ["-n", "8", "--", "blender"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=sample_read,
            getpriority_fn=lambda _: 5,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 7003,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(0, 8)])

    def test_invalid_nice_raises(self) -> None:
        with self.assertRaises(ValueError):
            nv_nice.run(["-p", "123", "20"])
        with self.assertRaises(ValueError):
            nv_nice.run(["-p", "123", "-21"])

    def test_parse_desktop_comms_unescapes_and_preserves_delimiters(self) -> None:
        text = """\
# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=0 active_tsgs=0
# desktop_comms: builtin=kwin_wayland,kwin_x11,gnome-shell,mutter,Hyprland,sway,Xorg,Xwayland,gamescope,weston,niri,river,labwc,wayfire,picom,compiz,cage,cosmic-comp custom=mycomp,comp-2,good_comp
PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP
"""
        parsed = nv_nice.parse_gpu_prio_text(text)
        self.assertFalse(parsed["unavailable"])
        self.assertIn("kwin_wayland", parsed["desktop_comms"]["builtin"])
        self.assertEqual(len(parsed["desktop_comms"]["builtin"]), 18)
        self.assertEqual(parsed["desktop_comms"]["custom"], ["mycomp", "comp-2", "good_comp"])

    def test_unescape_comm_utf8_and_invalid_bytes(self) -> None:
        self.assertEqual(nv_nice.unescape_comm(r"comp\x0aone"), "comp\none")
        self.assertEqual(nv_nice.unescape_comm(r"caf\xc3\xa9"), "café")
        self.assertEqual(nv_nice.unescape_comm(r"a\\b\x20c"), "a\\b c")
        self.assertEqual(nv_nice.unescape_comm(r"bad\xffname"), r"bad\xffname")

        proc_utf8 = """\
# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=2 active_tsgs=2
PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP
3101    1000    caf\\xc3\\xa9     0          0        auto     normal   MED        1024         1       0       0        GFXP/CILP  no
3102    1000    bad\\xffname      0          0        auto     normal   MED        1024         1       0       0        GFXP/CILP  no
"""
        parsed = nv_nice.parse_gpu_prio_text(proc_utf8)
        self.assertEqual([r["comm"] for r in parsed["rows"]], ["café", r"bad\xffname"])

        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            rc = nv_nice.run(["--json"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        j = json.loads(jbuf.getvalue())
        self.assertEqual([r["comm"] for r in j["rows"]], ["café", r"bad\xffname"])

        tbuf = io.StringIO()
        with redirect_stdout(tbuf):
            rc = nv_nice.run(["--list"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        self.assertIn("café", tbuf.getvalue())

    def test_unavailable_vs_empty_policy(self) -> None:
        unavail = nv_nice.parse_gpu_prio_text("# unavailable\n")
        self.assertTrue(unavail["unavailable"])

        tbuf = io.StringIO()
        with redirect_stdout(tbuf):
            rc = nv_nice.run(["--list"], read_fn=lambda _: unavail)
        self.assertEqual(rc, 1)
        self.assertIn("unavailable", tbuf.getvalue())
        self.assertNotIn("(no active GPU TSGs)", tbuf.getvalue())

        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            rc = nv_nice.run(["--json"], read_fn=lambda _: unavail)
        self.assertEqual(rc, 1)
        self.assertTrue(json.loads(jbuf.getvalue())["unavailable"])

        empty_ok = nv_nice.parse_gpu_prio_text(
            "# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=0 active_tsgs=0\n"
            "PID UID COMM LINUX_NICE GPU_NICE OVERRIDE CLASS INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT DESKTOP\n"
        )
        self.assertFalse(empty_ok["unavailable"])
        ebuf = io.StringIO()
        with redirect_stdout(ebuf):
            rc = nv_nice.run(["--list"], read_fn=lambda _: empty_ok)
        self.assertEqual(rc, 0)
        self.assertIn("(no active GPU TSGs)", ebuf.getvalue())

    def test_table_escapes_control_chars_while_json_unchanged(self) -> None:
        proc = """\
# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=2 active_tsgs=2
PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP
4101    1000    evil\\x0arow\\x1b[31m 0      0        auto     normal   MED        1024         1       0       0        GFXP/CILP  no
4102    1000    Web\\x20Content   0          0        auto     normal   HIGH/unif  4000         1       0       0        GFXP/CILP  yes
"""
        parsed = nv_nice.parse_gpu_prio_text(proc)
        self.assertEqual(parsed["rows"][0]["comm"], "evil\nrow\x1b[31m")
        self.assertEqual(parsed["rows"][1]["requested_interleave"], "HIGH")
        self.assertEqual(parsed["rows"][1]["submitted_interleave"], "UNIFORM")

        tbuf = io.StringIO()
        with redirect_stdout(tbuf):
            rc = nv_nice.run(["--list"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        table = tbuf.getvalue()
        self.assertIn(r"evil\x0arow\x1b[31m", table)
        self.assertNotIn("\x1b[31m", table)
        self.assertIn("Web Content", table)
        self.assertIn("HIGH/unif", table)

        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            rc = nv_nice.run(["--json"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        j = json.loads(jbuf.getvalue())
        self.assertEqual(j["rows"][0]["comm"], "evil\nrow\x1b[31m")

    def test_desktop_comm_rejects_whitespace_and_truncation(self) -> None:
        writes = []
        for bad in ["my compositor", "a\tb", "a\nb", "a,b", r"a\b", "name_exceeding_15_bytes", "café"]:
            with self.assertRaises(ValueError):
                nv_nice.run(
                    ["--desktop-comm", "add", bad],
                    write_fn=lambda path, cmd: writes.append((path, cmd)),
                )
        self.assertEqual(writes, [])

    def test_gpu_only_pgid_does_not_fallback_to_non_gpu_members(self) -> None:
        writes = []
        with self.assertRaisesRegex(ValueError, "no matching GPU PIDs found"):
            nv_nice.run(
                ["--gpu-only", "-g", "8888", "15"],
                write_fn=lambda path, cmd: writes.append((path, cmd)),
                read_fn=lambda _: nv_nice.parse_gpu_prio_text(SAMPLE_PROC),
                pgid_resolver=lambda pgid: [8888, 8889] if pgid == 8888 else [],
            )
        self.assertEqual(writes, [])

    def test_partial_success_when_gpu_write_fails_after_linux_renice(self) -> None:
        prios = []

        def fail_write(_path: str, _cmd: str) -> None:
            raise PermissionError("cannot raise GPU priority")

        with self.assertRaises(PermissionError) as ctx:
            nv_nice.run(
                ["-p", "9412", "10"],
                write_fn=fail_write,
                setpriority_fn=lambda pid, val: prios.append((pid, val)),
            )
        # Must NOT attempt to restore original Linux nice.
        self.assertEqual(prios, [(9412, 10)])
        msg = str(ctx.exception)
        self.assertIn("Linux nice changed to 10", msg)
        self.assertIn("GPU priority update failed", msg)

    def test_launch_with_auto_off_applies_gpu_override_or_warns(self) -> None:
        auto_off = nv_nice.parse_gpu_prio_text(
            "# policy: auto=0 desktop_boost=1 preempt=1 tracked_pids=0 active_tsgs=0\n"
        )
        writes = []
        prios = []
        execs = []
        rc = nv_nice.run(
            ["-n", "19", "--", "blender", "-b"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=lambda _: auto_off,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 6101,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(0, 19)])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 6101 19")])
        self.assertEqual(execs, [("blender", ["blender", "-b"])])

        # When auto=0 and GPU override write fails, warn that only Linux nice was set.
        err_buf = io.StringIO()
        execs.clear()
        with redirect_stderr(err_buf):
            rc = nv_nice.run(
                ["-n", "-5", "--", "blender"],
                write_fn=lambda _p, _c: (_ for _ in ()).throw(PermissionError("EACCES")),
                read_fn=lambda _: auto_off,
                setpriority_fn=lambda _pid, _val: None,
                exec_fn=lambda prog, argv: execs.append((prog, argv)),
                getpid_fn=lambda: 6102,
            )
        self.assertEqual(rc, 0)
        self.assertIn("only Linux nice (-5) was set", err_buf.getvalue())

    def test_main_driver_load_hint_only_for_procfs_errors(self) -> None:
        err_exec = io.StringIO()
        with mock.patch.object(
            sys,
            "argv",
            ["nv-nice", "--proc-file", "/nonexistent/nv_gpu_prio", "-n", "10", "--", "no_such_cmd_xyz"],
        ):
            with mock.patch.object(nv_nice, "write_proc_cmd", return_value=None) as mock_write:
                with mock.patch.object(
                    nv_nice,
                    "read_proc_data",
                    return_value=nv_nice.parse_gpu_prio_text(SAMPLE_PROC),
                ) as mock_read:
                    with mock.patch("os.setpriority", return_value=None) as mock_setprio:
                        with mock.patch(
                            "os.execvp",
                            side_effect=FileNotFoundError(2, "No such file", "no_such_cmd_xyz"),
                        ) as mock_exec:
                            with redirect_stderr(err_exec):
                                rc = nv_nice.main()
        self.assertEqual(rc, 1)
        mock_read.assert_called_once_with("/nonexistent/nv_gpu_prio")
        mock_write.assert_called_once()
        mock_setprio.assert_called_once_with(nv_nice.os.PRIO_PROCESS, 0, 10)
        mock_exec.assert_called_once_with("no_such_cmd_xyz", ["no_such_cmd_xyz"])
        self.assertIn("failed to launch", err_exec.getvalue())
        self.assertNotIn("is nvidia_rs loaded", err_exec.getvalue())

        err_proc = io.StringIO()
        with mock.patch.object(
            sys, "argv", ["nv-nice", "--list", "--proc-file", "/nonexistent/nv_gpu_prio"]
        ):
            with mock.patch.object(
                nv_nice,
                "read_proc_data",
                side_effect=FileNotFoundError(2, "No such file", "/nonexistent/nv_gpu_prio"),
            ) as mock_read_err:
                with redirect_stderr(err_proc):
                    rc = nv_nice.main()
        self.assertEqual(rc, 1)
        mock_read_err.assert_called_once_with("/nonexistent/nv_gpu_prio")
        self.assertIn("is nvidia_rs loaded", err_proc.getvalue())

    def test_empty_target_list_rejected_before_launch_fallback(self) -> None:
        execs = []
        writes = []
        for bad_args in (
            ["-p", ",", "ls"],
            ["-g", ",,", "-n", "10", "ls"],
            ["-p", "", "10"],
        ):
            with self.assertRaises(ValueError):
                nv_nice.run(
                    bad_args,
                    write_fn=lambda path, cmd: writes.append((path, cmd)),
                    exec_fn=lambda prog, argv: execs.append((prog, argv)),
                )
        self.assertEqual(execs, [])
        self.assertEqual(writes, [])

    def test_gpu_only_pgid_excludes_override_only_rows_but_explicit_pid_works(self) -> None:
        proc_with_override_only = """\
# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=2 active_tsgs=1
PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP
7701    1000    staged_only      0          10       override bg       LOW        512          0       0       0        GFXP/CILP  no
7702    1000    active_gpu       0          0        auto     normal   MED        1024         1       0       0        GFXP/CILP  no
"""
        writes = []
        with self.assertRaisesRegex(ValueError, "no matching GPU PIDs found"):
            nv_nice.run(
                ["--gpu-only", "-g", "7700", "15"],
                write_fn=lambda path, cmd: writes.append((path, cmd)),
                read_fn=lambda _: nv_nice.parse_gpu_prio_text(proc_with_override_only),
                pgid_resolver=lambda pgid: [7701] if pgid == 7700 else [],
            )
        self.assertEqual(writes, [])

        # Mixed PGID selects only the row with nonzero TSGs.
        rc = nv_nice.run(
            ["--gpu-only", "-g", "7700", "15"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=lambda _: nv_nice.parse_gpu_prio_text(proc_with_override_only),
            pgid_resolver=lambda pgid: [7701, 7702] if pgid == 7700 else [],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 7702 15")])

        # Explicit -p still targets pre-allocation overrides.
        writes.clear()
        rc = nv_nice.run(
            ["--gpu-only", "-p", "7701", "15"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 7701 15")])

    def test_setpriority_esrch_returns_nonzero_after_gpu_update(self) -> None:
        writes = []
        err_buf = io.StringIO()

        def fail_esrch(_pid: int, _val: int) -> None:
            raise ProcessLookupError(3, "No such process")

        with redirect_stderr(err_buf):
            rc = nv_nice.run(
                ["-p", "9412", "10"],
                write_fn=lambda path, cmd: writes.append((path, cmd)),
                setpriority_fn=fail_esrch,
            )
        self.assertEqual(rc, 1)
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 9412 10")])
        self.assertIn("only GPU priority was updated", err_buf.getvalue())

    def test_parse_and_format_retired_ambiguous_pid_rows(self) -> None:
        proc_retired = """\
# policy: auto=1 desktop_boost=1 preempt=1 tracked_pids=2 active_tsgs=2
PID     UID     COMM             LINUX_NICE GPU_NICE OVERRIDE CLASS    INTERLEAVE TIMESLICE_US TSGS_GR TSGS_CE TSGS_OTH PREEMPT    DESKTOP
retired 1000    worker_a         0          0        auto     normal   MED        1024         1       0       0        GFXP/CILP  no
retired 1000    worker_b         19         19       auto     idle     LOW        256          1       0       0        GFXP/CILP  no
"""
        parsed = nv_nice.parse_gpu_prio_text(proc_retired)
        self.assertEqual(len(parsed["rows"]), 2)
        self.assertTrue(parsed["rows"][0]["retired"])
        self.assertIsNone(parsed["rows"][0]["pid"])
        tbuf = io.StringIO()
        with redirect_stdout(tbuf):
            rc = nv_nice.run(["--list"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        self.assertIn("retired", tbuf.getvalue())

        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            rc = nv_nice.run(["--json"], read_fn=lambda _: parsed)
        self.assertEqual(rc, 0)
        j = json.loads(jbuf.getvalue())
        self.assertIsNone(j["rows"][0]["pid"])
        self.assertTrue(j["rows"][0]["retired"])

    def test_desktop_launch_sends_desktop_trust_command(self) -> None:
        writes = []
        prios = []
        execs = []
        sample_read = lambda _: nv_nice.parse_gpu_prio_text(SAMPLE_PROC)
        rc = nv_nice.run(
            ["--desktop", "--gpu-only", "my_compositor"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=sample_read,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 8801,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 8801 desktop")])
        self.assertEqual(execs, [("my_compositor", ["my_compositor"])])

        writes.clear()
        prios.clear()
        execs.clear()
        rc = nv_nice.run(
            ["--desktop", "my_compositor", "--wayland"],
            write_fn=lambda path, cmd: writes.append((path, cmd)),
            read_fn=sample_read,
            setpriority_fn=lambda pid, val: prios.append((pid, val)),
            exec_fn=lambda prog, argv: execs.append((prog, argv)),
            getpid_fn=lambda: 8802,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(prios, [(0, -5)])
        self.assertEqual(writes, [(nv_nice.DEFAULT_PROC_PATH, "pid 8802 desktop")])
        self.assertEqual(execs, [("my_compositor", ["my_compositor", "--wayland"])])


if __name__ == "__main__":
    unittest.main()
