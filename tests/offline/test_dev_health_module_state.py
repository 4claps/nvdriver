#!/usr/bin/env python3
"""Run the health gate with isolated sysfs/procfs and stubbed host commands."""
import os
import re
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class HealthModuleState(unittest.TestCase):
    def exercise(self, mode, state, smi_rc=0, nodes=("nvidiactl", "nvidia0")):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for directory in ("tools", "bin", "proc/sys/kernel", "sys/module", "dev"):
                (root / directory).mkdir(parents=True)
            for node in nodes:  # -c follows the link to a real character device.
                (root / "dev" / node).symlink_to("/dev/null")
            (root / "proc/sys/kernel/tainted").write_text("0\n")
            if state is not None:
                module = root / "sys/module/nvidia_rs"
                module.mkdir()
                if state == "unreadable":
                    (module / "initstate").mkdir()
                else:
                    (module / "initstate").write_text(state + "\n")
            source = (ROOT / "tools/dev_health.sh").read_text()
            source = re.sub(r"/(sys|proc)/", lambda m: f"{root}/{m[1]}/", source)
            source = source.replace("/dev/nvidia", f"{root}/dev/nvidia")
            script = root / "tools/dev_health.sh"
            script.write_text(source)
            for name, body in {
                "ps": "exit 0\n",  # No matching D-state task; initstate is independent.
                "sudo": 'case "$*" in\n'
                '"-n true") exit 0 ;;\n'
                '"-n nvidia-smi -L") echo probe >> "$TEST_LOG"; echo "GPU 0: fixture"; exit "$SMI_RC" ;;\n'
                '"-n dmesg "*) exit 0 ;;\n'
                '*) exit 97 ;;\nesac\n',
            }.items():
                command = root / "bin" / name
                command.write_text("#!/bin/sh\n" + body)
                command.chmod(0o755)
            log = root / "probe.log"
            proc = subprocess.run(
                ["sh", str(script), mode],
                env=dict(os.environ, PATH=f"{root / 'bin'}:{os.defpath}", TEST_LOG=str(log),
                         SMI_RC=str(smi_rc)),
                capture_output=True, text=True, timeout=5,
            )
            return proc, log.exists()

    def test_nonlive_or_unreadable_state_blocks_pre_and_post(self):
        for state in ("coming", "going", "unexpected", "", "unreadable"):
            for mode in ("pre", "post"):
                with self.subTest(state=state, mode=mode):
                    proc, probed = self.exercise(mode, state)
                    self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                    self.assertIn("nvidia_rs is not live", proc.stdout)
                    self.assertFalse(probed)

    def test_live_module_allows_post_probe(self):
        proc, probed = self.exercise("post", "live")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(probed)

    def test_absent_module_allows_pre_but_not_post(self):
        for mode, expected in (("pre", 0), ("post", 1)):
            proc, probed = self.exercise(mode, None)
            self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)
            self.assertFalse(probed)

    def test_missing_device_nodes_are_not_reported_as_a_wedge(self):
        for nodes in ((), ("nvidia0",), ("nvidiactl",)):
            with self.subTest(nodes=nodes):
                proc, probed = self.exercise("post", "live", smi_rc=9, nodes=nodes)
                self.assertEqual(proc.returncode, 4, proc.stdout + proc.stderr)
                self.assertIn("device nodes are missing", proc.stdout)
                self.assertIn("nvdriver-devnodes.service", proc.stdout)
                self.assertNotIn("GSP-RM may be wedged", proc.stdout)
                self.assertTrue(probed)

    def test_failed_probe_with_nodes_present_is_still_a_wedge(self):
        proc, probed = self.exercise("post", "live", smi_rc=9)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("GSP-RM may be wedged", proc.stdout)
        self.assertTrue(probed)

    def test_timed_out_probe_is_a_wedge_even_without_nodes(self):
        for rc in (124, 137):
            with self.subTest(rc=rc):
                proc, _ = self.exercise("post", "live", smi_rc=rc, nodes=())
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn("GSP-RM may be wedged", proc.stdout)
                self.assertNotIn("device nodes are missing", proc.stdout)


if __name__ == "__main__":
    unittest.main()
