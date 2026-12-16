"""Exercise the failure marker with a synthetic guest and no BusyBox tee."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class PoweroffMarkerTests(unittest.TestCase):
    def test_serial_marker_without_tee_or_kmsg(self):
        helper = Path(__file__).resolve().parents[2] / "tools/vm/guest_poweroff.sh"
        script = helper.read_text().replace("/bin/busybox", "guest_stub")
        script = script.replace("/proc/sysrq-trigger", "./absent/device")
        # A stand-in file, never the host's /dev/kmsg.
        script = script.replace("/dev/kmsg", "./kmsg")
        stub = 'guest_stub() { case "$1" in sync|sleep) return 0;; poweroff) return "$status";; *) return 1;; esac; }\n'
        with tempfile.TemporaryDirectory() as root:
            for status, reason in ((0, "guest still running"), (1, "poweroff failed")):
                with self.subTest(status=status):
                    run = subprocess.run(["sh", "-s"], cwd=root, text=True, timeout=5,
                                         input=f"status={status}\n" + stub + script + "\nguest_poweroff\n",
                                         capture_output=True)
                    self.assertEqual(run.returncode, 1)
                    self.assertTrue(run.stdout.startswith("NV_RS_VM_FAIL_POWEROFF: " + reason), run)
                    line = run.stdout.splitlines()[0]
                    self.assertEqual((Path(root) / "kmsg").read_text(), line + "\n")
                    (Path(root) / "kmsg").unlink()


if __name__ == "__main__":
    unittest.main()
