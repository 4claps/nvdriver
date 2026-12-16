"""reload_stage1.sh copies every module it uses before any check and stops when a copy cannot be made."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "615.71.09"

# Every step that would change the running stack is recorded; none may run. cp hides nvidia-drm.ko while it is being
# copied and puts it back right after (CP_VANISH=1), as a package update replacing the file during the snapshot would.
HOOKS = r'''
for cmd in rmmod insmod modprobe sv systemctl install depmod udevadm; do
    eval "$cmd() { echo \"$cmd \$*\" >> /work/ops; }"
done
modinfo() {
    case "$*" in
        *"-F version"*) echo 615.71.09 ;;
        *"-F depends"*) echo ;;
        *nvidia-modeset*) echo /work/stock/nvidia-modeset.ko ;;
        *nvidia-drm*) echo /work/stock/nvidia-drm.ko ;;
        *) return 1 ;;
    esac
}
cp() {
    local rc=0
    if [ "${CP_VANISH:-0}" = 1 ] && [ "$2" = /work/stock/nvidia-drm.ko ]; then
        mv /work/stock/nvidia-drm.ko /work/hidden.ko
        command cp "$@" || rc=$?
        mv /work/hidden.ko /work/stock/nvidia-drm.ko
        return "$rc"
    fi
    command cp "$@"
}
'''


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class ReloadSnapshotTests(unittest.TestCase):
    def reload(self, drm_present=True, vanish=False):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "tools").mkdir()
            for script in ("reload_stage1.sh", "desktop_release.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            bridge = work / "kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko"
            bridge.parent.mkdir(parents=True)
            bridge.touch()
            (work / "kernel-open/nvidia_rs.ko").touch()
            (work / "stock").mkdir()
            (work / "stock/nvidia-modeset.ko").write_text("modeset")
            if drm_present:
                (work / "stock/nvidia-drm.ko").write_text("drm")
            (work / "hooks.sh").write_text(HOOKS)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run",
                 "--bind", tmp, "/work",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_DRIVER_VERSION", RELEASE,
                 "--setenv", "CP_VANISH", "1" if vanish else "0",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=15,
            )
            ops = (work / "ops").read_text().splitlines() if (work / "ops").exists() else []
            return result, ops, (work / "stock/nvidia-drm.ko").exists()

    def test_module_missing_at_snapshot_stops_before_teardown(self):
        result, ops, _ = self.reload(drm_present=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot copy /work/stock/nvidia-drm.ko", result.stderr)
        self.assertEqual(ops, [], ops)

    def test_module_vanishing_during_the_copy_stops_although_it_reappears(self):
        # The file is back when the copy has failed: the reload must not fall back to the original path.
        result, ops, reappeared = self.reload(vanish=True)
        self.assertTrue(reappeared)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot copy /work/stock/nvidia-drm.ko", result.stderr)
        self.assertEqual(ops, [], ops)


if __name__ == "__main__":
    unittest.main()
