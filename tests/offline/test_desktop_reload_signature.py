"""reload_stage1.sh replaces the installed modules that the published boot entries load: NV_RS_ALLOW_UNSIGNED=1 is
refused before anything is replaced when one of those entries enforces signatures on its command line."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "615.71.09"

# Every step that would change the running stack or the installed files is recorded. The running kernel loads
# unsigned modules (lockdown none below, no Secure Boot, no sig_enforce parameter) and no signing key is there.
HOOKS = r'''
for cmd in rmmod insmod modprobe sv systemctl install depmod udevadm; do
    eval "$cmd() { echo \"$cmd \$*\" >> /work/ops; }"
done
mokutil() { echo "SecureBoot disabled"; }
modinfo() {
    case "$*" in
        *"-F version"*) echo 615.71.09 ;;
        *"-F depends"*) echo ;;
        *nvidia-modeset*) echo /work/stock/nvidia-modeset.ko ;;
        *nvidia-drm*) echo /work/stock/nvidia-drm.ko ;;
        *) return 1 ;;
    esac
}
'''


def stage1(arguments):
    return ("menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' {\n"
            f"\tlinux\t/vmlinuz root=UUID=root-uuid ro {arguments} nv_rs_desktop=stage1\n}}\n")


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class ReloadSignaturePolicyTests(unittest.TestCase):
    def reload(self, published_arguments):
        """Runs the reload with NV_RS_ALLOW_UNSIGNED=1; /boot/grub/grub.cfg offers a Stage 1 entry with
        PUBLISHED_ARGUMENTS on its command line."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "tools").mkdir()
            for script in ("reload_stage1.sh", "desktop_release.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            (work / "tools/sign_modules.sh").write_text("exit 0\n")
            bridge = work / "kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko"
            bridge.parent.mkdir(parents=True)
            bridge.touch()
            (work / "kernel-open/nvidia_rs.ko").touch()
            (work / "stock").mkdir()
            (work / "stock/nvidia-modeset.ko").write_text("modeset")
            (work / "stock/nvidia-drm.ko").write_text("drm")
            (work / "boot/grub").mkdir(parents=True)
            (work / "boot/grub/grub.cfg").write_text("menuentry Ubuntu {}\n" + stage1(published_arguments))
            (work / "lockdown").write_text("[none] integrity confidentiality\n")
            (work / "hooks.sh").write_text(HOOKS)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run",
                 "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                 "--tmpfs", "/usr/local/sbin",
                 "--dir", "/run/systemd/system",
                 "--bind", tmp, "/work", "--bind", str(work / "boot"), "/boot",
                 "--ro-bind", str(work / "lockdown"), "/sys/kernel/security/lockdown",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_DRIVER_VERSION", RELEASE,
                 "--setenv", "NV_RS_ALLOW_UNSIGNED", "1",
                 "--setenv", "NV_RS_ALLOW_MISSING_FW", "1",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=30,
            )
            ops = (work / "ops").read_text().splitlines() if (work / "ops").exists() else []
            return result, ops

    @staticmethod
    def replaced(ops):
        return any(op.startswith("install -m 0644 ") and op.endswith("/nvidia_rs.ko") for op in ops)

    def test_unsigned_replacement_for_entries_that_load_unsigned_modules(self):
        # The reload goes on past the replacement (it stops later, at the bind the sandbox has no driver for).
        result, ops = self.reload("quiet")
        self.assertTrue(self.replaced(ops), result.stdout + result.stderr)

    def test_unsigned_replacement_refused_for_an_enforcing_entry(self):
        # GRUB removes the quotes before the kernel reads the arguments.
        for arguments in ("quiet module.sig_enforce=1", "lockdown=integrity", "quiet 'module.sig_enforce=1'",
                          "module.sig_enforce='1'", 'lockdown="integrity"'):
            with self.subTest(arguments=arguments):
                result, ops = self.reload(arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("enforces signatures", result.stderr)
                self.assertEqual(ops, [], ops)

    def test_unsigned_replacement_refused_for_an_entry_grub_evaluates_at_boot(self):
        # A variable's value is GRUB's state when the entry boots: it may hold an enforcing argument.
        result, ops = self.reload("quiet $extra_cmdline")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("depends on how GRUB evaluates", result.stderr)
        self.assertEqual(ops, [], ops)


if __name__ == "__main__":
    unittest.main()
