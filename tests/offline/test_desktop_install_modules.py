"""Run the desktop installer with the module tree redirected to temporary files."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_desktop_boot_grub import DESKTOP_MODULES
from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class DesktopInstallModules(unittest.TestCase):
    def exercise(self, missing=None, initramfs=True):
        """No /etc/os-release: the generic GRUB path, whose entries name the kernel's initramfs in /boot."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "boot").mkdir()
            if initramfs:
                (work / "boot/initramfs-test-kernel.img").touch()
            (work / "boot/vmlinuz-test-kernel").touch()
            installed = work / "modules/test-kernel/updates/nvidia-rs"
            installed.mkdir(parents=True)
            signed = work / "signed"
            (work / "tools").mkdir()
            for script in ("install_desktop_boot.sh", "desktop_release.sh", "sign_modules.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            sign_file = work / "sign-file"
            sign_file.write_text('#!/bin/sh\nprintf "%s\\n" "$4" >> /work/signed\n')
            sign_file.chmod(0o755)
            (work / "fixture.key").touch()
            (work / "fixture.der").touch()
            (work / "hooks.sh").write_text(
                "uname() { echo test-kernel; }\ndepmod() { return 85; }\n"
                "mokutil() { :; }\nmodinfo() { echo fixture; }\nupdate-grub() { :; }\n"
            )
            for relative in DESKTOP_MODULES:
                source = work / "kernel-open" / relative
                (installed / source.name).write_text("previous " + relative)
                if relative != missing:
                    source.parent.mkdir(parents=True, exist_ok=True)
                    source.write_text("updated " + relative)

            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
                 "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                 "--symlink", "usr/lib64", "/lib64", "--dev", "/dev",
                 "--bind", tmp, "/work", "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--bind", str(work / "boot"), "/boot",
                 # systemd (tools/desktop_release.sh, nv_rs_init_system); /run also holds the install lock
                 "--dir", "/run/systemd/system",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 # the modinfo stub has no release: the 580 form, as with an installed 580 driver
                 "--setenv", "NV_RS_DRIVER_VERSION", "580.178.04",
                 "--setenv", "SIGN_FILE", "/work/sign-file",
                 "--setenv", "MOK_KEY", "/work/fixture.key", "--setenv", "MOK_CERT", "/work/fixture.der",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/install_desktop_boot.sh"],
                capture_output=True, text=True, timeout=15,
            )
            contents = {r: (installed / Path(r).name).read_text() for r in DESKTOP_MODULES}
            signed_paths = signed.read_text().splitlines() if signed.exists() else None
            return result, contents, signed_paths

    def test_missing_bridge_preserves_all_installed_modules(self):
        missing = "modeset_bridge/nvidia_rs_modeset_bridge.ko"
        result, contents, signed = self.exercise(missing)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(missing, result.stderr)
        self.assertEqual(contents, {r: "previous " + r for r in DESKTOP_MODULES})
        self.assertIsNone(signed)

    def test_missing_initramfs_stops_before_anything_is_signed_or_replaced(self):
        # The entries name the initramfs: without it the install stops while the earlier entries are still offered.
        result, contents, signed = self.exercise(initramfs=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no initramfs for test-kernel", result.stderr)
        self.assertEqual(contents, {r: "previous " + r for r in DESKTOP_MODULES})
        self.assertIsNone(signed)

    def test_complete_build_signs_and_installs_the_same_modules(self):
        result, contents, signed = self.exercise()
        self.assertEqual(result.returncode, 85, result.stderr)  # stopped at the depmod stub
        self.assertEqual(contents, {r: "updated " + r for r in DESKTOP_MODULES})
        # The installer signs and installs private copies of the built modules (one staging directory under /run).
        self.assertCountEqual([Path(p).name for p in signed], [Path(r).name for r in DESKTOP_MODULES])
        self.assertEqual(len({str(Path(p).parent) for p in signed}), 1, signed)
        self.assertTrue(all(p.startswith("/run/nvidia-rs-install.") for p in signed), signed)


if __name__ == "__main__":
    unittest.main()
