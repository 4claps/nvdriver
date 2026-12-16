"""Exercise desktop GRUB entry generation without touching the host."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]

DESKTOP_MODULES = (
    "nvidia_rs.ko", "nvidia_rs_modeset.ko", "nvidia_rs_drm.ko", "nvidia_rs_peermem.ko",
    "modeset_bridge/nvidia_rs_modeset_bridge.ko",
)

HOOKS = r'''
install() { :; }
depmod() { :; }
udevadm() { :; }
systemctl() { :; }
update-grub() { :; }
grub-set-default() { :; }
findmnt() {
    case "$*" in
        '-no UUID /') echo root-uuid ;;
        '-no UUID --target /boot') echo boot-uuid ;;
        '-no TARGET --target /boot') echo /boot ;;
        *) return 98 ;;
    esac
}
'''


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class DesktopBootGrubTests(unittest.TestCase):
    def install(self, defaults, dropin=""):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for directory in (
                "tools", "etc/default/grub.d", "etc/grub.d", "etc/udev/rules.d",
                "etc/systemd/system", "sbin", "boot/grub",
            ):
                (work / directory).mkdir(parents=True)
            for relative in DESKTOP_MODULES:
                module = work / "kernel-open" / relative
                module.parent.mkdir(parents=True, exist_ok=True)
                module.touch()
            for script in ("install_desktop_boot.sh", "desktop_release.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            # an Ubuntu machine under systemd (tools/desktop_release.sh, nv_rs_init_system; GRUB_STYLE=debian)
            (work / "etc/os-release").write_text("ID=ubuntu\nID_LIKE=debian\n")
            (work / "tools/sign_modules.sh").write_text("exit 0\n")
            (work / "etc/default/grub").write_text(defaults)
            (work / "etc/default/grub.d/60-local.cfg").write_text(dropin)
            (work / "boot" / f"initrd.img-{os.uname().release}").touch()
            (work / "boot" / f"vmlinuz-{os.uname().release}").touch()
            (work / "boot/grub/grub.cfg").write_text("menuentry Ubuntu {}\n")
            (work / "hooks.sh").write_text(HOOKS)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                 "--bind", tmp, "/work", "--bind", str(work / "etc"), "/etc",
                 "--bind", str(work / "sbin"), "/usr/local/sbin",
                 "--ro-bind", str(work / "boot"), "/boot", "--dir", "/run/systemd/system",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 # Both entries are a 580 fixture, not the host driver release.
                 "--setenv", "NV_RS_DRIVER_VERSION", "580.178.04",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/install_desktop_boot.sh"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.boot_loader = (work / "sbin/nvidia-rs-boot.sh").read_text()
            entries = (work / "etc/grub.d/42_nvidia_rs").read_text()
            linux_lines = [line for line in entries.splitlines() if line.startswith("\tlinux\t")]
            self.assertEqual(len(linux_lines), 2, entries)
            return linux_lines

    def test_unknown_boot_stage_is_rejected_before_driver_setup(self):
        self.install("")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "cmdline").write_text("root=/dev/mock nv_rs_desktop=stgae2\n")
            (work / "boot.sh").write_text(self.boot_loader)
            (work / "hooks.sh").write_text(
                "modprobe() { echo modprobe >> /work/operations; }\n"
                "insmod() { echo insmod >> /work/operations; }\n"
                "modinfo() { echo 580.178.04; }\n"
            )
            (work / "run").mkdir()
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--dir", "/sys", "--dir", "/proc",
                 "--ro-bind", str(work / "cmdline"), "/proc/cmdline",
                 "--bind", tmp, "/work", "--bind", str(work / "run"), "/run",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "BASH_ENV", "/work/hooks.sh", "/bin/bash", "/work/boot.sh"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((work / "operations").exists(), result.stderr)
            self.assertFalse((work / "run/modprobe.d/nvidia-rs-mask.conf").exists())
            self.assertIn("unknown stage 'stgae2'", result.stderr)

    def test_stage2_accepts_a_preloaded_module_without_uvm_sysfs_compat(self):
        # The parameter is read-only on a loaded module: Stage 2, which does not need it, must not stop on it.
        self.install("")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "cmdline").write_text("root=/dev/mock nv_rs_desktop=stage2\n")
            (work / "boot.sh").write_text(self.boot_loader)
            (work / "hooks.sh").write_text(
                "modprobe() { echo \"modprobe $*\" >> /work/operations; }\n"
                "insmod() { echo \"insmod $*\" >> /work/operations; }\n"
                "modinfo() { echo 580.178.04; }\n"
            )
            params = work / "sys/module/nvidia_rs/parameters"
            params.mkdir(parents=True)
            for name, value in (("compat_chardev_major", "Y"), ("uvm_sysfs_compat", "N"),
                                ("pci_target", "0000:01:00.0"), ("runtime_engines", "Y"), ("gsp_abi", "580"),
                                ("driver_version", "580.178.04")):
                (params / name).write_text(value + "\n")
            (work / "sys/bus/pci/drivers/nvidia_rs/0000:01:00.0").mkdir(parents=True)
            (work / "run").mkdir()
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--bind", str(work / "sys"), "/sys", "--dir", "/proc",
                 "--ro-bind", str(work / "cmdline"), "/proc/cmdline",
                 "--bind", tmp, "/work", "--bind", str(work / "run"), "/run",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "BASH_ENV", "/work/hooks.sh", "/bin/bash", "/work/boot.sh"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotIn("uvm_sysfs_compat", result.stderr)
            operations = (work / "operations").read_text() if (work / "operations").exists() else ""
            # past the parameter checks and the bind: Stage 2's own modules are loaded
            self.assertIn("nvidia_rs_modeset", operations, result.stderr)

    def test_optional_kernel_command_lines(self):
        for defaults, expected in (
            ('GRUB_TIMEOUT=5\n', []),
            ('GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"\n', ["quiet", "splash"]),
            ('GRUB_CMDLINE_LINUX="iommu=pt"\n', ["iommu=pt"]),
            ('GRUB_CMDLINE_LINUX_DEFAULT="quiet"\nGRUB_CMDLINE_LINUX="iommu=pt"\n',
             ["quiet", "iommu=pt"]),
        ):
            with self.subTest(defaults=defaults):
                for stage, line in enumerate(self.install(defaults), 1):
                    args = line.split()
                    self.assertEqual(args[4:-2], expected)
                    self.assertEqual(args[-1], f"nv_rs_desktop=stage{stage}")

    def test_shell_assignments_and_dropins_reach_both_entries(self):
        defaults = "GRUB_CMDLINE_LINUX_DEFAULT='quiet splash'\nGRUB_CMDLINE_LINUX=iommu=pt\n"
        dropin = 'GRUB_CMDLINE_LINUX="$GRUB_CMDLINE_LINUX rootdelay=3"\n'
        for line in self.install(defaults, dropin):
            self.assertEqual(line.split()[4:-2], ["quiet", "splash", "iommu=pt", "rootdelay=3"])


if __name__ == "__main__":
    unittest.main()
