"""A 615 install over a GRUB menu that an interrupted run left with stale entries, and the unsigned opt-out against
the command lines of the entries it publishes or the menu offers."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "615.71.09"

DESKTOP_MODULES = ("nvidia_rs.ko", "nvidia_rs_peermem.ko", "modeset_bridge/nvidia_rs_modeset_bridge.ko")

# Every replacement the installer makes goes through install/depmod; update-grub regenerates /boot/grub/grub.cfg
# from the managed source and records whether the boot hook was still the earlier one at that point. With
# FAIL_UPDATE_AT=N the Nth regeneration fails, as a failed publisher would.
HOOKS = r'''
install() { echo "install $*" >> /work/ops; }
depmod() { echo "depmod $*" >> /work/ops; }
udevadm() { :; }
systemctl() { :; }
grub-set-default() { :; }
modinfo() {
    case "$*" in
        *"-F version"*) echo 615.71.09 ;;
        *"-F depends"*) echo "${STOCK_DEPENDS:-}" ;;
        *nvidia-modeset*) echo /work/stock/nvidia-modeset.ko ;;
        *nvidia-drm*) echo /work/stock/nvidia-drm.ko ;;
        *) return 1 ;;
    esac
}
update-grub() {
    local n hook
    n=$(( $(cat /work/update-count 2>/dev/null || echo 0) + 1 ))
    echo "$n" > /work/update-count
    if [ ! -f /usr/local/sbin/nvidia-rs-boot.sh ]; then hook=missing
    elif grep -q EARLIER_HOOK /usr/local/sbin/nvidia-rs-boot.sh; then hook=earlier; else hook=new; fi
    echo "update-grub $n hook=$hook" >> /work/ops
    if [ "$n" = "${FAIL_UPDATE_AT:-0}" ]; then
        return 1
    fi
    { echo "menuentry Ubuntu {}"; [ ! -f /etc/grub.d/42_nvidia_rs ] || tail -n +4 /etc/grub.d/42_nvidia_rs; } \
        > /boot/grub/grub.cfg
}
# what the target kernel's module index resolves: everything but MISSING_DEP, each from /work/kmod
modprobe() {
    [ "${MISSING_DEP:-}" != "${@: -1}" ] || return 1
    echo "insmod /work/kmod/${@: -1}.ko "
}
mokutil() { echo "SecureBoot disabled"; }
findmnt() {
    case "$*" in
        '-no UUID /') echo root-uuid ;;
        '-no UUID --target /boot') echo boot-uuid ;;
        '-no TARGET --target /boot') echo /boot ;;
        *) return 98 ;;
    esac
}
'''



def stage1(arguments=""):
    return (
        "menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' --class ubuntu --class gnu-linux --class gnu --class os {\n"
        f"\tlinux\t/vmlinuz root=UUID=root-uuid ro {arguments}modprobe.blacklist=nvidia nv_rs_desktop=stage1\n"
        "}\n"
    )


STAGE1 = stage1()
STAGE2 = (
    "menuentry 'Ubuntu — nvidia_rs Desktop (Stage 2)' --class ubuntu --class gnu-linux --class gnu --class os {\n"
    "\tlinux\t/vmlinuz root=UUID=root-uuid ro modprobe.blacklist=nvidia nv_rs_desktop=stage2\n"
    "}\n"
)
HEADER = "#!/bin/sh\nexec tail -n +3 $0\n# Managed by tools/install_desktop_boot.sh — do not edit manually.\n"


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class DesktopInstallRetryTests(unittest.TestCase):
    def retry(self, fail_update_at=0, after_uninstall=False, source_left=False, grub_cmdline="",
              published_arguments="", allow_unsigned=False, firmware=True, ada_gpu=False, ada_ucode=False,
              initramfs=True, custom_firmware=False, stock_depends="", missing_dep="", deleted_dep="",
              image=True):
        """Run the installer on the state an interrupted earlier run left, with /boot/grub/grub.cfg still offering
        Stage 2 (the menu was not regenerated). By default an interrupted install: /etc/grub.d/42_nvidia_rs already
        without Stage 2 (the filtered source was moved into place) and the earlier 615.71.09 hook installed. With
        after_uninstall, an interrupted uninstall: the hook is gone, and the source too unless source_left (the
        uninstall removes the hook first). GRUB_CMDLINE is /etc/default/grub's GRUB_CMDLINE_LINUX, PUBLISHED_ARGUMENTS
        are on the published Stage 1 entry's command line. With allow_unsigned, NV_RS_ALLOW_UNSIGNED=1 on a running
        kernel that loads unsigned modules (lockdown none, no Secure Boot, no sig_enforce). Without firmware, the
        release's GSP-RM firmware is missing. With ada_gpu, the target is an AD102 whose 580 cold-boot ucodes are
        installed only with ada_ucode. Without initramfs, /boot lacks the running kernel's initrd.img. With
        custom_firmware the release firmware is only in /work/custom, the running kernel's firmware_class.path.
        STOCK_DEPENDS is what modinfo gives as the stock modules' dependencies, MISSING_DEP one the target kernel's
        module index lacks, DELETED_DEP one it still names whose file is gone. Without image, /boot lacks the running
        kernel's vmlinuz."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for directory in ("tools", "etc/default/grub.d", "etc/grub.d", "etc/udev/rules.d",
                              "etc/systemd/system", "sbin", "boot/grub", "stock"):
                (work / directory).mkdir(parents=True)
            for relative in DESKTOP_MODULES:
                module = work / "kernel-open" / relative
                module.parent.mkdir(parents=True, exist_ok=True)
                module.touch()
            for name in ("nvidia-modeset.ko", "nvidia-drm.ko"):
                (work / "stock" / name).touch()
            (work / "firmware" / "nvidia" / RELEASE).mkdir(parents=True)
            if firmware:
                where = work / "custom" if custom_firmware else work / "firmware"
                (where / "nvidia" / RELEASE).mkdir(parents=True, exist_ok=True)
                for name in ("gsp_ga10x.bin", "ucodes_ga10x.bin"):
                    (where / "nvidia" / RELEASE / name).touch()
            (work / "fw-path").write_text("/work/custom\n" if custom_firmware else "")
            (work / "pci" / "0000:01:00.0").mkdir(parents=True)
            if ada_gpu:
                (work / "pci" / "0000:01:00.0" / "device").write_text("0x2684\n")
            if ada_ucode:
                (work / "firmware" / "nvidia" / "ad102" / "gsp").mkdir(parents=True)
                for name in ("bootloader-580.bin", "booter_load-580.bin", "booter_unload-580.bin",
                             "scrubber-580.bin"):
                    (work / "firmware" / "nvidia" / "ad102" / "gsp" / name).touch()
            for script in ("install_desktop_boot.sh", "desktop_release.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            (work / "tools/sign_modules.sh").write_text("exit 0\n")
            (work / "etc/os-release").write_text("ID=ubuntu\nID_LIKE=debian\n")
            (work / "etc/default/grub").write_text(f'GRUB_TIMEOUT=5\nGRUB_CMDLINE_LINUX="{grub_cmdline}"\n')
            if not after_uninstall or source_left:
                (work / "etc/grub.d/42_nvidia_rs").write_text(HEADER + STAGE1 + "\n")
            if initramfs:
                (work / "boot" / f"initrd.img-{os.uname().release}").touch()
            if image:
                (work / "boot" / f"vmlinuz-{os.uname().release}").touch()
            (work / "kmod").mkdir()
            for dep in filter(None, stock_depends.split(",")):
                if dep != deleted_dep:
                    (work / "kmod" / f"{dep}.ko").touch()
            (work / "boot/grub/grub.cfg").write_text(
                "menuentry Ubuntu {}\n" + stage1(published_arguments) + "\n" + STAGE2)
            (work / "lockdown").write_text("[none] integrity confidentiality\n")
            if not after_uninstall:
                (work / "sbin/nvidia-rs-boot.sh").write_text(
                    f"#!/usr/bin/env bash\n# EARLIER_HOOK\nFORM=615\nDRIVER_VER={RELEASE}\n")
            (work / "hooks.sh").write_text(HOOKS)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                 "--bind", tmp, "/work", "--bind", str(work / "etc"), "/etc",
                 "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                 "--bind", str(work / "sbin"), "/usr/local/sbin",
                 "--bind", str(work / "boot"), "/boot", "--dir", "/run/systemd/system",
                 "--ro-bind", str(work / "lockdown"), "/sys/kernel/security/lockdown",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_ALLOW_UNSIGNED", "1" if allow_unsigned else "0",
                 "--setenv", "NV_RS_DRIVER_VERSION", RELEASE,
                 "--setenv", "NV_RS_FIRMWARE_DIR", "/work/firmware",
                 "--setenv", "NV_RS_PCI_SYSFS", "/work/pci",
                 "--setenv", "NV_RS_FW_PATH_PARAM", "/work/fw-path",
                 "--setenv", "STOCK_DEPENDS", stock_depends, "--setenv", "MISSING_DEP", missing_dep,
                 "--setenv", "FAIL_UPDATE_AT", str(fail_update_at),
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/install_desktop_boot.sh"],
                capture_output=True, text=True, timeout=15,
            )
            ops = (work / "ops").read_text().splitlines() if (work / "ops").exists() else []
            menu = (work / "boot/grub/grub.cfg").read_text()
            return result, ops, menu

    def first_module_replacement(self, ops):
        return next((i for i, op in enumerate(ops) if op.startswith("install ") and ".ko" in op), len(ops))

    def test_retry_regenerates_the_menu_before_replacing_artifacts(self):
        result, ops, menu = self.retry()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("update-grub 1 hook=earlier", ops, ops)
        self.assertLess(ops.index("update-grub 1 hook=earlier"), self.first_module_replacement(ops), ops)
        self.assertNotIn("nv_rs_desktop=stage2", menu)

    def test_later_publication_failure_leaves_no_stage2_entry(self):
        # The early regeneration succeeds, the final one (after the modules and the hook are replaced) fails.
        result, ops, menu = self.retry(fail_update_at=2)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("update-grub 1 hook=earlier", ops, ops)
        self.assertLess(ops.index("update-grub 1 hook=earlier"), self.first_module_replacement(ops), ops)
        self.assertIn("update-grub 2 hook=new", ops, ops)
        self.assertNotIn("nv_rs_desktop=stage2", menu)

    def test_missing_source_after_an_interrupted_uninstall(self):
        # The source and the hook are gone, the menu still offers Stage 2: regenerated before any replacement, and a
        # failing final publisher leaves no Stage 2 entry behind either.
        for fail_update_at in (0, 2):
            with self.subTest(fail_update_at=fail_update_at):
                result, ops, menu = self.retry(fail_update_at, after_uninstall=True)
                self.assertEqual(result.returncode == 0, fail_update_at == 0, result.stdout + result.stderr)
                self.assertIn("update-grub 1 hook=missing", ops, ops)
                self.assertLess(ops.index("update-grub 1 hook=missing"), self.first_module_replacement(ops), ops)
                self.assertNotIn("nv_rs_desktop=stage2", menu)

    def test_entries_without_their_hook_after_an_interrupted_uninstall(self):
        # The uninstall removed the hook but neither the source nor the menu: the Stage 1 entry they offer has no known
        # owner (it may select another kernel, which the new hook refuses). It is withdrawn before any replacement,
        # so a failing final publisher leaves no nvidia_rs entry behind.
        for fail_update_at in (0, 2):
            with self.subTest(fail_update_at=fail_update_at):
                result, ops, menu = self.retry(fail_update_at, after_uninstall=True, source_left=True)
                self.assertEqual(result.returncode == 0, fail_update_at == 0, result.stdout + result.stderr)
                self.assertIn("update-grub 1 hook=missing", ops, ops)
                self.assertLess(ops.index("update-grub 1 hook=missing"), self.first_module_replacement(ops), ops)
                if fail_update_at:
                    self.assertNotIn("nv_rs_desktop=", menu)
                else:
                    self.assertIn("nv_rs_desktop=stage1", menu)
                    self.assertNotIn("nv_rs_desktop=stage2", menu)

    def test_missing_release_firmware_stops_before_the_entries_are_withdrawn(self):
        # Stage 1 cannot boot the GPU without it: the install stops while the earlier entries are still offered.
        result, ops, menu = self.retry(firmware=False)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("firmware not usable", result.stderr)
        self.assertEqual(ops, [], ops)
        self.assertIn("nv_rs_desktop=stage1", menu)
        self.assertIn("nv_rs_desktop=stage2", menu)

    def test_missing_cold_boot_ucode_stops_before_the_entries_are_withdrawn(self):
        # An AD10x cold boot needs the SEC2 scrubber and the GSP booters besides the release files.
        result, ops, menu = self.retry(ada_gpu=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("scrubber-580.bin", result.stderr)
        self.assertEqual(ops, [], ops)
        self.assertIn("nv_rs_desktop=stage1", menu)
        self.assertIn("nv_rs_desktop=stage2", menu)
        result, ops, menu = self.retry(ada_gpu=True, ada_ucode=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_initramfs_stops_before_the_entries_are_withdrawn(self):
        # The Debian/Ubuntu entries name initrd.img-KVER: without it the earlier entries stay offered.
        result, ops, menu = self.retry(initramfs=False)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("no initramfs for", result.stderr)
        self.assertEqual(ops, [], ops)
        self.assertIn("nv_rs_desktop=stage1", menu)
        self.assertIn("nv_rs_desktop=stage2", menu)

    def test_firmware_is_checked_where_the_new_entry_looks(self):
        # The release firmware is only in the running kernel's firmware_class.path: the new entry boots without it
        # unless its own command line sets that path, so the install stops while the earlier entries are offered.
        result, ops, menu = self.retry(custom_firmware=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("firmware not usable", result.stderr)
        self.assertEqual(ops, [], ops)
        self.assertIn("nv_rs_desktop=stage2", menu)
        result, ops, menu = self.retry(custom_firmware=True, grub_cmdline="quiet firmware_class.path=/work/custom")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_a_stock_dependency_missing_from_the_target_tree_stops_before_withdrawal(self):
        # The Stage 1 hook loads the stock modules' dependencies at boot and stops before nvidia_rs without one.
        result, ops, menu = self.retry(stock_depends="drm_kms_helper,drm", missing_dep="drm_kms_helper")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("drm_kms_helper, a dependency of", result.stderr)
        self.assertEqual(ops, [], ops)
        self.assertIn("nv_rs_desktop=stage2", menu)
        # the index still names it, but its file was deleted since the last depmod
        result, ops, menu = self.retry(stock_depends="drm_kms_helper,drm", deleted_dep="drm_kms_helper")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("drm_kms_helper, a dependency of", result.stderr)
        self.assertEqual(ops, [], ops)
        result, ops, menu = self.retry(stock_depends="drm_kms_helper,drm")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_kernel_image_stops_before_the_entries_are_withdrawn(self):
        result, ops, menu = self.retry(image=False)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("no kernel image", result.stderr)
        self.assertEqual(ops, [], ops)
        self.assertIn("nv_rs_desktop=stage2", menu)

    def test_unsigned_opt_out_on_a_permissive_kernel_and_menu(self):
        result, ops, menu = self.retry(allow_unsigned=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertLess(self.first_module_replacement(ops), len(ops), ops)

    def test_unsigned_opt_out_refused_when_an_entry_enforces_signatures(self):
        # The running kernel loads unsigned modules, but the entry this install publishes (GRUB_CMDLINE_LINUX) or the
        # one the menu already offers would refuse them: nothing is withdrawn, replaced or regenerated.
        # GRUB removes the quotes in either before the kernel reads the arguments.
        for grub_cmdline, published in (("quiet module.sig_enforce=1", ""), ("quiet", "lockdown=integrity "),
                                        ("quiet module.sig_enforce='1'", ""), ("quiet 'lockdown=integrity'", ""),
                                        ("quiet", "'module.sig_enforce=1' ")):
            with self.subTest(grub_cmdline=grub_cmdline, published=published):
                result, ops, menu = self.retry(grub_cmdline=grub_cmdline, published_arguments=published,
                                               allow_unsigned=True)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("enforces signatures", result.stderr)
                self.assertEqual(ops, [], ops)
                self.assertIn("nv_rs_desktop=stage2", menu)

    def test_failed_early_regeneration_replaces_nothing(self):
        result, ops, menu = self.retry(fail_update_at=1)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.first_module_replacement(ops), len(ops), ops)
        self.assertNotIn("depmod", " ".join(ops))
        self.assertIn("nv_rs_desktop=stage2", menu)


if __name__ == "__main__":
    unittest.main()
