"""nv_rs_grub_select in tools/desktop_release.sh without update-grub: the menu grub-mkconfig writes must be the one
GRUB reads, so two candidate menus are refused unless the operator names one (NV_RS_GRUB_MENU)."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class GrubSelectTests(unittest.TestCase):
    def select(self, menus, chosen=""):
        """(status, NV_RS_GRUB_CFG, stderr) of nv_rs_grub_select with MENUS (paths under /boot) present and only
        grub-mkconfig on the PATH."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for menu in menus:
                path = work / "boot" / Path(menu).relative_to("/boot")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("menuentry Linux {}\n")
            (work / "boot").mkdir(exist_ok=True)
            (work / "hooks.sh").write_text("grub-mkconfig() { :; }\n")
            # a private, empty PATH: the host's update-grub (if any) must not be found; grub-mkconfig is the function
            (work / "bin").mkdir()
            shutil.copyfile(ROOT / "tools/desktop_release.sh", work / "desktop_release.sh")
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
                 "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--bind", tmp, "/work", "--ro-bind", str(work / "boot"), "/boot",
                 "--clearenv", "--setenv", "PATH", "/work/bin", "--setenv", "NV_RS_GRUB_MENU", chosen,
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "-c", '. /work/desktop_release.sh; nv_rs_grub_select; rc=$?; '
                 'printf "%s %s" "$rc" "${NV_RS_GRUB_CFG:-}"'],
                capture_output=True, text=True, timeout=10)
            rc, _, cfg = result.stdout.partition(" ")
            return int(rc), cfg, result.stderr

    def test_one_menu_is_taken(self):
        self.assertEqual(self.select(["/boot/grub2/grub.cfg"])[:2], (0, "/boot/grub2/grub.cfg"))
        self.assertEqual(self.select(["/boot/grub/grub.cfg"])[:2], (0, "/boot/grub/grub.cfg"))

    def test_two_menus_are_refused_unless_one_is_named(self):
        both = ["/boot/grub/grub.cfg", "/boot/grub2/grub.cfg"]
        rc, cfg, err = self.select(both)
        self.assertEqual(rc, 1)
        self.assertIn("NV_RS_GRUB_MENU", err)
        self.assertEqual(self.select(both, "/boot/grub2/grub.cfg")[:2], (0, "/boot/grub2/grub.cfg"))
        # a name that is not one of the menus is refused too
        self.assertEqual(self.select(["/boot/grub/grub.cfg"], "/boot/grub2/grub.cfg")[0], 1)

    def test_no_menu_is_refused(self):
        self.assertEqual(self.select([])[0], 1)


if __name__ == "__main__":
    unittest.main()
