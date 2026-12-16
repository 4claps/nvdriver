"""Which installed boot hooks make install_desktop_boot.sh withdraw the nvidia_rs entries before it replaces anything
(nv_rs_entries_withdrawn in tools/desktop_release.sh): a hook that would refuse what the install puts in place, no
hook, a hook that binds another GPU, or a 615 hook for another kernel. A 580 hook loads the booted kernel's modules,
so a 580 install for another kernel leaves the published entries in place, as long as the new hook binds the same
GPU."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "615.71.09"


def withdrawn(hook, form, release, kver, target="0000:01:00.0"):
    """Whether nv_rs_entries_withdrawn FORM RELEASE KVER TARGET withdraws the entries with HOOK as the installed hook's
    text (None: no hook). Reads only the hook file, so no sandbox is needed."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nvidia-rs-boot.sh"
        if hook is not None:
            path.write_text(hook)
        result = subprocess.run(
            ["bash", "-c", '. "$1"; NV_RS_BOOT_HOOK="$2"; nv_rs_entries_withdrawn "$3" "$4" "$5" "$6"', "withdrawn",
             str(ROOT / "tools/desktop_release.sh"), str(path), form, release, kver, target],
            capture_output=True, text=True, timeout=10)
        if result.returncode not in (0, 1):
            raise AssertionError(result.stderr)
        return result.returncode == 0


def hook_580(kver):
    return f"#!/usr/bin/env bash\nPCI_BDF=0000:01:00.0\nFORM=580\nINSTALL_KVER={kver}\n"


def hook_615(kver, release=RELEASE):
    return f"#!/usr/bin/env bash\nPCI_BDF=0000:01:00.0\nFORM=615\nINSTALL_KVER={kver}\nDRIVER_VER={release}\n"


class EntryWithdrawalTests(unittest.TestCase):
    def test_580_install_for_another_kernel_keeps_the_entries(self):
        # The older kernel's entries keep loading that kernel's modules with the hook this install writes.
        self.assertFalse(withdrawn(hook_580("6.8.0-45-generic"), "580", "", "6.11.0-9-generic"))
        self.assertFalse(withdrawn(hook_580("6.11.0-9-generic"), "580", "", "6.11.0-9-generic"))
        # written by the 580-only scripts: no FORM= and no INSTALL_KVER=
        self.assertFalse(withdrawn("#!/usr/bin/env bash\nPCI_BDF=0000:01:00.0\n", "580", "", "6.11.0-9-generic"))

    def test_580_install_for_another_gpu_withdraws_the_entries(self):
        # The new hook binds another GPU, which an older kernel's entry may not bind: the entries go first.
        self.assertTrue(withdrawn(hook_580("6.8.0-45-generic"), "580", "", "6.11.0-9-generic", "0000:02:00.0"))
        self.assertTrue(withdrawn(hook_580("6.11.0-9-generic"), "580", "", "6.11.0-9-generic", "0000:02:00.0"))
        # a hook without PCI_BDF= binds an unknown GPU
        self.assertTrue(withdrawn("#!/usr/bin/env bash\nFORM=580\n", "580", "", "6.11.0-9-generic"))

    def test_615_hook_for_another_kernel_is_withdrawn(self):
        # A 615 hook loads nothing outside its INSTALL_KVER, whose stock modules it pins.
        self.assertTrue(withdrawn(hook_615("6.8.0-45-generic"), "615", RELEASE, "6.11.0-9-generic"))
        self.assertFalse(withdrawn(hook_615("6.11.0-9-generic"), "615", RELEASE, "6.11.0-9-generic"))

    def test_615_install_for_another_gpu_withdraws_the_entries(self):
        # Same release and kernel, but the new hook binds another GPU: the published entry would run it there.
        self.assertTrue(withdrawn(hook_615("6.11.0-9-generic"), "615", RELEASE, "6.11.0-9-generic", "0000:02:00.0"))

    def test_a_hook_that_refuses_the_new_modules_is_withdrawn(self):
        kver = "6.11.0-9-generic"
        self.assertTrue(withdrawn(hook_615(kver), "580", "", kver))
        self.assertTrue(withdrawn(hook_580(kver), "615", RELEASE, kver))
        self.assertTrue(withdrawn(hook_615(kver, "615.0.1"), "615", RELEASE, kver))

    def test_entries_without_a_hook_are_withdrawn(self):
        for form, release in (("580", ""), ("615", RELEASE)):
            with self.subTest(form=form):
                self.assertTrue(withdrawn(None, form, release, "6.11.0-9-generic"))


if __name__ == "__main__":
    unittest.main()
