"""fw_file_exists in tools/desktop_release.sh: the directories request_firmware searches, firmware_class.path first
(drivers/base/firmware_loader/main.c, fw_path). Reads only files, so no sandbox is needed."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
KVER = "6.11.0-9-generic"
NAME = "nvidia/ad102/gsp/scrubber-580.bin"


def found(files, custom=None, config=""):
    """Whether fw_file_exists finds NAME with FILES (paths relative to the firmware root) installed and, with
    CUSTOM, firmware_class.path set to a directory holding CUSTOM (a name relative to it, e.g. NAME or NAME.zst).
    CONFIG is the target kernel's configuration text (NV_RS_KERNEL_CONFIG)."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        root = work / "firmware"
        root.mkdir()
        for relative in files:
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).touch()
        param = work / "path"
        param.write_text("")
        if custom is not None:
            (work / "custom" / custom).parent.mkdir(parents=True)
            (work / "custom" / custom).touch()
            param.write_text(str(work / "custom") + "\n")
        (work / "config").write_text("# kernel configuration\n" + config)
        result = subprocess.run(
            ["bash", "-c", '. "$1"; NV_RS_FIRMWARE_DIR="$2" NV_RS_FW_PATH_PARAM="$3" NV_RS_KERNEL_CONFIG="$4" '
             'fw_file_exists "$5" "$6"',
             "found", str(ROOT / "tools/desktop_release.sh"), str(root), str(param), str(work / "config"), KVER, NAME],
            capture_output=True, text=True, timeout=10)
        if result.returncode not in (0, 1):
            raise AssertionError(result.stderr)
        return result.returncode == 0


class FirmwareLookupTests(unittest.TestCase):
    def test_the_standard_tree(self):
        for relative in (f"updates/{KVER}/{NAME}", f"updates/{NAME}", f"{KVER}/{NAME}", NAME):
            with self.subTest(relative=relative):
                self.assertTrue(found([relative]))
        self.assertFalse(found([]))
        self.assertFalse(found([f"6.8.0-45-generic/{NAME}"]))

    def test_firmware_class_path_is_searched_too(self):
        # A firmware set only in the kernel's configured custom directory is found; the standard tree still counts.
        self.assertTrue(found([], custom=NAME))
        self.assertTrue(found([NAME], custom=None))

    def test_a_compressed_file_counts_only_when_the_kernel_decompresses_it(self):
        # As nv_rs_firmware_installed in kernel-open/nvidia/ga10x_adapter.c: .zst with FW_LOADER_COMPRESS_ZSTD, .xz
        # with FW_LOADER_COMPRESS_XZ (or FW_LOADER_COMPRESS before 5.19); without the option only the file itself.
        zstd = "CONFIG_FW_LOADER_COMPRESS=y\nCONFIG_FW_LOADER_COMPRESS_ZSTD=y\n"
        xz = "CONFIG_FW_LOADER_COMPRESS=y\nCONFIG_FW_LOADER_COMPRESS_XZ=y\n"
        for directory in (f"updates/{KVER}/", "updates/", f"{KVER}/", ""):
            with self.subTest(directory=directory):
                self.assertFalse(found([directory + NAME + ".zst"]))
                self.assertFalse(found([directory + NAME + ".zst"], config=xz))
                self.assertTrue(found([directory + NAME + ".zst"], config=zstd))
                self.assertFalse(found([directory + NAME + ".xz"], config=zstd))
                self.assertTrue(found([directory + NAME + ".xz"], config=xz))
        # the custom directory follows the same rule
        self.assertFalse(found([], custom=NAME + ".zst"))
        self.assertTrue(found([], custom=NAME + ".zst", config=zstd))
        # an uncompressed file needs no option
        self.assertTrue(found([NAME], config=""))


class UnknownCompressionTests(unittest.TestCase):
    def lookup(self, files, compression=None):
        """(status, stderr) of fw_file_exists for NAME with FILES installed and no kernel configuration readable;
        COMPRESSION is NV_RS_FW_COMPRESSION (None: unset)."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for relative in files:
                (work / "firmware" / relative).parent.mkdir(parents=True, exist_ok=True)
                (work / "firmware" / relative).touch()
            (work / "firmware").mkdir(exist_ok=True)
            env = 'NV_RS_FIRMWARE_DIR="$2" NV_RS_FW_CLASS_PATH="" NV_RS_KERNEL_CONFIG="$3/none" '
            if compression is not None:
                env += f'NV_RS_FW_COMPRESSION="{compression}" '
            result = subprocess.run(["bash", "-c", '. "$1"; ' + env + 'fw_file_exists "$4" "$5"', "x",
                                     str(ROOT / "tools/desktop_release.sh"), str(work / "firmware"), tmp,
                                     "0.0.0-no-such-kernel", NAME], capture_output=True, text=True, timeout=10)
            return result.returncode, result.stderr

    def test_unknown_support_is_not_reported_as_missing(self):
        # only a compressed file and no configuration: refused, but said so (status 2), not "missing" (1)
        rc, err = self.lookup([NAME + ".zst"])
        self.assertEqual(rc, 2)
        self.assertIn("NV_RS_FW_COMPRESSION=zst", err)
        self.assertIn("CONFIG_FW_LOADER_COMPRESS_ZSTD", err)
        self.assertEqual(self.lookup([])[0], 1)
        # an uncompressed file needs no configuration
        self.assertEqual(self.lookup([NAME])[0], 0)
        # the operator's statement replaces the configuration
        self.assertEqual(self.lookup([NAME + ".zst"], "zst")[0], 0)
        self.assertEqual(self.lookup([NAME + ".zst"], "xz")[0], 1)


class FirmwareDiagnosticsTests(unittest.TestCase):
    """The callers keep fw_file_exists' distinction: a firmware present only compressed, with unknown support, is
    reported as such in their final message, not as missing."""

    def run_checks(self, files, script):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "firmware").mkdir()
            for relative in files:
                (work / "firmware" / relative).parent.mkdir(parents=True, exist_ok=True)
                (work / "firmware" / relative).touch()
            (work / "pci/0000:01:00.0").mkdir(parents=True)
            (work / "pci/0000:01:00.0/device").write_text("0x2684\n")
            return subprocess.run(
                ["bash", "-c", '. "$1"; export NV_RS_FIRMWARE_DIR="$2/firmware" NV_RS_FW_CLASS_PATH="" '
                 'NV_RS_KERNEL_CONFIG="$2/none" NV_RS_PCI_SYSFS="$2/pci"; ' + script, "x",
                 str(ROOT / "tools/desktop_release.sh"), tmp], capture_output=True, text=True, timeout=10)

    def test_release_firmware(self):
        result = self.run_checks(["nvidia/615.71.09/gsp_ga10x.bin.zst"],
                                 'nv_rs_release_fw_missing 0.0.0-x 615 615.71.09')
        self.assertIn("nvidia/615.71.09/gsp_ga10x.bin (only compressed", result.stdout)
        self.assertIn("nvidia/615.71.09/ucodes_ga10x.bin (missing)", result.stdout)
        self.assertNotIn("gsp_ga10x.bin (missing)", result.stdout)

    def test_cold_boot_ucode(self):
        ucode = ["nvidia/ad102/gsp/" + n for n in ("bootloader-580.bin.zst", "booter_load-580.bin",
                                                     "booter_unload-580.bin")]
        result = self.run_checks(ucode, 'nv_rs_boot_ucode_ok 0.0.0-x 0000:01:00.0 580.178.04 /repo "testing"')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("bootloader-580.bin (only compressed", result.stderr)
        self.assertIn("scrubber-580.bin (missing)", result.stderr)
        self.assertNotIn("booter_load-580.bin", result.stderr.split("cold-boot ucode", 1)[1].splitlines()[0])


class EntryFirmwarePathTests(unittest.TestCase):
    def path(self, text, override=None):
        """(printed path, status) of nv_rs_cmdline_firmware_path TEXT."""
        result = subprocess.run(["bash", "-c", '. "$1"; nv_rs_cmdline_firmware_path "$2"', "path",
                                 str(ROOT / "tools/desktop_release.sh"), text],
                                capture_output=True, text=True, timeout=10)
        return result.stdout, result.returncode

    def test_the_entrys_own_path(self):
        self.assertEqual(self.path("/vmlinuz ro quiet"), ("", 0))
        self.assertEqual(self.path("/vmlinuz ro firmware_class.path=/opt/fw"), ("/opt/fw", 0))
        # names compare with - and _ alike, and the last one counts
        self.assertEqual(self.path("/vmlinuz ro firmware-class.path=/a firmware_class.path=/b"), ("/b", 0))
        # GRUB removes the quotes before the kernel reads it
        self.assertEqual(self.path("/vmlinuz ro 'firmware_class.path=/opt/fw'"), ("/opt/fw", 0))
        # after a bare -- the arguments belong to init
        self.assertEqual(self.path("/vmlinuz ro -- firmware_class.path=/opt/fw"), ("", 0))
        # a relative path is the kernel's from the root
        self.assertEqual(self.path("/vmlinuz ro firmware_class.path=firmware"), ("/firmware", 0))
        # a value of 256 bytes or more is refused by the kernel, which keeps the one before
        long = "/" + "x" * 255
        self.assertEqual(self.path(f"/vmlinuz ro firmware_class.path=/a firmware_class.path={long}"), ("/a", 0))
        self.assertEqual(self.path(f"/vmlinuz ro firmware_class.path={long[:-1]}"), (long[:-1], 0))
        # a word that depends on GRUB's state at boot cannot be evaluated here
        self.assertEqual(self.path("/vmlinuz ro firmware_class.path=$fw")[1], 2)

    def test_the_installers_path_replaces_the_running_kernels(self):
        # NV_RS_FW_CLASS_PATH (set, even empty) is the boot's path; the running kernel's parameter is not read then
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "custom" / NAME).parent.mkdir(parents=True)
            (work / "custom" / NAME).touch()
            (work / "firmware").mkdir()
            (work / "param").write_text(str(work / "custom") + "\n")
            (work / "config").write_text("")
            def lookup(entry_path):
                env = 'NV_RS_FIRMWARE_DIR="$2" NV_RS_FW_PATH_PARAM="$3" NV_RS_KERNEL_CONFIG="$4" '
                if entry_path is not None:
                    env += f'NV_RS_FW_CLASS_PATH="{entry_path}" '
                return subprocess.run(["bash", "-c", '. "$1"; ' + env + 'fw_file_exists "$5" "$6"', "x",
                                       str(ROOT / "tools/desktop_release.sh"), str(work / "firmware"),
                                       str(work / "param"), str(work / "config"), KVER, NAME],
                                      capture_output=True, text=True, timeout=10).returncode
            self.assertEqual(lookup(None), 0)
            # a relative path is not this script's working directory
            relative = subprocess.run(
                ["bash", "-c", '. "$1"; NV_RS_FIRMWARE_DIR="$2" NV_RS_FW_CLASS_PATH=custom NV_RS_KERNEL_CONFIG="$3" '
                 'fw_file_exists "$4" "$5"', "x", str(ROOT / "tools/desktop_release.sh"), str(work / "firmware"),
                 str(work / "config"), KVER, NAME], cwd=work, capture_output=True, text=True, timeout=10)
            self.assertEqual(relative.returncode, 1)
            self.assertEqual(lookup(""), 1)
            self.assertEqual(lookup(str(work / "custom")), 0)


if __name__ == "__main__":
    unittest.main()
