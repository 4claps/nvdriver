"""Exercise installer configuration and pre-GSP firmware staging in a private namespace."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKS = ("gv100.fw", "gm20x.fw", "gp100.fw", "gp10x.fw")
FIRMWARE = Path("nvidia-rs/580.178.04")
STAGED = Path("target/firmware") / FIRMWARE
RM_OBJECT = Path("nvidia-580.178.04/nvidia/nv-kernel.o_binary")
HOOKS = r"""
make() { :; }
lsmod() { :; }
mokutil() { return 1; }
mountpoint() { return 1; }
systemctl() { return 1; }
modinfo() { echo fixture; }
sudo() {
    case "$1:${!#}" in
        install:/lib/firmware/*) "$@" ;;
        modprobe:*)
            if [ "$2" = nvidia_rs ]; then
                shift 2
                printf '%s\n' "$@" > /work/modprobe-args
            fi ;;
        tee:/etc/modprobe.d/nvdriver.conf)
            mkdir -p /etc/modprobe.d
            printf '%s\n' "write-modprobe" >> /work/order.log
            tee /work/modprobe.conf /etc/modprobe.d/nvdriver.conf > /dev/null ;;
        tee:/etc/modules-load.d/nvdriver.conf)
            mkdir -p /etc/modules-load.d
            printf '%s\n' "write-autoload" >> /work/order.log
            tee /work/modules-load.conf /etc/modules-load.d/nvdriver.conf > /dev/null ;;
        tee:/etc/systemd/system/nvdriver-devnodes.service) mkdir -p /etc/systemd/system && cat > /etc/systemd/system/nvdriver-devnodes.service ;;
        mkdir:*|rm:*)
            printf '%s\n' "$1 ${!#}" >> /work/order.log
            "$@" ;;
        systemctl:*) printf '%s\n' "$*" >>/work/systemctl.log; return 0 ;;
        install:*|depmod:*|bash:--bind) return 0 ;;
        *) echo "unexpected sudo command: $*" >&2; return 98 ;;
    esac
}
"""


class InstallPreGspFirmware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise unittest.SkipTest("requires bubblewrap")
        cls.sandbox = [
            bwrap, "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        ]
        probe = subprocess.run([*cls.sandbox, "/usr/bin/true"], capture_output=True, timeout=15)
        if probe.returncode:
            raise unittest.SkipTest("requires unprivileged user namespaces")

    def exercise(self, staged, extract="1", unit_present=False, stale_autoload=False, **settings):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "etc").mkdir()
            if unit_present:
                # A unit left behind by an earlier AUTOLOAD=1 install.
                unit = work / "etc/systemd/system/nvdriver-devnodes.service"
                unit.parent.mkdir(parents=True)
                unit.write_text("[Unit]\nDescription=earlier run\n")
            if stale_autoload:
                # The autoload entry an earlier AUTOLOAD=1 install left behind.
                entry = work / "etc/modules-load.d/nvdriver.conf"
                entry.parent.mkdir(parents=True)
                entry.write_text("nvidia_rs\n")
            shutil.copyfile(ROOT / "install.sh", work / "install.sh")
            (work / "hooks.sh").write_text(HOOKS)
            (work / "sys/module/nvidia_rs").mkdir(parents=True)
            (work / "sys/module/nvidia_rs/srcversion").write_text("fixture\n")
            (work / "firmware").mkdir()
            obj = work / "src" / RM_OBJECT
            obj.parent.mkdir(parents=True)
            obj.touch()
            if staged:
                (work / STAGED).mkdir(parents=True, exist_ok=True)
            for name in staged:
                (work / STAGED / name).write_bytes(b"staged")
            (work / "tools").mkdir()
            (work / "tools/extract_gv100_firmware.py").write_text(f"""
from pathlib import Path
import sys

with Path("extract-args").open("a") as log:
    print(*sys.argv[1:], file=log)
family = sys.argv[-1]
stage = Path({str(STAGED)!r})
stage.mkdir(parents=True, exist_ok=True)
for name in {PACKS!r} if family == "all" else (f"{{family}}.fw",):
    (stage / name).write_bytes(b"extracted")
""")
            options = []
            for name, value in {"BIND_DEV_NODES": "0", "CONFIGURE_MODPROBE": "0", **settings}.items():
                if value is not None:
                    options.extend(["--setenv", name, value])
            proc = subprocess.run([
                *self.sandbox, "--dev", "/dev", "--ro-bind", str(work / "sys"), "/sys",
                "--ro-bind", str(work / "src"), "/usr/src",
                "--bind", str(work / "etc"), "/etc",
                "--bind", str(work / "firmware"), "/usr/lib/firmware",
                "--bind", str(work), "/work", "--chdir", "/work", "--clearenv",
                "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                "--setenv", "BUILD_BRIDGES", "0", "--setenv", "CONFIGURE_UDEV", "0",
                "--setenv", "SKIP_VOLTA_FOREVER", "1", "--setenv", "EXTRACT_FIRMWARE", extract,
                "--setenv", "NVDRIVER_POLICY_LOCK", "/work/policy.lock",
                *options,
                "/bin/bash", "/work/install.sh",
            ], capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            log = work / "systemctl.log"
            self.last_systemctl = log.read_text().splitlines() if log.exists() else []
            self.last_policy_lock_left = (work / "policy.lock").exists()
            order = work / "order.log"
            self.last_order = order.read_text().splitlines() if order.exists() else []
            etc = work / "etc"
            self.last_etc = {str(path.relative_to(etc)): path.read_text()
                             for path in etc.rglob("*") if path.is_file()}
            args = work / "extract-args"
            installed = {pack.name: pack.read_bytes()
                         for pack in (work / "firmware" / FIRMWARE).glob("*.fw")}
            config = work / "modprobe.conf"
            autoload = work / "modules-load.conf"
            return (args.read_text().splitlines() if args.exists() else [], installed,
                    (work / "modprobe-args").read_text().splitlines(),
                    config.read_text() if config.exists() else None,
                    autoload.read_text() if autoload.exists() else None)

    def assert_extracts_missing_packs(self, staged, families):
        args, installed, _, _, _ = self.exercise(staged)
        self.assertEqual(args, [
            f"--rm-object /usr/src/{RM_OBJECT} --family {family}" for family in families
        ])
        self.assertEqual(installed, {
            name: b"staged" if name in staged else b"extracted" for name in PACKS
        })

    def test_extracts_when_any_pack_is_missing(self):
        for missing in PACKS:
            with self.subTest(missing=missing):
                self.assert_extracts_missing_packs(
                    [name for name in PACKS if name != missing], [Path(missing).stem]
                )

    def test_extracts_maxwell_and_pascal_when_only_volta_is_staged(self):
        self.assert_extracts_missing_packs(["gv100.fw"], ["gm20x", "gp100", "gp10x"])

    def test_extracts_with_no_staging_directory(self):
        self.assert_extracts_missing_packs([], ["all"])

    def test_skips_extraction_when_all_packs_are_staged(self):
        args, installed, _, _, _ = self.exercise(PACKS)
        self.assertEqual(args, [])
        self.assertEqual(installed, dict.fromkeys(PACKS, b"staged"))

    def test_extraction_opt_out_still_installs_staged_packs(self):
        args, installed, _, _, _ = self.exercise(["gv100.fw"], extract="0")
        self.assertEqual(args, [])
        self.assertEqual(installed, {"gv100.fw": b"staged"})

    def test_uvm_sysfs_compat_install_options(self):
        cases = (
            ("standalone defaults", None, None, {}, ["uvm_sysfs_compat=1"]),
            ("side by side", "0", "0", {}, []),
            ("without node binding", "0", "1", {}, []),
            ("without modprobe configuration", "1", "0", {}, []),
            ("keep stock loaded", "1", "1", {"UNLOAD_STOCK": "0"}, []),
            ("explicit override", "1", "1", {"MODPROBE_ARGS": "runtime_engines=1 uvm_sysfs_compat=0"},
             ["uvm_sysfs_compat=1", "uvm_sysfs_compat=0"]),
        )
        for name, bind_nodes, configure_modprobe, settings, expected in cases:
            with self.subTest(name=name):
                _, _, loaded, config, _ = self.exercise(
                    PACKS, BIND_DEV_NODES=bind_nodes, CONFIGURE_MODPROBE=configure_modprobe, **settings,
                )
                self.assertEqual([arg for arg in loaded if arg.startswith("uvm_sysfs_compat=")], expected)
                if configure_modprobe == "0":
                    self.assertIsNone(config)
                else:
                    self.assertIsNotNone(config)
                    directives = [line.split() for line in config.splitlines()]
                    saved = [words[2:] for words in directives if words[:2] == ["options", "nvidia_rs"]]
                    self.assertEqual(saved, [loaded])

    def test_autoload_is_opt_in(self):
        # Boot autoload and the stock blacklist go together: leaving them on by default
        # boots a driver that has no framebuffer yet with nothing behind it.
        _, _, _, config, autoload = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1")
        self.assertIsNotNone(config)
        self.assertNotIn("blacklist", config)
        self.assertNotIn("install nvidia", config)
        self.assertIsNone(autoload)
        # Trial mode does not autoload nvidia_rs, so the boot-time binder would wait
        # for a control node nobody creates and fail; it must stay disabled.
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        _, _, _, config, autoload = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1", AUTOLOAD="1")
        self.assertIn("blacklist nvidia\n", config)
        self.assertIn("install nvidia /bin/false\n", config)
        self.assertEqual(autoload.splitlines()[0], "nvidia_rs")
        self.assertIn("enable nvdriver-devnodes.service", " ".join(self.last_systemctl))

        # A rerun with BIND_DEV_NODES=0 installs nothing, but must still disable the unit
        # an earlier opt-in run enabled: at boot it would wait 60 s for a control node
        # that nothing creates and then delay the services ordered after it.
        self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="0", unit_present=True)
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        # A host that manages module loading itself (CONFIGURE_MODPROBE=0) keeps the
        # binder: nvidia_rs still loads at boot, and only the unit creates the
        # /dev/nvidia* nodes its workloads open.
        self.exercise(PACKS, CONFIGURE_MODPROBE="0", BIND_DEV_NODES="1")
        self.assertIn("enable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        # Converting a takeover to trial removes the autoload entry before it drops the
        # blacklist: an interrupted conversion then boots with stock still blocked and
        # nothing loading nvidia_rs, which keeps the console. The reverse order would
        # leave nvidia_rs_drm (fbdev=0) able to claim the display ahead of the stock
        # driver that trial mode is supposed to bring back.
        self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="0", stale_autoload=True)
        self.assertNotIn("modules-load.d/nvdriver.conf", self.last_etc)
        self.assertNotIn("blacklist", self.last_etc["modprobe.d/nvdriver.conf"])
        self.assertLess(self.last_order.index("rm /etc/modules-load.d/nvdriver.conf"),
                        self.last_order.index("write-modprobe"))

        # An all-off rerun writes no configuration file, but the binder reconcile still
        # touches systemd state, so it has to take the same lock an opt-in install does:
        # otherwise its disable can land right after that install enabled the unit.
        self.exercise(PACKS, unit_present=True)
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertIn("mkdir /work/policy.lock", self.last_order)
        self.assertFalse(self.last_policy_lock_left)


if __name__ == "__main__":
    unittest.main()
