"""Verify incremental builds and compiler failures using the production Makefile."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class KernelMakeFlagsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        for name in ("utils.mk", "src/nvidia/Makefile", "tools/timer-timeout-build-product.py",
                     "src/common/abi/src/lib.rs"):
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        for name in ("src/nvidia/src", "src/nvidia/kernel", "kernel-open/nvidia", "headers"):
            (root / name).mkdir(parents=True)
        self.library = root / "kernel-open/nvidia/libnv_rs_abi.rlib"
        self.compiler = root / "record arguments"
        self.log = root / "compiler.log"
        # An empty version response keeps the configuration key stable when
        # the fixture compiler disappears, so the cached case stays cached.
        self.compiler.write_text(
            '#!/bin/sh\n[ "$1" != -vV ] || exit 0\n'
            'printf "compile\\n" >> "$COMPILER_LOG"\n'
            'for output do :; done\nprintf "%s\\n" "$@" > "$output"\n'
        )
        self.compiler.chmod(0o755)
        self.env = dict(os.environ, LC_ALL="C", RUSTC=str(self.compiler),
                        COMPILER_LOG=str(self.log), NV_RS_ARCH="x86_64",
                        KERNEL_OUTPUT=str(root / "headers"))
        for name in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES"):
            self.env.pop(name, None)

    def make(self, *args, check=True):
        return subprocess.run(["make", "-C", str(self.root / "src/nvidia"), *map(str, args)],
                              env=self.env, capture_output=True, text=True, check=check)

    def compile_count(self):
        return self.log.read_text().count("compile\n")

    def test_changing_ibt_rebuilds_an_existing_rust_library_once(self):
        self.make(self.library, "NV_RS_KERNEL_IBT=0")
        self.assertNotIn("cf-protection=branch", self.library.read_text().splitlines())
        self.make(self.library, "NV_RS_KERNEL_IBT=1")
        self.assertIn("cf-protection=branch", self.library.read_text().splitlines())
        before = self.compile_count()
        self.make(self.library, "NV_RS_KERNEL_IBT=1")
        self.assertEqual(self.compile_count(), before)

    def test_executable_path_with_spaces(self):
        self.make(self.library, f"RUSTC={self.compiler}")
        before = self.compile_count()
        self.make(self.library, f"RUSTC={self.compiler}")
        self.assertEqual(self.compile_count(), before)
        self.make("-B", self.library, f"RUSTC={self.compiler}")
        self.assertGreater(self.compile_count(), before)

    def test_command_line_path_matches_recipe_lookup(self):
        bindir = self.root / "compiler bin"
        bindir.mkdir()
        compiler = "nvdriver-test-rustc"
        (bindir / compiler).symlink_to(self.compiler)
        inherited = self.env["PATH"]
        override = f"{bindir}:{inherited}"
        args = (f"RUSTC={compiler}", "NV_RS_KERNEL_IBT=0")
        self.make(self.library, *args, f"PATH={override}")
        before = self.compile_count()
        self.make(self.library, *args, f"PATH={override}")
        self.assertEqual(self.compile_count(), before)
        self.make("-B", self.library, *args, f"PATH={override}")
        self.assertGreater(self.compile_count(), before)
        before = self.compile_count()
        original = self.library.read_bytes()
        self.env["PATH"] = override
        for force in ([], ["-B"]):
            with self.subTest(force=force):
                proc = self.make(*force, self.library, *args,
                                 f"PATH={inherited}", check=False)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("rustc not found", proc.stderr)
                self.assertEqual(self.library.read_bytes(), original)
                self.assertEqual(self.compile_count(), before)

    def test_missing_compiler_fails_even_with_cached_library(self):
        self.make(self.library, "NV_RS_KERNEL_IBT=0")
        before = self.compile_count()
        original = self.library.read_bytes()
        self.compiler.unlink()
        for compiler in ("", str(self.compiler)):
            for force in ([], ["-B"]):
                with self.subTest(compiler=compiler, force=force):
                    proc = self.make(*force, self.library, f"RUSTC={compiler}",
                                     "NV_RS_KERNEL_IBT=0", check=False)
                    self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    self.assertIn("rustc not found", proc.stderr)
                    self.assertNotIn("(ignored)", proc.stderr)
                    self.assertEqual(self.library.read_bytes(), original)
                    self.assertEqual(self.compile_count(), before)

    def test_non_executable_compiler_is_rejected(self):
        self.compiler.chmod(0o644)
        proc = self.make(self.library, check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("rustc not found", proc.stderr)

    def test_clean_does_not_require_compiler(self):
        self.make(self.library)
        self.make("clean", "RUSTC=")
        self.assertFalse(self.library.exists())

    def test_nonzero_compiler_exit_is_fatal(self):
        self.make(self.library)
        original = self.library.read_bytes()
        self.compiler.write_text("#!/bin/sh\n[ \"$1\" != -vV ] || exit 0\nexit 23\n")
        proc = self.make("-B", self.library, check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Error 23", proc.stderr)
        self.assertNotIn("(ignored)", proc.stderr)
        self.assertEqual(self.library.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
