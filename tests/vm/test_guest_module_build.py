"""Exercise the EDU module's staging and Kbuild includes without a kernel toolchain."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class GuestModuleBuildTests(unittest.TestCase):
    def _setup_checkout(self, scratch, with_src=False):
        checkout = scratch / "checkout"
        script = checkout / "tools/vm/build_guest_test.sh"
        script.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "tools/vm/build_guest_test.sh", script)
        for name in ("abi", "kernel-open"):
            (checkout / name).symlink_to(ROOT / name, target_is_directory=True)
        if with_src:
            (checkout / "tests/dma-mock").mkdir(parents=True)
            shutil.copyfile(
                ROOT / "tests/dma-mock/page_table_oracle.c",
                checkout / "tests/dma-mock/page_table_oracle.c",
            )
            (checkout / "tests/vm").mkdir(parents=True)
            for item in (ROOT / "tests/vm").iterdir():
                if item.is_file():
                    shutil.copyfile(item, checkout / "tests/vm" / item.name)
            (checkout / "tools/prepare_kernel_archive.py").write_text("# stub\n", encoding="utf-8")
            (checkout / "tools/vm/verify_rust_guest.py").write_text("# stub\n", encoding="utf-8")
            for rel, body in (
                ("src/common/abi/src/lib.rs", "// abi v1\n"),
                ("src/nvidia/src/lib.rs", "// core v1\n"),
                ("src/nvidia/kernel/lib.rs", "// kernel v1\n"),
            ):
                p = checkout / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")
        else:
            (checkout / "tests").symlink_to(ROOT / "tests", target_is_directory=True)
        external_target = scratch / "artifacts"
        external_target.mkdir()
        (checkout / "target").symlink_to(external_target, target_is_directory=True)
        kernel = scratch / "kernel"
        header = kernel / "include/linux/timer.h"
        header.parent.mkdir(parents=True)
        header.write_text("int timer_delete_sync(struct timer_list *);\n", encoding="utf-8")
        (kernel / "Makefile").write_text(
            "src := $(realpath $(M))\n"
            "srctree := $(CURDIR)\n"
            "objtree := $(CURDIR)\n"
            "include $(src)/Makefile\n"
            "modules:\n"
            '\t@test -n "$(filter -DNV_RS_HAVE_TIMER_DELETE_SYNC,$(ccflags-y))"\n',
            encoding="utf-8",
        )
        return checkout, script, kernel, external_target

    def test_external_target_uses_guest_kernel_header_probes(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            _, script, kernel, _ = self._setup_checkout(scratch, with_src=False)

            # Run the actual staging commands and Makefile, skipping code generation.
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            for name in ("gcc", "ld", "objcopy", "python3"):
                (bin_dir / name).symlink_to(shutil.which("true"))
            # Keep failures inside the fixture even if a selector is ignored.
            make = bin_dir / "make"
            make.write_text(
                '#!/bin/sh\n[ "$1" = -C ] && [ "$2" = "$EXPECTED_TREE" ] || '
                '{ echo "unexpected kernel tree: $2" >&2; exit 98; }\n'
                f'exec "{shutil.which("make")}" "$@"\n',
                encoding="utf-8",
            )
            make.chmod(0o755)
            for selector in ("KERNEL_OUTPUT", "SYSOUT", "KERNEL_SOURCES", "KDIR", "SYSSRC"):
                with self.subTest(selector=selector):
                    env = dict(os.environ, RUSTC="true", EXPECTED_TREE=str(kernel),
                               PATH=f"{bin_dir}:{os.environ['PATH']}")
                    for name in ("KERNEL_OUTPUT", "SYSOUT", "KERNEL_SOURCES", "KDIR", "SYSSRC"):
                        env.pop(name, None)
                    env.pop("NV_RS_KBUILD_JOBS", None)
                    env[selector] = str(kernel)
                    result = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_kbuild_jobs_validation_and_forwarding(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            _, script, kernel, _ = self._setup_checkout(scratch, with_src=False)
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            for name in ("gcc", "ld", "objcopy", "python3"):
                (bin_dir / name).symlink_to(shutil.which("true"))
            make_args_log = scratch / "make_args.log"
            make = bin_dir / "make"
            make.write_text(
                f'#!/bin/sh\nprintf "%s\\n" "$*" > "{make_args_log}"\n'
                '[ "$1" = -C ] && [ "$2" = "$EXPECTED_TREE" ] || exit 98\n',
                encoding="utf-8",
            )
            make.chmod(0o755)
            base_env = dict(
                os.environ,
                RUSTC="true",
                KERNEL_OUTPUT=str(kernel),
                EXPECTED_TREE=str(kernel),
                PATH=f"{bin_dir}:{os.environ['PATH']}",
            )
            for bad in ("0", "00", "abc", "-1"):
                with self.subTest(bad=bad):
                    env = dict(base_env, NV_RS_KBUILD_JOBS=bad)
                    res = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
                    self.assertEqual(res.returncode, 2)
                    self.assertFalse(make_args_log.exists())

            env = dict(base_env, NV_RS_KBUILD_JOBS="3")
            res = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn(f"-C {kernel} -j3 ", make_args_log.read_text(encoding="utf-8"))

    def test_incremental_receipts_skip_unchanged_and_invalidate_on_edits(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            checkout, script, kernel, external_target = self._setup_checkout(scratch, with_src=True)
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            log_file = scratch / "invocations.log"
            seq_file = scratch / "seq.log"

            def write_stub(name, body):
                p = bin_dir / name
                p.write_text("#!/bin/sh\n" + body, encoding="utf-8")
                p.chmod(0o755)
                return p

            write_stub(
                "gcc",
                'if [ "${1:-}" = "--version" ]; then echo "gcc (stub) 14.0"; exit 0; fi\n'
                f'echo "gcc" >> "{log_file}"\n'
                'out=""\n'
                'while [ $# -gt 0 ]; do\n'
                '    if [ "$1" = "-o" ]; then shift; out=$1; fi\n'
                '    shift\n'
                'done\n'
                'printf "bin" > "$out"\n'
                'chmod +x "$out"\n',
            )
            fake_rustc = write_stub(
                "rustc",
                'if [ "${1:-}" = "-vV" ]; then echo "rustc 1.100.0-stub"; exit 0; fi\n'
                'crate="" ; out=""\n'
                'while [ $# -gt 0 ]; do\n'
                '    case "$1" in\n'
                '        --crate-name) shift; crate=$1 ;;\n'
                '        -o) shift; out=$1 ;;\n'
                '    esac\n'
                '    shift\n'
                'done\n'
                f'echo "rustc:$crate" >> "{log_file}"\n'
                f'echo x >> "{seq_file}"\n'
                f'printf "%s:%s\\n" "$crate" "$(wc -l < "{seq_file}")" > "$out"\n',
            )
            ld_ver_file = scratch / "ld_ver.txt"
            ld_ver_file.write_text("GNU ld (stub) 2.42\n", encoding="utf-8")
            write_stub(
                "ld",
                f'if [ "${{1:-}}" = "--version" ]; then cat "{ld_ver_file}"; exit 0; fi\n'
                f'echo "ld" >> "{log_file}"\n'
                'out=""\n'
                'while [ $# -gt 0 ]; do\n'
                '    if [ "$1" = "-o" ]; then shift; out=$1; fi\n'
                '    shift\n'
                'done\n'
                'printf "obj" > "$out"\n',
            )
            write_stub(
                "objcopy",
                'if [ "${1:-}" = "--version" ]; then echo "GNU objcopy (stub) 2.42"; exit 0; fi\n'
                'exit 0\n',
            )
            py_args = scratch / "python3_args.log"
            write_stub("python3", f'echo "$*" >> "{py_args}"\nexit 0\n')
            for tool in ("ar", "nm", "llvm-ar-stub"):
                write_stub(tool, f'if [ "${{1:-}}" = "--version" ]; then echo "{tool} (stub) 1.0"; fi\nexit 0\n')
            # Like llvm-nm: the first line is the same for every release, the version follows it.
            nm_ver_file = scratch / "llvm_nm_ver.txt"
            nm_ver_file.write_text("  LLVM version 18.1.8\n", encoding="utf-8")
            write_stub(
                "llvm-nm-stub",
                'if [ "${1:-}" = "--version" ]; then\n'
                '    echo "llvm-nm, compatible with GNU nm"\n'
                f'    cat "{nm_ver_file}"\n'
                'fi\nexit 0\n',
            )
            write_stub("make", "exit 0\n")

            env = dict(
                os.environ,
                RUSTC=str(fake_rustc),
                KERNEL_OUTPUT=str(kernel),
                NV_RS_KBUILD_JOBS="2",
                PATH=f"{bin_dir}:{os.environ['PATH']}",
            )
            # The defaults are under test first: a developer's own AR or NM must not reach it.
            env.pop("AR", None)
            env.pop("NM", None)

            def run_once():
                log_file.write_text("", encoding="utf-8")
                res = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                return [line for line in log_file.read_text(encoding="utf-8").splitlines() if line]

            # 1. Cold build runs gcc, all 3 Rust stages, and ld.
            self.assertEqual(
                run_once(),
                ["gcc", "rustc:nv_rs_abi", "rustc:nv_rs_core", "rustc:vm_rust_backing", "ld"],
            )
            # The archive step gets the default ar and nm when AR and NM are not set.
            def archive_tools():
                calls = [
                    line for line in py_args.read_text(encoding="utf-8").splitlines()
                    if "prepare_kernel_archive.py" in line
                ]
                return calls[-1].split(" --ar ", 1)[1]

            self.assertEqual(archive_tools(), "ar --nm nm")
            # 2. Unchanged warm rebuild skips all cached Rust stages (gcc always rebuilds rmapi_user_test).
            self.assertEqual(run_once(), ["gcc"])
            # 3. Editing kernel-only Rust rebuilds only vm_rust_backing + ld.
            (checkout / "src/nvidia/kernel/lib.rs").write_text("// kernel v2\n", encoding="utf-8")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 4. Editing ABI Rust invalidates all 3 Rust stages.
            (checkout / "src/common/abi/src/lib.rs").write_text("// abi v2\n", encoding="utf-8")
            self.assertEqual(
                run_once(),
                ["gcc", "rustc:nv_rs_abi", "rustc:nv_rs_core", "rustc:vm_rust_backing", "ld"],
            )
            # 5. Tampering with an output artifact invalidates its receipt.
            (external_target / "vm-module/rust_backing.o_binary").write_bytes(b"corrupt")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 6. Upgrading ld invalidates rust_backing.o_binary even when sources are unchanged.
            ld_ver_file.write_text("GNU ld (stub) 2.43\n", encoding="utf-8")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 6b. AR and NM select the archive tools, and a different tool invalidates the receipt.
            py_args.write_text("", encoding="utf-8")
            env.update(AR="llvm-ar-stub", NM="llvm-nm-stub")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            self.assertEqual(archive_tools(), "llvm-ar-stub --nm llvm-nm-stub")
            self.assertEqual(run_once(), ["gcc"])
            # A new release of the selected nm behind the same first line invalidates the receipt.
            nm_ver_file.write_text("  LLVM version 19.1.7\n", encoding="utf-8")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            self.assertEqual(run_once(), ["gcc"])
            del env["AR"], env["NM"]
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 7. Without flock, receipts are not reused (all Rust stages rebuild cleanly).
            no_flock_bin = scratch / "no_flock_bin"
            no_flock_bin.mkdir()
            for tool in ("sh", "dirname", "chmod", "uname", "mkdir", "cp", "cmp", "rm", "mv", "cat", "sed", "grep", "head", "nproc", "getconf", "find", "sort", "sha256sum", "ar", "nm", "wc"):
                resolved = shutil.which(tool)
                if resolved:
                    (no_flock_bin / tool).symlink_to(resolved)
            no_flock_env = dict(env, PATH=f"{bin_dir}:{no_flock_bin}")
            log_file.write_text("", encoding="utf-8")
            res = subprocess.run(["sh", str(script)], env=no_flock_env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertEqual(
                [line for line in log_file.read_text(encoding="utf-8").splitlines() if line],
                ["gcc", "rustc:nv_rs_abi", "rustc:nv_rs_core", "rustc:vm_rust_backing", "ld"],
            )


if __name__ == "__main__":
    unittest.main()
