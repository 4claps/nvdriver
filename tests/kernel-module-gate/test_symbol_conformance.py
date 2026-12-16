#!/usr/bin/env python3
"""Offline unit tests for UVM & modeset symbol conformance checks (#180)."""
from __future__ import annotations

import io
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import check_modeset_symbol_conformance as ms_check  # noqa: E402
import check_uvm_symbol_conformance as uvm_check  # noqa: E402
import stock_abi  # noqa: E402


class TestSymbolConformance(unittest.TestCase):
    def _uvm_base_inputs(self, modversions: bool = True) -> dict:
        uvm_syms = [f"nvUvmInterfaceSym{i:02d}" for i in range(76)]
        rust_syms = [f"nv_rs_uvm_iface_sym{i:02d}" for i in range(76)]
        rust_syms += sorted(uvm_check.REQUIRED_BRIDGE_HELPERS)
        crc = "0x12345678" if modversions else "0x00000000"
        return {
            "stock_uvm_ko": "/fake/nvidia-uvm.ko",
            "stock_nv_ko": "/fake/nvidia.ko",
            "stock_uvm_und": set(uvm_syms),
            "stock_nv_def": set(uvm_syms),
            "stock_uvm_crcs": {s: crc for s in uvm_syms} if modversions else None,
            "bridge_symvers": {s: crc for s in uvm_syms},
            "bridge_def": set(uvm_syms),
            "bridge_und": set(rust_syms),
            "bridge_modvers": {s: crc for s in rust_syms} if modversions else None,
            "nv_rs_symvers": {s: crc for s in rust_syms},
            "rust_def": set(rust_syms),
        }

    def _modeset_base_inputs(self, modversions: bool = True) -> dict:
        rust_syms = [f"nv_rs_modeset_op{i}" for i in range(8)]
        crc = "0xfb08ecf0" if modversions else "0x00000000"
        return {
            "stock_modeset_ko": "/fake/nvidia-modeset.ko",
            "stock_drm_ko": "/fake/nvidia-drm.ko",
            "stock_nv_ko": "/fake/nvidia.ko",
            "stock_nv_def": {"nvidia_get_rm_ops"},
            "stock_ms_def": {"nvKmsKapiGetFunctionsTable"},
            "stock_ms_und": {"nvidia_get_rm_ops"},
            "stock_drm_und": {"nvKmsKapiGetFunctionsTable"},
            "stock_ms_crcs": {"nvidia_get_rm_ops": crc} if modversions else None,
            "stock_drm_crcs": {"nvKmsKapiGetFunctionsTable": "0xabcdef01"} if modversions else None,
            "combined_symvers": {"nvidia_get_rm_ops": crc},
            "combined_def": {"nvidia_get_rm_ops"},
            "bridge_und": set(rust_syms),
            "bridge_modvers": {s: crc for s in rust_syms} if modversions else None,
            "nv_rs_symvers": {s: crc for s in rust_syms},
            "rust_def": set(rust_syms),
        }

    def test_target_abi_parsing(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(stock_abi.target_abi(None))
            self.assertEqual(stock_abi.target_abi("620"), "620")
        with mock.patch.dict("os.environ", {stock_abi.ENV: "620.73.04"}, clear=True):
            self.assertEqual(stock_abi.target_abi(None), "620.73.04")
            self.assertEqual(stock_abi.target_abi("580"), "580")
        for bad in ("570", "620.x", "abc", "6200", "620.73", "620.73.04.1"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                stock_abi.target_abi(bad)

    def test_target_abi_release_match_and_symbol_count(self) -> None:
        self.assertTrue(stock_abi.matches("620", "620.73.04"))
        self.assertTrue(stock_abi.matches("620.73.04", "620.73.04"))
        self.assertFalse(stock_abi.matches("620.73.04", "620.70.06"))
        self.assertFalse(stock_abi.matches("62", "620.73.04"))
        stock_abi.require_stock_release(None, "580.178.04")
        with self.assertRaises(SystemExit):
            stock_abi.require_stock_release("620", "580.178.04")
        self.assertEqual(stock_abi.uvm_symbol_count(None), 76)
        self.assertEqual(stock_abi.uvm_symbol_count("580.178.04"), 76)
        self.assertEqual(stock_abi.uvm_symbol_count("620.73.04"), 79)

    def test_main_refuses_a_stock_tree_of_another_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ko = Path(tmp) / "stock.ko"
            ko.write_bytes(b"")
            for module, argv in (
                (uvm_check, ["--stock-uvm-ko", str(ko), "--stock-nvidia-ko", str(ko)]),
                (ms_check, ["--stock-modeset-ko", str(ko), "--stock-drm-ko", str(ko),
                            "--stock-nvidia-ko", str(ko)]),
            ):
                artifacts = {n: ko for n in (
                    "RUST_OBJ", "NVIDIA_RS_KO", "NVIDIA_RS_SYMVERS", "BRIDGE_KO", "BRIDGE_SYMVERS")}
                with self.subTest(module=module.__name__), \
                        mock.patch.multiple(module, **artifacts), \
                        mock.patch.object(module, "run", return_value="580.178.04\n"), \
                        mock.patch.object(module.sys, "argv", ["x", "--target-stock-abi", "620"] + argv):
                    with self.assertRaises(SystemExit) as caught:
                        module.main()
                    self.assertIn("target stock ABI is 620", str(caught.exception))

    def test_uvm_passes_with_modversions(self) -> None:
        report = uvm_check.evaluate_conformance(**self._uvm_base_inputs(modversions=True))
        self.assertTrue(report["passed"])
        self.assertTrue(report["modversions_enabled"])
        self.assertEqual(report["exact_crc_match_count"], 76)

    def test_uvm_passes_without_modversions(self) -> None:
        report = uvm_check.evaluate_conformance(**self._uvm_base_inputs(modversions=False))
        self.assertTrue(report["passed"])
        self.assertFalse(report["modversions_enabled"])
        self.assertEqual(report["exact_crc_match_count"], 0)
        self.assertEqual(report["bridge_exported_count"], 76)

    def test_explicit_r620_detects_missing_access_bits_backing(self) -> None:
        data = self._uvm_base_inputs()
        data["expected_symbol_count"] = 79
        result = uvm_check.evaluate_conformance(**data)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["r620_access_bits_handlers_wired"])
        self.assertEqual(set(result["missing_access_bits_handlers"]), set(uvm_check.R620_ACCESS_BITS_HANDLERS))

    def test_stock_imports_require_access_bits_even_when_exact_checks_are_skipped(self) -> None:
        inputs = self._uvm_base_inputs(modversions=False)
        inputs["stock_uvm_und"].update(uvm_check.R620_ACCESS_BITS_SYMBOLS)
        inputs["stock_nv_def"].update(uvm_check.R620_ACCESS_BITS_SYMBOLS)
        inputs["skipped_exact_gate"] = True
        report = uvm_check.evaluate_conformance(**inputs)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["r620_access_bits_handlers_wired"])
        handlers = set(uvm_check.R620_ACCESS_BITS_HANDLERS)
        inputs["bridge_und"].update(handlers)
        inputs["rust_def"].update(handlers)
        inputs["nv_rs_symvers"].update(dict.fromkeys(handlers, "0x00000000"))
        report = uvm_check.evaluate_conformance(**inputs)
        self.assertTrue(report["passed"])
        self.assertTrue(report["checks"]["r620_access_bits_handlers_wired"])

    def test_uvm_rejects_wrong_bridge_helper_with_correct_import_count(self) -> None:
        for helper in sorted(uvm_check.REQUIRED_BRIDGE_HELPERS):
            with self.subTest(helper=helper):
                inputs = self._uvm_base_inputs(modversions=False)
                replacement = "nv_rs_uvm_iface_unrelated"
                inputs["bridge_und"].remove(helper)
                inputs["bridge_und"].add(replacement)
                inputs["rust_def"].add(replacement)
                inputs["nv_rs_symvers"][replacement] = "0x00000000"

                report = uvm_check.evaluate_conformance(**inputs)
                self.assertFalse(report["passed"])
                self.assertEqual(report["missing_bridge_helpers"], [helper])

    def test_uvm_fails_without_modversions_when_export_missing(self) -> None:
        inputs = self._uvm_base_inputs(modversions=False)
        inputs["bridge_def"].remove("nvUvmInterfaceSym00")
        report = uvm_check.evaluate_conformance(**inputs)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["all_stock_uvm_symbols_exported_by_bridge"])

    def test_uvm_fails_on_modversions_enabled_mismatch(self) -> None:
        inputs = self._uvm_base_inputs(modversions=True)
        inputs["bridge_modvers"] = None
        report = uvm_check.evaluate_conformance(**inputs)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["all_stock_uvm_modversions_crcs_match"])
        self.assertFalse(report["checks"]["bridge_to_nvidia_rs_modversions_crcs_match"])

    def test_uvm_fails_without_modversions_on_direct_collision(self) -> None:
        inputs = self._uvm_base_inputs(modversions=False)
        inputs["nv_rs_symvers"]["nvUvmInterfaceSym00"] = "0x00000000"
        report = uvm_check.evaluate_conformance(**inputs)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["no_direct_nvUvmInterface_collision_in_nvidia_rs"])

    def test_modeset_passes_with_modversions(self) -> None:
        report = ms_check.evaluate_conformance(**self._modeset_base_inputs(modversions=True))
        self.assertTrue(report["passed"])
        self.assertTrue(report["modversions_enabled"])
        self.assertEqual(report["exact_crc_match_count"], 1)

    def test_modeset_passes_without_modversions(self) -> None:
        report = ms_check.evaluate_conformance(**self._modeset_base_inputs(modversions=False))
        self.assertTrue(report["passed"])
        self.assertFalse(report["modversions_enabled"])
        self.assertEqual(report["exact_crc_match_count"], 0)
        self.assertEqual(report["bridge_exported_count"], 1)

    def test_modeset_fails_on_modversions_enabled_mismatch(self) -> None:
        inputs = self._modeset_base_inputs(modversions=True)
        inputs["stock_ms_crcs"] = None
        report = ms_check.evaluate_conformance(**inputs)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["all_stock_modeset_drm_modversions_crcs_match"])
        self.assertEqual(report["missing_modversions_inputs"], ["stock_modeset"])
        self.assertEqual(report["crc_mismatches"], [])

    def test_modeset_reports_missing_stock_drm_modversions_separately_from_crc_mismatches(self) -> None:
        inputs = self._modeset_base_inputs(modversions=True)
        inputs["stock_drm_crcs"] = None
        report = ms_check.evaluate_conformance(**inputs)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["all_stock_modeset_drm_modversions_crcs_match"])
        self.assertEqual(report["missing_modversions_inputs"], ["stock_drm"])
        # stock modeset and bridge CRCs for nvidia_get_rm_ops are equal, so crc_mismatches stays empty.
        self.assertEqual(report["crc_mismatches"], [])

    def test_explicit_crc_exception_requires_both_values(self) -> None:
        cases = [
            (uvm_check, self._uvm_base_inputs(), "stock_uvm_crcs", "nvUvmInterfaceSym00"),
            (ms_check, self._modeset_base_inputs(), "stock_ms_crcs", "nvidia_get_rm_ops"),
        ]
        for checker, inputs, stock_crcs, symbol in cases:
            with self.subTest(checker=checker.__name__):
                inputs["allowed_crc_differences"] = frozenset({symbol})
                inputs[stock_crcs][symbol] = "0x11111111"
                result = checker.evaluate_conformance(**inputs)
                self.assertTrue(result["passed"])
                self.assertEqual(result["allowed_crc_mismatches"][0]["symbol"], symbol)
                del inputs[stock_crcs][symbol]
                result = checker.evaluate_conformance(**inputs)
                self.assertFalse(result["passed"])
                self.assertEqual(result["allowed_crc_mismatches"], [])
                self.assertEqual(result["unexpected_crc_mismatches"][0]["symbol"], symbol)

    def test_modeset_rejects_missing_crcs_in_explicit_stock_cross_check(self) -> None:
        inputs = self._modeset_base_inputs()
        inputs["stock_drm_crcs"] = {}
        inputs["stock_modeset_symvers"] = {}
        result = ms_check.evaluate_conformance(**inputs)
        self.assertTrue(result["stock_drm_modeset_nvkmskapi_checked"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["stock_drm_modeset_nvkmskapi_crc_mismatches"][0]["symbol"],
                         "nvKmsKapiGetFunctionsTable")

    def test_parse_modversions_returns_none_when_versions_section_absent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nvrs-modver-test-") as tmpdir:
            src = Path(tmpdir) / "empty.s"
            obj = Path(tmpdir) / "empty.ko"
            src.write_text(".text\n.globl dummy\ndummy:\n  ret\n")
            subprocess.check_call(["as", "-o", str(obj), str(src)])
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                self.assertIsNone(uvm_check.parse_modversions(obj))
                self.assertIsNone(ms_check.parse_modversions(obj))
            self.assertEqual(err_buf.getvalue(), "")

    def test_parse_modversions_raises_and_prints_stderr_when_versions_section_present(self) -> None:
        fake_fail = subprocess.CompletedProcess(
            args=["modprobe", "--dump-modversions", "/fake.ko"],
            returncode=1,
            stdout="",
            stderr="modprobe: ERROR: malformed __versions section\n",
        )
        for mod in (uvm_check, ms_check):
            err_buf = io.StringIO()
            with (
                mock.patch.object(mod.subprocess, "run", return_value=fake_fail),
                mock.patch.object(mod, "has_modversions_section", return_value=True),
                mock.patch.object(mod, "read_section_bytes", return_value=None),
                redirect_stderr(err_buf),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    mod.parse_modversions(Path("/fake.ko"))
            self.assertIn("malformed __versions section", err_buf.getvalue())

    def test_parse_versions_section_compact_classic_padding_and_truncated(self) -> None:
        def pack_compact(entries: list[tuple[int, bytes]], trailing_zeros: int = 0) -> bytes:
            chunks = []
            for crc, name in entries:
                # 8-byte header + NUL-terminated name padded to 4-byte boundary.
                raw_name = name + b"\x00"
                rec_len = (8 + len(raw_name) + 3) & ~3
                chunks.append(struct.pack("<II", rec_len, crc) + raw_name.ljust(rec_len - 8, b"\x00"))
            return b"".join(chunks) + (b"\x00" * trailing_zeros)

        def pack_classic(entries: list[tuple[int, bytes]], trailing_zeros: int = 0) -> bytes:
            ulong_sz = struct.calcsize("N")
            chunks = []
            for crc, name in entries:
                chunks.append(crc.to_bytes(ulong_sz, "little") + name.ljust(64 - ulong_sz, b"\x00"))
            return b"".join(chunks) + (b"\x00" * trailing_zeros)

        expected = {
            "module_layout": "0x12345678",
            "nvUvmInterfaceSessionCreate": "0xabcdef01",
            "nvidia_get_rm_ops": "0x00fedcba",
        }
        entries = [
            (0x12345678, b"module_layout"),
            (0xABCDEF01, b"nvUvmInterfaceSessionCreate"),
            (0x00FEDCBA, b"nvidia_get_rm_ops"),
        ]
        compact_blob = pack_compact(entries, trailing_zeros=16)
        classic_blob = pack_classic(entries, trailing_zeros=64)
        # Truncated compact record (declares length 32 but only 12 bytes remain) + < 64 bytes total.
        truncated_blob = struct.pack("<II", 32, 0x11223344) + b"short"

        for mod in (uvm_check, ms_check):
            self.assertEqual(mod.parse_versions_section(compact_blob), expected)
            self.assertEqual(mod.parse_versions_section(classic_blob), expected)
            self.assertEqual(mod.parse_versions_section(truncated_blob), {})
            self.assertEqual(mod.parse_versions_section(b"\x00" * 16), {})

    def test_parse_modversions_falls_back_to_compact_elf_section_on_modprobe_einval(self) -> None:
        # Build a real ELF object containing a compact __versions section with 2 records + zero padding.
        def compact_bytes(crc: int, name: str) -> bytes:
            raw = name.encode("ascii") + b"\x00"
            rec_len = (8 + len(raw) + 3) & ~3
            return struct.pack("<II", rec_len, crc) + raw.ljust(rec_len - 8, b"\x00")

        blob = (
            compact_bytes(0xDEADBEEF, "nvidia_get_rm_ops")
            + compact_bytes(0x01020304, "nvUvmInterfaceSessionCreate")
            + b"\x00" * 8
        )
        asm_bytes = ", ".join(f"0x{b:02x}" for b in blob)
        fake_einval = subprocess.CompletedProcess(
            args=["modprobe", "--dump-modversions", "/fake.ko"],
            returncode=1,
            stdout="",
            stderr="modprobe: ERROR: could not dump modversions: Invalid argument\n",
        )
        with tempfile.TemporaryDirectory(prefix="nvrs-compact-modver-") as tmpdir:
            src = Path(tmpdir) / "compact.s"
            obj = Path(tmpdir) / "compact.ko"
            src.write_text(
                ".text\n.globl dummy\ndummy:\n  ret\n"
                f'.section __versions,"a"\n.byte {asm_bytes}\n'
            )
            subprocess.check_call(["as", "-o", str(obj), str(src)])
            for mod in (uvm_check, ms_check):
                real_run = mod.subprocess.run

                def fake_run(cmd, *args, _real=real_run, **kwargs):
                    if cmd and Path(cmd[0]).name == "modprobe":
                        return fake_einval
                    return _real(cmd, *args, **kwargs)

                with mock.patch.object(mod.subprocess, "run", side_effect=fake_run):
                    parsed = mod.parse_modversions(obj)
                self.assertEqual(
                    parsed,
                    {
                        "nvidia_get_rm_ops": "0xdeadbeef",
                        "nvUvmInterfaceSessionCreate": "0x01020304",
                    },
                )

    def test_parse_extended_versions_uses_the_full_symbol_names(self) -> None:
        long_name = "nvdriver_fixture_" + "long_" * 13 + "symbol"
        with tempfile.TemporaryDirectory() as tmpdir:
            ko = Path(tmpdir) / "extended.ko"
            source = (
                '.section __versions,"a"\n.quad 0x12345678\n.asciz "short"\n.balign 64\n'
                '.section __version_ext_crcs,"a"\n.long 0x12345678, 0xabcdef01\n'
                f'.section __version_ext_names,"a"\n.asciz "short", "{long_name}"\n.byte 0\n'
            )
            subprocess.run(["as", "-o", str(ko)], input=source, text=True, check=True)
            # kmod can return success but only list symbols from the basic table.
            actual_run = subprocess.run

            def basic_only(cmd, *args, **kwargs):
                if Path(cmd[0]).name == "modprobe":
                    return subprocess.CompletedProcess(cmd, 0, "0x12345678 short\n", "")
                return actual_run(cmd, *args, **kwargs)

            with mock.patch.object(subprocess, "run", side_effect=basic_only):
                for mod in (uvm_check, ms_check):
                    with self.subTest(tool=mod.__name__):
                        self.assertEqual(mod.parse_modversions(ko),
                                         {"short": "0x12345678", long_name: "0xabcdef01"})

    def test_incomplete_extended_versions_are_rejected(self) -> None:
        crc = '.section __version_ext_crcs,"a"\n.long 0x12345678\n'
        names = '.section __version_ext_names,"a"\n.asciz "name"\n'
        with tempfile.TemporaryDirectory() as tmpdir:
            ko = Path(tmpdir) / "invalid.ko"
            for sections in (crc, names, crc + names + '.asciz "extra"\n',
                             crc + '.byte 1\n' + names,
                             crc + '.section __version_ext_names,"a"\n.ascii "unterminated"\n'):
                subprocess.run(["as", "-o", str(ko)], input=sections, text=True, check=True)
                for mod in (uvm_check, ms_check):
                    with self.subTest(tool=mod.__name__, sections=sections):
                        self.assertTrue(mod.has_modversions_section(ko))
                        with self.assertRaisesRegex(ValueError, "extended module versions"):
                            mod.parse_modversions(ko)


if __name__ == "__main__":
    unittest.main()
