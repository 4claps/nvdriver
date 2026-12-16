"""Offline unit tests for oracle portability and capture/comparison tools."""
from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load(rel_path: str, module_name: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestOraclePortabilityAndCapture(unittest.TestCase):
    def test_uvm_ioctl_layout_resolves_env_and_rejects_bad_flag(self):
        mod = _load("tools/check_uvm_ioctl_layout.py", "check_uvm_ioctl_layout")
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            (tree / "nvidia-uvm").mkdir(parents=True)
            (tree / "common/inc").mkdir(parents=True)
            (tree / "nvidia-uvm/uvm.c").write_text("// stub\n")
            with mock.patch.dict(os.environ, {"NV_RS_KERNEL_SRC": str(tree)}, clear=False):
                trees = mod.resolve_source_trees()
            self.assertEqual(trees[0][0], "env")
            self.assertEqual(trees[0][1], tree)
        with self.assertRaises(SystemExit) as ctx:
            mod.main(["--unknown-flag"])
        self.assertEqual(ctx.exception.code, 2)

    def test_tlb_and_system_time_oracles_honor_env_override(self):
        tlb = _load("tools/check_gv100_tlb_oracle.py", "check_gv100_tlb_oracle")
        systime = _load("tools/check_system_time_source.py", "check_system_time_source")
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            (tree / "nvidia-uvm").mkdir(parents=True)
            (tree / "nvidia").mkdir(parents=True)
            (tree / "nvidia-uvm/uvm_pascal_host.c").write_text("")
            (tree / "nvidia/os-interface.c").write_text("")
            with mock.patch.dict(os.environ, {"NV_RS_KERNEL_SRC": str(tree)}, clear=False):
                self.assertEqual(tlb.resolve_uvm_source_dir(), tree / "nvidia-uvm")
                self.assertEqual(
                    systime.resolve_original_os_interface(),
                    tree / "nvidia/os-interface.c",
                )

    def test_compare_software_controls_label_normalization_is_single_pass(self):
        mod = _load("tools/compare_software_controls.py", "compare_software_controls")
        mapping = {0xC1: 0xC2, 0xC2: 0xC3}
        # Single-pass boundary-aware replacement must not chain 0xc1->0xc2->0xc3
        # and must not corrupt longer hex tokens like 0xc10.
        self.assertEqual(
            mod.normalize_label("alloc 0xc1 next 0xc2 keep 0xc10", mapping),
            "alloc 0xc2 next 0xc3 keep 0xc10",
        )
        # Unknown ioctl kind reports an issue instead of crashing with KeyError.
        rec = {
            "request": "0xc01046ff",
            "input_top": "00" * 16,
            "response": "00" * 16,
            "linux_errno": 0,
            "status": 0,
            "label": "unknown",
        }
        cases = mod.compare_records({"records": [rec]}, {"records": [rec]})
        self.assertEqual(len(cases), 1)
        self.assertFalse(cases[0]["passed"])
        self.assertTrue(any("unsupported ioctl kind" in issue for issue in cases[0]["issues"]))

    def test_numeric_gpu_ids_are_not_renamed_as_client_handles(self):
        mod = _load("tools/compare_software_controls.py", "compare_software_controls")

        def case(client, command):
            def wrap(*words):
                return b"".join(w.to_bytes(4, "little") for w in words).hex()
            alloc = dict(request="0x2b", label="client", linux_errno=0, status=0,
                         input_top=wrap(0, 0, 0, 0x41), response=wrap(0, 0, client, 0x41))
            payload = wrap(client)
            ctrl = dict(request="0x2a", label="query", linux_errno=0, status=0,
                        input_top=wrap(client, client, command), response=wrap(client, client, command),
                        input_payload=payload, payload=payload)
            return {"records": [alloc, ctrl]}

        # CLIENT_GET_HANDLE_INFO starts with hObject. GPU_GET_ATTACHED_IDS returns GPU IDs.
        for command, expected in ((0xd02, True), (0x201, False)):
            with self.subTest(command=hex(command)):
                rows = mod.compare_records(case(0xc1, command), case(0xc2, command))
                self.assertTrue(rows[0]["passed"])
                self.assertEqual(rows[1]["passed"], expected)
                if not expected:
                    self.assertIn("normalized output payload differs", rows[1]["issues"])

        for index, expected in ((1, True), (2, False)):
            old, new = case(0xc1, 0xd02), case(0xc2, 0xd02)
            for run, client in ((old, 0xc1), (new, 0xc2)):
                ctrl = run["records"][1]
                ctrl["input_payload"] += index.to_bytes(4, "little").hex() + "00" * 8
                ctrl["payload"] += index.to_bytes(4, "little").hex() + client.to_bytes(8, "little").hex()
            self.assertEqual(mod.compare_records(old, new)[1]["passed"], expected)

    def test_cuda_basic_binds_64bit_argtypes(self):
        mod = _load("tools/ioctl_capture/cuda_basic.py", "ioctl_capture_cuda_basic")

        class FakeFn:
            argtypes = None
            restype = None

        class FakeCuda:
            def __init__(self):
                for name in (
                    "cuInit",
                    "cuDeviceGet",
                    "cuCtxCreate_v2",
                    "cuMemAlloc_v2",
                    "cuMemcpyHtoD_v2",
                    "cuMemcpyDtoH_v2",
                    "cuCtxSynchronize",
                    "cuMemFree_v2",
                    "cuCtxDestroy_v2",
                ):
                    setattr(self, name, FakeFn())

        fake = mod._bind_cuda(FakeCuda())
        self.assertEqual(fake.cuMemAlloc_v2.argtypes[1], ctypes.c_size_t)
        self.assertEqual(tuple(fake.cuMemcpyHtoD_v2.argtypes), (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t))
        self.assertEqual(tuple(fake.cuMemcpyDtoH_v2.argtypes), (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t))
        self.assertEqual(tuple(fake.cuMemFree_v2.argtypes), (ctypes.c_uint64,))

    def test_cuda_basic_can_pin_and_record_pci_bus_id(self):
        mod = _load("tools/ioctl_capture/cuda_basic.py", "ioctl_capture_cuda_basic")

        class FakeCuda:
            def __init__(self):
                self.requested = None

            def cuDeviceGetByPCIBusId(self, device, pci_bus_id):
                self.requested = pci_bus_id.decode()
                device._obj.value = 7
                return 0

            def cuDeviceGetPCIBusId(self, bus_id, length, device):
                self.device = device
                bus_id.value = b"0000:B3:00.0"
                return 0

        fake = FakeCuda()

        def logged(function, *args):
            result = function(*args)
            self.assertEqual(result, 0)
            return result

        with mock.patch.dict(os.environ, {"NV_CAPTURE_PCI_BUS_ID": "0000:b3:00.0"}):
            device = mod._select_device(fake, logged)
        self.assertEqual(fake.requested, "0000:b3:00.0")
        self.assertEqual(fake.device, 7)
        self.assertEqual(device.value, 7)


if __name__ == "__main__":
    unittest.main()
