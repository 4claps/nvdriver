#!/usr/bin/env python3
"""Run the NCCL parity verdict with recorded rank results and no GPU."""
import contextlib
import hashlib
import importlib.util
import io
import json
import struct
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


TOOL = Path(__file__).resolve().parents[2] / "tools/pytorch_nccl_cudnn_parity.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("tool_nccl_parity", TOOL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    torch = types.ModuleType("torch")
    torch.Tensor = object
    torch.__version__ = "fixture"
    torch.version = types.SimpleNamespace(cuda="fixture")
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda: 9))
    torch.cuda = types.SimpleNamespace(
        device_count=lambda: 2,
        get_device_name=lambda index: "fixture",
        nccl=types.SimpleNamespace(version=lambda: (2, 21, 0)),
    )
    torch.distributed = types.ModuleType("torch.distributed")
    torch.distributed.is_available = lambda: True
    torch.distributed.is_nccl_available = lambda: True
    torch.multiprocessing = types.ModuleType("torch.multiprocessing")
    torch.multiprocessing.Queue = object
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.functional = types.ModuleType("torch.nn.functional")
    with mock.patch.dict(sys.modules, {
        "torch": torch,
        "torch.distributed": torch.distributed,
        "torch.multiprocessing": torch.multiprocessing,
        "torch.nn": torch.nn,
        "torch.nn.functional": torch.nn.functional,
    }):
        spec.loader.exec_module(module)
    return module


def digest(values):
    return hashlib.sha256(b"".join(struct.pack("=f", value) for value in values)).hexdigest()[:16]


class TestNcclParityPayloads(unittest.TestCase):
    def setUp(self):
        self.tool = load_tool()
        self.results = [
            {
                "rank": rank,
                "all_reduce_val": 3.0,
                "all_reduce_digest": digest([3] * 1024),
                "broadcast_digest": digest(range(256)),
                "all_gather_digest": digest([3] * 128 + [13] * 128),
                "reduce_scatter_val": float(value),
                "reduce_scatter_digest": digest([value] * 64),
                "ddp_weight_digest": "ddp-weight",
                "ddp_parameters_digest": "all-ddp-parameters",
                "ddp_parameters_finite": True,
            }
            for rank, value in enumerate((3, 6))
        ]

    def run_gate(self, expected_status, graph_matches=True, finite=True):
        output = io.StringIO()
        queue = mock.Mock()
        queue.get.side_effect = list(reversed(self.results))
        process_context = mock.Mock()
        process_context.Queue.return_value = queue
        with (
            mock.patch.object(self.tool, "run_single_gpu_suite", return_value={
                "cuda_graph_matches_eager": graph_matches, "outputs_finite": finite,
            }),
            mock.patch.object(self.tool.mp, "get_context", return_value=process_context, create=True),
            mock.patch.object(self.tool.mp, "spawn", create=True),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(self.tool.main(), expected_status)
        report = json.loads(output.getvalue())
        self.assertEqual(report["passed"], expected_status == 0)
        self.assertEqual(report["single_gpu"]["cuda_graph_matches_eager"], graph_matches)
        if graph_matches and finite:
            self.assertEqual(report["nccl"]["all_synced"], expected_status == 0)
        return report["nccl"]

    def test_nccl_is_optional_only_for_single_gpu(self):
        for count in (1, 2):
            with self.subTest(count=count):
                output = io.StringIO()
                with (
                    mock.patch.object(self.tool.torch.cuda, "device_count", return_value=count),
                    mock.patch.object(self.tool.dist, "is_nccl_available", return_value=False),
                    mock.patch.object(self.tool.torch.cuda.nccl, "version",
                                      side_effect=AttributeError("NCCL is not compiled in")) as version,
                    mock.patch.object(self.tool, "run_single_gpu_suite", return_value={
                        "cuda_graph_matches_eager": True, "outputs_finite": True,
                    }) as single,
                    contextlib.redirect_stdout(output),
                ):
                    self.assertEqual(self.tool.main(), 0 if count == 1 else 1)
                result = json.loads(output.getvalue())
                self.assertEqual(result["passed"], count == 1)
                version.assert_not_called()
                if count == 1:
                    self.assertIsNone(result["nccl_version"])
                    single.assert_called_once_with(0)
                else:
                    self.assertIn("NCCL", result["error"])
                    single.assert_not_called()

    def test_graph_mismatch_fails_even_with_synced_collectives(self):
        self.assertTrue(self.run_gate(1, graph_matches=False)["all_synced"])

    def test_nonfinite_single_gpu_output_fails_with_synced_collectives(self):
        self.assertTrue(self.run_gate(1, finite=False)["all_synced"])

    def test_rejects_matching_nonfinite_ddp_parameters(self):
        for result in self.results:
            result["ddp_parameters_finite"] = False
        self.assertFalse(self.run_gate(1)["ddp_parameters_finite"])

    def test_nonfinite_reduce_scatter_is_json_null(self):
        self.results[1]["reduce_scatter_val"] = float("nan")
        self.assertEqual(self.run_gate(1)["reduce_scatter_vals"], [3.0, None])

    def test_accepts_expected_collective_payloads(self):
        report = self.run_gate(0)
        self.assertEqual(report["reduce_scatter_vals"], [3.0, 6.0])
        self.assertEqual(report["broadcast_digest"], self.results[0]["broadcast_digest"])

    def test_rejects_unanimously_wrong_collectives(self):
        for key, wrong in (
            ("broadcast_digest", digest([0] * 256)),
            ("all_gather_digest", digest([13] * 128 + [3] * 128)),
            ("all_reduce_digest", digest([3] + [0] * 1023)),
        ):
            with self.subTest(key=key), mock.patch.dict(self.results[0], {key: wrong}):
                with mock.patch.dict(self.results[1], {key: wrong}):
                    self.run_gate(1)

    def test_rejects_reduce_scatter_corruption_after_the_first_element(self):
        self.results[0]["reduce_scatter_digest"] = digest([3] + [0] * 63)
        self.run_gate(1)

    def test_rejects_duplicate_rank(self):
        self.results[1] = self.results[0].copy()
        self.run_gate(1)

    def test_rejects_ddp_divergence_outside_first_weight(self):
        self.results[1]["ddp_parameters_digest"] = "different-final-bias"
        self.run_gate(1)

    def test_rejects_ddp_weight_disagreement(self):
        self.results[1]["ddp_weight_digest"] = "different-ddp-weight"
        self.run_gate(1)


if __name__ == "__main__":
    unittest.main()
