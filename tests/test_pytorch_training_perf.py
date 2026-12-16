"""Numerical and synchronization tests for the PyTorch update helper."""
from contextlib import ExitStack, contextmanager, redirect_stdout
from datetime import timedelta
import importlib.util
from io import StringIO
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pytorch_training_perf import train_update


class UpdateScheduling(unittest.TestCase):
    def test_accumulation_defers_forward_and_backward_and_steps_scaler_once(self):
        sync = True
        trace = []

        class Model:
            def __call__(self, inputs):
                trace.append(("forward", sync))
                return inputs

            @contextmanager
            def no_sync(self):
                nonlocal sync
                sync = False
                try:
                    yield
                finally:
                    sync = True

        class Loss:
            def __truediv__(self, elements):
                trace.append(("denominator", elements))
                return self

            def backward(self):
                trace.append(("backward", sync))

            def detach(self):
                return self

        model, optimizer, scaler = Model(), Mock(), Mock()
        scaler.scale.side_effect = lambda loss: loss
        batches = [(0, SimpleNamespace(numel=lambda size=size: size)) for size in (5, 2, 1)]
        train_update(model, optimizer, batches, lambda *_: Loss(), scaler=scaler)
        self.assertEqual(trace, [("forward", False), ("denominator", 8), ("backward", False),
                                 ("forward", False), ("denominator", 8), ("backward", False),
                                 ("forward", True), ("denominator", 8), ("backward", True)])
        optimizer.zero_grad.assert_called_once_with(set_to_none=True)
        optimizer.step.assert_not_called()
        self.assertEqual(scaler.scale.call_count, 3)
        scaler.step.assert_called_once_with(optimizer)
        scaler.update.assert_called_once_with()

    def test_empty_batch_does_not_touch_optimizer(self):
        optimizer = Mock()
        for batches in ([], [(0, SimpleNamespace(numel=lambda: 0))]):
            with self.assertRaisesRegex(ValueError, "nonempty microbatches"):
                train_update(Mock(), optimizer, batches, Mock())
        optimizer.zero_grad.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class TorchMath(unittest.TestCase):
    def test_one_update_reads_each_loader_microbatch_once(self):
        import torch

        inputs = torch.arange(1, 6, dtype=torch.float64).view(-1, 1)
        reads = []

        class Samples(torch.utils.data.TensorDataset):
            def __getitem__(self, index):
                reads.append(index)
                return super().__getitem__(index)

        for one_shot in (True, False):
            with self.subTest(one_shot=one_shot):
                reads.clear()
                loader = torch.utils.data.DataLoader(Samples(inputs, 3 * inputs), batch_size=2)
                model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
                torch.nn.init.zeros_(model.weight)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                loss_sum = torch.nn.MSELoss(reduction="sum")
                losses = train_update(model, optimizer, iter(loader) if one_shot else loader, loss_sum)
                self.assertEqual(reads, list(range(5)))
                self.assertEqual(len(losses), 3)
                # Mean squared error over five targets gives gradient -66 at weight zero.
                self.assertAlmostEqual(model.weight.item(), 6.6)

    def test_ddp_digest_covers_every_parameter(self):
        import torch
        from pytorch_nccl_cudnn_parity import ddp_parameter_digests

        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
        baseline = ddp_parameter_digests(model)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                with self.subTest(parameter=name):
                    original = parameter.clone()
                    parameter.view(-1)[-1] += 1
                    changed = ddp_parameter_digests(model)
                    self.assertNotEqual(changed["ddp_parameters_digest"], baseline["ddp_parameters_digest"])
                    self.assertEqual(changed["ddp_weight_digest"] == baseline["ddp_weight_digest"],
                                     name != "0.weight")
                    parameter.copy_(original)
        self.assertEqual(ddp_parameter_digests(model), baseline)

    def test_fp16_overflow_fails_alongside_finite_fp32_output(self):
        import torch
        from pytorch_nccl_cudnn_parity import _all_finite

        matrix = torch.full((2, 2), 1000.0)
        fp32 = matrix @ matrix
        self.assertTrue(_all_finite(fp32, matrix.half()))
        self.assertFalse(_all_finite(fp32, fp32.half()))

    def test_ddp_nonfinite_final_bias_fails_even_with_unchanged_first_weight(self):
        import torch
        from pytorch_nccl_cudnn_parity import ddp_parameter_digests

        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 4))
        baseline = ddp_parameter_digests(model)
        self.assertTrue(baseline["ddp_parameters_finite"])
        with torch.no_grad():
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(value=value):
                    model[-1].bias[-1] = value
                    report = ddp_parameter_digests(model)
                    self.assertFalse(report["ddp_parameters_finite"])
                    self.assertEqual(report["ddp_weight_digest"], baseline["ddp_weight_digest"])

    def test_two_rank_cpu_reduction_count(self):
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("PyTorch Gloo is unavailable")
        with tempfile.TemporaryDirectory() as directory, ExitStack() as workers:
            env = dict(os.environ, WORLD_SIZE="2", GLOO_SOCKET_IFNAME="lo",
                       NV_RS_TEST_FILESTORE=str(Path(directory) / "rendezvous"))
            processes = []
            for rank in range(2):
                worker = workers.enter_context(subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--ddp"],
                    env=dict(env, RANK=str(rank)), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True,
                ))
                workers.callback(worker.kill)
                processes.append(worker)
            deadline = time.monotonic() + 45
            outputs = [worker.communicate(timeout=max(0.1, deadline - time.monotonic()))[0]
                       for worker in processes]
            for worker, output in zip(processes, outputs):
                self.assertEqual(worker.returncode, 0, output)
            self.assertEqual(json.loads(outputs[0].splitlines()[-1]),
                             {"passed": True, "ranks": 2, "reductions_each": 3, "reductions_update": 1})

    def test_uneven_microbatches_match_one_full_batch_update(self):
        import torch

        torch.manual_seed(42)
        model = torch.nn.Linear(3, 2, dtype=torch.float64)
        reference = torch.nn.Linear(3, 2, dtype=torch.float64)
        reference.load_state_dict(model.state_dict())
        x = torch.randn(7, 3, dtype=torch.float64)
        y = torch.randn(7, 2, dtype=torch.float64)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        reference_opt = torch.optim.SGD(reference.parameters(), lr=0.2)
        sum_loss = lambda result, target: torch.nn.functional.mse_loss(result, target, reduction="sum")
        train_update(model, optimizer, list(zip(x.split((4, 2, 1)), y.split((4, 2, 1)))), sum_loss)
        torch.nn.functional.mse_loss(reference(x), y).backward()
        reference_opt.step()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_ignored_labels_use_the_supplied_valid_count(self):
        import torch

        torch.manual_seed(42)
        model = torch.nn.Linear(3, 2, dtype=torch.float64)
        reference = torch.nn.Linear(3, 2, dtype=torch.float64)
        reference.load_state_dict(model.state_dict())
        x = torch.randn(5, 3, dtype=torch.float64)
        target = torch.tensor([0, 1, -100, 1, -100])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.2)
        loss_sum = lambda result, labels: torch.nn.functional.cross_entropy(result, labels, reduction="sum")
        train_update(model, optimizer, list(zip(x.split(2), target.split(2))), loss_sum, loss_normalizer=3)
        torch.nn.functional.cross_entropy(reference(x), target).backward()
        reference_optimizer.step()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_tensor_digest_without_numpy_matches_raw_tensor_bytes(self):
        import hashlib
        import struct
        import torch
        from pytorch_nccl_cudnn_parity import tensor_digest

        with patch.object(torch.Tensor, "numpy", side_effect=RuntimeError("Numpy is not available")):
            for dtype, fmt in ((torch.float16, "e"), (torch.float32, "f"), (torch.int32, "i")):
                values = torch.tensor([1, 2, 3, 4], dtype=dtype)
                for tensor, expected in ((values[1:3], (2, 3)), (values[::2], (1, 3)), (values[:0], ())):
                    with self.subTest(dtype=dtype, expected=expected):
                        raw = struct.pack(f"={len(expected)}{fmt}", *expected)
                        self.assertEqual(tensor_digest(tensor), hashlib.sha256(raw).hexdigest()[:16])

    def test_nccl_parity_rejects_reduce_scatter_mismatch(self):
        import pytorch_nccl_cudnn_parity as parity

        rendezvous_paths = []
        last_row = 6.0
        results = Mock()

        def fake_spawn(_worker, args, nprocs, join):
            ranks, queue, store = args
            self.assertEqual((ranks, nprocs, join), (2, 2, True))
            self.assertTrue(Path(store).parent.is_dir())
            self.assertIs(queue, results)
            rendezvous_paths.append(store)
            digest = parity._expected_f32_digest
            common = {
                "all_reduce_digest": digest([3] * parity.ALL_REDUCE_SIZE),
                "broadcast_digest": digest(list(range(parity.BROADCAST_SIZE))),
                "all_gather_digest": digest([3] * parity.ALL_GATHER_CHUNK_SIZE
                                            + [13] * parity.ALL_GATHER_CHUNK_SIZE),
                "ddp_weight_digest": "fixture",
                "ddp_parameters_digest": "all-fixture-parameters",
                "ddp_parameters_finite": True,
            }
            results.get.side_effect = [
                dict(common, rank=0, reduce_scatter_val=3.0,
                     reduce_scatter_digest=digest([3] * parity.REDUCE_SCATTER_CHUNK_SIZE)),
                dict(common, rank=1, reduce_scatter_val=last_row,
                     reduce_scatter_digest=digest([6] * parity.REDUCE_SCATTER_CHUNK_SIZE)),
            ]

        with (
            patch.object(parity.torch.cuda, "device_count", return_value=2),
            patch.object(parity.torch.backends.cudnn, "version", return_value=None),
            patch.object(parity.torch.cuda.nccl, "version", return_value=(2, 21)),
            patch.object(parity.torch.cuda, "get_device_name", return_value="fixture"),
            patch.object(parity, "run_single_gpu_suite", return_value={
                "cuda_graph_matches_eager": True, "outputs_finite": True,
            }),
            patch.object(parity.mp, "get_context", return_value=SimpleNamespace(Queue=lambda: results)),
            patch.object(parity.mp, "spawn", side_effect=fake_spawn),
            patch.object(parity.dist, "is_available", return_value=True),
            patch.object(parity.dist, "is_nccl_available", return_value=True, create=True),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(parity.main(), 0)
            last_row = 9.0
            self.assertEqual(parity.main(), 1)
        self.assertEqual(len(set(rendezvous_paths)), 2)
        self.assertTrue(all(not Path(path).parent.exists() for path in rendezvous_paths))


def check_ddp():
    """Run under torchrun to count actual Gloo bucket reductions."""
    import torch
    import torch.distributed as dist
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

    torch.set_num_threads(1)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    path = os.environ.get("NV_RS_TEST_FILESTORE")
    kwargs = {"store": dist.FileStore(path, world_size), "rank": rank, "world_size": world_size} if path else {}
    dist.init_process_group("gloo", timeout=timedelta(seconds=30), **kwargs)
    try:
        generator = torch.Generator().manual_seed(200 + rank)
        batches = [(torch.randn(n, 3, generator=generator, dtype=torch.float64),
                    torch.randn(n, 2, generator=generator, dtype=torch.float64)) for n in (4, 2, 1)]
        weights, counts = [], []
        for sync_each in (True, False):
            torch.manual_seed(42)
            model = torch.nn.parallel.DistributedDataParallel(
                torch.nn.Linear(3, 2, dtype=torch.float64), gradient_as_bucket_view=True,
            )
            calls = []

            def count_hook(state, bucket):
                calls.append(bucket.index())
                return allreduce_hook(state, bucket)

            model.register_comm_hook(dist.group.WORLD, count_hook)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
            loss_sum = lambda result, target: torch.nn.functional.mse_loss(result, target, reduction="sum")
            for _ in range(3):
                calls.clear()
                train_update(model, optimizer, batches, loss_sum, sync_each=sync_each)
                expected = 3 if sync_each else 1
                if len(calls) != expected:
                    raise RuntimeError(f"expected {expected} DDP reductions, observed {calls}")
            # This small model fits in one reduction bucket shared by both gradients.
            grad_storage = {p.grad.untyped_storage().data_ptr() for p in model.parameters()}
            if len(grad_storage) != 1:
                raise RuntimeError("parameter gradients did not share one DDP bucket")
            weights.append(tuple(parameter.detach() for parameter in model.parameters()))
            counts.append(len(calls))
        if counts != [3, 1]:
            raise RuntimeError(f"unexpected DDP reduction counts: {counts}")
        for actual, reference in zip(*weights):
            torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
        if rank == 0:
            print(json.dumps({"passed": True, "ranks": dist.get_world_size(), "reductions_each": 3,
                              "reductions_update": 1}))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if sys.argv[1:] == ["--ddp"]:
        check_ddp()
    else:
        unittest.main()
