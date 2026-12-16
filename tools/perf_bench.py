#!/usr/bin/env python3
"""Head-to-head GPU performance benchmark suite (proprietary nvidia.ko vs nvdriver/nvdriver).

Measures:
  1. HBM2 Device-to-Device bandwidth (cuMemcpyDtoD 512 MiB) & PyTorch STREAM Triad (GB/s)
  2. PCIe Pinned H2D & D2H bandwidth (256 MiB, GB/s)
  3. FP16 Tensor Core GEMM (8192^3) & FP32 GEMM (8192^3) throughput (TFLOPS)
  4. Eager small-kernel launch latency & CUDA Graph replay latency (us)
  5. Memory-bound LayerNorm+GELU block & FP16 Transformer fwd+bwd (ms/iter)
  6. llama.cpp (sm_70) LLM prompt eval (pp512) & token generation (tg128) (tok/s)

Emits one JSON object on stdout with `"passed": true` on success.
Transfer bandwidth is reported only after final destination validation outside
the timed loops; use the same script revision for comparisons.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

from cuda_transfer_bench import bench_pcie_and_d2d
from llama_cpp_parity import has_cuda_model_offload
try:
    import torch
except ImportError:  # pragma: no cover - allows offline helper imports without torch
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[1]


def _pick_path(env_var: str, rel_path: str) -> Path:
    override = os.environ.get(env_var)
    if override:
        return Path(override).resolve()
    local = REPO_ROOT / rel_path
    if local.exists():
        return local
    vm_path = Path("/repo") / rel_path
    if vm_path.exists():
        return vm_path
    return local


def resolve_llama_paths() -> tuple[Path, Path, str]:
    bin_path = _pick_path("LLAMA_BENCH", "target/llama.cpp/build/bin/llama-bench")
    model_path = _pick_path("LLAMA_MODEL", "target/models/smollm2-135m-instruct-q4_k_m.gguf")
    cuda_lib = os.environ.get("CUDA_LIB_DIR", "/usr/local/cuda-12.9/lib64")
    ld_parts = [str(bin_path.parent)]
    if cuda_lib and Path(cuda_lib).is_dir():
        ld_parts.append(cuda_lib)
    elif cuda_lib:
        ld_parts.append(cuda_lib)
    return bin_path, model_path, ":".join(ld_parts)


def cuda_event_bench(fn, warmup: int = 5, iters: int = 20) -> float:
    """Returns average GPU time per iteration in seconds using CUDA events."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise ValueError(f"invalid CUDA event interval: {elapsed_ms} ms for {iters} iterations")
    return elapsed_ms / 1000.0 / iters


def bench_pytorch() -> dict:
    import torch

    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. STREAM Triad: a = b + 2.0 * c (64M fp32 = 256 MB each -> 768 MB HBM traffic)
    n_el = 64 * 1024 * 1024
    b = torch.ones(n_el, dtype=torch.float32, device=dev)
    c = torch.full((n_el,), 2.0, dtype=torch.float32, device=dev)
    a = torch.empty_like(b)
    dt_triad = cuda_event_bench(lambda: torch.add(b, c, alpha=2.0, out=a), warmup=10, iters=50)
    triad_gbps = (3.0 * n_el * 4) / dt_triad / 1e9
    del a, b, c

    # 2. FP16 Tensor Core GEMM (8192 x 8192)
    m = 8192
    x16 = torch.randn((m, m), dtype=torch.float16, device=dev)
    y16 = torch.randn((m, m), dtype=torch.float16, device=dev)
    dt_fp16 = cuda_event_bench(lambda: torch.mm(x16, y16), warmup=10, iters=30)
    fp16_tflops = (2.0 * m * m * m) / dt_fp16 / 1e12
    del x16, y16

    # 3. FP32 GEMM (8192 x 8192)
    x32 = torch.randn((m, m), dtype=torch.float32, device=dev)
    y32 = torch.randn((m, m), dtype=torch.float32, device=dev)
    dt_fp32 = cuda_event_bench(lambda: torch.mm(x32, y32), warmup=5, iters=20)
    fp32_tflops = (2.0 * m * m * m) / dt_fp32 / 1e12
    del x32, y32

    # 4. Eager small-kernel launch latency (2000 tiny ops)
    tiny = torch.ones(1024, dtype=torch.float32, device=dev)
    for _ in range(100):
        tiny.add_(1.0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(2000):
        tiny.add_(1.0)
    torch.cuda.synchronize()
    launch_us = (time.perf_counter() - t0) / 2000.0 * 1e6

    # 5. CUDA Graph replay latency (50 ops per graph)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(50):
            tiny.add_(1.0)
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    graph_replay_us = (time.perf_counter() - t0) / 200.0 * 1e6
    del tiny, g

    # 6. Memory-bound LayerNorm + GELU + Residual ([64, 1024, 2048] fp16)
    act = torch.randn((64, 1024, 2048), dtype=torch.float16, device=dev)
    ln = torch.nn.LayerNorm(2048, device=dev, dtype=torch.float16)
    dt_memop = cuda_event_bench(lambda: act + torch.nn.functional.gelu(ln(act)), warmup=10, iters=30)
    del act, ln

    # 7. Transformer Encoder Layer fwd + bwd (batch=16, seq=512, d=1024, heads=16, fp16)
    enc = torch.nn.TransformerEncoderLayer(
        d_model=1024, nhead=16, dim_feedforward=4096, dropout=0.0,
        batch_first=True, device=dev, dtype=torch.float16,
    )
    inp = torch.randn((16, 512, 1024), dtype=torch.float16, device=dev, requires_grad=True)
    def step():
        enc.zero_grad(set_to_none=True)
        if inp.grad is not None:
            inp.grad = None
        out = enc(inp)
        out.sum().backward()
    dt_tx = cuda_event_bench(step, warmup=5, iters=20)
    del enc, inp
    torch.cuda.empty_cache()

    return {
        "stream_triad_gbps": round(triad_gbps, 2),
        "fp16_gemm_tflops": round(fp16_tflops, 2),
        "fp32_gemm_tflops": round(fp32_tflops, 2),
        "eager_launch_us": round(launch_us, 2),
        "cuda_graph_50ops_us": round(graph_replay_us, 2),
        "membound_ln_gelu_ms": round(dt_memop * 1000.0, 3),
        "transformer_fwdbwd_ms": round(dt_tx * 1000.0, 3),
    }


def parse_llama_bench(rows) -> dict:
    expected = {(512, 0): "llama_pp512_tps", (0, 128): "llama_tg128_tps"}
    results = {}
    if not isinstance(rows, list):
        raise ValueError("llama-bench results must be a JSON array")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid llama-bench result")
        prompt, generation = row.get("n_prompt"), row.get("n_gen")
        if type(prompt) is not int or type(generation) is not int:
            raise ValueError("llama-bench token counts must be integers")
        key = expected.get((prompt, generation))
        if key is None:
            continue
        rate = row.get("avg_ts")
        if key in results or type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"invalid or duplicate llama-bench result for {key}")
        results[key] = round(rate, 2)
    missing = [metric for metric in expected.values() if metric not in results]
    if missing:
        raise ValueError(f"llama-bench missing requested results: {', '.join(missing)}")
    return results


def bench_llama_cpp() -> dict:
    bin_path, model_path, ld = resolve_llama_paths()
    if not bin_path.is_file() or not model_path.is_file():
        missing = str(bin_path) if not bin_path.is_file() else str(model_path)
        if os.environ.get("LLAMA_REQUIRED", "").strip() in ("1", "true", "yes"):
            raise FileNotFoundError(f"llama.cpp benchmark asset missing: {missing}")
        return {"llama_skipped": f"missing {missing}"}
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [str(bin_path), "-m", str(model_path), "-ngl", "99", "-p", "512", "-n", "128", "-r", "3", "-o", "json", "--verbose"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={proc.returncode}: {proc.stderr[-500:]}")
    try:
        results = parse_llama_bench(json.loads(proc.stdout))
    except ValueError as err:
        raise RuntimeError(str(err)) from err
    if not has_cuda_model_offload(proc.stderr):
        raise RuntimeError("llama-bench did not report CUDA model offload")
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queued-transfers", action="store_true",
                        help="also time pinned copies queued on a private CUDA stream")
    args = parser.parse_args(argv)
    if torch is None:
        print(json.dumps({"passed": False, "error": "PyTorch is not installed"}))
        return 1
    res = {}
    try:
        if torch.cuda.device_count() < 1:
            raise RuntimeError("no CUDA GPUs detected")
        name = torch.cuda.get_device_name(0)
        _init = torch.empty(1, device="cuda:0")
        torch.cuda.synchronize()
        del _init
        res.update(device_name=name, torch_version=torch.__version__)
        res.update(bench_pcie_and_d2d(include_queued=args.queued_transfers))
        res.update(bench_pytorch())
        res.update(bench_llama_cpp())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(json.dumps({**res, "passed": False, "error": str(exc)}))
        return 1
    res["passed"] = True
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
