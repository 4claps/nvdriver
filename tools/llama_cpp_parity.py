#!/usr/bin/env python3
"""Real-world llama.cpp GGUF inference parity runner.

Runs unmodified target/llama.cpp/build/bin/llama-completion on real
SmolLM2-135M-Instruct-Q4_K_M.gguf with deterministic greedy decoding
(--temp 0 --seed 42 -ngl 99 -n 64 --no-display-prompt) and emits JSON with
exact output text and SHA-256 digest for stock vs nvidia_rs.ko parity.
CUDA is the default. For Vulkan, select a Vulkan build with LLAMA_COMPLETION
and set LLAMA_VULKAN_DEVICE using llama-completion --list-devices.
Verify that the selected name refers to the same physical GPU in both runs.
"""
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys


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
    bin_path = _pick_path("LLAMA_COMPLETION", "target/llama.cpp/build/bin/llama-completion")
    model_path = _pick_path("LLAMA_MODEL", "target/models/smollm2-135m-instruct-q4_k_m.gguf")
    cuda_lib = os.environ.get("CUDA_LIB_DIR", "/usr/local/cuda-12.9/lib64")
    ld_parts = [str(bin_path.parent)]
    if cuda_lib:
        ld_parts.append(cuda_lib)
    return bin_path, model_path, ":".join(ld_parts)


_OFFLOADED = re.compile(r"\boffloaded [1-9]\d*/\d+ layers to GPU\b")


def _has_model_buffer(log: str, device_pattern: str) -> bool:
    sizes = re.findall(rf"\b{device_pattern} model buffer size\s*=\s*(\d+(?:\.\d+)?) MiB\b", log)
    return any(float(size) > 0 for size in sizes)


def _has_model_offload(log: str, device_pattern: str) -> bool:
    return _OFFLOADED.search(log) is not None and _has_model_buffer(log, device_pattern)


def has_cuda_model_offload(log: str) -> bool:
    return _has_model_offload(log, r"CUDA\d+")


def _cuda_diagnostics(log: str) -> list[str]:
    lines = [
        ln.strip()
        for ln in log.splitlines()
        if re.search(r"\bCUDA\d+\b", ln)
        or any(k in ln for k in ("Tesla V100", "ggml_cuda_init", "offloaded", "graphs reused"))
    ]
    if len(lines) <= 10:
        return lines
    # Verbose layer placement can fill the report before the offload evidence.
    layers = next((ln for ln in lines if _OFFLOADED.search(ln)), None)
    buffer = next((ln for ln in lines if _has_model_buffer(ln, r"CUDA\d+")), None)
    evidence = [ln for ln in (layers, buffer) if ln is not None]
    return list(dict.fromkeys(evidence + lines))[:10]


def main() -> int:
    vulkan_device = os.environ.get("LLAMA_VULKAN_DEVICE")
    if vulkan_device is not None and not re.fullmatch(r"Vulkan[0-9]+", vulkan_device):
        print(json.dumps({
            "passed": False,
            "error": "LLAMA_VULKAN_DEVICE must be a Vulkan device name, e.g. Vulkan0",
        }))
        return 1
    bin_path, model_path, ld = resolve_llama_paths()
    if not bin_path.is_file():
        print(json.dumps({"passed": False, "error": f"llama-completion binary not found: {bin_path}"}))
        return 1
    if not model_path.is_file():
        print(json.dumps({"passed": False, "error": f"GGUF model not found: {model_path}"}))
        return 1
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    prompt = "Explain why GPUs accelerate matrix multiplication in two sentences:"
    cmd = [
        str(bin_path),
        "-m", str(model_path),
        "-p", prompt,
        "-n", "64",
        "-ngl", "99",
        "--temp", "0",
        "--seed", "42",
        "-no-cnv",
        "--no-display-prompt",
        "--simple-io",
        # Both backends need loader diagnostics hidden at default verbosity.
        "--verbose",
    ]
    if vulkan_device is not None:
        cmd.extend(["--device", vulkan_device])
    try:
        proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired as exc:
        print(json.dumps({"passed": False, "error": f"llama-completion timed out after {exc.timeout}s"}))
        return 1
    out_text = proc.stdout.strip()
    digest = hashlib.sha256(out_text.encode("utf-8")).hexdigest()[:16]
    if vulkan_device is None:
        offloaded = has_cuda_model_offload(proc.stderr)
    else:
        offloaded = _has_model_offload(proc.stderr, re.escape(vulkan_device))
    passed = proc.returncode == 0 and len(out_text) > 20 and offloaded
    result = {
        "passed": passed,
        "rc": proc.returncode,
        "model": model_path.name,
        "output_len": len(out_text),
        "output_digest": digest,
        "output_text": out_text,
    }
    if vulkan_device is None:
        result["cuda_devices"] = _cuda_diagnostics(proc.stderr)
    else:
        result["vulkan_device"] = vulkan_device
        result["vulkan_log"] = [
            ln.strip() for ln in proc.stderr.splitlines()
            if re.search(rf"\b{re.escape(vulkan_device)}\b", ln)
        ][:10]
    if not passed:
        result["stderr_tail"] = proc.stderr[-1000:]
    print(json.dumps(result))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
