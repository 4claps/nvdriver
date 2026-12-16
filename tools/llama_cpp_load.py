#!/usr/bin/env python3
"""Plan and time local GGUF loading and inference with llama.cpp."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024**2
SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
SCALARS = {
    kind: struct.Struct("<" + fmt)
    for kind, fmt in enumerate(("B", "b", "H", "h", "I", "i", "f", "?", "", "", "Q", "q", "d"))
    if fmt
}
MOE_SUFFIXES = (".expert_count", ".expert_used_count", ".block_count")
CUDA_WEIGHTS = re.compile(r"\b(CUDA\d+)\s+model buffer size\s*=\s*([0-9.]+)\s*MiB")
LOAD_MS = re.compile(r"\bload time\s*=\s*([0-9.]+)\s*ms")
TOKEN_RATE = re.compile(
    r"(?m)^[^\r\n:]+:\s*(prompt eval|eval) time\s*=[^\r\n]*?/\s*(\d+)\s+(?:tokens|runs)"
    r"[^\r\n]*?,\s*([+-]?(?:[0-9]+(?:\.[0-9]+)?|(?i:inf(?:inity)?|nan)))"
    r"\s*tokens per second\)"
)


class Metadata:
    """Read a GGUF v3 metadata table without mapping or reading tensor data."""

    def __init__(self, stream, size):
        self.stream = stream
        self.size = size
        self.offset = 0

    def remaining(self):
        return self.size - self.offset

    def read(self, size):
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF metadata")
        self.offset += size
        return data

    def skip(self, size):
        if size <= 256:
            # The tokenizer often has hundreds of thousands of short strings.
            # Consume those bytes from the buffer, without a seek per token.
            self.read(size)
        else:
            if size > self.remaining():
                raise ValueError("truncated GGUF metadata")
            self.offset += size
            self.stream.seek(self.offset)

    def number(self, layout):
        return layout.unpack(self.read(layout.size))[0]

    def value(self, kind, keep=False, depth=0):
        if kind in SCALARS:
            layout = SCALARS[kind]
            return self.number(layout) if keep else self.skip(layout.size)
        if kind == 8:
            length = self.number(U64)
            if keep:
                if length > 65535:
                    raise ValueError("GGUF architecture name exceeds metadata limit")
                return self.read(length).decode("ascii")
            self.skip(length)
        elif kind == 9 and not keep and depth < 16:
            element = self.number(U32)
            count = self.number(U64)
            if element in SCALARS:
                self.skip(count * SCALARS[element].size)
            elif element == 8 and count <= self.remaining() // U64.size:
                for _ in range(count):
                    self.skip(self.number(U64))
            elif element == 9 and count <= self.remaining() // (U32.size + U64.size):
                for _ in range(count):
                    self.value(element, depth=depth + 1)
            else:
                raise ValueError("invalid GGUF metadata array")
        else:
            raise ValueError("unsupported GGUF metadata value")
        return None


def read_header(path, *, allow_empty_tensors=False):
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("expected a regular GGUF file")
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb", buffering=128 * 1024) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("expected a regular GGUF file")
            size = info.st_size
            reader = Metadata(stream, size)
            if reader.read(4) != b"GGUF" or reader.number(U32) != 3:
                raise ValueError("expected a little-endian GGUF v3 file")
            tensors, count = reader.number(U64), reader.number(U64)
            if (not tensors and not allow_empty_tensors) or count > reader.remaining() // 12:
                raise ValueError("invalid GGUF header counts")
            values = {}
            for _ in range(count):
                length = reader.number(U64)
                if not 0 < length <= 65535:
                    raise ValueError("invalid GGUF metadata key length")
                key = reader.read(length).decode("ascii")
                kind = reader.number(U32)
                keep = key in ("general.architecture", "split.no", "split.count", "split.tensors.count") or key.endswith(MOE_SUFFIXES)
                value = reader.value(kind, keep)
                if keep:
                    if key in values:
                        raise ValueError(f"duplicate GGUF metadata key {key}")
                    values[key] = value
            if reader.remaining() < tensors * 24:
                raise ValueError("truncated GGUF tensor directory")
            return info, values, tensors
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def file_identity(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def model_shards(path):
    model = path.absolute()
    if model.suffix != ".gguf":
        raise ValueError("expected a local .gguf file")
    match = SHARD.fullmatch(model.name)
    if match:
        stem, index, total = match.groups()
        total = int(total)
        if not 1 <= int(index) <= total <= 65535:
            raise ValueError("invalid GGUF shard filename")
        shards = [model.with_name(f"{stem}-{part:05d}-of-{total:05d}.gguf") for part in range(1, total + 1)]
    else:
        shards = [model]
    return shards


def identity_digest(identities):
    return hashlib.sha256(json.dumps(identities).encode()).hexdigest()


def inspect_model(path):
    shards = model_shards(path)
    # llama.cpp can put only metadata in the first file of a multipart model.
    first, primary, tensor_count = read_header(shards[0], allow_empty_tensors=len(shards) > 1)
    weight_bytes = first.st_size
    identities = [file_identity(first)]
    architecture = primary.get("general.architecture")
    if not isinstance(architecture, str) or not architecture:
        raise ValueError("GGUF header is missing general.architecture")
    experts = primary.get(f"{architecture}.expert_count")
    active = primary.get(f"{architecture}.expert_used_count")
    blocks = primary.get(f"{architecture}.block_count")
    if experts is not None or active is not None:
        if (type(experts) is not int or type(active) is not int
                or not ((experts, active) == (0, 0) or 0 < active <= experts)):
            raise ValueError("GGUF header has invalid MoE expert counts")
    expected_counts = (len(shards),) if SHARD.fullmatch(shards[0].name) else (0, 1)
    if primary.get("split.no", 0) != 0 or primary.get("split.count", 1) not in expected_counts:
        raise ValueError("GGUF split metadata does not match the first shard")
    for index, shard in enumerate(shards[1:], 1):
        info, values, shard_tensors = read_header(shard)
        if values.get("split.no") != index or values.get("split.count") != len(shards):
            raise ValueError(f"{shard}: split metadata does not match the shard filename")
        if values.get("general.architecture", architecture) != architecture:
            raise ValueError(f"{shard}: architecture differs from the first shard")
        tensor_count += shard_tensors
        weight_bytes += info.st_size
        identities.append(file_identity(info))
    if len(shards) > 1:
        declared = primary.get("split.tensors.count")
        if type(declared) is not int or declared != tensor_count:
            raise ValueError(f"GGUF split.tensors.count is {declared!r}, but the shard headers contain {tensor_count} tensors")
    return {
        "model": str(shards[0]), "shards": len(shards), "model_bytes": weight_bytes,
        "architecture": architecture, "expert_count": experts, "active_experts": active,
        "blocks": blocks if type(blocks) is int and blocks > 0 else None,
        "model_identity": identity_digest(identities),
    }


def positive(value):
    size = int(value)
    if size <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return size


def gpu_memory(value):
    return tuple(positive(part) for part in value.split(","))


def plan(args, model):
    budgets = tuple(free - args.reserve_mib for free in args.gpu_mib)
    if min(budgets) <= 0:
        raise ValueError("GPU reserve must be smaller than each listed free-memory amount")
    outside_budget = max(0, model["model_bytes"] - sum(budgets) * MIB)
    is_moe = (model["expert_count"] or 0) > 0
    cpu_experts = args.cpu_experts
    auto_fit = args.gpu_layers is None and outside_budget > 0 and cpu_experts in ("auto", "0")
    if cpu_experts == "auto":
        cpu_experts = "0" if auto_fit or not is_moe or not outside_budget else "all"
    if cpu_experts != "0" and not is_moe:
        raise ValueError("CPU expert placement requires a MoE model")
    if cpu_experts not in ("all", "0"):
        layers = positive(cpu_experts)
        if model["blocks"] is not None and layers > model["blocks"]:
            raise ValueError("--cpu-experts exceeds the model block count")
        cpu_experts = str(layers)
    if args.tokens is not None and (args.prompt_file is None or args.tokens >= args.context):
        raise ValueError("--tokens requires a prompt file and must be smaller than the context")
    if args.prompt_cache_dir and args.prompt_file is None:
        raise ValueError("--prompt-cache-dir requires --prompt-file")
    if args.prompt_file and not args.prompt_file.is_file():
        raise ValueError("--prompt-file must be a readable local file")
    if args.batch_size and args.ubatch_size and args.ubatch_size > args.batch_size:
        raise ValueError("--ubatch-size cannot exceed --batch-size")
    tokens = (args.tokens or min(64, args.context - 1)) if args.prompt_file else 0
    if args.prompt_file and not tokens:
        raise ValueError("inference requires a context of at least two tokens")
    cmd = [str(args.binary.absolute()), "-m", model["model"], "-c", str(args.context),
           "-n", str(tokens), "-no-cnv", "--no-warmup", "--perf"]
    switches = ["--no-warmup", "--perf"]
    if args.prompt_file:
        cmd += ["--file", str(args.prompt_file.absolute()), "--no-display-prompt", "--temp", "0"]
    else:
        # Some tokenizers do not supply BOS for an empty prompt.
        cmd += ["-p", ".", "--no-display-prompt"]
    if args.prompt_cache_dir:
        switches.extend(("--prompt-cache", "--prompt-cache-ro"))
    for flag, value in (("--threads", args.threads), ("--threads-batch", args.threads_batch),
                        ("--batch-size", args.batch_size), ("--ubatch-size", args.ubatch_size),
                        ("--flash-attn", args.flash_attn)):
        if value is not None:
            cmd += [flag, str(value)]
            switches.append(flag)
    if auto_fit:
        cmd += ["--fit", "on", "--fit-target", str(args.reserve_mib)]
        switches.extend(("--fit", "--fit-target"))
    else:
        cmd += ["-ngl", str(args.gpu_layers or 999)]
    if len(budgets) > 1:
        cmd += ["-sm", "layer"]
        if not auto_fit:
            cmd += ["-ts", ",".join(map(str, budgets))]
    if cpu_experts == "all":
        cmd += ["--cpu-moe"]
        switches.append("--cpu-moe")
    elif cpu_experts != "0":
        cmd += ["--n-cpu-moe", cpu_experts]
        switches.append("--n-cpu-moe")
    if cpu_experts != "0":
        cmd += ["--fit", "off"]
        switches.append("--fit")
    if args.load_mode != "default":
        cmd += ["--load-mode", args.load_mode]
        switches.append("--load-mode")

    return {
        **model, "gpu_weight_budget_mib": budgets, "outside_gpu_budget_bytes": outside_budget,
        "cpu_experts": "auto" if auto_fit and is_moe and args.cpu_experts == "auto" else cpu_experts,
        "load_mode": args.load_mode, "generation_limit": tokens,
        "prompt_cache_dir": str(args.prompt_cache_dir.absolute()) if args.prompt_cache_dir else None,
        "command": cmd,
    }, switches


def run_profile(cmd, timeout, options, generate):
    started = time.monotonic()
    result = subprocess.run(cmd, timeout=timeout, **options)
    elapsed = round((time.monotonic() - started) * 1000, 2)
    cuda = {device: float(mib) for device, mib in CUDA_WEIGHTS.findall(result.stderr) if float(mib) > 0}
    load = LOAD_MS.search(result.stderr)
    errors = []
    if result.returncode != 0:
        errors.append("runtime returned a nonzero exit status")
    if not cuda:
        errors.append("runtime reported no CUDA model buffers")
    report = {
        "returncode": result.returncode, "elapsed_ms": elapsed,
        "runtime_load_ms": float(load[1]) if load else None, "cuda_model_mib": cuda,
    }
    if generate:
        rates = {}
        for stage, count, rate in TOKEN_RATE.findall(result.stderr):
            tokens_per_second = float(rate)
            if math.isfinite(tokens_per_second):
                rates[stage] = {"count": int(count), "tokens_per_second": tokens_per_second}
            else:
                # llama.cpp can print a clamped count for a fully cached prompt.
                rates[stage] = {"count": None, "reported_count": int(count), "tokens_per_second": None}
        output = result.stdout.strip()
        measured = any(stage["count"] and stage["tokens_per_second"] > 0 for stage in rates.values())
        if not output and not measured:
            errors.append("runtime reported no inference output or measured token evaluation")
        report.update(prompt_eval=rates.get("prompt eval"), decode_eval=rates.get("eval"), output_text=output)
    report.update(passed=not errors, errors=errors, stderr_tail=result.stderr[-2000:] if errors else None)
    return report


def prompt_cache_path(directory, command, model_identity, prompt_file, env):
    # The cache stores runtime state. A new checkpoint, binary, prompt, or
    # execution configuration must not reuse the earlier state.
    library_path = env.get("LD_LIBRARY_PATH", "")
    libraries = []
    for directory_name in library_path.split(os.pathsep):
        for library in sorted(Path(directory_name or ".").glob("*.so*")):
            try:
                info = library.stat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                libraries.append((str(library.absolute()), file_identity(info)))
    digest = hashlib.sha256(json.dumps([
        model_identity, file_identity(Path(command[0]).stat()), command, env.get("CUDA_VISIBLE_DEVICES"),
        library_path, libraries,
    ]).encode())
    with prompt_file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(128 * 1024), b""):
            digest.update(chunk)
    return directory / f"{digest.hexdigest()}.cache"


def verify_checkpoint(plan):
    try:
        identities = [file_identity(shard.stat()) for shard in model_shards(Path(plan["model"]))]
    except OSError as error:
        raise ValueError(f"GGUF checkpoint changed after inspection: {error}") from error
    if identity_digest(identities) != plan["model_identity"]:
        raise ValueError("GGUF checkpoint changed after inspection")


@contextmanager
def open_cache_directory(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("prompt cache directory must be owned by the caller with no other writers")
        # Pin the directory for cache selection, the child process, and publication.
        yield Path(f"/proc/self/fd/{fd}"), fd
    finally:
        os.close(fd)


def cache_file_exists(path, *, staged=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or (not staged and (info.st_mode & 0o022 or not info.st_size))):
        raise ValueError("prompt cache file must be nonempty, regular, and owned by the caller")
    return info.st_size > 0


def profile(plan, switches, args):
    cmd = plan["command"]
    env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_ARG_")}
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(Path(cmd[0]).parent), env.get("LD_LIBRARY_PATH"))))
    options = dict(env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace")
    help_result = subprocess.run([cmd[0], "--help"], timeout=min(10, args.timeout), **options)
    if help_result.returncode != 0:
        raise ValueError(f"cannot inspect runtime options: {help_result.stderr[-1000:]}")
    help_text = help_result.stdout + help_result.stderr

    def advertised(switch):
        return re.search(r"(?<![\w-])" + re.escape(switch) + r"(?![\w-])", help_text)

    for switch in switches:
        if not advertised(switch):
            raise ValueError(f"selected runtime does not advertise {switch}")
    # Recent llama.cpp emits model buffer sizes at trace level. Avoid the
    # per-token debug log in measured runs, and support older runtimes.
    if advertised("--verbosity") and "--verbosity" not in cmd:
        cmd.extend(("--verbosity", "4"))

    def run(command):
        verify_checkpoint(plan)
        report = run_profile(command, args.timeout, options, bool(args.prompt_file))
        verify_checkpoint(plan)
        return report

    if args.prompt_cache_dir is None:
        return run(cmd)

    with (open_cache_directory(args.prompt_cache_dir.absolute()) as (directory, fd),
          tempfile.TemporaryDirectory(dir=directory) as staging):
        options["pass_fds"] = (fd,)
        verify_checkpoint(plan)
        snapshot = Path(staging) / "prompt.txt"
        shutil.copyfile(args.prompt_file, snapshot)
        cached_command = cmd.copy()
        cached_command[cached_command.index("--file") + 1] = str(snapshot)
        cache = prompt_cache_path(directory, cmd, plan["model_identity"], snapshot, env)

        def run_cached(cache_path, *flags):
            report = run(cached_command + ["--prompt-cache", str(cache_path), *flags])
            if cache != prompt_cache_path(directory, cmd, plan["model_identity"], args.prompt_file, env):
                raise ValueError("prompt or runtime changed during profiling")
            return report

        if cache_file_exists(cache):
            report = run_cached(cache, "--prompt-cache-ro")
            report["prompt_cache"] = "provided"
            return report
        pending = Path(staging) / "prompt.cache"
        report = run_cached(pending)
        report["prompt_cache"] = "not_written"
        if report["passed"] and cache_file_exists(pending, staged=True):
            verify_checkpoint(plan)
            pending.chmod(0o600)
            pending.replace(cache)
            report["prompt_cache"] = "created"
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gpu-mib", required=True, type=gpu_memory,
                        help="comma-separated free VRAM in MiB in visible device order")
    parser.add_argument("--reserve-mib", type=positive, default=2048, help="MiB reserved per device")
    parser.add_argument("--cpu-experts", default="auto", metavar="auto|all|N",
                        help="keep all or the first N layers of experts in host memory (0 disables)")
    parser.add_argument("--load-mode", choices=("default", "mmap", "dio"), default="default",
                        help="compare mmap with direct I/O on runtimes that support --load-mode")
    parser.add_argument("--gpu-layers", type=positive, help="set layer offload explicitly instead of auto-fit")
    parser.add_argument("--context", type=positive, default=2048)
    parser.add_argument("--prompt-file", type=Path, help="measure inference for a local text prompt")
    parser.add_argument("--tokens", type=positive, help="generation limit for a prompt run (default: up to 64)")
    parser.add_argument("--prompt-cache-dir", type=Path, help="reuse prompt state for repeated identical requests")
    parser.add_argument("--threads", type=positive)
    parser.add_argument("--threads-batch", type=positive)
    parser.add_argument("--batch-size", type=positive)
    parser.add_argument("--ubatch-size", type=positive)
    parser.add_argument("--flash-attn", choices=("auto", "on", "off"))
    parser.add_argument("--binary", type=Path, default=ROOT / "target/llama.cpp/build/bin/llama-completion")
    parser.add_argument("--run", action="store_true", help="launch the runtime after planning")
    parser.add_argument("--timeout", type=positive, default=120, help="runtime deadline in seconds")
    args = parser.parse_args(argv)
    try:
        placement, switches = plan(args, inspect_model(args.model))
    except (ValueError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    if not args.run:
        print(json.dumps(placement, indent=2))
        return 0
    try:
        result = profile(placement, switches, args)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        result = {"passed": False, "errors": [str(error)]}
    print(json.dumps({**result, "placement": placement}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
