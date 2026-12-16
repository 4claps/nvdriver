"""Offline tests for model loading using sparse GGUF and runtime fixtures."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/llama_cpp_load.py"
MIB = 1024**2


def string(value):
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def write_gguf(path, *, size=4096, split=None, active=8, experts=352, tensors=1, total_tensors=2):
    values = [
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + string("a") + string("b")),
        ("general.architecture", 8, string("step5")),
        ("step5.block_count", 4, struct.pack("<I", 92)),
    ]
    if active is not None:
        values += [("step5.expert_count", 4, struct.pack("<I", experts)),
                   ("step5.expert_used_count", 4, struct.pack("<I", active))]
    if split:
        values.extend((key, 2, struct.pack("<H", value))
                      for key, value in zip(("split.no", "split.count"), split))
        if total_tensors is not None:
            values.append(("split.tensors.count", 5, struct.pack("<i", total_tensors)))
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sIQQ", b"GGUF", 3, tensors, len(values)))
        for key, kind, value in values:
            stream.write(string(key) + struct.pack("<I", kind) + value)
        if tensors:
            name = f"fixture.{split[0]}.weight" if split else "fixture.weight"
            stream.write(string(name) + struct.pack("<IQIQ", 1, 1, 0, 0))
            stream.write(b"\0" * (-stream.tell() % 32) + struct.pack("<f", 1.0))
        stream.truncate(size)


class ModelLoadTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.model = self.root / "model.gguf"
        write_gguf(self.model)
        self.binary = self.root / "llama-completion"

    def invoke(self, *args, model=None, gpu="8,12", env=None):
        return subprocess.run([sys.executable, str(TOOL), str(model or self.model), "--gpu-mib", gpu,
                               "--reserve-mib", "2", "--binary", str(self.binary), *args],
                              capture_output=True, text=True, timeout=10, env=env)

    def mock_runtime(self, help_flags="--fit --fit-target --cpu-moe --n-cpu-moe --load-mode --prompt-cache --prompt-cache-ro "
                                      "--threads --threads-batch --batch-size --ubatch-size --flash-attn", cuda=True, needs_trace=False):
        memory = "CUDA0" if cuda else "CUDA_Host"
        self.binary.write_text(f"""#!/usr/bin/env python3
import os, sys
from pathlib import Path
if '--help' in sys.argv:
    print('--no-warmup --perf ' + {help_flags!r}, os.getenv('FIXTURE_EXTRA_HELP', ''))
    if 'FIXTURE_CHANGE_DURING_HELP' in os.environ:
        Path(os.environ['FIXTURE_CHANGE_DURING_HELP']).write_bytes(b'changed model')
    sys.exit(0)
if 'LLAMA_ARG_HF_REPO' in os.environ or '--no-warmup' not in sys.argv:
    raise SystemExit('unexpected runtime options')
if '--file' in sys.argv:
    if int(sys.argv[sys.argv.index('-n') + 1]) <= 0:
        raise SystemExit('expected a positive generation limit')
    if 'FIXTURE_REPLACE_PROMPT' in os.environ:
        prompt = Path(os.environ['FIXTURE_REPLACE_PROMPT'])
        saved = prompt.with_name('saved-prompt.txt')
        prompt.replace(saved)
        try:
            prompt.write_bytes(b'different prompt')
            runtime_prompt = Path(sys.argv[sys.argv.index('--file') + 1])
            if runtime_prompt.read_bytes() != saved.read_bytes():
                raise SystemExit('runtime did not read the cached prompt snapshot')
        finally:
            saved.replace(prompt)
    print('synthetic output')
    if '--prompt-cache-ro' in sys.argv:
        print('llama_perf_context_print: prompt eval time = 0 ms / 1 tokens (0 ms per token, inf tokens per second)', file=sys.stderr)
        print('llama_perf_context_print:        eval time = 0 ms / 2 runs (0 ms per token, nan tokens per second)', file=sys.stderr)
    else:
        print('llama_perf_context_print: prompt eval time = 5 ms / 3 tokens (1.67 ms per token, 600.00 tokens per second)', file=sys.stderr)
        print('llama_perf_context_print:        eval time = 10 ms / 2 runs (5 ms per token, 200.00 tokens per second)', file=sys.stderr)
else:
    if sys.argv[sys.argv.index('-n') + 1] != '0' or not sys.argv[sys.argv.index('-p') + 1].strip():
        raise SystemExit('load-only runs need a prompt and an exact zero generation limit')
if '--prompt-cache' in sys.argv:
    path = Path(sys.argv[sys.argv.index('--prompt-cache') + 1])
    if '--prompt-cache-ro' in sys.argv:
        if path.read_bytes() != b'fixture prompt state':
            raise SystemExit('unexpected cached prompt state')
    else:
        path.write_bytes(b'fixture prompt state')
    if 'FIXTURE_EXIT_FAILURE' in os.environ:
        sys.exit(1)
if 'FIXTURE_CHANGE_DURING_RUN' in os.environ:
    Path(os.environ['FIXTURE_CHANGE_DURING_RUN']).write_bytes(b'changed model')
if not {needs_trace} or ('--verbosity' in sys.argv and sys.argv[sys.argv.index('--verbosity') + 1] == '4'):
    print('load_tensors: {memory} model buffer size = 12.50 MiB', file=sys.stderr)
print('llama_perf_context_print: load time = 42.50 ms', file=sys.stderr)
""")
        self.binary.chmod(0o700)

    def test_prints_a_plan_without_launching_runtime(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["gpu_weight_budget_mib"], [6, 10])
        self.assertEqual(plan["cpu_experts"], "0")
        self.assertEqual((plan["expert_count"], plan["active_experts"]), (352, 8))
        self.assertIn("6,10", plan["command"])

    def test_metadata_only_first_shard_requires_a_weight_shard(self):
        first = self.root / "model-00001-of-00002.gguf"
        second = self.root / "model-00002-of-00002.gguf"
        write_gguf(first, split=(0, 2), tensors=0, total_tensors=1)
        write_gguf(second, split=(1, 2), total_tensors=1)
        planned = self.invoke(model=second)
        self.assertEqual(planned.returncode, 0, planned.stderr)
        self.assertEqual(json.loads(planned.stdout)["model"], str(first))
        write_gguf(second, split=(1, 2), tensors=0, total_tensors=1)
        self.assertNotEqual(self.invoke(model=first).returncode, 0)
        write_gguf(self.model, tensors=0)
        self.assertNotEqual(self.invoke().returncode, 0)

    def test_dense_models_are_supported_without_cpu_expert_flags(self):
        write_gguf(self.model, size=18 * MIB, active=0, experts=0)
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["expert_count"], 0)
        self.assertIn("--fit", plan["command"])
        self.assertNotIn("--cpu-moe", plan["command"])
        explicit = json.loads(self.invoke("--gpu-layers", "20").stdout)["command"]
        self.assertEqual(explicit[explicit.index("-ngl") + 1], "20")
        self.assertNotIn("--fit", explicit)
        self.assertIn("requires a MoE model", self.invoke("--cpu-experts", "all").stderr)
        write_gguf(self.model, active=0)
        self.assertIn("invalid MoE expert counts", self.invoke().stderr)

    def test_split_tensor_total_matches_all_shard_headers(self):
        first = self.root / "model-00001-of-00002.gguf"
        second = self.root / "model-00002-of-00002.gguf"
        write_gguf(second, split=(1, 2))
        for total in (None, 0, 1, 3):
            with self.subTest(total=total):
                write_gguf(first, split=(0, 2), total_tensors=total)
                result = self.invoke(model=second)
                self.assertEqual(result.returncode, 2)
                self.assertIn("split.tensors.count", result.stderr)
        write_gguf(first, split=(0, 2), total_tensors=2)
        self.assertEqual(self.invoke(model=second).returncode, 0)

    def test_sums_shards_and_separates_fit_from_explicit_placement(self):
        part1 = self.root / "model-00001-of-00002.gguf"
        part2 = self.root / "model-00002-of-00002.gguf"
        write_gguf(part1, size=9 * MIB, split=(0, 2))
        write_gguf(part2, size=9 * MIB, split=(1, 2))
        result = self.invoke(model=part2)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["model"], str(part1))
        self.assertEqual(plan["model_bytes"], 18 * MIB)
        self.assertEqual(plan["outside_gpu_budget_bytes"], 2 * MIB)
        fitted = plan["command"]
        self.assertIn("--fit", fitted)
        self.assertEqual(fitted[fitted.index("--fit") + 1], "on")
        self.assertIn("-sm", fitted)
        self.assertNotIn("-ts", fitted)
        self.assertNotIn("--cpu-moe", fitted)
        for settings, flag in ((("--cpu-experts", "all"), "--cpu-moe"),
                               (("--cpu-experts", "8"), "--n-cpu-moe"),
                               (("--gpu-layers", "20"), "--cpu-moe")):
            with self.subTest(settings=settings):
                command = json.loads(self.invoke(*settings, model=part2).stdout)["command"]
                self.assertIn(flag, command)
                self.assertIn("-ts", command)
                self.assertEqual(command[command.index("--fit") + 1], "off")
        part2.unlink()
        self.assertIn("model-00002-of-00002.gguf", self.invoke(model=part1).stderr)

    def test_rejects_wrong_shard_number_and_invalid_metadata(self):
        part1 = self.root / "test-00001-of-00002.gguf"
        part2 = self.root / "test-00002-of-00002.gguf"
        write_gguf(part1, split=(0, 2))
        write_gguf(part2, split=(0, 2))
        self.assertIn("split metadata does not match", self.invoke(model=part1).stderr)
        write_gguf(self.model, active=353)
        self.assertIn("invalid MoE expert counts", self.invoke().stderr)
        self.model.write_bytes(b"GGUF")
        self.assertIn("truncated GGUF", self.invoke().stderr)

    def test_profiles_load_with_cpu_expert_layers_and_optional_direct_io(self):
        self.mock_runtime()
        result = self.invoke("--run", "--cpu-experts", "8", "--load-mode", "dio",
                             env=dict(os.environ, LLAMA_ARG_HF_REPO="unused"))
        self.assertEqual(result.returncode, 0, result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["cuda_model_mib"], {"CUDA0": 12.5})
        self.assertEqual(data["runtime_load_ms"], 42.5)
        self.assertIn("--n-cpu-moe", data["placement"]["command"])

    def test_runtime_hides_model_buffers_at_default_verbosity(self):
        self.mock_runtime(help_flags="--fit --n-cpu-moe --verbosity N --verbose", needs_trace=True)
        result = self.invoke("--run", "--cpu-experts", "8")
        self.assertEqual(result.returncode, 0, result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["cuda_model_mib"], {"CUDA0": 12.5})
        self.assertNotIn("--verbose", data["placement"]["command"])

    def test_runtime_without_verbosity_option_keeps_original_command(self):
        self.mock_runtime(help_flags="--fit --n-cpu-moe --verbose-prompt")
        result = self.invoke("--run", "--cpu-experts", "8")
        self.assertEqual(result.returncode, 0, result.stdout)
        command = json.loads(result.stdout)["placement"]["command"]
        self.assertNotIn("--verbosity", command)
        self.assertNotIn("--verbose", command)

    def test_runtime_must_support_requested_options_and_use_cuda(self):
        self.mock_runtime(help_flags="--cpu-moe", cuda=False)
        result = self.invoke("--run", "--cpu-experts", "8")
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not advertise --n-cpu-moe", result.stdout)
        result = self.invoke("--run")
        self.assertEqual(result.returncode, 1)
        self.assertIn("no CUDA model buffers", result.stdout)

    def test_load_only_response_cannot_pass_a_requested_inference_run(self):
        # This runtime advertises the requested flags but performs only model loading.
        self.binary.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
if '--help' in sys.argv:
    print('--no-warmup --perf --prompt-cache --prompt-cache-ro')
    sys.exit(0)
print('load_tensors: CUDA0 model buffer size = 8.00 MiB', file=sys.stderr)
if '--prompt-cache' in sys.argv:
    Path(sys.argv[sys.argv.index('--prompt-cache') + 1]).write_bytes(b'partial')
if os.environ.get('FIXTURE_EOS'):
    print('llama_perf_context_print: prompt eval time = 2 ms / 1 tokens (2 ms per token, 500.0 tokens per second)', file=sys.stderr)
""")
        self.binary.chmod(0o755)
        prompt = self.root / "prompt.txt"
        prompt.write_text("Test")
        cache = self.root / "prompt-cache"
        args = ("--run", "--prompt-file", str(prompt), "--prompt-cache-dir", str(cache))
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("inference", " ".join(json.loads(result.stdout)["errors"]))
        self.assertEqual(list(cache.glob("*.cache")), [])
        self.assertEqual(self.invoke("--run").returncode, 0)
        self.assertEqual(self.invoke(*args, env={"FIXTURE_EOS": "1"}).returncode, 0)

    def test_profiles_inference_and_reuses_only_matching_prompt_cache(self):
        self.mock_runtime()
        prompt = self.root / "prompt.txt"
        prompt.write_text("one prompt")
        cache = self.root / "cache"
        arguments = ("--run", "--prompt-file", str(prompt), "--tokens", "8", "--threads", "4",
                     "--threads-batch", "8", "--batch-size", "256", "--ubatch-size", "128",
                     "--flash-attn", "auto", "--prompt-cache-dir", str(cache))
        first = json.loads(self.invoke(*arguments).stdout)
        self.assertTrue(first["passed"], first)
        self.assertEqual(first["prompt_cache"], "created")
        self.assertEqual(first["prompt_eval"], {"count": 3, "tokens_per_second": 600.0})
        self.assertEqual(first["decode_eval"], {"count": 2, "tokens_per_second": 200.0})
        cmd = first["placement"]["command"]
        self.assertEqual(cmd[cmd.index("--threads-batch") + 1], "8")
        self.assertEqual(cmd[cmd.index("--ubatch-size") + 1], "128")
        self.assertEqual(first["output_text"], "synthetic output")
        second = json.loads(self.invoke(*arguments).stdout)
        self.assertTrue(second["passed"], second)
        self.assertEqual(second["prompt_cache"], "provided")
        self.assertEqual(second["prompt_eval"], {"count": None, "reported_count": 1, "tokens_per_second": None})
        self.assertEqual(second["decode_eval"], {"count": None, "reported_count": 2, "tokens_per_second": None})
        prompt.write_text("two prompt")
        third = json.loads(self.invoke(*arguments).stdout)
        self.assertTrue(third["passed"], third)
        self.assertEqual(third["prompt_cache"], "created")
        self.assertEqual(len(list(cache.glob("*.cache"))), 2)

    def test_prompt_cache_tracks_runtime_verbosity_support(self):
        self.mock_runtime()
        prompt = self.root / "prompt.txt"
        prompt.write_text("one prompt")
        args = ("--run", "--prompt-file", str(prompt), "--prompt-cache-dir", str(self.root / "cache"))
        # Keep the binary identity fixed while changing its advertised options.
        for flag, expected in (("--verbosity-thold", "created"), ("--verbosity", "created"),
                               ("--verbosity", "provided"), ("--verbosity-thold", "provided")):
            with self.subTest(flag=flag, expected=expected):
                result = self.invoke(*args, env=dict(os.environ, FIXTURE_EXTRA_HELP=flag))
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertEqual(json.loads(result.stdout)["prompt_cache"], expected)

    def test_prompt_cache_invalidates_when_a_runtime_library_changes(self):
        self.mock_runtime()
        library = self.root / "libggml-fixture.so"
        library.write_bytes(b"first runtime build")
        prompt = self.root / "prompt.txt"
        prompt.write_text("one prompt")
        cache = self.root / "cache"
        args = ("--run", "--prompt-file", str(prompt), "--prompt-cache-dir", str(cache))
        self.assertEqual(json.loads(self.invoke(*args).stdout)["prompt_cache"], "created")
        self.assertEqual(json.loads(self.invoke(*args).stdout)["prompt_cache"], "provided")
        library.write_bytes(b"updated runtime build")
        self.assertEqual(json.loads(self.invoke(*args).stdout)["prompt_cache"], "created")
        result = self.invoke(*args, env=dict(os.environ, FIXTURE_CHANGE_DURING_RUN=str(library)))
        self.assertEqual(result.returncode, 1)
        self.assertIn("prompt or runtime changed during profiling", result.stdout)

    def test_prompt_cache_uses_the_bytes_passed_to_the_runtime(self):
        self.mock_runtime()
        prompt = self.root / "prompt.txt"
        prompt.write_text("one prompt")
        cache = self.root / "cache"
        args = ("--run", "--prompt-file", str(prompt), "--prompt-cache-dir", str(cache))
        env = dict(os.environ, FIXTURE_REPLACE_PROMPT=str(prompt))
        self.assertEqual(json.loads(self.invoke(*args, env=env).stdout)["prompt_cache"], "created")
        self.assertEqual(json.loads(self.invoke(*args, env=env).stdout)["prompt_cache"], "provided")

    def test_changed_checkpoint_cannot_read_or_publish_prompt_state(self):
        self.mock_runtime()
        prompt = self.root / "prompt.txt"
        prompt.write_text("one prompt")
        cache = self.root / "cache"
        args = ("--run", "--prompt-file", str(prompt), "--prompt-cache-dir", str(cache))
        for setting in ("FIXTURE_CHANGE_DURING_HELP", "FIXTURE_CHANGE_DURING_RUN"):
            with self.subTest(setting=setting):
                write_gguf(self.model)
                result = self.invoke(*args, env=dict(os.environ, **{setting: str(self.model)}))
                self.assertEqual(result.returncode, 1)
                self.assertIn("checkpoint changed", result.stdout)
                self.assertEqual(list(cache.glob("*.cache")), [])

    def test_cache_rejects_writable_directories_and_symlink_hits(self):
        self.mock_runtime()
        prompt = self.root / "prompt.txt"
        prompt.write_text("one prompt")
        cache = self.root / "cache"
        cache.mkdir()
        cache.chmod(0o777)
        args = ("--run", "--prompt-file", str(prompt), "--prompt-cache-dir", str(cache))
        self.assertIn("no other writers", self.invoke(*args).stdout)
        cache.chmod(0o700)
        self.assertEqual(self.invoke(*args).returncode, 0)
        entry, = cache.glob("*.cache")
        entry.unlink()
        entry.symlink_to(prompt)
        self.assertIn("must be nonempty, regular", self.invoke(*args).stdout)
        self.assertEqual(prompt.read_text(), "one prompt")

    def test_failed_runtime_cannot_publish_prompt_state(self):
        self.mock_runtime()
        prompt = self.root / "prompt.txt"
        prompt.write_text("one prompt")
        cache = self.root / "cache"
        result = self.invoke("--run", "--prompt-file", str(prompt), "--prompt-cache-dir", str(cache),
                             env=dict(os.environ, FIXTURE_EXIT_FAILURE="1"))
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["prompt_cache"], "not_written")
        self.assertEqual(list(cache.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
