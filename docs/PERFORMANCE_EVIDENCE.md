# Matched performance evidence

`python3 tools/compare_performance_evidence.py manifest.json` evaluates **caller-provided** captures; it does not run a GPU benchmark, attest hardware identity, or establish whole-driver superiority. Keep raw capture files outside the comparison manifest, and include each file's SHA256 digest in its capture object's `artifact_sha256` field. Use actual same-GPU stock and candidate captures. A simulator cannot establish physical performance.

To verify the raw files as part of the comparison, set `artifact_path` on each capture and pass `--artifact-dir /path/to/captures`. Paths are relative to that directory. The tool streams each file through SHA256 and reports `verified_artifact_count` when every digest matches.

## Capture contract (schema 1)

Repeat the same set of exercised features in every capture for a given driver. The candidate may exercise additional features consistently. Feature list order has no effect on the comparison.

- `schema`: 1. `required_metrics`: nonempty list of keys from `METRICS` in the tool. `regression_tolerance_pct`: optional, defaults to zero, maximum 5; disclose and justify any tolerance before measurement.
- `pairs`: at least five pairs, unique `id`, alternating `order` (`stock-first`/`candidate-first`), with `stock` and `candidate` objects. These must be independently captured, not repeated copies of one run.
- Each capture: `driver` (`nvidia-proprietary` or `nvdriver`), `driver_version` (exact version/revision), `evidence` (`physical` for physical tests), `completed`, `correctness_verified`, `visual_quality_verified` (explicit booleans; for nongraphics, attest the applicable output quality), `errors` (integer), `features` (nonempty list of actually exercised capabilities), `artifact_sha256` (unique lowercase digest of raw capture evidence), and `environment`.
- `environment`: identical across all runs. Nonempty string keys `gpu_id`, `chip`, `host_id`, `kernel`, `firmware`, `userspace`, `workload`, `workload_version`, `settings`, `clock_policy`, `power_policy`, `capture_method`, `quality_policy`, `display`, `metric_units`. Record resolution, rendering settings, API and compositor, CPU/memory, benchmark version, thermal/clock conditions and relevant units in these fields. Use sanitized stable identifiers; never embed private raw machine IDs. Driver revisions belong in `driver_version`, not common metadata. Nonapplicable fields should be explicitly described. Record quality verification method, and preserve visual/correctness evidence separately.
- For gaming, include `frame_ms` (raw positive frame intervals, at least 100 per capture) and require all four gaming metrics: `fps`, `fps_1pct_low`, `frame_p95_ms`, `frame_p99_ms`. For robust p99, collect much longer traces under repeatable workloads. FPS is 1000/mean interval in ms; 1% low is 1000/mean of slowest ceil(1%) frames; p95/p99 use nearest rank. Do not mix other 1% low definitions. The mean uses exact binary-float accumulation and rounds once, preserving the reference calculation without intermediate floating-point overflow. Nonrepresentable input or derived metrics are rejected.
- For other workloads, provide positive numeric `metrics` for the required keys, with identical units and workload sizes (for example `throughput` in tokens/s, `energy_j` for a fixed workload, `transfer_GBps` in decimal GB/s). Failed runs remain in the manifest even if no timings are available.

The tool reports each pair and median/min/max ratios (higher always better), adverse-pair counts, and blockers for mismatches, failures, lost features, unverified quality, nonphysical data or material regressions. It is an initial consistency gate, not a significance test. Examine variance, every adverse pair, stress and lifecycle tests, and architecture-specific limitations before accepting a change. Do not use a successful comparison as evidence for unrelated workloads or other chips.

## Structured capture content (schema 2)

Schema 1 checks opaque capture file digests, not whether the reported
measurements agree with their contents. For new structured captures, select
performance manifest schema 2. Each artifact is the normalized JSON capture
record from the capture producer, with exactly these fields:

    {"schema": 1, "pair_id": "...", "order": "stock-first",
     "role": "stock", "capture": { ... }}

The capture object contains the manifest capture's fields except
artifact_path and artifact_sha256 (including frame_ms or metrics, driver,
environment, features and attestations). Keep original benchmark output
separately for independent review. JSON ordering/whitespace is immaterial;
field types and values must match. The verifier hashes and parses the same
bytes and rejects duplicate keys, nonfinite values, wrong run identity or
changed measurements. CLI schema 2 requires --artifact-dir. The result
reports capture_contents_checked; an in-memory comparison alone is not
content verification. Schema 1 remains supported and reports false.
This checks normalized capture consistency, not independent measurement
authenticity, and does not prove that the producer ran the stated workload.
