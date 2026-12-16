# Composable hardware qualification (epic #1034)

This is a staged acceptance checklist, not evidence that a new chip is supported.

1. Compare release profiles and known chip metadata. Identify changed interfaces, missing coverage, explicit new behavior, and provenance.
2. Add versioned contracts and exact per-device evidence; validate dependency order before dispatch. Never infer firmware compatibility from class IDs.
3. Use the existing host/core, original oracle and kernel validation gates (AGENTS.md and OFFLINE_TESTING.md). A synthetic future chip must pass the shared integration route; preserve all existing paths and reject absent or unknown capabilities. No hardware activation from a synthetic pass.
4. On authorized isolated hardware only, follow the project's physical test safety rules. Record exact chip/revision, source commit, loaded module digest, firmware, board topology, workload and raw logs. Never rebind a display GPU or assume an expected diagnostic failure is successful driver operation.
5. Record real stock/candidate correctness, load/unload, reset/recovery and stress outcomes. Match performance captures using PERFORMANCE_EVIDENCE.md: include appropriate throughput, latency, CPU, memory and energy metrics, and frame quality where applicable. Evaluate workload-specific tradeoffs and preserve any failures.
6. Require two distinct real architectures for cross-generation claims. Retain a human-reviewed source-to-module and physical provenance record; no automatic promotion.

The optional read-only matrix checker composes the existing identity and performance gates:

```sh
python3 tools/qualify_composable_hardware.py matrix.json --artifact-dir /path/to/captures
```

Schema 1: `candidate_commit` is the full 40-character candidate commit. `architectures` contains one row per architecture with integer `arch` (six-bit BOOT42 field) and `implementation` (four-bit field). Each row supplies `first_open`, `parity`, and `performance` references, each an object with relative `path` and lowercase `sha256` of the original JSON report. First-open and parity reports use the existing report formats; the parity record must be captured by a suitable reviewed physical harness, with `parity_candidate_commit` and `parity_module_sha256` bound explicitly by the capture owner. Also bind `first_open_candidate_commit`, plus `first_open_host_id`, `first_open_firmware`, `parity_host_id` and `parity_firmware` to the same sanitized host and firmware identity used by the performance captures. BDF and kernel alone cannot identify a host. The performance manifest uses the existing schema, plus `module_sha256` on each candidate capture. Its candidate driver_version is the exact commit; environment gpu_id is the tested BDF, chip is the zero-padded lowercase hex chip ID (e.g. 0x192), and kernel matches first-open. All raw performance artifacts are mandatory and hash-checked.

The matrix rejects a first-open diagnostic that returned ENOTSUP even if the diagnostic itself passed, missing runtime-engine activation or failed first-open restoration/cleanup, failed parity, missing/mismatched artifacts, reused parity-report digests (even under different filenames), mixed revisions or host/firmware attestations, repeated architectures, and regressions found by the existing comparator. Any individually adverse pair beyond the comparator tolerance also blocks promotion until resolved; a favourable median cannot conceal an adverse run. A passing matrix is only an internally consistent caller-attested bundle, not independent proof, a complete capability matrix, or permission to use hardware. Maintainers still inspect the real source-to-module lineage, raw workload evidence and untested features.

For the proposed component interfaces and synthetic integration example, see [hardware onboarding](COMPOSABLE_HARDWARE_ONBOARDING.md).

## External tester handoff

After authorized isolated testing, a tester can assemble one row from the
original first-open, parity and matched performance JSON reports instead
of writing the qualification matrix by hand. Keep raw performance artifacts
and all reports. Agree on an artifact root and unique tester subdirectory
names before capture: all report and raw-artifact paths are relative to
the shared root, not to the JSON file's directory. Keep that root outside
the candidate checkout. Preserve that layout
when copying bundles. Review the evidence for sensitive data before sharing.

The following command is a template, not a hardware test invocation.
Substitute the actual tested BOOT42 tuple and exact source commit. The
host and firmware identifiers must be the sanitized identifiers actually
recorded in the performance environment. The parity module digest must
come from the actual tested module, not be guessed from another report.

```sh
python3 tools/assemble_qualification_evidence.py \
  --artifact-dir /path/to/captures --candidate-commit EXACT_COMMIT row \
  --arch ARCH --implementation IMPL \
  --first-open tester-a/first-open.json --parity tester-a/parity.json \
  --performance tester-a/performance.json \
  --host-id SANITIZED_HOST --firmware RECORDED_FIRMWARE_ID \
  --parity-module-sha256 ACTUAL_MODULE_DIGEST --attest-report-linkage \
  > /path/to/captures/tester-a/fragment.json
```

The command hashes the source reports and calls the existing matrix checker.
Its attestation flag means the operator explicitly affirms the recorded
source/module/host/firmware link, not that the tool authenticated the link.
A successful row has no row blockers but is still insufficient for a full
matrix pass. The verdict is printed on stderr; a rejected row returns
nonzero and emits no fragment on stdout. Preserve any failed original
captures and report their blockers rather than modifying evidence to pass.

After receiving fragments from at least two distinct architectures on the
same exact candidate commit, the coordinator runs:

```sh
python3 tools/assemble_qualification_evidence.py \
  --artifact-dir /path/to/captures --candidate-commit EXACT_COMMIT combine \
  tester-a/fragment.json tester-b/fragment.json > /path/to/captures/matrix.json
python3 tools/qualify_composable_hardware.py /path/to/captures/matrix.json \
  --artifact-dir /path/to/captures
```

Combination retains each fragment's original report hashes, rechecks all
raw evidence and rejects duplicate architectures or reused evidence using
the existing gate. It emits a matrix only when the declared checks pass.
No test command is executed, no driver binding or system setting is changed,
and even a successful matrix is not independent physical attestation or
permission to activate hardware. Maintainers must inspect the original
test reports, coverage and source-to-module provenance.

## Schema 2: content-pinned build receipts

For new external qualification runs, retain the exact audited diagnostic module,
Rust object, kernel module audit JSON, complete build log and kernel build
configuration. Keep them private until reviewed for identifying paths or other
sensitive information. With an exact, clean candidate checkout, create a receipt:

```sh
python3 tools/capture_build_receipt.py \
  --repo /path/to/candidate --artifact-dir /path/to/captures \
  --candidate-commit EXACT_COMMIT --kernel TEST_KERNEL_RELEASE \
  --module tester-a/nvidia_rs.ko --rust-object tester-a/nv-rust.o_binary \
  --audit tester-a/audit.json --build-log tester-a/modules.log \
  --kernel-config tester-a/kernel.config --attest-build-linkage \
  > /path/to/captures/tester-a/build-receipt.json
```

The receipt captures the clean checkout commit and tree before/after reading,
pins all five artifacts, and requires the full kernel module audit to have
passed and to name the exact module and Rust object digests. The operator
must establish that the retained log, kernel configuration and binaries really
belong to the candidate build and tested kernel; a clean checkout at capture
does not prove how existing binaries were built. This tool does not build,
load, independently attest or authorize a driver.

Add `--build-receipt tester-a/build-receipt.json` to the row assembler command
to select matrix schema 2. All fragments in one matrix must use the same schema.
Schema 2 requires a pinned build receipt per row and rechecks each retained
artifact, the first-open module digest, source revision and reported kernel.
Schema 1 is retained for older captures and explicitly reports
`all_build_receipts_checked=false`; it cannot carry receipts that the gate
silently ignores. Schema 2 passing is still only caller-attested evidence
consistency, not proof of physical operation or a trusted build service.

Build receipt validation additionally requires kmod/modinfo and independently reads the pinned module name, vermagic kernel release and PCI aliases without loading it. An inconsistent claimed kernel, unexpected module name or PCI autoload alias is rejected even if the receipt and audit have matching hashes. This is metadata consistency, not proof of kernel ABI compatibility.

## Isolated workspace qualification cache

Do not share a Cargo target directory between unrelated worktrees or source
revisions for qualification. An older checkout may appear fresh relative to
another checkout's compiled output even though their source differs. In a
minimal two-checkout experiment, Cargo reused checkout A's test executable
for checkout B with a shared target. Separate targets returned the correct
test names and still reused the cache on repeated runs of each checkout.

For default workspace test evidence, use an external, owner-controlled
cache root (preferably on the development drive):

```sh
python3 tools/qualification_cargo.py \
  --repo /path/to/candidate --cache-root /path/to/qualification-cache \
  --candidate-commit EXACT_COMMIT
```

This selects a namespace derived from the canonical checkout path, exact
commit/tree and reported Cargo/Rust toolchain versions. It isolates both
Cargo target and intermediate build directories, and disables compiler
wrappers only for the qualification invocation. Normal development caches
and settings are unchanged. Repeated runs with the same identity can reuse
the Cargo output. Old namespaces remain on disk; the owner may retire them
when their retained evidence is no longer needed.

The runner rejects a dirty or wrong checkout before testing, checks the
source again afterward, and propagates the workspace test exit status.
Keep the checkout and cache under exclusive trusted control throughout;
the checks cannot prove the absence of transient source mutations, tampered
cache contents or toolchain overrides. The printed identity and test output
are caller-observed software evidence, not a build receipt, independent
attestation or proof of physical execution. No driver is loaded.

Qualification JSON readers reject duplicate object keys at every nesting
level and nonfinite numeric values, including overflowed decimal exponents.
A matching SHA-256 digest alone does not make ambiguous JSON acceptable.
This applies to report inputs, matrix and performance manifests, and the
build audit. It preserves valid JSON evidence and adds no hardware operation.

Performance manifests may independently use schema 2 (structured capture
content verification). Both matrix schemas check these artifacts against
the manifest, not only their hashes. The verdict reports
all_performance_capture_contents_checked=true only when all architecture
rows' structured performance artifacts were verified. Legacy opaque
captures remain supported and report false. This is content consistency,
not independent physical evidence.


## Content-checked candidate gate

For new qualification runs, use:

```sh
python3 tools/qualify_composable_hardware.py matrix.json --artifact-dir /path/to/captures --require-content-checked
```

The optional gate exits successfully only when the declared matrix checks
pass, every architecture in the schema-2 matrix has a verified build receipt,
and every performance manifest has verified schema-2 structured capture contents.
The verdict always includes `passes_content_checked_gate` and
`content_checked_gate_blockers` so automation can distinguish legacy
consistency from full content coverage. The default exit status remains
backward compatible for inspecting older evidence. A content-checked pass
does not independently establish authentic physical observations, trusted
build provenance, whole-driver safety or permission to activate hardware.
