# Adding hardware components: epic #1034 workflow

**Status:** the interfaces in #1052, #1061, #1062 and #1063 are merged.
This does not imply support for a new GPU. The combined host fixture accompanies this qualification contribution. Physical
validation remains separate.

## 1. Identify what changed

Use the actual BOOT42 identity, implementation/revision, PCI device/subsystem,
firmware ABI and evidence-backed topology. Do not infer a known chip from
a marketing name or assume that equal class IDs mean equal behavior.

* `gpu/chip_arch.rs` supplies the existing architecture and primary class
  metadata; `hardware.rs` and the generated hardware table supply identification
  and admission evidence.
* `profile.rs` and `tools/driver_profile.py` own release-specific layouts,
  firmware metadata and generated class databases. Compare the release report
  and the known chip definitions before implementing new behavior. See #1035
  and #1053 for the proposed difference reporting; absent extracted coverage
  means unknown, not physically absent.
* Audit actual engine presence (FIFO/caps), firmware interfaces, resource
  ownership and lifecycle dependencies. Record the applicable upstream source,
  original evidence and unresolved behavior. Keep unaffected implementations.

### Compare reference candidates before choosing a baseline chip

For an unfamiliar discrete chip, retain an extracted review-only database
inside the checkout's ignored target directory. Use exact original-source
identities; do not infer them from product names. Example (source tree and
baseline commit must be supplied by the reviewer):

```sh
mkdir -p target/reference-selection
python3 tools/gmc_class_db.py --root /path/to/open-gpu-source \
  --review-only --chip GA102 --chip GB202 --chip GB203 --chip GB205 \
  > target/reference-selection/class-db.json
python3 tools/generation_integration.py rank \
  --base EXACT_BASELINE_COMMIT --target 1b:3 \
  --database target/reference-selection/class-db.json
```

The report compares the target with every other extracted identity present
in the pinned baseline discrete-chip inventory. It orders references by
the number of added plus removed class rows (multiset difference, retaining
duplicates), then exact ordered equality, then BOOT42 identity for stable
ties. It records baseline and database digests, source release, shared row
counts, missing inventory coverage, and unknown engine kinds. Baseline
inventory membership is **not** runtime admission. Missing class coverage
is not evidence of absent hardware.

Inspect the shortlist and actual firmware, register layouts, engine semantics,
resource ownership and lifecycle evidence before choosing a reference.
Use the existing `init`, `observe` and `check` workflow with the explicitly
chosen reference. Ranking never fills reuse decisions, selects providers,
renders contracts, changes allowlists or permits GPU operations.

In an offline trial using original source 620.73.04 (source commit
a4b95f6a2db0bba10ccaccef79190a3c18dcf14a), the GB203 target shared 165 of
169 rows with GB205 (4 additions, 0 removals) and 169 with GB202
(0 additions, 5 removals). Among the extracted reference subset, GA102 and
GA104 tied for lowest multiset difference against GR100 (102 shared,
67 added, 26 removed). Both targets retained unknown ENG_SEC2 metadata.
These are observed class-list differences, not compatibility findings,
measured real-generation engineering savings or qualification.

## 2. Describe only verified interfaces

Use a `ComponentId` with a specific kind and instance, an exact
`InterfaceVersion`, and `Contract` requirements for actual resource providers
(`gpu/capability_contract.rs`). A new engine can use an explicit extension
namespace; never treat a namespace as a hardware ID. The existing class IDs,
firmware release numbers and contract versions are different concepts.

Construct `DeviceScope` with the full per-device identity, generation,
firmware identity, topology and board limits. Build a `Manifest` from candidates
scoped to that device (`gpu/component_manifest.rs`). Unknown, absent,
discovered and implemented are not compatible by implication. Activation
and physical qualification are independent. An attestation supplied by a
caller is not independent evidence.

Use `Manifest::validate_plan` against the existing planner's ordered
descriptors, with explicit mappings from descriptors to component requirements.
Verify all roots and transitive dependencies; reject duplicates, missing
providers, cycles, stale device generations and incompatible interface versions.
For teardown, verify consumer-before-provider order rather than independently
guessing a second graph. These metadata checks do not run hardware or guarantee
transactional rollback by themselves.

## 3. Extend an existing integration point

For a firmware class database, generate an exact chip row using the existing
release profile infrastructure. `class_list_gmc::chip_db` selects explicit
profile data; `Eng::Reported(ReportedEngine::Fifo(..))` or
`Eng::Reported(ReportedEngine::Caps(..))` uses a verified report source for
a new engine type. Extend the extractor only when original source establishes
that source. These descriptors filter advertised classes, not activate an engine.
The existing kernel AD10x admission gate remains intact until evidence supports
a reviewed extension.

For lifecycle dispatch, use the existing `EngineSet` and its four lists.
Supply the actual reviewed per-plan class table and `Bodies` implementation
to `Dispatcher::with_classes`. The existing GV100 constructor remains the
baseline path. A missing body must return an outer error, not a fabricated
successful status. Default slots require evidence of the original default
semantics. Keep the original lock, allocation and teardown contracts.

Do not use a synthetic class or invented register mapping on physical hardware.
A genuinely new engine still needs its real layout, bindings, initialization,
resource management and fault/rollback behavior implemented.

## 4. Reproduce the host demonstration

With the qualification contribution applied, run these read-only/offline tests with build
outputs on the development storage device:

```sh
cargo fmt --all -- --check
cargo test -p nv-rs-core --test composed_future_chip --locked
cargo test -p nv-rs-core --lib gpu::class_list_gmc::tests --locked
cargo test -p nv-rs-core --lib gpu::engine_set::tests --locked
cargo clippy -p nv-rs-core --lib --tests --locked -- -D warnings
python3 -B -m unittest discover -s tests/offline -p 'test_qualify_composable_hardware.py'
```

The combined fixture `src/nvidia/tests/composed_future_chip.rs` exercises the
existing class list, manifest, EngineSet and dispatcher with simulated callbacks.
It verifies report-based inclusion, exact scope, ordered dependencies and
missing-body rejection. It is not a kernel module or GPU execution test.
Original-oracle tests may be ignored unless their verified inputs are supplied.

## 5. Promote only with evidence

Use the repository's full validation and isolated test procedures, not the
above targeted suite alone. See [qualification matrix](COMPOSABLE_HARDWARE_QUALIFICATION.md),
[offline testing](OFFLINE_TESTING.md) and [performance evidence](PERFORMANCE_EVIDENCE.md).
Establish source-to-module lineage, test the actual candidate on an authorized
isolated target, record recovery and real workloads, and obtain maintainer
review before enabling new hardware. Two distinct architectures are necessary
for the epic's cross-generation physical acceptance criterion.

When optimizing resource use, prefer evidence-backed per-device decisions
over unconditional tuning. Preserve baseline behavior, measured correctness,
quality and board limits. Evaluate actual workload latency, throughput, CPU,
memory and energy; retain individual adverse runs. A lower host operation
count does not establish a physical GPU speedup.

Submit small reviewable PRs referencing #1034, with the exact base/head,
tests and limitations. Record which existing components were reused and which
source files and integration steps changed. Do not close the epic solely on
the basis of an offline fixture or a passing evidence-consistency checker.
