# ADDS benchmark slice 01: initial CUDA/Vulkan baseline

Standalone research fixture; no production driver changes. CUDA implements
one producer and N consumer streams via device stream-wait events or one
host-gated event synchronisation submitter. Vulkan uses one compute queue,
a producer submission signalling a timeline semaphore and N dependent
consumer submissions. These counts are logical consumers, not demonstrated
driver-internal semaphore waiters or independent hardware queues.

## Build and test
    mkdir -p tmp
    TMPDIR="$PWD/tmp" make -j1
    python -B -m unittest discover -v

Use a compatible CUDA toolkit on both test hosts. Local CUDA 13.5 is not
assumed compatible with stock 580.178.04; set NVCC and CUDA_ARCH_FLAGS
for a mutually supported compiler and architecture. The CUDA build contains sm_86,
sm_89 and compute_86 PTX. Vulkan requires timeline support, a timestamp
capable compute queue and coherent host-visible buffer memory.

## Bounded pilot on an idle dedicated machine
    python -B run.py --mode stream --waiters 1 --pattern sparse --rounds 20 --label local-stock --pci-bdf 0000:0d:00.0 --expect-pci-driver nvidia --output evidence/example-cuda
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json python -B run.py --mode timeline --waiters 1 --pattern sparse --rounds 20 --label local-stock --pci-bdf 0000:0d:00.0 --expect-pci-driver nvidia --output evidence/example-vulkan

Set the explicit ICD appropriate to the actual driver. Specify the PCI BDF of the target, not a guessed GPU index. CUDA reports the
device BDF; Vulkan requires exactly one enumerated device and the
VK_EXT_pci_bus_info property. The runner verifies the actual BDF and sysfs
PCI binding before and after execution. For nvdriver use the exact
nvidia_rs binding. The dedicated-no-nvml flag is only for a dedicated idle
test host without usable NVML; it does not fabricate utilization evidence.
CUDA_VISIBLE_DEVICES and Vulkan ICD selection must target the requested board.
The runner refuses existing directories and a busy GPU by default. Point
utilisation is not proof of isolation. Completed rounds are flushed to CSV
before the next round; timeouts retain those rows as partial evidence, not
a validated run. Catchable SIGINT, SIGTERM and SIGHUP interrupt the
runner and terminate/reap its direct benchmark child. This is not a guarantee
of GPU quiescence, and SIGKILL, supervisor failure or a host crash cannot be
handled by the runner. After any interruption, verify that the original
benchmark process has exited and its GPU work has drained before retrying
or manually switching drivers. Never use a failed capture for paired analysis.

## Metrics and limits
- Idle waits 20 ms after the benchmark's device setup completes, immediately
  before the measured producer; sparse waits 1 ms at the same point, and
  dense removes that delay. This does not establish whole-GPU idle. Rounds
  remain serialized; no true no-signal idle or asynchronous steady-state
  saturation case yet.
- Device timestamp interval is producer-end to consumer-end, including
  consumer work, queueing and timing instrumentation, not consume-start
  latency or isolated synchronization overhead.
- Host wall and CPU times are per batch, not per consumer. Voluntary context
  switches are not true wakeups. GPU idle gaps and true wakeups remain
  unavailable. Missing measurements are null, not fabricated.
- Setup, warmup, poison/verification copies and inter-round sleeps are
  excluded from timed batches. Correctness requires every output match the
  producer value; missing or duplicate samples invalidate the summary.
- Each run saves raw CSV, stderr, hashes, GPU, driver, clocks, kernel and
  command. Within-run percentiles are descriptive, not independent trials.
- Vulkan one-queue timing uses explicit timeline waits and host visibility
  barriers; validation-layer qualification is outstanding.

## Paired study plan (not yet executed)
    python -B paired_plan.py --seed 1302 --pairs 8 --rounds 100 --output evidence/paired-plan-001.json

The schedule balances stock-first and candidate-first order per case,
randomizes pair order and preserves pair identifiers. It does not change
drivers or launch workloads. Exact hardware, driver builds, toolkit,
kernel/userspace, clocks and workload must be independently matched.
Use a common configuration JSON with string keys clock_policy, toolkit,
userspace, workload, instrumentation and stock_version (580.178.04 for the
GA102 study). Run each scheduled arm with --pair-id N --arm stock or
nvdriver and --matched-config config.json, using output directories
evidence/paired/<case>/<pair>/<arm>. Driver switching is deliberately not
automated. The stock version must be independently observed. Preserve
device configuration and fixed-clock evidence outside the runner.

    python -B paired_analysis.py --plan evidence/paired-plan-001.json --root evidence/paired --case stream-1-idle --output evidence/paired-analysis.json

Analysis rereads and hashes raw data, rejects incomplete/mismatched pairs,
and reports a conservative distribution-free median ratio confidence
interval (at least 95% nominal coverage, assuming independent pairs).
Ratios above 1 favor the candidate. Zero-valued metrics are unavailable.
Operator-declared matching is not independent attestation of fixed clocks.

## Remaining pilot qualification
- True no-signal idle, asynchronous dense workloads and source mapping.
- True consumer-start/device idle measurement and OS wakeup tracing.
- Independent replication and external fixed-clock/isolation evidence for paired inference.
- nvdriver-specific telemetry, validation layers, common toolkit and GA102
  reviewer qualification. No stock vs nvdriver performance claims yet.

## Revised lookup-first scope

See [HOST_LOOKUP.md](HOST_LOOKUP.md) for upstream feedback, the source map,
the standalone Rust host lookup experiment and explicit stop/go criteria.
The physical benchmark is complementary; it does not establish that these
API operations exercise the nested RM waiter path.
