# ADDS: lookup-first research direction

Related issue: [#1302](https://github.com/nvdriver/nvdriver/issues/1302).
Reviewer feedback: [packysauce](https://github.com/nvdriver/nvdriver/issues/1302#issuecomment-7612898362).
The first decision is whether an index is sufficient; no new scheduler is a
prerequisite. Keep #841 and #1001 independent and their merge order unchanged.

## Source map (upstream 8dd2d276017b47725897defecee4806fb1038df2)

- `src/nvidia/src/rmapi/gpu.rs`: `poll_semsurf_waiters` scans slab slots,
  filters by GPU and searches the surface slab by ID. It reads the actual
  value, handles threshold retries, potentially writes a new value, removes
  the waiter, reconciles dirty monitored slots, and emits bounded output.
  Chain passes and dirty-slot overflow are distinct from a simple lookup.
- `register_semsurf_waiter`, `remove_semsurf_waiter`, `release_semsurf_ref`:
  registration rollback, oldest-matching cancellation, slot reuse and
  pin lifetime are separate obligations. A slot index must not become a
  stale identity.
- `src/nvidia/kernel/gsp_route.rs`: `poll_semsurf_waiters_and_queue`
  coordinates memory mapper progress, callback-ring credits, OS-event
  delivery and deferred/IRQ paths under the RM API lock.
- `src/nvidia/src/gpu/sync_timeline.rs`: existing monotonic fence/timeline
  abstraction. Preserve this layer and its contract; do not impose its
  monotonic values on raw RM semaphore SET_VALUE operations.

## Prior art and limits

[io_uring_setup(2)](https://man7.org/linux/man-pages/man2/io_uring_setup.2.html)
provides a useful precedent for shared submission/completion rings, optional
polling, completion overflow and backpressure. Its semantics are not the RM
semaphore contract; do not import a persistent polling worker or assume
completions are inherently lossless.
[Linux DRM scheduler and syncobj documentation](https://www.kernel.org/doc/html/latest/gpu/drm-mm.html)
and [DMA fences](https://dri.freedesktop.org/docs/drm/driver-api/dma-buf.html)
describe the existing fence/dependency abstraction above this investigation.

## Experiment A: host lookup only

    mkdir -p tmp evidence
    rustc --edition 2024 -D warnings --test host_lookup.rs -o tmp/host-lookup-tests
    tmp/host-lookup-tests
    rustc --edition 2024 -D warnings -C opt-level=3 host_lookup.rs -o tmp/host-lookup
    tmp/host-lookup > evidence/host-lookup.csv

Compare a nested linear lookup, a surface-only tree index, and a key-to-slot
tree index for (surface ID, slot index, GPU). Retain raw durations, including
index construction and removal/reinsertion overhead. Nine repetitions rotate
measurement order. Test 1/8/64/512 logical waiters with no matching key, one
matching key and all matching. Preallocate output vectors outside the timing
loop. Model data is deliberately synthetic: surface count is either one or the waiter
count, all on one GPU, and nonmatching slots have distinct logical keys.
Many distinct surfaces can exaggerate linear lookup costs compared with
shared-surface workloads.

The experiment knows the changed key and value. It returns matching
candidate slot IDs in slot order; it is not the real completion algorithm,
does not retire or notify, and does not model memory reads, locking,
threshold reconciliation, capacity reservation, real IRQ provenance or
chained writes. Repeated values can decrease; do not infer monotonicity.
No matching key is not the same as no outstanding RM obligations.

## Decision gates

1. Extend the host measurements to actual source-based fixtures, vary surface
   count across realistic intermediate distributions and slab holes, measure
   maintenance and memory. The initial one-versus-N surface matrix is present.
2. Prove whether a trustworthy changed-key hint exists on each provider.
   Unknown readiness, retries, chain writes, or pending obligations require
   conservative reference processing. Surface-only lookup remains a candidate
   even without a reliable notification key.
3. Before a production index, compare against the current reference algorithm
   with bounded output, callback order/credits, duplicate and lost events,
   cancellation, non-monotonic values, reset, teardown and slot reuse.
4. Consider a bounded ready list only if measurable opportunity remains.
   Capacity exhaustion must preserve obligations; no completion may be
   discarded or delivered early. Do not create another persistent worker.
5. Keep physical CUDA/Vulkan timing distinct from RM bookkeeping. No FPS,
   replacement-driver or cross-generation performance claim without
   independently qualified matched measurements.

If a simpler mechanism captures the benefit, stop expanding ADDS.
