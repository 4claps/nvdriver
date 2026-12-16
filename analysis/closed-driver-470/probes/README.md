# Vulkan/OpenCL/CUDA probes used against the NVIDIA 470 Kepler driver

Standalone probes written to characterise the GeForce GTX 770 (GK104, sm_30) under
the NVIDIA 470.256.02 driver and the AMD Kaveri iGPU under RADV. Each one selects
its device by PCI vendor/device id, so the same binary runs against either ICD.

See `../BRIEF.md` for the oracle context and `../../../docs/KEPLER_VULKAN_ROOTCAUSE.md`
for the findings, and `../../../docs/INCIDENT-amdsrv-2026-12-09.md` for the incident
these probes caused.

## Safety rules for these probes

**Every wait that can be blocked by unsatisfied prerequisites must be fenced
and time-bounded.** `vkQueueWaitIdle` and `vkDeviceWaitIdle` take no timeout
parameter and are unbounded; they are safe only after work that has no
unsatisfiable semaphore dependency.

Never issue a submission that waits on a semaphore which is never signalled.
That submission can never retire: the driver keeps the channel outstanding,
the GPU stays in P0 at full clocks (audible fan), and the driver holds
internal locks that other processes block behind. On the NVIDIA 470 Kepler
driver this took the whole host down. A fence timeout bounds only the
observer's wait; it neither cancels the submission nor unblocks the queue.
`semtest.c` section C is therefore disabled by default and must only be
enabled on an isolated sacrificial host.

Probes against a closed driver should be treated as potentially destabilising:
run the smallest test that answers the question, and prefer a bounded wait.

## The probes

| File | What it establishes |
|---|---|
| `coherency.c` + `marker.comp` | Classifies a Vulkan compute iteration as correct, host→device broken, device→host broken, or ambiguous. It resets the reused command buffer before recording, records a compute-shader-write to host-read memory barrier before readback, and stops without reusing resources after a failed submit or wait. A successful submit and wait with neither GPU-written value visible is ambiguous: the dispatch may not have run, or device-to-host visibility may have failed. Any non-correct iteration makes the probe exit nonzero. |
| `execprobe.c` | Simpler correctness check: N dispatch+readback cycles, each compared against expected values. It resets the reused command buffer before recording, records a compute-shader-write to host-read memory barrier before readback, and stops without reusing resources after a failed submit or wait. A failed submit, failed fence wait, or wrong output makes the iteration fail. |
| `vkprobe.c` | Compute pipeline: create device, allocate, bind, dispatch, read back, verify bit-exact. The single-cycle result establishes the pipeline construction. The source now resets its reused command buffer before the repeated submit+wait timing loop; the historical timing was invalid and has not been rerun. |
| `semtest.c` | Semaphore path matrix: plain submit, binary-semaphore signal, binary-semaphore wait, timeline-signal submit, timeline wait. The historical timeline submit omitted the base semaphore-signal list and reused its command buffer; the corrected source supplies both signal lists and resets the command buffer, but no corrected run is recorded. |
| `tlsprobe.c` | Timeline-semaphore stages timed separately: host signal, counter read, submit-with-signal, queue idle, counter read, wait. The historical submit was malformed; the corrected source names the timeline semaphore in both Vulkan signal lists, but no corrected run is recorded. |
| `tlscheck.c` | Which timeline entry points each ICD exposes at device level. This is what makes ggml pick different code paths per driver. |
| `capcheck.c` | Reports the feature bit, the advertised extension and the device-level entry points per device: the inputs to a capability gate. |
| `drvident.c` | Reports the driver's self-reported identity (`driverName`, `driverInfo`): the non-behavioural basis for conservatively excluding the NVIDIA 470 driver. |
| `semprops.c` | Compares timeline vs binary semaphore creation and host-side timeline signalling between drivers, without issuing a submit. NVIDIA's host-side timeline signal was observed to work; this does not establish submit-side behaviour. |
| `perfprobe.c` | Times single and batched dispatches plus buffer copies. The source now resets its reused command buffer and fence before each iteration and stops on submit/wait failure; the historical flat timing was invalid and has not been rerun. |
| `allocprobe.c` | Times repeated allocate+free of a device-local buffer: shows no allocation growth. |
| `pipeprobe.c` | Times repeated pipeline compile+destroy: shows pipeline compilation does not get slower. |
| `clprobe.c` | OpenCL vector-add over every platform: verifies compute actually executes, not merely enumerates. |
| `sm30driver.c` | CUDA Driver API: loads either a prebuilt `sm_30` cubin or PTX that the driver JITs at runtime, then executes and verifies. Establishes the CUDA support envelope without involving CUDA 10.2's frontend. |
| `probe.comp` | GLSL source for the compute probe. The buffer's first word is the stable element count; the N output words follow it, so no invocation can race on the loop bound. Compile with `glslangValidator -V probe.comp -o /tmp/probe.spv`; hand-written SPIR-V is easy to get malformed. |
| `marker.comp` | GLSL source for the coherency probe. Compile with `glslangValidator -V marker.comp -o /tmp/marker.spv`. |
| `vadd.ptx` | Hand-written sm_30 PTX kernel, used to bracket the driver's PTX JIT acceptance ceiling. |

## Building

```sh
gcc -O2 -o vkprobe  vkprobe.c  -ldl          # also: semtest, tlsprobe, tlscheck
gcc -O2 -o clprobe clprobe.c -lOpenCL
gcc -O2 -o sm30driver sm30driver.c \
    -I/usr/local/cuda-10.2/include \
    -I/usr/local/cuda-10.2/targets/x86_64-linux/include \
    -lcuda -L/usr/lib/x86_64-linux-gnu
# The probes read the shaders from /tmp, at these exact paths.
glslangValidator -V marker.comp -o /tmp/marker.spv
glslangValidator -V probe.comp  -o /tmp/probe.spv
```

`vkprobe`, `semtest`, `tlsprobe` and `tlscheck` resolve Vulkan entry points
through `dlsym` rather than linking the prototypes, so they work against any
ICD without recompiling. Two traps worth knowing: the Vulkan headers redefine
`NULL` as `((void *)0)`, which breaks `vkGetInstanceProcAddr`'s signature unless
you cast explicitly; and instance-level commands must be resolved *after*
`vkCreateInstance` (a NULL instance yields NULL for them, and calling the NULL
pointer is an immediate segfault that looks like a driver crash).

## Results on the target host

| Probe | NVIDIA 470 / GTX 770 | RADV / Kaveri |
|---|---|---|
| `coherency` 10 cycles | prior 10/10 run withdrawn; corrected probe not rerun | prior 10/10 run withdrawn; corrected probe not rerun |
| `execprobe` 10 cycles | prior 10/10 run withdrawn; corrected probe not rerun | prior 10/10 run withdrawn; corrected probe not rerun |
| `vkprobe` compute | PASS (single cycle) | PASS |
| `vkprobe` 8x submit+wait | prior timing withdrawn (invalid command-buffer reuse); corrected probe not rerun | prior timing withdrawn (invalid command-buffer reuse); corrected probe not rerun |
| `perfprobe` dispatch/copy | prior timing withdrawn (invalid command-buffer/fence reuse); corrected probe not rerun | prior timing withdrawn (invalid command-buffer/fence reuse); corrected probe not rerun |
| `allocprobe` alloc+free | flat | flat |
| `pipeprobe` compile+destroy | flat | flat |
| `tlscheck` timeline entry points | all present | all missing |
| `semtest` timeline signal submit | historical malformed submit returned `VK_ERROR_DEVICE_LOST` (-4); corrected submit not rerun | n/a |
| `tlsprobe` timeline wait | historical sequence blocked 1970.60 ms and returned -4 after a malformed submit; corrected submit not rerun | n/a |
| `clprobe` vector-add | PASS (8 CUs) | PASS (6 CUs) |
| `sm30driver` cubin | PASS | n/a |
| `sm30driver` PTX JIT (ISA <= 7.4) | PASS | n/a |

**Correction (2026-12-11).** An earlier version of this table reported
`coherency` as "4 correct, 6 DISPATCH MISSING" and `execprobe` as
"GPU COMPUTE IS BROKEN (5/8 wrong)". That result could have been an artifact
of the probes: both reused **one fence** across iterations and never reset it,
so after the first iteration the fence would remain permanently signalled,
`vkWaitForFences` could return immediately, and the host readback could race
the dispatch. No retained run record establishes this as the cause.
`coherency.c` also ignored the submit and wait results and never incremented
its `dev_to_host` counter, so an early readback looked exactly like a dropped
dispatch.

**Correction (2026-12-14).** The 2026-12-11 fence fix was incomplete. Both
probes also reused one primary command buffer without resetting it to the
initial state before beginning it again. The command pool lacked
`VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`, and the probes made no
`vkResetCommandBuffer` call. This applies to the recorded NVIDIA 10/10, NVK
12/12, and RADV 8/8 and 10/10 runs. Those runs therefore used invalid Vulkan
usage and do not establish simple-compute correctness for any of the three
stacks.

**Correction (2026-12-15).** The retained `semtest.c` and `tlsprobe.c`
timeline submits populated `VkTimelineSemaphoreSubmitInfo::pSignalSemaphoreValues`
but omitted `VkSubmitInfo::pSignalSemaphores` and `signalSemaphoreCount`.
They therefore did not name the timeline semaphore as a signal target.  The
historical `semtest.c` run also reused its command buffer without resetting
it.  Their historical `VK_ERROR_DEVICE_LOST` results do not establish a
failure of timeline-signal handling.  Both sources now supply the complete
Vulkan signal mapping; `semtest.c` also resets its command buffer and both
probes stop on checked semaphore-creation, command-record, reset, submit, and
wait failures.  Neither corrected probe has been rerun.

The compute probes also now record a compute-shader-write to host-read memory
barrier before readback.  The historical compute runs did not contain that
dependency, so they establish neither correctness nor failure; neither
corrected compute probe has been rerun.

The same review found that the historical `vkprobe` timing loop reused its
command buffer and the historical `perfprobe` runs reused both their command
buffer and fence.  Their flat timing results are therefore withdrawn.  The
sources now reset those resources before every iteration and stop on a
submit/wait failure; neither corrected timing probe has been rerun.

The probes now create a resettable command pool, reset the command buffer
before every recording, reset the newly created never-submitted fence before
the first submit, and reset it again only after a successful wait proves it
is no longer pending. They stop without reusing the fence, command buffer, or
host buffer after a failed submit or wait. They have been compiled but
have **not** been re-run with the corrected source on the proprietary NVIDIA,
NVK, or RADV stacks, so their simple-compute correctness and timing remain
unestablished.

**Correction (2026-12-13).** The original `probe.comp` used `v[1]` as its
loop bound while invocation 1 also wrote `v[1]`, so a concurrent invocation
could observe the new value and skip work. The shader now keeps the count in
a separate first word and writes only the following output words. That race
could turn a correct dispatch into a false failure; it could not manufacture
a false success. The corrected probe has been compiled and shader-validated,
but has not been re-run on the proprietary NVIDIA host in this session.

**Conclusion:** the 470 driver's simple Vulkan compute path is **not
established** by the prior NVIDIA measurements; the corrected probe still
needs a rerun. Its OpenCL and CUDA paths remain correct. What is still wrong
on the proprietary driver is the **ZAC decode path** (which segfaults; its
mechanism is unexplained) and the **timeline-API probe sequence** (whose
historical malformed submit returned `VK_ERROR_DEVICE_LOST`; the corrected
submit has not been rerun, and the timeline-specific cause is unresolved). See
`../../../docs/KEPLER_VULKAN_ROOTCAUSE.md`.
