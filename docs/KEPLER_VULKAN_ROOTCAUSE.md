# The NVIDIA 470 Kepler Vulkan path: what was measured, and what was wrong

Date: 2026-12-10; **corrected 2026-12-11 and 2026-12-14**
Host: `amdsrv`, `192.168.4.5`, Ubuntu 24.04.2, kernel `6.8.0-58-generic`, bare metal.
Card: GeForce GTX 770, GK104, compute capability 3.0 (sm_30), driver 470.256.02.
Control: AMD Radeon R7 Graphics (Kaveri, gfx7), RADV, Mesa 25.2.8.

## Correction (2026-12-14): the earlier simple-compute measurement was not valid Vulkan usage

**The earlier claim in this document — that the NVIDIA 470 Vulkan driver
silently drops compute dispatches on Kepler — remains withdrawn.  The later
claim that the corrected probes established the driver's simple compute path
as correct is also withdrawn, because the probes still reused a command buffer
without returning it to the initial state.**

The 2026-12-11 correction identified one invalid-usage defect: both probes
reused one fence without resetting it, so the wait could return before the
dispatch.  That makes the original result invalid as a valid-usage
measurement, although no retained run record establishes that this defect
caused the reported 4/10 split.  It did not make the later measurement valid,
however.  Both probes also allocated one
primary command buffer, recorded it, submitted it, and then began the same
buffer again on the next iteration without resetting it.  Except when the
command pool was created with
`VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT` — in which case
`vkBeginCommandBuffer` implicitly resets an executable command buffer —
Vulkan requires a command buffer to be in the initial state before it is begun
again.  The command pool did not have that flag, and no
`vkResetCommandBuffer` call was made.  Those runs also lacked an explicit
compute-shader-write to host-read memory barrier before readback.  Consequently,
the reported 10/10 runs do not establish correctness under valid Vulkan usage
and are not
retained as evidence that the proprietary driver's compute path works.

The probes now:

* create the command pool with
  `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`;
* call `vkResetCommandBuffer` before every `vkBeginCommandBuffer`;
* reset the newly created, never-submitted fence before the first submit, and
  reset it again only after a preceding successful wait has established that
  it is no longer pending;
* record a compute-shader-write to host-read memory barrier before readback;
* stop immediately after a failed submit or fence wait, without resetting or
  reusing the fence, command buffer, or host buffer; and
* read back the host buffer only after a successful fence wait.

The corrected probes have been compiled, but no corrected proprietary-driver
rerun is recorded.  Until such an isolated-host rerun happens, the proprietary
driver's simple-compute correctness and timing remain **unestablished**, rather
than proven either correct or broken.

## What is still observed

Withdrawing the dispatch claim does **not** withdraw every observation in this
investigation. These stand, and they are separate from the probe:

| Observation | Status |
|---|---|
| Simple storage-buffer compute path | **Not established by the prior 10/10 runs.** Those runs reused a command buffer without resetting it and lacked the compute-to-host readback dependency, so they are invalid Vulkan usage. No corrected proprietary-driver rerun is recorded. |
| ZONOS3's ZAC decode **segfaults** on the 470 driver, with `dmesg` showing a segfault in `libc` / `libGLX_nvidia` during the decode | **Still observed** (app-level, with kernel log evidence). It is a crash in a different code path from the simple storage-buffer dispatch the probes exercise, so the corrected probes neither confirm nor refute it. |
| Historical standalone semaphore-probe submit returned `VK_ERROR_DEVICE_LOST`; separately, a cleanup/close-path task was observed blocked | **Observed separately**, with the host wedge recorded in `INCIDENT-amdsrv-2026-12-09-nvidia-deadlock.md`. No retained record orders the standalone result and the close observation or links them causally. The standalone submit omitted the base semaphore-signal list and `semtest.c` also reused its command buffer. The application account reports a similar submit, but its source and run log are absent; neither sequence establishes a timeline-specific failure. |
| PTX JIT ceiling: ISA <= 7.4 accepted, >= 7.5 rejected | **Still observed.** `ptxas` can target sm_30 only up to the CUDA 10.2 toolkit, so sm_30 SASS generation is capped at 10.2 regardless of driver. |
| CUDA sm_30 (cubin and PTX JIT) and OpenCL 3.0 on the same card | **Correct**, bit-exact. |
| ZONOS3 decode time on the 770 **under NVK/nouveau**: flat 31.7 s | **Still observed** — this figure is *NVK's*, not the proprietary driver's. |
| ZONOS3 decode time on the AMD Kaveri / RADV: flat 1.71-2.09 s | **Still observed.** |

## What is now unexplained

The **proprietary** driver's ZONOS3 behaviour is still unexplained. The
earlier account — "the driver drops dispatches, so the decode produces wrong
results and the process eventually segfaults" — extrapolated from invalid
simple-path evidence and is not supported. The segfault remains real, but its
mechanism remains unknown. The corrected simple probes do not exercise the
separate ZONOS3 decode path, so a dropped dispatch there is neither proven nor
ruled out.

The open question is what the ZAC decode path does differently from the
probes' path: more Vulkan features, a different synchronisation pattern,
larger allocations, or a driver bug in a path the probes do not exercise.
Re-measuring ZONOS3 against the proprietary driver would need the same care
as the probes and must happen only on an isolated, disposable host, because a
task in **the 470 driver's close path was observed blocked** and the host
became unusable (see `INCIDENT-amdsrv-2026-12-09-nvidia-deadlock.md`). A time
bound does not cancel the outstanding work or prevent a later close-path
block.  Every run must conservatively exclude NVIDIA 470 before any timeline
submit or wait; this is a safety exclusion, not a claim that the retained
evidence identifies the exact failing signal mapping.

## Recommendation

**Do not use the NVIDIA proprietary Vulkan path on this card** — still the
right advice, but for a narrower reason: it segfaults the ZONOS3 server.
Separately, there is an incident account of a timeline-API probe and a retained
`dmesg` record of a blocked close task on a host that became unusable.  No
retained record places the probe during the host wedge or orders or causally
links those observations.

| | Kaveri / RADV | GTX 770 / NVIDIA 470 |
|---|---|---|
| Vulkan | 1.3, conformant; simple-compute probe correctness not established | simple compute not established by the corrected probe; the ZAC decode path segfaults |
| ZONOS3 decode | 2.06 s, flat, stable | segfaults (unexplained) |
| OpenCL | 3.0 via Rusticl, bit-exact | 3.0 via NVIDIA, bit-exact |
| CUDA | n/a | sm_30 works, bit-exact |

Keep the NVIDIA driver for **CUDA only** (sm_30 works correctly, measured),
and use the Kaveri for Vulkan.

**NVK** (Mesa's open-source NVIDIA Vulkan driver) supports Kepler and is
Vulkan 1.2 conformant as of Mesa 25.2, and **nouveau** supports manual
reclocking on Kepler, which the proprietary driver does not expose usefully.
That is a configuration change, not new driver code.

For the clean-room driver project, the case is now narrower and more precise.
The earlier argument — "the proprietary driver's Vulkan compute is wrong" —
is **not established**: the original runs were invalid, and no corrected
proprietary-driver rerun is recorded. What remains is:

- the PTX ISA 7.4 ceiling, which a driver owning its own JIT lifts;
- the **function-pointer 470 HAL**, whose per-chip bodies are REA-able from the
  470 oracle but are not published as source (the 470 `.run` ships the kernel
  interface and the UVM, not `resman`);
- the per-chip **falcon/PMU firmware**. The `linux-firmware` distribution
  supplies candidate images in the standard `/lib/firmware/nvidia/gk20a`
  directory, and the Linux firmware loader is therefore a candidate route for a
  clean-room driver. **Compatibility remains unresolved**: the inventory does
  not establish which images the Kepler HAL consumes, in what order, or whether
  these exact images are compatible with the recovered 470 HAL. The
  proprietary 470 stack does not consume these files and instead carries its
  own encrypted netlists.

Those are concrete, bounded targets. "The proprietary driver drops work" is
not an established conclusion.

## Reproduction

**Run the proprietary-driver probes only on an isolated, disposable host where
a host wedge and reboot are acceptable.  Do not run them on `amdsrv` or any
other production host.**  A fenced timeout bounds only the observer's wait; it
does not cancel the submission or unblock the proprietary driver's queue, and
a close-path task can still remain blocked.  Arrange out-of-band recovery
before starting the run.

Probes in `analysis/closed-driver-470/probes/`:

```sh
# Run from the repository root. The probes read the shaders from /tmp,
# at these exact paths.
cd analysis/closed-driver-470
glslangValidator -V probes/marker.comp -o /tmp/marker.spv
glslangValidator -V probes/probe.comp  -o /tmp/probe.spv

gcc -O2 -o /tmp/coherency  probes/coherency.c -lvulkan -ldl
gcc -O2 -o /tmp/execprobe probes/execprobe.c -lvulkan -ldl

# NVIDIA 470 / GTX 770
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  /tmp/coherency 0x10de 0x1184 10      # record the corrected-probe result
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  /tmp/execprobe 0x10de 0x1184 10       # record the corrected-probe result

# Control: AMD Kaveri / RADV
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  /tmp/coherency 0x1002 0x1313 10
```

`coherency.c` and `marker.comp` are the pair that classifies a failure;
`execprobe.c` is the simpler correctness check. Both reset the command buffer
before every recording, reset the newly created unsignaled fence before the
first submit, reset it again only after a successful wait, record a
compute-shader-write to host-read memory barrier before readback, and stop
without reusing resources after a failed submit or wait. In `coherency`, a
successful submit and wait with no GPU-written value visible is reported as
**ambiguous**, not as proof that the dispatch was dropped. `execprobe` has no
independent dispatch marker: it reports mismatching output as `WRONG` and the
run as `GPU COMPUTE IS BROKEN`, without distinguishing a dropped dispatch from
a visibility failure. `coherency` exits nonzero unless every requested
iteration was correct. No corrected proprietary-driver rerun is recorded.
