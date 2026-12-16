# Incident: amdsrv (192.168.4.5) wedged during the Vulkan semaphore probe

Date: 2026-12-09
Host: `amdsrv`, `192.168.4.5`, Ubuntu 24.04.2, kernel `6.8.0-58-generic`, bare metal.
Author: this session (agent).

**Status: historical; recovered on 2026-12-10.** The host was physically
power-cycled after the incident. It returned to service, and the later
measurements in `ZONOS3_DEVICE_SELECTION.md` record the host and ZONOS3
running. This is an incident record, not current recovery guidance.

## What I did

I was running an extra confirmation around an unresolved report of NVIDIA 470
Kepler device loss in a timeline-semaphore probe sequence.  The historical
standalone sources at upstream revision `0c00a7f9`
(`analysis/closed-driver-470/probes/semtest.c` and `tlsprobe.c`) did not form
a valid timeline-signal mapping; the current follow-up sources do, but were
not used for the reported historical result.  The application probe source is
not retained here, so the timeline-specific cause remained unresolved.  The
mechanism of the ZAC-decode segfault was also unknown (see
`KEPLER_VULKAN_ROOTCAUSE.md`); this incident concerns the unbounded-wait probe
below.

`/tmp/opencode/kepler-470/semtest.c` walks the Vulkan semaphore paths in order:
plain submit, binary-semaphore signal, **binary-semaphore wait**, timeline
signal, timeline wait.

Section C submits a command buffer that waits on a binary semaphore that is
**never signalled**, and then calls `vkQueueWaitIdle()`.

```c
VkSubmitInfo si3 = { ... };
si3.waitSemaphoreCount = 1;
si3.pWaitSemaphores = &bsem2;      /* never signalled */
qs(queue, 1, &si3, VK_NULL_HANDLE);
qwi(queue);                         /* vkQueueWaitIdle: NO timeout parameter */
```

`vkQueueWaitIdle` takes no timeout (`typedef VkResult (VKAPI_PTR *PFN_vkQueueWaitIdle)(VkQueue queue);`),
so the wait is unbounded by construction. The submitted work can never retire.

## Observed failure and causal hypothesis

1. The submitted work was specified to wait forever on a semaphore that was
   never signalled, followed by an unbounded `vkQueueWaitIdle`.  Such work can
   remain outstanding, but the first incident retained no queue or task stack
   showing its runtime state.
2. The host stopped answering on the network while it remained powered, and the
   user observed a high fan that continued running.  No retained clock or power
   telemetry proves that the GPU stayed in P0 at full clocks, so the fan is an
   observation consistent with the blocked-work hypothesis rather than proof of
   its cause.
3. **Hypothesis, not an established first-incident observation:** the 470 driver
   may have retained internal RM/UVM channel locks while the submission was
   outstanding, and other driver clients such as `nvidia-smi`,
   `dockerd`'s NVIDIA runtime hook, or anything opening `/dev/nvidia*` may then
   have blocked behind them.  The retained first-incident records contain no
   stacks or lock identities that confirm this chain.

The repository's `AGENTS.md` separately records a wedged-driver host outage
on `geodd03`, where a normal reboot may hang because systemd cannot stop a
session holding the driver.  For this `amdsrv` incident, the retained evidence
establishes the host outage but not that a wedged NVIDIA driver caused it;
that remains the hypothesis above.  Both records motivate avoiding unbounded
waits on a closed driver.

## What I should have done differently

- **Never used an unbounded wait in a probe.** `vkQueueWaitIdle` has no timeout;
  I should have used a fence with a finite timeout, or omitted section C
  entirely.  The information it was meant to give—whether the NVIDIA driver's
  binary-semaphore wait works—was not established by any retained valid NVIDIA
  result.  RADV runs describe a different driver and cannot answer that
  question; the earlier RADV multi-cycle results were also withdrawn.
- **Kept the final confirmation run off the box that was already known to be
  fragile.** The investigation had an unresolved report of device loss around
  the timeline-API probes, but no retained run record identifies that run or
  its signal mapping. No blocked close path had yet been observed; that later
  observation belongs to the second incident. The extra `semtest` matrix added
  little and carried the whole risk.
- **Never submitted work that waited on a semaphore which was never
  signalled.** A fenced, timed wait bounds only the observer's wait. It does
  not cancel the submission or prevent the queue from remaining blocked.
  Section C should have been omitted; if it is essential to a diagnostic,
  run it only on an isolated, sacrificial host that can be power-cycled.

## Recovery

At the time of the incident, nothing was available to me remotely:

- `ping`/`ssh` to `192.168.4.5` failed ("No route to host"), and the ARP entry
  was `FAILED`. The machine was powered (fan running) but the network stack
  was not answering.
- The local network was healthy: `192.168.4.4` and `192.168.4.6` both
  responded, and `192.168.5.1/22` covers the `192.168.4.0/24` range, so this
  was the target host itself, not a routing problem.
- No BMC/IPMI was available: port 623 was refused or unreachable on every
  address tried. `ipmitool` was not installed locally either.
- The host was not a local guest: `virsh list --all` showed only shut-off
  macOS, Windows, and Windows 7 guests.
- `192.168.4.4` refused SSH with a **host-key mismatch** (its RSA key had
  changed versus the one in `known_hosts`). I did not bypass that check.

The host was physically power-cycled on **2026-12-10**. It returned to
service; `ZONOS3_DEVICE_SELECTION.md` records the subsequent Kaveri/RADV runs
and the final host state. The blocked userspace submission did not persist
across that power cycle.

## Observed state after recovery

- The GRUB cmdline from this session persisted:
  `radeon.cik_support=0 radeon.si_support=0 amdgpu.cik_support=1 amdgpu.si_support=1`,
  so the AMD iGPU returned on `amdgpu` with RADV Vulkan 1.3 and Rusticl
  OpenCL 3.0.
- Docker containers, `ollama`, `netdata`, and the other services returned; the
  later ZONOS3 measurements show the workload running on the Kaveri.
- **Do not use the proprietary NVIDIA Vulkan path on this card.** A
  driver-identity capability gate can prevent the patched application's
  timeline-submit probe before it issues that submit.  It cannot prevent the
  standalone `semtest.c` section C binary-semaphore wait on an unsignalled
  semaphore, nor make the driver's already-observed blocked close path safe.
  Keep ZONOS3 on the Kaveri/RADV path. See
  `INCIDENT-amdsrv-2026-12-09-nvidia-deadlock.md` and
  `KEPLER_VULKAN_ROOTCAUSE.md`.

## Prevention

- Any probe against a closed driver must use only **fenced, time-bounded**
  waits and must not create work whose prerequisites can never be met.
  `vkQueueWaitIdle` and `vkDeviceWaitIdle` are unbounded and are not safe on
  a driver that can mis-handle a wait. A fence timeout bounds the wait; it
  does not cancel the submission or unblock the queue.
- The probe suite now lives in `/tmp/opencode/kepler-470/` with this caveat
  recorded; `semtest.c` section C is disabled by default and must not be
  enabled on the production host.
- The general lesson for the driver project: a closed driver's Vulkan
  implementation can wedge the whole machine, and the same applies to the
  clean-room driver's own wait paths. Wait handling needs to be bounded and
  timeout-based by construction.
