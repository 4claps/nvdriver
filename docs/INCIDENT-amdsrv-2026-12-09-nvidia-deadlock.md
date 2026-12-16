# Incident 2: amdsrv NVIDIA 470 driver deadlock; ggml patch test reported

Date: 2026-12-09 (second incident on this host; see `INCIDENT-amdsrv-2026-12-09.md`
for the first).
Host: `amdsrv`, `192.168.4.5`, Ubuntu 24.04.2, kernel `6.8.0-58-generic`, bare metal.

## Summary

The incident account reports that the ggml timeline-semaphore patch was
applied and built cleanly, and that testing it on the GTX 770 was followed by
an unrecoverable **NVIDIA 470 kernel-driver** deadlock.  No application-run
log was retained, so that association is reported rather than independently
established.  The retained `dmesg` separately shows the driver's own
`nv_queue` kthread blocked on a mutex, with an uncertain, potentially stale
spinlock frame immediately above it.  The trace does **not** establish that
`nv_queue` still owned that spinlock while it blocked, or that the other
blocked tasks waited on the same mutex; several other driver tasks
nevertheless remained blocked in D state.

The retained evidence locates the hang inside the NVIDIA driver, but it does
not classify the application probe as valid or invalid Vulkan usage: that
probe's source is not retained here.  What it does establish is that the
driver's own `nv_queue` kthread became blocked in `os_acquire_mutex` inside
`nvidia.ko` and could not be recovered from userspace.  The
`rm_execute_work_item` frame above it is `?`-marked, so the exact work-item
call chain is unconfirmed.  No retained record links that blocked close task
to the reported application probe.

## Evidence

`dmesg` shows the driver's own kthread blocked in mutex acquisition; its
ownership of the mutex and of the uncertain spinlock is not established:

```
INFO: task nv_queue:2466 blocked for more than 245 seconds.
  <TASK>
  __schedule+0x27c/0x6b0
  schedule+0x33/0x110
  schedule_timeout+0x157/0x170
  ___down_common+0xfd/0x160
  __down_common+0x22/0xd0
  down+0x54/0x80
  os_acquire_mutex+0x3c/0x70 [nvidia]
  _nv035359rm+0xc/0x30 [nvidia]
  ? _nv035351rm+0x15/0x20 [nvidia]
  ? _nv036195rm+0x18d/0x1c0 [nvidia]
  ? _raw_spin_lock_irqsave+0xe/0x20      <-- uncertain spinlock frame
  ? _nv041010rm+0x60/0x280 [nvidia]
  ? rm_execute_work_item+0x56/0x120 [nvidia]
  ? os_execute_work_item+0x4a/0x70 [nvidia]
  ? _main_loop+0x7f/0x140 [nvidia]
  ? kthread+0xef/0x120
```

**Possible hypothesis: a lock-order inversion.** The `nv_queue` stack contains
an uncertain, potentially stale `_raw_spin_lock_irqsave` frame immediately
above a semaphore/mutex wait (`os_acquire_mutex` -> `down`), while other driver
tasks are also blocked in mutex acquisition.  The uncertain frame does not
establish that `nv_queue` acquired the spinlock:

```
INFO: task zonos3-server:488212 blocked for more than 122 seconds.
  os_acquire_mutex+0x3c/0x70 [nvidia]
  ... rm_cleanup_file_private -> nvidia_close_callback -> nvidia_close
  ... rm_ioctl -> nvidia_ioctl -> nvidia_frontend_unlocked_ioctl
```

Note the second stack: that task was blocked during `nvidia_close`.  The stack
does **not** show that closing the device triggered the driver-wide deadlock,
or that the close waited specifically on `nv_queue`.  It establishes only that
a close-path task was blocked concurrently with the `nv_queue` wait.

**What the stack does and does not establish.** It shows `nv_queue` blocked in
`down` and shows other driver threads blocked in mutex acquisition.  It also
contains an uncertain, potentially stale spinlock frame immediately above the
block; the `?` marker means this entry does not establish that `nv_queue`
acquired the spinlock. It does **not** identify the mutexes or establish that
the tasks wait on the same mutex. It also does **not** show that the blocked
thread still *holds* that spinlock, and it does not establish a reverse lock
order from another thread. Lock inversion is therefore one possible
explanation, but the trace does not rank it above alternative explanations. A
definitive diagnosis needs evidence of mutex identity, lock ownership, and the
acquisition order on both sides.

State after the deadlock:

```
$ ps -eo pid,stat,comm | awk '$2 ~ /D/'
  2466 D    nv_queue
467767 D    zonos3-server
488212 Ds   zonos3-server
509900 D    nvidia-smi
```

All four are in **D state** (uninterruptible sleep). They cannot be killed by a
signal. `nvidia-smi` itself hangs, and `vulkaninfo` also hangs.  The captured
traces do not show where `vulkaninfo` blocks.  The host becomes unreachable
for any work that touches the NVIDIA GPU, and `nvidia-smi`/NVML calls hang
rather than fail.

This is the same failure class the repository's `AGENTS.md` describes for
`geodd03` on 2026-11-18/19: "the original `nvidia` driver then failed its next
first open and crashed in its own cleanup path" and "Never reset a GPU through
sysfs".

## Trigger

The incident account and retained records distinguish these facts:

1. `run-remote.sh` with `ZONOS3_VK_DEVICE=0` started the server on the GTX 770.
2. The server's **first** action on the NVIDIA device was reportedly the
   patched probe: create a timeline semaphore, submit a command buffer intended
   to signal it, then `vkWaitSemaphores`.  The application probe source is not
   retained in this checkout, so its exact Vulkan signal mapping cannot be
   verified here.
3. The incident account says that application submit returned
   `VK_ERROR_DEVICE_LOST`, but no retained application-run log confirms that
   result or its signal mapping.  Separately, the historical standalone sources
   at upstream revision `0c00a7f9`
   (`analysis/closed-driver-470/probes/semtest.c` and `tlsprobe.c`) supplied
   `VkTimelineSemaphoreSubmitInfo` signal values but omitted
   `VkSubmitInfo::pSignalSemaphores` and `signalSemaphoreCount`; the
   historical `semtest.c` also reused its command buffer without resetting it.
   Their `VK_ERROR_DEVICE_LOST` results therefore do **not** establish a
   failure of timeline-signal handling or stand in for the missing
   application run.  The current probe sources in this follow-up set the signal
   count and list, reset reused resources, and stop on checked
   semaphore-creation, command-record, reset, submit, and wait failures; they
   are not the sources of the reported historical result.
4. The retained standalone `tlsprobe` timeline wait blocked for 1970.60 ms and
   returned `-4` after its malformed submit.  No retained application-run log
   confirms that the application probe performed the same wait or returned the
   same result, so that part of the application sequence remains unverified.
5. Independently, a `zonos3-server` task was observed blocked in the driver's
   cleanup/close path.  The retained sequence does not by itself prove that
   the reported application submit caused the later wait.

According to the incident account, the patch reached the operation that failed
and only then detected the failure and fell back.  Because the application
source is absent, that exact submit/wait path and detection path cannot be
independently verified here.  The retained `dmesg` confirms the blocked close
task, but not its cause or a link to timeline signalling.  The conservative
driver exclusion below does not depend on resolving those causal questions.

## Correction to the approach

A runtime probe that *uses* the operation associated with the observed device
loss cannot work safely: the probe itself reaches the operation that failed.
The capability has to be established **without** performing that operation.

Options, in order of preference:

1. **Exclude proprietary NVIDIA 470 by driver identity before any capability
   or entry-point check.** This is a conservative safety exclusion: the driver
   exposes `vkWaitSemaphores`, so an entry-point-only gate selects the timeline
   path.  The retained evidence contains a standalone historical submit/device-
   loss result and, separately, a blocked close task.  No retained record
   orders those observations or links them causally; the application account
   reports a similar submit but has no retained run log.  The identity check
   must therefore happen first and must stop the NVIDIA 470 path before any
   timeline submit or wait.
   - PCI vendor and device ID select the physical card, but do not identify
     the driver: the same GTX 770 also runs NVK. Use the driver's self-reported
     identity and version instead -- for example
     `VkPhysicalDeviceDriverProperties.driverName`, `driverInfo`, and
     `VkPhysicalDeviceProperties.driverVersion` obtained through
     `vkGetPhysicalDeviceProperties2`.
2. **Only after the identity exclusion, use non-behavioural capability
   checks for other drivers.** Use `vkGetPhysicalDeviceFeatures2` with a
   chained `VkPhysicalDeviceTimelineSemaphoreFeatures` and inspect its
   `timelineSemaphore` member. Also check the presence of the device-level
   entry points. No submit, no wait, no behavioural probe.
   - **These checks are not sufficient on their own.** On the NVIDIA 470
     driver both checks *pass*: it reports `timelineSemaphore=true` from
     `VkPhysicalDeviceTimelineSemaphoreFeatures` and it does export the
     device-level entry points. A gate built only from those two would admit
     this very driver. The identity exclusion in option 1 is therefore not
     optional for NVIDIA 470; it must precede the capability and entry-point
     checks.
3. **Do not issue a behavioural probe on the production host.** A scratch
   queue does not make an observed failing submit safe, and a fenced timeout
   only bounds the observer's wait; it neither cancels the submission nor
   unblocks the queue.  The retained evidence contains a standalone historical
   submit/device-loss result and, separately, a task blocked in the close path.
   No retained record orders those observations or establishes that the submit,
   the close wait, or their interaction caused one another.

**Conclusion: options 1 and 2, in that order, are the right fix.** The NVIDIA
470 Kepler driver must be conservatively treated as "timeline semaphores
unusable" without ever issuing a timeline submit.  This is a safety exclusion,
not a proven timeline-specific diagnosis.  The decision must therefore start
with non-behavioural driver identity and version metadata; capability and
entry-point information may be consulted only after that exclusion. On this
driver the capability information alone is not enough -- it reports
`timelineSemaphore=true` and exports the entry points -- so the driver must be
excluded by identity before those checks are consulted, and it must never
reach a timeline submit or wait.

Additional consideration for the NVIDIA case specifically: even with a correct
gate, a task in the 470 driver's `nvidia_close` path was observed blocked, so
any NVIDIA Vulkan usage on this box carries the risk of wedging the host. On
this host the NVIDIA
GPU is **not needed** — the AMD Kaveri provides RADV Vulkan 1.3 and Rusticl
OpenCL 3.0 and runs ZONOS3 faster than realtime.

## Recommended state for this host

- **Use the AMD Kaveri for Vulkan.** It works, it is faster, and it does not
  involve the closed NVIDIA driver.
- **Keep the NVIDIA driver for CUDA only** (sm_30 works, measured) and do not
  run Vulkan workloads on the GTX 770 with the 470 driver.
- If the NVIDIA Vulkan path is wanted later, it needs the *clean-room driver*,
  not the closed one. That is the argument for the Kepler target in
  `KEPLER_KAVERI_PLAN.md`: an open implementation owns its own semaphore and
  wait handling, and would not inherit this deadlock.

## Recovery

The driver deadlock was not recoverable from userspace: `nv_queue` remained in
D state and could not be signalled. The host needed a reboot to clear it. The
AMD side (`amdgpu`) was unaffected, because the deadlock was confined to
`nvidia.ko`.

## Prevention

- A capability gate must never *exercise* the capability it is gating.
- Any test that touches a closed driver must assume the driver can deadlock and
  that a failure may be unrecoverable; run it on a host whose failure you can
  absorb, and never as the last action before leaving a machine unattended.
