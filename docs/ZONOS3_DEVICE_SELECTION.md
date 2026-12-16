# ZONOS3 on amdsrv: device selection and the AMD recommendation

Date: 2026-12-10
Host: `amdsrv`, `192.168.4.5`.

## Short answer

**Yes, leave ZONOS3 on the AMD Kaveri.** It is the only device on this host that
completes the workload quickly and with stable timings:

| | ZAC decode | Growth | Stable |
|---|---|---|---|
| CPU baseline | RTF 2.26 | flat | yes |
| **AMD Kaveri / RADV** | **RTF ~0.75 end-to-end, 1.71-2.09 s per warmup decode** | **flat** | **yes** |
| GTX 770 / NVIDIA 470 | 5.11 s, 7.11 s, 9.11 s, 11.12 s | +2.00 s/iteration | no, segfaults (unexplained) |
| GTX 770 / Mesa NVK | 31.7 s | flat | yes, but 15x slower than the Kaveri |

**Correction (2026-12-14).** An earlier version of this document said the
GTX 770's proprietary Vulkan path is "**wrong**, not merely slow: it drops
compute dispatches while reporting success".  That result could have come from
the probes, which reused a signalled fence without resetting it, so the host
readback could have raced the dispatch.  No retained run record establishes
that cause.  A subsequent correction claimed that the simple path was correct
based on 10/10 runs, but those runs also reused a command
buffer without returning it to the initial state; the command pool lacked
`VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`, and no
`vkResetCommandBuffer` call was made.  Both result sets are invalid Vulkan
usage.  The corrected probes reset the command buffer and fence, but no
corrected proprietary-driver rerun is recorded, so its simple-compute
correctness remains **unestablished** (`KEPLER_VULKAN_ROOTCAUSE.md`).

What is still observed is that the proprietary path **segfaults** the ZONOS3
server during the ZAC decode, with a `dmesg` segfault in
`libc`/`libGLX_nvidia`; a standalone historical timeline-API submit returned
device loss; and, separately, a cleanup/close-path task was observed blocked.
No retained record orders the standalone result and the close observation or
links them causally.  The standalone submit did not form a valid
timeline-signal mapping, and the application probe source is absent, so the
timeline-specific cause remains unresolved.  The crash is in a different code
path from the
storage-buffer dispatch the probes exercise; the corrected probes have not
been rerun and would not exercise this crash path anyway, so its mechanism is
still open.

NVK completed the same workload with stable timings but was slow, because
Kepler has 32-wide subgroups and 48 KiB of shared memory against the Kaveri's
64 and 64 KiB, which is what ggml's flash-attention tuning branches on.  The
separate simple-compute probe correctness remains unestablished pending a
corrected rerun.

## The latent failure mode that was fixed

`run-remote.sh` selected the GPU by **enumeration index**:

```sh
DEVICE="${ZONOS3_VK_DEVICE:-1}"
export GGML_VK_VISIBLE_DEVICES="$DEVICE"
```

The enumeration order depends on which drivers are present. Today:

```
0 = NVIDIA GeForce GTX 770 (470 proprietary)
1 = AMD Radeon R7 Graphics (RADV KAVERI)
2 = llvmpipe (CPU)
```

The 470 branch is EOL, so a kernel update can break its DKMS build and the
NVIDIA device disappears. The order then becomes:

```
0 = RADV KAVERI
1 = llvmpipe (CPU)
```

and `GGML_VK_VISIBLE_DEVICES=1` silently selects **llvmpipe**. ZONOS3 would
still start, still answer requests, and be roughly 20x slower, with nothing in
the log to say the GPU was not being used.

### The fix

`run-remote.sh` now selects by **PCI vendor/device id**, resolves it to the
index the Vulkan loader uses at startup, and **fails loudly** if the requested
device is absent:

```sh
DEVICE_ID="${ZONOS3_VK_DEVICE:-1002:1313}"   # 1002:1313 = Kaveri, 10de:1184 = GTX 770
...
if ! DEVICE="$(vk_index_for_id "$DEVICE_ID")"; then
    echo "zonos3: requested Vulkan device $DEVICE_ID is not present." >&2
    exit 1
fi
export GGML_VK_VISIBLE_DEVICES="$DEVICE"
```

The startup log now records what was selected:

```
zonos3: Vulkan device 1002:1313 -> index 1
zonos3: backend = Vulkan0 | AMD Radeon R7 Graphics (RADV KAVERI); loaded 190 tensors, 0.58 GiB
```

### Note on ggml's environment variable

ggml 0.27 parses `GGML_VK_VISIBLE_DEVICES` as **integer indices only**:

```cpp
std::stringstream ss(devices);
size_t tmp;
while (ss >> tmp) { ... }
```

Passing a PCI id directly does **not** parse no integers. `operator>>` for an
unsigned type stops at the first character it cannot use, so on `"10de:1184"`
it consumes the leading `10` and then fails on the colon: the device list
ends up holding the single, non-existent **index 10**, not an empty list. No
device matches, so the loader falls back to the CPU backend. That was
measured: `backend = CPU` and the decode slowed from 2.11 s to 7.09 s. Hence
the id is resolved to an index before ggml sees it.

```cpp
// "10de:1184" -> one parsed value: 10, then the stream fails on ':'.
std::stringstream ss("10de:1184");
size_t tmp;
while (ss >> tmp) { /* tmp == 10 */ }
```

### Verification

| State | Enumeration | Old (`=1`) | New (id-based) |
|---|---|---|---|
| Normal | NVIDIA, RADV, llvmpipe | RADV (index 1) | **RADV** -> index 1 |
| NVIDIA ICD removed | RADV, llvmpipe | **llvmpipe (CPU)** | **RADV** -> index 0 |

Measured in the degraded state with the NVIDIA module unloaded *and* its ICD
removed: `zonos3: Vulkan device 1002:1313 -> index 0`, backend RADV, decode
flat at 2.07, 2.07, 2.08, 2.12 s.

### Using the 770 deliberately

`./run-remote.sh --gtx770` selects `10de:1184` and `--kav` selects
`1002:1313`.

Running the 770 through **NVK** needs two things, and both are required --
disabling the proprietary ICD alone is not enough, because the proprietary
kernel modules still own the card and the loader would still offer its ICD:

```sh
# 1. Let nouveau own the card: the nvidia modules must not claim it.
sudo modprobe -r nvidia_uvm nvidia_modeset nvidia_drm nvidia

# 2. nouveau's dependencies must be loaded first on this kernel, or insmod
#    nouveau fails with "Unknown symbol in module".
sudo modprobe drm_gpuvm
sudo modprobe mxm-wmi
sudo insmod "$(modinfo -F filename nouveau)"   # modprobe nouveau fails on this host

# 3. Use NVK rather than the proprietary ICD.  Scope the override to this
#    command so a later Kaveri run can still discover RADV.
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nouveau_icd.json \
  ./run-remote.sh --gtx770
```

`modprobe nouveau` fails on this host with
`could not find module by name='off'`; that is a kmod alias-expansion quirk
unrelated to nouveau, and `insmod` with the real path works.

Note that nouveau takes over the console framebuffer, so it cannot be unloaded
without a reboot. Plan the switch accordingly; the full procedure is in
`KEPLER_NVK_SWITCH.md`.

## Final host state

```
card0 -> simple-framebuffer
card1 -> nvidia        (470.256.02, CUDA only in practice)
card2 -> amdgpu        (RADV Kaveri, Vulkan 1.3 + Rusticl OpenCL 3.0)
```

ZONOS3 on the Kaveri: `{"status":"ok"}`, 134 voices, decode 1.71-2.09 s flat.
This records request completion and timing; no comparison of the generated
output with an expected result is retained.

## Unrelated: minio is in a restart loop

`minio` has restarted 45 times with
`Unable to validate credentials inherited from the shell environment`. The
container sets both `MINIO_ROOT_USER`/`MINIO_ROOT_PASSWORD` **and** the
`*_FILE` variants (`MINIO_ROOT_USER_FILE`, `MINIO_ROOT_PASSWORD_FILE`,
`MINIO_ACCESS_KEY_FILE`, `MINIO_SECRET_KEY_FILE`), which minio rejects as a
conflict. This is a configuration problem in the container definition, not a
consequence of the driver work or the reboots. It was left alone because
fixing it means choosing which credential source wins, which is the user's
call.
