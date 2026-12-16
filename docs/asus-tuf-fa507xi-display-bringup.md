# ASUS TUF A15 FA507XI dGPU-Only / MUX Display Bring-Up Checklist

Offline preparation checklist for dGPU-only / MUX display testing on the ASUS TUF A15 FA507XI.
Do **not** invent hardware values; fill `TBD` entries only from an attended stock baseline.

## Fixed Identifiers

- **System:** ASUS laptop (the field report gives no model; `FA507XI` is this document's working name: confirm with DMI `product_name` in the stock baseline)
- **dGPU:** AD106M (`NVIDIA GeForce RTX 4070 Laptop GPU`), PCI `10de:2860` at `0000:01:00.0` (assumed address: the field report redacts host identifiers; confirm with `lspci -nn -d 10de:`)
- **Subsystem:** TBD (read it from `lspci -nnv -s 01:00.0` in the stock baseline; ASUS is `1043`, the device part is not in the field report)
- **VBIOS:** `95.06.1E.00.89`
- **Hybrid-mode panel owner (issue #716):** AMD Phoenix iGPU drives the internal panel in hybrid mode

## Safety & Preconditions

- **Never load stock `nvidia.ko` on this hybrid laptop host** (`docs/FIELD-REPORT-rtx-4070-mobile-ad106.md`: it oopsed, hung the RM lock and needed an emergency reboot). Take every "stock baseline" value below from a disposable VFIO VM (`tools/vm/run_vfio_guest.py --driver stock`) or from the host's AMD/DMI/EDID data, not from a host-bound stock driver.
- **AC power must be online** before any GPU or display test.
- Follow [AGENTS.md section 2](../AGENTS.md#2-machine-safety-rules-geodd03):
  - Check `/proc/sys/kernel/tainted` (no oops/WARN) and `ps -eo stat,comm` (no `D`-state `nv_open_q`/`nvidia`) before opening `/dev/nvidia*`.
  - Wrap every command touching `/dev/nvidia*` in a short foreground `timeout`.
  - Never reset/remove a GPU via sysfs or `setpci`, never run unconfirmed `mmiotrace`, and never run `reboot`/`shutdown`/`poweroff` from an agent.
- `tools/verify_desktop_acceptance.sh` requires a connected mode matching `EXPECTED_MODE_PATTERN` (default: any `WxH` mode; set `EXPECTED_MODE_PATTERN=3840x2160` to require 4K) on the NVIDIA DRM card (`connected_mode_present`) and exits nonzero without it. In AMD-driven hybrid mode with no display attached to NVIDIA, that check fails even when NVIDIA rendering works; use `target/desktop-gl-vk-probe` standalone for that case: pass the discovered NVIDIA render node as the positional argument (on a hybrid system `/dev/dri/renderD128`, the default, may be AMD) and always `--expect-renderer "<NVIDIA name>"` (without it the probe accepts whichever GPU, AMD or llvmpipe, renders). A probe result counts only as a `gles_result=PASS renderer=<NVIDIA name>` line (or `vk_result=PASS device=<NVIDIA name>`) together with exit status 0: a failed pixel check still prints `gles_result=FAIL renderer=NVIDIA...`, and a failed Vulkan run prints `vk_result=FAIL device=NVIDIA...`.
- Use `tools/verify_desktop_acceptance.sh` (auto-discovers `0x10de` DRM card/render node) and `tools/ioctl_capture/desktop_gl_vk_probe.c` (`--expect-renderer`; a bare run is GLES only, Vulkan needs `--only-vk` or `--with-vk`, each printing its own `gles_result=` / `vk_result=` line; require `PASS` and exit status 0, the renderer or device name alone proves nothing) to confirm NVIDIA rendering rather than AMD/llvmpipe fallback. Build the probe first: `mkdir -p target && gcc -O2 -Wall -Wextra -o target/desktop-gl-vk-probe tools/ioctl_capture/desktop_gl_vk_probe.c -ldl` (the path `verify_desktop_acceptance.sh` uses); every probe command in this document means that binary. Find the NVIDIA render node with `for n in /sys/class/drm/renderD*; do grep -qx 0x10de "$n/device/vendor" && echo "/dev/dri/${n##*/}"; done` (`<NVIDIA render node>` below).

## Display Ownership State Matrix

| State | Meaning | Required Evidence |
|---|---|---|
| `AMD-driven hybrid` | AMD Phoenix iGPU owns the internal panel; NVIDIA dGPU acts as offload/render node only. | Internal panel connector (`eDP-*`) is `connected` under `/sys/class/drm/cardN-*/status` where that DRM card's `/sys/class/drm/cardN/device/vendor` is `0x1002` (`amdgpu`); NVIDIA (`0x10de`) DRM card shows no connected internal panel; `target/desktop-gl-vk-probe <NVIDIA render node> --expect-renderer "<NVIDIA name>"` still prints `gles_result=PASS renderer=NVIDIA...` (exit 0), and `target/desktop-gl-vk-probe --only-vk --expect-renderer "<NVIDIA name>"` prints `vk_result=PASS device=NVIDIA...` (exit 0) (a render node cannot be combined with Vulkan). |
| `NVIDIA-driven internal panel` | MUX / dGPU-only mode routes the internal panel directly to `0000:01:00.0`. | Internal panel connector (`eDP-*` or `DP-*`) is `connected` under the `0x10de` DRM card and matches the attended panel baseline (same EDID as recorded in the stock baseline table below; an external `DP-*` monitor on NVIDIA while AMD drives the panel does not qualify) (`device/driver` is `nvidia` or `nvidia_rs`) with valid modes; `vulkaninfo --summary` lists the NVIDIA device and `target/desktop-gl-vk-probe <NVIDIA render node> --expect-renderer "<NVIDIA name>"` prints `gles_result=PASS` with the NVIDIA renderer and exits 0; active compositor (`gnome-shell` / Wayland) scans out via `0x10de`. |
| `unknown` | Ownership cannot be proved (ambiguous sysfs, missing DRM card, software renderer, or unverified MUX state). | Missing/unmatched `0x10de` DRM card, disconnected or absent panel connectors on both GPUs, `llvmpipe`/non-NVIDIA renderer, or incomplete sysfs/log capture. Treat as **not ready** for display bring-up until classified. |

## Stock Baseline Fields to Record

| Field | Value |
|---|---|
| Panel EDID identity | TBD (needs attended session) |
| Native timing/refresh | TBD (needs attended session) |
| Expected connector owner | TBD (needs attended session) |
| Brightness mechanism | TBD (needs attended session) |
| Recovery route back to hybrid | TBD (needs attended session) |

## Out of Scope for Remote Work (Physical Presence Required)

The following operations require hands-on physical access and are **out of scope** for unattended remote sessions:

- First MUX / dGPU-only boot (BIOS/UEFI or MUX switch reboot)
- Lid close / lid open transitions
- Charger removal / AC-to-battery transitions
- Physical external display hotplug (HDMI / USB-C DP)
- Suspend / resume (`S3` / `s2idle`)

## Smoke Tooling Coverage & Known Gaps (`tools/desktop_drm_smoke.c`, `tools/vm/run_desktop_drm_guest.py`)

- **Already covered (19 checks):** DRM open/version/caps, resources/first usable connected connector/first mode query, dumb FB + `ADDFB2`/`RMFB`, `GET_DEV_INFO`, `DMABUF`/`FENCE_SUPPORTED`, NVKMS GEM/PRIME/SEMSURF/USERMEM/CRC32/unique-id/permissions, `DRM_MODE_ATOMIC_TEST_ONLY`, atomic modeset + `DRM_MODE_PAGE_FLIP_EVENT` completion, NVKMS ioctl sequence, and guest clean `rmmod`.
- **Warning:** a successful atomic modeset in `target/desktop-drm-smoke` disables the selected CRTC afterwards and does not restore the previous state, so running it on the internal panel can leave it blank. Run it on physical hardware only with an attended recovery route (see the baseline table).
- **Selection added:** `--card <path>` and `--connector <name>` on `desktop_drm_smoke.c` (default `/dev/dri/card0` and the first usable connected connector, skipping disconnected connectors and those without modes or a usable CRTC). **NVKMS is not covered for a named card, connector or node:** NVKMS device 0 cannot be tied to a DRM node (no NVKMS ioctl reports its GPU ID), so with `--card`, `--connector` or a positional node the live NVKMS part (modeset, permission grant) is skipped with the reason on stderr; only the DRM checks run on the named node (one of them, the dmabuf re-import check, can open `/dev/nvidiactl`). A repeated `--card` or `--connector` is refused (exit 2). **Exit codes:** 0 all checks passed; 3 every DRM check passed and NVKMS was skipped by the gate (always the outcome of a fully passing named run: read the result from the individual DRM checks in the JSON); 2 bad arguments; 1 anything else, including a DRM node whose driver is not the NVIDIA one (the AMD or Intel panel of a hybrid laptop: the run stops after the version check). The bare run keeps the live part only if GET_DEV_INFO succeeded and the PCI census of NVIDIA display-class functions (vendor `0x10de`, class `0x03xxxx` in `/sys/bus/pci/devices`) was read completely and matches: no function for the virtual device (`gpu_id` 0), exactly one for a real GPU. Virtual plus one function, real plus none or two, a multi-GPU host and a PCI read error all get no live part, and an NVKMS node that cannot be opened skips the permission check. `target/desktop-gl-vk-probe <render_node>` is GBM GLES only; Vulkan needs `--only-vk` or `--with-vk` (neither takes a render node), and a failed GLES result skips Vulkan in a `--with-vk` run.
- **Remaining gaps:**
  - `check_atomic_modeset_vblank` checks the atomic CRTC disable ioctl and waits for its flip event before marking success; the later blob, framebuffer and GEM teardown ioctl results are ignored (teardown is attempted, not verified).
  - Output JSON does **not** label `virtual_display=1` vs real hardware (`run_desktop_drm_guest.py` runs with `virtual_display=1`).
  - `check_modeset_ioctl` applies the virtual DP assumptions (`ctype=0`, `sigfmt=3`, `1920x1080` at index 0) only to the virtual device (GET_DEV_INFO succeeded and answered `gpu_id == 0`; an unknown GPU ID is never treated as virtual); a real GPU is checked against its first connected connector and its own non-zero mode 0, so a failure on a real panel is a real finding, not this gap.
  - DRM path does not enumerate all connectors by default or parse raw EDID blob properties.
