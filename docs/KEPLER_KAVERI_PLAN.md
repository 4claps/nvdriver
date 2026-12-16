# Kepler (GTX 770) + Kaveri APU — findings and plan

Target host: `192.168.4.5` (`amdsrv`), Ubuntu 24.04.2, kernel `6.8.0-58-generic`, bare metal.
Reference project: `nvdriver` (`nvidia_rs.ko`) at `/mnt/build/src/github/nvdriver`.

All facts below were measured on the target host on 2026-12-09, not inferred.
Upstream status was rechecked on 2026-12-16 against `master` at `0bf821c5`.
Merged #1238/#1608 recover Kepler metadata only; upstream still has no Kepler
admission, HAL port, or runtime path.

---

## 1. Hardware inventory

| | GPU 0 | GPU 1 |
|---|---|---|
| Device | NVIDIA GeForce GTX 770 | AMD Radeon R7 Graphics |
| PCI | `01:00.0` `10de:1184` (GK104) | `00:01.0` `1002:1313` (Kaveri) |
| Arch | Kepler GK104, **sm_30** | GCN1.1 CIK, **gfx7** |
| CPU | — | AMD A10-7700K, 4C+6G (6 CUs) |

The host also has an AMD A10-7700K APU whose iGPU is `00:01.0`. There is no discrete AMD GPU.

## 2. Driver state before this work

```
card0 -> simple-framebuffer
card1 -> radeon        <-- AMD iGPU on the LEGACY driver, not amdgpu
card2 -> nvidia        <-- GTX 770, proprietary 470.256.02
```

- NVIDIA: `470.256.02`, kernel `6.8.0-58-generic`, `libcuda.so.1 -> 470.256.02`.
- AMD: `amdgpu` module was **loaded but bound to nothing**; `radeon` owned the iGPU.
  `amdgpu.cik_support` existed and `CONFIG_DRM_AMDGPU_CIK=y` was already built.
- No NVIDIA Vulkan ICD, no NVIDIA GL libraries, no Rusticl, Mesa 24.2.8.
- No `render` group membership for `budvar`, so `/dev/dri/renderD*` was inaccessible.

## 3. What was changed on the target host

1. `usermod -aG render budvar`.
2. `apt install mesa-vulkan-drivers mesa-opencl-icd libnvidia-gl-470` (Mesa 25.2.8, Rusticl, NVIDIA Vulkan ICD).
3. CUDA 10.2 toolkit from the `ubuntu1804` NVIDIA repo (`cuda-nvcc-10-2`, `cuda-cudart-10-2`,
   `cuda-cudart-dev-10-2`, `cuda-nvprune-10-2`) + `clang` as host compiler.
4. GRUB: `radeon.cik_support=0 radeon.si_support=0 amdgpu.cik_support=1 amdgpu.si_support=1`.
   Backup: `/etc/default/grub.bak-<date>`.
5. Rebooted. Verified all services returned (ollama, docker + 14 containers, netdata).

Result: `card1 -> nvidia`, `card2 -> amdgpu`. The iGPU is now on the modern driver.

## 4. Verified functional outcomes

### 4.1 Vulkan (was missing on BOTH GPUs)

```
GPU0: NVIDIA GeForce GTX 770   apiVersion 1.2.175  driver 470.256.02  DRIVER_ID_NVIDIA_PROPRIETARY
GPU1: AMD Radeon R7 Graphics (RADV KAVERI)  apiVersion 1.3.318  Mesa 25.2.8  conformance 1.4.0.0
GPU2: llvmpipe (CPU fallback)
```

The AMD iGPU is now Vulkan 1.3 conformant. Upstream RADV supports GFX6-7 since Mesa 24.3/25.x.

### 4.2 OpenCL 3.0 (was missing on the AMD iGPU)

```
[NVIDIA CUDA] NVIDIA GeForce GTX 770: CUs=8  vector-add -> PASS
[rusticl]    AMD Radeon R7 Graphics (radeonsi, kaveri, ACO): CUs=6  vector-add -> PASS
```

Both execute a real kernel and produce bit-exact results (probe: `/tmp/clprobe.c`).

### 4.3 CUDA on sm_30 (the GTX 770)

Two independent paths both **PASS**:

- Prebuilt cubin: `ptxas -arch=sm_30` (CUDA 10.2) -> `cuModuleLoad` -> execute -> PASS.
- Driver JIT: `cuModuleLoadDataEx` on PTX -> driver compiles at runtime -> execute -> PASS.

Device reported by the driver: `compute capability: 3.0  SMs: 8  clock: 1124 MHz  mem: 1995 MiB`.

## 5. The measured CUDA ceiling (this is the key constraint)

CUDA support for sm_30 has two independent limits. Both were measured, not guessed.

### 5.1 Offline assembler ceiling: ptxas can target sm_30

CUDA 10.2's `ptxas --gpu-name` lists `sm_30`, `sm_32`, `sm_35`, `sm_37`, ... and
`ptxas -arch=sm_30` successfully assembles a cubin. CUDA 11.0 removed sm_30/sm_32 from
the toolkit entirely, so **CUDA 10.2 is the last toolkit that can emit sm_30 SASS**.

### 5.2 Driver JIT ceiling: PTX ISA 7.4

The 470 driver's embedded JIT accepts PTX ISA up to **7.4** and rejects newer:

| PTX ISA | Result |
|---|---|
| 6.3, 7.0, 7.1, 7.2, 7.3, **7.4** | JIT OK, kernel PASS |
| **7.5, 7.6, 7.7, 7.8, 8.3** | `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (222) "unsupported toolchain" |

PTX ISA 7.4 == CUDA 11.4, exactly the CUDA version `nvidia-smi` advertises.

### 5.3 What this means for "update to a newer CUDA"

- The **driver API** is already CUDA 11.4 and cannot go higher on this branch (470 is the
  final Kepler branch; NVIDIA EOL'd it in Sept 2024, and Ubuntu retired the DKMS package).
- The **toolkit** can compile sm_30 only with CUDA <= 10.2.
- A **newer CUDA userspace** (11.5+, 12.x) would need to JIT PTX ISA >= 7.5, which the
  470 driver refuses. So CUDA 11.5/12.x on this card is not reachable by swapping
  userspace alone.
- **What is reachable today:** CUDA 10.2 toolkit for sm_30 SASS, plus PTX JIT up to ISA 7.4.
  CUDA 11.x-era *applications* that embed PTX <= 7.4 also work.

### 5.4 Toolchain friction on Ubuntu 24.04 (already solved)

CUDA 10.2's `cicc` frontend cannot parse GCC 13's C++17 headers, and its host compiler
check rejects gcc > 8 and clang >= 9. Two workarounds are in place:

- `host_config.h` guards relaxed (backup at `host_config.h.orig`):
  `__GNUC__ > 13` and `__clang_major__ >= 19`.
- Even then, `nvcc` front-end still fails on GCC 13 headers. The working path is
  **hand-written PTX + `ptxas` + the CUDA Driver API** (plain C, system gcc, no cicc).
  Working assets: `/tmp/vadd.ptx`, `/tmp/sm30driver.c`.

## 6. Answers to the specific questions asked

### "Can we not update it to use a newer CUDA version, even if not all features are supported?"

Partly, and the boundary is now measured rather than assumed:

- **Driver API**: already 11.4 (the maximum this branch can offer). No newer branch supports
  Kepler at all.
- **Toolkit**: CUDA 10.2 is the latest toolkit that can emit `sm_30` SASS; CUDA
  11.0 deleted `sm_30`/`sm_32`.
- **JIT**: the driver compiles PTX up to ISA 7.4. Anything newer is refused with error 222.

So "newer CUDA" for the GTX 770 tops out at **CUDA 10.2 SASS + PTX ISA 7.4 JIT**. Going
beyond that requires *replacing the driver* (see 7.2), because the ceiling is enforced by
the closed driver's embedded JIT compiler, not by the GPU.

### "Can we find a Windows driver with support and REA it to enhance the open-source driver?"

For the **AMD** half this is the wrong tool, and the reasoning matters:

- The open-source stack is *ahead* of Windows here, not behind. AMD's Windows Vulkan driver
  requires GCN3+ (Polaris/Vega era); Linux RADV supports GFX6-7 and is Vulkan 1.3 conformant
  on Kaveri. There is no Windows capability to port back.
- The iGPU's problem was never missing driver code. It was one kernel parameter. Upstream
  itself made this exact change in Linux 6.19/7.1 (CIK APUs default to amdgpu).
- Better oracle if an AMD parity oracle is wanted: **AMDVLK v-2021.Q2.5 and older** does
  support pre-Polaris hardware, and it is open source. Use that rather than REA.

For the **NVIDIA** half, REA is exactly right, but the target must be the **470** driver, not
a Windows build:

- The closed `580` oracle contains **no Kepler runtime or HAL** to port, so
  "porting 470 to 580" is impossible by construction.  Upstream nvdriver now
  contains Kepler metadata and fail-closed helpers from #1238/#1608, but no
  Kepler behavior or admission; there is still nothing in the 580 oracle from
  which to derive that behavior.
- The 470 Linux module is the correct oracle and it is fully analyzable: copied to
  `/tmp/opencode/kepler-470/nvidia.ko`, ELF64 relocatable, **not stripped**,
  **38,640** `_nv*rm` symbols, REA `inspect_kernel_module` parses it cleanly.
- REA's own `modinfo` parse of that module confirms it is the 470.256.02 build
  (e.g. `firmware=nvidia/470.256.02/gsp.bin`).

### "If we REA it and understand it, can't we port it to the 580 driver, or improve nouveau?"

- **Port to 580**: impossible, as above — the closed 580 oracle has no Kepler
  runtime behavior to port.  The merged metadata recovery does not change that
  boundary.
- **Improve nouveau**: this is the *real* open-source path and it is already working
  upstream. NVK supports Kepler and is Vulkan 1.2 conformant as of Mesa 25.2; the nouveau
  ICD is present on the target host. NVK is capped at Vulkan 1.2 for Kepler because the
  hardware lacks `vulkanMemoryModel`. Kepler also supports manual reclocking under nouveau
  (unlike Maxwell+ where firmware is signed), so nouveau is genuinely viable on this card.
- **The nvdriver-style answer** is a third option: add a Kepler target to *this* project,
  using 470 as the parity oracle. See 7.2.

## 7. Recommended plan

### 7.1 Immediate wins already banked

Vulkan 1.3 on the AMD iGPU, Vulkan 1.2 on the GTX 770, OpenCL 3.0 on both, CUDA sm_30
working with a measured JIT ceiling. No new driver code required.

### 7.2 The nvdriver methodology applied to Kepler (the real project)

The project's 7-step REA-first loop applies to the GTX 770 if the oracle is **470.256.02**
instead of 580.178.04. Evidence that this is tractable:

- The 470 module is unstripped with 38,640 `_nv*rm` symbol entries (38,565
  unique names) — the same REA workflow applies.
- **2,180 of this repo's 4,542 `_nv*rm` names also exist in the 470 module.**
  This is a symbol-name overlap, not a class-ID comparison. The 470-only
  delta is 36,385 symbol names; the actual Kepler class IDs are recovered
  separately from the class tables and UVM sources.
- The 470 module contains **no GMCAPI/GSP-RM** (0 hits for `gmcapi`), i.e. it is the
  pre-GSP legacy-RM architecture. That means Kepler needs a *legacy* profile, not the
  GSP-RM path, and it cannot reuse the 580 GSP-RM profile machinery
  (`src/nvidia/src/profile/v615_71_09`, `v620_85_02`, `v621_73_03`).

Remaining work after the recovered RM-control catalogue, in the project's own
style:

1. **Recovered evidence committed; operator prerequisite remains.**  The
   recovered evidence is committed in `analysis/closed-driver-470/`.  The 470
   module itself is an untracked proprietary artifact absent from a fresh
   checkout, so an operator must obtain it separately and create the local REA
   project before reproducing the analysis.
2. **RM-control catalogue complete; per-chip media mapping remains.**  The
   470 RM-control table and primary-role per-chip class DB are generated
   alongside the existing `tools/build_parity_ledger.py` flow.  The 470 oracle
   yields 216 resource rows, 108 internal class definitions, 49 exporting
   classes, and 1,633 exported methods in
   `analysis/closed-driver-470/evidence/Kepler470RmControlCatalogue.txt`.
   The per-chip compute, graphics, channel, and copy sets are recovered for
   tuple-table chips, but media-class per-chip mapping remains unfinished;
   complete that mapping before relying on the per-chip class DB.  None of this
   admits Kepler or authorizes live hardware work.
3. Add a `v470_256_02` driver profile with an `Abi::R470` legacy-RM variant.
4. Port the complete Kepler HAL required by that profile after REA of the 470
   module's per-chip HAL bodies; do not substitute the Maxwell HAL or a partial
   subset.
5. Add the exact 470 Kepler admission path using the recovered supported-chip
   tuples. It must remain closed until the complete HAL from step 4 is present:
   there is no partial-admission bring-up path.  The recovered tuples explicitly
   cover GK104/GK106/GK107, GK110/GK110B/GK110-family, and GK208B/GK208.  A
   Tesla K80/GK210 target requires separate tuple, class-set, and HAL recovery;
   it is not covered merely because it is Kepler.
6. Run `tools/validate_all.sh --offline` first on a quiet tree. Do not run the
   full/live gate or touch the GPU if any offline check fails.
7. Only after the offline checks pass, run
   `NV_RS_SKIP_LIVE=0 tools/validate_all.sh`. The explicit value prevents an
   inherited skip setting from bypassing the live check, and the script now
   stops before the live test if any repeated check in the full invocation
   fails. The full gate, including the kernel-module gate (36/36) and a live
   `PASS`, must succeed.
8. Only after steps 4 and 5 are complete and that full gate passes, perform
   initial GK104 bring-up with the diagnostic checks in
   `docs/GPU_BRINGUP_GUIDE.md` (GPU information page, device minor, session
   node, and control/UVM node opens). Do **not** use `nvidia-smi` or `cuInit(0)`
   as the initial bring-up verdict: this driver does not yet publish the stock
   device ABI, so those tools can fail even on healthy bring-up.
9. Implement and publish the stock device-ABI compatibility required by stock
   `nvidia-smi`/`libcuda` as separate prerequisite work. Only after that ABI is
   compatible may the final step compare `nvidia-smi` against stock 470.

Value delivered: a maintained, open driver for the last Kepler generation, with CUDA
support that outlives NVIDIA's EOL branch — and, with the companion CUDA-userspace
JIT work described below, the option to raise the JIT ceiling (see 8).

### 7.3 What a new Kepler driver would unlock that 470 cannot

The measured PTX ISA 7.4 ceiling lives in NVIDIA's proprietary CUDA userspace
JIT (`libcuda.so`), not in the kernel module. Replacing only the kernel driver
therefore leaves the PTX-ISA ceiling unchanged. Lifting it requires separate
CUDA-userspace work: a replacement JIT, either owned by the project or
delegated to a modern LLVM/NVPTX path. Conditional on that work, the userspace
JIT could accept **PTX ISA 8.x** and lift the ISA restriction.

Even then, it does **not** make the CUDA 12 toolkit target Kepler: CUDA 12
removed `sm_30` support, so a CUDA 12 workload still needs separate compiler,
library, and toolkit work (or a custom `sm_30` toolchain). This remains the
strongest technical argument for the project beyond "keep the card alive", but
neither the PTX ISA 8.x claim nor CUDA 12 `sm_30` support follows from a
kernel-driver replacement alone.

## 8. Evidence index

- `/tmp/opencode/kepler-470/nvidia.ko` — 470.256.02 module, unstripped (source copy).
  SHA-256 of the `.ko`: `4cb77d9dfb3ce96d9d134bce21fe33007e636c5fae96a13e2d1e12f5d7ba20ac`.
- `/tmp/opencode/kepler-470/rm_syms.txt` — 38,565 unique `_nv*rm` symbols from 470.
- `/tmp/opencode/kepler-470/repo_rm.txt` — 4,542 `_nv*rm` names referenced by this repo (580).
- `/tmp/opencode/kepler-470/vadd.ptx` — hand-written sm_30 PTX kernel (JIT ceiling probe).
- `/tmp/opencode/kepler-470/sm30driver.c` — CUDA Driver API probe (cubin + JIT paths).
- `/tmp/opencode/kepler-470/clprobe.c` — OpenCL vector-add probe, both GPUs.
- Target host: `/tmp/vadd.ptx`, `/tmp/sm30driver`, `/tmp/clprobe`, `/tmp/vadd.cubin`.
- GRUB backup: `/etc/default/grub.bak-<date>` on target.
- CUDA host_config backup: `/usr/local/cuda-10.2/targets/x86_64-linux/include/crt/host_config.h.orig`.
