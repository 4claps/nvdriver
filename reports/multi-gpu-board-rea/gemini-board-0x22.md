# `#1251` `MULTI_GPU_BOARD` (`NV2080_CTRL_GPU_INFO_INDEX_GEMINI_BOARD` `0x22`) — Closed-RM `580.178.04` REA

- **Binary (`[D]`):** closed NVIDIA `580.178.04` `nv-kernel.o_binary` (`SHA-256: 5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`; `.text` `foff=0x40`, `.rodata` `foff=0x101d6a0`).
- **Open-source comparison:** `open-gpu-kernel-modules` `580.178.04` `chipset_pcie.c` (`gpuDevIdIsMultiGpuBoard` / `gpuIsMultiGpuBoard`) and `subdevice_ctrl_gpu_kernel.c` (`NV2080_CTRL_GPU_INFO_INDEX_GEMINI_BOARD`).

## `[D]` Closed-RM Call Chain

1. **`NV2080_CTRL_CMD_GPU_GET_INFO_V2` (`0x20800102`) & `_INFO` (`0x20800101`):**
   - `_nv057817rm` (`st=0x5c94d0, sz=0xe, foff=0x5c9510`) sets `edx = 1` and tail-jumps to `_nv029324rm` (`st=0x5c79e0, sz=0x1906, foff=0x5c7a20`).
   - Inside `_nv029324rm`, case `0x22` (`0x5c7f00 -> 0x5c89f0`) reads `byte [r13 + 0x91a]` (`PDB_PROP_GPU_IS_GEMINI`) and stores `(flag != 0) as u32` directly into `gpuInfoList[i].data` on CPU-RM without setting the GSP forwarding flag (`[rbp + 0x1b]`).

2. **`multiGpuBoards[]` table (`.rodata+0x4c3d360..0x4c3d390`, `foff=0x5c5aa00..0x5c5aa30`):**
   - Two 24-byte `NV_MULTI_GPU_BOARD_CONFIGS` structs (`gpuDevIds[4]: u16`, `gpuSubVenIds[4]: u16`, `gpuSubDevIds[4]: u16`):
     - Entry 0 (`ro+0x4c3d360`): `gpuDevIds = [0x1789, 0x13bd, 0x13f2, 0x0]`, `gpuSubVenIds = [0, 0, 0, 0]`, `gpuSubDevIds = [0, 0, 0, 0]`.
     - Entry 1 (`ro+0x4c3d378`): `gpuDevIds = [0x25b6, 0x0, 0x0, 0x0]`, `gpuSubVenIds = [0x10de, 0x0, 0x0, 0x0]`, `gpuSubDevIds = [0x14a9, 0x0, 0x0, 0x0]`.

3. **`_nv030300rm` (`st=0x82660, sz=0xa9, foff=0x826a0`, `gpuDevIdIsMultiGpuBoard`):**
   - Walks `[.rodata+0x4c3d360, .rodata+0x4c3d390)` in 24-byte entries and up to 4 non-zero `u16` slots per entry.
   - When `subVenIds[k] == 0 || subDevIds[k] == 0` (`bInvalidSubIds`), matches `gpuDevIds[k] == gpuDevId` regardless of subsystem IDs (`0x8267b..0x82689`, `0x826ad..0x826c0`).
   - Otherwise requires exact `(gpuDevId, gpuSubVenId, gpuSubDevId)` match (`0x826f0..0x82707`).

4. **`_nv019486rm` (`st=0x86bc0, sz=0xd12, foff=0x86c00`, called by `_nv019457rm` `st=0x878e0, sz=0x5e`):**
   - Upstream bridge check (`0x86ee0..0x86f6f`, `0x87468..0x8749d`): inspects `dword [r14] == 3` (`BC_RES_PLX_PEX8747`) and copies `byte [r14 + 0x48]` (`bIsGemini`) to `byte [rbx + 0x93d]`.
   - Multi-GPU determination (`0x870cf..0x8710f`): if `byte [[rbp + 0x10] + 0x4b] == 0` and either `byte [rbx + 0x93d] != 0` or `_nv030300rm(u16([rbx + 0xcee]), u16([rbx + 0xcf4]), u16([rbx + 0xcf4] >> 16))` is true, invokes `_nv031510rm` (`st=0x3a3d0, sz=0x114, foff=0x3a410`) and sets `byte [rbx + 0x91a] = 1`.
   - `_nv031510rm` scans upstream bridges (`0x10de` `0x05bx`/`0x01b3`, `0x10b5` masked `0x8700`, `0x11f8` masked `0x8500`/`0x4000`, `0x15b3` `0x1976`) and stores the shared `boardId` at `[rbx + 0xca8]`.

5. **Open-RM vs Closed-RM difference:**
   - Open-RM `580.178.04` `chipset_pcie.c` omitted entry 0 (`[0x1789, 0x13bd, 0x13f2]`) from `multiGpuBoards[]`, leaving only `0x25b6` (`10de:14a9`). Closed `580.178.04` retains entry 0 so Tesla M10 (`0x13bd`) and Tesla M60 (`0x13f2`) match directly via `multiGpuBoards[]` even without PEX 8747 BAR0 MMIO.

## `[O]` Hardware Observations

- **Tesla M10 (`0000:08:00.0`, behind PLX PEX 8747 `0000:03:00.0` `10b5:8747`):** PCI ID `10de:13bd`, subsystem `10de:1160`; matches `multiGpuBoards[]` entry 0 (`0x13bd`).
  - Stock `580.178.04`: `CLOCK_RATE` (13) = `1032500`, `MEMORY_CLOCK_RATE` (36) = `2600000`, `MULTI_GPU_BOARD` (84) = `1`.
  - Unmodified `upstream/master` (`6a82d2f0`): `13 = 1032500`, `36 = 2600000`, `84 = 0`.
  - This branch: `13 = 1032500`, `36 = 2600000`, `84 = 1` (`Xid/DMAR = 0`, restore + stock round-trip probe passed).
- **Quadro K1200 (`0000:0a:00.0`, GM107GL negative control):** PCI ID `10de:13bc`, subsystem `10de:1140`; not in `multiGpuBoards[]`.
  - Stock `580.178.04`: `13 = 1032500`, `36 = 2505000`, `84 = 0`.
  - Unmodified `upstream/master` (`6a82d2f0`): `13 = 1032500`, `36 = 2505000`, `84 = 0`.
  - This branch: `13 = 1032500`, `36 = 2505000`, `84 = 0` (`Xid/DMAR = 0`, restore + stock round-trip probe passed).
