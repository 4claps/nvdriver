# RM control 0x0080180d (DMA_GET_CAPS): the cap byte per chip

Date: 2026-12-13. Issue #1383.

Evidence categories: `[D]` static REA of 580.178.04 (`nv-kernel.o_binary`, SHA-256 `5269a23f…`, `.text` offsets as `objdump -d` prints them); `[E]` emulation of the original instructions under Unicorn (`tools/generate_dma_caps_oracle.py`); `[P]` public NVIDIA headers (open-gpu-kernel-modules `ctrl0080dma.h`), used only for the bit names. There is no hardware observation of this control: no archived stock ioctl capture contains it.

## Handler `[D]`

`_nv022162rm` (`0x44a9c0`, `NV0080_CTRL_CMD_DMA_GET_CAPS`, 12 bytes):

1. OBJDMA = `*(GPU + 0x1fb0)`, GPU from `device+0x128 -> +0xe0`.
2. RM API lock-owner check (`_nv054248rm`); not owned -> `0x2f`.
3. `capsTblSize != 8` -> `0x1f` (`INVALID_ARGUMENT`), table untouched.
4. `_nv052705rm(params + 4, 0, 8)` clears the table.
5. Byte 0 gets one bit per OBJDMA flag:

| Flag | Bit | `[P]` name |
|---|---|---|
| +0x12d | `0x01` | `32BIT_POINTER_ENFORCED` |
| +0x12a | `0x04` | `SHADER_ACCESS_SUPPORTED` |
| +0x12b | `0x08` | `SPARSE_VIRTUAL_SUPPORTED` |
| +0x12f | `0x10` | `MULTIPLE_VA_SPACES_SUPPORTED` |

Steps 2-4 were already in nvdriver (`dev_dma_get_caps`) and are unchanged.

## Writers of the four flags `[D]`

- **Constructor.** `_nv006808rm` allocates the 0x138-byte OBJDMA, clears all of it (`_nv052705rm(obj, 0, 0x138)` at `0xbb1903`), and calls the property initializer `_nv005860rm` (`0xbb17b0`) at `0xbb1a21`.
- **Property initializer** `_nv005860rm(obj, chip, runtime)`. Chip index = u16 at `chip+0x10`; `group = index >> 5`, `bit = index & 0x1f`.
  - Group 0: +0x12a = bit of `0x1f000000`; +0x12b = 1 if the bit is in `0xfc000000`, else 0; +0x12d = 1 if the bit is in `0xff000000` (else left at 0); +0x12f = 1.
  - Group 1: +0x12a = 0; +0x12b = bit of `0xf9f8ffef`; +0x12d = 1 only when +0x12b = 1; +0x12f = 1.
  - Group 2: as group 1 with mask `0xfe6`.
  - Group 3 and above: +0x12a = 0, +0x12b = 0, +0x12f = 1.
  - (+0x12e is also set, from `0x1c000000` in group 0; the handler does not read it.)
- **Registry.** `_nv026097rm` (`0x44b980`) reads `RMMmuMemoryMap`: value 1 -> +0x12d = 0, value 2 -> +0x12d = 1 (both also set +0x128). Without the key, nothing changes. nvdriver does not model this key.
- **No other writer.** All byte stores to displacements 0x12a, 0x12b, 0x12d and 0x12f in `.text` were listed: 28 sites in 14 functions. Apart from the two above, each one writes a different object:
  - `_nv005815rm`: the property initializer of a 0xb58-byte object.
  - `_nv021801rm`, `_nv024898rm`: the object at GPU+0x20d0.
  - `_nv019083rm`: GPU+0x20f8.
  - `_nv021802rm`, `_nv049934rm`: objects with fields past 0x138 (+0xa9d, +0x120..0x125 copies).
  - `_nv020150rm`, `_nv020152rm`, `_nv020153rm`: register tables (`movl $reg, off` / `movb $0, off+0xd`).
  - `_nv037435rm`: the VBIOS BIT parser.
  - `_nv050054rm`: a lookup result with type byte 0xb.
  - `_nv042634rm`: a property object that its callers (`_nv057225rm`) reach through +0x1b8.

## Values `[E]`

`tools/generate_dma_caps_oracle.py` runs `_nv005860rm` on a zeroed object and then `_nv022162rm`, for chip indices 0..=127. The output is `src/nvidia/src/rmapi/dma_caps_vectors.rs`.

| Chip index | Chips (from `legacy_hal_data.rs`) | Byte 0 |
|---|---|---|
| `0x18`, `0x19` | GM107, GM108 | `0x15` |
| `0x1a`..`0x1c` | GM200, GM204, GM206 | `0x1d` |
| `0x1d`..`0x22` | GP100, GP102, GP104, GP106, GP107, GP108 | `0x19` |
| `0x23` | GV100 | `0x19` |

The status is OK and bytes 1-7 are 0 for every index.

- GV100's `0x19` is the value nvdriver already returned. It came from the mocked GV100 object in `tools/mock_gv100_diff.py`.
- The sparse bit agrees with the MMU format capabilities already in the tree: `mmu_v1::supports_sparse` is false on GM107/GM108 (`_nv040750rm`) and true on GM20x (`_nv040752rm`), and `ChipProfile::supports_sparse` is false only on GM107/GM108.
- Until this change, nvdriver told GM107/GM108 clients that sparse virtual memory was supported, while its own `mmu_v1::encode_sparse_pte` returns `NOT_SUPPORTED` on those chips.

## Change

- `ctrl_ext::dma_caps(chip_index)` builds byte 0 as above, for any index.
- `dev_dma_get_caps` takes the byte as an argument.
- The Device control path uses the GPU's chip index. It finds it from the PMC_BOOT_0 architecture and implementation through the existing Maxwell/Pascal chip profiles (`GpuFacts::maxwell_pascal_chip_index`).
- Everything else uses chip index `0x23` (GV100) and so keeps the earlier reply, `0x19`. This covers: GV100, Tegra parts, GSP-RM chips, and calls without GPU facts.
- Effect: GM107/GM108 now answer `0x15` and GM20x `0x1d`. Pascal and GV100 do not change.

## Not covered

- The `RMMmuMemoryMap` registry override of +0x12d.
- Chip indices of Tegra parts and of GSP-RM chips. #1160 reports that stock CPU-RM answers `0x19` on AD106M. That reply is unchanged here.
- A stock capture of `0x0080180d` on a Maxwell board (`[O]`). This needs hardware.
