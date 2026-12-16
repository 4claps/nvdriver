# RM control 0x00800106 (BIF_GET_PCIE_POWER_CONTROL_MASK): the reply with no registry key

Date: 2026-12-13. Issue #1383.

Evidence categories: `[D]` static REA of 580.178.04 (`nv-kernel.o_binary`, SHA-256 `5269a23f…`, `.text` offsets as `objdump -d` prints them); `[E]` emulation of the original instructions under Unicorn (`tools/generate_pcie_power_control_oracle.py`); `[P]` public NVIDIA headers (open-gpu-kernel-modules `ctrl0080bif.h` and `nvrm_registry.h`), used only for names. There is no hardware observation of this control: no archived stock ioctl capture contains it.

## Name `[P]`

`0x00800106` is `NV0080_CTRL_CMD_BIF_GET_PCIE_POWER_CONTROL_MASK`. Its 12-byte parameter block is `pciePowerControlMask`, `pciePowerControlIdentifiedKeyOrder` and `pciePowerControlIdentifiedKeyLocation`. The 580 open-source control table names the handler `deviceCtrlCmdBifGetPciePowerControlMask`. nvdriver called the control `CMD_DEV_BIF_GET_DMA_BASE_SYSMEM_ADDR`; that public control is `0x00800103`.

`nvrm_registry.h` defines the `PCIEPowerControl` key fields: bit 0 `ENABLE`, bit 1 `OVERRIDE_RM`, bit 2 `OVERRIDE_PLATFORM`, bit 3 `TURNON_COREPOWER`, bits 5:4 `ASPM_ENABLE`, and bit 31 `NOT_IN_REGISTRY`.

## Handler `[D]`

`_nv022143rm` (`0xfb5d0`): OBJBIF = `*(GPU + 0x1e88)`, GPU from `device+0x128 -> +0xe0`. It copies the u32s at OBJBIF+0xbc8, +0xbcc and +0xbd0 to the three fields and returns OK. There is no size or lock check in the handler.

## Writer: OBJBIF StateInitLocked `_nv017792rm` `[D]`

`_nv017792rm` (`0xf8540`) is OBJBIF's StateInitLocked. It is the class method (`.rodata` vtable entry at `0x4d941a0`, engine table `class(4042, 17792)`), not a per-chip HAL slot, so every chip that runs CPU-RM with an OBJBIF runs it.

1. It calls OBJBIF HAL slot +0x1c8. A failure returns before step 3 (and fails GPU init).
2. It builds two key names from `PCIEPowerControl`: one with the chipset IDs (OBJCL+0xa8..+0xae) and one with the chipset and GPU IDs (GPU+0xcec, +0xcf4).
3. `0xf87c5`: `orb $0x80, 0xbcb(%r14)`, without a condition. This is bit 31 of +0xbc8.
4. It looks the key up under three names, in the order chipset+GPU name, chipset name, plain name. For each name it tries four sources in a fixed order. The first hit stores a u64 at +0xbcc (low dword +0xbcc = name code, high dword +0xbd0 = source code). It then jumps to `0xf87eb`, which stores the key value at +0xbc8 and so replaces bit 31.

   | Name | Code (+0xbcc) |
   |---|---|
   | `PCIEPowerControl_<chipset>_<gpu>` | 1 |
   | `PCIEPowerControl_<chipset>` | 3 |
   | `PCIEPowerControl` | 2 |

   | Source (in the order tried) | Code (+0xbd0) |
   |---|---|
   | `_nv049786rm` (OS registry read through `_nv049787rm`, with `_nv046528rm` as fallback) | 2 |
   | `_nv049668rm` (Linux build: `mov $0x56,%eax; ret`, never finds a key) | 1 |
   | `_nv049690rm` (Linux build: `mov $0x56,%eax; ret`, never finds a key) | 3 |
   | `_nv012135rm` | 4 |

5. If none of the 12 lookups finds the key, it reads the SBIOS key `RMSbiosEnableASPMDT` (one byte, `_nv046529rm`). A hit stores name code 2 and source code 5, and the key value `(byte & 0xf) << 4` at +0xbc8 (`0xf8ed3`..`0xf8ef1`).
6. If the SBIOS key is not found either, the code goes to `0xf8f00` and does not store +0xbc8, +0xbcc or +0xbd0. +0xbc8 keeps only bit 31 from step 3.

The rest of the function (ASPM flags at +0x96d/+0x96e, `RMEnableASPMDT`, `RmDisableWar3751839`, the tables at +0xa54..+0xb98) does not touch +0xbc8..+0xbd3.

## The object before StateInitLocked `[D]`

The OBJBIF objCreate (`_nv006243rm` -> `_nv006622rm`) clears all 0x12d8 bytes with `_nv052705rm(obj, 0, 0x12d8)` on both of its paths (`0xb22003`, `0xb220e9`). So +0xbcc and +0xbd0 are 0 unless step 4 or 5 finds a key.

## No other writer `[D]`

All 105 stores to displacements 0xbc8..0xbd3 in `.text` were listed (28 functions besides `_nv017792rm`). Wider stores that reach the range, `lea` of an address in the range passed to a callee, and indexed stores near it were also listed. Each site was traced to the object it writes:

- OBJBIF's own HAL binders (`_nv005948rm`, `_nv005949rm`, `_nv005950rm`, from `_nv005712rm`) store nothing above +0x948.
- The other sites write objects of a different class: NVOC classes of size 0x45f8, 0x8da0, 0x580e0 (GPU+0x1f70), 0xde8, 0x16e0, 0xc40 (GPU+0x20e0), 0x1bf8 (GPU+0x23c0), 0x1928 and 0xd10; heap objects of 0xc58/0xc60 bytes; NVSwitch device structures; and the register tables of `_nv020150rm`/`_nv020152rm`, whose object also has a field at +0x1e88 and so is larger than OBJBIF. Most identifications come from the objCreate size or a dynamic cast to a class record.
- Three identifications rest on field layout and a partial caller trace rather than a full trace: `_nv014087rm`, the `_nv027044rm` path into `_nv027045rm`, and the first cast in `_nv025471rm`. None of them reaches its object through GPU+0x1e88 or as an OBJBIF method.
- Not covered: a bulk copy or fill that starts below +0xbc8 and runs into the range, and stores through pointers computed in other ways.

## Values `[E]`

`tools/generate_pcie_power_control_oracle.py` runs `_nv017792rm` on a zeroed OBJBIF, then `_nv022143rm`. The key-name string helpers and the two fixed Linux sources run as they are. The three sources that can find a key, the HAL slots, the log calls and `_nv000247rm` are scripted. The output is `src/nvidia/src/rmapi/pcie_power_control_vectors.rs`.

| Scenario | Reply (mask, name code, source code) |
|---|---|
| No key found | `0x80000000`, 0, 0 |
| `PCIEPowerControl` key (value `0x21`) found, by name and source | `0x21`, then (1, 2), (1, 4), (3, 2), (3, 4), (2, 2) or (2, 4) |
| `RMSbiosEnableASPMDT` byte `0x02` found | `0x20`, 2, 5 |

The status is OK in every scenario. With no key, the body makes 15 lookups: the three `PCIEPowerControl` names from four sources each, then `RMSbiosEnableASPMDT`, `RMEnableASPMDT` and `RmDisableWar3751839`.

## Change

- The control constant is renamed `CMD_DEV_BIF_GET_PCIE_POWER_CONTROL_MASK`.
- `ctrl_ext::dev_bif_get_pcie_power_control_mask` answers `[0x80000000, 0, 0]` (bit 31 `NOT_IN_REGISTRY`) instead of `[0, 0, 0]`. The 12-byte size check is the one nvdriver already had.
- This is the stock reply for every chip with no key set. nvdriver does not read `PCIEPowerControl` or `RMSbiosEnableASPMDT`, and its PCIe power behaviour does not depend on them, so "no key found" describes what nvdriver did.
- `tools/mock_gv100_diff.py`: the mocked OBJBIF now has +0xbcb = 0x80, the value `_nv017792rm` leaves, and the expected reply is `[0x80000000, 0, 0]`. The earlier zero came from the mock object, not from the 580 code.
- The reply changes on every chip whose Device controls nvdriver answers itself (Maxwell, Pascal, GV100). On GSP-RM chips the control is `ROUTE_TO_PHYSICAL` (flags `0x40`) and goes to GSP-RM; nvdriver's reply is used there only when GSP-RM refuses the control.

## Not covered

- A `PCIEPowerControl` key set through `NVreg_RegistryDwords`. Stock would report the key and apply its ASPM setting; nvdriver does neither.
- The SBIOS key `RMSbiosEnableASPMDT`. Some platforms may provide it; nvdriver does not read it.
- A stock capture of `0x00800106` (`[O]`). This needs hardware.
