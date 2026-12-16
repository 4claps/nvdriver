# VBIOS voltage map, version 0x20: how stock evaluates an entry and a chain

Date: 2026-12-13

Scope: the arithmetic that turns one voltage-map entry, or one chain of linked entries, into microvolts, and the
round-up of that value to a voltage-device level. Implemented in `src/nvidia/src/gpu/vbios_voltage_map_eval.rs`
on top of the parser in `vbios_voltage_map.rs` (#1374, record `reports/vbios-voltage-map-rea/parser.md`).

Evidence categories, kept separate below:

- `[D]` static REA of NVIDIA Linux driver 580.178.04 `kernel/nvidia/nv-kernel.o_binary`, SHA-256
  `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`. Control flow read in a Ghidra decompile;
  constants, shifts, signedness and compare order read in the disassembly.
- `[E]` the original instructions executed in Unicorn by `tools/generate_vbios_voltage_map_oracle.py`.
- `[O]` bytes and register values from one board: EVGA GTX 750 Ti (GM107, `10de:1380`, `3842:3751`), VBIOS
  `82.07.32.00.50`, image SHA-256 `6c9672475620452426d2bc538cc5a05cec39eb0e52b5e28bc0a7dd87d9ee1733`.
- `[A]` our inference, not derived from stock.
- `[P]` public source (nouveau), for comparison only.

Addresses are `.text` offsets as `objdump -dr` prints them (Ghidra address = offset + `0x616f810`).

## `[D]` Load-time inputs

- `_nv060929rm` (`0x9c68f0`) fixes the speedo `S` at volt `+0x6b0` and `S2 = (S*S >> 12) + ((S*S >> 11) & 1)` at
  `+0x6b4` (32-bit arithmetic). `S` comes from the registry `RMHwSpeedoOverride` if set (sets `+0x6c8` and
  `+0x6c9`), else VBIOS field 7 through `_nv060924rm` (`0x9e06b0`), optionally adjusted by `RmPmgrSpeedoCoefficient`
  and `RmPmgrSpeedoOffset` (sets `+0x6c8`). It then calls the parser `_nv000274rm`, each entry's `+0x18` method,
  and checks every chain: more than five entries, which includes every cycle, refuses the whole table (status
  `0x40`).
- `_nv000274rm` (`0x2a8a20`) stores header byte 4 `& 7` at `+0x6bc`. When header word 10 is non-zero and `+0x6c9` is
  clear, it replaces `S` with word 10, recomputes `S2` and sets `+0x6c8`.
- `_nv000274rm` hands each entry to the factory `_nv060916rm` with the coefficient block filled per mode
  (`0x2a8cbe`..`0x2a8cf4`, `0x2a8f84`, `0x2a8fa3`..`0x2a8fbd`): modes 0 and 2, dwords 2..4 sign-extended to 64
  bits at block `+0x48/+0x50/+0x58`; mode 1, dwords 2..7 as 32-bit values from block `+0x5c` downwards; mode 3,
  the low 16 bits of dword 2 at block `+0x48`.

## `[D]` Entry objects

`_nv060916rm` (`0x9c75f0`) dispatches on the mode to `_nv060913rm` (0), `_nv060915rm` (1), `_nv060914rm` (2) and
`_nv060917rm` (3). The common base `_nv021652rm` (`0x9c7c10`) keeps mode, byte 1 (the link), and the limits.
Method `+0x18` precomputes, `+0x28` evaluates for a temperature selector.

| Mode | Method | Arithmetic |
|---|---|---|
| 0 | `_nv016411rm` (`0x9c8590`), `_nv016414rm` (`0x9c8690`) | `(c1*S + (c2*S*S + 5000)/10000 + c0 + 5)/10`, 64-bit wrapping, signed division toward zero, low 32 bits kept |
| 2 | mode 0 arithmetic, `_nv016415rm` (`0x9c9150`) | the value only when `_nv060922rm` (`0x9c82b0`: volt `+0x6ca ? +0x6cb : 0`) is set and `+0x153` is clear; else 0 |
| 1 | `_nv016412rm` (`0x9c8900`), `_nv016416rm` (`0x9c89e0`) | 32-bit: `acc = c0 + c1*S + c4*S2 + c2*T + c3*ST + c5*T2`, then `uV = (acc >> 24)*10^6 + (acc << 8)/4295 + ((acc << 8) % 4295 > 2147)`. `ST = (T*S) >> 8` (arithmetic), one step away from zero when bit 7 is set |
| 3 | `_nv060917rm` (`0x9c9070`), `_nv016417rm` (`0x9c8d60`) | both bytes must be below the entry count (`0x9c8da6`, `0x9c8dd0`; else status `0x2c`). Each names a chain, evaluated through `_nv060918rm` with a signed output (`0x9c8dfe`, `0x9c8e23`). The result is the **larger** of the two (`0x9c8e2b cmp`, `0x9c8e2e cmovge`) |

Temperature selector for mode 1: 0 = a reading in signed 8.8 degrees Celsius from `_nv060923rm` (`0x9c82f0`; the
cached value at volt `+0x6cc/+0x6d0`, else thermal provider 1 through `_nv059099rm`); 1 = 127.0 C (`0x7f00`,
square `0x3f01`); 2 = no temperature terms.

## `[D]` One entry: `_nv016671rm` (`0x9c6380`)

1. If volt `+0x6b8` (field 8) differs from `+0x6bc` (header byte 4 `& 7`) and `+0x6c8` is clear: the midpoint
   `(min + max)/2`, signed, toward zero.
2. Else method `+0x28`. If it fails (mode 3 index out of range, a mode 1 temperature error): the midpoint.
3. Else clamp to the limits, lower limit first (`cmovge` then `cmovg`).

## `[D]` A chain: `_nv060919rm` (`0x9c6690`)

`_nv060918rm` (`0x9c7a10`) is a wrapper gated on volt `+0x14a`/`+0x14c`. `_nv060919rm` requires index < count,
gets voltage device 0 through volt `+0x198`, follows byte 1 (`0xff` ends the chain) and adds the `_nv016671rm`
values in 64 bits.

- Signed output (out byte 0 set; mode 3 uses it): saturated to `i32`, not rounded.
- Unsigned output: a negative sum gives 0, a sum above `u32` gives `0xffffffff`; the value is then rounded by device
  method `+0x8b0` with round-up set.

## `[D]` Device rounding: `_nv016578rm` (`0x9cf700`)

The base voltage-device constructor `_nv060660rm` (`0x9d0850`) installs `+0x8b0 = _nv016578rm`; the PWM device keeps
it (the VID device overrides it with `_nv016579rm`, not implemented here). With no levels the value is unchanged.
With `bound` clear a value outside `[first, last]` is unchanged. With round-up (always set from `_nv060919rm`) the
result is the first level at or above the value, else the last level.

## `[E]` Oracle

`tools/generate_vbios_voltage_map_oracle.py` writes `src/nvidia/src/gpu/vbios_voltage_map_eval_vectors.rs` and
checks it with `--check` (`make check-maintainer`).

- Executed unmodified, relocated from the ELF's own symbol table and `.rela.text`: `_nv060916rm`, the four mode
  constructors, `_nv021608rm`, `_nv021652rm`, methods `+0x18` and `+0x28` of every mode, `_nv016671rm`,
  `_nv060918rm`, `_nv060919rm`, `_nv016578rm`, `_nv060922rm`, `_nv060923rm`.
- Scripted: the allocator `_nv052687rm`, the loggers `_nv047869rm`/`_nv046745rm` (return 0), the indirect-call
  thunk (only to an executed function or the device getter), the device getter at volt `+0x198` (a device with a
  level list and `+0x8b0 = _nv016578rm`), and the volt fields that `_nv060929rm`/`_nv000274rm` fill at load
  (`S`, `S2`, field 8, header byte 4 `& 7`, `+0x6c8` clear, the mode 2 gate, the temperature cache, the entry
  objects). The table bytes are decoded into factory arguments as `_nv000274rm` does (section above); neither
  load function is executed. The thermal provider `_nv059099rm` is an error if reached.
- Inputs: the 750 Ti table (`src/nvidia/tests/fixtures/gm107-750ti-voltage-map.bin`, the #1374 fixture) at five
  `(S, T)` points times three selectors, plus the midpoint case; and 11 synthetic entries (all modes, mode 2
  gate absent/off/on, an out-of-range mode 3 index, a negative chain, rounding boundaries) at 3 speedos, 4
  temperatures, 3 gate states and 3 selectors.
- Outputs: 4,050 values for the 750 Ti (90 entries x 15 cases x entry, unrounded chain, rounded chain), 90 midpoint
  values, and 4,752 synthetic values (11 x 108 x entry, chain, bounded and unbounded round-up). The Rust tests
  match all of them.

## Correction: mode 3

Stock's mode 3 is the larger of the two chains it names `[D]` `[E]`. Nouveau's `nvkm_volt_map` returns
`(min + max)/2` for mode 3 and `min` for mode 2 `[P]` (`drivers/gpu/drm/nouveau/nvkm/subdev/volt/base.c`, Linux
`368c8aaa`). On the 750 Ti, entry 7 (mode 3, chains 10 and 8) is 958,216 uV at `S` 1609 and 30 C, not the
1,050,000 uV midpoint of its limits.

## `[O]` One board

- The header is `20 0d 22 5a 01 c8 00 01 00 03 00 00 02`: byte 4 `& 7` = 1, word 10 = 0. A stock register trace
  of this board read fuse `0x0214a8` = `0x649` (field 7, `S` = 1609) and `0x0214a0` = `0x1` (field 8). So the
  entries are evaluated with the fused speedo.
- The board's PWM device has 97 levels of 6,250 uV from 600,000 uV (`_nv000251rm`, `uV = duty * range / period +
  base`, period 96).
- Stock wrote PWM duties 58 (idle), 72, 88 and 96 (P0 at three clock steps). The test
  `gm107_750ti_reproduces_observed_stock_duties` reproduces them at `S` 1609 and 30 C **only with an `[A]`
  combination rule**: the larger of the clock step's entry and the P-state's minimum entry, with entry numbers read
  from this ROM's P-state and clock-step tables `[P]`. This is a consistency check on one board. It is not a parity
  claim for any other board or chip.

## Not derived

- Which requests stock's aggregator holds per P-state or clock step. `_nv060789rm` (`0x9c9530`) returns the largest
  request in volt `+0xb18` under a mask, and `_nv060797rm` (`0x9c9430`) resolves one request (a literal or a map
  entry). Which requests are placed there, and so the step entry plus P-state minimum combination, was not traced.
  Where the step's map-entry index comes from is also not derived.
- The selector 0 temperature source (thermal provider 1 on GM107). The caller supplies the temperature.
- The meaning of the mode 2 gate (volt `+0x6ca/+0x6cb`, `+0x153`). It is a caller parameter; no ROM we have has a
  mode 2 entry.
- The registry speedo overrides (`RMHwSpeedoOverride`, `RmPmgrSpeedoCoefficient`, `RmPmgrSpeedoOffset`).
- The state where volt `+0x14a`/`+0x14c` are clear (voltage object not loaded); in it `_nv060918rm` does not
  evaluate and a mode 3 entry reads 0 before its clamp.
- The roles of the header limit entries (bytes 7, 12, 8). `_nv060927rm` (`0x9c7310`) evaluates them at selector
  1 (and byte 12 also at selector 2) into volt `+0xbb8/+0xbbc/+0xbc0`, and `_nv060928rm` (`0x9c6ec0`) refuses a
  request above them; what each limit is for is not derived.
- The VID device rounding `_nv016579rm`.
- Header word 10 as the speedo is implemented from `[D]` only: the 750 Ti has word 10 = 0, so the oracle does not
  exercise it.

## Rules of the Rust module that are not stock's

- A link to an index at or above the entry count makes `VoltageMap::new` return `None`.
- Mode 3 entries may nest at most 8 deep; deeper evaluation returns `None`. Stock has no bound.
- One public call (`entry_uv`, `chain_uv`) makes at most 256 entry evaluations; a call that needs more returns
  `None`. Stock has no such bound. Without it, cost grows by about ten per mode 3 level (two chains of up to five
  entries, no reuse): the 41-entry table in the #1444 review needs about 1.1 * 10^8 evaluations within the nesting
  bound. Across 83 GM10x/GM20x voltage maps the deepest nesting is 3 levels and the most any one chain needs is 12
  evaluations, so no known table reaches the bound. The nesting bound stays: it bounds recursion depth (stack).
  Results for every table within both bounds are unchanged (the oracle vectors still match).
