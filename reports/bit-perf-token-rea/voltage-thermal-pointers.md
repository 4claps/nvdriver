# BIT 'P' token: which data dwords are the voltage and thermal table pointers

Date: 2026-12-12
Evidence type: `[D]` static REA of NVIDIA Linux driver 580.178.04. Public-layout and ROM observations are listed
separately and are not part of the derivation.

## Input

- `kernel/nvidia/nv-kernel.o_binary` of the 580.178.04 package, SHA-256
  `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`.
- Function `_nv037435rm` (the BIT token parser; the same function `src/nvidia/src/gpu/gr_level.rs` cites for the
  version 2 'P' formats). Addresses below are `.text` offsets as `objdump -d` prints them. The decompile was read
  with Ghidra; every store below was then read in the disassembly.

## Derivation

`_nv037435rm` reads the data of a 'P' token (`0x50`) into a buffer at `[RBP+0xcc]` through `_nv060179rm`. Every
field of the formats it uses for this token is a dword, so data dword *n* is at `[RBP+0xcc+4n]`. `R12` is the
object that receives the pointers.

Version 2 (store sequence from `0x2626ae`):

| Load | Data dword | Store |
|---|---|---|
| `mov 0xcc(%rbp),%eax` | 0 | `0x3b4(%r12)` |
| `mov 0xd0(%rbp),%eax` | 1 | `0x3f4(%r12)` |
| `mov 0xd4(%rbp),%eax` | 2 | `0x3f0(%r12)` |
| `mov 0xd8(%rbp),%eax` | **3** | **`0x3b8(%r12)`** |
| `mov 0xdc(%rbp),%eax` | **4** | **`0x3b0(%r12)`** |
| `mov 0xe0(%rbp),%eax` | 5 | `0x41c(%r12)` |
| `mov 0xec(%rbp),%eax` | 8 | `0x3f8(%r12)` |
| `mov 0xf4(%rbp),%rax` | 10, 11 | `0x3fc(%r12)` |

The sequence continues with 8-byte copies from dword 12 up. In this sequence no instruction loads dwords 6, 7
or 9 (`0xe4`, `0xe8`, `0xf0(%rbp)`).

Version 1 (store sequence from `0x262983`):

| Load | Data dword | Store |
|---|---|---|
| `mov 0xcc(%rbp),%eax` | 0 | `0x3b4(%r12)` |
| `mov 0xd0(%rbp),%eax` | 1 | `0x3f0(%r12)` |
| `mov 0xd8(%rbp),%eax` | **3** | **`0x3b0(%r12)`** |
| `mov 0xdc(%rbp),%eax` | **4** | **`0x3b8(%r12)`** |

Result `[D]`: the object word at `+0x3b0` receives version 1 dword 3 and version 2 dword 4. The object word at
`+0x3b8` receives version 1 dword 4 and version 2 dword 3. The two pointers change places between the versions.

## Which of the two is the voltage table

This step is not from the 580 binary.

- `[O]` ROM of an EVGA GTX 750 Ti (GM107, `10de:1380`, `3842:3751`, VBIOS `82.07.32.00.50`, image SHA-256
  `6c9672475620452426d2bc538cc5a05cec39eb0e52b5e28bc0a7dd87d9ee1733`): the 'P' token is version 2, `0x68` bytes at
  `0x2c1`. Dword 3 is `0x77eb`; the table there starts with `0x50`. Dword 4 is `0x8c5a`; the table there starts
  with `0x24`. Dword 7 is zero.
- `[P]` Nouveau (Linux v6.18, `drivers/gpu/drm/nouveau/nvkm/subdev/bios/volt.c` and `therm.c`) reads the voltage
  table pointer at token offset `0x10` for version 1 and `0x0c` for version 2, and the thermal table pointer at
  offset 12 for version 1 and 16 for version 2. That is the same exchange as in the derivation.

So `+0x3b8` is the voltage table pointer and `+0x3b0` is the thermal table pointer. The consumers of these two
object words in the 580 binary were not traced.

## Not examined

- `power_sensors_ptr` (dword 9) and `power_capping_ptr` (dword 10) of `parse_bit_perf_ptrs`. The version 2
  sequence above stores dwords 10 and 11 together and does not load dword 9. No conclusion is drawn from that
  here: another function can read the token.
- The contents of the voltage and thermal tables.
