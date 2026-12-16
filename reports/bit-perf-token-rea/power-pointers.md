# BIT 'P' token: which data dwords are the two power table pointers

Date: 2026-12-13
Evidence type: `[D]` static REA of NVIDIA Linux driver 580.178.04 (`nv-kernel.o_binary`, SHA-256
`5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`). Public-layout and ROM observations are listed
separately and are not part of the derivation. Continues `voltage-thermal-pointers.md`, which left these two
pointers unexamined.

## Derivation

- `_nv037435rm`, 'P' version 2 store sequence (`voltage-thermal-pointers.md`): `mov 0xf4(%rbp),%rax` loads data
  dwords 10 and 11 as one quadword and stores it at `+0x3fc`, so dword 10 goes to `+0x3fc` and dword 11 to
  `+0x400`. No instruction of the sequence loads dword 9 (`0xf0(%rbp)`).
- `_nv060083rm` (`0x25bab0`) returns `+0x3fc`, with the expansion-ROM adjustment (`+0x1250` compare,
  `+0x124c` add). Its only caller is `_nv000252rm`, which selects one of three table parsers (`_nv013042rm`,
  `_nv013043rm`, `_nv013039rm`) by version family and returns `NOT_SUPPORTED` for a zero pointer.
  `_nv000252rm` is called from `_nv053438rm` alone.
- `_nv060081rm` (`0x25bb70`) returns `+0x400` in the same way. Its only caller is `_nv000255rm`, which works on
  the GPU+`0x22e8` object (Pmgr), returns `NOT_SUPPORTED` for a zero pointer, and returns 0 at once for version
  family `0x10`. `_nv000255rm` is called from `_nv053486rm` alone.

Result `[D]`: the two power tables that stock reads from the 'P' token are version 2 data dwords 10 and 11. Dword 9
is not read by the BIT parser.

## Not from the 580 binary

- `[P]` Nouveau (Linux master, `nvkm/subdev/bios/iccsense.c` and `power_budget.c`): the power sensor table at token
  offset `0x28` (dword 10, versions `0x10`/`0x20`), and the power budget table at `0x2c` (dword 11, versions
  `0x20`/`0x30`).
- `[O]` EVGA GTX 750 Ti ROM (`82.07.32.00.50`): dword 10 is `0x8429` and dword 11 is `0x85fc`. Both tables start
  with `0x20`.
- `[O]` First bytes at dwords 9/10/11 over 130 version 2 'P' tokens in a private set of Kepler and Maxwell ROMs:
  where the pointers fall inside the image, dword 10 is `0x10` or `0x20` and dword 11 is `0x10`, `0x20` or `0x30`. Dword 9
  holds a different table (`0x10`) or zero.

## Change

`parse_bit_perf_ptrs` read the power sensor pointer from dword 9 and the power capping pointer from dword 10. Both
were one dword early. They now read dwords 10 and 11. Nothing else in the tree reads either field.
