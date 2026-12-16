# VBIOS voltage map table, version 0x20: the stock parser's layout rules

Date: 2026-12-12
Evidence type: `[D]` static REA of NVIDIA Linux driver 580.178.04. ROM observations `[O]` and the public layout
`[P]` are listed separately. Nothing here evaluates a voltage.

## Input

- `kernel/nvidia/nv-kernel.o_binary` of 580.178.04, SHA-256
  `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`.
- Addresses are `.text` offsets as `objdump -dr` prints them. The control flow was read in a Ghidra decompile;
  every constant in the tables below was then read in the disassembly at the address given.

## How the parser is reached

- `_nv037435rm` (BIT parser) stores version 2 'P' data dword 8 in the VBIOS object at `+0x3f8`
  (`mov 0xec(%rbp),%eax; mov %eax,0x3f8(%r12)` at `0x2626f4`).
- `_nv060204rm` is the only function in the object with a 32-bit load from `0x3f8(register)`. It returns the pointer (plus the
  expansion-ROM offset when the pointer is above the first image) when `[obj+0x3bc] > 1`.
- `_nv000274rm` (`0x2a8a20`, size `0x76b`) and `_nv000273rm` call `_nv060204rm`. `_nv000274rm` is the parser read
  here. `_nv000273rm` (size `0xc3`) was not read.
- `_nv060166rm(obj, offset)` reads one byte at `offset` through the format reader `_nv060179rm` and returns it:
  the table's first byte.

## Version 0x20

| Rule | Instruction |
|---|---|
| Pointer 0 or `0xffffffff`: status `0x56` | `0x2a8a70 cmp $0xfffffffd,%eax` (on pointer - 1) |
| First byte, high nibble 1 or 2 selects the branch | `0x2a8a86 cmp $0x10,%dl`, `0x2a8a8f cmp $0x20,%dl` |
| In the 0x20 branch the first header byte must be `0x20` | `0x2a8b09 cmp $0x20,%edx` |
| Header size selects the header format | `0x2a8b15 cmp $0xe`, `0x2a8b1e cmp $0xc`, `0x2a8b2d cmp $0x9` |
| Entry size below `0x22`: status `0x56`; `0x26` and above: the longer format | `0x2a8b74 cmp $0x21,%edx`, `0x2a8b63 cmp $0x25,%edx` |
| The two limits are 22-bit signed | `0x2a8c6c and $0x3fffff,%eax; sar $0x15; neg; shl $0x16; or` (and again at `0x2a8c85`) |
| The mode is bits 4:0 of entry byte 0 | `0x2a8c9d and $0x1f,%eax` |
| Modes 0, 1, 2, 3; any other: status `0x56` | `0x2a8ca0 cmp $0x2,%al`, `0x2a8cb6 cmp $0x1,%al`, `0x2a8f80 cmp $0x3,%al` |

Header formats (strings in `.rodata`; `b` = byte, `w` = 16-bit word, each read into one 32-bit slot):

| Header size | Format | Bytes read |
|---|---|---|
| below 9 | rejected, status `0x56` | |
| 9 | `5b1w2b` | 9 |
| 10, 11 | `5b1w3b` | 10 |
| 12 | `5b1w3b1w` | 12 |
| 13, 14 | `5b1w3b1w1b` | 13 |
| 15 and above | `5b1w3b1w1b1w` | 15 |

The first four bytes are version, header size, entry size and entry count. Entries start at pointer + header
size and are entry size apart.

Entry formats: `2b8d` (entry size `0x22` to `0x25`) and `2b9d` (`0x26` and above): two bytes, then eight or nine
dwords. The parser uses byte 0 (mode), byte 1 (passed on unchanged), dwords 0 and 1 (limits) and:

| Mode | Coefficient dwords used |
|---|---|
| 0, 2 | 2, 3, 4, each sign-extended to 64 bits |
| 1 | 2 to 7, as 32-bit values |
| 3 | the low 16 bits of dword 2 |

Each entry becomes one object made by `_nv060916rm(gpu, context, mode, byte 1, limit, limit, coefficients)`. A
failed read or a bad mode in any entry ends the parse with an error. The entry count is kept as one byte.

What the parser does with the other header fields (for the record; not implemented in the decoder): byte 4 is
kept as `& 7`; bytes 5-6, byte 7 and byte 8 are stored; byte 9 is stored, or `0xff` when the header has fewer
than 10 bytes; the word at 10 (`v`), when non-zero, is stored with `(v*v >> 12) + ((v*v >> 11) & 1)`; byte 12 is
stored, or `0xff`; the word at 13 is stored shifted left by 3, or `0x500` when absent.

## Version 0x10

The same function reads it (header `2b` then `5b` or `6b`, entries `5d`, limits masked with `0x1fffff`, at most
`0x80` entries). It is not decoded in this change: there is no real table to test against.

## `[O]` Real table

EVGA GTX 750 Ti (GM107, `10de:1380`, `3842:3751`), VBIOS `82.07.32.00.50`, image SHA-256
`6c9672475620452426d2bc538cc5a05cec39eb0e52b5e28bc0a7dd87d9ee1733`. BIT 'P' data dword 8 is `0x7828`. The table
there starts `20 0d 22 5a`: header 13 bytes, entry `0x22` bytes, 90 entries; 3,073 bytes, SHA-256
`5529c7b97cab2ad03646b9527dd30db2e2071f56e006e18b0207c3ed718eba9c` (the test fixture). Modes present: 0 (77
entries), 1 (10), 3 (3). No entry has limit bits above bit 21 or mode-byte bits above bit 4.

## `[P]` Public layout

Nouveau (`nvkm/subdev/bios/vmap.c`, Linux v6.18) reads the same entry size, mode byte, limit positions and
coefficient positions for version `0x20`. From the stock parser and not in that source: the 22-bit sign
extension, the 5-bit mode mask, mode 3 as a 16-bit value, the header-size table and the rejections.

## Not derived

- The meaning of the limits, coefficients and header fields, and the units.
- `_nv060916rm` and everything after it: how an entry is evaluated, rounding, temperature input. The evaluation
  and the rounding are now recorded in `reports/vbios-voltage-map-rea/evaluation.md`; the temperature source is
  still open.
- The bounds rule of `_nv060179rm`. The decoder treats a read outside the image as that reader's failure.
