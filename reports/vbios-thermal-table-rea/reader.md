# VBIOS thermal table: the stock reader's rules

Date: 2026-12-12
Evidence type: `[D]` static REA of NVIDIA Linux driver 580.178.04. The ROM observation `[O]` is listed separately.
Nothing here says what a record means.

## Input

- `kernel/nvidia/nv-kernel.o_binary` of 580.178.04, SHA-256
  `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`.
- Addresses are `.text` offsets as `objdump -dr` prints them. The control flow was read in a Ghidra decompile;
  each constant below was then read in the disassembly at the address given.

## How the reader is reached

- `_nv037435rm` (BIT parser) stores version 2 'P' data dword 4 in the VBIOS object at `+0x3b0`
  (`0x2626e6`/`0x2626ec`); version 1 stores dword 3 there.
- `_nv060091rm` returns the word at `+0x3b0` unchanged. Its one caller is `_nv059504rm` (`0xa6cba0`, size `0x2f5`),
  the reader described here.
- `_nv060166rm(obj, offset)` reads one byte at `offset` and returns it: the table's first byte.

## Rules

| Rule | Instruction |
|---|---|
| Pointer 0: failure | `0xa6cc1d test %esi,%esi` |
| First byte below `0x20`: failure | `0xa6cc2d cmp $0x1f,%al` |
| Header format `4b`: first byte, header size, record size, record count | format string at `.rodata+0x4d543a7` |
| Header size below 4: failure | `0xa6cc67 cmp $0x3,%eax` |
| `count * 3 + 1` above `0xf1`: failure (at most 80 records) | `0xa6cc73 lea 0x1(%rax,%rax,2),%ecx`, `0xa6cc77 cmp $0xf1,%ecx` |
| Record format `1b1w`: an id byte and a 16-bit value | format string at `.rodata+0x4d543aa` |
| Records start at pointer + header size; the step is the record size | decompile |
| A record whose id is `0xfe` ends the list | `0xa6cd97 cmp $0xfe,%cl` |
| Output word per record: `id \| value << 8` | `0xa6cdb0 shl $0x8,%eax`, `0xa6cdb3 shl $0x10,%edi` |

- The reader copies the records into a 241-byte buffer (one version byte and three bytes per record), then
  scans the buffer. A record read that fails ends the copy; the records before it are kept.
- The result is the version, the number of records before the end id, and the words. A result with no
  record, or with a version below `0x20`, is a failure (`0xffff`).
- The record size is not checked. Only the first three bytes of a record are read.
- Stock reports success for a list that a failed read cut short. The decoder returns the same records but marks
  the result `Truncated`, so that a caller cannot take a cut list for the whole table. That mark is the decoder's
  addition; stock's result has no such field.

## `[O]` Real table

EVGA GTX 750 Ti (GM107, `10de:1380`, `3842:3751`), VBIOS `82.07.32.00.50`, image SHA-256
`6c9672475620452426d2bc538cc5a05cec39eb0e52b5e28bc0a7dd87d9ee1733`. BIT 'P' data dword 4 is `0x8c5a`. The table
there starts `24 04 03 0e`: version `0x24`, header 4, record 3, 14 records:

`01:00e0 49:0000 01:0000 49:0012 00:0000 47:0104`, then eight records `ff:0000`. No record has id `0xfe`.

## Not derived

- The meaning of any id or value, and the consumer of the result.
- The bounds rule of `_nv060179rm`. The decoder treats a read outside the image as that reader's failure.
