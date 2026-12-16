# BIT 'C' (clock) token: versions 1 and 2

Date: 2026-12-12
Evidence: `[D]` static REA of NVIDIA Linux driver 580.178.04; `[P]` NVIDIA's public BIOS Information Table
document (https://nvidia.github.io/open-gpu-doc/BIOS-Information-Table/BIOS-Information-Table.html);
`[O]` token bytes of real ROM images. Nothing here says what the tables behind the pointers hold.

## Input

`kernel/nvidia/nv-kernel.o_binary` of 580.178.04, SHA-256
`5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`; function `_nv037435rm` (the BIT token
parser). Addresses are `.text` offsets as `objdump -dr` prints them; every size compare, format string and
store below was read in the disassembly.

## `[D]` What stock reads

The token id `0x43` branch (`0x2612df cmp $0x43,%edx`) dispatches on the data version (`0x2612ee cmp $0x1`,
`0x2612f7 cmp $0x2`). The format reader `_nv060179rm` takes a string: `b` byte, `w` 16-bit word, `d` dword.

Version 1 (`0x262ba0`):

| Token size | Format | Instruction |
|---|---|---|
| 15 or less | `2d3w` (`.rodata+0x4c4a5d4`) | `0x262bba cmpl $0xf,0x8c(%rbp)`, `cmovbe` |
| 16 or more | `2d4w` (`.rodata+0x4c4a5cf`) | |

Stores: dword 0 to VBIOS object `+0x39c` (`0x262bfb`); the word at byte 8 to `+0x36c` (`0x262c09`); the word at
byte 14 (16-byte format only) to `+0x370` (`0x262c17`). The dword at 4 and the words at 10 and 12 are read and not
stored.

Version 2 (`0x2629c0`): all fields are dwords.

| Token size | Format | Instruction |
|---|---|---|
| 23 or less | none: an error is logged | `0x262f27 cmp $0x17,%edx` |
| 24 to 27 | `6d` | `0x262f17 cmp $0x1b,%edx` |
| 28 to 31 | `7d` | `0x262f0e cmp $0x1f,%edx`, `0x2635cc` |
| 32 to 43 | `8d` | `0x2633a7` |
| 44 to 47 | `11d` | `0x2629ed cmp $0x2b,%edx` |
| 48 or more | `12d` | `0x2629e4 cmp $0x2f,%edx`, `0x262ffb` |

Stores: dword 0 to `+0x36c` (`0x262a21`), dwords 2 to 11 to `+0x374` onward (`0x262a29` to `0x262a6c`). Dword 1 is
not stored.

So **the PLL information table pointer is version 1 bytes 8-9 and version 2 bytes 0-3**: stock stores both in the
same object word `+0x36c`.

## `[P]` Public document

- Version 1: PLL register table pointer (32 bits), clock script (32), PLL info table pointer (16), clock
  frequency table (32), FIFO table (16), noise-aware PLL table (16). Its first three fields and the FIFO table at
  byte 14 are where stock reads them. The document has a 32-bit field at byte 10; stock reads two words there.
- Version 2: PLL info, VBE mode PCLK, clocks table, clock programming, NAFLL, ADC, frequency controller (all
  32 bits). The first four are the fields the decoder returns.

## `[O]` Real tokens and a corpus check

- GTX 750 Ti (GM107, VBIOS `82.07.32.00.50`): version 1, 16 bytes,
  `00 00 00 00 00 00 00 00 39 51 4e 9c 00 00 3d 91`.
- TU106 fixture in this repository: version 2, 28 bytes.
- In 134 distinct images from G70 to TU106 that we hold privately (not redistributed), every 'C' token is
  version 1 with 14 or 16 bytes (G70 to Maxwell) or version 2 with 28 bytes (TU106). In all 134 the PLL info
  pointer read by the version-dependent rule lands on a table whose first two bytes are a PLL info table
  version (`0x21`, `0x30`, `0x40` or `0x50`) and a header size (4 or 5). The earlier decoder read a version 1
  token as four dwords, so for every image up to Maxwell it returned the PLL register table pointer (zero on
  the GTX 750 Ti) as the PLL info pointer.

## Not derived

- The contents of any table behind these pointers.
- The words at version 1 bytes 10 and 12, and version 2 dwords 4 to 11.
- Stock's rule for a version 1 token shorter than 14 bytes; the decoder refuses it.
