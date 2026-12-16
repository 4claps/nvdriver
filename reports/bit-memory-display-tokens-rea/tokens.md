# BIT 'M' (memory) and 'U' (display) tokens: what stock reads, what the public document says, what real ROMs hold

Date: 2026-12-12
Evidence: `[D]` static REA of NVIDIA Linux driver 580.178.04; `[P]` NVIDIA's public BIOS Information Table
document (https://nvidia.github.io/open-gpu-doc/BIOS-Information-Table/BIOS-Information-Table.html);
`[O]` token bytes of real ROM images. The three are kept apart. Nothing here says what a table behind a pointer
holds.

## Input

- `kernel/nvidia/nv-kernel.o_binary` of 580.178.04, SHA-256
  `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`; function `_nv037435rm` (the BIT token
  parser). Addresses are `.text` offsets as `objdump -dr` prints them. Control flow was read in a Ghidra
  decompile; the size compares and the format strings below were read in the disassembly.

## 'M' token `[D]`

The branch for token id `0x4d` (`0x261280 cmp $0x4d,%edx`) reads data versions 1 and 2 at `0x262310` and
version 3 elsewhere. For version 2 the token size selects a format of the reader `_nv060179rm`
(`b` byte, `w` 16-bit word, `d` dword):

| Token size | Instruction | Format | Bytes read |
|---|---|---|---|
| 12 or less | `0x262384 cmp $0xc,%eax; jbe` | none: an error is logged, nothing is stored | |
| 13, 14 | default | `1b2w2d` (`.rodata+0x4c4a61d`) | 13 |
| 15 to 28 | `0x262374 cmp $0xe,%eax; ja` | `1b2w2d1w` (`.rodata+0x4c4a614`) | 15 |
| 29 or more | `0x26236b cmp $0x1c,%eax; ja` | `1b2w6d` (`.rodata+0x4c4a60d`) | 29 |

So the fields are: a byte at 0; words at 1 and 3; dwords at 5 and 9; then a word at 13 (15 to 28 bytes) or
dwords at 13, 17, 21 and 25 (29 bytes or more). From the decompile, stock stores the byte and the first word
together, the second word, the two dwords together, the field at 13, and (29-byte format) the dword at 25. It
does not store the dwords at 17 and 21.

Version 1 uses other formats (`1w`, `1w1b1w`, `1w1b3w`, `1w1b5w` by size) and version 3 needs at least 33 bytes.
Neither is decoded in this change.

## 'M' token `[P]`

BIT_MEMORY_PTRS (Version 2): memory strap data count (8 bits), memory strap translation table pointer (16),
memory information table pointer (16), 64 reserved bits, memory partition information table pointer (32),
memory script list pointer (32). The first three fields are at the positions stock reads. The document calls
bytes 5 to 12 reserved; stock reads and keeps them as two dwords. For a 17- or 21-byte token the document has a
32-bit pointer at byte 13; stock reads 16 bits there. The decoder follows stock and names only the first
three fields.

## 'U' token

- `[D]` `_nv037435rm` compares the token id with `0x55` only as a range limit (`0x2611d9 cmp $0x55,%edx`).
  It has no case for `0x55`. Whatever reads this token in the driver is not this function, and was not
  searched for.
- `[P]` BIT_DISPLAY_PTRS: display scripting table pointer (16 bits), display control flags (8), SLI table
  header pointer (16).
- The decoder follows the public document. That is weaker evidence than a stock derivation and is stated in
  the code.

## `[O]` Real tokens

- EVGA GTX 750 Ti (GM107, VBIOS `82.07.32.00.50`, image SHA-256 `6c967247...e1733`): 'M' version 2, 17 bytes
  `10 f3 4e a9 4f 99 8d 00 00 18 8e 00 00 5e 52 00 00`; 'U' version 1, 3 bytes `9f 50 00`.
- TU106 fixture already in the repository (`tests/fixtures/tu106-aorus-2060s.rom`): 'M' version 2, 29 bytes;
  'U' version 1, 5 bytes.
- In 128 distinct images from G70 to TU106 that we hold privately: 'M' is version 1 with 2 or 13 bytes
  (G70, G92), version 2 with 13, 17, 21 or 29 bytes (Fermi to Turing); 'U' is version 1 with 3 or 5 bytes in
  every image. The earlier decoder read four dwords from 'M' and two dwords from 'U'; no image has a token
  that long with that content.

## Not derived

- The meaning of the 'M' fields at 5, 9, 13 and 25, and the stock consumers of all of them.
- 'M' versions 1 and 3. Any stock reader of 'U'.
