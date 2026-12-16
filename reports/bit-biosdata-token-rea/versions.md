# BIT 'B' (BIOSDATA) token: version 1 and version 2 layouts

Date: 2026-12-12
Evidence: `[D]` static REA of NVIDIA Linux driver 580.178.04; `[P]` NVIDIA's public BIOS Information Table
document (https://nvidia.github.io/open-gpu-doc/BIOS-Information-Table/BIOS-Information-Table.html);
`[O]` token bytes of real ROM images.

## Input

`kernel/nvidia/nv-kernel.o_binary` of 580.178.04, SHA-256
`5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`; function `_nv037435rm`. Addresses are `.text`
offsets as `objdump -dr` prints them.

## `[D]` What stock reads

The token id `0x42` branch dispatches on the data version (`0x261913 cmp $0x1,%edx; ja`).

| Version | Token size | Format (`b` byte, `w` 16-bit, `d` 32-bit) | Instruction |
|---|---|---|---|
| 0, 1 | any | `1d2b4w8b` (22 bytes) | default before `0x261913` |
| 2 | 33 or more | `1d2b3w1d4b4b3w3b` | `0x261df0 cmp $0x20,%eax` |
| 2 | 28 to 32 | `1d2b3w1d4b4b2w` | `0x261dfc cmp $0x1b,%eax` |
| 2 | 22 to 27 | `1d2b3w1d4b1b1b` | `0x261e01 cmp $0x15,%eax` |
| 2 | 21 or less | `1d2b3w1d4b1b` (21 bytes) | |
| 3 or more | | error path (`0x261de3 jne 0x2622f0`) | |

So the two layouts share a dword and two bytes and two words (bytes 0 to 9). Version 0/1 then has two more words
and eight bytes; version 2 has one more word, a dword, and bytes.

## `[P]` Public document

- Version 1: BIOS version (32), OEM version (8), checksum (8), INT15 POST callbacks (16), INT15 SYSTEM callbacks
  (16), board ID (16), frame count (16), BIOSMOD date. Stock's version 1 format has the same field widths up to
  byte 13 and reads 8 bytes from byte 14.
- Version 2: BIOS version, OEM version, checksum, INT15 POST, INT15 SYSTEM, **frame count (16) at byte 10**, a
  reserved dword, max heads, memory size report, h and v scale factors, then pointers. Stock's version 2 format
  has the same widths up to byte 19.

So the frame count is at byte 12 in version 1 and at byte 10 in version 2; version 2 has no board ID and no date.
The earlier decoder read every token with the version 1 layout.

## `[O]` Real tokens

- GTX 750 Ti (GM107, VBIOS `82.07.32.00.50`): version 2, 33 bytes; frame count `0x07a8` at byte 10.
- TU106 fixture in this repository: version 2, 37 bytes.
- In 134 distinct images from G70 to TU106 that we hold privately, every 'B' token is version 2 (22, 28, 32, 33
  or 37 bytes). In all 134, the 8 bytes the earlier decoder returned as a build date are not a date.

## Not derived

- What stock does with the version 2 bytes after byte 19, or with a version 2 token shorter than 21 bytes (the
  decoder refuses it).
- The meaning of the frame count.
