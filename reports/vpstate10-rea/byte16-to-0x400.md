# GM107 Virtual P-state 1.0: byte 16 and vP-state `0x400`

Date: 2026-12-11  
Evidence type: `[D]` static REA of NVIDIA Linux driver 580.178.04. Hardware observations are listed separately.

## Input and reproducibility

- Official NVIDIA Linux x86-64 580.178.04 no-compat32 package; package SHA-256: `1833c8c5c53481dfab46df442c3de26ec5d4c35084e03d94ad93746d29899750`.
- Extracted `kernel/nvidia/nv-kernel.o_binary`, SHA-256: `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`.
- ELF64 little-endian x86-64 relocatable object. `.text` file offset is `0x40`; Ghidra's loaded address is `0x0616f810 + st_value`. The symbol values and sizes below were read from the ELF symbol table.
- Ghidra 12.2, no auto-analysis. Functions were bounded by their ELF symbol sizes and disassembled/decompiled individually. Full auto-analysis was not used because it exhausted the Java heap in `AddressTableAnalyzer`.
- Raw-byte assertions were checked with `bayt-kanitli-re/scripts/verify_claims.py` against the pinned object digest. The verifier passed all four claims: `0x85f39e` (`_nv058431rm`), `0x28261b` and `0x2824f5` (`_nv000272rm`), and `0x878592` (`_nv061037rm`). The short instruction-byte windows are intentionally not copied into this repository; use the listed file offsets, exact SHA-256, and verifier to reproduce them.

## Derivation

### 1. Table 1.0 parser: header byte 16 is routed to internal slot `0x12`

`_nv000272rm` (`st_value=0x281da0`, size `0xc77`) reads the VBIOS table through `_nv060179rm`. Its disassembly initializes the parse buffer at `[RBP+0x58]`, asks the format parser to read `0x60` bytes, and accepts version `0x10` with header size `0x17`. The version/header-size values are then used to select the 23-byte-field descriptor.

For the selected layout, each header byte occupies a 32-bit parse slot: the parser passes `[RBP+0x58]` as the output buffer, and the disassembly writes successive decoded bytes to dword-spaced locations. The field for byte 16 is read at `[RBP+0x98]`, exactly `[RBP+0x58] + 16*4`. The field for byte 17 is read at `[RBP+0x9c]`.

At file offset `0x28261b`, the disassembly begins `MOV ESI,dword ptr [RBP + 0x98]`; it calls `_nv013015rm` with that value, then passes the returned byte to `_nv061037rm` with slot argument `0x12`. The contrast at file offset `0x2824f5` reads `[RBP+0x9c]` (byte 17), calls the same lookup, and stores the result in slot `0x10`.

`_nv013015rm` (`st_value=0x27d300`, size `0xc1`) receives the header value as its selector. Its disassembly passes an output-word pointer to an iterator, compares the returned candidate object's byte at `+0x90` with the selector, and on a match returns the iterator's output word. Therefore the header byte is a **selector/key** which RM resolves; this REA does not justify treating arbitrary nonzero keys as direct PROM row numbers.

`_nv061037rm` (`st_value=0x878540`, size `0x46`) bounds the slot to `<0x1c` and its store instruction writes the supplied byte at `object + 0x888 + slot`.

### 2. Query handler: vP-state `0x400` reads internal slot `0x12`

`_nv058431rm` (`st_value=0x85f2c0`, size `0x5a3`) handles the virtual-state query. At file offset `0x85f39e`, its disassembly compares the requested state with `0x400`; on that branch it sets slot argument `0x12` and calls `_nv051077rm`.

`_nv051077rm` reads the byte at `state_object + 0x1ff8 + 0x888 + slot`. Thus the field-16 value, after RM's `_nv013015rm` key lookup and `_nv061037rm` store, is the selector used by the `0x400` query. The same handler maps `0x800` to slot `0x10`, consistent with Table 1.0 header byte 17's distinct route.

**Conclusion [D]:** The closed 580.178.04 parser independently confirms that Virtual P-state Table 1.0 header byte **16** feeds the semantic slot read for `0x400`. Byte 17 feeds slot `0x10`, not `0x400`. This closes the byte-selection question without relying on Nouveau or open-gpu-doc.

## Scope and implementation limit

The stock path resolves a byte-16 selector by looking up the matching virtual-state object and then stores its resulting index. Current board evidence has selector value `0` and stock returns the value corresponding to PROM entry 0. This report does **not** establish that every nonzero selector equals the PROM row number used by the local decoder. The local implementation therefore accepts only selector `0` until that lookup can be reproduced from the PROM data; unverified nonzero keys return `None` and use the existing fallback.

## Separate hardware observations `[O]`

- GTX 750 Ti (`10de:1380`, VBIOS `82.07.32.00.50`): header bytes 15/16/17 were reported as `02/00/01`; stock CUDA attribute `CLOCK_RATE` was 1,084,500 kHz. The report on PR #1279 notes this is consistent with byte 16 selecting entry 0. The measurement is a CUDA attribute, **not** a direct capture of RM control `0x2080a026`.
- GTX 850M and Tesla M10 captures report byte 16 and byte 17 both zero, so those boards alone do not distinguish the fields. Stock CUDA attributes match their board-specific values, but are not direct control captures.

These observations are not used as static REA evidence and do not prove nonzero selector mapping.
