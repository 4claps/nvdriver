# DCB Communications Control Block (CCB) entry decode: I2C and DP AUX ports

Date: 2026-12-13.

Evidence categories: `[D]` static REA of 580.178.04 (`nv-kernel.o_binary`, SHA-256 `5269a23f…`, `.text` offsets as `objdump -d` prints them; the shared Ghidra project shows each function at `.text` offset + `0x616f810`); `[E]` emulation of the original instructions under Unicorn (`tools/generate_ccb_entry_oracle.py`); `[P]` public sources: the DCB 4.x specification (open-gpu-doc, `DCB/DCB-4.x-Specification.html`) and nouveau `nvkm/subdev/bios/i2c.c` `dcb_i2c_parse`. There is no hardware observation in this record.

## Defect

`DcbI2cEntry::decode` (the CCB 4.0 path of `decode_for_version`) took the I2C port from bits `7:0`, the speed from bits `18:16` and the AUX port from bits `4:0`. CCB 4.0 entries hold a speed code in bits `7:4`. On the EVGA GTX 750 Ti (`3842:3751`, public in `tests/fixtures/gm107-750ti-dcb.bin`) the entries `0x05000080`, `0x05000588` and `0x05000186` decoded to ports `0x80`, `0x88` and `0x86`, so `pmgr_i2c_port()` returned `None` and the DVI, HDMI and VGA outputs had no DDC port. The defect was found by a corpus check of PR #1426 (comment 7666199687).

## Where stock decodes the CCB `[D]`

- `_nv000057rm` (`0x24db20`) is the DCB setup. It calls `_nv021802rm` (`0x252880`), which reads the CCB header at the DCB header's CCB pointer, stores the CCB version byte at display object +0x208, and reads each entry as one 32-bit word into an array. It then passes the array to `_nv021796rm`.
- `_nv021796rm` (`0x250880`) is the only place that turns an entry word into ports. For each CCB index it calls the OBJI2C port setter (slot +0x240 of the OBJI2C at GPU+0x20e8; `_nv036787rm` jumps to `_nv036790rm`, `0x9aec90`, which stores type 3 at +0x2a8, the port at +0x2ac and the speed at +0x2b0 of the CCB index's 0xc0-byte record), the DP AUX setter `_nv026419rm` (`0x9bab30`, DP AUX object at GPU+0x2118), or neither.
- `_nv021849rm` (`0x24f350`) uses the same words only for flags: the hybrid-pad flag (bit 8 for CCB 4.0, "AUX port is not 0x1f" for CCB 4.1, stored at OBJI2C +0x2e5 of the record by `_nv036783rm`). It does not read a port.
- `_nv059936rm` (`0x2b9910`) reads one entry (the one a DCB field selects) and keeps `word & 0xf` for CCB version `<= 0x40`, `word & 0x1f` above. This agrees with the masks below.

## The algorithm (`_nv021796rm`) `[D]` `[E]`

`0x2508eb`: `cmpl $0x40, 0x208(%rbx)`; `jbe` selects the CCB 4.0 path. So versions up to 0x40 use the CCB 4.0 layout and versions above use the CCB 4.1 layout.

CCB 4.0 (`0x2509b0`: `shr $0x18`): the access method is bits `31:24`.

| Access method | Stock action |
|---|---|
| 5 (I2C) | I2C port `word & 0xf` (`0x250ad8`), speed from code `(word >> 4) & 0xf` (`0x250a83`). No AUX port. |
| 6 (DP AUX) | AUX port `word & 0xf` (`0x250b49`). No I2C port. |
| 0xff | Nothing, no log call. |
| any other (0 NV04, 4 NV4E, 0x80 PMGR, ...) | A log call, nothing else. |

Bit 8 (hybrid pad) and bits `12:9` (the partner port in the specification) do not change either port.

CCB 4.1: I2C port `word & 0x1f` (`0x2508fa`) unless it is 0x1f; speed code `word >> 28` (`0x25090e`). AUX port `(word >> 5) & 0x1f` (`0x250971`) unless it is 0x1f. Both can be assigned for one CCB index.

Speed in kHz, both layouts:

| Code | 0, 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9..15 |
|---|---|---|---|---|---|---|---|---|---|
| kHz | 100 | 200 | 400 if OBJI2C+0x24a, else 100 | 800 | 1600 | 3400 | 60 | 300 if OBJI2C+0x24b, else 100 with a log call | 100 with a log call |

OBJI2C+0x24a is cleared by the OBJI2C constructor `_nv036632rm` when the registry key `RMI2cSpeed` is 100.

## Emulation `[E]`

`tools/generate_ccb_entry_oracle.py` runs `_nv021796rm` under Unicorn on 112 entry words (each access method with several low-bit patterns, all 16 speed codes in both layouts, unused patterns, and the public 750 Ti and GM20x words) for CCB versions 0x30, 0x40, 0x41 and 0x42, and for all four values of the two OBJI2C speed flags. It records the I2C setter, the AUX setter and the log calls per CCB index. The output is `src/nvidia/src/gpu/rom_dcb_ccb_vectors.rs` (448 rows). `make check-maintainer` runs it with `--check`.

## Public sources `[P]` and where stock differs

- The DCB 4.x specification gives the same CCB 4.0 fields (port `3:0`, speed `7:4`, hybrid `8`, partner port `12:9` for both methods) and the same CCB 4.1 fields (I2C `4:0`, AUX `9:5`, reserved `27:10`, speed `31:28`). Its CCB 4.0 speed list ends at code 7; stock also accepts code 8 (300 kHz) in CCB 4.0, and the 750 Ti VBIOS uses code 8. The specification says code 0 is "use defaults"; stock uses 100 kHz.
- nouveau `dcb_i2c_parse` agrees on the ports for access 5 and 6 and for CCB 4.1. It differs from stock in two places: (1) it records a partner ("share") port for hybrid entries (`byte1 >> 1`, seven bits; the specification has four); stock records only the hybrid flag. (2) It decodes CCB 4.0 entries with access method 0x80 (PMGR), 0 (NV04) and 4 (NV4E); stock assigns no port for them.
- The decoder follows stock in both cases.

## What the decoder keeps

`pmgr_i2c_port()` still returns a port only below 10, as before. Stock passes larger port numbers to the OBJI2C setter; that limit is a consumer rule of the existing API and is not changed here.
