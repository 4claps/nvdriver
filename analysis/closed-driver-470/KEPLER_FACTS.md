# Kepler bring-up: derived facts from the 470 oracle

Date: 2026-12-10 (class-ID table extended 2026-12-11; GRAPHICS context
binding recovered 2026-12-13; full exported RM-control catalogue recovered
2026-12-14)
Oracle: NVIDIA 470.256.02 `nvidia.ko` (kernel) and `nvidia-uvm.ko` (UVM), both
from the target host, both unstripped.
Card: GeForce GTX 770, GK104 (`10de:1184`), 2 GiB.

Every value below was read out of the oracle with the Ghidra scripts in
`scripts/`; the raw output is in `evidence/`.

## 1. Architecture family and boot encoding

### 1.1 Correction: the table is the chip HAL structure's common slot map

> **Corrected 2026-12-11.** An earlier version of this section said that
> `_nv036857rm` builds a *per-architecture* HAL dispatch table, that the slot
> displacement *is* the legacy `PMC_BOOT_0` architecture value, and that
> Kepler is therefore `0x100`.  **All of that is wrong.**  The architecture
> ladder itself is unaffected -- it comes from NVIDIA's own `ctrl2080mc.h` and
> `uvm_hal.c` (section 1.4), not from this table.

`_nv036857rm` fills the **chip HAL structure's common slots**.  The chip's
HAL object is an array of function pointers, and `_nv036857rm` supplies the
**142** of its slots that have an implementation common to every chip, at
offsets `0x080`..`0x520`.  The displacement is the **structure slot offset**,
not an index into a per-architecture table:

```
0x080 0x088 0x090 0x098 0x0a0 0x0a8 0x0b8 0x0c0 0x0c8 0x0d0 0x0d8 0x0e0
0x0e8 0x0f0 0x0f8 0x100 0x108 0x110 ... 0x520
```

No architecture encoding can produce those displacements: the architecture
values are multiples of `0x10` (`0x0e0`, `0x0f0`, `0x100`, `0x110`, ...), and
these are not.

The earlier extraction produced the nine rows it did because its filter was
`0x100 <= arch <= 0x180 && (arch & 0xf) == 0` -- that kept only the slots
that *looked* like architecture values and discarded the other 133.  The rows
it did produce are real slots with real targets, but the column heading was
wrong:

| slot | common implementation | note |
|---|---|---|
| `0x100` | `_nv036406rm` | the row previously called "Kepler"; it is one common implementation among 142, not an architecture entry |
| `0x110` | `_nv036356rm` | |
| `0x140` | `_nv036593rm` | |
| `0x170` | `_nv036481rm` | |

That the displacements are *structure slots* is not a guess: the per-chip
installers write the Kepler's own bodies into **the same offsets** (section
3), so both are writing into the same layout.  For example slot `0x438` holds
the common `busCreateFbSegment` implementation, and the Kepler installer
replaces it with `busCreateFbSegment_GK104`.

Kepler overrides **32** of the layout's slots with its own bodies; 19 of
those replace a common implementation and 13 are Kepler-only slots with no
common implementation at all.  The full map is in
`evidence/Kepler470HalBodies.txt` section 4.

> **Correction (2026-12-11).**  An earlier version of this section said the
> module writes "**880** function pointers into the chip's HAL object".  The
> 880 is the number of distinct offsets the module writes a function pointer
> at *in total*, and it spans **several structures**: different installers
> fill different-sized structures, and the same offset is written by dozens
> of functions with different targets -- one for each chip's own copy of the
> layout.  The chip HAL layout's common map is the **142** offsets above.
> The Kepler's 32 are unchanged.

The wrapper at slot `0x100`, `_nv036406rm`, allocates the chip HAL object
(`MOV EDX,0x78`), stores the architecture at `+0x20` and the implementation at
`+0x24` of the per-GPU block, and stores a third value at `+0x28`.

### 1.2 The families the 470 driver names

The 470 kernel module names its RM class implementations per architecture family.
The families it names, and their symbol counts:

| Family | Symbols | Meaning |
|---|---:|---|
| `GK10` | 41 | Kepler GK10x (GTX 770, GTX 680, GTX 760) |
| `GK11` | 3 | Kepler GK11x (GTX 780 Ti, TITAN) |
| `GM20` | 3 | Maxwell GM20x |
| `GP10` | 3 | Pascal GP10x |
| `GV10` | 4 | Volta GV100 |

That is the 470 line's architecture enum: five families, Kepler first.

**The project's `ArchFamily` starts at Maxwell1.** Its boot0 architecture field
encoding (from `src/nvidia/src/uvm/interface_abi.rs`) is:

```
0x110..=0x11f  Maxwell1
0x120..=0x12f  Maxwell2
0x130..=0x13f  Pascal
0x140..=0x15f  Volta
...
```

Kepler therefore needs a new family below `Maxwell1`, and the table above
gives its encoding directly:

```
0x100..=0x10f  Kepler (GK10x)
```

So the derivation is: **`boot0` architecture `0x100` = Kepler**, and the
implementation field distinguishes GK10x from GK11x, exactly as it
distinguishes GP100 from GP102 in the existing code.

### 1.3 The 470 chip table, and the `PMC_BOOT_42` correction

**Correction: the 470 driver does use `PMC_BOOT_42`.**  An earlier pass here
claimed the opposite ("no reference to `PMC_BOOT_42` at all"), on the strength
of a search that missed the real use.  The 470 kernel module selects a chip
from an **82-row × 12-byte `(architecture, implementation, soc)` table** with
`_nv026030rm` (`.text+0x5c40`):

```
SHR $0x14,%eax ; AND $0xf,%eax     -> implementation = (boot42 >> 20) & 0xf
SHR $0x18,%r13d ; AND $0x1f,%r13d   -> architecture  = (boot42 >> 24) & 0x1f
CMP RAX,0x52                         -> 82 rows
CMP R9D, dword ptr [R8]             -> row[0] = architecture
CMP R9D, dword ptr [R8 + 0x4]       -> row[4] = implementation
CMP qword ptr [RDI + RAX*0x8 + 0x90], 0x0   -> row[8] = soc
```

The table itself is recovered by
`Kepler470ChipTable.java` (`evidence/Kepler470ChipTable.txt`); its non-empty
rows are:

| architecture | implementation | chip |
|---|---|---|
| `0x0e` | 4, 6, 7 | GK100 (Kepler) |
| `0x0f` | 0, 1, 2 | GK110 (Kepler) |
| **`0x10`** | **8, 6** | **GK208 / GK208B (Kepler)** |
| `0x11` | 7, 8 | GM107, GM108 (Maxwell1) |
| `0x12` | 0, 4, 6 | GM20x (Maxwell2) |
| `0x13` | 0, 2, 4, 6, 7, 8 | GP10x (Pascal) |
| `0x14` | 0 | GV100 (Volta) |
| `0x16` | 2, 4, 6, 7, 8 | TU10x (Turing) |
| `0x17` | 0, 2, 3, 4, 6, 7, f | GA10x (Ampere) |

**The table is now also a machine-readable fixture with its own provenance**:
`chip-tuples.json` (82 rows, the same schema as the 580's
`abi/hardware/chip-tuples.json`) and `provenance.json`, both generated by
`tools/extract_470_chip_tuples.py` from the module itself rather than from
Ghidra.  They live beside this document rather than in `abi/hardware/`,
because `abi/hardware/` is the *admission* data for the 580 RM: adding a
Kepler row there would admit a card the driver cannot yet drive.  When a
470 driver profile exists, this fixture is what becomes the 470's admission
table.

The two drivers' tables are **not** row-aligned: GM107 is row 26 here and
row 24 in the 580's table, because the 470 carries eight Kepler rows the 580
does not.  So the row index is a per-driver list index, not a cross-driver
chip identity, and the two tables must not be merged.

### 1.4 The architecture table, from NVIDIA's own constants

The 470 UVM source names the RM's architecture enumeration
(`kernel/nvidia-uvm/ctrl2080mc.h`) and chains it in `uvm_hal.c`:

```
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GK100  0xE0   (no parent -- the root)
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GK110  0xF0   .parent_id = GK100
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GK200  0x100  .parent_id = GK110
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GM000  0x110  .parent_id = GK200  (Maxwell)
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GM200  0x120  .parent_id = GM000  (Maxwell2)
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GP100  0x130  .parent_id = GM200  (Pascal)
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GV100  0x140  .parent_id = GP100  (Volta)
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_TU100  0x160  .parent_id = GV100  (Turing)
NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GA100  0x170  .parent_id = TU100  (Ampere)
```

The RM constants are the chip-tuple architecture values **scaled by 16**, which
ties the two encodings together exactly:

| family | `PMC_BOOT_42` arch | legacy `PMC_BOOT_0` arch | RM constant |
|---|---|---|---|
| GK100 (Kepler) | `0x0e` | `0x0e0` | `0xE0` |
| GK110 (Kepler) | `0x0f` | `0x0f0` | `0xF0` |
| GK200 (Kepler) | `0x10` | `0x100` | `0x100` |
| GM000 (Maxwell1) | `0x11` | `0x110` | `0x110` |
| GM200 (Maxwell2) | `0x12` | `0x120` | `0x120` |
| GP100 (Pascal) | `0x13` | `0x130` | `0x130` |
| GV100 (Volta) | `0x14` | `0x140` | `0x140` |
| TU100 (Turing) | `0x16` | `0x160` | `0x160` |
| GA100 (Ampere) | `0x17` | `0x170` | `0x170` |

**Correction to an earlier reading of this document.** The `0x0e` and `0x0f`
rows of the chip table were first read as "Fermi GF10x / GF11x".  They are in
fact **GK100 and GK110**: the two other Kepler architectures.  Kepler
therefore occupies **three** architecture values (`0x0e`, `0x0f`, `0x10`), all
below Maxwell1, and the 470's numbering for every family the 580 also
supports is identical to the 580's.

**Consequences.**

- The admission path is **not** a new mechanism.  It is the existing
  `(architecture, implementation, soc)` gate with the 470's 82-row table, the
  same shape as this repository's 580 `CHIPS` table.
- The legacy `PMC_BOOT_0` architecture field carries the same family value
  scaled by 16, so boot0 `0x0e0..=0x10f` and boot42 `0x0e..=0x10` name the
  same family.  Both decoders are in `ArchFamily` (`from_boot42_arch`,
  `from_boot0_arch`).

The first half of this correction came from another contributor's independent
REA of the same 470 driver (`s-b-repo/nvdriver`,
`reports/kepler-gk208-470-class-and-arch-REA.md`), which also confirms every
class ID derived here; see `FORK_SURVEY.md`.  The second half came from
NVIDIA's own architecture constants in the 470 UVM source.

## 2. RM class IDs

### 2.1 The class-ID encoding

An RM class ID is a 16-bit value whose **low byte is the engine role** and
whose **high byte is the chip instance**:

| Role byte | Engine |
|---|---|
| `0x6f` | channel / GPFIFO |
| `0x97` | 3D / graphics |
| `0xb5` | DMA copy |
| `0xc0` | compute |

The role bytes are stable across driver generations. The chip-instance byte
selects the chip family *within* one driver generation.

### 2.2 The 470 class table (from `nvidia-uvm.ko`)

The 470 UVM module is unstripped and carries upstream NVIDIA source names, so
its HAL tables are directly readable. Two of them hold the class IDs:

* `host_table` (5120 bytes at `.data+0x4c40`): one entry per architecture,
  naming that architecture's **host / channel** class.
* `ce_table` (5632 bytes at `.data+0x4c60`): one entry per architecture,
  naming that architecture's **copy engine** class.

The tables are *cumulative*: entry *N* lists the class ID of architecture *N*
and of every earlier architecture, so each architecture's class appears once
per later row. The per-architecture values fall out of the differences.

Reading them gives this complete 470 table (`Kepler470UvmHalTables.java`):

| Architecture | host / channel | copy |
|---|---|---|
| **Kepler** | `0xa06f` (GPFIFO A), `0xa16f` (GPFIFO B) | `0xa0b5` |
| Maxwell | `0xb06f` | `0xb0b5` |
| Pascal | `0xc06f` | `0xc0b5` / `0xc1b5` |
| Volta | `0xc36f` | `0xc3b5` |
| Turing | `0xc46f` | `0xc5b5` |
| Ampere | `0xc56f` | `0xc6b5` / `0xc7b5` |

The 470 UVM confirms the channel class **twice**, in two independent ways:

1. The value stored in `host_table` is `0xa06f`.
2. The module's *symbol names* encode it: `uvm_hal_kepler_host_wait_for_idle_a06f`
   and `uvm_hal_kepler_host_wait_for_idle_a16f` (`Kepler470UvmArchTable.java`).
   The suffix is the class ID in hex.

### 2.3 The controlled comparison against the 580 driver

470 and 580 support **the same physical silicon** for three architectures:
Maxwell GM20x, Pascal GP10x and Volta GV10x. Comparing the two tables on those
shared rows is a controlled experiment, and they agree exactly.

The cleanest place to make the comparison is the **470 kernel module itself**:
every architecture's four class IDs appear as immediates in the RM's own
class-dispatch code (`Kepler470KernelClassIdByInstance.java`, run once per
chip-instance byte). The 470 kernel module yields:

| Architecture | compute | graphics | channel | copy |
|---|---|---|---|---|
| **Kepler** | `0xa0c0` | `0xa097` | `0xa06f` | `0xa0b5` |
| Maxwell | `0xb0c0` | `0xb097` | `0xb06f` | `0xb0b5` |
| Pascal | `0xc0c0` | `0xc097` | `0xc06f` | `0xc0b5` |
| Volta | `0xc3c0` | `0xc397` | `0xc36f` | `0xc3b5` |

and the repository's 580 table (`src/nvidia/src/gpu/chip_arch.rs`,
`primary_classes`) is:

| Architecture | compute | graphics | channel | copy |
|---|---|---|---|---|
| Maxwell1 | `0xb0c0` | `0xb097` | `0xb06f` | `0xb0b5` |
| Maxwell2 | `0xb1c0` | `0xb197` | `0xb06f` | `0xb0b5` |
| Pascal (GP100) | `0xc0c0` | `0xc097` | `0xc06f` | `0xc0b5` |
| Pascal (GP102+) | `0xc1c0` | `0xc197` | `0xc06f` | `0xc1b5` |
| Volta | `0xc3c0` | `0xc397` | `0xc36f` | `0xc3b5` |

**Every shared row agrees exactly.**

**Conclusion: the class-ID namespace is stable across driver generations.**
The high byte is a chip instance, not a driver-generation tag. That is what
makes the 470 Kepler IDs usable as-is in the Rust driver, and it is why the
earlier `0x10b5` / `0x106f` reading (section 2.4) was wrong.

The overlap is also visible in the repository itself: `src/nvidia/src/uvm/interface_abi.rs`
already calls `0xa16f` **KEPLER_CHANNEL_GPFIFO_B** for 580's Maxwell1, and the
580 channel predicate `is_gpfifo_class` lists `0xa06f` and `0xa16f`. Those are
the Kepler-era channel class IDs, still carried by the 580 driver because
Maxwell inherited them.

### 2.4 The per-chip Kepler class sets

Kepler does not have one class quad for every chip.  The 470 supported-chip
tuple selects the A or B class set, with one deliberate exception: GK208B
and GK208 use the B compute and graphics classes but retain the A channel
class.

| Class set | Chips | compute | graphics | channel | copy |
|---|---|---|---|---|---|
| A | GK104/GK106/GK107 | `0xa0c0` | `0xa097` | `0xa06f` | `0xa0b5` |
| B | GK110/GK110B | `0xa1c0` | `0xa197` | `0xa16f` | `0xa0b5` |
| B with A channel | GK208B/GK208 | `0xa1c0` | `0xa197` | `0xa06f` | `0xa0b5` |

The 470 tuple table identifies the earlier family as architecture `0x0e`
with implementations 4/6/7, GK110/GK110B as architecture `0x0f` with
implementations 0/1/2, and GK208B/GK208 as architecture `0x10` with
implementations 6/8.  NVIDIA's
published 3D table assigns `KEPLER_A` (`0xa097`) to GK104/GK106/GK107 and
`KEPLER_B` (`0xa197`) to GK110/GK208.  The local Nouveau sources independently
select compute A for GK104, compute B for GK110/GK208, channel A for
GK104/GK208B/GK208, and channel B for GK110.

The complete source excerpts, digests, URLs, and proprietary 470
cross-checks are recorded in
`evidence/Kepler470PerChipClasses.txt`.  The proprietary module itself
contains all of the IDs: the A0 class scan is
`evidence/Kepler470KernelClassIdA0.txt`; the A1 channel/compute entries are in
`evidence/Kepler470ClassTable.txt`; and the `0xa197` graphics comparison is
in `evidence/Kepler470Instr011384rm.txt`.

**NVIDIA's own 470 headers confirm the channel and copy names.**  The
`.run`'s `kernel/nvidia-uvm/` carries one header per RM class, and the
Kepler ones are named after the family:

| Header | Definition |
|---|---|
| `cla06f.h` | `#define KEPLER_CHANNEL_GPFIFO_A (0x0000A06F)` |
| `cla16f.h` | `#define KEPLER_CHANNEL_GPFIFO_B (0x0000A16F)` |
| `cla0b5.h` | `#define KEPLER_DMA_COPY_A (0x0000A0B5)` |

The UVM additionally names channel A in the symbol
`uvm_hal_kepler_host_wait_for_idle_a06f` and channel B in
`uvm_hal_kepler_host_wait_for_idle_a16f`.

### 2.4a The class-ID inheritance chains, from NVIDIA's own source

The 470 UVM source's `uvm_hal.c` links every class to its parent, which
gives the whole hierarchy in NVIDIA's own words.  **Kepler is the root of both
chains**, and every later generation inherits from it:

```
Channel (GPFIFO)                     DMA copy
KEPLER_CHANNEL_GPFIFO_A  0x0000A06F   (root)   KEPLER_DMA_COPY_A        0x0000A0B5   (root)
  .parent_id = KEPLER_CHANNEL_GPFIFO_A              .parent_id = KEPLER_DMA_COPY_A
  0x0000A16F                                 0x0000B0B5
MAXWELL_CHANNEL_GPFIFO_A 0x0000B06F               .parent_id = MAXWELL_DMA_COPY_A
  .parent_id = KEPLER_CHANNEL_GPFIFO_B             0x0000C0B5
PASCAL_CHANNEL_GPFIFO_A  0x0000C06F                 .parent_id = MAXWELL_DMA_COPY_A
  .parent_id = MAXWELL_CHANNEL_GPFIFO_A             0x0000C1B5
VOLTA_CHANNEL_GPFIFO_A   0x0000C36F                 .parent_id = PASCAL_DMA_COPY_A
  .parent_id = PASCAL_CHANNEL_GPFIFO_A              0x0000C3B5
TURING_CHANNEL_GPFIFO_A  0x0000C46F                 .parent_id = VOLTA_DMA_COPY_A
  .parent_id = VOLTA_CHANNEL_GPFIFO_A               0x0000C5B5
AMPERE_CHANNEL_GPFIFO_A  0x0000C56F                 .parent_id = TURING_DMA_COPY_A
  .parent_id = TURING_CHANNEL_GPFIFO_A              0x0000C6B5
                                                    .parent_id = AMPERE_DMA_COPY_A
                                                     0x0000C7B5
```

Every value in this repository's 580 `primary_classes` table appears in these
two chains, and the class-ID derivation in section 2.3 is confirmed end to
end: **Kepler is not a special case, it is the base of the entire class
hierarchy**, and Maxwell1's copy class (`0xb0b5`) literally declares
`KEPLER_DMA_COPY_A` as its parent.

### 2.5 The media (NVDEC / NVENC) classes

The 470 kernel module names Kepler's media classes too:

| Role | Class ID | Source |
|---|---|---|
| NVDEC | `0xa0b0` | `_nv011384rm`, `_nv031644rm` |
| NVENC | `0xa0b7` | `_nv031254rm` |

### 2.6 The display classes, and how the per-chip table is indexed

The 470 driver selects the display class per chip with `_nv028841rm`, which
compares the incoming class against six display classes and indexes a table
at `0x1ed8664` with the result. The table is:

| index | display class | table word |
|---:|---|---|
| 0 | `0x9170` | `0x0000927000000210` |
| 1 | `0x9270` | `0x0000947000000220` |
| 2 | `0x9470` | `0x0000957000000240` |
| 3 | `0x9570` | `0x0000977000000250` |
| 4 | `0x9770` | `0x0000987000000270` |
| 5 | `0x9870` | `0x0000000000000280` |

The compare chain in `_nv028841rm` is `0x9470` -> 2, `0x9770` -> 4,
`0x9870` -> 5, `0x9570` -> 3, `0x9170` -> 0, `0x9270` -> 1, which matches the
table exactly. The table's own class-ID column is one slot *ahead* of the
compare chain's index for the first entry (`0x9170` is at index 0 but appears
in the table word at index 1).  The rows whose class columns read `0x9170`
and `0x9270` are the two Kepler display configurations; the later rows are
the Maxwell/Pascal EVO layouts.

**Kepler has two per-chip display layouts.**  NVIDIA's published EVO
class table assigns DISP021X (`0x9170`, base `0x917c`, core `0x917d`) to
GK104/GK106/GK107 and DISP022X (`0x9270`, base `0x927c`, core `0x927d`) to
GK110/GK208B/GK208.  The cursor, overlay-immediate, and overlay classes remain
`0x917a`, `0x917b`, and `0x917e` in both.  The local Nouveau sources and the
470 module independently carry both layouts; see
`evidence/Kepler470PerChipClasses.txt` and
`evidence/Kepler470KernelDisplayRoles.txt`.

The 580 driver carries the same display-class namespace
(`src/nvidia/src/gpu/display.rs`: Maxwell1 `0x9470`, Maxwell2 `0x9570`,
Pascal `0x9870`, and `0x9770` for the GB20x Tegra variant), which is another
confirmation that the class-ID namespace is shared across generations.

### 2.7 Correction: `0x10b5` / `0x106f` are not Kepler class IDs

An earlier pass recorded `0x10b5` (compute) and `0x106f` (channel) as the
Kepler class IDs, from `CMP` immediates in the kernel module
(`evidence/KeplerBoot42.out` lines 154-169). **That reading was wrong.**
Those immediates compare a *class-like* value in a shared code path that is not
Kepler-specific; the actual Kepler class IDs are `0xa06f`/`0xa16f` (host) and
`0xa0b5` (copy), read from the UVM's own per-architecture tables.

The `0x10` high byte is worth noting though: `0x100` is the Kepler
architecture in the legacy `PMC_BOOT_0` encoding (section 1.1), and `0x10` is
the same value in the `PMC_BOOT_42` encoding (section 1.3). The two readings were confused because both use a `0x10` prefix:
`0x10b5` and `0x106f` are not class IDs, while `0x100` is an architecture.

## 3. The Kepler HAL surface

**46 name strings** in the 470 kernel module name a Kepler generation: 41 for
`GK104`, 5 for `GK110`. They identify the concrete operations a Kepler target
has to reproduce.

**Correction: these are not ELF symbols.** The 470 module has 40,085 text
symbols and *none* of them is named `*_GK104`; `nm -a` and `readelf -s` both
find zero. The names exist only as **string literals in `.rodata`**
(`strings nvidia.ko | grep GK104` also finds two `secHdcpKeyDecrypt`
messages), and Ghidra labels each string
`s_<name>_<string-address>` (`Kepler470HalNameSymbols.java`). The address in
that label is the **address of the string, not of an implementation** — the
label's symbol type is `Label` and the data at the address is the string
itself. An earlier pass here called those addresses "directly usable as
decompilation targets"; that was wrong.

**Correction (2026-12-13): the HAL is a function-pointer table, not a
name-based dispatch.** The earlier claim that the generic RM code compares a
function pointer with each name string was wrong.  REA shows that the bodies
carry the names as diagnostic labels: for example
`fifoCommitEngineContext_GK104` (`_nv020303rm`) passes the literal
`"fifoCommitEngineContext_GK104"` to the driver's logging/assertion helper
`_nv023631rm`.  The supposed comparison site at `0x1fd494` is not a `CMP`;
REA decodes it as `MOV R8,0x1ec0780`.  The actual dispatch mechanism is the
plain function-pointer store shown below, and calls through that table
compile to x86-64 indirect thunks.

**Correction (2026-12-11): the implementation addresses are now found.** An
earlier version of this section said finding them was still open.  It is not:
the name strings are reachable from the module's relocation table, and the
function that *carries* a name string is that operation's implementation for
that chip.  The surface has three levels, and all three are recovered
(`evidence/Kepler470HalBodies.txt`,
`tools/find_kepler_hal_bodies.py`):

| Level | What it is | Kepler example |
|---|---|---|
| **body** | the function that carries the name string, and so implements the operation for that chip | `busCreateFbSegment_GK104` -> `_nv013792rm` @ `0xf5a90`, 1629 bytes |
| **installer** | the function that stores the body into the chip's HAL structure | `_nv003085rm` |
| **slot** | the offset in that structure the installer writes | `0x438` |

The install is a plain store into the chip's HAL object:

```
48 c7 87 38 04 00 00  <relocation: _nv013792rm>   ; mov qword ptr [rdi+0x438], body
```

So the Kepler HAL surface is fully specified: **46 operations** (41 named
`GK104`, 5 named `GK110`), each with its body, its installer and its slot
offset.

**The slot is an index into the chip HAL layout**, which is what makes it
useful.  `_nv036857rm` supplies the **142** slots of that layout that have an
implementation common to every chip, and the per-chip installers overwrite 32
of them for Kepler:

| slot | common implementation | Kepler body | operation |
|---|---|---|---|
| `0x2a0` | `_nv036373rm` | `_nv013959rm` | `busMapFbAperture_GK104` |
| `0x2b8` | `_nv036755rm` | `_nv013915rm` | `busInitBar1_GK104` |
| `0x358` | `_nv036519rm` | `_nv020978rm` | `flcnBootstrapOS_GK104` |
| `0x3b0` | `_nv036682rm` | `_nv021170rm` | `flcnLoadUcode_GK104` |
| `0x400` | `_nv036660rm` | `_nv037514rm` | `secPokeDHKeyExchange_GK104` |
| `0x438` | `_nv036505rm` | `_nv013792rm` | `busCreateFbSegment_GK104` |
| `0x518` | `_nv036702rm` | `_nv029143rm` | `lpwrInitializeDoublePrecisionState_GK110` |
| `0x538` | *(none)* | `_nv020206rm` | `fifoChannelAllocMem_GK104` |
| `0x5e8` | *(none)* | `_nv020303rm` | `fifoCommitEngineContext_GK104` |
| `0xde0` | *(none)* | `_nv025373rm` | `grWaitIdle_GK104` |

Nineteen of Kepler's 32 overrides replace a common implementation; **13 are
Kepler-only slots** with no common implementation at all -- and all 13 are
`fifo`, `gr` or `sec` operations, which is where Kepler differs most from
the generations above it.

The same measurement for every family the 470 names:

| family | slots overridden | replacing a common one | its own |
|---|---:|---:|---:|
| `GK104` | 30 | 18 | 12 |
| `GK110` | 2 | 1 | 1 |
| `GP100` | 3 | 2 | 1 |
| `GM200` | 3 | 3 | 0 |
| `GA10X` | 2 | 0 | 2 |
| `GA102` | 1 | 1 | 0 |
| `TU102` | 1 | 0 | 1 |

Forty offsets are overridden by at least one family; of the 142 common
offsets, **23** are overridden by some family and **119** are common to
all.  Kepler overrides more of them than any other family, which is the
quantitative form of "Kepler is the most divergent generation in the 470".

The other **14** Kepler bodies are not installed into the structure but
*called*: the `dma` bodies, `_memmgrScrubMemoryCpu_GK104`, the five
`fifoChannelGroup*`/`fifoChannelSetInterleaveLevel` bodies,
`flcnWaitForResetToFinish_GK104`, and the four `rc` watchdog bodies.  Their
callers are in the evidence file, so the route is known even though the slot
is not.

The same diagnostic-label and per-chip-body mechanism appears for six other
chip families, which is the control:

| Chip suffix | names | Chip suffix | names |
|---|---:|---|---:|
| `GK104` | 41 | `GP100` | 3 |
| `GK110` | 5 | `GM200` | 3 |
| `GV100` | 5 | `GA10X` | 2 |
| `GA102` | 1 | `TU102` | 1 |

The per-chip variants of one operation are numbered consecutively, which is
how the compiler and linker grouped the related bodies:
`fifoChannelGroupDisable_GK110` -> `_nv020231rm` and
`fifoChannelGroupDisable_GV100` -> `_nv020232rm`.

By subsystem:

| Subsystem | Names | What it covers |
|---|---:|---|
| `bus` | 12 | FB segment create/destroy, FB aperture map/unmap, BAR1 init, instblk init, RM aperture update, perf buffers, IFB init, flush |
| `fifo` | 14 | channel alloc/free, HW state alloc, commit engine context, set channel in use, channel group enable/disable/timeslice, both interleave-level setters, unpark from engine, set engine context mem desc |
| `flcn` | 6 | falcon wait-for-reset, load ucode, bootstrap OS, bootstrap with no loader, enable, halt |
| `sec` | 3 | DH key exchange setup / poke / can-start |
| `rc` | 4 | watchdog init / teardown / pushbuffer init / watchdog |
| `dma` | 3 | map buffer, free mapping, alloc mapping |
| `gr` | 2 | wait idle, wait idle for SW method |
| `_memmgr` | 1 | scrub memory CPU-side |
| `lpwr` | 1 | initialise double-precision state (GK110) |

(`sec` was listed with five names before; two of them, the `secHdcpKeyDecrypt`
messages, are log strings rather than HAL names, and the count here is the
number of names in the recovered surface.)

`fifo` and `flcn` are the two that differ most from Maxwell, and they are exactly the
subsystems the project already flags as incomplete for Maxwell (FECS/GPCCS boot in
#645, 8-byte runlists in #643). Kepler is a different generation again: the `flcn`
bodies here include `flcnBootstrapWithNoLoader`, which is not a Maxwell concept.

### 3.0 How the 470 picks a chip's class

The 470 does not take the chip's class from a table.  It discovers it at run
time, in `_nv023521rm`:

```
for (index = 0; index < 0x20; index++) {      // 32 class slots
    entry = class_table[0x890 + index * 8];  // a global 32-entry table
    if (!entry) continue;
    class = entry->0x68->0x80;
    if (!(call(class) & (1 << device->0xcf4))) continue;
    device->0xd04 = index;                  // the winning class index
    break;
}
if (index == 0x20)                          // none matched
    error(0xe3bb2f1, 0xc161000, 0x57);
```

So the device block carries the **index of the selected class-table entry**
at `+0xd04`, the device's **capability mask** at `+0xcf4`, and the global
**class table** at `+0x890` with 32 eight-byte entries.  The per-chip data
initialiser `_nv035230rm` writes eight bytes of `0x01` at `+0xd04` first, so
the index starts as a placeholder.

The object identity of that field is established by `_nv023587rm`, the helper
the commit path calls with its device argument.  It reads `device->0xd04`,
rejects an index above `0x1f`, and uses it to select the same global table at
`+0x890` with an eight-byte stride.  The discovery loop's write and the
scheduler's `+0xd04 == 0x20` test are therefore on the same device object;
`0x20` is the not-found sentinel, not an architecture value
(`evidence/Kepler470ClassDiscovery.txt`).

That is the mechanism behind the class IDs recovered in section 2: the 470
*probes* the class table and keeps the first class whose capability matches
the chip, rather than indexing a table by chip.  It is also why the
repository's per-chip class tables are the right shape for a port: the
selection is per chip, and the class ID is the outcome
(`evidence/Kepler470ClassDiscovery.txt`).

### 3.1 The chip HAL layout

The chip's HAL object is an array of function-pointer slots, and the 470
fills it with several *installers*, each for a group of operations and each
serving one or more chip families:

| installer | families | slots it writes | what it installs |
|---|---|---:|---|
| `_nv003085rm` | GK104, GM200, GP100 | 98 | the `bus` bodies |
| `_nv003108rm` | GK104, GA102 | 151 | the `flcn` bodies |
| `_nv003106rm` | GK104 | 166 | the core `fifo` bodies |
| `_nv003107rm` | GK104, GK110 | 94 | the `fifo` group and channel bodies |
| `_nv003141rm` | GK110 | 124 | `lpwrInitializeDoublePrecisionState` |
| `_nv003088rm` | GK104 | 39 | the `sec` bodies |
| `_nv003079rm` | GM200 | 100 | the `acr` bodies |
| `_nv003074rm` | GP100 | 102 | `memsysEccConfigureAmap` |
| `_nv003060rm` | GK104 | 93 | the `gr` bodies |

Three things follow, and all three are measured in
`evidence/Kepler470HalLayout.txt`.

**The layout is shared across the 470's generations.**  The same operation
lands on the same slot in every family that installs it: `busInitInstBlk` is
at offset `0x2f0` in GK104, GM200 and GP100 alike, through the same
installer.

**The channel scheduler is per-chip.**  All nine of Kepler's `fifo` slots
(`0x538`, `0x540`, `0x548`, `0x5e8`, `0x618`, `0x758`, `0x8c0`, `0x958`,
`0x960`) are slots the common map does **not** cover, so no generation
shares an implementation for them and each installs its own.  That is the
quantitative reason a Kepler scheduler is not Maxwell1's scheduler with
different values.

**The exact GRAPHICS context binding is now recovered, and it is not a
direct MMIO sequence.**  The setter bodies manipulate channel software
state, while the later commit body
`fifoCommitEngineContext_GK104` (`_nv020303rm`) makes 22 calls through
function pointers.  The 470 compiles those calls to x86-64 indirect thunks,
so a relocation-only graph stops before the HAL target.  An earlier
direct-only graph reported that the scheduler did not reach the register
dispatcher; that was an unsound absence claim and is withdrawn.  REA and the
instruction-stream checks in `tools/commit_path.py` now resolve the owners
and the binding:

1. `_nv002882rm` stores the device pointer in the device's own `+0xa0`
   field.  Device-table slot `+0x338` is `_nv023017rm`, installed by
   `_nv003116rm`; it returns `*(device + 0x21b0)`.  Its exceptional
   fallback uses the canonical device's `+0x21b0` field when this device is
   not canonical and device `+0xac0` is clear.
2. `_nv015167rm` makes `*(device + 0x21b0)` point to the embedded
   device-control block at device `+0x2130`, and stores the chip-HAL
   pointer at control `+0x170`.  The chip HAL is the `0x1218`-byte object
   constructed by `_nv003584rm`, which stores its own pointer at HAL
   `+0x170`.
3. Chip-HAL slot `+0x7f8` (`_nv020410rm`) selects the per-device
   engine-context state, and `_nv029593rm` maps its backing instance
   memory.
4. For Kepler, chip-HAL slot `+0x888` is `_nv020226rm`.  The SEC-capable
   `_nv020227rm` variant handles `0x28c40800` itself and delegates
   GRAPHICS to `_nv020226rm`, so both give the same GRAPHICS result.
   `_nv020226rm` maps GRAPHICS descriptor `0xd334df00` to instance
   offsets `0x210/0x214`.  The other recovered pairs are
   `0x28c40800 -> 0x220/0x224`, `0x793ceb00 -> 0x230/0x234`,
   `0x793ceb01 -> 0x240/0x244`, `0x718b3d00 -> 0x250/0x254`,
   `0x40446900 -> 0x260/0x264`, `0x70661f00..02 -> 0x270/0x274`, and
   `0xe97b6c00 -> 0x290/0x294`.
5. Chip-HAL slot `+0x890` (`_nv020225rm`) encodes the context VA as
   `low = (va & 0xfffff000) | 4` and `high = (va >> 32) & 0xff`.
   `_nv020303rm` stores low, then high, into the mapped instance at the
   selected offsets.  If HAL `+0xf6e` is nonzero, it repeats the same pair
   after forcing the `0xd334df00` mapping.
6. The final slot-`0xd40` hook is `_nv020876rm` for Kepler: `xor eax,eax;
   ret`.  It performs no register write.  The non-stub `_nv020875rm`, which
   sets the newer RAMIN target bits, belongs to another constructor branch.
7. The relevant RM-control entry is recovered as well.  Seven generic class
   handlers (`_nv009899rm`, `_nv023716rm`, `_nv023790rm`, `_nv024620rm`,
   `_nv024958rm`, `_nv025107rm`, `_nv025133rm`) form a GRAPHICS control
   identifier by ORing `0xd334df00` into an engine-specific value, pass
   subcommand `10`, and call chip-HAL slot `0x5e8`.  For Kepler that slot
   contains `_nv020303rm`, the body carrying the diagnostic name
   `fifoCommitEngineContext_GK104`.  The complete exported 470 control table
   is recovered separately in section 3.2; this entry is one path into that
   table, not a substitute for it.

So Kepler's GRAPHICS context-pointer pair is written to **mapped
channel-instance memory**, not to BAR2/RAMIN/RAMFC registers.  Nouveau
corroborates the ownership, offsets and tag independently:
`gk104_ectx_bind` writes `chan->inst` at `0x210/0x214` with the context
address ORed with `4`.  Nouveau writes the full upper word; the
proprietary body's explicit `0xff` high-word mask is read from the 470
binary.  The absence of a direct context-pointer MMIO store is bounded to
that pair of words and the final `0xd40` hook; it does not claim that the
complete commit body or all binding setup is free of MMIO.  The exact
evidence and owner chain are in `evidence/Kepler470CommitPath.txt` and
`evidence/Kepler470SchedulerBodies.txt`.

### 3.2 The complete exported RM-control catalogue

The 470 module's NVOC tables are now decoded independently of the GRAPHICS
commit path.  The recovered catalogue has:

* **216 resource-list rows**, a 56-byte table at `.data+0x2aea0`;
* **108 internal class definitions**: 105 resource-backed definitions and
  three ancestor-only definitions whose exported methods are reachable
  through a resource class's cast chain;
* **49 classes with exported methods**; and
* **1,633 exported methods**, with 1,633 distinct method IDs.

The three relevant layouts are exact:

```
resource record (56 bytes)
  +0x00 external class ID (u32)
  +0x08 pointer to internal NVOC_CLASS_DEF
  +0x18 zero-terminated list of allowed parent class IDs
  +0x24 resource flags

NVOC_CLASS_DEF (0x28 bytes)
  +0x00 object size (u32)
  +0x04 internal class ID (u32)
  +0x08 provider pointer
  +0x10 object constructor
  +0x18 cast information
  +0x20 exported-method information

NVOC_EXPORTED_METHOD_DEF (32 bytes)
  +0x00 handler pointer
  +0x08 flags (u32)
  +0x0c access right (u32)
  +0x10 method ID (u32)
  +0x14 parameter size (u32)
```

The principal classes relevant to Kepler are therefore exact, without
inventing a new admission path:

| External class ID(s) | Internal class ID | Exported methods |
|---|---:|---:|
| `0xa0c0`, `0xa097` and the other compute/graphics generation aliases | `0x097648` | 0 |
| `0xa06f`, `0xa16f` and the other channel generation aliases | `0x5d8d70` | 42 |
| `0xa0b5`, `0xb0b5` and the other copy generation aliases | `0x56ca55` | 0 |
| `0xa06c` | `0x625588` | 9 |
| `0x9170`, `0x9270`, `0x9470`, `0x9570`, `0x9770`, `0x9870` | `0x6de38f` | 30 |
| `0x73` | `0x41f4f2` | 217 |
| `0x80` | `0xe0ac20` | 88 |
| `0x2080` | `0x4b01b3` | 749 |

The class table does not by itself admit a class or prove physical support.
The committed evidence is `evidence/Kepler470RmControlCatalogue.txt` and its
machine-readable `evidence/Kepler470RmControlCatalogue.json`; the decoder is
`tools/decode_rmapi_tables.py`.

### 3.3 The proprietary OR-form dispatch inventory

The 470 also forms internal control identifiers with the exact convention

```
control_id = descriptor | selector
subcommand = immediate in R8D
body       = chip_hal[slot], with chip_hal loaded from engine+0x170
```

The bounded extraction of that form finds **29 exact call sites** in **17
functions**: 25 generic class sites and four non-generic sites.  They use two
descriptor bases (`0xd334df00` and `0x793ceb00`) and five chip-HAL slots
(`0x268`, `0x5e8`, `0x618`, `0xa48`, and `0xd48`).  All five GK104 bodies
are now exact:

| Chip-HAL slot | GK104 body |
|---:|---|
| `0x268` | `_nv020512rm` |
| `0x5e8` | `_nv020303rm` |
| `0x618` | `_nv020866rm` |
| `0xa48` | `_nv020367rm` |
| `0xd48` | `_nv020305rm` (the exact `repz ret` body) |

The last two are selected by the GK104 chip-info fields `+0x10 = 0x000f`
and `+0x12 = 0x0000`; a bounded CFG evaluation selects `_nv020367rm` and
`_nv020305rm`, while the `+0x12 = 2` control selects the alternate
`_nv020306rm` body.  `evidence/Kepler470RmControlDispatch.txt` records every
selector source, descriptor, subcommand, slot, load/call address, thunk
relocation, and branch proof.  Its generator is
`tools/inventory_rm_control_dispatch.py`.

This inventory is exact for the stated OR-form convention.  It is not an
absence claim for identifiers formed through other instructions or for
dispatch paths that do not use the chip-HAL function-pointer table.

**The 580's HAL slot numbering does not carry over.**  The repository's
580-derived legacy HAL names two slots: `0x160` is `_nv040639rm`, which
waits for `PRI_FIFO_SPACE` (`0x100c80`) to become nonzero, and `0x168` is
`_nv040663rm`, which triggers and then waits for `PRI_FIFO_EMPTY`.  In the
470 those offsets hold `_nv036622rm` and `_nv036377rm`, and both *send an RM
control message* rather than touching `0x100c80`.  The two drivers have the
same kind of structure -- a chip HAL object of function-pointer slots -- but
the slot-to-operation mapping differs between the vintages, so a Kepler port
cannot carry the 580's slot numbering over.

## 4. Kepler page-table geometry (from `nvidia-uvm.ko`)

> **Source oracle.** The NVIDIA 470.256.02 `.run` ships the complete UVM
> source, including the Kepler implementation.  That is the same class of
> oracle this repository already uses for the 580 line, where
> `analysis/closed-driver-580/uvm.md` lists
> `reference/open-gpu-kernel-modules-580.178.04/kernel-open/nvidia-uvm` and
> `/usr/src/nvidia-srv-580.178.04/nvidia-uvm` as `[S]` sources beside the
> binary.  The 470 UVM source is therefore used here as `[S]`, and the binary
> readings below as `[A]/[D]/[E]`, with the two cross-checked against each
> other.
>
> * `NVIDIA-Linux-x86_64-470.256.02.run`, SHA-256
>   `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`;
>   the source lives in `kernel/nvidia-uvm/` inside it.
> * `kernel/nvidia-uvm/uvm_kepler_mmu.c`, SHA-256
>   `a16a267691114ed45a6e96e39481d54abca6d9f0f548c1e662263711bc27e700`.
> * `kernel/nvidia-uvm/hwref/kepler/gk104/dev_mmu.h`, SHA-256
>   `6e2a52b9e5c8f9e918961c68f41039a7d2482ec5f8f668863e4182fd32fdbe78`.
>
> The `.run` is **not committed** (it is a proprietary NVIDIA artifact).  The
> RM source is **not** in it: `kernel/` carries the kernel-interface module
> and the UVM, but not `resman`, so the 42 Kepler HAL bodies and the RM
> control table remain binary-only.

The 470 UVM module carries a **dedicated Kepler-named page-table
implementation**.  Its geometry and entry encoding are the same as the
repository's Maxwell1 MMU V1 implementation; the distinct function names do
not denote a distinct format:

```
entry_offset_kepler        entry_size_kepler
entries_per_index_kepler   index_bits_kepler_64 / index_bits_kepler_128
alloc_4k_kepler            alloc_64k_memory_kepler / alloc_128k_memory_kepler
allocation_size_kepler_64  allocation_size_kepler_128
page_sizes_kepler_64       page_sizes_kepler_128
```

### 4.0 The geometry, from the source

`uvm_kepler_mmu.c` gives the values directly, and the binary agrees:

| Function | Value | Meaning |
|---|---|---|
| `entry_size_kepler(depth)` | `8` | **8 bytes per page-table entry** (`depth < 2`) |
| `num_va_bits_kepler()` | `40` | **40-bit VA** |
| `page_table_depth_kepler(page_size)` | `1` | leaf depth **1**; two levels: depth 0 PDE + depth 1 PTE |
| `page_sizes_kepler_64()` | `64K \| 4K` | 64 KiB big pages plus 4 KiB |
| `page_sizes_kepler_128()` | `128K \| 4K` | 128 KiB big pages plus 4 KiB |
| `index_bits_kepler_64(depth, page_size)` | depth 0 → **14**; depth 1 → **14** (4 KiB) / **10** (64 KiB) | |
| `index_bits_kepler_128(depth, page_size)` | depth 0 → **13**; depth 1 → **15** (4 KiB) / **10** (128 KiB) | |

**Correction to an earlier reading of the binary.** The earlier note here
recorded the index bits as "10 for 64 KiB pages, 14 for 128 KiB" and, for the
128 KiB variant, "base 13, +5x the 64 KiB index bits".  Both were wrong: the
functions are **depth-dependent**, and the `LEA EAX,[RAX+RAX*4+0xa]` in
`index_bits_kepler_128` operates on the *4 KiB test result* (0 or 1), not on
the 13.  The binary reads correctly as

```
index_bits_kepler_64:   page_size == 4K ? 14 : (depth == 0 ? 14 : 10)
index_bits_kepler_128:  depth == 0 ? 13 : (page_size == 4K ? 15 : 10)
```

which is exactly the source.  The entry size, VA width, depth and page-size
sets of the earlier reading were correct.

Kepler therefore uses the **same page-table format as Maxwell1's MMU
V1**: two levels (depth 0 PDE, depth 1 PTE), 8-byte entries, and a 40-bit
VA.  The 64 KiB index widths are 14/14/10 and the 128 KiB widths are
13/15/10 in both; both support 64 KiB and 128 KiB big pages plus 4 KiB
pages.  The shipped 580 Maxwell C encoder and the repository's
`src/nvidia/src/uvm/mmu_v1.rs` have the same PDE/PTE construction as the
470 Kepler encoder.

The 470 UVM's architecture chain independently proves the sharing:
Kepler is the root, and Maxwell1 inherits Kepler's `mmu_mode_hal`.  Thus in
this driver vintage Maxwell1 and Kepler literally use the same UVM MMU
implementation.

Accordingly, Kepler's repository format tag is `MmuFormat::Ver1`, the same
as Maxwell1's.  This is the repository's page-table format classification;
it is not a claim about a separate formal NVIDIA GMMU version number for
Kepler.

### 4.1 The Kepler page-table entry format

`hwref/kepler/gk104/dev_mmu.h` gives the layout in source form, and
`make_pde_kepler` / `make_pte_kepler` build it.

**PDE** — one 64-bit entry holding *two* 32-bit halves, the **big** page in
the low half and the **small** page in the high half:

| Bits | Field |
|---|---|
| 0..1 | `PDE_APERTURE_BIG` (invalid / video / sys-coherent / sys-non-coherent) |
| 2..3 | `PDE_SIZE` (FULL / HALF / QUARTER / EIGHTH) |
| 4..31 | `PDE_ADDRESS_BIG_SYS` (28 bits); `PDE_ADDRESS_BIG_VID` is bits 4..28 and `PDE_ADDRESS_BIG_VID_PEER` bits 32..60 |
| 32..33 | `PDE_APERTURE_SMALL` |
| 34 | `PDE_VOL_SMALL` |
| 35 | `PDE_VOL_BIG` |
| 36..63 | `PDE_ADDRESS_SMALL_SYS` (28 bits); `PDE_ADDRESS_SMALL_VID` bits 36..60 and `..._PEER` bits 64.. |

`make_pde_kepler` asserts `depth == 0` and ORs
`big_half_pde_kepler(phys_allocs[MMU_BIG])` with
`small_half_pde_kepler(phys_allocs[MMU_SMALL])` — the two halves are
independent, which is why the binary builds the entry from two source
descriptors.

**PTE** — one 64-bit entry:

| Bits | Field |
|---|---|
| 0 | `PTE_VALID` |
| 1 | `PTE_PRIVILEGE` |
| 2 | `PTE_READ_ONLY` |
| 3 | `PTE_ENCRYPTED` |
| 4..31 | `PTE_ADDRESS_SYS` (28 bits); `PTE_ADDRESS_VID` bits 4..28, `PTE_ADDRESS_VID_PEER` bits 32..60 |

The binary readings agree with this: the two frame numbers at bit 4 and bit
`0x24`, the access bits at 0 and 2, the aperture / volume bits at 32..35, and
the read-only bit at 63.

`unmapped_pte_kepler` is worth noting for the driver work: for a big page it
sets `PRIVILEGE` and clears `VOL`, because the MMU still reads the `VOL` and
`PRIVILEGE` fields of an invalid entry, and that is what makes invalidating a
mixed PDE range fast.

### 4.1a The interface, and what it says about Kepler

The 470 UVM carries the per-architecture MMU as a vtable,
`uvm_mmu_mode_hal_struct`, with fourteen operations:

```
make_pte  make_sked_reflected_pte  make_sparse_pte  unmapped_pte
poisoned_pte  make_pde  entry_size  entries_per_index  entry_offset
index_bits  num_va_bits  allocation_size  page_table_depth  page_sizes
```

Kepler fills it twice -- once for 64 KiB big pages and once for 128 KiB --
and the generic walk in `uvm_mmu.c` uses it.  The repository's
`src/nvidia/src/uvm/mmu_v1.rs` is Maxwell1's instance of the same interface.
The two implementations agree on the complete format: two levels (depth 0
PDE, depth 1 PTE), 8-byte entries (one entry packs the big and small
halves), the same index bit counts (14/13 at the top, 14/15 and 10 below), a
40-bit VA, and the same 64 KiB / 128 KiB big-page variants.

**And the 470 UVM's architecture chain makes Kepler the root.**  The chain is
a *parent* chain -- `ops_init_from_parent` copies each architecture's unset
operations from its parent -- and it runs

```
GK100 -> GK110 -> GK200 -> GM000 -> GM200 -> GP100 -> GV100 -> TU100 -> GA100
```

with GK100 (Kepler) at the root supplying `uvm_hal_mmu_mode_kepler`.  GK110
and GK200 inherit it; **GM000 and GM200 inherit it too**, because neither
sets its own `mmu_mode_hal`; Pascal, Volta, Turing and Ampere each override
it.

So in this driver vintage the repository's own reference chip -- Maxwell1 --
takes its MMU geometry from Kepler, and Kepler's is the base every later
architecture inherits from unless it overrides.  That is the same shape as
the class-ID inheritance chains in section 2.4a: **Kepler is the root of the
470's inheritance chains**, and the geometry the later generations carry
descends from it.

`evidence/Kepler470MmuGeometry.txt` carries the vtable, the chain and the
geometry functions.

### 4.2 The 470 UVM's per-architecture HAL init
`nvidia-uvm.ko` exports one `uvm_hal_<arch>_arch_init_properties` per
architecture, and the 470 module's are present for Kepler, Maxwell, Pascal,
Volta, Turing and Ampere:

```
uvm_hal_kepler_arch_init_properties    (180 bytes)
uvm_hal_maxwell_arch_init_properties   (173 bytes)
uvm_hal_pascal_arch_init_properties    (260 bytes)
uvm_hal_volta_arch_init_properties     (241 bytes)
uvm_hal_turing_arch_init_properties    (231 bytes)
uvm_hal_ampere_arch_init_properties    (241 bytes)
```

Kepler's and Maxwell's are nearly identical: both set the same five 64-bit
properties (`+0x4cd0`, `+0x4cd8`, `+0x4cf0`, `+0x4cf8`, `+0x4d00`), and the only
architectural difference is Kepler's extra `+0x4c98` property and the
`+0x4ca0` byte (`1` for Kepler, `0` for Maxwell) that selects the big-page
variants. Pascal then diverges: it adds `+0x4cc4`, `+0x4cc8` and `+0x4cb4`,
and sets `+0x4cb0` from `uvm_force_prefetch_fault_support`.

Those architecture-property differences do not change the page-table
format.  The repository's `MmuFormat::Ver1` covers the shared Kepler/Maxwell
format, while Pascal and later use `Ver2`; the UVM source comparison and
the 470 inheritance chain establish that split without assigning Kepler a
separate format tag.

## 5. The kernel module only carries UVM stubs

Worth recording because it changes where the work is: the 470 kernel module exports
UVM *interface* functions only (`nvUvmInterfaceSetPageDirectory`,
`nvUvmInterfacePmaAllocPages`, ...), while the page-table implementation lives in
the separate `nvidia-uvm.ko`. A Kepler target therefore needs **both** modules analysed:

| Artifact | Size | Symbols | Contains |
|---|---:|---:|---|
| `nvidia.ko` | 42.7 MB | 38,640 `_nv*rm` | RM implementation, the Kepler HAL bodies, boot/id decode |
| `nvidia-uvm.ko` | 2.6 MB | 3,379 functions | the page-table implementation, VA-space setup |

`nvidia-uvm.ko` is also unstripped, and its 470 tree carries the `nvidia-uvm` source
names in the symbols (`uvm_gpu_init_va_space`, `allocate_page_table`,
`allocation_sizes_for_big_page_size`), which makes the 580-era `uvm_maxwell.c`
comparison in the project directly applicable.

## 6. Where the 470 driver's firmware comes from

This was measured, and it came out differently from what the 580 driver
does. Four independent checks:

| Check | Result |
|---|---|
| The 470 module's `.modinfo` | declares exactly **one** firmware: `nvidia/470.256.02/gsp.bin`. There are **no** per-chip `.fw` entries, unlike the 580 line's `gm20x.fw` / `gv100.fw` packs. |
| The firmware directory on the target (`/lib/firmware/nvidia/470.256.02/`) | contains **only** `gsp.bin` (36,790,208 bytes, SHA-256 `ac926a8fdbf94ffcc28e034eab1b70240ff1d4e26beb581d597bd3340c1cd0aa`). |
| What `gsp.bin` is | an **ELF64 RISC-V** image (the GSP-RP0 firmware). Its per-chip sections are `.gnext_*` and `.tu10x_*` (Turing) and `.ga10x_*` and `.ga100_*` (Ampere) — **there is no Kepler section at all** (`readelf -SW gsp.bin`, 44 sections, zero matching `gk`/`kepler`). |
| The 470 kernel module's own data | carries **no** firmware payload: no zlib stream decodes anywhere in its initialized data (`tools/find_embedded_firmware.py`), and there is no 580-style firmware descriptor table (`tools/find_firmware_descriptors.py`). |

So `gsp.bin` is **irrelevant to Kepler**: Kepler has no GSP-RP0, and the
bundle contains only Turing and Ampere images. The 470 kernel module
imports the Linux `request_firmware` / `release_firmware` API, but only to
fetch `gsp.bin`.

What the module *does* export is the userspace firmware interface:

```
nv_put_firmware        nv_get_firmware        nv_firmware_path
nv_is_rm_firmware_active     rm_firmware_active (module parameter)
```

**Correction (2026-12-11): two claims in this section were wrong.** The
per-chip firmware is *not* installed by the 470 driver, and it is *not* loaded
by the userspace driver.  Both are settled by
`evidence/Kepler470FirmwareSource.txt`, which is committed evidence.

### Where the images are, and who provides them

Kepler's per-chip falcon and PMU images are at
**`/lib/firmware/nvidia/gk20a/`** (`GK20A` is NVIDIA's name for the GK104 /
GTX 770 family), as zstd-compressed per-chip files:

| File | Compressed | Decompressed | What it is |
|---|---:|---:|---|
| `fecs_inst.bin.zst` | 8,064 | 15,356 | FECS falcon instructions |
| `fecs_data.bin.zst` | 411 | 1,920 | FECS falcon data |
| `gpccs_inst.bin.zst` | 4,267 | 8,171 | GPCCS falcon instructions |
| `gpccs_data.bin.zst` | 468 | 1,800 | GPCCS falcon data |
| `sw_method_init.bin.zst` | 2,232 | 10,304 | PMU software-method init table |
| `sw_bundle_init.bin.zst` | 1,515 | 6,696 | PMU bundle init |
| `sw_ctx.bin.zst` | 995 | 4,464 | PMU context image |
| `sw_nonctx.bin.zst` | 525 | 1,360 | PMU non-context image |

The instruction images begin `d0 00 10 00` (FECS) and `d0 00 08 00`
(GPCCS), the NVIDIA Falcon ucode signature.

**They are provided by the `linux-firmware` distribution package**, not by any
NVIDIA 470 package:

```
$ dpkg -S /lib/firmware/nvidia/gk20a/fecs_inst.bin.zst
linux-firmware: /lib/firmware/nvidia/gk20a/fecs_inst.bin.zst
```

That matters for the project's purpose.  `linux-firmware` is maintained by
the distribution and does not depend on NVIDIA's driver packages, so these
images **already outlive NVIDIA dropping support** -- the same property the
project's own `nvdriver-firmware` store gives the GSP images.  The 470
packages are gone from most distributions; `linux-firmware` is not.

### The 470 driver never reads them

The claim "the 470 driver installs them at `/lib/firmware/nvidia/gk20a/`" is
false.  The built module carries exactly two firmware path strings:

```
nvidia/470.256.02/gsp.bin
nvidia/470.256.02/gsp_log.bin
```

and NVIDIA's own published 470 kernel source has exactly **one**
`request_firmware` call site, reached only through `nv_firmware_path()`,
which serves exactly two firmware types:

```c
/* kernel/nvidia/nv.c */
#define NV_FIRMWARE_GSP_FILENAME     "nvidia/" NV_VERSION_STRING "/gsp.bin"
#define NV_FIRMWARE_GSP_LOG_FILENAME "nvidia/" NV_VERSION_STRING "/gsp_log.bin"
MODULE_FIRMWARE(NV_FIRMWARE_GSP_FILENAME);

/* kernel/nvidia/nv.c:3686 -- the only request_firmware() in the 470 tree */
if (request_firmware(&fw, nv_firmware_path(fw_type), nvl->dev) != 0)
```

The userspace libraries do not reference the images either: neither
`libcuda.so.470.256.02` nor any other extracted userspace library contains
the string `gk20a` or any of the eight file names.  So the "the per-chip
images are loaded by the userspace driver" claim is false as well -- and with
it goes the idea of a "firmware upload channel" to establish.  There is no
upload: the proprietary driver has no route to these files at all.

### Where the 470 driver keeps its own per-chip data

Inside the module instead, in the resource-manager blob
(`kernel/nvidia/nv-kernel.o_binary`, 41,624,296 bytes, an unstripped ELF
relocatable with 41,397 `_nv*rm` symbols).  Its per-chip entries are
**encrypted netlists**: a header with a build stamp, a 16-byte digest and a
high-entropy payload.

```
Jun 28 2019 12:06:24 ... 16-byte digest ... high-entropy payload
Apr 28 2023 20:25:25 ... 16-byte digest ... high-entropy payload
```

None of the eight `gk20a` images occurs verbatim in the module or in the blob,
and their own build stamp (`Jan 17 2014`, inside `fecs_data.bin`) does not
occur there either.  The repository's own packed-descriptor scan -- the shape
the 580 driver uses, run on the 470 blob with the 580 artifact's SHA-256
check removed -- finds **zero** descriptors of that shape: the 470 netlist
blob uses a different packing, so the repository's existing 580 tooling does
not apply to it unchanged.  (The 580 blob itself was not available on this
host, so that scan has no positive control here; the committed
`tools/find_firmware_descriptors.py` result over the 470 modules is the
controlled one.)

### What this means for a clean-room Kepler driver

- **The firmware dependency is already solved, and by the distribution.**
  The images exist at a known path with known names and digests, in the
  standard `nvidia/<chip>/` placement -- the same placement the 580 line
  already loads its per-chip images from (`nvidia/ad102/gsp/bootloader-580.bin`,
  `nvidia/tu102/gsp/...`).  A Kepler target would load
  `nvidia/gk20a/fecs_inst.bin` and its seven siblings through the ordinary
  Linux firmware loader, with the project's private store
  (`nvdriver/<version>/...`) as the fallback when a distribution drops them.
  **No new installer work is required**, and the private-store mechanism that
  already exists covers the fallback.

  The one thing this does *not* give is parity with the proprietary driver:
  the images the open stack loads are the distribution's copies, not the
  bytes inside the 470's encrypted netlists.  A Kepler target that has to
  match the proprietary driver exactly would need those bytes, and getting
  them means decrypting the netlists -- a separate piece of work, and one
  the open stack's route does not need.
- **The consumer of those images is the open-source stack, and the set
  matches exactly.**  nouveau's in-kernel NVKM lists the per-chip firmware
  names in one run:

  ```
  sw_nonctx  sw_ctx  sw_bundle_init  sw_method_init
  fecs_inst  fecs_data  gpccs_inst  gpccs_data
  ```

  -- the same eight roles the inventory records, and exactly the eight files
  `linux-firmware` provides in `nvidia/gk20a/`.  Its per-chip path is
  `drivers/gpu/drm/nouveau/nvkm/subdev/instmem/gk20a.c`, which is where the
  directory name comes from
  (`evidence/Kepler470FirmwareConsumers.txt`).

  So the two stacks need the same image *roles*; the proprietary driver has
  its own copies inside the encrypted netlists, and the open stack reads the
  distribution's copies.
- **What remains proprietary is the RM code, not the firmware.**  For Kepler
  the firmware half of "survive NVIDIA dropping support" is already covered by
  `linux-firmware`; what a clean-room driver replaces is the resource
  manager.

The 470 `.run`'s own `firmware/` directory holds only `gsp.bin`; the
per-chip directories come from `linux-firmware`, not from the installer.

## 7. What is still unknown

- The **admission gate**, now much smaller than it looked. `hardware::chip_dispatch`
  (`src/nvidia/src/hardware.rs:227`) selects a chip tuple with
  `boot42 != 0 && t.architecture == (boot42 >> 24) & 63
  && t.implementation == (boot42 >> 20) & 15` — and section 1.3 shows that the
  470 driver uses the **same shape** of table, with the same architecture
  numbering, and Kepler at `0x10`.  So the change is a table, not a mechanism:
  the 470 chip table has to be added alongside the 580 `CHIPS` fixture, with
  its own provenance, and `ArchFamily::from_boot42_arch` needs the
  `0x10 => Kepler` arm (which is now in place).
  - The `CHIPS` table is a hash-pinned fixture recovered from the 580
    original (`abi/hardware/chip-tuples.json`, 113 tuples), so the 470
    table needs its own reviewed provenance rather than being appended to
    that one.
  - The 470 chip table is recovered (section 1.3) and is machine-readable with
    its own provenance, but how the 470 driver maps each `(architecture,
    implementation)` pair onto its per-chip HAL entry point is still to be
    established: section 1.1 shows the table has 142 populated chip slots,
    and which chip code each slot stands for has not been pinned.
- The **full exported RM-control catalogue** for the 470 line is no longer
  open: section 3.2 recovers all 1,633 exported methods, their parameter
  sizes and flags, their handlers, and their class ownership.  Semantic
  control names remain a presentation concern where the binary does not
  carry them; the catalogue itself is complete and does not depend on the
  580 table.
- The **page-table interface** is no longer open: section 4.1a settles it.
  Kepler and Maxwell1 use the same two-level, 8-byte-entry, 40-bit V1
  page-table format and the same PDE/PTE construction.  The 470 UVM's
  architecture chain makes Maxwell1 inherit Kepler's MMU implementation.
  The plan's `memory` domain is therefore recorded as `reuse`, with
  interface `[1, 0]` matching the Maxwell1 reference interface `[1, 0]`.
  This is the repository's format classification, not a separate formal
  NVIDIA GMMU version-number claim for Kepler.
- The **interconnect** is no longer open either.  Kepler has no link, and
  neither does the reference chip: the link was introduced with the Pascal
  Tesla P100, the 470's architecture ladder puts Kepler three generations
  below Pascal, the 470 UVM's host and copy-engine class tables carry no
  link class for any architecture, and the classes the 470 dispatches for
  Kepler are channel, graphics, copy, compute, NVDEC, NVENC and display.
  The plan's `interconnect` domain is recorded as `absent`
  (`evidence/Kepler470Interconnect.txt`).
- The **remaining nine domains** are no longer open either, because the HAL
  recovery settles whether Kepler contributes a per-chip body to each of
  them.  Kepler's 46 per-chip names are all `bus`, `fifo`, `flcn`, `sec`,
  `rc`, `dma`, `gr`, `lpwr` and `_memmgr`; **not one of them is a compute,
  media or display body**.  So:

  | domain | decision | why |
  |---|---|---|
  | `compute` | `reuse` | no per-chip compute body; the common implementation serves Kepler, and only the class ID differs |
  | `media` | `reuse` | no per-chip NVDEC or NVENC body; only the class ID differs |
  | `display` | `reuse` | no per-chip display body; Kepler takes the shared display class `0x9170` |
  | `scheduler` | `changed` | twelve `fifo` bodies, nine of them on slots no generation shares |
  | `graphics` | `changed` | `grWaitIdle` and `grWaitIdleForSwMethod` are per-chip |
  | `copy` | `changed` | `dmaAllocMapping`, `dmaFreeMapping` and `dmaMapBuffer` are per-chip |
  | `power_thermal` | `changed` | `lpwrInitializeDoublePrecisionState` is overridden for GK110; the PMU boot path is per-chip too |
  | `firmware` | `changed` | six `flcn` bodies replace common implementations |
  | `interrupt_reset` | `changed` | four `rc` watchdog bodies are per-chip |

  The plan is therefore **complete**: `planning_complete` is true and
  upstream's checker reports four `reuse`, six `changed`, one `absent` and
  no `unknown` domains.  The interface version convention is recorded in
  the plan's builder: `[1, 0]` is the repository's current component
  interface and `[2, 0]` is the revision required by the changed domains.
  The memory domain uses `[1, 0]` for both Kepler and the Maxwell1
  reference because they share the repository's MMU V1 page-table interface.

  What a decision is not is a support claim: upstream's own document says so
  ("A decision is unknown, reuse, changed, new or absent; it is not a
  compatibility or activation state"), and the plan's scope line says the
  same.  Nothing here admits a Kepler card.
- The **firmware bundle** is no longer an open question, in either direction.
  Section 6 establishes that the 470 kernel module carries **no** firmware
  payload, that `gsp.bin` has no Kepler section, and that the 470 stack never
  reads the per-chip images at all: they are provided by `linux-firmware` at
  the standard `nvidia/gk20a/` path, so a clean-room target loads them
  through the ordinary Linux firmware loader with the project's private store
  as the fallback.  What is *not* established is which of those images the
  Kepler's falcon HAL actually consumes, and in what order.
- Whether the **ACR/PMU/FECS boot sequence** for Kepler matches any existing path.
  The 470 module's `flcn` bodies (6, including `flcnBootstrapWithNoLoader`) suggest it
  does not.

## 8. How this was produced

```sh
export GHIDRA_INSTALL_DIR=/mnt/build/ghidraStuff/ghidra_12.2_PUBLIC   # >= 12.2 required
export JAVA_HOME=/opt/openjdk-bin-21.0.8_p9

analyzeHeadless analysis/closed-driver-470/projects/kepler470 kepler470 \
    -import analysis/closed-driver-470/nvidia.ko
analyzeHeadless analysis/closed-driver-470/projects/kepler470 kepler470 \
    -import analysis/closed-driver-470/nvidia-uvm.ko

python3 analysis/closed-driver-470/tools/kepler_rea.py \
    --project analysis/closed-driver-470/projects/kepler470
```

The shared MMU V1 evidence and its generation plan are reproducible with:

```sh
python3 analysis/closed-driver-470/tools/compare_kepler_mmu_geometry.py \
    --uvm-src <470 kernel/nvidia-uvm dir> \
    --repo "$PWD" \
    --out analysis/closed-driver-470/evidence/Kepler470MmuGeometry.txt
python3 analysis/closed-driver-470/tools/build_kepler_plan.py \
    --out analysis/generation-review/kepler-gk208-plan.json
python3 analysis/closed-driver-470/tools/verify_kepler_claims.py
```

The Ghidra project and the two `.ko` files are build products and are not committed;
`projects/README.md` records how to recreate them.

Two facts in this document come from the module's **relocation table** rather
than from Ghidra, because the module is a relocatable ELF and Ghidra's
address space is not the file's:

```sh
python3 analysis/closed-driver-470/tools/find_kepler_hal_bodies.py \
    analysis/closed-driver-470/nvidia.ko \
    --out analysis/closed-driver-470/evidence/Kepler470HalBodies.txt

python3 analysis/closed-driver-470/tools/inventory_kepler_firmware_source.py \
    --kernel-src <the 470 kernel source tree> \
    --module analysis/closed-driver-470/nvidia.ko \
    --rm-object <the 470 kernel source's nvidia/nv-kernel.o_binary> \
    --out analysis/closed-driver-470/evidence/Kepler470FirmwareSource.txt
```

`verify_kepler_claims.py` re-checks every claim in this document against the
committed evidence.
