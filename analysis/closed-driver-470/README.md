# closed-driver-470 — NVIDIA 470.256.02 Kepler oracle

Study workspace for the GeForce GTX 770 (GK104, sm_30) parity target.
See `BRIEF.md` for scope, architecture notes, and the rules that apply here.

## Obtaining the oracle

The 470 module is the DKMS build shipped by `nvidia-dkms-470-server`:

```sh
# on a host with the 470 driver installed
modinfo -n nvidia
zstd -dc /lib/modules/$(uname -r)/updates/dkms/nvidia.ko.zst > nvidia.ko
sha256sum nvidia.ko
```

Expected for 470.256.02 on `6.8.0-58-generic`:

```
4cb77d9dfb3ce96d9d134bce21fe33007e636c5fae96a13e2d1e12f5d7ba20ac  nvidia.ko
```

The module is **not stripped** and carries the full `_nv*rm` symbol table, so no symbol
recovery step is needed before REA.

## REA

`inspect_kernel_module` handles this artifact directly (ELF64 ET_REL). For Ghidra-level
work, open the file with the `ghidra` provider rather than the `nv-kernel.o_binary` used
for 580 — this is a kernel module, not the RM object.

The shared Ghidra project for 580 is read-only and must not be mutated; create a separate
project for 470.

### Ghidra version

**Ghidra 12.2.0 or newer is required.** The REA provider's Ghidra bridge does not
accept 12.1.x for this work, and several 12.2 API changes affect the scripts in
`scripts/`:

| Change | Effect on these scripts |
|---|---|
| `Symbol.getSize()` removed | object sizes come from the listing's defined data, or from `readelf -sW` |
| `Function.getAddress()` removed | use `Function.getEntryPoint()` |
| `Function.getInstructions()` removed | use `Listing.getInstructions(function.getBody(), true)` |
| `Relocation.getSymbol()` removed | resolve the target through `SymbolTable.getPrimarySymbol` |
| `RelocationTable.getRelocations()` returns `Iterator<Relocation>` | iterate with `hasNext()`/`next()` |
| `RelocationManager.RelocationIterator` is private | use the public `RelocationTable` API |
| `Program.getAddress(long)` removed | use `AddressFactory.getDefaultAddressSpace().getAddress(long)` |
| `MemoryBlock.getPermissions()` / `isReadOnly()` removed | use `MemoryBlock.isWrite()` |

A stale script in `scripts/` breaks the whole script path (Ghidra compiles every
`.java` file in the path before running any of them), so the scripts are kept
compile-clean.

## Contents

| Path | What |
|---|---|
| `BRIEF.md` | Scope, architecture, rules, deliverable format |
| `KEPLER_FACTS.md` | The derived Kepler facts: architecture, class IDs, HAL surface, MMU geometry |
| `nvidia.ko` | The 470.256.02 module (untracked; see below) |
| `nvidia-uvm.ko` | The 470.256.02 UVM module (untracked; see below) |
| `rm_syms.txt` | 38,565 unique `_nv*rm` symbol names from the module |
| `repo_rm.txt` | 4,542 `_nv*rm` names referenced by this repo (580 vintage) |
| `overlap.txt` | The 2,180 class names common to both |
| `chip-tuples.json` | The 470's own chip-tuple table (82 rows), with `provenance.json` |
| `scripts/` | Ghidra scripts that produce every value in `KEPLER_FACTS.md` |
| `tools/` | Host-side scripts: class-table scanning, evidence extraction, the HAL-body, HAL-layout, commit-path, RM-control-table and firmware-source recoverers |
| `evidence/` | The raw output of each script, committed, including `Kepler470RmControlCatalogue.txt` (the complete exported-control table), its machine-readable JSON form, and `Kepler470RmControlDispatch.txt` (the exact OR-form dispatch inventory) |

`nvidia.ko` (42 MB) and `nvidia-uvm.ko` (2.6 MB) are **not committed** — they are
proprietary NVIDIA artifacts. Fetch them with the command above and verify the digests.
The derived text files are small and are committed as evidence.

### The HAL is a function-pointer table, and the names identify the bodies

The 470 driver dispatches its per-chip HAL through function-pointer slots.
Each named HAL body carries its **name** as a string literal
(`busCreateFbSegment_GK104`, `fifoChannelGroupEnable_GK110`,
`flcnLoadUcode_GK104`, ...), but those literals are diagnostic labels used by
the body's logging and assertion path, not dispatch keys.  A named body is
either installed into a function-pointer slot by a per-chip installer or
called directly by the per-chip constructor.

`tools/find_kepler_hal_bodies.py` turns that into a table by working from
the module's **relocation table** (the module is a relocatable ELF, so every
reference to a string literal is a relocation, not a resolved immediate).  For
each of Kepler's 46 names it reports the body function with its address and
size, the installer that stores the body into the chip's HAL structure, and
the offset it writes:

```
busCreateFbSegment_GK104
  _nv013792rm @ 0xf5a90 (size 1629), installed by _nv003085rm @ slot 0x438
```

The install is a plain store into the chip's HAL object
(`mov qword ptr [rdi+0x438], body`), so the slot offset is the operation's
index in that layout.  The same script also recovers the 470's **common**
slot map in `_nv036857rm` -- 142 slots -- and Kepler's 32 bodies: 19 replace
a common implementation and 13 are Kepler's own.

(The module writes function pointers at 880 distinct offsets in total, but
that spans several structures: different installers fill different-sized
structures, and the same offset is written by dozens of functions with
different targets, one for each chip's own copy of the layout.)

> **Correction (2026-12-11).** An earlier version of this directory called
> that table *per-architecture* and said the slot displacement is the legacy
> `PMC_BOOT_0` architecture value.  It is not: the table's displacements are
> not multiples of `0x10`, and the earlier Ghidra scripts' filter
> (`0x100 <= arch <= 0x180 && (arch & 0xf) == 0`) had kept only the slots
> that happened to look like architecture values.  The architecture ladder
> itself is unaffected -- it comes from NVIDIA's own `ctrl2080mc.h` and
> `uvm_hal.c`.

### The complete exported RM-control table

`tools/decode_rmapi_tables.py` resolves the 470 module's relocations and
reconstructs both sides of the NVOC control interface:

* the 216-row resource list and its 108 internal class definitions; and
* every exported `NVOC_EXPORTED_METHOD_DEF`: 49 exporting classes and 1,633
  methods with their handler, flags, access right, method ID, and parameter
  size.

Three exporting classes are ancestors rather than resource-list rows; they
are included because their methods are reachable through a resource class's
cast chain.  The committed text and compact JSON forms are
`evidence/Kepler470RmControlCatalogue.txt` and
`evidence/Kepler470RmControlCatalogue.json`.  These are metadata recovered
from the closed oracle, not an admission or hardware-support claim.

### The internal OR-form dispatch surface

The exported table above is the userspace RM-control interface.  The 470
module also forms proprietary internal control identifiers by ORing a
descriptor into an engine-specific selector.  The bounded extraction of that
exact form finds 29 call sites in 17 functions, across two descriptor bases
and five chip-HAL slots.  It also resolves all five exact GK104 slot bodies,
including the previously conditional `0xa48` and `0xd48` selections.

`tools/inventory_rm_control_dispatch.py` reproduces the inventory and the
closed CFG evaluation; the result is
`evidence/Kepler470RmControlDispatch.txt`.  This is an implementation-path
inventory, not a claim that identifiers formed in other ways have been
exhausted.

### The UVM module is the better source for class IDs

`nvidia.ko` carries 38,640 `_nv*rm` symbols and is dense enough that a
role-byte sweep over it is mostly noise. `nvidia-uvm.ko` is unstripped **and
carries upstream NVIDIA source names**, so its tables are directly readable:

- `host_table` — one entry per architecture, naming that architecture's host
  (channel) class.
- `ce_table` — one entry per architecture, naming that architecture's DMA copy
  class.
- `uvm_hal_<arch>_arch_init_properties` — one function per architecture, holding
  that architecture's MMU geometry.
- Symbol names that spell the class ID, e.g.
  `uvm_hal_kepler_host_wait_for_idle_a06f`.

The kernel module remains the source for the compute and 3D classes, which the
UVM tables do not carry.

### Where the firmware comes from

The 470 kernel module declares exactly one firmware in its `.modinfo` —
`nvidia/470.256.02/gsp.bin` — and carries **no** firmware payload itself.
`gsp.bin` is an ELF64 RISC-V GSP-RP0 image whose per-chip sections cover
Turing and Ampere only, so it is irrelevant to Kepler. The module exports
`nv_put_firmware` / `nv_get_firmware` / `nv_firmware_path`, but NVIDIA's own
470 source shows these are thin wrappers over the Linux `request_firmware`
API serving the GSP image and the GSP log — **not** a userspace-push
interface.

Kepler's per-chip falcon and PMU images are at
`/lib/firmware/nvidia/gk20a/`, and they are provided by the **`linux-firmware`
distribution package**, not by NVIDIA's 470 packages. The 470 stack never
reads them: the module has exactly one `request_firmware` call site (GSP
only), and no userspace library mentions `gk20a` or any of the eight file
names. The proprietary driver keeps its own per-chip data in **encrypted
netlists** inside `nv-kernel.o_binary`.

`tools/find_embedded_firmware.py` and `tools/find_firmware_descriptors.py`
check a module for embedded payloads; both report none for the 470 modules.
`tools/inventory_kepler_firmware_source.py` records the ownership, the
firmware path strings, the `request_firmware` call sites, the absence of the
images from the module and the resource-manager blob, and the blob's netlist
build stamps.

The firmware file itself is not committed (it is a proprietary NVIDIA
artifact). On the target it is at
`/lib/firmware/nvidia/470.256.02/gsp.bin` (36,790,208 bytes, SHA-256
`ac926a8fdbf94ffcc28e034eab1b70240ff1d4e26beb581d597bd3340c1cd0aa`).

## Why the oracle is 470 and not 580

The 580 branch this repository targets has no Kepler support whatsoever: GK104 is below
its supported-chip floor, and NVIDIA ended Kepler driver support with R470. Porting
Kepler "to the 580 driver" is impossible by construction — there is no Kepler code in 580
to port from. The 470 branch is the correct parity oracle, and its embedded JIT ceiling
(PTX ISA 7.4) is the concrete technical gap a clean-room Rust driver can close.
