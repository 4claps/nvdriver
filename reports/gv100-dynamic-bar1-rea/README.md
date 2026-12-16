# GV100 Dynamic BAR1 Aperture Window & VMA Revocation — Stock `580.178.04` REA Derivation

## Provenance

- **Reference binary:** Stock NVIDIA Linux driver `580.178.04` kernel object `nv-kernel.o_binary` (`ELF 64-bit LSB relocatable, x86-64`)
- **SHA-256:** `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`
- **Target architecture:** Volta `GV100` (Quadro GV100 `10de:1dba` 256 MiB BAR1 / 32 GiB HBM2, TITAN V `10de:1d81` 256 MiB BAR1 / 12 GiB HBM2, and Tesla V100 16/32 GiB BAR1)
- **Tools used:** `readelf -sW`, `objdump -dr --no-show-raw-insn`
- **Reproducible verifier:** [`verify_dynamic_bar1_rea.py`](verify_dynamic_bar1_rea.py)
  - Offline CI (binary absent): `python3 reports/gv100-dynamic-bar1-rea/verify_dynamic_bar1_rea.py` (gracefully skips with exit 0)
  - Local binary check: `python3 reports/gv100-dynamic-bar1-rea/verify_dynamic_bar1_rea.py --require-binary --binary /path/to/nv-kernel.o_binary`

### Evidence tags

- **`[D]`** Direct static disassembly (`objdump -dr`) and ELF symbol table (`readelf -sW`) of `580.178.04` `nv-kernel.o_binary`.
- **`[S]`** Corroborating public `580.178.04` `open-gpu-kernel-modules` identifier / policy naming (`bBar1Force64KBMapping` <= 256 MiB BAR1 threshold).
- **`[E]`** `nvidia-driver-rs` clean-room Rust/C implementation in PR `#1272`.

---

## 1. Stock `580.178.04` ELF Symbol Table (`[D]`)

Every symbol below is verified by `readelf -sW` against `nv-kernel.o_binary` (SHA-256 `5269a23f...ff6f4b`):

| Stock Symbol | `.text` Offset | Size (B) | Role (`[D]` / `[S]`) | `nvidia-driver-rs` Mapping (`[E]`) |
|---|---:|---:|---|---|
| `_nv039375rm` | `0x00143790` | 226 | `kbusDetermineBar1ApertureLength` (`KernelBus+0x558` -> `+0x5d0`, `RMBar1ApertureSizeMB << 20`) | `bar1_dynamic::requires_dynamic_bar1`, `bar1_bringup.rs` |
| `_nv039440rm` | `0x00143650` | 58 | `kbusGetPciBarSize` (`KernelBus+0x550[bar]`) | `nv_rs_pci_bar1_bytes` |
| `_nv039462rm` | `0x001500f0` | 2015 | `kbusInitBar1_GM107` (VAS `0x90f1`, flags `0x04080081`, `reusemappingdb`, `aperture - 0x1001`) | `DynamicBar1Allocator::init`, `LiveEngine::init_dynamic_bar1` |
| `_nv039280rm` | `0x0015ac70` | 301 | `kbusAllocP2PMailboxBar1_GM200` (512 KiB `0x80000` VA reserve, 64 KiB `0x10000` align) | `BAR1_MAILBOX_RESERVED`, `BAR1_VA_GRANULE` |
| `_nv054078rm` | `0x005e7df0` | 104 | `reusemappingdb` init (registers `_nv013915rm` map / `_nv013916rm` unmap callbacks) | `DynamicBar1Allocator` span + cookie tables |
| `_nv054079rm` | `0x005e8080` | 1140 | `reusemappingdbMap` (refcounted containment reuse over active spans) | `DynamicBar1Allocator::reserve` |
| `_nv054080rm` | `0x005e7e90` | 484 | `reusemappingdbUnmap` (refcount decrement, invokes unmap callback at 0) | `DynamicBar1Allocator::begin_unmap` / `finish_unmap_va` |
| `_nv039502rm` | `0x00153390` | 1525 | `kbusMapFbAperture_GM107` (flag `0x200` direct vs reuse DB, `0x51` OOM) | `LiveEngine::bar1_map_dynamic` |
| `_nv039501rm` | `0x00144310` | 158 | `kbusMapFbApertureSingle_GM107` (single contiguous BAR1 range wrapper) | `rmapi_node::bar1_dynamic_map_contiguous`, `modeset_bar1_map` |
| `_nv013915rm` | `0x00153130` | 600 | Reuse DB map callback (discontiguous chunk-halving loop, `0x51` rollback via `_nv026107rm`) | `DynamicBar1Allocator::reserve_one_extent` (`allow_discontig`) |
| `_nv013917rm` | `0x00153070` | 192 | Direct BAR1 map helper -> `_nv026096rm` | `LiveEngine::install_dyn_bar1_op` |
| `_nv026096rm` | `0x0044da20` | 9455 | `dmaAllocMapping_GM107` (MMU v2 PDE0/PT64K/PT4K PTE install, K4 modulo-page tail) | `LiveEngine::install_dyn_bar1_op`, `bar1_setup::Space::map_small` |
| `_nv039630rm` | `0x00152b20` | 737 | `kbusUnmapFbAperture_GM107` (flag `0x200` direct vs `_nv054080rm`, coherency flush `_nv039639rm`) | `LiveEngine::bar1_unmap_dynamic` |
| `_nv039629rm` | `0x001443b0` | 57 | `kbusUnmapFbApertureSingle_GM107` | `rmapi_node::modeset_bar1_unmap` |
| `_nv013916rm` | `0x0014d6d0` | 223 | Reuse DB unmap callback -> `_nv026107rm` | `LiveEngine::unmap_dyn_bar1_op` |
| `_nv026107rm` | `0x0044ff10` | 1917 | `dmaFreeMapping_GM107` (re-sparsifies PDE0/PTE entries to `0x08` + BAR1 TLB invalidate) | `LiveEngine::unmap_dyn_bar1_op`, `restore_dynamic_bar1` |
| `_nv039290rm` | `0x001588c0` | 398 | `kbusBar1InstBlkBind_GM107` (`0x1704` bind, poll `0x1710 & 3 == 0`, timeout `0x65`) | `bar1_setup.rs`, `read_bar1_root_dirs` |
| `_nv039617rm` | `0x0014fe00` | 63 | `kbusBar1InstBlkUnbind_GM107` (`0x1704 &= 0x4fffffff`, no poll) | `bar1_setup.rs` |
| `_nv039357rm` | `0x0014ff40` | 330 | `kbusDestroyBar1_GM107` (releases mailbox reservation + destroys BAR1 VAS) | `LiveEngine::restore_dynamic_bar1` + `bar1_bringup` |
| `_nv018613rm` | `0x001372e0` | 563 | `busFlushSingle` (`NV_UFLUSH_FB_FLUSH` `0x70000 = 1`, poll `& 3 == 0`, timeout `0x65`) | `LiveEngine::flush_bus_checked` |
| `_nv040941rm` | `0x005b02a0` | 104 | `kgmmuSetTlbInvalidatePdb_GP100/GV100` (`0x100cb8` VID_MEM bit 1 = 0, `0x100cec` upper PDB) | `LiveEngine::invalidate_gv100_bar1` |
| `_nv040663rm` | `0x005afe90` | 257 | `kgmmuCommitTlbInvalidate` (`0x100cbc` trigger, poll `0x100c80 & 0x8000 != 0`) | `LiveEngine::invalidate_gv100_bar1` |
| `_nv057667rm` | `0x004bf190` | 6489 | `fbCtrlCmdFbGetInfoV2` (`0x05` BAR1 size, `0x1d` avail, `0x1f` max contiguous avail) | `src/nvidia/src/rmapi/gpu.rs` (`bar1_aperture_stats`) |
| `_nv057680rm` | `0x004c1060` | 285 | `fbCtrlCmdFbGetStaticBar1Info` (zeroed start/size when static BAR1 disabled on GV100) | `uvm/interface_dispatch.rs` (`b_static_bar1_enabled = 0`) |

---

## 2. `[D]` Disassembly Derivations

### 2.1 Dynamic BAR1 Aperture Sizing & Initialization (`_nv039375rm`, `_nv039462rm`, `_nv039280rm`)

**`_nv039375rm` (`kbusDetermineBar1ApertureLength`)** reads the PCI BAR1 aperture from `KernelBus+0x558` (when `numBars > 1` at `+0x50c`), stores it in `KernelBus+0x5d0`, and optionally lowers it to registry key `RMBar1ApertureSizeMB << 20` (`shl $0x14,%rax`):

```asm
  143838: cmpl   $0x1,0x50c(%rbx)
  14383f: jbe    143858 <_nv039375rm+0xc8>
  143841: mov    0x558(%rbx),%rax
  143848: mov    %rax,0x5d0(%rbx)
  14384f: jmp    1437ef <_nv039375rm+0x5f>
  ...
  143811: shl    $0x14,%rax
  143818: cmp    0x5d0(%rbx),%rax
  14381f: jae    143828 <_nv039375rm+0x98>
  143821: mov    %rax,0x5d0(%rbx)
```

**`_nv039462rm` (`kbusInitBar1_GM107`)** creates BAR1 VAS class `0x90f1` (`FERMI_VASPACE_A`) with flags `0x04080081` (`0x80000000 - 0x7bf7ff7f` for `gfid == 0`), registers `_nv013915rm` (`0x153130`) / `_nv013916rm` (`0x14d6d0`) with `reusemappingdb` (`_nv054078rm`), excludes the top 4 KiB guard page (`sub $0x1001,%rax` -> `bar1.mappableLength` at `+0x5d8`), checks static BAR1 HAL slots `+0x2c0/+0x2c8` (`cmp $0x56,%eax`, `NV_ERR_NOT_SUPPORTED` on GV100), and reserves the P2P mailbox via HAL `+0x1f0`:

```asm
  150130: cmpq   $0x0,0x5e0(%rax)            ; return early if bar1.pVAS already initialized
  150150: mov    0x5d0(%rax),%rax            ; aperture length
  15016e: cmp    $0x1,%r15d                  ; gfid == 0 -> CF = 1 -> sbb = -1
  150184: sbb    %eax,%eax
  15018e: and    $0x80000000,%eax
  15019a: mov    $0x90f1,%esi                ; FERMI_VASPACE_A
  1501a1: sub    $0x7bf7ff7f,%eax            ; 0x80000000 - 0x7bf7ff7f = 0x04080081
  1501c5: lea    -0x1(%rax),%r9              ; va_limit = aperture - 1
  1501c9: call   _nv060601rm                 ; vmmCreateVaspace
  ...
  1501fa: mov    $0x0,%r8                    ; R_X86_64_32S .text+0x14d6d0 (_nv013916rm unmap cb)
  150201: mov    $0x0,%rcx                   ; R_X86_64_32S .text+0x153130 (_nv013915rm map cb)
  150213: call   _nv054078rm                 ; reusemappingdbInit
  ...
  15026b: sub    $0x1001,%rax                ; eheap limit = aperture - 0x1001 (top 4 KiB guard)
  1502a7: mov    %rax,0x5d8(%r14)            ; bar1.mappableLength
  ...
  15031d: mov    0x2c0(%r12),%rax            ; static BAR1 HAL probe (returns 0x56 on GV100)
  150518: mov    0x1f0(%r12),%rax            ; kbusAllocP2PMailboxBar1 (_nv039280rm)
  150570: cmp    $0x56,%eax                  ; NV_ERR_NOT_SUPPORTED
```

**`_nv039280rm` (`kbusAllocP2PMailboxBar1_GM200`)** reserves the bottom `0x80000` (512 KiB = `BAR1_MAILBOX_RESERVED`) aligned to `0x10000` (64 KiB = `BAR1_VA_GRANULE`):

```asm
  15accb: movq   $0x80000,0xab78(%rbx)       ; mailbox size = 512 KiB
  15acde: mov    $0x80000,%esi
  15ad02: mov    $0x10000,%edx               ; alignment = 64 KiB
```

**Page-size policy (`[S]` + `[E]`):** On 256 MiB BAR1 SKUs (`aperture <= 0x1000_0000`, `bBar1Force64KBMapping` in `580.178.04` `virt_mem_allocator_gm107.c`), maximum BAR1 page size is clamped to 64 KiB so small/medium mappings do not burn 2 MiB PDE0 slots. All BAR1 VA reservations remain 64 KiB-aligned (`BAR1_VA_GRANULE`), matching `_nv039280rm`'s `0x10000` alignment and MMU v2 PDE0 big-page group boundaries.

---

### 2.2 Reuse Database, Discontiguous Chunk Halving & Teardown (`_nv039502rm`, `_nv013915rm`, `_nv039630rm`, `_nv013916rm`)

**`_nv039502rm` (`kbusMapFbAperture_GM107`)** checks flag bit 9 (`0x200`): normal client/kernel mappings route through `_nv054079rm` (`reusemappingdbMap` -> `_nv013915rm`), while bit 9 bypasses directly to `_nv013917rm` -> `_nv026096rm`. Exhaustion returns `NV_ERR_NO_MEMORY` (`0x51`):

```asm
  1533f5: and    $0x200,%eax                 ; direct-map bypass flag
  153638: call   _nv054079rm                 ; reusemappingdbMap
  15371c: call   _nv013917rm                 ; direct BAR1 map -> _nv026096rm
  15391d: mov    $0x51,%r15d                 ; NV_ERR_NO_MEMORY on BAR1 VA / PT OOM
```

**`_nv013915rm` (reuse map callback)** attempts a contiguous BAR1 VA reservation via `_nv013917rm`. When contiguous allocation fails under fragmentation (and `FORCE_CONTIG` bit 0 is clear and `chunk > page_size`), it halves the chunk size, rounds up to `page_size`, and retries until every piece maps; on record OOM it returns `0x51` and rolls back via `_nv026107rm`:

```asm
  153245: call   _nv013917rm                 ; attempt contiguous chunk map
  15324e: test   %eax,%eax
  153250: jne    153310 <_nv013915rm+0x1e0>  ; fragmented -> halve chunk
  ...
  1532a8: mov    $0x51,%edx                  ; NV_ERR_NO_MEMORY
  1532c8: mov    $0x51,%r15d
  1532f2: call   _nv026107rm                 ; rollback dmaFreeMapping_GM107
  ...
  153310: mov    0x38(%rbp),%rcx             ; min page_size
  153314: cmp    %r14,%rcx                   ; already at min page_size -> fail
  153317: je     153380 <_nv013915rm+0x250>
  153319: mov    0x44(%rbp),%esi             ; bit 0 = FORCE_CONTIG
  15331c: test   %esi,%esi
  15331e: jne    153380 <_nv013915rm+0x250>
  153320: mov    %r14,%r10
  153323: mov    %rcx,%rax
  153326: shr    $1,%r10                     ; chunk /= 2
  153329: neg    %rax                        ; -page_size
  15332c: add    0x48(%rbp),%r10             ; + (page_size - 1)
  153330: and    %r10,%rax                   ; align_up(chunk / 2, page_size)
  153333: mov    %rax,%r14
  153336: jmp    153210 <_nv013915rm+0xe0>   ; retry smaller chunk
```

**`_nv039630rm` (`kbusUnmapFbAperture_GM107`)** mirrors the path through `_nv054080rm` (`reusemappingdbUnmap`) -> `_nv013916rm` -> `_nv026107rm` (`dmaFreeMapping_GM107`), followed by coherency flush `_nv039639rm`:

```asm
  152b95: and    $0x200,%r15d
  152c4a: call   _nv054080rm                 ; reusemappingdbUnmap -> _nv013916rm -> _nv026107rm
  152c78: call   _nv039639rm                 ; BAR1 coherency flush
  152d6c: call   _nv026107rm                 ; direct dmaFreeMapping_GM107
```

---

### 2.3 BAR1 Bind / Unbind, FB Flush & MMU v2 TLB Invalidation (`_nv039290rm`, `_nv039617rm`, `_nv018613rm`, `_nv040941rm`, `_nv040663rm`)

**`_nv039290rm` (`kbusBar1InstBlkBind_GM107`)** and **`_nv039617rm` (`kbusBar1InstBlkUnbind_GM107`)**:

```asm
  ; _nv039290rm: NV_PBUS_BAR1_BLOCK (0x1704) = VIRTUAL (bit 31) | TARGET | (inst_phys >> 12)
  158963: mov    $0x1704,%ecx
  158968: shr    $0xc,%r8
  15896f: and    $0xfffffff,%r8d
  158976: or     %eax,%r8d
  158979: or     $0x80000000,%r8d
  158980: call   _nv053912rm                 ; WR32(0x1704)
  ...
  ; Poll NV_PBUS_BIND_STATUS (0x1710) bits [1:0] == 0; timeout 0x65 (NV_ERR_TIMEOUT)
  1589e8: cmp    $0x65,%r12d
  158a0e: mov    $0x1710,%ecx
  158a16: call   _nv053907rm                 ; RD32(0x1710)
  158a1b: test   $0x3,%al
  158a1d: jne    1589e8 <_nv039290rm+0x128>

  ; _nv039617rm: Unbind 0x1704 &= 0x4fffffff (clears MODE + TARGET, no poll)
  14fe15: mov    $0x1704,%ecx
  14fe1c: call   _nv053907rm
  14fe27: mov    $0x1704,%ecx
  14fe2c: and    $0x4fffffff,%eax
  14fe3a: jmp    _nv053912rm
```

**`_nv018613rm` (`NV_UFLUSH_FB_FLUSH`, `0x70000`)**:

```asm
  137320: mov    $0x1,%r8d
  137326: mov    $0x70000,%ecx               ; NV_UFLUSH_FB_FLUSH
  13732e: call   _nv053912rm                 ; WR32(0x70000, 1)
  ...
  1373a4: mov    $0x70000,%ecx
  1373ac: call   _nv053907rm                 ; RD32(0x70000)
  1373b1: test   $0x3,%al                    ; poll PENDING | OUTSTANDING == 0
  1373b3: je     137430 <_nv018613rm+0x150>
  1373b5: cmp    $0x65,%r13d                 ; NV_ERR_TIMEOUT
```

**`_nv040941rm` (`kgmmuSetTlbInvalidatePdb`)** and **`_nv040663rm` (`kgmmuCommitTlbInvalidate`)** — note that `0x100cb8` encodes `APERTURE` at bit 1 (`0` = `VID_MEM` for BAR1 PDB, `2` = `SYS_MEM`) and the upper PDB register on Volta is **`0x100cec`** (`(pdb >> 40) & 0xfffff`):

```asm
  ; _nv040941rm: WR32(0x100cb8, ((pdb >> 12) << 4) | ((is_sysmem << 1) & 2))
  5b02b9: mov    $0x100cb8,%ecx
  5b02ca: shr    $0xc,%r8
  5b02ce: add    %eax,%eax
  5b02d0: and    $0x2,%eax                   ; bit 1 = 0 for VID_MEM BAR1 PDB
  5b02d3: shl    $0x4,%r8d
  5b02d7: or     %eax,%r8d
  5b02da: call   _nv053912rm
  ; WR32(0x100cec, (pdb >> 40) & 0xfffff)
  5b02ed: mov    $0x100cec,%ecx
  5b02f4: shr    $0x28,%r8
  5b02fc: and    $0xfffff,%r8d
  5b0303: jmp    _nv053912rm

  ; _nv040663rm: WR32(0x100cbc, trigger) and poll RD32(0x100c80) & 0x8000 != 0
  5afece: mov    $0x100cbc,%ecx              ; NV_PFB_PRI_MMU_INVALIDATE (0x8000_00c5 for BAR1)
  5afeda: call   _nv053912rm
  ...
  5aff43: mov    $0x100c80,%ecx              ; NV_PFB_PRI_MMU_CTRL
  5aff4b: call   _nv053907rm
  5aff50: test   $0x80,%ah                   ; bit 15 = 0x8000 (PRI_FIFO_EMPTY)
  5aff53: je     5afef0 <_nv040663rm+0x60>
```

---

### 2.4 Live BAR1 Aperture Telemetry (`_nv057667rm`, `_nv057680rm`)

**`_nv057667rm` (`NV2080_CTRL_CMD_FB_GET_INFO_V2`)** dispatches `0x05` (`BAR1_SIZE`), `0x1d` (`BAR1_AVAIL_SIZE`), and `0x1f` (`BAR1_MAX_CONTIGUOUS_AVAIL_SIZE`) to the same live BAR1 info HAL (`kmm+0x1f0`) and reads offsets `+0x00` (`0xa0(%rbp)`), `+0x04` (`0xa4(%rbp)`), and `+0x0c` (`0xac(%rbp)`):

```asm
  4bf4b4: cmp    $0x1f,%eax                  ; BAR1_MAX_CONTIGUOUS_AVAIL_SIZE -> 0x4c0060
  4bf4b7: je     4c0060 <_nv057667rm+0xed0>
  ...
  4bf4e1: cmp    $0x1d,%eax                  ; BAR1_AVAIL_SIZE -> 0x4c02b0
  4bf4e4: je     4c02b0 <_nv057667rm+0x1120>
  ...
  4c009e: cmove  0xac(%rbp),%eax             ; 0x1f: max contiguous free BAR1 KiB
  4c00ee: cmove  0xa0(%rbp),%eax             ; 0x05: total BAR1 aperture KiB
  4c02ee: cmove  0xa4(%rbp),%eax             ; 0x1d: live free BAR1 KiB
```

**`_nv057680rm` (`NV2080_CTRL_CMD_FB_GET_STATIC_BAR1_INFO`)** zeroes `start` (`+0x08`) and `size` (`+0x10`) when static BAR1 is inactive (GV100 dynamic BAR1):

```asm
  4c1140: movq   $0x0,0x8(%rbx)
  4c1148: movq   $0x0,0x10(%rbx)
```

---

## 3. Clean-Room VMA Revocation & Teardown Safety (`[E]`)

On 256 MiB BAR1 SKUs, dynamic BAR1 VA spans are recycled as allocations are mapped and unmapped. PR `#1272` pairs the stock `[D]` dynamic BAR1 allocator and MMU v2 page-table management with synchronous host CPU VMA revocation and fail-closed hardware teardown:

1. **Userspace RM mappings (`kernel-open/nvidia/rmapi_node.c`, `src/nvidia/kernel/rmapi_memory.rs`):** Dynamic BAR1 user VMAs install `vm_ops = &nv_rs_rmapi_dyn_bar1_vm_operations` with a sleepable fault mutex and per-mapping `bar1_cookie`. On `NV_ESC_RM_UNMAP_MEMORY` (`0x4f`), `NV_ESC_RM_FREE` (`0x29`), client close, or runtime park (`deactivate_runtime`), `nv_rs_rmapi_os_revoke_bar1_cookie` zaps all user VMAs via `unmap_mapping_range` before `bar1_dynamic_unmap` re-sparsifies BAR1 PTEs, invalidates the BAR1 TLB (`0x8000_00c5`), and releases the VA range.
2. **VRAM backing retention (`src/nvidia/kernel/rmapi_engine.rs`, `src/nvidia/src/rmapi/memory.rs`):** If hardware PTE teardown or BAR1 TLB invalidation fails during rollback or unmap, affected spans are quarantined in `pending_unmap_ops`, pinning both their BAR1 VA ranges and underlying VRAM physical ranges against reallocation until hardware retirement succeeds.
3. **NVKMS / DRM fail-closed lease retention (`kernel-open/nvidia-modeset/nvidia_rs_modeset.c`, `src/nvidia/kernel/rmapi_engine.rs`):** `kms_revoke_dyn_bar1` immediately disables CPU faults and zaps all DRM VMAs / PRIME fence BAR1 mappings on runtime teardown, while `restore_dynamic_bar1` refuses to release BAR1 spans or report clean teardown until every surviving NVKMS entry drops its cookie (see `docs/v100-notes.md`). Globally unique monotonic 32-bit allocator generations in cookie bits `[63:32]` prevent cross-activation/cross-slot cookie collisions.
