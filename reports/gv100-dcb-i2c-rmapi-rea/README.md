# Volta GV100 DCB 4.1 / PMGR I2C / Pre-GSP Display RMAPI — Static REA Derivation Evidence

> **Evidence Category (`[D]` Static Disassembly Only):**
> All VBIOS DCB/CCB/GPIO layouts, PMGR I2C register offsets/masks, display-fuse predicates,
> VRAM display instance-memory reservations, NvDisplay BAR0 windows, NISO/SMMU sysmem rules,
> and ContextDMA bind paths implemented in PR `#1328` (`rom_dcb.rs`, `display_outputs.rs`,
> `pmgr_i2c.rs`, `mmu/placement.rs`, `display.rs`, `rmapi/{gpu,node,channel,memory}.rs`,
> `rmapi/providers/class_db.rs`) were derived strictly from static disassembly (`readelf` /
> `objdump`) of NVIDIA R580.178.04 `nv-kernel.o_binary` (plus public VESA DDC2B/E-DDC and
> HDMI 2.0 SCDC wire standards) and verified offline with `MockBar0` and RMAPI unit tests.
> - **No NVIDIA source code was copied**; all Rust modules are clean-room `#![no_std]`
>   implementations.
> - **No live-silicon or hardware-parity claims are made in PR `#1328`** (live GV100 display
>   runtime wiring belongs to follow-up PR `#1330`).

---

## 1. Binary Provenance

| Role | Binary | Size (bytes) | SHA-256 |
|------|--------|--------------|---------|
| **Canonical stock binary (R580.178.04)** | `nv-kernel.o_binary` (`stock-580.178.04`) | `112,677,456` | `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b` |

---

## 2. Reproducible Automated Verification

```sh
python3 reports/gv100-dcb-i2c-rmapi-rea/verify_dcb_i2c_rmapi_rea.py \
  --binary /path/to/stock-580.178.04/nv-kernel.o_binary \
  --require-binary
```

Verifies exact file size (`112,677,456` bytes), SHA-256 (`5269a23f...`), exact ELF `.text`
VAs and sizes for all **26** R580.178.04 symbols below, key disassembly immediates/masks,
and `.rodata` class/control IDs (`0xc370`, `0xc371`, `0xc372`, `0xc373`, `0xc37d`,
`0xc37e`, `0xc37b`, `0xc37a`, `0x00020102`, `0x00020103`).

---

## 3. Accepted Fail-Closed Admission Boundary (`display_fuse`)

Pre-GSP Volta GPUs share architecture ID `0x140` across both headless datacenter SKUs
(Tesla V100-SXM2 / V100-PCIe, `NV_FUSE_STATUS_OPT_DISPLAY` bit 0 = `1`) and display-equipped
SKUs (Quadro GV100 / TITAN V, bit 0 = `0`).

PR `#1328` intentionally enforces a **fail-closed admission boundary** in
`GpuFacts::allows_display_rm_objects`, `GpuFacts::allows_display_rm_class`,
`DisplayFuse::display_present`, and `ControlNode::gpu_needs_attach_registers`:
- Admitting pre-GSP Volta display RM objects (`0x0073`, `0xc370`, `0xc371`, `0xc372`,
  `0xc373`, `0xc37d`, `0xc37e`, `0xc37b`, `0xc37a`), NISO display sysmem allocations, and
  display ContextDMA binding (`NV_ESC_RM_BIND_CONTEXT_DMA` `0x59`) requires a **confirmed
  non-fused `display_fuse`** (`Some(fuse)` where `fuse.fuse & 1 == 0` and
  `!is_pri_fault_word(fuse.fuse)`).
- When no attach register snapshot has completed yet (`display_fuse == None`) or the read
  returned a PCIe bus-loss / PRI fault word (`0xffff_ffff` / `0xbad0_0000..=0xbadf_ffff`),
  Volta display RM admissions **fail closed with `NV_ERR_NOT_SUPPORTED`** and
  `gpu_needs_attach_registers` keeps requesting the attach snapshot. This guarantees headless
  Tesla V100 boards never admit display RM objects even before attach completes or during a
  bus fault.
- Additionally, pre-GSP NvDisplay channel instance numbers (`0xc37e`/`0xc37b`/`0xc37a`) are
  bounded by the architecture `DisplayProfile` `head_mask()` / `window_mask()` (`4` heads /
  `8` windows on GV100), rejecting out-of-range instances rather than falling back to
  unbounded `BinaryApi` handles.

---

## 4. Complete Symbol-to-Register & Layout Derivation Map (`[D]` R580.178.04)

### 4.1 VBIOS DCB 4.x, CCB 4.0/4.1, Connector & GPIO Hotplug Tables (`rom_dcb.rs`, `display_outputs.rs`)

| R580.178.04 Symbol | VA (`st_value`) | Size | Verified Layout / Constants (`[D]`) |
|---|---|---|---|
| `_nv059933rm` | `0x0025d670` | `4335` | PROM acquisition from `NV_PROM_DATA` (`0x00300000`), PCI ROM `0x55 0xAA`, DCB pointer at ROM `+0x36` |
| `_nv000071rm` | `0x0024da80` | `158` | DCB 4.x signature gate `0x4edcbdcb` (`cmpl $0x4edcbdcb`) |
| `_nv000066rm` | `0x0024d740` | `829` | DCB 4.x header parser (`version`, `hdr_len`, `entry_count`, `entry_size=8`, `i2c_ptr`, `gpio_ptr`, `conn_ptr`) |
| `_nv000057rm` | `0x0024db20` | `2620` | DCB 4.x table walk & subtable dispatch (`0x4edcbdcb`) |
| `_nv021849rm` | `0x0024f350` | `2263` | CCB version dispatch (`cmpl $0x40` → `ja` CCB 4.1): bits `[4:0]` = PMGR I2C port (`& 0x1f`), bits `[9:5]` = DP AUX port (`shr $0x5; and $0x1f` / mask `0x3e0`), sentinel `0x1f` = none |
| `_nv060138rm` | `0x0025f480` | `835` | DCB 4.x device entry field extraction (`type = word0 & 0xf`, `location`, `or`, `connector_index`) |
| `_nv059910rm` | `0x002b6ab0` | `1225` | DCB GPIO table parser (`cmp $0x40` 4-byte v4.0 vs. `cmp $0x41` 5/6-byte v4.1; pin `[4:0]`, function, polarity) |
| `_nv013101rm` | `0x0028a390` | `3261` | DCB GPIO `HOTPLUG_A..G` function codes: `0x07`, `0x08`, `0x51`, `0x52`, `0x5e`, `0x5f`, `0x60` |

### 4.2 PMGR HW I2C & Bit-Bang Override (`pmgr_i2c.rs`)

| R580.178.04 Symbol | VA (`st_value`) | Size | Verified Registers / Constants (`[D]`) |
|---|---|---|---|
| `_nv036810rm` | `0x009b1780` | `384` | `NV_PMGR_I2C_*` register map: `cmp $0x9` (10 ports `0..9`), stride `0x20` (`shl $0x5`), bases `0xd004` (`ADDR`), `0xd008` (`TIMING`), `0xd00c` (`DATA`), `0xd010` (`POLL`), `0xd014` (`OVERRIDE`), `0xd018` |
| `_nv036630rm` | `0x009b5100` | `1107` | PMGR HW I2C controller: `NV_PMGR_I2C_CNTL` (`0xd000`), `ADDR` (`0xd004`), `POLL` (`0xd010`), `OVERRIDE` (`0xd014`), busy mask `0x60000000` (`test $0x60000000`) |
| `_nv036690rm` | `0x009b1900` | `67` | Bit-bang override register init (`shl $0x5; add $0xd014` = `NV_PMGR_I2C_OVERRIDE(port)`) |
| `_nv036809rm` | `0x009b60f0` | `352` | Secondary PMGR I2C register table (`shl $0x5` + `0xd004`/`08`/`0c`/`10`/`14`) |
| `_nv036779rm` | `0x009b5560` | `476` | PMGR I2C poll/timeout helper (`0xd010`) |

*(Wire-level DDC2B `0x50`, E-DDC segment `0x30`, and HDMI 2.0 SCDC `0x54` / `TMDS_Config` `0x20` bits `[1:0]` follow public VESA E-DDC 1.2 and HDMI 2.0 §10.4.1.7 specifications transported over `NV_PMGR_I2C_OVERRIDE`.)*

### 4.3 Display Fuse & VRAM Display Instance-Memory Placement (`class_db.rs`, `mmu/placement.rs`)

| R580.178.04 Symbol | VA (`st_value`) | Size | Verified Registers / Constants (`[D]`) |
|---|---|---|---|
| `_nv030372rm` | `0x005f13e0` | `42` | Reads `NV_FUSE_STATUS_OPT_DISPLAY` (`0x00021c04`) and returns `(~val) & 1` (unfused = `1`) |
| `_nv028946rm` | `0x0058db30` | `146` | Queries display fuse state (`0xff00003b`); `fuse == 0` → display engine present (`sete`) |
| `_nv039060rm` | `0x00615440` | `46` | `NV_PTOP` display fuse readiness (`0x001373a0`: `((val >> 3) ^ 1) & 1`) |
| `_nv044065rm` | `0x004ea8c0` | `598` | Reserved VRAM size including 64 KiB (`0x10000`) display instance-memory prefix |
| `_nv043815rm` | `0x004ea140` | `1920` | Internal VRAM heap region placement reserving display instance memory at `base + disp_off` |
| `_nv037477rm` | `0x002ce380` | `27` | NvDisplay `v03_00` instance-memory size `0x10000` (64 KiB) |
| `_nv060397rm` | `0x003c10a0` | `10` | `NV_PDISP_VGA_WORKSPACE_BASE` register offset `0x00625f04` |

### 4.4 Pre-GSP Volta Display RM Classes, BAR0 Windows, NISO/SMMU Sysmem & ContextDMA Bind (`display.rs`, `rmapi/{gpu,node,channel,memory}.rs`)

| R580.178.04 Symbol | VA (`st_value`) | Size | Verified Behavior / Constants (`[D]`) |
|---|---|---|---|
| `_nv040096rm` | `0x002d14c0` | `27` | `DispCapabilities` (`0xc373`) BAR0 window: base `0x00640000`, size `0x1000` (4 KiB) |
| `_nv040103rm` | `0x002d14e0` | `27` | `DispSfUser` (`0xc371`) BAR0 window: base `0x006f0000`, size `0x1000` (4 KiB) |
| `_nv040104rm` | `0x002c60a0` | `749` | Volta NvDisplay channel classes: `0xc37d` (Core), `0xc37e` (Window), `0xc37b` (WindowImm), `0xc37a` (Cursor PIO) |
| `_nv040094rm` | `0x002d1350` | `358` | `v03_00` channel-number & head/window instance bounds validation |
| `_nv000738rm` | `0x000eea60` | `131` | `NV_ESC_RM_BIND_CONTEXT_DMA` (`0x59`): returns `NV_OK` for class `0x70`, else invokes `0x00020102` (`NV0002_CTRL_CMD_BIND_CONTEXTDMA`) with 4-byte `hChannel` |
| `_nv058782rm` | `0x0006d660` | `3135` | `sysmemConstruct`: checks `attr2 >> 8 & 3 == 2` (`SMMU_ON_GPU = ENABLE`) independently of NISO display path and refuses with `0x56` (`NV_ERR_NOT_SUPPORTED`) |

---

## 5. Verbatim Disassembly Excerpts (`[D]` R580.178.04 `nv-kernel.o_binary`)

### 5.1 CCB 4.1 I2C / DP AUX Bitfield Decode (`_nv021849rm @ 0x0024f350`)
```text
24f451: 83 bf 08 02 00 00 40    cmpl   $0x40,0x208(%rdi)     # CCB version > 0x40 (>= 0x41)?
24f45a: 0f 87 c0 05 00 00       ja     24fa20                # -> CCB 4.1 path
...
24fa20: c1 ea 05                shr    $0x5,%edx             # bits [9:5] = DP AUX port
24fa23: 83 e2 1f                and    $0x1f,%edx
24fa26: 83 fa 1f                cmp    $0x1f,%edx            # 0x1f = CCB_PORT_NONE
24fa29: 0f 95 45 40             setne  0x40(%rbp)
24fa2d: 83 e0 1f                and    $0x1f,%eax            # bits [4:0] = PMGR I2C port
24fa30: 83 f8 1f                cmp    $0x1f,%eax            # 0x1f = CCB_PORT_NONE
```

### 5.2 PMGR I2C Port Stride & Busy Mask (`_nv036810rm @ 0x009b1780`, `_nv036630rm @ 0x009b5100`)
```text
# _nv036810rm: 10 ports (0..9), stride 0x20 (shl $0x5)
9b1794: 83 fa 09                cmp    $0x9,%edx
...
9b17e1: c1 e3 05                shl    $0x5,%ebx
9b17e6: 81 c3 04 d0 00 00       add    $0xd004,%ebx          # NV_PMGR_I2C_ADDR
9b1836: c1 e3 05                shl    $0x5,%ebx
9b183b: 81 c3 10 d0 00 00       add    $0xd010,%ebx          # NV_PMGR_I2C_POLL
9b1850: c1 e3 05                shl    $0x5,%ebx
9b1855: 81 c3 14 d0 00 00       add    $0xd014,%ebx          # NV_PMGR_I2C_OVERRIDE
9b18b8: c1 e3 05                shl    $0x5,%ebx
9b18bd: 81 c3 0c d0 00 00       add    $0xd00c,%ebx          # NV_PMGR_I2C_DATA

# _nv036630rm: NV_PMGR_I2C_CNTL busy poll
9b5295: 41 81 c5 00 d0 00 00    add    $0xd000,%r13d         # NV_PMGR_I2C_CNTL
9b52f5: 41 f7 c4 00 00 00 60    test   $0x60000000,%r12d     # CNTL_CYCLE_BUSY mask
```

### 5.3 Display Fuse Check (`_nv030372rm @ 0x005f13e0`, `_nv028946rm @ 0x0058db30`)
```text
# _nv030372rm: NV_FUSE_STATUS_OPT_DISPLAY (0x21c04)
5f13f4: b9 04 1c 02 00          mov    $0x21c04,%ecx
5f13fb: e8 00 00 00 00          call   ...                   # REG_RD32
5f1404: f7 d0                   not    %eax                  # bit 0 == 0 -> display present
5f1406: 83 e0 01                and    $0x1,%eax
5f1409: c3                      ret
```

### 5.4 `DispCapabilities` / `DispSfUser` BAR0 Windows & `RmBindContextDma` (`_nv040096rm`, `_nv040103rm`, `_nv000738rm`)
```text
# _nv040096rm @ 0x002d14c0 (DispCapabilities 0xc373)
2d14c9: c7 02 00 00 64 00       movl   $0x640000,(%rdx)
2d14d4: c7 01 00 10 00 00       movl   $0x1000,(%rcx)

# _nv040103rm @ 0x002d14e0 (DispSfUser 0xc371)
2d14e9: c7 02 00 00 6f 00       movl   $0x6f0000,(%rdx)
2d14f4: c7 01 00 10 00 00       movl   $0x1000,(%rcx)

# _nv000738rm @ 0x000eea60 (NV_ESC_RM_BIND_CONTEXT_DMA 0x59)
eea8e:  83 7d 0c 70             cmpl   $0x70,0xc(%rbp)       # class 0x70 -> NV_OK
eea92:  74 3c                   je     eead0
eeaa3:  41 b9 04 00 00 00       mov    $0x4,%r9d             # 4-byte hChannel param
eeaa9:  b9 02 01 02 00          mov    $0x20102,%ecx         # NV0002_CTRL_CMD_BIND_CONTEXTDMA
```

### 5.5 Independent `SMMU_ON_GPU=ENABLE` Refusal (`_nv058782rm @ 0x0006d660`)
```text
6de4b:  c1 ea 08                shr    $0x8,%edx             # attr2 >> 8
6de4e:  83 e2 03                and    $0x3,%edx             # & 3
6de51:  83 fa 02                cmp    $0x2,%edx             # == 2 (SMMU_ON_GPU=ENABLE)
6de54:  0f 84 e0 02 00 00       je     6e13a
...
6e155:  41 ba 56 00 00 00       mov    $0x56,%r10d           # NV_ERR_NOT_SUPPORTED
```
