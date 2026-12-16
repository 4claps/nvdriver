# R12: CPU-local graphics controls on AD106M (stock 580.178.04 vs nvidia_rs)

Tags: [O] capture (captures/gfx580 stock vs captures/gfx-rs580 nvidia_rs, `reports/graphics-rea/tools/gfx_local_ctrl_diff.py`),
[A] disassembly of nv-kernel.o_binary (/tmp/nvk.dis), [S] public 580 source. Read-only; no driver source edited.
Control flags from `src/nvidia/src/rmapi/control_table.rs`: 0x40 = ROUTE_TO_PHYSICAL (GSP RPC), absent = answered by CPU-RM.

| cmd | handler | flags | stock route | verdict |
|---|---|---|---|---|
| 0x20800170 GPU_GET_ENGINES_V2 | _nv057800rm (V1 _nv057801rm wraps it, 0x154-byte local) | 0x10109 | CPU, from engineDB | DIVERGED (SEC2) when measured; fixed for the AD106 GeForce |
| 0x20801201 GR_GET_INFO | _nv058173rm -> _nv013957rm | 0x118 | CPU, copies KernelGraphics static-info list | value path equal, not byte-comparable |
| 0x20801227 GR_GET_CAPS_V2 | _nv058160rm | 0x10a | CPU, static-info caps, sets params[0x28]=1 | not exercised in captures |
| 0x20801206 GR_GET_ZCULL_INFO | _nv058184rm | 0x10109 | CPU, 0x28 bytes copied from static info +0x1290 | MATCH [O] 0 byte diffs |
| 0x20801320 FB_GET_FB_REGION_INFO | _nv057663rm | 0x10108 | CPU, memmgr fbRegion[] (count +0x850, stride 0x28 @0x858) | DIFFERS in one u64 |
| 0x20801208 / 0x20801210 ctxsw zcull/preempt | _nv058155rm / _nv058205rm | 0x90348 / 0x10348 | GSP RPC | 0x1210 MATCH [O]; 0x1208 not exercised |
| 0x20802a0a CE_GET_ALL_CAPS | _nv057478rm (vtable thunk) | 0x10108 | GSP physical caps | + kceAssignCeCaps (CPU) | not exercised in graphics captures |

## GET_ENGINES_V2 (the confirmed divergence)
- [S] `subdeviceCtrlCmdGpuGetEnginesV2_IMPL` (subdevice_ctrl_gpu_kernel.c:1395) = `gpuUpdateEngineTable` + (MIG filter) + decomp-CE rewrite.
  [S] `gpuUpdateEngineTable_IMPL` (gpu.c:4891): for each `rmClientEngineTable` row with bHostEngine, the engine is listed iff
  `gpuGetClassList(MKENGDESC(class, inst))` is non-empty. Engine membership is therefore a function of the CPU class DB, NOT of GSP engineCaps.
- [A] _nv057800rm: count > 0x54 -> 0x40 (INVALID_STATE); lock check fail -> 0x2f; engine list from engineDB via _nv041750rm; the loop at
  5ca341 rewrites COPY entries (0x34..0x3d / 9..0x12 ranges) through `kceIsDecompLce` (+0x40) ; V1 (_nv057801rm) returns 2 (BUFFER_TOO_SMALL) if caller count < list count, copies, writes count.
- [O] stock (R11 table, 121 classes) contains class 0xb6b9 under engdesc 0x28c40800 = OBJSEC2 inst 0 (ENG row in `.rodata+0x1fbe0`; `gfx_class_db_580.py`).
  So stock lists engine 0x26 (SEC2): stock `[0x1,0x9,0xa,0xb,0xc,0x13,0x1b,0x22,0x26,0x33]` (n=10), rs n=9 without 0x26 and with 0x33 moved up.
  Byte diff of pout: count 0x0a vs 0x09, list[8]=0x26 vs 0x33, list[9]=0x33 vs 0. Identical on all 4 workloads, every occurrence.
- Rust cause when measured (fixed since for the AD106 GeForce: `ExposurePolicy::ClassDatabase.sec2_class`): `src/nvidia/src/gpu/gsp_split_turing.rs:17` `engine_exposed` returned false for t==0x26 unconditionally (comment: "no SEC2 class on a TU1xx", true for TU116 only);
  `src/nvidia/kernel/ga10x_mem.rs:1558` (`engine_exposed`, `ce_class_db` branch calls it; else-branch also hard-codes `t == 0x26`);
  applied by `ga10x_objects.rs:2095` `kernel_view` (cmd 0x2080_0170 arm, ~2100-2112). Test pinning the wrong behaviour: `gsp_split_turing.rs:74`.
- Fix class: SEC2 exposure must follow the class DB of the chip (AD10x: present because the CPU table row (0xb6b9, OBJSEC2) survives the removal pass),
  not an engineCaps bit and not a global false. Needs the per-arch rule; TU116 stays absent (no 0xb6b9 there, observed earlier).

## GR_GET_INFO / CAPS_V2 / ZCULL (value source)
- [A] _nv013957rm: count-1 > 0x39 -> 0x1f (INVALID_ARGUMENT); each index > 0x39 -> 0x1f (after earlier entries were written);
  value = `pKernelGraphicsStaticInfo->pGrInfo->infoList[idx].data` (static info +0x290), i.e. verbatim GSP static data. Outer _nv058173rm clamps count to 0x3a, null list -> early out, MIG path goes via the MIG helper.
- Rust (`gsp_route.rs:1296`) forwards to GSP as GR_GET_INFO_V2 (0x20801228) and answers 0x3a..0x3e locally as 0 (R620-only indices). Values equal GSP static info = same source as stock.
  Divergence (low impact on 580 userspace): stock returns INVALID_ARGUMENT for idx 0x3a..0x3e, Rust accepts them. Not testable from captures (nested user pointer is not captured).
- [A] _nv058184rm: lock(0x2f) -> pKernelGraphics NULL (0x56) -> static-info error -> missing zcull info 0x40 -> verbatim copy of 0x28 bytes. [O] captures identical.
- [A] _nv058160rm: static caps copied once, params[0x28] set to 1 (Rust `gpu.rs gr_caps_v2` also sets 0x28; GSP path `gsp_route.rs:1380`).

## FB_GET_FB_REGION_INFO
- [A] _nv057663rm: CPU-only, from `MemoryManager.Ram.fbRegion[]` (+0x850 count, 0x28-byte descriptors {base, limit, rsvdSize, perf, flags}); copies max 16 regions as 0x38-byte entries starting at pout+8;
  if the table has no region -> 0x56 (NOT_SUPPORTED) and count 0; flag bytes forced to 1 when region not ISO-capable.
- [O] only difference: u64 at pout+0x18 (entry0 descriptor+0x10): stock 0x1e9dc, rs 0x1eda4 (delta 968). Stock computes the reservation CPU-side from GSP static info;
  rs gets the GSP-620 numbers. Cause not proven; likely firmware (GSP 620 vs 580 heap/reserved size). Not decompiled further.

## Not done / not decompilable
- Nested-pointer controls (GR_GET_INFO, GR_GET_CAPS v1) cannot be byte-compared from captures.
- CE_GET_ALL_CAPS (0x20802a0a), DMA_GET_CAPS byte 4 (0x19 vs 0x18), DMA_ADV_SCHED_GET_VA_CAPS +170 (0x10 vs 0x400), GPU_GET_INFO_V2 entry at +8: observed earlier, handlers not decompiled in this pass.
  CE: [S] stock = GSP physical caps | kceAssignCeCaps_HAL (GP100 variant only adds NVLink caps when KernelNvlink exists: no-op on AD106M), so the SYSMEM_READ 0x04 injection in `ga10x_objects.rs:~2135` is a Rust invention to verify against stock 0xe2.
- 0x2080a0d1 / 0x20801301: count differs (stock 1/6, rs 5/8) - extra calls on rs; userspace-visible cause not analysed.
- ZBC (0x9096xxxx): not covered.
