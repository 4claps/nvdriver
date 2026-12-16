# R7: graphics gap list (synthesis of R0-R6) for AD106M on stock 580.178.04 vs the Rust driver

Evidence tags as in each report. "Gap" = needs an implementation or a behavioural check; nothing here was run against `nvidia_rs.ko`.

| # | Area | What stock does [source report] | State in Rust (grep-level) | Action |
|---|---|---|---|---|
| 1 | 3D class alloc `0xc997` | `kgrobjConstruct_IMPL` -> ctx buffers -> PROMOTE_CTX (R1, [S]+[A]) | class/descriptor/route present | verify Ada promote-ids + 3D buffers (RTV/PATCH/ZCULL/PM); resolve closed class-0x91 tail on GSP |
| 2 | Channels/TSG/subctx | per context 1x0x9067 + 3x0xc56f, identical 6-control sequence; 0x902d/0xc7b5/0xa140 objects (R2, [O]) | classes present | replay the sequence vs `nvidia_rs` (`dual_gpu_parity`) |
| 3 | Preemption | graphics asks flags=1 gfxp=WFI cilp=CTA; compute asks CILP (R2, [O]) | 0x20801210 in tables | check handler on AD106 |
| 4 | Heap alloc for surfaces | `NV_ESC_RM_VID_HEAP_CONTROL` ALLOC_SIZE, block-linear + ISO + COMPR=ANY, out format 0x6 (R3, [O]) | ESC + func 2/5/6 tested offline | check attr combos on AD106/GSP; compression tags |
| 5 | Userspace/modeset | glcore/eglcore are NVKMS clients (66 sites); even vulkaninfo needs 168 NVKMS calls; no UVM (R4/R4b) | all 66 NVKMS cmds in tree | replay Vulkan enumeration through `nvidia_rs_modeset`; no UVM needed for 3D |
| 6 | RC / Xid | `RC_TRIGGERED` -> channel lookup, journal import, `krcErrorSendEventNotifications` (R5, [S]) | **only logged** (`kernel/ga10x_gsp.rs:1876`) | implement notifier+event delivery; capture stock behaviour with a deliberate fault (needs user go-ahead) |
| 7 | nvidia-drm / PRIME | 24 vendor ioctls, helpers, explicit sync (R6, [S]) | all slots present | capture `/dev/dri` ioctls on stock; dual-GPU PRIME test |
| 8 | `vulkan-smoke` DRM check | cap 1 returns -1 on stock AND `nvidia_rs` on this kernel (R6/R10, [O]) | same | relax the test's check; no driver change |
| 10 | Vulkan enumeration | `vulkaninfo` SIGSEGVs in eglcore on `nvidia_rs` (R10, [O]); GL/GLES works | unknown cause | stock-595 baseline, then bisect |
| 9 | Ids in graphics delta not in Rust | only `0x801b01` MSENC_GET_CAPS (R8 seed) | missing | low priority (video) |

## Measurement gaps (need another stock swap, HDMI blackout, sudo password)
1. Runs 2 and 3 of each workload (script bug) -> real stability data.
2. Caller attribution per ioctl (add `dladdr` to the shim) and `/dev/dri` capture.
3. Larger/real surfaces, a windowed Vulkan/GL app, and a deliberate-fault RC run.
4. A golden JSON for the graphics workloads (`replay_diff.py golden`) so the diff gate can run against `nvidia_rs`.

## Not done anywhere in R0-R6
No function was decompiled from `nv-kernel.o_binary` beyond confirming the `kgrobjConstruct` call order; the physical-RM handlers for the graphics controls (e.g. `GR_GET_ZCULL_INFO` 0x20801206, `GR_CTXSW_ZCULL_BIND`, ZBC 0x9096xxxx on AD106) were not read. That is the next REA batch.

## Added 2026-12-09
- G-classlist: NV0080 GET_CLASSLIST_V2 (0x800292) on AD106M was forwarded to GSP-RM and returned 112 classes when measured; stock 580 (CPU-RM class DB) returns 121 [O, eglinfo seq 49/75/94]. Stock-only: 0xf 0xe0 0xf1 0xf3 0xf8 0xf9 0xfb 0xfe 0x503c 0x90cf 0x90e8 0xa081 0xa084; rs-only: 0x90ec 0xc310 0xc58b 0xcbcc. Same class of divergence as patch_fb_caps_gsp in gsp_route.rs. Not proven to affect userspace (Vulkan/GL work); candidate fix: answer 0x800292 from the 580 CPU-RM class table via class_list_v2 (needs REA of the Ada class DB).
- G-modeset-node: see R10 (stale /dev/nvidia-modeset 195:254; /sys/module/nvidia_modeset absent).
- G-classlist status: tried the existing AD10x class DBs (profiles 615/620/621, `class_list_gmc.rs`); no 580 AD10x DB exists in the tree, and the three DBs are identical (101 classes). Fix needs REA of 580 `gpuBuildClassDB` for AD106 (nv-kernel.o_binary), then a 580 profile DB and routing 0x800292 through `class_list_gmc` instead of GSP.

- G-classlist update: decompiled, see R11 (tables located, stock answer reproduced exactly; implemented for the AD106 GeForce).
