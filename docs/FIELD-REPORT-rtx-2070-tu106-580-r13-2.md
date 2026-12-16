# Field report: single GeForce RTX 2070 (TU106, 8 GiB, 256 MiB BAR1), Debian 13 Linux 6.12.121: Wave 19 R13.2 (`580.178.04` GSP-RM) 90-metric paired parity vs. Stock `550.163.01`, `C57D`/`C57E` display & production audit

Status: **observed on physical silicon, 2026-12-14.** This is field evidence measured on the stacked **Wave 19 R13.2** integration tree (`feat/wave13-r13-perf` @ `bdc95f85`) plus a minimal 4-file Turing/Linux-6.12 overlay (`C57D` usage bounds & cursor disable from `#1421`, 256 MiB BAR1 `modeset_vram_alloc` CE scrub wait, and Linux `6.12` non-const `mode_valid` compat), **not** on bare `origin/master` alone (bare `master` does not reproduce these numbers until the open prerequisite and Wave 19 follow-up PRs below land). This report supersedes the earlier 25-metric Turing `v4` (`fc485e85`) report ([`docs/FIELD-REPORT-rtx-2070-tu106-580-display-compute.md`](FIELD-REPORT-rtx-2070-tu106-580-display-compute.md)) with a full **90-metric, `3×`-per-arm same-ambient paired** comparison (`Run 098`) against host-installed Stock `550.163.01`, full 4-profile `ioctl_time.so` profiling, and pre-/post-Stock `C57D`/`C57E` display + live production verification.

- **Same-Ambient Paired Compute, VMM, Vulkan & Media (`Run 098`, `3×` Median per Arm):** Single-GPU bare-metal Debian 13 server (`Linux 6.12.121+deb13-amd64`) running an NVIDIA GeForce RTX 2070 (`TU106`, `10de:1f02`, 36 SMs `sm_75`, 8 GiB GDDR6 / **`7,923 MiB`** usable VRAM [`+24 MiB` vs. `v4`], 256 MiB BAR1, PCIe Gen3 x8) with `580.178.04` GSP-RM (`gsp_tu10x.bin`, `1,452 ms` boot) and active `COPY2` (`0xc5b5`, `chid=1`) async CE VRAM scrubber (`< 1 s` boot prescrub). Comparing **`nvidia_rs` Wave 19 R13.2 + `580.178.04` userspace** against the same card on host-installed **Stock `550.163.01`**:
  - **Paired 90-Metric Scorecard:** **`60 / 90 >= 100%`** (`66.7%`; per-sample hits `[54, 69, 58]`, `55` strictly faster, `5` exact ties, `30` slower), **`71 / 90 >= 98%`** (`78.9%`), **median ratio `102.90%`**, **geometric mean `105.09%`** across all 90 metrics.
  - **Excluding the 5 Observed `256 MiB` Managed-Memory Losses vs. Stock `550.163.01`** (`cuda_api/managed_alloc_256m`, `managed_full/256m_alloc_ms`, `cuda_api/managed_gpu_retouch`, `managed_full/256m_rw_gbs`, `cuda_api/managed_free_256m` — Stock `580` was not measured on this card, so this comparison records the observed delta against Stock `550.163.01` without isolating GSP-580 as the cause): **`60 / 85 >= 100%`** (`70.6%`), **geometric mean `142.71%`** (excluding all 10 managed metrics: **`57 / 80 >= 100%`**, **geometric mean `143.87%`**).
  - **Clean Subsystem Sweeps vs. Paired Stock `550.163.01`:** **`10/10`** Vulkan + Media (`vk_compute 5.11×`, `vulkaninfo 5.04×`, `vk_full 4.48×`, `vk_3d_render 4.42×`, NVENC H.264/HEVC `158.7%/162.1%`, NVDEC H.264/HEVC `192.6%/218.6%`, cold-cache 4K HDR10 `150f/600f 108.3%/109.9%`), **`3/3`** SM 7.5 raw compute (`fp32_fma 136.3%`, `gemm_fp32_2048 134.2%`, `gemm_wmma_fp16 101.0%`), **`7/7`** CUDA PCIe bandwidth, and **`6/6`** PyTorch `2.6.0+cu124` GEMM + training (`matmul_fp32/tf32/fp16/bf16`, `transformer_train`, `convnet_train`).
  - **4-Profile `ioctl_time.so` Summary:** **`1.237×` faster** across the 3 non-`api_bench` profiles (`973.812` vs. `1,204.919 ms`, `-231.107 ms`; `vk_full 1.901×`, `bench_quick 1.134×`, `ctx_churn3 1.133×`), while `api_bench` totaled `3,630.151` vs. `2,785.790 ms` (`+844.361 ms`), driven by the `256 MiB` managed-memory path (`nvidia-uvm mmap0 +762.3 ms`, `nvidia-uvm 0x1c +129.1 ms`) even as RM `nvidiactl 0x2b` (`-111.4 ms`) and `nvidia0 0x27` (`-111.2 ms`) were both substantially faster than Stock `550.163.01`.
- **Standalone Turing Display (`C57D`/`C57E`), 3D Graphics & Live Production Restore:** Both pre-Stock and post-Stock display runs passed **`TU106_DISPLAY_PHASE1_100PCT_PASS`** on `card0-DP-4` (`2560x1440@100Hz`, modeset `20.31 ms`, `64×64` & `256×256` atomic HW cursor 9-pos sweep + legacy `CURSOR2` + disable, VRR `0 -> 1 -> 0`, 3×3 `CTM` + 1024-entry `GAMMA`/`DEGAMMA` LUT + restore, 5-port reprobe, clean disable `20.81 ms`) with **`0` `-EBUSY` / `0` head-disable retries** (eliminating `v4`'s 6 ratelimited `-16` retries) and **`nvidia_rs_drm refcnt=0`** on close. Vulkan `1.4.312` (`4096/4096` + `8,192/57,344 px`), OpenGL `4.6.0` / EGL `1.5` GBM PRIME, `vram_leak` (`1 GiB` + `7.67 GiB` `SIGKILL` + `8.19 GB` sweep, `0` non-zero), warm Ollama `qwen3:8b` (`60.97 tok/s`, **`+16.2%`** vs. Stock `550` `52.45 tok/s`), warm 4K HDR10 transcoding (`150f 0.65 s / 7.51× RT`, `600f 324 fps / 10.8× RT`), and `6/6` restored GPU containers (`restarts=0`) all passed with **`0` Xid / `0` BUG/Oops/WARNING/PAT** across `1,351` lines of `kernel.log` (`tainted=12289`, oops bit `0`).
- **Open / Caveats (Explicitly Documented Below):**
  1. **Cross-branch baseline & boost clock:** Stock reference ran host-installed **`550.163.01`** (Debian package, reporting `1410 MHz` GPC in `nvidia-smi`), whereas `nvidia_rs` ran **`580.178.04`** GSP-RM + userspace (boosting to `1890–1905 MHz` GPC — explaining the `+34%..+36%` raw FP32 burst gains).
  2. **Shared server background load:** Non-GPU host services remained active during both arms (`1m load 6.01–6.91` on R13.2 vs. `5.34–8.26` on Stock; all 6 GPU containers were stopped for the paired benchmark and restored afterward).
  3. **All `30 / 90` metrics `< 100%` Paired Stock itemized explicitly:** `5` observed `256 MiB` managed-memory losses against Stock `550.163.01` (`0.04%–5.87%`; `managed_alloc_1g` returns `rc=999` on this tested build), `1` BAR1/64M scrub path (`cuda_api/memalloc_64m` `7.44%`), `13` moderate `78.43%–97.31%` deltas, and `11` near-parity `98.02%–99.93%` metrics.

### Reproducibility & PR Stack Scope

The tested build combines Wave 19 R13.2 (`feat/wave13-r13-perf` @ `bdc95f85`, itself combining `origin/master` with open prerequisite PRs `#1205`, `#1227`, `#1230`, `#1232`, `#1233`, `#1241`, `#1309`, CE scrubber draft `#932`, and Wave 19 PRs `#1553`, `#1554` plus remaining Wave 19 extractions) with a minimal 4-file TU106 overlay:
1. `kernel-open/nvidia-modeset/nvidia_rs_modeset.c`: Turing `C57D` usage bounds (`WINDOW_FORMAT_USAGE_BOUNDS 0x0e`, `WINDOW_USAGE_BOUNDS 0x10110000|(w+22)`, `HEAD_USAGE_BOUNDS 0x1014`) and `nvdisp_cursor_ctrl_disabled` (`0xcf` for `>= 0xc57d`), keeping `HBLANK_DELAY` gated to `>= 0xc67d` (upstreamed in [#1421](https://github.com/nvdriver/nvdriver/pull/1421)).
2. `src/nvidia/kernel/rmapi_node.rs`: `modeset_vram_alloc` BAR1 `scrub_reap` + `scrub_pending_overlap` / `scrub_wait` retry for 256 MiB BAR1 cards.
3. `kernel-open/compat_probes.mk` + `kernel-open/nvidia-drm/nvidia_rs_drm.c`: `NV_RS_HAVE_DRM_CONN_MODE_VALID_CONST` probe guarding Linux `6.12` non-const `drm_connector_helper_funcs::mode_valid`.

<details>
<summary>Exact 4-file TU106 / Linux 6.12 overlay patch applied on top of <code>bdc95f85</code> (157 lines)</summary>

```diff
--- kernel-open/nvidia-modeset/nvidia_rs_modeset.c.orig	2026-12-14 12:05:30.000000000 +0100
+++ kernel-open/nvidia-modeset/nvidia_rs_modeset.c	2026-12-14 12:33:18.020884186 +0100
@@ -5024,8 +5024,8 @@
 
 static u32 nvdisp_cursor_ctrl_disabled(const struct nv_rs_kms_device *dev)
 {
-	/* C67D/C77D+ still validate FORMAT with ENABLE clear. */
-	return dev->caps.core_channel_class >= 0xc67dU ? 0xcfU : 0U;
+	/* C57D/C67D/C77D+ still validate FORMAT with ENABLE clear (clc57d.h:831-833). */
+	return dev->caps.core_channel_class >= 0xc57dU ? 0xcfU : 0U;
 }
 
 static void kms_hw_push_cursor_core(struct nv_rs_kms_device *dev, u32 hbase,
@@ -6562,6 +6562,7 @@
 	u32 pclk_lo;
 	u32 pclk_hi;
 	u32 ctrl_or;
+	bool is_c57d_plus;
 	bool is_c67d_plus;
 	bool want_2h1or;
 	bool want_vrr;
@@ -6585,20 +6586,22 @@
 
 	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
 			NVDISP_CORE_WIN_SET_CTRL_BASE + win * 0x80U, win & 0xfU);
-	/* The primary plane advertises packed RGB at 2, 4 and 8 bytes per pixel. */
+	/* The primary plane advertises packed RGB at 2, 4 and 8 bytes per pixel
+	 * (clc57d.h:346-420 defines bits 0..16 only; C57D+ shares 0x0eU). */
 	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
 			NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_FMT_BOUNDS_OFF +
-			win * 0x80U, cfg->is_c67d_plus ? 0x0eU : 0x0003ffffU);
+			win * 0x80U, cfg->is_c57d_plus ? 0x0eU : 0x0003ffffU);
 	if (dev->caps.core_channel_class >= 0xc57dU) {
 		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
 				NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_MAX_SCALE_OFF +
 				win * 0x80U, NVDISP_SCALE_FACTOR_1X_XY);
 	}
-	/* C67D/C77D+ unscaled viewport: allow ILUT/TMO LUT and two input taps.
-	 * At unity scale nvGetMaxPixelsFetchedPerLine is head_w + 14 + 8. */
+	/* C57D/C67D/C77D+ unscaled viewport: allow ILUT/TMO LUT and two input taps
+	 * (clc57d.h:453-466, nvkms-evo3.c:1379,2659). At unity scale
+	 * nvGetMaxPixelsFetchedPerLine is head_w + 14 + 8. */
 	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
 			NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_USAGE_BOUNDS_OFF +
-			win * 0x80U, cfg->is_c67d_plus ? 0x10110000U | ((cfg->head_w + 22U) & 0x7fffU)
+			win * 0x80U, cfg->is_c57d_plus ? 0x10110000U | ((cfg->head_w + 22U) & 0x7fffU)
 						       : 0x00120000U);
 	if (dev->caps.core_channel_class >= 0xc57dU) {
 		/* NVC57D_HEAD_SET_PROCAMP: RGB | CHROMA_LPF_DISABLE | DYNAMIC_RANGE_VESA (0). */
@@ -6642,9 +6645,10 @@
 	}
 	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
 			hbase + NVDISP_HEAD_SET_MAX_OUT_SCALE, NVDISP_SCALE_FACTOR_1X_XY);
-	/* C67D/C77D+: cursor up to 256x256, OLUT allowed, two output scaler taps. */
+	/* C57D/C67D/C77D+: cursor up to 256x256, OLUT allowed, two output scaler taps
+	 * (clc57d.h:716-731). */
 	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
-			hbase + NVDISP_HEAD_SET_USAGE_BOUNDS, cfg->is_c67d_plus ? 0x1014U : 0x4U);
+			hbase + NVDISP_HEAD_SET_USAGE_BOUNDS, cfg->is_c57d_plus ? 0x1014U : 0x4U);
 	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
 			hbase + NVDISP_HEAD_SET_RASTER_SIZE,
 			((m->vtotal & 0x7fffU) << 16) | (cfg->head_htotal & 0x7fffU));
@@ -6906,6 +6910,7 @@
 	/* 1. Full Core modeset (ONLY on off->on, mode change, connector change, or bpc change). */
 	if (needs_modeset && commit->mode.hdisplay > 0 && commit->mode.vdisplay > 0) {
 		const struct nv_rs_kms_mode_timings *m = &commit->mode;
+		bool is_c57d_plus = dev->caps.core_channel_class >= 0xc57dU;
 		bool is_c67d_plus = dev->caps.core_channel_class >= 0xc67dU;
 		bool is_10bpc = kms_head_commit_wants_10bpc(commit);
 		bool want_2h1or = kms_mode_needs_2heads1or(&dev->caps, m);
@@ -7177,6 +7182,7 @@
 		cfg.pclk_lo = pclk_lo;
 		cfg.pclk_hi = pclk_hi;
 		cfg.ctrl_or = ctrl_or;
+		cfg.is_c57d_plus = is_c57d_plus;
 		cfg.is_c67d_plus = is_c67d_plus;
 		cfg.want_2h1or = want_2h1or;
 		cfg.want_vrr = want_vrr;
--- src/nvidia/kernel/rmapi_node.rs.orig	2026-12-14 12:05:30.000000000 +0100
+++ src/nvidia/kernel/rmapi_node.rs	2026-12-14 12:33:18.024884172 +0100
@@ -4061,7 +4061,39 @@
         wr64(block, 64, size);
         wr64(block, 72, eff_align);
 
-        let granted = match node.classes.memory.video_alloc(gpu_id, block, &region) {
+        #[cfg(not(nv_rs_edu_guest))]
+        let granted_res = {
+            let engine = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
+            let mut progress = nv_rs_core::rmapi::channel::Engine::scrub_progress(engine, gpu_id);
+            node.classes.memory.scrub_reap(gpu_id, progress);
+            let mut res = node.classes.memory.video_alloc(gpu_id, block, &region);
+            if res == Err(nv_rs_core::rmapi::status::NO_MEMORY)
+                && progress.state == nv_rs_core::rmapi::channel::ScrubberState::Valid
+            {
+                let span = region.last.saturating_sub(region.base).saturating_add(1);
+                if let Some(wait_seq) =
+                    node.classes
+                        .memory
+                        .scrub_pending_overlap(gpu_id, region.base, span, progress.done)
+                {
+                    let _ = nv_rs_core::rmapi::channel::Engine::scrub_wait(
+                        engine, gpu_id, wait_seq,
+                    );
+                    progress = nv_rs_core::rmapi::channel::Engine::scrub_progress(engine, gpu_id);
+                    node.classes.memory.scrub_reap(gpu_id, progress);
+                    wr32(block, 0, MODESET_VRAM_CLIENT);
+                    wr32(block, 8, nv_rs_core::rmapi::memory::FLAG_ALIGNMENT_FORCE);
+                    wr32(block, 24, (2u32 << 27) | (2u32 << 23));
+                    wr64(block, 64, size);
+                    wr64(block, 72, eff_align);
+                    res = node.classes.memory.video_alloc(gpu_id, block, &region);
+                }
+            }
+            res
+        };
+        #[cfg(nv_rs_edu_guest)]
+        let granted_res = node.classes.memory.video_alloc(gpu_id, block, &region);
+        let granted = match granted_res {
             Ok(v) => v,
             Err(st) if st == nv_rs_core::rmapi::status::INVALID_ARGUMENT => return EINVAL,
             Err(_) => return -12, // -ENOMEM
--- kernel-open/compat_probes.mk.orig	2026-12-14 12:05:30.000000000 +0100
+++ kernel-open/compat_probes.mk	2026-12-14 12:35:33.940352806 +0100
@@ -196,3 +196,8 @@
 ifeq ($(shell grep -qsw 'system_dfl_wq' $(NV_RS_WORKQUEUE_H) && echo y),y)
 ccflags-y += -DNV_RS_HAVE_SYSTEM_DFL_WQ
 endif
+
+NV_RS_DRM_MODESET_HELPER_H := $(srctree)/include/drm/drm_modeset_helper_vtables.h
+ifeq ($(shell grep -A1 'mode_valid.*struct drm_connector \*connector' $(NV_RS_DRM_MODESET_HELPER_H) 2>/dev/null | grep -q 'const struct drm_display_mode' && echo y),y)
+ccflags-y += -DNV_RS_HAVE_DRM_CONN_MODE_VALID_CONST
+endif
--- kernel-open/nvidia-drm/nvidia_rs_drm.c.orig	2026-12-14 12:05:30.000000000 +0100
+++ kernel-open/nvidia-drm/nvidia_rs_drm.c	2026-12-14 12:35:33.940352806 +0100
@@ -4184,9 +4184,21 @@
 	return connector_status_connected;
 }
 
+#if defined(NV_RS_HAVE_DRM_CONN_MODE_VALID_CONST)
+typedef const struct drm_display_mode nv_rs_drm_mode_valid_t;
+#elif !defined(NV_RS_KBUILD_PROBED)
+#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 15, 0)
+typedef const struct drm_display_mode nv_rs_drm_mode_valid_t;
+#else
+typedef struct drm_display_mode nv_rs_drm_mode_valid_t;
+#endif
+#else
+typedef struct drm_display_mode nv_rs_drm_mode_valid_t;
+#endif
+
 static enum drm_mode_status nv_rs_conn_mode_valid(
 	struct drm_connector *connector,
-	const struct drm_display_mode *mode)
+	nv_rs_drm_mode_valid_t *mode)
 {
 	struct nv_rs_drm_device *nv_dev = to_nv_drm_dev(connector->dev);
 	int rc;
```

</details>

Because this PR is docs-only, bare `origin/master` alone will not reproduce Run `098` directly; reproducing on `master` requires landing the listed open prerequisite, Turing display (`#1421`), CE scrubber (`#932`), Wave 19 R13.2, and Linux 6.12 compat PRs and running with `580.178.04` GSP-RM (`gsp_tu10x.bin`) and userspace.

Evidence tags: `[O]` observed on physical hardware (Stock `550.163.01` observations and `nvidia_rs` replacement silicon runs are reported separately side by side), `[A]` derived from offline code/diagnostic analysis, `[R]` verified in the native Debian 13 build & module gate.
Host identifiers are redacted (hostnames, user names, LAN IPs, local paths, GPU UUIDs, monitor serial numbers, private service/container names).

---

## Environment, Build Gate & Methodology `[O]` + `[R]`

| Item | Value |
|---|---|
| GPU | 1× `NVIDIA GeForce RTX 2070 (TU106)`, `10de:1f02`, 36 SMs (`sm_75`), `8 GiB` GDDR6 (`7,923 MiB` usable VRAM), `256 MiB` BAR1, `175 W` TDP, PCIe Gen3 x8 |
| OS / Kernel | Debian 13, `Linux 6.12.121+deb13-amd64`, `x86_64` |
| Userspace Stack | `580.178.04` (`nvidia_rs`) vs. `550.163.01` (Stock); PyTorch `2.6.0+cu124`, CUDA `12.4`, Vulkan API `1.4.312` (loader `1.4.309`, `247` extensions, `5` queue families) |
| Stock Baseline (`[O]`) | Host-installed Stock NVIDIA `550.163.01` (Debian `nvidia-driver 550.163.01-2`) on the same physical card |
| `nvidia_rs` Build (`[O]`) | Wave 19 R13.2 (`bdc95f85` + 4-file TU106 overlay), `580.178.04` GSP-RM (`gsp_tu10x.bin`, `1,452 ms` boot) + `580.178.04` userspace; `nvidia_rs.ko` (`runtime_engines=1 ga10x_gsp=1 gsp_abi=580 ga10x_gsp_rm=580 driver_version=580.178.04 uvm_sysfs_compat=1 ga10x_scrub_on_free=1`), `nvidia_rs_modeset.ko` (`virtual_display=1`), `nvidia_rs_drm.ko` (`modeset=1 fbdev=0`) |
| Physical Display | `card0-DP-4`: `2560x1440@100Hz`/`144Hz` (256-byte EDID v1.3, 40 modes); other 4 ports (`HDMI-A-1`, `DP-1..3`) disconnected |

### Native Debian 13 `6.12.121` Build & Module Gate `[R]`
- Built natively on the target Debian 13 `6.12.121+deb13-amd64` host (`nvidia_rs.ko`, `nvidia_rs_modeset.ko`, `nvidia_rs_drm.ko`, `nvidia_rs_peermem.ko`, `4/4` `SHA256SUMS` verified).
- `python3 tools/check_kernel_module.py`: **`passed: true`** (`largest_stack: 1008 <= 1024 B`, `ibt_gate_enforced: true`, `623` data relocations to code with `0` without `endbr64`, `0` unresolved code targets, `0` GOT relocations, `0` `memcpy`/`memset`/`memmove`, `0` SIMD/x87, `0` unwind sections, `0` PCI aliases).

### Same-Ambient Paired Protocol (`Run 098`)
1. Backed up prior `v4` (`fc485e85`) modules, stopped all 6 containerized GPU workloads, unloaded `v4` cleanly, ran a single clean PCI FLR, and loaded Wave 19 R13.2 (`580.178.04` GSP-RM).
2. Executed full 4-category verification (CUDA probe, `vram_leak` `1 GiB` + `7.67 GiB` `SIGKILL` + `8.19 GB` sweep, Vulkan 3D/compute/full, OpenGL 4.6 / EGL 1.5 GBM PRIME, NVENC/NVDEC, and pre-Stock `C57D`/`C57E` KMS display verification).
3. Ran **Part A (`3×` `nvidia_rs` R13.2)**: 90 metrics + 4 `ioctl_time.so` profiles per sample with thermal equalization (`target <= 48 °C` + `P0` wake), fresh per-sample `CUDA_CACHE_PATH`, and **no** `drop_caches=3`.
4. Unloaded R13.2 cleanly (`nvidia_rs_drm refcnt=0` on iteration 1), ran a single clean PCI FLR, loaded Stock `550.163.01`, and ran **Part B (`3×` Paired Stock `550.163.01`)** under the identical 90-metric + 4-profile harness.
5. Unloaded Stock `550.163.01` cleanly, ran a single clean PCI FLR, reloaded staged R13.2, re-ran post-Stock `C57D`/`C57E` KMS display verification (`TU106_DISPLAY_PHASE1_100PCT_PASS`, `drm_refcnt=0`, `0 -EBUSY`), restored all 6 GPU containers + monitoring sidecar, and ran warm production Ollama + 4K HDR10 transcode verification.

---

## Thermal, Memory (`buddyinfo`), and Host-Load Symmetry `[O]`

Both arms ran back-to-back on the same physical card under comparable host background load (`~6.0–6.9` on R13.2 vs. `~5.3–8.3` on Stock) and GPU thermals (`46–49 °C` vs. `45–51 °C`), with zero `drop_caches=3`:

| Sample | `1m load` (pre / post) | Pre GPU (`Pstate` / `°C` / `W` / `Gr/Mem MHz`) | Post GPU (`°C` / `W` / `Gr MHz`) | Pre `DMA32` (`o8/o9/o10`) | Pre `Normal` (`o8/o9/o10`) |
|---|---|---|---:|---:|---:|
| **R13.2 S1** | `6.30 / 6.45` | `P0` / `46 °C` / `52.42 W` / `1740 / 7000` | `49 °C` / `64.44 W` / `1890` | `49 / 87 / 19` | `61 / 1 / 0` |
| **R13.2 S2** | `6.45 / 6.91` | `P0` / `49 °C` / `65.18 W` / `1905 / 7000` | `49 °C` / `65.14 W` / `1890` | `44 / 92 / 0` | `196 / 55 / 11` |
| **R13.2 S3** | `6.91 / 6.01` | `P0` / `49 °C` / `62.89 W` / `1905 / 7000` | `49 °C` / `61.86 W` / `1890` | `44 / 58 / 1` | `109 / 65 / 3` |
| **Stock S1** | `5.40 / 5.34` | `P0` / `45 °C` / `[N/A]` / `1410 / 7000` | `51 °C` / `[N/A]` / `1410` | `45 / 96 / 20` | `394 / 141 / 52` |
| **Stock S2** | `5.34 / 8.26` | `P0` / `51 °C` / `[N/A]` / `1410 / 7000` | `51 °C` / `[N/A]` / `1410` | `49 / 88 / 17` | `145 / 121 / 31` |
| **Stock S3** | `8.00 / 7.79` | `P0` / `51 °C` / `[N/A]` / `1410 / 7000` | `51 °C` / `[N/A]` / `1410` | `42 / 89 / 20` | `216 / 148 / 27` |

Clock & memory observations `[O]`: Stock `550.163.01` reported `1410 MHz` GPC / `7000 MHz` memory (`power.draw` `[N/A]`), whereas `nvidia_rs` with `580.178.04` GSP-RM boosted to `1890–1905 MHz` GPC / `7000 MHz` memory (`52.4–65.2 W`). `Zone Normal` order-10 blocks were tighter on R13.2 (`0–11`) than on Stock (`27–52`) because host page-cache churn preceded Part A.

---

## Headline Summary & Complete 90-Metric Paired Results (`Run 098`) `[O]`

- **Overall Paired Scorecard (`3×` Median R13.2 vs. `3×` Median Paired Stock `550.163.01`):**
  - **`60 / 90 >= 100%`** (`66.7%`; per-sample R13.2 hits vs. Paired Stock median: **`[54, 69, 58]`**; `55` strictly faster, `5` exact ties, `30` slower); **`71 / 90 >= 98%`** (`78.9%`).
  - **Median ratio:** **`102.90%`** | **Geometric mean (all 90):** **`105.09%`**.
  - **Excluding the 5 observed `256 MiB` managed-memory losses vs. Stock `550.163.01`** (`managed_alloc_256m`, `256m_alloc_ms`, `managed_gpu_retouch`, `256m_rw_gbs`, `managed_free_256m`): **`60 / 85 >= 100%`** (`70.6%`), **geometric mean `142.71%`** (excluding all 10 managed metrics: **`57 / 80 >= 100%`**, **geometric mean `143.87%`**).
- **Subsystem Clean Sweeps vs. Paired Stock `550.163.01`:**
  - **Vulkan + Media (`10 / 10`):** `vk_compute` **`5.11×`** (`241` vs. `1,232 ms`), `vulkaninfo` **`5.04×`** (`233` vs. `1,174 ms`), `vk_full` **`4.48×`** (`261` vs. `1,169 ms`), `vk_3d_render` **`4.42×`** (`272` vs. `1,201 ms`), NVENC H.264 **`158.66%`** (`163.67` vs. `103.16 fps`), NVENC HEVC **`162.11%`** (`159.40` vs. `98.33 fps`), NVDEC H.264 **`192.56%`** (`220.91` vs. `114.72 fps`), NVDEC HEVC **`218.61%`** (`267.14` vs. `122.20 fps`), cold-cache 4K HDR10 `150f` **`108.27%`** (`12.24` vs. `13.26 s`), `600f` **`109.94%`** (`13.45` vs. `14.78 s`).
  - **SM 7.5 Raw Compute (`3 / 3`):** `fp32_fma` **`136.30%`** (`8,608.1` vs. `6,315.7 GFLOP/s`), `gemm_fp32_2048` **`134.18%`** (`1.06` vs. `0.79 TFLOP/s`), `gemm_wmma_fp16_4096` **`100.99%`** (`4.08` vs. `4.04 TFLOP/s`).
  - **CUDA PCIe Bandwidth (`7 / 7`):** H2D `6.7 GB/s` (`100.00%`), D2H **`103.03%`** (`6.8` vs. `6.6 GB/s`), SM zero-copy D2H **`101.52%`** (`6.7` vs. `6.6 GB/s`).
  - **PyTorch `2.6.0+cu124` Compute & Training (`6 / 6`):** `matmul_fp32` **`106.13%`**, `matmul_tf32` **`100.00%`**, `matmul_fp16` **`100.83%`**, `matmul_bf16` **`101.47%`**, `transformer_train` **`100.15%`** (`32,290` vs. `32,241 tok/s`), `convnet_train` **`100.48%`** (`274.26` vs. `272.94 img/s`).
  - **Lifecycle, Alloc, VMM & Managed Highlights:** `nvidia-smi` **`33.44×`** (`25` vs. `836 ms`), `memfree_1g` **`12.52×`** (`59.3` vs. `742.2 us`), `init_plus_first_ctx` **`9.29×`** (`93.5` vs. `868.6 ms`), `hostunregister_64m` **`5.68×`** (`467.8` vs. `2,658.3 us`), `vmm_e_hostreg_unpin` **`5.55×`** (`551.5` vs. `3,062.6 us`), `vmm_b2_2m_chunk` **`4.94×`** (`17.1` vs. `84.4 us`), `memalloc_1m`/`4k` **`4.32×`/`4.29×`** (`17.7`/`17.9` vs. `76.4`/`76.8 us`), `vmm_c_scatter` **`3.29×`** (`12.7` vs. `41.8 us`), `managed_gpu_touch` **`2.12×`** (`6.77` vs. `3.19 GB/s`), `managed_cpu_full_write` **`1.60×`** (`24.14` vs. `15.10 GB/s`), `ctx_churn_50` **`109.29%`** (`6,532` vs. `7,139 ms`), `blocking_ctx_launch_sync` **`102.84%`** (`17.6` vs. `18.1 us`).

Every cell lists the `3×` median followed by `[S1, S2, S3]`. `media/hdr10_*_wall_ms` in rows 89–90 are fresh-cache cold-PTX paired runs (see [Production Workloads](#all-4-category-verification-production-workloads--kernel-audit-o) for warm-cache transcoding):

| # | Group | Metric | Paired Stock `550.163.01` `[S1, S2, S3]` | `nvidia_rs` R13.2 (`580.178.04`) `[S1, S2, S3]` | Unit | Dir | vs. Paired Stock |
|---:|---|---|---:|---:|---|---|---:|
| 1 | `pytorch` | `matmul_fp32_tflops` | `6.52` [6.55, 6.52, 6.51] | `6.92` [6.92, 6.58, 7.11] | `TFLOPS` | ↑ | **106.13%** |
| 2 | `pytorch` | `matmul_tf32_tflops` | `7.17` [7.24, 7.17, 7.14] | `7.17` [7.23, 7.17, 7.17] | `TFLOPS` | ↑ | **100.00%** |
| 3 | `pytorch` | `matmul_fp16_tflops` | `30.18` [30.69, 30.18, 30.10] | `30.43` [30.56, 30.43, 30.42] | `TFLOPS` | ↑ | **100.83%** |
| 4 | `pytorch` | `matmul_bf16_tflops` | `4.07` [4.14, 4.07, 4.07] | `4.13` [4.13, 4.13, 4.13] | `TFLOPS` | ↑ | **101.47%** |
| 5 | `pytorch` | `vram_copy_gbs` | `389.13` [388.80, 389.20, 389.13] | `388.48` [388.47, 388.56, 388.48] | `GB/s` | ↑ | 99.83% (near) |
| 6 | `pytorch` | `h2d_pinned_gbs` | `6.66` [6.66, 6.66, 6.66] | `6.66` [6.66, 6.66, 6.66] | `GB/s` | ↑ | **100.00%** |
| 7 | `pytorch` | `d2h_pinned_gbs` | `6.60` [6.60, 6.60, 6.60] | `6.77` [6.77, 6.77, 6.60] | `GB/s` | ↑ | **102.58%** |
| 8 | `pytorch` | `h2d_pageable_gbs` | `6.59` [6.59, 6.58, 6.59] | `6.60` [6.60, 6.60, 6.60] | `GB/s` | ↑ | **100.15%** |
| 9 | `pytorch` | `d2h_pageable_gbs` | `6.34` [6.34, 6.30, 6.47] | `6.30` [6.30, 6.51, 6.07] | `GB/s` | ↑ | 99.37% (near) |
| 10 | `pytorch` | `launch_us` | `8.17` [8.17, 8.65, 7.65] | `9.93` [10.22, 9.64, 9.93] | `us` | ↓ | 82.28% (below) |
| 11 | `pytorch` | `launch_sync_us` | `20.80` [20.80, 21.15, 20.07] | `26.52` [26.52, 23.14, 32.33] | `us` | ↓ | 78.43% (below) |
| 12 | `pytorch` | `transformer_train_tokens_per_s` | `32,240.71` [32,419.39, 32,240.71, 32,221.68] | `32,290.29` [32,317.73, 32,287.31, 32,290.29] | `tok/s` | ↑ | **100.15%** |
| 13 | `pytorch` | `convnet_train_images_per_s` | `272.94` [274.20, 272.94, 272.61] | `274.26` [273.91, 274.69, 274.26] | `img/s` | ↑ | **100.48%** |
| 14 | `cuda_api` | `init_plus_first_ctx` | `868.6` [869.3, 861.5, 868.6] | `93.5` [110.4, 89.8, 93.5] | `ms` | ↓ | **928.98%** |
| 15 | `cuda_api` | `ctx_create` | `65.01` [63.88, 65.54, 65.01] | `65.43` [65.43, 63.50, 66.03] | `ms` | ↓ | 99.36% (near) |
| 16 | `cuda_api` | `memalloc_4k` | `76.8` [76.8, 80.0, 76.8] | `17.9` [25.8, 15.8, 17.9] | `us` | ↓ | **429.05%** |
| 17 | `cuda_api` | `memfree_4k` | `57.2` [57.2, 57.9, 56.2] | `19.5` [26.5, 18.3, 19.5] | `us` | ↓ | **293.33%** |
| 18 | `cuda_api` | `memalloc_1m` | `76.4` [76.0, 77.1, 76.4] | `17.7` [25.5, 15.6, 17.7] | `us` | ↓ | **431.64%** |
| 19 | `cuda_api` | `memfree_1m` | `55.9` [55.9, 56.7, 55.6] | `19.4` [26.3, 18.3, 19.4] | `us` | ↓ | **288.14%** |
| 20 | `cuda_api` | `memalloc_64m` | `96.6` [90.9, 96.6, 112.6] | `1,298.4` [1,315.5, 1,283.4, 1,298.4] | `us` | ↓ | 7.44% (below) |
| 21 | `cuda_api` | `memfree_64m` | `106.1` [100.4, 106.1, 107.0] | `32.5` [54.4, 27.8, 32.5] | `us` | ↓ | **326.46%** |
| 22 | `cuda_api` | `memalloc_1g` | `172.2` [182.3, 172.2, 166.1] | `89.4` [141.7, 79.6, 89.4] | `us` | ↓ | **192.62%** |
| 23 | `cuda_api` | `memfree_1g` | `742.2` [742.2, 764.6, 704.3] | `59.3` [80.7, 58.6, 59.3] | `us` | ↓ | **1251.60%** |
| 24 | `cuda_api` | `hostalloc_4k` | `1,696.3` [1,696.3, 1,750.5, 1,556.8] | `1,646.0` [2,118.0, 1,409.0, 1,646.0] | `us` | ↓ | **103.06%** |
| 25 | `cuda_api` | `hostfree_4k` | `606.9` [606.9, 619.3, 569.9] | `519.5` [724.9, 459.8, 519.5] | `us` | ↓ | **116.82%** |
| 26 | `cuda_api` | `hostalloc_1m` | `1,746.8` [1,725.6, 1,817.5, 1,746.8] | `1,528.4` [2,189.2, 1,424.0, 1,528.4] | `us` | ↓ | **114.29%** |
| 27 | `cuda_api` | `hostfree_1m` | `629.0` [603.5, 639.4, 629.0] | `487.2` [713.7, 465.9, 487.2] | `us` | ↓ | **129.11%** |
| 28 | `cuda_api` | `hostalloc_64m` | `51,127.1` [51,127.1, 55,153.5, 50,260.7] | `51,311.4` [51,311.4, 51,013.0, 57,564.4] | `us` | ↓ | 99.64% (near) |
| 29 | `cuda_api` | `hostfree_64m` | `16,412.5` [16,412.5, 18,480.4, 15,900.2] | `17,425.1` [17,432.8, 16,100.1, 17,425.1] | `us` | ↓ | 94.19% (below) |
| 30 | `cuda_api` | `hostalloc_256m` | `201,156.6` [206,450.5, 201,156.6, 199,002.2] | `207,308.3` [207,308.3, 204,729.6, 213,987.5] | `us` | ↓ | 97.03% (below) |
| 31 | `cuda_api` | `hostfree_256m` | `66,733.6` [67,178.6, 66,733.6, 66,484.5] | `66,197.8` [70,558.6, 66,197.8, 64,387.0] | `us` | ↓ | **100.81%** |
| 32 | `cuda_api` | `hostregister_64m` | `2,825.2` [2,825.2, 2,869.8, 2,719.9] | `1,913.3` [1,913.3, 1,858.7, 1,932.2] | `us` | ↓ | **147.66%** |
| 33 | `cuda_api` | `hostunregister_64m` | `2,658.3` [2,699.5, 2,658.3, 2,638.7] | `467.8` [467.8, 427.2, 479.5] | `us` | ↓ | **568.26%** |
| 34 | `cuda_api` | `h2d_4b` | `4.78` [4.78, 4.75, 4.98] | `5.12` [5.12, 4.84, 5.39] | `us` | ↓ | 93.36% (below) |
| 35 | `cuda_api` | `d2h_4b` | `4.86` [4.80, 4.86, 4.96] | `5.07` [5.07, 4.73, 5.28] | `us` | ↓ | 95.86% (below) |
| 36 | `cuda_api` | `h2d_4k` | `5.42` [5.42, 5.36, 5.53] | `5.57` [5.68, 5.51, 5.57] | `us` | ↓ | 97.31% (below) |
| 37 | `cuda_api` | `d2h_4k` | `5.31` [5.25, 5.31, 5.35] | `5.40` [5.60, 5.30, 5.40] | `us` | ↓ | 98.33% (near) |
| 38 | `cuda_api` | `h2d_64k` | `16.02` [15.32, 16.02, 16.28] | `15.39` [15.39, 15.17, 16.18] | `us` | ↓ | **104.09%** |
| 39 | `cuda_api` | `d2h_64k` | `15.26` [14.67, 15.26, 16.04] | `14.58` [14.58, 14.36, 15.53] | `us` | ↓ | **104.66%** |
| 40 | `cuda_api` | `h2d_pageable_4k` | `4.57` [4.40, 4.66, 4.57] | `4.60` [4.60, 4.47, 4.62] | `us` | ↓ | 99.35% (near) |
| 41 | `cuda_api` | `managed_alloc_256m` | `56.2` [56.2, 56.0, 62.4] | `142,929.4` [182,240.1, 142,929.4, 142,098.6] | `us` | ↓ | 0.04% (below) |
| 42 | `cuda_api` | `managed_gpu_touch` | `3.19` [3.19, 3.22, 3.12] | `6.77` [6.77, 6.77, 6.65] | `GB/s` | ↑ | **212.23%** |
| 43 | `cuda_api` | `managed_gpu_retouch` | `415.92` [417.53, 415.92, 415.50] | `6.77` [6.77, 6.77, 6.65] | `GB/s` | ↑ | 1.63% (below) |
| 44 | `cuda_api` | `managed_cpu_touch` | `507.22` [507.22, 545.32, 438.99] | `481.49` [481.49, 481.85, 475.27] | `GB/s` | ↑ | 94.93% (below) |
| 45 | `cuda_api` | `managed_cpu_full_read` | `13.65` [13.76, 13.65, 10.88] | `12.17` [12.17, 12.06, 12.96] | `GB/s` | ↑ | 89.16% (below) |
| 46 | `cuda_api` | `managed_cpu_full_write` | `15.10` [15.16, 15.10, 13.99] | `24.14` [23.35, 24.14, 26.21] | `GB/s` | ↑ | **159.87%** |
| 47 | `cuda_api` | `managed_free_256m` | `5,242.1` [5,242.1, 5,113.9, 5,827.9] | `89,255.5` [99,495.2, 89,255.5, 85,747.1] | `us` | ↓ | 5.87% (below) |
| 48 | `cuda_api` | `event_create_destroy` | `0.23` [0.23, 0.21, 0.32] | `0.22` [0.22, 0.22, 0.22] | `us` | ↓ | **104.55%** |
| 49 | `cuda_api` | `event_record_sync` | `4.86` [4.75, 4.86, 4.92] | `4.72` [4.72, 4.70, 4.83] | `us` | ↓ | **102.97%** |
| 50 | `cuda_api` | `stream_create_destroy` | `4.2` [4.2, 4.2, 5.2] | `3.3` [3.3, 3.3, 3.7] | `us` | ↓ | **127.27%** |
| 51 | `cuda_api` | `module_load` | `34.7` [34.7, 36.6, 34.4] | `35.4` [40.1, 33.5, 35.4] | `us` | ↓ | 98.02% (near) |
| 52 | `cuda_api` | `blocking_ctx_launch_sync` | `18.1` [17.5, 25.6, 18.1] | `17.6` [22.1, 15.6, 17.6] | `us` | ↓ | **102.84%** |
| 53 | `cuda_api` | `blocking_event_launch_sync` | `18.1` [18.1, 19.1, 18.0] | `18.2` [18.4, 18.2, 17.0] | `us` | ↓ | 99.45% (near) |
| 54 | `cuda_bw` | `h2d pinned sync` | `6.7` [6.7, 6.7, 6.7] | `6.7` [6.7, 6.7, 6.7] | `GB/s` | ↑ | **100.00%** |
| 55 | `cuda_bw` | `d2h pinned sync` | `6.6` [6.6, 6.6, 6.6] | `6.8` [6.8, 6.8, 6.6] | `GB/s` | ↑ | **103.03%** |
| 56 | `cuda_bw` | `h2d pinned async` | `6.7` [6.7, 6.7, 6.7] | `6.7` [6.7, 6.7, 6.7] | `GB/s` | ↑ | **100.00%** |
| 57 | `cuda_bw` | `d2h pinned async` | `6.6` [6.6, 6.6, 6.6] | `6.8` [6.8, 6.8, 6.6] | `GB/s` | ↑ | **103.03%** |
| 58 | `cuda_bw` | `h2d wc async` | `6.7` [6.7, 6.7, 6.7] | `6.7` [6.7, 6.7, 6.7] | `GB/s` | ↑ | **100.00%** |
| 59 | `cuda_bw` | `d2h wc async` | `6.6` [6.6, 6.6, 6.6] | `6.8` [6.8, 6.8, 6.6] | `GB/s` | ↑ | **103.03%** |
| 60 | `cuda_bw` | `d2h SM zero-copy write` | `6.6` [6.6, 6.6, 6.6] | `6.7` [6.8, 6.7, 6.6] | `GB/s` | ↑ | **101.52%** |
| 61 | `cuda_launch` | `enqueue_us` | `1.974` [2.036, 1.947, 1.974] | `2.144` [2.152, 2.122, 2.144] | `us` | ↓ | 92.07% (below) |
| 62 | `cuda_launch` | `stream_us` | `1.898` [2.018, 1.815, 1.898] | `2.132` [2.125, 2.132, 2.235] | `us` | ↓ | 89.02% (below) |
| 63 | `cuda_launch` | `sync_us` | `4.842` [5.007, 4.841, 4.842] | `4.632` [4.653, 4.632, 4.600] | `us` | ↓ | **104.53%** |
| 64 | `compute` | `fp32_fma_gflops` | `6,315.7` [6,315.7, 6,527.8, 6,260.3] | `8,608.1` [8,606.9, 8,609.8, 8,608.1] | `GFLOP/s` | ↑ | **136.30%** |
| 65 | `compute` | `gemm_fp32_2048_tflops` | `0.79` [0.79, 0.79, 0.78] | `1.06` [1.06, 1.06, 1.06] | `TFLOP/s` | ↑ | **134.18%** |
| 66 | `compute` | `gemm_wmma_fp16_4096_tflops` | `4.04` [4.06, 4.03, 4.04] | `4.08` [4.08, 4.08, 4.07] | `TFLOP/s` | ↑ | **100.99%** |
| 67 | `vmm` | `case_a_stream_gbps` | `423.18` [423.18, 422.85, 423.36] | `422.87` [423.53, 422.87, 418.60] | `GB/s` | ↑ | 99.93% (near) |
| 68 | `vmm` | `case_a_d2d_gbps` | `370.97` [376.66, 370.97, 370.66] | `363.78` [363.78, 364.57, 343.09] | `GB/s` | ↑ | 98.06% (near) |
| 69 | `vmm` | `case_b1_map_us` | `4.0` [3.7, 4.3, 4.0] | `4.7` [4.7, 3.6, 6.1] | `us` | ↓ | 85.11% (below) |
| 70 | `vmm` | `case_b1_vmm_stream_gbps` | `334.08` [334.23, 334.08, 333.52] | `327.82` [327.82, 328.10, 326.42] | `GB/s` | ↑ | 98.13% (near) |
| 71 | `vmm` | `case_b2_2m_chunk_avg_us` | `84.4` [85.6, 82.0, 84.4] | `17.1` [16.7, 17.1, 22.3] | `us` | ↓ | **493.57%** |
| 72 | `vmm` | `case_b2_vmm2m_tlb4k_mpages_s` | `5,560.48` [7,104.09, 5,560.48, 5,560.11] | `5,281.06` [5,708.50, 5,267.80, 5,281.06] | `Mpages/s` | ↑ | 94.97% (below) |
| 73 | `vmm` | `case_c_scatter_create_us` | `41.8` [41.8, 29.9, 44.0] | `12.7` [12.7, 11.5, 34.5] | `us` | ↓ | **329.13%** |
| 74 | `vmm` | `case_e_hostreg_pin_us` | `3,099.0` [3,099.0, 3,033.7, 3,531.5] | `2,229.3` [2,119.1, 2,229.3, 6,767.2] | `us` | ↓ | **139.01%** |
| 75 | `vmm` | `case_e_hostreg_unpin_us` | `3,062.6` [2,845.9, 3,584.6, 3,062.6] | `551.5` [537.0, 551.5, 2,601.1] | `us` | ↓ | **555.32%** |
| 76 | `managed_full` | `256m_rw_gbs` | `379.68` [379.68, 381.03, 377.98] | `11.83` [11.83, 11.83, 11.46] | `GB/s` | ↑ | 3.12% (below) |
| 77 | `managed_full` | `256m_alloc_ms` | `0.08` [0.06, 0.08, 0.08] | `144.18` [142.24, 144.18, 145.04] | `ms` | ↓ | 0.06% (below) |
| 78 | `managed_full` | `256m_repf_ms` | `40.61` [40.61, 40.61, 40.67] | `37.67` [41.48, 37.67, 33.91] | `ms` | ↓ | **107.80%** |
| 79 | `lifecycle` | `ctx_churn_50_ms` | `7,139` [7,139, 7,038, 7,551] | `6,532` [6,549, 6,279, 6,532] | `ms` | ↓ | **109.29%** |
| 80 | `lifecycle` | `nvidia_smi_ms` | `836` [828, 836, 837] | `25` [25, 28, 25] | `ms` | ↓ | **3344.00%** |
| 81 | `vulkan` | `vk_compute_ms` | `1,232` [1,322, 1,186, 1,232] | `241` [237, 251, 241] | `ms` | ↓ | **511.20%** |
| 82 | `vulkan` | `vk_full_ms` | `1,169` [1,160, 1,194, 1,169] | `261` [248, 295, 261] | `ms` | ↓ | **447.89%** |
| 83 | `vulkan` | `vk_3d_ms` | `1,201` [1,216, 1,179, 1,201] | `272` [271, 272, 280] | `ms` | ↓ | **441.54%** |
| 84 | `vulkan` | `vulkaninfo_ms` | `1,174` [1,174, 1,110, 1,196] | `233` [249, 219, 233] | `ms` | ↓ | **503.86%** |
| 85 | `media` | `nvenc_h264_fps` | `103.16` [96.18, 105.56, 103.16] | `163.67` [159.57, 165.02, 163.67] | `fps` | ↑ | **158.66%** |
| 86 | `media` | `nvenc_hevc_fps` | `98.33` [98.33, 103.52, 90.69] | `159.40` [156.49, 167.69, 159.40] | `fps` | ↑ | **162.11%** |
| 87 | `media` | `nvdec_h264_fps` | `114.72` [114.72, 114.85, 106.50] | `220.91` [220.91, 222.39, 214.75] | `fps` | ↑ | **192.56%** |
| 88 | `media` | `nvdec_hevc_fps` | `122.20` [129.70, 120.63, 122.20] | `267.14` [267.14, 275.74, 250.42] | `fps` | ↑ | **218.61%** |
| 89 | `media` | `hdr10_150f_wall_ms` | `13,255` [12,645, 13,437, 13,255] | `12,243` [13,364, 11,879, 12,243] | `ms` | ↓ | **108.27%** |
| 90 | `media` | `hdr10_600f_wall_ms` | `14,782` [13,264, 16,019, 14,782] | `13,445` [13,120, 13,877, 13,445] | `ms` | ↓ | **109.94%** |

---

## Complete 4-Profile Kernel Ioctl Comparison (`ioctl_time.so`) `[O]`

Across the three non-`api_bench` workloads (`vk_full`, `ctx_churn3`, `bench_quick`), Wave 19 R13.2 cut aggregate kernel ioctl time by **`-231.107 ms`** (`80.82%` of Stock / **`1.237×` faster**). In `api_bench`, non-managed RM ioctls were markedly faster (`nvidiactl 0x2b -111.373 ms`, `nvidia0 0x27 -111.190 ms`, `nvidia-uvm 0x22 -31.030 ms`, `nvidia-uvm 0x25 -18.104 ms`), while the total was `+844.361 ms` higher against Stock `550.163.01` due to the tested build's `256 MiB` managed-memory path (`nvidia-uvm mmap0 +762.306 ms` and `nvidia-uvm 0x1c +129.074 ms`; Stock `580` was not measured on this card, so this comparison does not isolate GSP-580 as the cause):

| Profile | Paired Stock `550.163.01` `[S1, S2, S3]` | `nvidia_rs` R13.2 `[S1, S2, S3]` | Delta | `%` Stock Time / Speedup | Top Per-Ioctl Drivers (Median Sample) |
|---|---:|---:|---:|---:|---|
| **`vk_full`** | `249.689 ms` (`1,425`) [249.689, 247.079, 250.036] | **`131.322 ms`** (`1,349`) [130.383, 131.322, 132.927] | **`-118.367 ms`** (`-47.41%`) | **`52.59%` / `1.901×`** | `nvidia-modeset 0` `-135.064 ms`, `nvidiactl 0x4a` `-10.308 ms`, `0x4e` `-1.829 ms`, `0x57` `-1.801 ms` (offset by `0x2b` `+20.978 ms`, `0x29` `+8.111 ms`) |
| **`ctx_churn3`** | `345.880 ms` (`1,817`) [381.696, 296.146, 345.880] | **`305.267 ms`** (`1,766`) [320.861, 305.267, 294.629] | **`-40.613 ms`** (`-11.74%`) | **`88.26%` / `1.133×`** | `nvidiactl 0x2b` `-49.025 ms`, `uvm 0x25` `-17.041 ms`, `uvm 0x22` `-9.159 ms`, `nvidia0 0xd7` `-6.134 ms` (offset by `uvm 0x1c` `+26.449 ms`, `0x29` `+14.746 ms`) |
| **`bench_quick`** | `609.350 ms` (`1,335`) [519.715, 697.610, 609.350] | **`537.223 ms`** (`1,334`) [571.007, 537.223, 520.573] | **`-72.127 ms`** (`-11.84%`) | **`88.16%` / `1.134×`** | `nvidia0 0x27` `-90.089 ms`, `uvm 0x25` `-14.792 ms`, `uvm 0x22` `-4.092 ms` (offset by `0x2b` `+15.164 ms`, `0x2a` `+12.863 ms`, `uvm 0x21` `+8.249 ms`) |
| **Subtotal (3 profiles)** | **`1,204.919 ms`** (`4,577` calls) | **`973.812 ms`** (`4,449` calls) | **`-231.107 ms`** (`-19.18%`) | **`80.82%` / `1.237×`** | Faster on all 3 non-`api_bench` workloads |
| **`api_bench`** | `2,785.790 ms` (`11,134`) [2,742.965, 2,785.790, 3,034.360] | `3,630.151 ms` (`10,817`) [3,600.477, 3,661.392, 3,630.151] | `+844.361 ms` (`+30.31%`) | `130.31%` / `0.767×` | Faster: `0x2b` `-111.373 ms`, `nvidia0 0x27` `-111.190 ms`, `uvm 0x22` `-31.030 ms`, `uvm 0x25` `-18.104 ms`; Managed `256 MiB` path: `uvm mmap0` `+762.306 ms`, `uvm 0x1c` `+129.074 ms` |
| **Grand Total (all 4)** | **`3,990.709 ms`** (`15,711` calls) | **`4,603.963 ms`** (`15,266` calls) | `+613.254 ms` (`+15.37%`) | `115.37%` / `0.867×` | Dominated by `api_bench` `256 MiB` managed `uvm mmap0` (`+762.3 ms`) + `uvm 0x1c` (`+129.1 ms`) vs. Stock `550` |

---

## Progression vs. Prior TU106 `v4` Baseline (`fc485e85`, `#1422`) `[O]`

Upgrading the same physical RTX 2070 from the earlier stacked `v4` build (`fc485e85`) to Wave 19 R13.2 (`bdc95f85` + overlay) improved 16 of 17 tracked cross-build metrics, closed `ctx_create` to Stock parity (`77.35 -> 65.43 ms` vs. Stock `65.01 ms`), lifted warm 4K HDR10 `150f` ahead of Stock (`0.75 -> 0.65 s` vs. Stock `0.73 s`), freed **`+24 MiB`** of usable VRAM (`7,899 -> 7,923 MiB`, from GR/Falcon context buffers moved to main RM VRAM heap), and eliminated `v4`'s 6 ratelimited head-disable `-16` retries:

| Metric | Prior TU106 `v4` (`fc485e85`) | Wave 19 R13.2 (`Run 098`) | Speedup vs. `v4` |
|---|---:|---:|---:|
| `init_plus_first_ctx (ms)` | `121.0` | `93.5` | **1.294×** |
| `ctx_create (ms)` | `77.35` | `65.43` | **1.182×** |
| `memfree_1g (us)` | `65.9` | `59.3` | **1.111×** |
| `hostregister_64m (us)` | `2041.6` | `1913.3` | **1.067×** |
| `hostunregister_64m (us)` | `631.7` | `467.8` | **1.350×** |
| `vmm_e_hostreg_pin (us)` | `5044.1` | `2229.3` | **2.263×** |
| `vmm_e_hostreg_unpin (us)` | `704.1` | `551.5` | **1.277×** |
| `vmm_c_scatter_create (us)` | `26.5` | `12.7` | **2.087×** |
| `blocking_ctx_launch_sync (us)` | `18.4` | `17.6` | **1.045×** |
| `blocking_event_launch_sync (us)` | `18.9` | `18.2` | **1.038×** |
| `gemm_fp32_2048 (TFLOP/s)` | `0.8` | `1.06` | **1.325×** |
| `ctx_churn_per_round (ms)` | `150.5` | `130.64` | **1.152×** |
| `managed_256m_alloc (ms)` | `228.2` | `144.18` | **1.583×** |
| `managed_256m_repf (ms)` | `59.87` | `37.67` | **1.589×** |
| `managed_cpu_full_write (GB/s)` | `25.0` | `24.14` | 0.966× (slower) |
| `jellyfin_hdr10_150f_warm (s)` | `0.75` | `0.65` | **1.154×** |
| `jellyfin_hdr10_600f_warm (fps)` | `309.0` | `324.0` | **1.049×** |

---

## All 30 Metrics `< 100%` Paired Stock (`Run 098`) `[O]` + `[A]`

Every metric where R13.2's `3×` median trailed Paired Stock `550.163.01` is itemized below in ascending order of ratio (`5` observed `256 MiB` managed-memory losses against Stock `550.163.01`, `1` BAR1/64M scrub path, `13` moderate `78.43%–97.31%` deltas, and `11` near-parity `98.02%–99.93%` metrics; Stock `580` was not measured on this card, so the managed-memory rows record observed behavior on this build vs. Stock `550` without isolating GSP-580 as the cause):

| # | Metric | R13.2 Median `[S1, S2, S3]` | Paired Stock Median `[S1, S2, S3]` | vs. Stock | Category / Analysis |
|---:|---|---:|---:|---:|---|
| 1 | `cuda_api/managed_alloc_256m` | `142,929.4` [182,240.1, 142,929.4, 142,098.6] `us` | `56.2` [56.2, 56.0, 62.4] `us` | `0.04%` | **Observed `256 MiB` managed loss vs. Stock `550` `[O]`:** This build allocates and pins `256 MiB` sysmem upfront at `cuMemAllocManaged` time vs. Stock `550`'s lazy virtual reservation. |
| 2 | `managed_full/256m_alloc_ms` | `144.18` [142.24, 144.18, 145.04] `ms` | `0.08` [0.06, 0.08, 0.08] `ms` | `0.06%` | **Observed `256 MiB` managed loss vs. Stock `550` `[O]`:** Same upfront `256 MiB` allocation path (`1.583×` faster than `v4`'s `228.20 ms`). |
| 3 | `cuda_api/managed_gpu_retouch` | `6.77` [6.77, 6.77, 6.65] `GB/s` | `415.92` [417.53, 415.92, 415.50] `GB/s` | `1.63%` | **Observed `256 MiB` managed loss vs. Stock `550` `[O]`:** GPU reads sysmem at PCIe Gen3 x8 rate (`6.77 GB/s`) in this tested build instead of migrating pages to GDDR6 VRAM (`415.92 GB/s` on Stock `550`). |
| 4 | `managed_full/256m_rw_gbs` | `11.83` [11.83, 11.83, 11.46] `GB/s` | `379.68` [379.68, 381.03, 377.98] `GB/s` | `3.12%` | **Observed `256 MiB` managed loss vs. Stock `550` `[O]`:** Same PCIe Gen3 x8 sysmem R+W ceiling (`11.83 GB/s`) vs. Stock `550` VRAM-migrated GDDR6 (`379.68 GB/s`). |
| 5 | `cuda_api/managed_free_256m` | `89,255.5` [99,495.2, 89,255.5, 85,747.1] `us` | `5,242.1` [5,242.1, 5,113.9, 5,827.9] `us` | `5.87%` | **Observed `256 MiB` managed loss vs. Stock `550` `[O]`:** Synchronous teardown/unmap of `256 MiB` pinned sysmem vs. Stock `550` lazy faulted teardown. |
| 6 | `cuda_api/memalloc_64m` | `1,298.4` [1,315.5, 1,283.4, 1,298.4] `us` | `96.6` [90.9, 96.6, 112.6] `us` | `7.44%` | **256 MiB BAR1 / 64M scrub path `[O]`:** Hits synchronous 64 MiB CE scrub/reap (`1.30 ms`), whereas `memalloc_1g` hits the clean reuse pool (`89.4` vs. `172.2 us`, `192.62%`). |
| 7 | `pytorch/launch_sync_us` | `26.52` [26.52, 23.14, 32.33] `us` | `20.80` [20.80, 21.15, 20.07] `us` | `78.43%` | **PyTorch sync overhead (`+5.72 us`) `[O]`:** Elevated sample spread (`23.14–32.33 us`) under host background CPU load (`~6.4`); native `cuda_launch/sync_us` beat Stock (`4.632` vs. `4.842 us`, `104.53%`). |
| 8 | `pytorch/launch_us` | `9.93` [10.22, 9.64, 9.93] `us` | `8.17` [8.17, 8.65, 7.65] `us` | `82.28%` | **PyTorch dispatch overhead (`+1.76 us`) `[O]`:** Cross-branch `580` vs. `550` userspace + host CPU load (`~6.4`). |
| 9 | `vmm/case_b1_map_us` | `4.7` [4.7, 3.6, 6.1] `us` | `4.0` [3.7, 4.3, 4.0] `us` | `85.11%` | **VMM map variance (`+0.7 us`) `[O]`:** Sample 2 (`3.6 us`) beat all Stock samples (`3.7–4.3 us`); S3 spiked to `6.1 us` under host load. |
| 10 | `cuda_launch/stream_us` | `2.132` [2.125, 2.132, 2.235] `us` | `1.898` [2.018, 1.815, 1.898] `us` | `89.02%` | **Small launch overhead (`+0.234 us`) `[O]`:** Consistent with `v4` (`1.966 us` vs. Stock `1.89 us`); `cuda_launch/sync_us` beats Stock (`104.53%`). |
| 11 | `cuda_api/managed_cpu_full_read` | `12.17` [12.17, 12.06, 12.96] `GB/s` | `13.65` [13.76, 13.65, 10.88] `GB/s` | `89.16%` | **Managed CPU read (`-1.48 GB/s`) `[O]`:** Overlapping spreads (R13.2 S3 `12.96` > Stock S3 `10.88 GB/s`); `managed_cpu_full_write` beats Stock (`159.87%`). |
| 12 | `cuda_launch/enqueue_us` | `2.144` [2.152, 2.122, 2.144] `us` | `1.974` [2.036, 1.947, 1.974] `us` | `92.07%` | **Small launch overhead (`+0.170 us`) `[O]`:** Matches prior `v4` gap (`2.09` vs. `1.95 us`). |
| 13 | `cuda_api/h2d_4b` | `5.12` [5.12, 4.84, 5.39] `us` | `4.78` [4.78, 4.75, 4.98] `us` | `93.36%` | **Small PCIe round-trip (`+0.34 us`) `[O]`:** Overlapping spread (`4.84` on S2 vs. Stock `4.75–4.98 us`); `h2d_64k` beats Stock (`104.09%`). |
| 14 | `cuda_api/hostfree_64m` | `17,425.1` [17,432.8, 16,100.1, 17,425.1] `us` | `16,412.5` [16,412.5, 18,480.4, 15,900.2] `us` | `94.19%` | **Host unpin variance (`+1.01 ms`) `[O]`:** S2 (`16.10 ms`) beat Stock median (`16.41 ms`); `hostfree_256m` beats Stock (`100.81%`). |
| 15 | `cuda_api/managed_cpu_touch` | `481.49` [481.49, 481.85, 475.27] `GB/s` | `507.22` [507.22, 545.32, 438.99] `GB/s` | `94.93%` | **Strided CPU touch (`-25.7 GB/s`) `[O]`:** Tight R13.2 spread (`475–482 GB/s`) vs. wider Stock spread (`439–545 GB/s`). |
| 16 | `vmm/case_b2_vmm2m_tlb4k_mpages_s` | `5,281.06` [5,708.50, 5,267.80, 5,281.06] `Mpages/s` | `5,560.48` [7,104.09, 5,560.48, 5,560.11] `Mpages/s` | `94.97%` | **4 KiB TLB walk (`-5.0%`) `[O]`:** S1 (`5,708.5 Mpages/s`) beat Stock S2/S3 (`5,560`); `vmm/case_b2_2m_chunk_avg_us` beats Stock `4.94×`. |
| 17 | `cuda_api/d2h_4b` | `5.07` [5.07, 4.73, 5.28] `us` | `4.86` [4.80, 4.86, 4.96] `us` | `95.86%` | **Small PCIe round-trip (`+0.21 us`) `[O]`:** S2 (`4.73 us`) beat all Stock samples (`4.80–4.96 us`); `d2h_64k` beats Stock (`104.66%`). |
| 18 | `cuda_api/hostalloc_256m` | `207,308.3` [207,308.3, 204,729.6, 213,987.5] `us` | `201,156.6` [206,450.5, 201,156.6, 199,002.2] `us` | `97.03%` | **256 MiB host alloc (`+6.15 ms`, `-3.0%`) `[O]`:** `Zone Normal` order-10 scarcity (`0–11` on R13.2 vs. `27–52` on Stock); `hostfree_256m` beats Stock (`100.81%`). |
| 19 | `cuda_api/h2d_4k` | `5.57` [5.68, 5.51, 5.57] `us` | `5.42` [5.42, 5.36, 5.53] `us` | `97.31%` | **Small PCIe transfer (`+0.15 us`) `[O]`:** Within `0.15 us` (`5.51–5.68` vs. `5.36–5.53 us`). |
| 20 | `cuda_api/module_load` | `35.4` [40.1, 33.5, 35.4] `us` | `34.7` [34.7, 36.6, 34.4] `us` | `98.02%` | **Near parity (`+0.7 us`, `-1.98%`) `[O]`:** S2 (`33.5 us`) beat all Stock samples (`34.4–36.6 us`). |
| 21 | `vmm/case_a_d2d_gbps` | `363.78` [363.78, 364.57, 343.09] `GB/s` | `370.97` [376.66, 370.97, 370.66] `GB/s` | `98.06%` | **Near parity (`-1.94%`) `[O]`:** S1/S2 (`363.8–364.6 GB/s`), slight S3 dip (`343.1 GB/s`). |
| 22 | `vmm/case_b1_vmm_stream_gbps` | `327.82` [327.82, 328.10, 326.42] `GB/s` | `334.08` [334.23, 334.08, 333.52] `GB/s` | `98.13%` | **Near parity (`-1.87%`) `[O]`:** Within `6.3 GB/s` of Stock (`327.82` vs. `334.08 GB/s`). |
| 23 | `cuda_api/d2h_4k` | `5.40` [5.60, 5.30, 5.40] `us` | `5.31` [5.25, 5.31, 5.35] `us` | `98.33%` | **Near parity (`+0.09 us`, `-1.67%`) `[O]`:** S2 (`5.30 us`) beat Stock median (`5.31 us`). |
| 24 | `cuda_api/h2d_pageable_4k` | `4.60` [4.60, 4.47, 4.62] `us` | `4.57` [4.40, 4.66, 4.57] `us` | `99.35%` | **Near parity (`+0.03 us`, `-0.65%`) `[O]`:** S2 (`4.47 us`) beat Stock median (`4.57 us`). |
| 25 | `cuda_api/ctx_create` | `65.43` [65.43, 63.50, 66.03] `ms` | `65.01` [63.88, 65.54, 65.01] `ms` | `99.36%` | **Near parity (`+0.42 ms`, `-0.64%`) `[O]`:** Major improvement over `v4` (`77.35 -> 65.43 ms`, `1.182×`); S2 (`63.50 ms`) beat all Stock samples. |
| 26 | `pytorch/d2h_pageable_gbs` | `6.30` [6.30, 6.51, 6.07] `GB/s` | `6.34` [6.34, 6.30, 6.47] `GB/s` | `99.37%` | **Near parity (`-0.04 GB/s`, `-0.63%`) `[O]`:** S2 (`6.51 GB/s`) beat all Stock samples (`6.30–6.47 GB/s`). |
| 27 | `cuda_api/blocking_event_launch_sync` | `18.2` [18.4, 18.2, 17.0] `us` | `18.1` [18.1, 19.1, 18.0] `us` | `99.45%` | **Near parity (`+0.10 us`, `-0.55%`) `[O]`:** S3 (`17.0 us`) beat all Stock samples (`18.0–19.1 us`); `blocking_ctx_launch_sync` beats Stock (`102.84%`). |
| 28 | `cuda_api/hostalloc_64m` | `51,311.4` [51,311.4, 51,013.0, 57,564.4] `us` | `51,127.1` [51,127.1, 55,153.5, 50,260.7] `us` | `99.64%` | **Near parity (`+0.18 ms`, `-0.36%`) `[O]`:** Within `0.36%` (`51.31` vs. `51.13 ms`). |
| 29 | `pytorch/vram_copy_gbs` | `388.48` [388.47, 388.56, 388.48] `GB/s` | `389.13` [388.80, 389.20, 389.13] `GB/s` | `99.83%` | **Near parity (`-0.65 GB/s`, `-0.17%`) `[O]`:** Within `0.17%` noise floor. |
| 30 | `vmm/case_a_stream_gbps` | `422.87` [423.53, 422.87, 418.60] `GB/s` | `423.18` [423.18, 422.85, 423.36] `GB/s` | `99.93%` | **Near parity (`-0.31 GB/s`, `-0.07%`) `[O]`:** S1 (`423.53 GB/s`) beat all Stock samples (`422.85–423.36 GB/s`). |

---

## All-4-Category Verification, Production Workloads & Kernel Audit `[O]`

### Standalone Turing `C57D`/`C57E` Display KMS & 3D Graphics

| Subsystem / Test | Result | Observed Details `[O]` |
|---|---|---|
| Pre-Stock & Post-Stock `C57D`/`C57E` KMS (`card0-DP-4`) | **PASS (2/2)** | Both pre-Stock (`25.15 ms` modeset / `25.04 ms` disable) and post-Stock (`20.31 ms` modeset / `20.81 ms` disable) exited **`TU106_DISPLAY_PHASE1_100PCT_PASS`** at `2560x1440@100Hz` (`clk=410.5 MHz`, 256-byte EDID, 40 modes): `64×64` & `256×256` atomic HW cursor 9-pos sweep (`100.0`/`90.0 ms`, `9.96–9.98 ms` vblank cadence) + legacy `CURSOR2` + atomic disable, dynamic VRR `0 -> 1 -> 0` (`9.86–10.00 ms` flips), 3×3 `CTM` + 1024-entry `GAMMA_LUT`/`DEGAMMA_LUT` + active flip + clean `0/0/0` restore, 5-port reprobe, **`0` `-EBUSY` / `0` head-disable retries**, and **`nvidia_rs_drm refcnt=0`** on close. |
| Vulkan `1.4.312` Compute, Full & 3D RenderPass | **PASS** | `VK_LOADER 1.4.309`, `NVIDIA GeForce RTX 2070` (`10de:1f02`), `247` extensions, `5` queue families (`VK_KHR_video_decode/encode_h264/h265`). `vk_full_probe`: `compute_fill_copy`, `compute_spirv_dispatch`, and `64×64` `graphics_offscreen_render` bit-exact `4096/4096`; `vk_3d_render`: bit-exact `8,192` tri + `57,344` bg pixels (`rc=0`). |
| OpenGL `4.6.0` / EGL `1.5` GBM 3D + PRIME | **PASS** | `EGL 1.5`, `OpenGL 4.6.0 NVIDIA 580.178.04`; `GBM_BO_NO_SCANOUT` (`mod=0x300000000e08014`) and `GBM_BO_SCANOUT` (`mod=0x300000000606014`) PRIME `dmabuf_fd` exports PASS; GLSL 3D triangle bit-exact (`8,192` tri + `57,344` bg pixels, `EGL_GBM_GL46_3D_PASS`). |
| Hardware Media (`NVENC`/`NVDEC` 1080p60) | **PASS** | `h264_nvenc` `300f` (`267 fps`, `4.4×` RT), `hevc_nvenc` `300f` (`290 fps`, `4.79×` RT), `h264_cuvid` `300f` (`6.56×` RT), `hevc_cuvid` `300f` (`19.2×` RT) — `MEDIA_ALL_PASS`. |

### VRAM Scrubbing, Context Churn, Production Restore & Kernel Health Audit

- **VRAM Zeroing / Scrub-on-Free (`vram_leak`):** Active `COPY2` (`0xc5b5`, `chid=1`) CE scrubber + `< 1 s` boot prescrub (`cursor 0x1f3d70000`); **`0` non-zero / `0` leaked marker words** across `1 GiB` default (`0xdeadbeef`), `7.67 GiB` `SIGKILL` (`0xcafebabe`, `cuMemGetInfo` `8,206,286,848` free / `8,308,326,400` total), and `8.19 GB` (`17`-piece) full-VRAM sweep.
- **Context Churn (`ctx_churn`):** `50 / 50` rounds PASS on every sample (`7,826 -> 7,824 MiB` free VRAM delta `2 MiB` on R13.2; `7,870 -> 7,870 MiB` on Stock; `130.64 ms/round`, `1.152×` faster than `v4`).
- **Live Production Verification (Post-Return on R13.2):**
  - **Warm LLM Inference (`Ollama qwen3:8b`, `37/37` GPU layers):** **`60.97 tok/s`** median (`[60.60, 61.29, 60.97] tok/s`, warm load `0.86–1.43 ms`, **`+16.2%`** vs. Stock `550` `52.45 tok/s`).
  - **Warm 4K HDR10 `tonemap_cuda -> h264_nvenc` Transcoding:** `150f` **`0.65 s`** (`[0.65, 0.66, 0.65] s`, **`7.51×` RT**, beating both `v4` `0.75 s` and Stock `550` `0.73 s`); `600f` **`324 fps`** (`[324, 324, 325] fps`, **`10.8×` RT**, `1.84 s`, all-time TU106 record).
  - **Containerized GPU Services & Monitoring:** All **`6 / 6`** containerized GPU services restored `running (healthy)` with `restarts=0`, XML telemetry sidecar verified (`820` XML lines), and virtual display service active.
- **Full `kernel.log` & Taint Audit (`1,351` lines across v4 unload, R13.2 bring-up, 4-cat verify, 6 paired samples, Stock swap, post-Stock display verify, and production restore):**
  - **`0`** Xids, **`0`** GSP `0x1006`, **`0`** `IO_PAGE_FAULT`, **`0`** RC errors, **`0`** `x86/PAT` errors, **`0`** BUG/Oops/WARNING, **`0`** display `-EBUSY` / `STATE_ERROR`.
  - **`tainted=12289`** (`1 + 4096 + 8192`, oops bit `128 = 0`), **`0`** `D`-state tasks, `/dev/nvidia-modeset c 195 254`, `/dev/nvidia-caps 0755`, `nvidia_rs_drm refcnt=0`.

---

## Upstream Pull Requests

Reproducing Run `098` on `origin/master` depends on the already-merged Wave 13/Stage 3-4 foundation PRs (`#1204`, `#1212`–`#1214`, `#1224`–`#1226`, `#1231`, `#1234`, `#1236`, `#1305`, `#1306`, `#1308`, `#1310`, `#1311`, `#1422`) plus the open PR stack and remaining Wave 19 R13.2 / TU106 overlay extractions below:

| Scope | PR |
|---|---|
| Turing TU106 NvDisplay v04_00 (`C57D`/`C57E`) usage bounds, `nvdisp_cursor_ctrl_disabled` & sequential `BlankHeadEvo` detach | [#1421](https://github.com/nvdriver/nvdriver/pull/1421) |
| DRM `semsurf` pending-wait cancellation & module refcount-leak fix (`nvidia_rs_drm refcnt=0`) | [#1553](https://github.com/nvdriver/nvdriver/pull/1553) |
| UVM x86 `_PAGE_DIRTY` writable CPU PTEs & batched `SysmemPageTree` DMA syncs (`O1`/`O2`) | [#1554](https://github.com/nvdriver/nvdriver/pull/1554) |
| Ada/Turing display `readonly_probe`, NVKMS/`ALLOC_MEMORY` ABI, LUT, flip & PRIME scanout | [#1241](https://github.com/nvdriver/nvdriver/pull/1241) |
| Explicit-sync ioctls (`0x1d`/`0x1e`), color management & VRR properties | [#1233](https://github.com/nvdriver/nvdriver/pull/1233) |
| UVM batched 64 KiB dual-PDE sysmem PTEs, lockless `0x2f` & `O(1)` policy span | [#1309](https://github.com/nvdriver/nvdriver/pull/1309) |
| Pure UVM pushbuffer encoders & managed memory state machine (`S1`–`S6`) | [#1230](https://github.com/nvdriver/nvdriver/pull/1230), [#1232](https://github.com/nvdriver/nvdriver/pull/1232) |
| GSP-RM channel/device teardown hardening & `NVA06F` host channel controls | [#1227](https://github.com/nvdriver/nvdriver/pull/1227), [#1205](https://github.com/nvdriver/nvdriver/pull/1205) |
| Async Copy Engine VRAM scrub-on-free (draft) | [#932](https://github.com/nvdriver/nvdriver/pull/932) |
| Companion RTX 4090 (AD102) Wave 19 R13.2 Zero-Load Paired Field Report (`Run 097`) | [#1552](https://github.com/nvdriver/nvdriver/pull/1552) |
| Remaining Wave 19 R13.2 extractions (`O3`/`O4`/`O6`/`O7`/`O8`/`O9`/`R13.1`/`R13.2` hardirq + 256 MiB BAR1 `modeset_vram_alloc` scrub wait + Linux `6.12` non-const `mode_valid` compat) | Follow-up PRs from `feat/wave13-r13-perf` (`bdc95f85`) |
