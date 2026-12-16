/* Dynamic Kernel Resource Scaling Stress Test (Criterion 3)
 *
 * Deliberately stresses dynamic kernel storage in uvm_node.rs & rmapi_node.rs:
 *   - Phase 1: 640 simultaneous distinct 4 KiB CUDA device buffers across 4 GPUs (160/GPU)
 *   - Phase 2: 48 simultaneous Managed Memory (cuMemAllocManaged) ranges (> old MAX_MANAGED_RANGES=32)
 *   - Phase 3: 24 simultaneous concurrent CUDA contexts across 4 GPUs (6/GPU) with
 *              48 streams & 192 events (exercising dynamic PAGE_TREES & SEM_POOLS slabs)
 *   - Phase 4: Second wave of 24 fresh contexts across 4 GPUs (48 total contexts created/destroyed)
 *              verifying clean reuse and zero memory/resource leaks.
 *
 * Verifies zero CUDA_ERROR_OUT_OF_MEMORY / NV_ERR_INSUFFICIENT_RESOURCES,
 * exact deterministic FNV-1a digest (stock vs rust parity), and clean module unload.
 *
 * Build:
 *   cc -O2 -Wall -Wextra tools/cuda_dynamic_scale_stress.c -ldl \
 *      -o target/hardware-hello/cuda-dynamic-scale-stress
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda_ptx_target.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef uint64_t CUdeviceptr;

#define CU_MEM_ATTACH_GLOBAL 0x1
#define SMALL_BUFS_TOTAL 640
#define SMALL_BUF_WORDS 1024 /* 4 KiB */
#define MANAGED_RANGES_TOTAL 48
#define MANAGED_RANGE_WORDS 4096 /* 16 KiB */
#define CONCURRENT_CTXS_PER_WAVE 24
#define CTX_WAVES 2
#define STREAMS_PER_CTX 2
#define EVENTS_PER_CTX 8

static const char PTX_SCALE_KERNEL[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry scale_xform(\n"
    "    .param .u64 buf_ptr,\n"
    "    .param .u32 xor_mask,\n"
    "    .param .u32 add_val,\n"
    "    .param .u32 count\n"
    ") {\n"
    "    .reg .u32 %r<10>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    .reg .pred %p<2>;\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n"
    "    ld.param.u32 %r5, [count];\n"
    "    setp.ge.u32 %p1, %r4, %r5;\n"
    "    @%p1 bra DONE;\n"
    "    ld.param.u64 %rd1, [buf_ptr];\n"
    "    ld.param.u32 %r6, [xor_mask];\n"
    "    ld.param.u32 %r7, [add_val];\n"
    "    mul.wide.u32 %rd2, %r4, 4;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    ld.global.u32 %r8, [%rd3];\n"
    "    xor.b32 %r9, %r8, %r6;\n"
    "    add.u32 %r9, %r9, %r7;\n"
    "    st.global.u32 [%rd3], %r9;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static uint64_t fnv1a_u32(uint64_t h, uint32_t v) {
    for (int b = 0; b < 4; b++) {
        h ^= (uint64_t)((v >> (b * 8)) & 0xffu);
        h *= 1099511628211ull;
    }
    return h;
}

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamDestroy_v2)(CUstream);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuEventCreate)(CUevent *, unsigned int);
typedef CUresult (*fn_cuEventDestroy_v2)(CUevent);
typedef CUresult (*fn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*fn_cuEventSynchronize)(CUevent);
typedef CUresult (*fn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, CUstream, void **, void **);

#define LOAD_SYM(lib, name) \
    fn_##name name = (fn_##name)dlsym(lib, #name); \
    if (!name) { fprintf(stderr, "missing symbol %s\n", #name); dlclose(lib); return 2; }

#define CHECK_CU(expr, step) \
    do { \
        CUresult _r = (expr); \
        if (_r != 0) { \
            fprintf(stderr, "FAIL %s: CUresult=%d\n", (step), _r); \
            printf("{\"passed\":false,\"failed_step\":\"%s\",\"cu_result\":%d}\n", (step), _r); \
            dlclose(lib); \
            return 1; \
        } \
    } while (0)

int main(int argc, char **argv) {
    if (argc != 1) {
        fprintf(stderr, "usage: %s\n", argv[0]);
        return 2;
    }
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) lib = dlopen("libcuda.so", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen libcuda failed: %s\n", dlerror());
        return 2;
    }

    LOAD_SYM(lib, cuInit);
    LOAD_SYM(lib, cuDeviceGetCount);
    LOAD_SYM(lib, cuDeviceGet);
    LOAD_SYM(lib, cuCtxCreate_v2);
    LOAD_SYM(lib, cuCtxDestroy_v2);
    LOAD_SYM(lib, cuCtxSetCurrent);
    LOAD_SYM(lib, cuCtxSynchronize);
    LOAD_SYM(lib, cuModuleLoadData);
    LOAD_SYM(lib, cuModuleUnload);
    LOAD_SYM(lib, cuModuleGetFunction);
    LOAD_SYM(lib, cuMemAlloc_v2);
    LOAD_SYM(lib, cuMemFree_v2);
    LOAD_SYM(lib, cuMemAllocManaged);
    LOAD_SYM(lib, cuMemcpyHtoD_v2);
    LOAD_SYM(lib, cuMemcpyDtoH_v2);
    LOAD_SYM(lib, cuStreamCreate);
    LOAD_SYM(lib, cuStreamDestroy_v2);
    LOAD_SYM(lib, cuStreamSynchronize);
    LOAD_SYM(lib, cuEventCreate);
    LOAD_SYM(lib, cuEventDestroy_v2);
    LOAD_SYM(lib, cuEventRecord);
    LOAD_SYM(lib, cuEventSynchronize);
    LOAD_SYM(lib, cuLaunchKernel);

    CHECK_CU(cuInit(0), "cuInit");
    int gpu_count = 0;
    CHECK_CU(cuDeviceGetCount(&gpu_count), "cuDeviceGetCount");
    if (gpu_count <= 0) {
        fprintf(stderr, "No CUDA GPUs found\n");
        dlclose(lib);
        return 1;
    }
    if (gpu_count > 8) gpu_count = 8;

    CUdevice devs[8];
    CUcontext base_ctxs[8];
    CUmodule base_mods[8];
    CUfunction base_fns[8];
    static char ptx[8][sizeof(PTX_SCALE_KERNEL)]; /* one image per GPU: archs may differ */
    for (int g = 0; g < gpu_count; g++) {
        CHECK_CU(cuDeviceGet(&devs[g], g), "cuDeviceGet");
        memcpy(ptx[g], PTX_SCALE_KERNEL, sizeof(PTX_SCALE_KERNEL));
        ptx_retarget_for_device(ptx[g], devs[g]);
        CHECK_CU(cuCtxCreate_v2(&base_ctxs[g], 0, devs[g]), "cuCtxCreate_base");
        CHECK_CU(cuModuleLoadData(&base_mods[g], ptx[g]), "cuModuleLoadData_base");
        CHECK_CU(cuModuleGetFunction(&base_fns[g], base_mods[g], "scale_xform"), "cuModuleGetFunction_base");
    }

    uint64_t digest = 14695981039346656037ull;
    uint32_t host_buf[SMALL_BUF_WORDS];
    uint32_t out_buf[SMALL_BUF_WORDS];

    /* Phase 1: 640 simultaneous distinct 4 KiB device buffers across all GPUs */
    CUdeviceptr small_bufs[SMALL_BUFS_TOTAL];
    int small_owner[SMALL_BUFS_TOTAL];
    for (int i = 0; i < SMALL_BUFS_TOTAL; i++) {
        int g = i % gpu_count;
        small_owner[i] = g;
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "phase1_set_ctx");
        CHECK_CU(cuMemAlloc_v2(&small_bufs[i], SMALL_BUF_WORDS * sizeof(uint32_t)), "phase1_alloc_4k");
        for (uint32_t w = 0; w < SMALL_BUF_WORDS; w++) {
            host_buf[w] = (uint32_t)i * 2654435761u ^ (w * 2246822519u);
        }
        CHECK_CU(cuMemcpyHtoD_v2(small_bufs[i], host_buf, sizeof(host_buf)), "phase1_htod");
    }
    for (int i = 0; i < SMALL_BUFS_TOTAL; i++) {
        int g = small_owner[i];
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "phase1_launch_ctx");
        uint64_t ptr = small_bufs[i];
        uint32_t xor_mask = 0x5A3C9617u ^ (uint32_t)i;
        uint32_t add_val = (uint32_t)(i * 17 + 3);
        uint32_t count = SMALL_BUF_WORDS;
        void *params[] = { &ptr, &xor_mask, &add_val, &count };
        CHECK_CU(cuLaunchKernel(base_fns[g], SMALL_BUF_WORDS / 256, 1, 1, 256, 1, 1, 0, NULL, params, NULL),
                 "phase1_launch");
    }
    for (int g = 0; g < gpu_count; g++) {
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "phase1_sync_ctx");
        CHECK_CU(cuCtxSynchronize(), "phase1_sync");
    }
    for (int i = 0; i < SMALL_BUFS_TOTAL; i++) {
        int g = small_owner[i];
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "phase1_dtoh_ctx");
        CHECK_CU(cuMemcpyDtoH_v2(out_buf, small_bufs[i], sizeof(out_buf)), "phase1_dtoh");
        uint32_t xor_mask = 0x5A3C9617u ^ (uint32_t)i;
        uint32_t add_val = (uint32_t)(i * 17 + 3);
        for (uint32_t w = 0; w < SMALL_BUF_WORDS; w++) {
            uint32_t init = (uint32_t)i * 2654435761u ^ (w * 2246822519u);
            uint32_t exp = (init ^ xor_mask) + add_val;
            if (out_buf[w] != exp) {
                fprintf(stderr, "phase1 mismatch buf=%d word=%u got=0x%08x exp=0x%08x\n",
                        i, w, out_buf[w], exp);
                printf("{\"passed\":false,\"failed_step\":\"phase1_verify\"}\n");
                dlclose(lib);
                return 1;
            }
        }
        digest = fnv1a_u32(digest, out_buf[0]);
        digest = fnv1a_u32(digest, out_buf[SMALL_BUF_WORDS - 1]);
    }
    for (int i = 0; i < SMALL_BUFS_TOTAL; i++) {
        CHECK_CU(cuCtxSetCurrent(base_ctxs[small_owner[i]]), "phase1_free_ctx");
        CHECK_CU(cuMemFree_v2(small_bufs[i]), "phase1_free");
    }

    /* Phase 2: 48 simultaneous Managed Memory ranges (> old MAX_MANAGED_RANGES=32) */
    CUdeviceptr managed_bufs[MANAGED_RANGES_TOTAL];
    for (int i = 0; i < MANAGED_RANGES_TOTAL; i++) {
        int g = i % gpu_count;
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "phase2_alloc_ctx");
        CHECK_CU(cuMemAllocManaged(&managed_bufs[i], MANAGED_RANGE_WORDS * sizeof(uint32_t), CU_MEM_ATTACH_GLOBAL),
                 "phase2_alloc_managed");
        uint32_t *cpu_ptr = (uint32_t *)(uintptr_t)managed_bufs[i];
        if (!cpu_ptr) {
            fprintf(stderr, "phase2 null managed pointer for range=%d\n", i);
            printf("{\"passed\":false,\"failed_step\":\"phase2_alloc_managed_null\"}\n");
            dlclose(lib);
            return 1;
        }
        for (uint32_t w = 0; w < MANAGED_RANGE_WORDS; w++) {
            cpu_ptr[w] = 0x13579BDFu ^ ((uint32_t)i << 16) ^ w;
        }
    }
    for (int i = 0; i < MANAGED_RANGES_TOTAL; i++) {
        int g = i % gpu_count;
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "phase2_launch_ctx");
        uint64_t ptr = managed_bufs[i];
        uint32_t xor_mask = 0xA5A55A5Au ^ (uint32_t)i;
        uint32_t add_val = (uint32_t)(i * 31 + 7);
        uint32_t count = MANAGED_RANGE_WORDS;
        void *params[] = { &ptr, &xor_mask, &add_val, &count };
        CHECK_CU(cuLaunchKernel(base_fns[g], MANAGED_RANGE_WORDS / 256, 1, 1, 256, 1, 1, 0, NULL, params, NULL),
                 "phase2_launch");
    }
    for (int g = 0; g < gpu_count; g++) {
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "phase2_sync_ctx");
        CHECK_CU(cuCtxSynchronize(), "phase2_sync");
    }
    for (int i = 0; i < MANAGED_RANGES_TOTAL; i++) {
        uint32_t *cpu_ptr = (uint32_t *)(uintptr_t)managed_bufs[i];
        uint32_t xor_mask = 0xA5A55A5Au ^ (uint32_t)i;
        uint32_t add_val = (uint32_t)(i * 31 + 7);
        for (uint32_t w = 0; w < MANAGED_RANGE_WORDS; w++) {
            uint32_t init = 0x13579BDFu ^ ((uint32_t)i << 16) ^ w;
            uint32_t exp = (init ^ xor_mask) + add_val;
            if (cpu_ptr[w] != exp) {
                fprintf(stderr, "phase2 mismatch range=%d word=%u got=0x%08x exp=0x%08x\n",
                        i, w, cpu_ptr[w], exp);
                printf("{\"passed\":false,\"failed_step\":\"phase2_verify\"}\n");
                dlclose(lib);
                return 1;
            }
        }
        digest = fnv1a_u32(digest, cpu_ptr[0]);
        digest = fnv1a_u32(digest, cpu_ptr[MANAGED_RANGE_WORDS - 1]);
    }
    for (int i = 0; i < MANAGED_RANGES_TOTAL; i++) {
        CHECK_CU(cuCtxSetCurrent(base_ctxs[i % gpu_count]), "phase2_free_ctx");
        CHECK_CU(cuMemFree_v2(managed_bufs[i]), "phase2_free");
    }

    for (int g = 0; g < gpu_count; g++) {
        CHECK_CU(cuCtxSetCurrent(base_ctxs[g]), "base_cleanup_ctx");
        CHECK_CU(cuModuleUnload(base_mods[g]), "base_module_unload");
        CHECK_CU(cuCtxDestroy_v2(base_ctxs[g]), "base_ctx_destroy");
    }

    /* Phase 3 & 4: 2 waves x 24 simultaneous concurrent CUDA contexts (48 total contexts,
     * 96 streams, 384 events across 4 GPUs) verifying dynamic slab growth & leak-free reuse. */
    CUcontext ctxs[CONCURRENT_CTXS_PER_WAVE];
    CUmodule mods[CONCURRENT_CTXS_PER_WAVE];
    CUfunction fns[CONCURRENT_CTXS_PER_WAVE];
    CUstream streams[CONCURRENT_CTXS_PER_WAVE][STREAMS_PER_CTX];
    CUevent events[CONCURRENT_CTXS_PER_WAVE][EVENTS_PER_CTX];
    CUdeviceptr ctx_bufs[CONCURRENT_CTXS_PER_WAVE];

    for (int wave = 0; wave < CTX_WAVES; wave++) {
        for (int i = 0; i < CONCURRENT_CTXS_PER_WAVE; i++) {
            int c = wave * CONCURRENT_CTXS_PER_WAVE + i;
            int g = i % gpu_count;
            CHECK_CU(cuCtxCreate_v2(&ctxs[i], 0, devs[g]), "phase3_ctx_create");
            CHECK_CU(cuModuleLoadData(&mods[i], ptx[g]), "phase3_mod_load");
            CHECK_CU(cuModuleGetFunction(&fns[i], mods[i], "scale_xform"), "phase3_get_fn");
            for (int s = 0; s < STREAMS_PER_CTX; s++) {
                CHECK_CU(cuStreamCreate(&streams[i][s], 0), "phase3_stream_create");
            }
            for (int e = 0; e < EVENTS_PER_CTX; e++) {
                CHECK_CU(cuEventCreate(&events[i][e], 0), "phase3_event_create");
            }
            CHECK_CU(cuMemAlloc_v2(&ctx_bufs[i], SMALL_BUF_WORDS * sizeof(uint32_t)), "phase3_alloc");
            for (uint32_t w = 0; w < SMALL_BUF_WORDS; w++) {
                host_buf[w] = 0xCAFE0000u ^ ((uint32_t)c << 10) ^ w;
            }
            CHECK_CU(cuMemcpyHtoD_v2(ctx_bufs[i], host_buf, sizeof(host_buf)), "phase3_htod");
        }
        for (int i = 0; i < CONCURRENT_CTXS_PER_WAVE; i++) {
            int c = wave * CONCURRENT_CTXS_PER_WAVE + i;
            CHECK_CU(cuCtxSetCurrent(ctxs[i]), "phase3_launch_ctx");
            CHECK_CU(cuEventRecord(events[i][0], streams[i][0]), "phase3_ev0");
            uint64_t ptr = ctx_bufs[i];
            uint32_t xor_mask = 0x3C3CC3C3u ^ (uint32_t)c;
            uint32_t add_val = (uint32_t)(c * 13 + 5);
            uint32_t count = SMALL_BUF_WORDS;
            void *params[] = { &ptr, &xor_mask, &add_val, &count };
            CHECK_CU(cuLaunchKernel(fns[i], SMALL_BUF_WORDS / 256, 1, 1, 256, 1, 1, 0,
                                    streams[i][0], params, NULL), "phase3_launch");
            CHECK_CU(cuEventRecord(events[i][1], streams[i][0]), "phase3_ev1");
        }
        for (int i = 0; i < CONCURRENT_CTXS_PER_WAVE; i++) {
            int c = wave * CONCURRENT_CTXS_PER_WAVE + i;
            CHECK_CU(cuCtxSetCurrent(ctxs[i]), "phase3_verify_ctx");
            CHECK_CU(cuEventSynchronize(events[i][1]), "phase3_ev_sync");
            CHECK_CU(cuStreamSynchronize(streams[i][0]), "phase3_stream_sync");
            CHECK_CU(cuMemcpyDtoH_v2(out_buf, ctx_bufs[i], sizeof(out_buf)), "phase3_dtoh");
            uint32_t xor_mask = 0x3C3CC3C3u ^ (uint32_t)c;
            uint32_t add_val = (uint32_t)(c * 13 + 5);
            for (uint32_t w = 0; w < SMALL_BUF_WORDS; w++) {
                uint32_t init = 0xCAFE0000u ^ ((uint32_t)c << 10) ^ w;
                uint32_t exp = (init ^ xor_mask) + add_val;
                if (out_buf[w] != exp) {
                    fprintf(stderr, "phase3 mismatch wave=%d ctx=%d word=%u got=0x%08x exp=0x%08x\n",
                            wave, c, w, out_buf[w], exp);
                    printf("{\"passed\":false,\"failed_step\":\"phase3_verify\"}\n");
                    dlclose(lib);
                    return 1;
                }
            }
            digest = fnv1a_u32(digest, out_buf[0]);
            digest = fnv1a_u32(digest, out_buf[SMALL_BUF_WORDS - 1]);
        }
        for (int i = 0; i < CONCURRENT_CTXS_PER_WAVE; i++) {
            CHECK_CU(cuCtxSetCurrent(ctxs[i]), "phase3_cleanup_ctx");
            CHECK_CU(cuMemFree_v2(ctx_bufs[i]), "phase3_free");
            for (int e = 0; e < EVENTS_PER_CTX; e++) {
                CHECK_CU(cuEventDestroy_v2(events[i][e]), "phase3_ev_destroy");
            }
            for (int s = 0; s < STREAMS_PER_CTX; s++) {
                CHECK_CU(cuStreamDestroy_v2(streams[i][s]), "phase3_stream_destroy");
            }
            CHECK_CU(cuModuleUnload(mods[i]), "phase3_mod_unload");
            CHECK_CU(cuCtxDestroy_v2(ctxs[i]), "phase3_ctx_destroy");
        }
    }

    printf("{\"passed\":true,\"gpu_count\":%d,\"small_bufs_total\":%d,\"managed_ranges_total\":%d,"
           "\"concurrent_contexts_per_wave\":%d,\"total_contexts\":%d,\"total_streams\":%d,"
           "\"total_events\":%d,\"digest\":\"0x%016llx\"}\n",
           gpu_count, SMALL_BUFS_TOTAL, MANAGED_RANGES_TOTAL,
           CONCURRENT_CTXS_PER_WAVE, CONCURRENT_CTXS_PER_WAVE * CTX_WAVES,
           CONCURRENT_CTXS_PER_WAVE * CTX_WAVES * STREAMS_PER_CTX,
           CONCURRENT_CTXS_PER_WAVE * CTX_WAVES * EVENTS_PER_CTX,
           (unsigned long long)digest);
    dlclose(lib);
    return 0;
}
