/* Dynamic RM Kernel Storage Scaling Stress Test (Pillar 4)
 *
 * Deliberately exceeds every former fixed-size RM table cap in server.rs,
 * gpu.rs, channel.rs, memory.rs, event.rs, node.rs, and rmapi_engine.rs:
 *   - Phase 1: 3,200 simultaneous distinct 2 MiB CUDA device buffers
 *              (> old memory::OBJECTS=2560, > old memory::MAPPINGS=3072)
 *              with H2D, GPU kernel transform, D2H, and exact verification.
 *   - Phase 2: 12 waves x 6 simultaneous CUDA contexts (= 72 total contexts,
 *              exceeding old MAX_CLIENTS=64 & MAX_TSG_GR_CTXS=64), with
 *              48 streams/ctx (= 288 simultaneous streams > 256; 3,456 total)
 *              and 192 events/ctx (= 1,152 simultaneous events > 1,024; 13,824 total),
 *              each wave verifying concurrent execution across all 6 live
 *              contexts with zero OOM / NV_ERR_INSUFFICIENT_RESOURCES and
 *              exact deterministic FNV-1a digest (stock vs rust 0-diff parity).
 *
 * Build:
 *   cc -O2 -Wall -Wextra -Werror tools/cuda_rm_dynamic_scale_stress.c -ldl \
 *      -o target/hardware-hello/cuda-rm-dynamic-scale-stress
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

#define PHASE1_BUFS 3200
#define PHASE1_ALLOC_BYTES (2u * 1024u * 1024u) /* 2 MiB -> distinct RM 0x40 allocation */
#define PHASE1_CHECK_WORDS 256                  /* 1 KiB verified per buffer */

#define PHASE2_WAVES 12
#define CTXS_PER_WAVE 6                         /* 12 * 6 = 72 total contexts (> 64) */
#define STREAMS_PER_CTX 48                      /* 6 * 48 = 288 simultaneous streams (> 256) */
#define EVENTS_PER_CTX 192                      /* 6 * 192 = 1,152 simultaneous events (> 1,024) */
#define PHASE2_WORDS 1024                       /* 4 KiB per context */

static char PTX_SCALE_KERNEL[] =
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

#define LOAD_SYM(lib, name)                                     \
    fn_##name name = (fn_##name)dlsym((lib), #name);            \
    if (!name) {                                                \
        fprintf(stderr, "missing symbol %s\n", #name);          \
        dlclose(lib);                                           \
        return 2;                                               \
    }

#define CHECK_CU_CLEANUP(expr, step, ptr_to_free)                                       \
    do {                                                                                \
        CUresult _r = (expr);                                                           \
        if (_r != 0) {                                                                  \
            fprintf(stderr, "FAIL %s: CUresult=%d\n", (step), _r);                      \
            printf("{\"passed\":false,\"failed_step\":\"%s\",\"cu_result\":%d}\n",      \
                   (step), _r);                                                         \
            free(ptr_to_free);                                                          \
            dlclose(lib);                                                               \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

#define CHECK_CU(expr, step) CHECK_CU_CLEANUP((expr), (step), NULL)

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
    CUdevice dev = 0;
    CHECK_CU(cuDeviceGet(&dev, 0), "cuDeviceGet");
    ptx_retarget_for_device(PTX_SCALE_KERNEL, dev);

    uint64_t digest = 14695981039346656037ull;

    /* Phase 1: 3,200 simultaneous distinct 2 MiB device buffers */
    {
        CUcontext ctx = NULL;
        CUmodule mod = NULL;
        CUfunction fn = NULL;
        CHECK_CU(cuCtxCreate_v2(&ctx, 0, dev), "phase1_ctx_create");
        CHECK_CU(cuModuleLoadData(&mod, PTX_SCALE_KERNEL), "phase1_mod_load");
        CHECK_CU(cuModuleGetFunction(&fn, mod, "scale_xform"), "phase1_get_fn");

        CUdeviceptr *bufs = (CUdeviceptr *)calloc(PHASE1_BUFS, sizeof(CUdeviceptr));
        if (!bufs) {
            fprintf(stderr, "calloc(%d) failed\n", PHASE1_BUFS);
            dlclose(lib);
            return 2;
        }

        uint32_t host_in[PHASE1_CHECK_WORDS];
        uint32_t host_out[PHASE1_CHECK_WORDS];

        for (int i = 0; i < PHASE1_BUFS; i++) {
            CHECK_CU_CLEANUP(cuMemAlloc_v2(&bufs[i], PHASE1_ALLOC_BYTES), "phase1_alloc_2m", bufs);
            for (uint32_t w = 0; w < PHASE1_CHECK_WORDS; w++) {
                host_in[w] = ((uint32_t)i * 2654435761u) ^ (w * 2246822519u);
            }
            CHECK_CU_CLEANUP(cuMemcpyHtoD_v2(bufs[i], host_in, sizeof(host_in)), "phase1_htod", bufs);
        }
        for (int i = 0; i < PHASE1_BUFS; i++) {
            uint64_t ptr = bufs[i];
            uint32_t xor_mask = 0x5A3C9617u ^ (uint32_t)i;
            uint32_t add_val = (uint32_t)(i * 17 + 3);
            uint32_t count = PHASE1_CHECK_WORDS;
            void *params[] = { &ptr, &xor_mask, &add_val, &count };
            CHECK_CU_CLEANUP(cuLaunchKernel(fn, 1, 1, 1, PHASE1_CHECK_WORDS, 1, 1, 0, NULL, params, NULL),
                             "phase1_launch", bufs);
        }
        CHECK_CU_CLEANUP(cuCtxSynchronize(), "phase1_sync", bufs);

        for (int i = 0; i < PHASE1_BUFS; i++) {
            CHECK_CU_CLEANUP(cuMemcpyDtoH_v2(host_out, bufs[i], sizeof(host_out)), "phase1_dtoh", bufs);
            uint32_t xor_mask = 0x5A3C9617u ^ (uint32_t)i;
            uint32_t add_val = (uint32_t)(i * 17 + 3);
            for (uint32_t w = 0; w < PHASE1_CHECK_WORDS; w++) {
                uint32_t init = ((uint32_t)i * 2654435761u) ^ (w * 2246822519u);
                uint32_t exp = (init ^ xor_mask) + add_val;
                if (host_out[w] != exp) {
                    fprintf(stderr, "phase1 mismatch buf=%d word=%u got=0x%08x exp=0x%08x\n",
                            i, w, host_out[w], exp);
                    printf("{\"passed\":false,\"failed_step\":\"phase1_verify\"}\n");
                    free(bufs);
                    dlclose(lib);
                    return 1;
                }
            }
            digest = fnv1a_u32(digest, host_out[0]);
            digest = fnv1a_u32(digest, host_out[PHASE1_CHECK_WORDS - 1]);
        }
        for (int i = 0; i < PHASE1_BUFS; i++) {
            CHECK_CU_CLEANUP(cuMemFree_v2(bufs[i]), "phase1_free", bufs);
        }
        free(bufs);
        CHECK_CU(cuModuleUnload(mod), "phase1_mod_unload");
        CHECK_CU(cuCtxDestroy_v2(ctx), "phase1_ctx_destroy");
    }

    /* Phase 2: 12 waves x 6 simultaneous contexts (72 total contexts > 64),
     * 288 simultaneous streams (> 256; 3,456 total), 1,152 simultaneous events (> 1,024; 13,824 total) */
    CUcontext ctxs[CTXS_PER_WAVE];
    CUmodule mods[CTXS_PER_WAVE];
    CUfunction fns[CTXS_PER_WAVE];
    CUstream streams[CTXS_PER_WAVE][STREAMS_PER_CTX];
    CUevent events[CTXS_PER_WAVE][EVENTS_PER_CTX];
    CUdeviceptr ctx_bufs[CTXS_PER_WAVE];
    uint32_t host_in[PHASE2_WORDS];
    uint32_t host_out[PHASE2_WORDS];

    for (int wave = 0; wave < PHASE2_WAVES; wave++) {
        for (int i = 0; i < CTXS_PER_WAVE; i++) {
            int c = wave * CTXS_PER_WAVE + i;
            CHECK_CU(cuCtxCreate_v2(&ctxs[i], 0, dev), "phase2_ctx_create");
            CHECK_CU(cuModuleLoadData(&mods[i], PTX_SCALE_KERNEL), "phase2_mod_load");
            CHECK_CU(cuModuleGetFunction(&fns[i], mods[i], "scale_xform"), "phase2_get_fn");
            for (int s = 0; s < STREAMS_PER_CTX; s++) {
                CHECK_CU(cuStreamCreate(&streams[i][s], 0), "phase2_stream_create");
            }
            for (int e = 0; e < EVENTS_PER_CTX; e++) {
                CHECK_CU(cuEventCreate(&events[i][e], 0), "phase2_event_create");
            }
            CHECK_CU(cuMemAlloc_v2(&ctx_bufs[i], PHASE2_WORDS * sizeof(uint32_t)), "phase2_alloc");
            for (uint32_t w = 0; w < PHASE2_WORDS; w++) {
                host_in[w] = 0xCAFE0000u ^ ((uint32_t)c << 10) ^ w;
            }
            CHECK_CU(cuMemcpyHtoD_v2(ctx_bufs[i], host_in, sizeof(host_in)), "phase2_htod");
        }
        for (int i = 0; i < CTXS_PER_WAVE; i++) {
            int c = wave * CTXS_PER_WAVE + i;
            CHECK_CU(cuCtxSetCurrent(ctxs[i]), "phase2_launch_ctx");
            CUstream st = streams[i][c % STREAMS_PER_CTX];
            CHECK_CU(cuEventRecord(events[i][0], st), "phase2_ev0");
            uint64_t ptr = ctx_bufs[i];
            uint32_t xor_mask = 0x3C3CC3C3u ^ (uint32_t)c;
            uint32_t add_val = (uint32_t)(c * 13 + 5);
            uint32_t count = PHASE2_WORDS;
            void *params[] = { &ptr, &xor_mask, &add_val, &count };
            CHECK_CU(cuLaunchKernel(fns[i], PHASE2_WORDS / 256, 1, 1, 256, 1, 1, 0, st, params, NULL),
                     "phase2_launch");
            CHECK_CU(cuEventRecord(events[i][EVENTS_PER_CTX - 1], st), "phase2_ev_end");
        }
        for (int i = 0; i < CTXS_PER_WAVE; i++) {
            int c = wave * CTXS_PER_WAVE + i;
            CHECK_CU(cuCtxSetCurrent(ctxs[i]), "phase2_verify_ctx");
            CUstream st = streams[i][c % STREAMS_PER_CTX];
            CHECK_CU(cuEventSynchronize(events[i][EVENTS_PER_CTX - 1]), "phase2_ev_sync");
            CHECK_CU(cuStreamSynchronize(st), "phase2_stream_sync");
            CHECK_CU(cuMemcpyDtoH_v2(host_out, ctx_bufs[i], sizeof(host_out)), "phase2_dtoh");
            uint32_t xor_mask = 0x3C3CC3C3u ^ (uint32_t)c;
            uint32_t add_val = (uint32_t)(c * 13 + 5);
            for (uint32_t w = 0; w < PHASE2_WORDS; w++) {
                uint32_t init = 0xCAFE0000u ^ ((uint32_t)c << 10) ^ w;
                uint32_t exp = (init ^ xor_mask) + add_val;
                if (host_out[w] != exp) {
                    fprintf(stderr, "phase2 mismatch wave=%d ctx=%d word=%u got=0x%08x exp=0x%08x\n",
                            wave, c, w, host_out[w], exp);
                    printf("{\"passed\":false,\"failed_step\":\"phase2_verify\"}\n");
                    dlclose(lib);
                    return 1;
                }
            }
            digest = fnv1a_u32(digest, host_out[0]);
            digest = fnv1a_u32(digest, host_out[PHASE2_WORDS - 1]);
        }
        for (int i = 0; i < CTXS_PER_WAVE; i++) {
            CHECK_CU(cuCtxSetCurrent(ctxs[i]), "phase2_cleanup_ctx");
            CHECK_CU(cuMemFree_v2(ctx_bufs[i]), "phase2_free");
            for (int e = 0; e < EVENTS_PER_CTX; e++) {
                CHECK_CU(cuEventDestroy_v2(events[i][e]), "phase2_ev_destroy");
            }
            for (int s = 0; s < STREAMS_PER_CTX; s++) {
                CHECK_CU(cuStreamDestroy_v2(streams[i][s]), "phase2_stream_destroy");
            }
            CHECK_CU(cuModuleUnload(mods[i]), "phase2_mod_unload");
            CHECK_CU(cuCtxDestroy_v2(ctxs[i]), "phase2_ctx_destroy");
        }
    }

    printf("{\"passed\":true,\"device_bufs_total\":%d,\"waves\":%d,"
           "\"simultaneous_contexts\":%d,\"total_contexts\":%d,"
           "\"simultaneous_streams\":%d,\"total_streams\":%d,"
           "\"simultaneous_events\":%d,\"total_events\":%d,"
           "\"digest\":\"0x%016llx\"}\n",
           PHASE1_BUFS, PHASE2_WAVES,
           CTXS_PER_WAVE, PHASE2_WAVES * CTXS_PER_WAVE,
           CTXS_PER_WAVE * STREAMS_PER_CTX, PHASE2_WAVES * CTXS_PER_WAVE * STREAMS_PER_CTX,
           CTXS_PER_WAVE * EVENTS_PER_CTX, PHASE2_WAVES * CTXS_PER_WAVE * EVENTS_PER_CTX,
           (unsigned long long)digest);
    dlclose(lib);
    return 0;
}
